# -*- coding: utf-8 -*-
"""训练循环 / checkpoint / 种子管理 / 三臂课程（rl_algorithm_design.md §4.5/§6 定稿）。

三臂消融（§6.2 训练课程）：
    A 搜索预训练（主臂）  阶段 0：−1/步 + 识别 +100 + 终点发现 +100（无送达 +300），
                          terminated = 4 POI 定位（env curriculum="search"）→ 阶段 1 全任务微调
    B 熵预训练            阶段 0：−1/步 + 信息增益（未知墙位数，精确计数）→ 阶段 1 全任务微调
    C 基线（原型）        无阶段 0，从头直接训全任务

阶段切换机制（A/B → 阶段 1）：replay buffer 清空（阶段 0 transition 奖励语义失效，
混用毒化 target）+ target 网重置 + ε 从低值重启（0.05）+ 可选降 lr。

奖励实现（D8，contract_v1.md §6）：-1/步（每个低层动作）+ 里程碑事件（来源
info["events"]）：首次识别 +100/台（ImageFeed first）+ 终点发现 +100/个
（DestinationFeed first）+ 送达 +300/台（Arrived）；碰撞/超时无额外惩罚。
本模块为环境侧特权角色（与 reward 同通道）：奖励簿记消费事件字段、辅助头 GT
读取 env.scene.maze 墙线——均只作用于训练监督，绝不进入 act() 的策略输入（R1）。

复现性（§6.1）：master seed → 环境种子流（np_random → 迷宫/布点/雷达派生）+
agent 内部流（ε / replay 采样）+ torch 初始化，全部显式登记。同种子两次训练
曲线一致（CPU 严格；GPU 允许非严格误差，需声明）。

性能注记：账本更新 walk_cells 为逐束 Python 循环（180 束 × ~0.5 ms/步），
训练全程外推分钟级，原型阶段可接受；若成热点，按 bench 思路向量化（不引入
新依赖）。
"""
import csv
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from bamer_env.env import BamerEnv
from bamer_mouse.lidar import LidarSpec

from .actions import legal_mask
from .agent import SMDPDQNAgent
from .belief import HEADINGS, BeliefState
from .executor import Executor
from .monitor import build_monitor

# D8 里程碑（contract_v1.md §6 定稿数值）
REWARD_FIRST_IDENTIFY = 100.0
REWARD_FIRST_DESTINATION = 100.0
REWARD_FIRST_DELIVER = 300.0


@dataclass
class TrainConfig:
    """一次实验一个配置（algo/configs/*.yaml；字段名即 yaml 键）。"""
    # --- 课程（§6.2 三臂消融） ---
    arm: str = "C"                    # "A" 搜索预训练 / "B" 熵预训练 / "C" 从头直训
    # 预算默认（2026-11-24 转正，用户指令"训练量太大"）：batch-2 实证 60k 预算
    # （15k+45k）与 160k 的 held-out 结果逐位同数（461.7/100%）——训练量砍 62.5%
    # 零代价。复现旧预算须显式 stage0_options/stage1_options。
    stage0_options: int = 15_000      # 阶段 0 option 预算（探索指标收敛即停，宁短勿长）
    stage1_options: int = 45_000      # 阶段 1（或臂 C 全程）option 预算
    stage1_eps_restart: float = 0.05  # 阶段切换 ε 重启值
    stage1_lr: Optional[float] = None  # 可选：阶段切换降 lr（None = 保持）
    max_episodes_per_stage: int = 100000   # 保险丝
    # --- 环境 ---
    env_randomize: bool = True        # 阶段 1 主力（防实例记忆 + 辅助头 GT 合法性前提）
    env_max_steps: int = 1000
    lidar_n_beams: int = 180          # D4 默认；训练可降束提速（登记变更）
    lidar_max_range: float = 2.0
    maze_n: int = 16
    # 随机迷宫拓扑（braided 赛图匹配，2026-11-20）：验收图 215 可达格 37 环、
    # 死胡同仅 8 个（环/格 0.172），而生成器死胡同开洞上限只有 ~0.10 环/格，
    # 故 stage1 用 braiding+补环双机制。stage0 低环练死胡同回溯与系统覆盖。
    # None = 不补环（旧行为）。三臂须同分布，否则探索指标不可对比。
    maze_braiding_stage0: float = 0.0
    maze_braiding_stage1: float = 0.8
    maze_loops_stage0: Optional[List[int]] = None   # [lo, hi] 目标环数均匀采样
    maze_loops_stage1: Optional[List[int]] = None
    # 固定迷宫诊断（2026-11-21，GPT 评审"固定环境 A/B"）：None = 每集随机迷宫
    # （现行）。"generated" = 固定一张随机生成的 braiding-stage1 迷宫（seed 派生，
    # 补环至官方密度 37）；"official" = 固定官方 PPT 赛图（Maze.default()）。
    # 两 stage 共用同一张（课程只剩奖励切换）；机器布点每集随机、终点沿用固定
    # 默认位置；braiding/loops 参数仅用于生成该固定实例。
    maze_fixed: Optional[str] = None
    # frontier 引导（2026-11-21，探索塌缩修复§改动1）：legal_mask 的 Explore
    # 目标收窄为信念前沿格（扫描后信息量必严格增加的格子）。零信息目标被排除
    # 出候选集 → 贪心微步环结构性消除；ε 采样池同步收窄（与§改动2合并实现，
    # 两者在掩码实现下等价）。frontier 为空（可达区域完全观测）回退全可达集。
    frontier_mask: bool = False
    # D6 重决策（2026-11-23，失效即重选；SMDP option 中断语义）：Explore 目标的
    # 信息前提（目标格有未观测墙槽）在 option 执行途中被顺路扫描消掉时，立即
    # 中止 option 交还高层重选，不再 commit-until-done 走向已死目标格。
    # 动机：repeat 解剖定论前沿期往返占 repeat 的 74%（目标排序病，代价不对称
    # ×2.6 + 自锁）；现行不可达中止在无噪声设定下中途不可触发（规划只走已探明
    # 开放边界，开放事实不翻转），前提死亡无信号——重决策正是补这个信号。
    # 文献对应：frontier 贪心振荡的决策层解药（Sutton/Precup option 中断），
    # 与 dir_channel 的教训一致——瓶颈在使用/决策侧而非特征侧。
    # 范围：仅 Explore；Pick/Deliver 前提（已识别/已定位）不可逆。frontier 空回退
    # 或宽掩码下的零槽位目标开始时即无前提，不做失效检测（保护踩格识别语义）。
    # 默认关 = 逐位不变（executor watch 短路）。
    d6_redecide: bool = False
    # fallback_unvisited（2026-11-22 盲区修复）：frontier 空的回退集从全可达收窄为
    # 未到访可达格——信息闭合后剩余唯一任务信号就是踩格（识别须进格，进零信息格
    # 无 frontier/shaping 梯度）。**已转正（2026-11-22 用户确认，默认 True）**：证据
    # = 评估侧 A/B（e0dbb35，@1500 全额兑现 +23/+23/+17pp、@1000 无害）+ 训练侧
    # 消融（combo_max1500_funv，统一套件 91.0% vs 关 60.0%，见
    # git 历史）。复现 2026-11-22 前旧行为须显式
    # fallback_unvisited: false。
    fallback_unvisited: bool = True
    # explore_rule（2026-11-23 降 repeat/步数，oracle 探针实证可达域后引入；同日
    # **转正默认 "nearest"，用户确认走契约流程**）："nearest" = 最近前沿单点（BFS
    # 原语数 argmin，tie 取 (x,y) 字典序）；"nearest_band" = 1.5× 带宽集；None =
    # 学习策略自由排序。oracle：nearest 规则 100% 成功 / 搜寻 438 步 / 搜寻段
    # repeat 0.266，对学习策略 820 步 / 0.619；训练侧 ruleA 100%/465 步（对照自由
    # 60%）。排序 RL 三连负（ruleB 带宽内持平 / qrank 簇间 89%·847 / hybrid 83%·851）
    # ——空间排序确定性归规则。掩码级门控，256 Explore 语义不变（frontier_mask
    # 同款模式）。**复现转正前旧行为（自由排序）须显式 `explore_rule: null`**；
    # 不含该键的历史配置重跑走新默认（fallback_unvisited 转正同模式）。
    # "unvisited"（2026-12-03 搜索效率实验，默认关）：目标池 = 可达未访格（含
    # 已观测未踩格），池内取最近；未访集空时回落 frontier/fallback。POI 识别按
    # 踩格触发 → 先踩近处已观测格可更早识别；held-out 100 seeds 实测 cap1500
    # 总步数 461.7→431.2 / 搜寻 432.2→408.8（100%），cap600 成功率 80%→93%。
    # stage0_rule/stage1_rule（Hybrid 门控）None 时回落本默认。
    explore_rule: Optional[str] = "nearest"
    # explore_granularity（D6.0，2026-11-23 探索对象点→簇，用户确认立项）：
    # "point" = 现状（默认，逐位不变）；"cluster" = 前沿池收窄为每 8-连通簇一个
    # 锚点（簇内 BFS 最近成员），Q 在簇粒度排序 / explore_rule 选最近簇。
    # 设计与判据见 docs（D6 立项）：点级 RL 排序无增益（ruleB 审计：带宽 p50=1 格、
    # 有权时 44% 选最近、偏离不挣钱），簇间选择才有长程差异。仅作用于前沿池；
    # D6.0 执行器语义不变（仍走到锚点格终止），D6.1 才引入扫簇终止条件。
    explore_granularity: str = "point"
    # cluster_sweep（D6.1，2026-11-23 扫簇执行语义，用户确认立项；默认关逐位不变）：
    # True 且 explore_granularity=cluster 时，Explore 选项在执行器层续扫——到达
    # 锚点后不交还控制权，压向本簇快照中仍在前沿的最近成员，直至簇耗尽/剩余
    # 成员全不可达/τ 上限/环境终止。攻击点级语义的回头路（ruleA 成功集 repeat
    # 0.372）。簇内寻路仍是确定性 BFS（排序 RL 三连负，Q 不进执行器）。
    # 判决指标（预登记）：搜寻 433→<350、repeat 0.372→<0.2、成功率守 100%。
    cluster_sweep: bool = False
    # compact_actions（D6 形式化，2026-11-23 用户确认立项；默认 False 逐位不变）：
    # True = 动作空间 259→4（[Explore(规则指定), Pick×2, Deliver]），网络头 4 出
    # （池化探索优势，监督集中单槽位——256 逐格优势头在单点规则下 255 位为死单元，
    # audit 实测）。agent 边界双向翻译，trainer/executor 契约不变；ε-random 分布
    # 不变（单点规则下合法集一一对应）。要求单点探索规则（合法 Explore 位 >1 时
    # act 显式报错）。checkpoint 与 259 版互不兼容。默认 259：A/B（compact4 vs
    # ruleA 同栈）待跑，转正待判据。
    compact_actions: bool = False
    # channel_keep（剪枝 2026-11-23；2026-11-24 曾转正默认 [12,13,16]；
    # **2026-12-17 用户指令"把 17 通道这个转正"：转正默认 None = 全 17 通道**）：
    # None = 全通道（17ch：墙位/位姿/POI/携带/轨迹/距离场）；非空列表 = 信念张量
    # 只保留这些通道（按给定顺序切片），agent in_channels = len(channel_keep)。
    # 证据：固定官方图 + 固定状态机 + top3 + cap600 + 10K options 对照，全 17 通道
    # 最终 230 步 vs 3 通道 250 步（seed 0，单 seed）。**复现 2026-11-24–2026-12-16
    # 的 3 通道旧行为须显式 `channel_keep: [12,13,16]`**；不含该键的历史配置
    # 重跑走新默认（fallback_unvisited/explore_rule 转正同模式）。与
    # compact/cluster 门控正交。
    # 约束：辅助墙监督依赖输入前 4 通道为墙位（补墙 unknown 掩码），
    # channel_keep 不保墙位序时须显式关闭辅助头（校验报错）；默认通道索引依赖
    # dist_channel=True + use_traj=True 的 17 通道布局。
    channel_keep: Optional[List[int]] = None
    # stage0_rule / stage1_rule（2026-11-23 Hybrid 臂，用户确认）：分 stage 探索
    # 规则覆写。None = 跟随 explore_rule（现状，逐位不变）；"nearest" 等 = 该
    # stage 强制用该规则。测的问题（Hybrid 臂）：stage0 用规则引导出干净的任务位
    # 价值结构后，stage1 回自由 Q——自由 Q 能否靠自己的反事实数据学会不劣于
    # nearest 的探索排序（ruleB 是被规则锁着学的，未验证过这个）。完整 Hybrid
    # 口径 = stage0_rule: nearest + stage1_rule: null + explore_rule: null（评估
    # 侧也不开规则，与 stage1 行为对齐）。
    stage0_rule: Optional[str] = None
    stage1_rule: Optional[str] = None
    # --- 感受野修复（2026-11-22 GPT 外部批评核实，均默认关 = 旧行为） ---
    # dist_channel：信念张量追加末通道 = BFS 距离场（belief.distance_field，账本
    # 纯派生、R1 合法）——Q 代价项 −τ/γ^τ 的主特征在目标格自身位置 RF-1 可读，
    # 探针实证旧栈距离仅靠局部观测密度代理（ρ(距离,优势)=−0.304，饱和失真）。
    # 网络侧逐通道归一（距离 /64，persistent=False buffer，旧 checkpoint 兼容）。
    # 2026-11-24 转正默认 True（最简架构只读 携带+距离，距离场是必留通道）。
    dist_channel: bool = True
    # dir_channel：方向对齐度通道（2026-11-22 方向连续性特征）：末通道 = cos 对齐
    # 度场（belief.alignment_field，上个 option 净位移方向 × 逐格方向的 cos，边界
    # 历史纯派生）——"候选是否在来路方向"这一成对量在候选格自身位置 RF-1 可读。
    # 动机：repeat 主成分 = 前沿往返 = 距离打平候选间的排序失明（回头成本不对称
    # 不可见）；场形式与 dist_channel 同款 trick（预计算绕开 RF 限制）。
    dir_channel: bool = False
    # dilated_backbone：主干 dilation 1→2→4（padding=dilation，空间 16×16 不变，
    # 参数量不变，CUDA Graph 静态形状不变）→ 感受野 7→15——收益侧区域结构
    # （前沿后方黑域规模）可见。探针实证旧栈 ρ(局部信息量,优势)=+0.04 ≈ 零信号。
    dilated_backbone: bool = False
    # --- 每步管线性能等价变换（2026-11-21，逐位一致已单测验证；剖析见 CHANGELOG） ---
    lazy_replan: bool = True          # executor 账本无变化时沿缓存路径执行，跳过逐步 BFS
    scan_memo: bool = True            # belief 同 (cell,heading) 同量测的重复扫描账本标记跳过
    # --- 网络/智能体（§4.5 默认表） ---
    gamma: float = 0.99
    lr: float = 1e-4
    batch_size: int = 64
    target_sync_options: int = 1000
    warmup_options: int = 2000
    learn_every: int = 1              # 批学习间隔：每 N 个 option 学一步（>1 省学习墙钟，
                                      # 经验照常累积；全局计数取模，checkpoint 恢复后节奏不变）
    # 2026-11-24 转正默认 0.0（辅助墙监督头消融 no_aux：100%/466 步 vs 465 无差，
    # 整个模块可剪——GT 特权通道随之下线）；复现旧行为须显式 aux_head: true +
    # lambda_aux: 0.5。
    lambda_aux: float = 0.0
    grad_clip: float = 10.0
    eps_start: float = 0.10
    eps_end: float = 0.02
    eps_anneal_options: int = 20000
    capacity: int = 100_000
    # trunk_width（剪枝 2026-11-24 立项；同日转正默认 16，用户确认）：主干通道数
    # (w, 2w, 2w)。w=16 → 14.5k 参数（−74%）：nearest 配方下与 w32 评估行为
    # 逐位等价（100/100 seeds）+ 官方图同数，自由排序对照无劣势；复现原架构
    # 须显式 trunk_width: 32。
    trunk_width: int = 16
    aux_head: bool = False            # 2026-11-24 转正关（no_aux 消融 100%/466）
    use_traj: bool = True             # False → 14 通道消融（默认 3 通道栈下轨迹
                                      # 通道被 channel_keep 裁掉，此开关仅影响张量
                                      # 派生布局；保持 True 以锚定 [12,13,16] 索引）
    use_gru: bool = False             # 本期前馈
    device: Optional[str] = None      # None = 自动
    # --- 实验管理（可选；swanlab 云端/本地，见 algo/monitor.py） ---
    swanlab: bool = False             # True → SwanLabMonitor 上报（未安装自动降级）
    swanlab_project: str = "BAMER-RL"
    swanlab_mode: str = "cloud"       # cloud / local / offline
    # --- 训练中周期评估（mini held-out 套件，greedy 不污染训练流） ---
    eval_every_options: int = 0       # 0 = 关闭；>0 → 每 N options 跑一次
    eval_mini_seeds: int = 3          # mini 套件种子数（seed 派生固定，跨实验可比）
    # --- 势能拉势 shaping（2026-11-21 A/C 探索塌缩修复，默认关 = 冻结契约行为） ---
    # F = γ^τ·Φ(s') − Φ(s)，Φ = 已知墙槽位比例。与 SMDP γ^τ 折扣一致 → 最优策略
    # 不变（Ng et al. 1999 / Grzes 2017 多步动作形式），只加速学习；A/C 塌缩分析
    # 见 git 历史。转正需用户确认（契约 D8 语义扩展）。
    shape_potential: bool = False
    shape_scale: float = 2000.0       # Φ∈[0,1] 全程拉势总量上限；2000 ≈ 2× 臂 B 每 bit 量级
    # --- 任务势能 shaping（2026-12-17 固定图快速收敛实验；默认关逐位不变） ---
    # Φ(s) = −V*(s)（全知最优剩余步数表，omniscient_value_table，评估侧特权仅用于
    # 训练 reward，绝不进入 act() 输入）；F = γ^τ Φ(s') − Φ(s)，PBRS 不改变最优策略。
    # 仅 stage1/full 生效（stage0 搜寻课程目标不同）；要求固定场景：
    # maze_fixed 非空且 env_randomize=False（同图固定布点，势能表每训练只建一次）。
    task_shaping: bool = False
    task_shaping_scale: float = 10.0
    # --- repeat 惩罚（2026-11-22 L1 降步数，用户选定路线，默认关） ---
    # 落入已到访格的每个位移步额外 −repeat_penalty（episode 内路径依赖塑形，非势
    # 函数：有意改变"同目标多路径"的排序偏好）。repeat/move 0.619（frontier 期占
    # 移动 82%）是步数大头；此前 repeat 干预 null 的机制前提（blindspot 主导上限）
    # 已被 fallback_unvisited 修复解除。默认 0 = 逐位不变。
    repeat_penalty: float = 0.0
    # --- 送达奖励尺度（2026-11-22 消融，用户拍板 600/1000 双臂）：D8 里程碑
    # "首次送达 +300/台" 的参数化。300 = 归档契约行为逐位不变；600/1000 检验
    # "派送激励"假设——预注册判据 = deliver-fail↓ 且 总步数/超时不升（警惕
    # 提前派送绕路打断扫掠连续性的反噬，见 ceiling 诊断链）。
    reward_delivery: float = 300.0
    # --- CUDA Graph（纯性能开关，默认关）：act/学习体内核固化，轨迹与 eager
    # 逐位一致（warmup 无优化器副作用、clip/Adam.step 留在图外）；构建失败
    # 自动回退 eager。CPU 设备无效。
    cuda_graph: bool = False
    # --- 复现与产物 ---
    seed: int = 0
    out_dir: str = "algo/runs/exp"
    checkpoint_every_options: int = 10_000
    smoke: bool = False               # 冒烟模式：更密日志（不影响语义）
    # --- 训练过程录制（2026-12-01，用户确认立项："每一个 episode 的执行过程"）---
    # True 时经 algo/recorder.py 的只读 env 代理逐 episode 录制逐步轨迹到
    # record/episodes.jsonl（+ record/mini_eval.csv）。只读、零 RNG 消耗；
    # 默认 False 时训练逐位不变（录制仅写 out_dir 文件，不改语义）。
    record_episodes: bool = False
    record_dir: str = ""              # 空 = <out_dir>/record

    def validate(self) -> None:
        if self.arm not in ("A", "B", "C"):
            raise ValueError(f"arm 仅支持 A/B/C，得到 {self.arm!r}")
        if self.use_gru:
            raise NotImplementedError("use_gru=True 为预留升级路径，本期未实现")
        if self.swanlab_mode not in ("cloud", "local", "offline"):
            raise ValueError(f"swanlab_mode 仅支持 cloud/local/offline，得到 {self.swanlab_mode!r}")
        if self.eval_every_options < 0 or self.eval_mini_seeds < 1:
            raise ValueError("eval_every_options 须 >=0，eval_mini_seeds 须 >=1")
        if self.shape_potential and self.shape_scale <= 0:
            raise ValueError(f"shape_potential=True 时 shape_scale 须 >0，得到 {self.shape_scale!r}")
        if self.task_shaping:
            if self.maze_fixed is None or self.env_randomize:
                raise ValueError("task_shaping=True 仅支持固定场景（maze_fixed 非空且 env_randomize=False）")
            if self.task_shaping_scale <= 0:
                raise ValueError(f"task_shaping=True 时 task_shaping_scale 须 >0，得到 {self.task_shaping_scale!r}")
        if self.learn_every < 1:
            raise ValueError(f"learn_every 须 >=1，得到 {self.learn_every!r}")
        if self.repeat_penalty < 0:
            raise ValueError(f"repeat_penalty 须 >=0，得到 {self.repeat_penalty!r}")
        if self.explore_rule not in (None, "nearest", "nearest_band",
                                     "nearest_top3", "nearest_top5", "unvisited"):
            raise ValueError(f"explore_rule 仅支持 None/'nearest'/'nearest_band'/"
                             f"'nearest_top3'/'nearest_top5'/'unvisited'，得到 {self.explore_rule!r}")
        if not isinstance(self.trunk_width, int) or self.trunk_width < 4:
            raise ValueError(f"trunk_width 须为 >=4 的整数，得到 {self.trunk_width!r}")
        if self.explore_granularity not in ("point", "cluster"):
            raise ValueError(f"explore_granularity 仅支持 'point'/'cluster'，得到 {self.explore_granularity!r}")
        if self.channel_keep is not None:
            _total = 14 + 2 * int(self.use_traj) + int(self.dist_channel) + int(self.dir_channel)
            _ks = self.channel_keep
            if (not isinstance(_ks, (list, tuple)) or len(_ks) == 0
                    or len(set(_ks)) != len(_ks)
                    or any(not isinstance(k, int) or not (0 <= k < _total) for k in _ks)):
                raise ValueError(
                    f"channel_keep 须为 [0,{_total}) 内不重复的非空索引列表，得到 {self.channel_keep!r}")
            if (self.aux_head and self.lambda_aux > 0
                    and list(self.channel_keep[:4]) != [0, 1, 2, 3]):
                raise ValueError(
                    "channel_keep 开启且使用辅助墙监督时，前 4 个保留通道必须是墙位 "
                    "[0,1,2,3]（补墙任务的 unknown 掩码从输入前 4 通道推导，"
                    "agent._learn_body）；否则显式 aux_head: false + lambda_aux: 0")
        for fld in (self.stage0_rule, self.stage1_rule):
            if fld not in (None, "nearest", "nearest_band",
                           "nearest_top3", "nearest_top5", "unvisited"):
                raise ValueError(f"stage0_rule/stage1_rule 仅支持 None/'nearest'/"
                                 f"'nearest_band'/'nearest_top3'/'nearest_top5'/'unvisited'，得到 {fld!r}")
        if self.maze_fixed not in (None, "official", "generated"):
            raise ValueError(f"maze_fixed 仅支持 None/'official'/'generated'，得到 {self.maze_fixed!r}")

    @classmethod
    def from_yaml(cls, path: str) -> "TrainConfig":
        import yaml
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        cfg = cls(**data)
        cfg.validate()
        return cfg


# 固定迷宫补环目标 = 官方赛图可达格环密度（215 可达格 37 环，2026-11-20 普查）
FIXED_MAZE_TARGET_LOOPS = 37


def build_fixed_maze(cfg: "TrainConfig"):
    """按 maze_fixed 配置构建固定迷宫实例（两 stage/评估共用，只建一次）。"""
    from bamer_env.maze import Maze
    if cfg.maze_fixed == "official":
        return Maze.default()
    if cfg.maze_fixed == "generated":
        # seed 取 master seed 派生值（避开 +100 环境流/+555 评估流）；环密度对齐官方
        return Maze.random_maze(n=cfg.maze_n, seed=int(cfg.seed) + 200,
                                braiding=cfg.maze_braiding_stage1,
                                target_loops=FIXED_MAZE_TARGET_LOOPS)
    raise ValueError(f"maze_fixed 非法: {cfg.maze_fixed!r}")


def input_channels(cfg: "TrainConfig") -> int:
    """agent 输入通道数（channel_keep 剪枝时 = len(keep)，否则全通道数）。"""
    total = 14 + 2 * int(cfg.use_traj) + int(cfg.dist_channel) + int(cfg.dir_channel)
    return len(cfg.channel_keep) if cfg.channel_keep else total


def slice_channels(tensor: np.ndarray, cfg: "TrainConfig") -> np.ndarray:
    """channel_keep 剪枝：信念张量按配置切片（None = 原样）。"""
    return tensor[cfg.channel_keep] if cfg.channel_keep is not None else tensor


def stage_plan(cfg: TrainConfig) -> List[dict]:
    """三臂课程展开为阶段序列：[{name, options, env_curriculum, reward}]。"""
    if cfg.arm == "A":
        return [
            {"name": "stage0", "options": cfg.stage0_options,
             "env_curriculum": "search", "reward": "search"},
            {"name": "stage1", "options": cfg.stage1_options,
             "env_curriculum": None, "reward": "full"},
        ]
    if cfg.arm == "B":
        return [
            {"name": "stage0", "options": cfg.stage0_options,
             "env_curriculum": None, "reward": "entropy"},
            {"name": "stage1", "options": cfg.stage1_options,
             "env_curriculum": None, "reward": "full"},
        ]
    return [{"name": "full", "options": cfg.stage1_options,
             "env_curriculum": None, "reward": "full"}]


class Trainer:
    """训练驱动：episode 循环 → option 边界 → 执行器展开 → SMDP 转移 → 学习步。"""

    def __init__(self, cfg: TrainConfig):
        cfg.validate()
        self.cfg = cfg
        self.n = int(cfg.maze_n)
        # 种子管理（§6.1）：master seed → 环境/agent 两条独立流
        self._env_seed_rng = np.random.default_rng(int(cfg.seed) + 100)
        self.agent = SMDPDQNAgent(
            in_channels=input_channels(cfg),
            gamma=cfg.gamma, lr=cfg.lr,
            batch_size=cfg.batch_size, target_sync_options=cfg.target_sync_options,
            warmup_options=cfg.warmup_options, lambda_aux=cfg.lambda_aux,
            grad_clip=cfg.grad_clip, eps_start=cfg.eps_start, eps_end=cfg.eps_end,
            eps_anneal_options=cfg.eps_anneal_options, capacity=cfg.capacity,
            n=self.n, aux_head=cfg.aux_head, use_gru=cfg.use_gru,
            dist_channel=cfg.dist_channel, dilated=cfg.dilated_backbone,
            dir_channel=cfg.dir_channel,
            device=cfg.device, seed=int(cfg.seed), use_cuda_graph=cfg.cuda_graph,
            compact=cfg.compact_actions, trunk_width=cfg.trunk_width)
        self.belief = BeliefState(n=self.n, max_range=cfg.lidar_max_range,
                                  scan_memo=cfg.scan_memo, use_dist=cfg.dist_channel,
                                  use_dir=cfg.dir_channel)
        self.executor = Executor(self.belief, max_option_steps=cfg.env_max_steps,
                                 lazy_replan=cfg.lazy_replan,
                                 redecide=cfg.d6_redecide,
                                 cluster_sweep=cfg.cluster_sweep)
        self.env: Optional[BamerEnv] = None
        self._rec = None           # 训练过程录制器（record_episodes=False 恒 None）
        self._fixed_maze = None    # maze_fixed 时的共享迷宫实例（懒构建）
        self._task_value_table = None   # task_shaping=True 时的全知 V* 表（懒构建）
        self.reward_fn: Callable = self._reward_full
        # 当前 stage 生效的探索规则（Hybrid 分 stage 门控；__init__ 给默认，
        # _run_stage 每 stage 重解析——显式传参点全部走这里，见 stage_rule()）
        self._rule_now: Optional[str] = self.cfg.explore_rule
        self.stage_name = "full"
        self._stage_options_budget = 0
        self._last_ckpt_at = 0
        # 实验管理（swanlab，可选）+ mini 评估簿记（种子由 master seed 派生，固定可比）
        self.monitor = build_monitor(cfg)
        self._mini_eval_seeds = [int(s) for s in np.random.default_rng(
            int(cfg.seed) + 555).integers(0, 2 ** 31 - 1, int(cfg.eval_mini_seeds))]
        self._last_eval_at = 0
        self.eval_callback = None  # 可选：接收 (options, EvalSummary)，供外部调参器使用
        # 训练簿记
        self.episodes_done = 0
        self.stage_options_done = 0
        self._episode_rows: List[dict] = []
        self._option_rows: List[dict] = []
        os.makedirs(cfg.out_dir, exist_ok=True)
        with open(os.path.join(cfg.out_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(asdict(cfg), f, ensure_ascii=False, indent=1)

    # ---------- 环境 ----------
    def _build_env(self, env_curriculum: Optional[str], stage_name: str = "stage1") -> BamerEnv:
        # 迷宫拓扑按 stage 取参（arm C 的唯一 stage 名为 "full"，归入 stage1 档）；
        # maze_fixed 时两 stage 共用同一张固定实例（课程只剩奖励切换）
        is_stage0 = stage_name == "stage0"
        braiding = self.cfg.maze_braiding_stage0 if is_stage0 else self.cfg.maze_braiding_stage1
        loops_range = self.cfg.maze_loops_stage0 if is_stage0 else self.cfg.maze_loops_stage1
        fixed_maze = None
        if self.cfg.maze_fixed is not None:
            if self._fixed_maze is None:
                self._fixed_maze = build_fixed_maze(self.cfg)
            fixed_maze = self._fixed_maze
        return BamerEnv(
            maze=fixed_maze,
            randomize=self.cfg.env_randomize, max_steps=self.cfg.env_max_steps,
            curriculum=env_curriculum,
            maze_braiding=braiding,
            maze_loops_range=tuple(loops_range) if loops_range is not None else None,
            lidar=LidarSpec(n_beams=self.cfg.lidar_n_beams,
                            max_range=self.cfg.lidar_max_range, noise_sigma=0.0),
        )

    # ---------- 奖励（D8；事件来源 info["events"] 经 executor 聚合） ----------
    def _milestones(self, events: List[object]) -> Tuple[float, Dict[str, int]]:
        """事件里程碑累计（+100 首次识别/终点发现，+cfg.reward_delivery 首次送达）。"""
        bonus = 0.0
        counts = {"identify": 0, "destination": 0, "deliver": 0}
        for ev in events:
            payload = getattr(ev, "payload", {})
            if getattr(ev, "type", None) == "ImageFeed" and payload.get("first"):
                bonus += REWARD_FIRST_IDENTIFY
                counts["identify"] += 1
            elif getattr(ev, "type", None) == "DestinationFeed" and payload.get("first"):
                bonus += REWARD_FIRST_DESTINATION
                counts["destination"] += 1
            elif getattr(ev, "type", None) == "Arrived":
                bonus += float(self.cfg.reward_delivery)
                counts["deliver"] += 1
        return bonus, counts

    def _reward_full(self, result, unknown_before: int, unknown_after: int) -> float:
        bonus, _ = self._milestones(result.events)
        return -float(result.steps) + bonus

    def _reward_search(self, result, unknown_before: int, unknown_after: int) -> float:
        """臂 A 阶段 0：全任务前半段（去掉送达里程碑）。"""
        bonus, _ = self._milestones(result.events)
        bonus -= float(self.cfg.reward_delivery) * _count_arrived(result.events)
        return -float(result.steps) + bonus

    def _reward_entropy(self, result, unknown_before: int, unknown_after: int) -> float:
        """臂 B 阶段 0：信息增益（未知墙位数精确计数，1 bit = 1 分）。"""
        return -float(result.steps) + float(unknown_before - unknown_after)

    def _task_phi(self) -> Optional[float]:
        """任务势能 Φ(s) = −V*(s)（信念位姿/携带/送达态查全知值表；缺失 None）。"""
        table = self._task_value_table
        if not table:
            return None
        b = self.belief
        ccode = 0 if b.carrying is None else (1 if b.carrying == "quyuan" else 2)
        key = (b.cell[0], b.cell[1], HEADINGS.index(b.heading), ccode,
               int("quyuan" in b.machine_delivered), int("zhaojun" in b.machine_delivered))
        v = table.get(key)
        return None if v is None else -float(v)

    def _shape_reward(self, base: float, unknown_before: int, unknown_after: int,
                      steps: int, terminated: bool) -> float:
        """势能拉势 shaping（Ng et al. 1999；SMDP 多步动作形式 Grzes 2017）。

        F = γ^τ·Φ(s') − Φ(s)，Φ = 已知墙槽位比例（信息势，确定性派生自信念账本，
        是策略可观测状态的函数）。与 TD target 的 γ^τ 折扣同构 → 最优策略不变，
        只加速学习。terminated 时 Φ(s')=0（定理严格条件）；truncated 自举继续，
        保持 Φ(s') 项。逐 episode 遥测和 ΣF = γ^T·Φ(s_T) − Φ(s_0) 有界，不可套利。
        2026-11-21 A/C 探索塌缩修复（git 历史）；默认关。
        """
        total = 2 * self.n * self.n
        phi_s = (total - unknown_before) / total
        phi_s2 = 0.0 if terminated else (total - unknown_after) / total
        return base + (math.pow(self.cfg.gamma, steps) * phi_s2 - phi_s) * self.cfg.shape_scale

    # ---------- 主循环 ----------
    def run(self, resume_from: Optional[str] = None) -> Dict[str, object]:
        """按阶段计划训练；返回汇总统计（亦写入 out_dir/summary.json）。

        resume_from：checkpoint 路径——恢复 agent/计数/环境种子流后从该阶段
        剩余预算继续（恢复语义：checkpoint 保存于 stage 边界或中期，恢复即
        重跑当前阶段剩余预算）。
        """
        t0 = time.time()
        plan = stage_plan(self.cfg)
        start_stage = 0
        if resume_from is not None:
            start_stage = self.load_checkpoint(resume_from, plan)
            self._last_eval_at = self.agent.options_seen    # 恢复后 mini 评估从当前进度重新计时
        for si, stage in enumerate(plan):
            if si < start_stage:
                continue
            self._run_stage(si, stage)
            self._save_checkpoint(stage["name"], final=True)
        summary = {
            "wall_time_sec": round(time.time() - t0, 1),
            "episodes": self.episodes_done,
            "options": self.agent.options_seen,
            "learn_steps": self.agent.learn_steps,
            "options_per_sec": round(self.agent.options_seen / max(time.time() - t0, 1e-9), 2),
            "stages": [s["name"] for s in plan],
        }
        with open(os.path.join(self.cfg.out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)
        self._flush_logs()
        self.monitor.log_summary(summary)
        self.monitor.finish()
        return summary

    def load_checkpoint(self, path: str, plan: List[dict]) -> int:
        """恢复训练状态；返回应开始的阶段下标。"""
        import torch
        ckpt = torch.load(path, weights_only=False)
        saved_cfg = ckpt["cfg"]
        for key in ("arm", "stage0_options", "stage1_options", "seed", "maze_n", "maze_fixed"):
            if saved_cfg.get(key) != getattr(self.cfg, key):
                raise ValueError(f"checkpoint 配置不匹配: {key} "
                                 f"(ckpt={saved_cfg.get(key)}, cfg={getattr(self.cfg, key)})")
        self.agent.load_state_dict(ckpt["agent"])
        self.episodes_done = int(ckpt["episodes_done"])
        self.stage_options_done = int(ckpt["stage_options_done"])
        self._env_seed_rng.bit_generator.state = ckpt["env_seed_state"]
        stage_name = str(ckpt["stage"])
        for si, stage in enumerate(plan):
            if stage["name"] == stage_name:
                return si
        return len(plan)

    def _run_stage(self, stage_idx: int, stage: dict) -> None:
        self.stage_name = stage["name"]
        self._stage_options_budget = int(stage["options"])
        self.reward_fn = {
            "full": self._reward_full, "search": self._reward_search,
            "entropy": self._reward_entropy}[stage["reward"]]
        # 分 stage 探索规则（Hybrid 门控）：stage 覆写优先，None 回落 explore_rule。
        # mini eval 走同一解析，保证评估口径与当前 stage 行为一致。
        override = self.cfg.stage0_rule if stage_idx == 0 else self.cfg.stage1_rule
        self._rule_now = self.cfg.explore_rule if override is None else override
        self.env = self._build_env(stage["env_curriculum"], stage["name"])
        # 训练过程录制（2026-12-01）：只读代理包裹 env，逐 episode 落盘轨迹。
        # 默认关闭时 _rec=None、env 原样，训练路径逐位不变。
        self._rec = None
        if self.cfg.record_episodes:
            from .recorder import TrainingRecorder
            rec_dir = self.cfg.record_dir or os.path.join(self.cfg.out_dir, "record")
            self._rec = TrainingRecorder(self.env, self.belief, rec_dir)
            self.env = self._rec
            print(f"[录制] 训练轨迹 → {self._rec.spool_path}")
        self.monitor.log_stage(stage_idx, stage["name"])
        self.stage_options_done = 0
        self._last_ckpt_at = self.agent.options_seen
        stage_start_options = self.agent.options_seen
        if stage_idx > 0:
            # 阶段切换机制（§6.2）：buffer 清空（trainer 持有 agent）+ target 重置 + ε 重启
            self.agent.begin_stage1(self.cfg.stage1_eps_restart)
            if self.cfg.stage1_lr is not None:
                self.agent.set_lr(self.cfg.stage1_lr)
        episodes_this_stage = 0
        while self.stage_options_done < self._stage_options_budget \
                and episodes_this_stage < self.cfg.max_episodes_per_stage:
            seed = int(self._env_seed_rng.integers(0, 2 ** 31 - 1))
            row = self._run_episode(seed)
            if self._rec is not None:
                self._rec.finish_episode(row)
            episodes_this_stage += 1
            self.episodes_done += 1
            self._episode_rows.append(row)
            self.monitor.log_episode(row, step=self.agent.options_seen)
            if self.cfg.smoke or self.episodes_done % 10 == 0:
                self._flush_logs()
                print(f"[{self.stage_name}] ep={self.episodes_done} seed={seed} "
                      f"options={row['options']} steps={row['steps']} r={row['reward']:.0f} "
                      f"success={row['terminated']} buf={len(self.agent.buffer)} "
                      f"eps={self.agent.epsilon():.3f}")
            if self.agent.options_seen - self._last_ckpt_at >= self.cfg.checkpoint_every_options:
                self._last_ckpt_at = self.agent.options_seen
                self._save_checkpoint(stage["name"])
            if (self.cfg.eval_every_options > 0
                    and self.agent.options_seen - self._last_eval_at >= self.cfg.eval_every_options):
                self._last_eval_at = self.agent.options_seen
                self._run_mini_eval()
        self._flush_logs()
        if stage_idx == 0 and len(stage_plan(self.cfg)) > 1:
            print(f"[课程切换] {stage['name']}({stage['reward']}) → stage1：buffer 清空、"
                  f"target 重置、ε 重启 {self.cfg.stage1_eps_restart}")

    def _run_episode(self, seed: int) -> dict:
        cfg = self.cfg
        obs, info = self.env.reset(seed=seed)
        self.belief.reset(self.n)
        self.belief.observe(obs, info)
        if cfg.task_shaping and self._task_value_table is None:
            from .eval import omniscient_value_table
            self._task_value_table = omniscient_value_table(self.env.scene)
        # 辅助头 GT（训练监督专用，环境侧特权通道）：规范形式墙线 0/1
        maze = self.env.scene.maze
        gt_south = np.asarray(maze.wall_south, dtype=np.uint8)
        gt_west = np.asarray(maze.wall_west, dtype=np.uint8)

        total_reward = 0.0
        total_steps = 0
        search_steps: Optional[int] = None
        zero_step_guard = 0
        stats_rows: List[dict] = []     # maybe_learn 返回的 {td_loss, aux_loss, total_loss}
        options_this_episode = 0
        # 探索质量诊断量（2026-11-20）：重复探索率 + 单位移动步信息增益
        total_slots = 2 * self.n * self.n
        known_start = total_slots - self.belief.ledger.unknown_count()
        move_steps = 0                  # 实际位移步（F 生效；转向/碰撞不计）
        repeat_moves = 0                # 落入已探索格的位移步
        q_rows: List[dict] = []         # 贪心前向的 Q 统计（ε-random 步缺失）

        while True:
            s = slice_channels(self.belief.tensor(use_traj=cfg.use_traj), cfg)
            mask = legal_mask(self.belief, frontier_only=cfg.frontier_mask,
                              fallback_unvisited=cfg.fallback_unvisited,
                              explore_rule=self._rule_now,
                              explore_granularity=cfg.explore_granularity)
            action = self.agent.act(s, mask)
            unknown_before = self.belief.ledger.unknown_count()
            # 本 option 开始前的已访快照：executor 执行期间每步 observe 都会把
            # 走过的格写入 visited，执行后再取会把本路径自身算作"已探索"。
            visited_before = set(self.belief.visited)

            if self._rec is not None:      # 训练过程录制：决策即录（只读）
                self._rec.begin_option(action, mask, self.agent)
            phi0 = (self._task_phi()
                    if (cfg.task_shaping and self.stage_name != "stage0") else None)
            result = self.executor.run(self.env, action)
            move_steps += max(len(result.path) - 1, 0)
            this_repeat = _repeat_moves(result.path, visited_before)
            repeat_moves += this_repeat
            if self.agent.last_q_stats is not None:
                q_rows.append(self.agent.last_q_stats)
            unknown_after = self.belief.ledger.unknown_count()

            s2 = slice_channels(self.belief.tensor(use_traj=cfg.use_traj), cfg)
            mask2 = legal_mask(self.belief, frontier_only=cfg.frontier_mask,
                               fallback_unvisited=cfg.fallback_unvisited,
                               explore_rule=self._rule_now,
                               explore_granularity=cfg.explore_granularity)
            reward = self.reward_fn(result, unknown_before, unknown_after)
            if cfg.shape_potential:
                reward = self._shape_reward(reward, unknown_before, unknown_after,
                                            result.steps, result.terminated)
            if phi0 is not None:
                phi1 = self._task_phi()
                if phi1 is not None:
                    reward += cfg.task_shaping_scale * (
                        math.pow(cfg.gamma, result.steps) * phi1 - phi0)
            # repeat 惩罚（2026-11-22 L1 降步数，用户选定路线）：落入已到访格的每个
            # 位移步额外 −repeat_penalty。episode 内路径依赖塑形（非势函数）——有意
            # 改变"同目标多路径"的排序偏好；blindspot 修复后激励前提成立（91% 余量
            # 可换效率）。默认 0 = 逐位不变。
            if cfg.repeat_penalty > 0:
                reward -= cfg.repeat_penalty * this_repeat

            if self._rec is not None:      # 训练过程录制：option 收尾（τ/奖励/结果）
                self._rec.end_option(result, reward)

            self.agent.observe(s, action, reward, s2, result.steps,
                               result.terminated, mask, mask2, gt_south, gt_west)
            # learn_every>1 时按全局 option 计数取模跳过学习步（缓冲照常写入）
            stats = (self.agent.maybe_learn()
                     if self.agent.options_seen % cfg.learn_every == 0 else None)
            self.agent.maybe_sync_target()
            if stats is not None:
                stats_rows.append(stats)

            self.belief.commit_option(result.path, result.start_cell)
            self.stage_options_done += 1
            options_this_episode += 1
            total_reward += reward
            total_steps += result.steps
            if search_steps is None and self.belief.poi_complete():
                search_steps = total_steps
            self._option_rows.append({
                "stage": self.stage_name, "episode": self.episodes_done, "seed": seed,
                "option": action, "tau": result.steps, "reward": reward,
                "success": result.success, "aborted": result.aborted,
                "invalidated": result.invalidated,
                "terminated": result.terminated, "truncated": result.truncated,
                "eps": round(self.agent.epsilon(), 4),
                "loss": round(stats_rows[-1]["total_loss"], 5) if stats_rows else "",
            })

            if result.steps == 0:
                zero_step_guard += 1     # 到位型 option 防御（掩码语义下不应出现）
                if zero_step_guard >= 8:
                    break
            else:
                zero_step_guard = 0
            if result.terminated or result.truncated:
                break
            # 阶段预算缓冲保险丝：episode 末尾自然越过预算边界即停（避免超预算长尾）
            if self.stage_options_done >= self._stage_options_budget + cfg.env_max_steps:
                break

        n = self.n

        def _mean(key: str):
            return round(sum(s[key] for s in stats_rows) / len(stats_rows), 5) if stats_rows else ""

        known_gain = (total_slots - self.belief.ledger.unknown_count()) - known_start
        return {
            "stage": self.stage_name, "episode": self.episodes_done, "seed": seed,
            "options": options_this_episode, "steps": total_steps,
            "reward": round(total_reward, 1),
            "terminated": bool(result.terminated), "truncated": bool(result.truncated),
            "search_steps": search_steps,
            "explored_ratio": round(len(self.belief.visited) / (n * n), 4),
            "wall_knowledge": round(1.0 - unknown_after / (2 * n * n), 4),
            "move_steps": move_steps,
            "repeat_ratio": round(repeat_moves / move_steps, 4) if move_steps else "",
            "info_gain_per_move": round(known_gain / move_steps, 4) if move_steps else "",
            "mean_loss": _mean("total_loss"),
            "td_loss": _mean("td_loss"),
            "aux_loss": _mean("aux_loss"),
            "q_mean": round(sum(q["q_mean"] for q in q_rows) / len(q_rows), 3) if q_rows else "",
            "q_max": round(max(q["q_max"] for q in q_rows), 3) if q_rows else "",
            "buffer": len(self.agent.buffer),
            "epsilon": round(self.agent.epsilon(), 4),
        }

    # ---------- 训练中 mini 评估（greedy 只读，不写 buffer、不占训练种子流） ----------
    def _mini_eval_env_factory(self) -> BamerEnv:
        # mini 套件恒用 stage1 拓扑：跨阶段/跨臂曲线可比（held-out 语义）
        return self._build_env(None, "stage1")

    def _run_mini_eval(self) -> None:
        from .eval import evaluate

        summary = evaluate(self.agent, self._mini_eval_env_factory, self._mini_eval_seeds,
                           self.belief, self.executor, suite="mini",
                           frontier_only=self.cfg.frontier_mask,
                           fallback_unvisited=self.cfg.fallback_unvisited,
                           explore_rule=self._rule_now,
                           explore_granularity=self.cfg.explore_granularity,
                           channel_keep=self.cfg.channel_keep,
                           use_traj=self.cfg.use_traj)
        self.monitor.log_eval({
            "success_rate": summary.success_rate,
            "mean_total_steps": summary.mean_total_steps,
            "mean_search_steps": summary.mean_search_steps,
            "mean_options": summary.mean_options,
            "mean_explored_ratio": summary.mean_explored_ratio,
            "mean_wall_knowledge_ratio": summary.mean_wall_knowledge_ratio,
        }, step=self.agent.options_seen)
        print(f"[mini eval] options={self.agent.options_seen} "
              f"success={summary.success_rate:.2f} "
              f"explored={summary.mean_explored_ratio:.2%} "
              f"steps={summary.mean_total_steps if summary.mean_total_steps is not None else '-'}")
        if self._rec is not None:          # 录制开启时 mini-eval 结果落盘（曲线打点）
            self._rec.log_mini_eval(self.agent.options_seen, summary)
        if self.eval_callback is not None:
            self.eval_callback(self.agent.options_seen, summary)
        return summary

    # ---------- 产物 ----------
    def _save_checkpoint(self, stage: str, final: bool = False) -> None:
        import torch
        name = f"checkpoint_{stage}_final.pt" if final else \
            f"checkpoint_{stage}_{self.agent.options_seen}.pt"
        path = os.path.join(self.cfg.out_dir, name)
        torch.save({"cfg": asdict(self.cfg), "stage": stage,
                    "episodes_done": self.episodes_done,
                    "stage_options_done": self.stage_options_done,
                    "env_seed_state": self._env_seed_rng.bit_generator.state,
                    "agent": self.agent.state_dict()}, path)
        # 只保留最近 3 个中期 checkpoint（final 除外）
        if not final:
            self._prune_checkpoints(stage)

    def _prune_checkpoints(self, stage: str, keep: int = 3) -> None:
        import glob
        prefix = os.path.join(self.cfg.out_dir, f"checkpoint_{stage}_")
        mids = sorted(p for p in glob.glob(prefix + "*.pt") if not p.endswith("_final.pt"))
        for p in mids[:-keep]:
            os.remove(p)

    def _flush_logs(self) -> None:
        self._write_csv("episodes.csv", self._episode_rows)
        self._write_csv("options.csv", self._option_rows)
        self._episode_rows.clear()
        self._option_rows.clear()

    def _write_csv(self, name: str, rows: List[dict]) -> None:
        """增量写 CSV（追加；文件头仅在新建时写入）。"""
        if not rows:
            return
        path = os.path.join(self.cfg.out_dir, name)
        new_file = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if new_file:
                writer.writeheader()
            writer.writerows(rows)


def _count_arrived(events: List[object]) -> int:
    return sum(1 for ev in events if getattr(ev, "type", None) == "Arrived")


def _repeat_moves(path: List[Tuple[int, int]], visited: Set[Tuple[int, int]]) -> int:
    """重复探索步数：本 option 实际位移落入已探索格的次数（纯函数，供单测）。

    path 含起点且只记真实位移（碰撞不入列）；visited 为本 option 开始前的
    信念已访集——BFS 路径自身无环，option 内重复不存在，无需逐步更新。
    """
    return sum(1 for c in path[1:] if c in visited)
