# 算法与训练设计

BAMER-RL 使用信念地图、分层 option 和 Dueling Double DQN 完成迷宫探索与派送。本文介绍当前归档版本的实现；环境与事件约定见 [接口契约](contract_v1.md)，安装和运行入口见 [项目 README](../README.md)。

## 1. 决策流程

```text
环境位姿、雷达和事件 → 信念账本 → 信念张量与合法动作掩码
    → Dueling Double DQN 选择 option → BFS 执行器展开低层动作
    → 环境反馈与账本更新 → option 转移写入经验池
```

高层只在 option 边界决策，执行器将探索、拾取或派送目标展开成若干前进和转向动作。一次 option 跨越 `τ` 个低层步，属于半马尔可夫时间尺度。默认执行到达目标或中止后再决策；`d6_redecide` 是默认关闭的探索前提失效中止选项。

## 2. 信念、动作和执行

`algo/belief.py` 根据雷达和交互反馈维护墙位、访问轨迹、机器/终点知识及携带状态；默认张量有 17 个通道。未知边界不作为开放道路，距离场和可达性从当前信念派生。策略不直接读取环境的完整墙图或目标坐标。图像识别默认使用资产引用的 GT 占位映射，因此本项目的轨迹成绩不能当作真实图像分类性能。

`algo/actions.py` 将动作编码为 256 个逐格探索目标、2 个拾取目标和 1 个派送目标。掩码排除非法动作；可配置的 frontier、未访问格回退和探索规则进一步选择候选。固定官方图配置采用 `nearest_top3`，即保留最近三个候选供网络选择。实际候选不足三个时以可用集合为准。

`algo/executor.py` 在 `(格, 朝向)` 状态空间搜索路径，转向和前进均计成本。默认使用缓存路径并在账本变化时重规划；环境事件和低层步数由执行结果带回训练器。当前不提供前沿簇、扫簇或四动作精简模式。

## 3. 网络与学习

`algo/network.py` 使用卷积主干、逐格 Explore 头、池化的 Pick/Deliver 头和状态价值头，组成 dueling 价值估计。对合法动作计算优势均值，非法动作不参与选择。默认主干宽度为 16；距离通道在网络前向时归一化。

经验池保存信念、动作、累计奖励、下一信念、持续时间、终止标记和两端合法掩码。Double DQN 用在线网络选下一动作、目标网络估值：

```text
y = R + γ^τ × (1 − terminated) × Q_target(s′, argmax_legal Q_online(s′, ·))
```

训练使用 TD 均方误差、梯度裁剪、目标网络同步和 ε-greedy 探索。超时截断仍允许自举。辅助头、GT 补墙监督和额外奖励塑形已移除；为兼容历史日志，`aux_loss` 字段仍存在且为 0。`cuda_graph` 历史配置目前回退为 eager，不表示启用了图捕获加速。

## 4. 两阶段课程

项目选用搜索预训练后进行完整任务训练：

| 阶段 | 环境与奖励 | 结束条件 |
| --- | --- | --- |
| `stage0` | 搜索课程：每步 −1，首次识别和发现终点各 +100，不计送达奖励 | 四个 POI 均已定位或达到环境步数上限；训练阶段还受 option 预算约束 |
| `stage1` | 完整任务：保留上述奖励，送达默认每台 +300 | 两台机器送达或达到环境步数上限；训练阶段还受 option 预算约束 |

阶段切换保留在线网络权重，清空经验池并同步目标网络，然后将 ε 重启为 `stage1_eps_restart`；可选调整阶段 1 学习率。训练以完整 episode 为单位检查阶段预算，因此实际 option 数可能超过配置值。冒烟配置将 `stage0_options` 设为 0，仅快速检查后续流程。

| 配置 | 场景 | 阶段预算 | 每集上限 | 探索规则 |
| --- | --- | --- | --- | --- |
| `algo/configs/official_fixed.yaml` | 官方固定图与固定布点 | 2,500 + 7,500 options | 600 步 | `nearest_top3` |
| `algo/configs/standard_v1.yaml` | 随机迷宫与布点 | 默认 15,000 + 45,000 options | 1,500 步 | 默认 `nearest` |

固定图基础配置使用 `gamma=0.999`、`lr=1e-4`、`batch_size=64`、`learn_every=2`、`target_sync_options=1000`；具体值以 YAML 和 `TrainConfig` 为准。两阶段方法是项目实验中选定的归档方案，并不构成对所有场景或参数的全局最优证明。

## 5. 自动调参与展示模型

`tools/tune.py` 使用 Optuna TPE 搜索学习率、阶段 1 探索率和目标网络同步间隔。默认对每组参数依次运行训练 seed 0、1、2，使用固定评估 seed；阶段 1 的评估刷新时保存该 seed 的最佳 checkpoint。每跑完一个 seed，MedianPruner 可根据已有实验剪枝。失败轨迹按 `env_max_steps + 1` 计入评分，完整 trial 的目标是各 seed 最佳分数的均值。

运行示例：

```bash
python tools/tune.py --config algo/configs/official_fixed.yaml --trials 20
python tools/record_demo.py
```

SQLite study 保存在输出目录，`--trials` 是本次新增次数；变更配置或种子应使用新 study。展示模型 `assets/models/official_demo_157.pt` 来自固定图调参的单次最佳：训练 seed 0、约 6,069 options，评估 157 步，其中搜索 120、派送 37，共 26 个 option。它经过固定图和多次评估选择，不代表独立测试或多 seed 的稳定成绩。

## 6. 评估与复现

`tools/train.py --eval` 加载 checkpoint，按配置使用固定的评估种子套件进行贪心评估；`tools/eval_rule_baseline.py` 提供规则基线。应分别报告官方固定图和 held-out 随机图的成功率、总步数、搜索步数和派送步数。均值只统计相应可用的成功轨迹时，应同时报告失败数量，避免误读。

`algo/eval.py` 的全知 BFS 参考可读取环境真值，仅用于评估，不输入策略；它按相同移动、转向、自动拾取和派送语义计算已知全图下的最短步数。官方固定图的参考值为 68 步，与策略之间的差距不能直接解释为可在未知地图条件下消除的差距。

训练 checkpoint 保存网络、优化器、计数器和环境种子流，但**不保存经验池**。当前恢复流程还会重新初始化当前阶段的计数和阶段环境，因此 `--resume` 不等同于无缝恢复中断时的训练轨迹或剩余预算；需要严格复现实验时应记录完整配置和训练 seed，并从头运行。CPU 同种子测试可严格复现；GPU 结果可能受运行环境影响。

运行 `python tests/run_tests.py` 可执行项目内置回归；评估展示模型可运行：

```bash
python tools/train.py --config algo/configs/official_fixed.yaml \
    --eval assets/models/official_demo_157.pt --eval-seeds 1
```
