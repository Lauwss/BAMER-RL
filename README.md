# BAMER-RL

**BAMER**（**B**elief-based **A**utonomous **M**aze **E**xploration and **R**escue）是一个 16×16 迷宫机器鼠探索与派送任务的强化学习项目：机器鼠在未知迷宫中依靠激光雷达、自身位姿与状态机交互事件，自主探索并识别两台状态机（屈原 / 昭君）及两个终点（楚国 / 西汉），完成拾取与派送，以「搜寻 + 派送」的总步数（转向计步）为优化目标。

项目包含完整的仿真环境、传感器模型、分层选项式 DQN 算法、训练/评估工具、逐步录制与前端可视化演示。

**项目状态：已结档，进入维护阶段。** 后续以问题修复、依赖兼容和必要的验证为主；历史开发过程可查阅 Git 提交记录。

---

## 功能特性

- **Gymnasium 仿真环境**：16×16 迷宫、固定/随机场景、状态机交互事件、任务终止与超时语义
- **机器鼠传感层**：运动学原语 `{F, TL, TR, TB}`、180 束 360° 激光雷达、点云与占据栅格、数据 IO
- **分层 RL 算法**：SMDP option 边界决策（Explore 目标 / Pick / Deliver），(格, 朝向) 1024 态 BFS 确定性执行器，Dueling Double DQN
- **信念地图**：仅由传感器与事件派生的 17 通道信念张量（墙位 / 位姿 / POI / 携带 / 轨迹 / 距离场），严格信息封闭
- **多种探索规则**：`nearest`、`nearest_band`、`nearest_top3`、`nearest_top5`、`unvisited`、自由排序
- **评估体系**：held-out 随机图与官方固定图两套评估、全知最短路径参照、零参数规则 baseline
- **可视化演示**：`demo/index.html` 贪心策略逐步回放（含全图最优路径对照），`demo/train.html` 训练过程回放（曲线 + episode 逐步回放）

---

## 项目结构

```
BAMER-RL/
├── bamer_env/                 # 环境层：迷宫/场景/交互/Env 封装/渲染/动画
│   ├── default_maze.json      # 官方 2022 东北大会 Fresher 赛图底图
│   ├── default_maze_ppt.json  # 带 13 处开口的最终赛图（Maze.default()）
│   ├── maze.py / scene.py / env.py / interaction.py / viewer.py / render.py
├── bamer_mouse/               # 机器鼠层：运动学/激光雷达/点云/数据IO/摄像头识别接口
├── algo/                      # 算法层
│   ├── actions.py             # 高层动作空间 / 合法掩码 / 探索规则
│   ├── belief.py              # 探测账本 + 信念张量 + 距离场
│   ├── executor.py            # 确定性 option 执行器（1024 态 BFS）
│   ├── network.py / agent.py  # FCQN 网络 / SMDP Dueling DQN
│   ├── replay.py / trainer.py # 经验回放 / 训练循环与课程
│   ├── eval.py                # 评估协议 + 全知参照/最优路径/值表
│   ├── recorder.py / monitor.py
│   └── configs/               # 训练与评估配置
├── tools/
│   ├── train.py               # 训练 / 评估入口
│   ├── eval_rule_baseline.py  # 零参数规则 baseline
│   ├── record_demo.py         # 评估演示录制 → demo/demo_data.js
│   ├── export_train_demo.py   # 训练过程数据导出 → demo/train_data/
│   └── test_scene.py          # 场景验收与渲染
├── tests/                     # 单元与集成测试
├── demo/                      # 前端演示（index.html / train.html / player.js）
├── recognition/               # 可选 CNN 图像识别器及独立评估演示
├── docs/                      # 接口契约、算法设计与场景图
├── assets/images/             # 状态机/终点图像资源
├── environment.yml            # conda 环境定义
└── requirements.txt           # Python 依赖
```

---

## 环境安装

推荐 Python 3.11（conda 环境名 `BAMER`）：

```bash
conda env create -f environment.yml
conda activate BAMER
```

PyTorch CUDA 版本需从官方源安装（见 `requirements.txt` 注释）：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

无 GPU 也可运行（默认自动选择 `cpu`；CUDA Graph 等 GPU 特性自动跳过/回退）。

归档版本使用两阶段课程：先进行搜索预训练，再进行完整任务训练；这是项目实验中选定的最终训练方法。归档版本移除了其他课程对照、奖励塑形和辅助头；`cuda_graph` 历史配置目前回退为 eager 执行。

---

## 快速开始

### 1. 场景检查与渲染

```bash
python tools/test_scene.py          # 默认场景校验 + 渲染 docs/assets/scene_default.png
```

### 2. 训练

```bash
# 冒烟级（分钟级，验证训练管线）
python tools/train.py --config algo/configs/smoke.yaml

# 随机图标准配方（held-out 100 seeds 参考：100% / 461.7 步）
python tools/train.py --config algo/configs/standard_v1.yaml

# 官方固定图主模型（全 17 通道 + nearest_top3 + 固定布点 + 上限 600 + 10K options）
python tools/train.py --config algo/configs/official_fixed.yaml
```

训练产物默认写入配置中的 `out_dir`（`algo/runs/<exp>/`，已 `.gitignore`）：checkpoint、`episodes.csv`、`options.csv`、`summary.json`、`config.json`。

### 3. 评估

```bash
python tools/train.py --config algo/configs/official_fixed.yaml \
    --eval algo/runs/official_fixed/checkpoint_stage1_final.pt --eval-seeds 10

# 零参数规则 baseline（同评估口径）
python tools/eval_rule_baseline.py --config algo/configs/standard_v1.yaml --official
```

### 4. 前端演示

演示数据为生成产物（已 `.gitignore`），首次使用或重新生成：

```bash
# 训练过程可视化数据（带录制训练 → 导出）
python tools/train.py --config algo/configs/official_fixed.yaml --record-episodes --out-dir algo/runs/official_fixed_record
python tools/export_train_demo.py --run algo/runs/official_fixed_record

# 策略评估演示数据（使用仓库内的展示模型，无需重新训练）
python tools/record_demo.py
```

然后直接双击打开：

- `demo/index.html` — 策略演示：官方固定图（含全图已知最优路径 68 步对照）+ 随机地图 ×10
- `demo/train.html` — 训练过程回放：默认显示贪心 mini-eval 曲线，可切换训练指标，支持 episode 逐步/加速/连续播放

### 5. 测试

```bash
python tests/run_tests.py           # 内置测试运行器（无需 pytest）
# 或（安装 pytest 后）
pytest -q
```

---

## 任务与接口约定

### 场景（官方固定图）

| 要素 | 坐标 / 说明 |
|---|---|
| 迷宫 | 16×16，起点 (0,0)，初始朝北 |
| 状态机·屈原 | (7, 11) → 送往楚国 (8, 8) |
| 状态机·昭君 | (2, 9) → 送往西汉 (7, 7) |
| 任务 | 识别两台状态机并送达对应终点；进入状态机格且空手自动拾取，进入携带机器的对应终点自动派送 |

- **运动原语**：`F`（前进一格）、`TL` / `TR`（左/右转 90°）、`TB`（后转 180°）；每个原语（含转向、碰撞）都计 1 步。
- **激光雷达**：360°、180 束（2°/束）、量程 2.0 格、默认无噪声；在格中心扫描。
- **信息封闭**：智能体只能使用自身位姿、雷达量测与交互事件；不能直接读取场景真值（地图、状态机/终点位置）。
- **奖励（训练）**：每低层步 −1；首次识别 +100/台；首次发现终点 +100/个；送达 +300/台；碰撞/超时无额外惩罚（超时仅以步数成本封顶截断）。
- **观测（智能体输入）**：默认 17 通道信念张量（4 墙位 + 4 位姿 + 2 状态机 + 2 终点 + 2 携带 + 2 轨迹 + 1 距离场），`uint8`，形状 `(C, 16, 16)`。
- **高层动作空间（259）**：256 个 Explore 目标格 + 2 个 Pick（屈原/昭君）+ 1 个 Deliver；合法掩码随时间动态生成。

---

## 配置文件

| 配置 | 用途 |
|---|---|
| `algo/configs/standard_v1.yaml` | 随机图标准配方（3 通道历史可显式设 `channel_keep: [12,13,16]` 复现） |
| `algo/configs/official_fixed.yaml` | 官方固定图主模型（全 17 通道 + `nearest_top3` + cap600 + 10K options） |
| `algo/configs/demo.yaml` | 演示评估配置（固定官方图 + 随机图套件，全 17 通道 + `nearest_top3`） |
| `algo/configs/smoke.yaml` | 冒烟测试配置 |

当前默认值：`channel_keep=None`（全 17 通道）、`trunk_width=16`（w16）、`dist_channel=True`、`dilated_backbone=False`、`explore_rule="nearest"`（固定官方图主配置显式使用 `nearest_top3`）。

---

## 当前参考结果

| 设置 | 结果 |
|---|---|
| 官方固定图展示模型（调参选出的单次最佳） | **157 步**（搜寻 120 + 派送 37，26 options）；训练 seed 0，约 6069 options |
| 官方固定图原配置历史结果（cap600，10K options） | 100% / 230 步（搜寻 189 + 派送 41，40 options） |
| 官方固定图零参数规则 baseline（`nearest`） | 100% / 412 步（搜寻 396 + 派送 16） |
| 官方固定图全知最短路径（全图已知参照） | 68 步 |
| 随机图 held-out 100 seeds（`standard_v1.yaml` 60k options） | 100% / 461.7 步 |

---

## 文档

- [docs/contract_v1.md](docs/contract_v1.md) — 环境/传感器/事件/观测/动作/奖励/数据格式接口契约
- [docs/rl_algorithm_design.md](docs/rl_algorithm_design.md) — RL 算法与信念表示设计
- [recognition/README.md](recognition/README.md) — 可选图像识别器及评估演示
- 场景图：[docs/assets/scene_default.png](docs/assets/scene_default.png)

---

## 说明

- 算法流程默认使用 GT 直通占位；`recognition/` 提供可选 CNN 分类器，需显式接入，不能将 GT 直通视为图像识别成绩。
- `demo/demo_data.js` 与 `demo/train_data/` 为生成产物，不纳入版本控制。
- 训练默认在 CPU/GPU 自动选择；正式规模训练建议使用 CUDA GPU。

### 自动超参数搜索

在 BAMER 环境中安装 `optuna==5.1.0` 后运行：

```powershell
conda run --no-capture-output -n BAMER python tools/tune.py --config algo/configs/official_fixed.yaml --trials 20
```

使用 TPE 搜索参数，默认使用训练 seed 0、1、2 和固定评估 seed。阶段 1 评估改善时保存 checkpoint_best_final.pt 及 best_metrics.json；按各 seed 最佳评估分数的均值排名，失败轨迹记为 env_max_steps + 1。完成一个 seed 后可剪枝，先完整运行 5 组。SQLite study 可恢复；--trials 是新增试验数。更改配置或种子须使用新的 --study-name。选择最佳 checkpoint 会产生评估集选择偏差，最终需在独立评估集复核。

搜索范围：`lr` 以对数尺度取 5e-5～2e-4，`stage1_eps_restart` 取 0.01～0.10，`target_sync_options` 从 500、1000、2000 中选择。157 步展示模型来自第 8 组、训练 seed 0：`lr=0.0001533464423375252`、`stage1_eps_restart=0.037415239225603365`、`target_sync_options=1000`，训练预算为 stage0 2500、stage1 7500 options，约 6069 options 时评估达到 157 步。模型位于 `assets/models/official_demo_157.pt`，运行 `python tools/record_demo.py` 生成演示数据后打开 `demo/index.html`。这是针对固定图挑选的单次结果，不代表多 seed 稳定表现或随机地图泛化能力。
