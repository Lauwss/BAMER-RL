# 环境与接口契约

本文描述当前代码的任务、观测、动作、奖励和记录接口。算法和训练流程见 [算法设计](rl_algorithm_design.md)，运行命令见 [项目 README](../README.md)。实现与本文不一致时，以对应源码和测试为准。

## 1. 任务与场景

机器鼠从 `(0, 0)` 出发，初始朝北，在 16×16 迷宫中寻找两台状态机和两个终点，并将状态机送到对应终点。坐标使用 `(x, y)`，`x` 向右、`y` 向上；朝向依次为北、东、南、西。

| 固定官方场景 | 坐标 | 送达目标 |
| --- | --- | --- |
| 屈原 | `(7, 11)` | 楚国 `(8, 8)` |
| 昭君 | `(2, 9)` | 西汉 `(7, 7)` |

随机场景可改变迷宫及机器布点，具体由 `BamerEnv` 的 `randomize`、迷宫参数和 reset 的 `options` 决定。场景真值由环境持有；策略通过雷达、位姿和交互反馈构建信念，而不直接读取完整迷宫和目标位置。当前默认识别器根据图像资产引用映射标签，是 GT 占位，并非真实视觉识别结果；可选 CNN 及其使用条件见 [识别模块说明](../recognition/README.md)。

## 2. 环境 API

`bamer_env.env.BamerEnv` 实现 Gymnasium 接口：

```python
from bamer_env.env import BamerEnv
from bamer_mouse.lidar import LidarSpec

env = BamerEnv(max_steps=600, lidar=LidarSpec(n_beams=180, max_range=2.0))
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(0)
env.close()
```

`action_space` 为 `Discrete(4)`，依次是前进 `F`、左转 `TL`、右转 `TR`、后转 `TB`。每个原语计 1 步，包括转向和碰撞。前进遇墙时位置不变，产生碰撞事件。

`obs` 是字典，包含 `cell`（`y * n + x`）、`heading`、`identified` 和 `delivered`；雷达量测和事件放在 `info` 中。网络的信念张量由算法侧另行构建，并非 `env` 直接返回的观测。

完整任务中，两台机器全部送达时 `terminated=True`；未完成任务且达到 `max_steps` 时 `truncated=True`。搜索预训练使用 `curriculum="search"`：两个机器和两个终点均已定位时终止，拾取、派送等环境事件仍照常发生。碰撞本身不终止任务。

## 3. 雷达与事件

环境默认不启用雷达；传入 `LidarSpec` 才会在 reset 和每步后扫描。正式配置使用 180 束、360°、量程 2.0 格，训练和评估默认无噪声。`info` 中的 `ranges`、`angles`、`points` 按束对应；无回波使用 `NaN`。雷达随机流由环境 reset 种子派生。

| 事件 | 含义 |
| --- | --- |
| `Reported` | 上报机器鼠当前位置。 |
| `ImageFeed` | 进入状态机格时下发图像引用及事件信息。 |
| `Pickup` | 空手进入未送达的状态机格，自动拾取。 |
| `DestinationFeed` | 进入终点格，发现对应终点。 |
| `Arrived` | 携带机器进入其映射终点，自动完成派送。 |
| `Collision` | 前进遇墙。 |
| `TaskComplete` | 全部派送完成。 |
| `Timeout` | 未完成任务且到达步数上限。 |

同格停留或原地转向不重复触发进入事件；离开再进入可再次收到图像反馈。一次只能携带一台机器：如果识别时手上已有其他机器，只识别，之后可返回拾取；已送达机器不会重复拾取。

## 4. 信念与高层动作

`BeliefState` 默认在决策边界生成 `uint8` 信念张量，形状为 `(17, 16, 16)`。通道依次包括 4 个方向墙位、4 个位姿、2 台机器、2 个终点、2 个携带状态、2 个轨迹信息和 1 个距离场。墙位编码为未知 0、已知无墙 1、有墙 2；距离场由已知开放边界计算，网络侧做归一化。`channel_keep` 可以显式裁剪通道，因此具体通道数以配置为准。

高层动作共 259 个：256 个逐格 `Explore` 目标、两个 `Pick` 和一个 `Deliver`。合法掩码根据可达性、目标知识和携带状态生成；非法动作不参与选择和 dueling 合法动作均值。`frontier_mask`、`fallback_unvisited` 和 `explore_rule` 会进一步限制探索候选；官方展示配置使用 `nearest_top3`。

执行器在已知开放边界上规划 `(格, 朝向)` 路径，展开为低层原语；默认开启路径缓存，账本变化时重规划。到达目标、不可达、环境终止或达到选项步数上限时交还控制权。可选 `d6_redecide` 会在探索目标的信息前提失效时提前中止；默认关闭。

## 5. 奖励与时间语义

`BamerEnv.step()` 默认返回 `-1` 的每步占位奖励。训练器按 option 内的低层步数和事件另算奖励：每步 −1、首次识别 +100、首次发现终点 +100、送达默认 +300；碰撞和超时没有额外奖励项。搜索预训练阶段不计送达奖励。`reward_delivery` 可配置，详见 `TrainConfig`。

一个 option 的奖励为其执行期间的步代价与里程碑奖励之和；学习目标使用 `γ^τ`，其中 `τ` 是 option 实际低层步数。真实终止不自举；时间上限截断继续按非终止处理。当前没有辅助补墙头或额外奖励塑形。

## 6. 文件与边界

- `bamer_mouse.dataio.EpisodeRecord` 保存 `<基名>.npz` 数值数组及 `<基名>.json` 元数据和事件；传感器缺失以掩码和空数组或 `NaN` 表达。
- 训练写入 `config.json`、`episodes.csv`、`options.csv`、`summary.json` 与 checkpoint；开启录制时还有 `record/`。这些运行产物默认由 `.gitignore` 排除。
- `tools/record_demo.py` 读取仓库内展示 checkpoint，生成被忽略的 `demo/demo_data.js`；训练回放由 `tools/export_train_demo.py` 生成 `demo/train_data/`。
- `assets/models/official_demo_157.pt` 是保留的展示模型。旧的辅助头、簇探索和四动作实验接口不再支持。

修改接口时应同步更新本文、调用方和相关测试。项目历史以 Git 提交记录为准。
