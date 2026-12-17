# bamer_env — 迷宫环境与场景层

16×16 迷宫仿真环境：场景构建、状态机交互协议、Gymnasium 封装与渲染/动画。

## 场景接口

```python
from bamer_env import Maze, build_scene, render_scene

# 默认场景：官方迷宫 + 固定状态机 屈原(7,11)/昭君(2,9) + 终点 楚国(8,8)/西汉(7,7)
scene = build_scene()

# 自定义三大接口
scene = build_scene(
    maze=Maze.load("my_maze.json"),              # 或 Maze.random_maze(seed=42, braiding=0.1)
    state_machines={"quyuan": (7, 11), "zhaojun": (2, 9)},
    destinations={"chuguo": (8, 8), "xihan": (7, 7)},
    start=(0, 0),
)
scene.validate()   # 坐标范围与任务点可达性校验
render_scene(scene, save_path="docs/assets/scene_default.png")
```

- 坐标：x 向右、y 向上，范围 0~15；起点 (0,0) 在左下角，朝北。
- 迷宫允许存在与任务无关的封闭区域；校验只要求起点、状态机、终点互相可达。
- 渲染图标位于 [`assets/images/`](../assets/images/)。

## Gymnasium 环境

```python
from bamer_env import BamerEnv
from bamer_mouse import LidarSpec

env = BamerEnv()                         # 默认固定官方场景（不接雷达时无传感器观测）
env = BamerEnv(randomize=True,           # 每集随机迷宫 + 随机布点
               lidar=LidarSpec())        # 接通 180 束 / 360° / 2.0 格雷达
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(0)   # 0=F, 1=TL, 2=TR, 3=TB

# 运行时注入场景（不修改代码）
env.reset(options={"state_machines": {"quyuan": (7, 11), "zhaojun": (2, 9)}})
```

### 观测与信息字段

- `obs`：占位 Dict（`cell = y*n+x`、`heading`、`identified`、`delivered`），只含机器鼠自身状态与交互反馈。
- `info`：`steps`、`events`，以及接通雷达后的 `ranges` / `angles` / `points`。
- 场景真值（地图、状态机/终点位置）仅保留在 `env.scene` 供环境侧与评估侧使用；算法输入不得读取。
- 步数：每个动作恰计 1 步（含旋转与碰撞）；`terminated` = 两台机器全部送达；`truncated` = 达到 `max_steps`。

### 交互事件

`Reported`（每步位置上报）、`ImageFeed`（进入状态机格，下发人物图像）、`Pickup`（空手进入未送达状态机格自动拾取）、`DestinationFeed`（进入终点格发现终点）、`Arrived`（携带机器到达映射终点自动派送）、`Collision`（前进遇墙）、`TaskComplete`（全部送达）、`Timeout`（达到步数上限）。

交互规则：
- 进入状态机所在格且空手且该机器未送达 → 识别并自动拾取（单机负载）。
- 携带机器进入其映射终点 → 自动派送；未携带时仅发现终点。
- 碰撞与超时无额外惩罚，仅计步数成本。

## 文件说明

| 文件 | 内容 |
|---|---|
| `maze.py` | `Maze` 数据模型：墙线存储、`has_wall`、连通性、随机迷宫生成、序列化 |
| `scene.py` | `Scene` / `build_scene`：迷宫 / 状态机 / 终点接口与校验 |
| `interaction.py` | 状态机双向交互协议、事件与识别/拾取/派送簿记 |
| `env.py` | Gymnasium `BamerEnv`：reset/step、随机化、选项注入 |
| `viewer.py` | 逐帧动画 / 步数 HUD / 识别图像面板 / 点云叠加 |
| `render.py` | 静态场景渲染（墙线、图标、起点箭头） |
| `default_maze.json` | 官方 2022 东北大会 Fresher 赛图底图 |
| `default_maze_ppt.json` | 含 13 处开口的最终赛图（`Maze.default()`） |

## 测试

```bash
python tools/test_scene.py
python tests/test_env.py
python tests/test_interaction.py
python tests/test_env_sensor.py
```
