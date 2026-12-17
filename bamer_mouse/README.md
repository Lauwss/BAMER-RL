# bamer_mouse — 机器鼠运动学与传感层

机器鼠物理与传感器仿真：位姿与运动原语、激光雷达、点云/占据栅格、数据 IO、摄像头识别接口。本包不 import `bamer_env`，墙体查询通过回调 `wall_query(x, y, direction) -> bool` 注入，便于独立测试与跨平台移植。

## 模块

| 模块 | 内容 |
|---|---|
| `kinematics.py` | `Pose` 位姿、原语 `{F, TL, TR, TB}`、碰撞判定 `try_move`、动画插值 `interpolate`（单位：格） |
| `lidar.py` | `LidarSpec`（默认 360° / 180 束 / 2.0 格 / 噪声关）、DDA raycast、`Lidar.scan`（机体系输出，NaN = 无回波） |
| `pointcloud.py` | 极坐标 → 机体系 → 世界系坐标链、局部占据栅格 `occupancy_grid`（仅凭量测复算）、可视化 |
| `dataio.py` | `EpisodeRecord`（meta + 逐步）、npz/json 读写、迷宫哈希 |
| `camera.py` | `Classifier` 可插拔协议、`GTPassthroughClassifier` 占位、`CameraUnit` 识别流水线 |

## 用法示例

```python
from bamer_env import Maze
from bamer_mouse import Lidar, LidarSpec, pose_at, occupancy_grid, try_move

maze = Maze.default()
lidar = Lidar(LidarSpec(), seed=0)
pose = pose_at((2, 11), "N")
scan = lidar.scan(maze.has_wall, pose)          # ranges / angles / hit_xy
grid = occupancy_grid(scan.ranges, scan.angles, pose, LidarSpec().max_range, ego=True)
out = try_move(pose, "F", maze.has_wall)        # out.moved / out.direction
```

接入环境：

```python
from bamer_env import BamerEnv
from bamer_mouse import LidarSpec

env = BamerEnv(lidar=LidarSpec())
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(0)
# info["ranges"] / info["angles"] / info["points"]
```

## 雷达默认参数

- 视场角 360°，180 束（2°/束），量程 2.0 格，默认无噪声（开启时 σ=0.02 格）
- 安装于鼠体中心，每步结束时在格中心扫描
- 无回波：`ranges[i] = NaN`，点云对应行 `NaN`

## 测试

```bash
python tests/test_kinematics.py
python tests/test_lidar.py
python tests/test_pointcloud.py
python tests/test_dataio.py
python tests/test_camera.py
```

几何与传感器接口约定见 [docs/contract_v1.md](../docs/contract_v1.md)。
