# BAMER 前端演示

**打开方式**：直接双击 HTML 文件即可（自包含，无需服务器）；或

```bash
python -m http.server 8000 --directory demo
# 浏览器访问 http://localhost:8000/
```

## 页面

- `index.html` — 策略评估演示（全 17 通道 `nearest_top3` 固定场景模型）
  - ① 固定官方图：固定布点 屈原(7,11) / 昭君(2,9) / 楚国(8,8) / 西汉(7,7)，确定性轨迹 **157 步**；橙色虚线叠加全图已知最优路径 68 步对照
  - ② 随机地图 ×10：held-out 协议同款随机图，固定图模型泛化对照
- `train.html` — 训练过程回放
  - 总览曲线默认显示贪心 mini-eval（ε=0）的平均步数与成功率；可切换训练集步数/奖励/滚动成功率/ε/td_loss
  - 全部 episodes 条带 + 逐 episode 逐步回放（含连续播放、加速、整段定速、GT 对照）
- `player.js` — 两页共用的迷宫解码与渲染模块

## 数据生成

演示数据为生成产物（已 `.gitignore`），可随时重录：

```bash
# 评估演示数据（demo/demo_data.js）
python tools/record_demo.py

# 训练过程数据（demo/train_data/）
python tools/train.py --config algo/configs/official_fixed.yaml --record-episodes --out-dir algo/runs/official_fixed_record
python tools/export_train_demo.py --run algo/runs/official_fixed_record
```

`record_demo.py` 默认读取 `algo/configs/demo.yaml` 与
`assets/models/official_demo_157.pt`。该模型根据固定图调参评估选出，随机图结果仅作泛化对照。
