# BAMER 前端演示（给老师展示）

**打开方式**：双击 HTML 即可（自包含，无需服务器）；或

```bash
python -m http.server 8000 --directory demo   # 然后浏览器访问 http://localhost:8000
```

## 页面

- `index.html` — 评估演示：① 固定官方赛图（确定性，409 步）；② 随机地图 ×10
  （held-out 协议同款，10/10 成功）。
- `train.html` — 训练过程回放：训练曲线（步数/奖励/滚动成功率/ε/td_loss）+
  全部 episodes 条带 + 逐 episode 逐步回放（含连续播放、GT 对照）。
  数据来源 = 开启录制的示意 run（`standard_v1_smoke_record.yaml`）。
- `player.js` — 两页共用的解码/渲染模块。

## 数据生成

评估演示数据（`demo/demo_data.js`）：

```bash
python tools/record_demo.py          # 默认参数即当前数据
```

训练过程数据（`demo/train_data/`）：

```bash
# 1) 训练时开录制（配置里 record_episodes: true，或 CLI --record-episodes）
python tools/train.py --config algo/configs/standard_v1_smoke_record.yaml
# 2) 导出为页面数据（含完整性校验）
python tools/export_train_demo.py --run algo/runs/standard_v1_smoke_record
```

两个数据目录/文件都是生成产物（已 .gitignore），可随时重录。
