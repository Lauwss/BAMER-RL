# BAMER 前端演示（给老师展示）

**打开方式**：双击 `index.html` 即可（自包含，无需服务器）；或

```bash
python -m http.server 8000 --directory demo   # 然后浏览器访问 http://localhost:8000
```

- 两个板块：① 固定官方赛图（确定性场景，409 步）；② 随机地图 ×10 seeds
  （held-out 评估协议同款，10/10 成功）。
- 播放控制：空格 = 播放/暂停，←/→ = 单步；"真实地图对照"开关叠加
  GT 墙线与布点虚影（仅观众可见，不进算法，R1 合规）。
- 数据由 `python tools/record_demo.py` 重新生成（默认参数即本页数据；
  需 BAMER conda 环境 + `algo/runs/standard_v1/checkpoint_stage1_final.pt`）。
  `demo_data.js` 为生成产物，可随时重录。
