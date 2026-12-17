# Changelog

## 2026-12-17

- 清理历史研究脚本与中间文档，整理为正式项目结构（README / 文档 / 配置 / 资源目录）。
- 固定官方地图状态机位置更新为：屈原 (7,11)、昭君 (2,9)；终点保持楚国 (8,8)、西汉 (7,7)。
- 全 17 通道信念张量恢复为默认输入（`channel_keep=None`）；3 通道旧口径需显式设置 `channel_keep: [12,13,16]`。
- 新增官方固定图主配置 `algo/configs/official_fixed.yaml`（全 17 通道 + `nearest_top3` + cap600 + 10K options，参考结果 100% / 230 步）。
- 演示页面更新：`demo/index.html`（官方固定图 + 随机图评估回放、全图最优路径 68 步对照）、`demo/train.html`（默认贪心 mini-eval 曲线 + episode 回放）。

## 更早版本

- 训练配方、消融与优化历史见 git 提交记录。
