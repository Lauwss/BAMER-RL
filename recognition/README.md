# 屈原 / 昭君 图像识别（CNN 特征 + 最近邻）

本目录是**新增的独立模块**，实现"自动识别昭君/屈原的图片 → 接取状态机"的识别功能，
**未改动项目任何现有文件与代码**（`GTPassthroughClassifier` 仍为项目默认，保持不变）。

## 方法（最简单直接的 CNN 方案）

1. 用预训练 **ResNet18（ImageNet）** 去掉分类头，取全局平均池化后的 **512 维语义特征**；
2. 对每类参考图（屈原 / 昭君）各算一次特征向量存下（初始化时算一次，多张可共存）；
3. 来一张图 → 算特征 → 与每类参考图**逐一比对余弦相似度，取最相似者（1-NN）**判类。

无训练、无标注、约 100 行。能抗"形象变化"的原因：CNN 特征抓的是语义（人物/服装/结构）
而非像素/颜色；而"多张参考图逐一比对"比"单张参考图"更能覆盖换图、光照、姿态、绘画风格等变化。

## 与项目已有接口的关系（"有已知接口就用已知的"）

- 实现项目已有协议 `bamer_mouse.camera.Classifier`：`classify(image, *, gt_label=None) -> "quyuan"/"zhaojun"`，
  可直接挂到 `bamer_mouse.camera.CameraUnit` 上，与 `GTPassthroughClassifier` **同接口、可互换**。
- 复用项目已有函数 `bamer_mouse.camera.load_image` 读图。
- **仅只读 import，不修改**：`bamer_mouse/`、`bamer_env/`、`demo/` 等一律未动。

## 目录内容

| 文件 | 作用（均为新增） |
|---|---|
| `cnn_classifier.py` | 核心：`CNNFeatureClassifier`（实现 `Classifier` 协议；`match="max"` 默认 1-NN，可选 `"mean"` 原型） |
| `fetch_test_images.py` | 从必应抓取屈原/王昭君图片到 `pool/`（走 curl，带来源溯源） |
| `test_classifier.py` | 无泄漏测试：官方图 + 每类前 4 张网络图作参考，后 8 张作留出测试；生成 `results.js` |
| `index.html` | 自包含展示页（读取 `results.js`，图片以 base64 内嵌，无需服务器，直接双击打开） |
| `pool/` | 抓取结果（生成产物）：`{quyuan,zhaojun}/01..12.jpg` + `manifest.json` |
| `results.js` | 测试结果数据（生成产物）：`window.RECOG_RESULTS` |

## 运行

```bash
# 1) 抓取测试图片池（默认每类 12 张）
python recognition/fetch_test_images.py --per-class 12

# 2) 跑识别测试并生成 results.js（首次会下载 ResNet18 权重 ~45MB，仅一次）
python recognition/test_classifier.py

# 3) 打开展示页
#    recognition/index.html （直接双击，或 python -m http.server 8000 --directory recognition）
```

依赖：`torch` + `torchvision`（已装入 BAMER 环境），`PIL`、`numpy`、`curl`。

## 测试口径与结果

- **参考图库**（机器人"已知"）：项目官方图 `assets/images/{quyuan,zhaojun}.jpeg` + 每类网络图 4 张。
- **留出测试图**（机器人"没见过"）：每类剩余 8 张网络图，共 16 张，以目录名作期望类别。
- 结果（`match="max"` 1-NN）：**13/16 ≈ 81.2%**（屈原 7/8，昭君 6/8）。

> 误识的 3 张均为**非人像**（屈原雕像、昭君故里风景、低质文章配图），即"连人都看不清"的图；
> 对实际人像（换图/光照/绘画风格）基本都能正确区分。详见 `index.html` 的逐张相似度。
