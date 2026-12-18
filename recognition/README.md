# 图像识别演示

`CNNFeatureClassifier` 使用 ImageNet 预训练 ResNet 提取图像特征，通过余弦相似度匹配屈原和昭君的参考图，实现 `bamer_mouse.camera.Classifier` 接口。它需要显式创建；现有相机流程的默认行为没有改变。

默认 `match="max"` 比较每张参考图，选择最近邻；`match="mean"` 比较各类的归一化平均特征。构造时可传入类别到图片路径或路径列表的映射、`device` 和 `backbone`（`resnet18` 或 `resnet34`）。需要 `torch`、`torchvision`、Pillow 和 NumPy；首次使用的模型权重可能需要下载。项目环境安装说明见根目录 README。

```bash
python recognition/fetch_test_images.py --per-class 12
python recognition/test_classifier.py
```

抓取脚本还需要 `curl`。评估使用每类官方图片及清单中前 4 张网络图作为参考，其余图片作为测试集；每类至少需要 5 张网络图片。生成的 `recognition/results.js` 供直接打开 `recognition/index.html` 查看。抓取结果和评估结果均为本地产物，不纳入版本控制。

评估会拒绝缺失文件以及字节完全相同的图片，但无法识别不同编码或裁剪后的近重复图，也无法确认搜索结果的类别标签。网络搜索结果会变化，统计结果只描述当前图片集，不应作为模型泛化能力或可靠性的结论。请自行检查图片来源、标签和使用许可。
