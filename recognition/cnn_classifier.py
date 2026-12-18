# -*- coding: utf-8 -*-
"""基于预训练 CNN 特征的屈原/昭君识别器（新增模块，不改动项目现有任何文件）。

实现项目已有接口 ``bamer_mouse.camera.Classifier`` 协议：
    classify(image: np.ndarray, *, gt_label=None) -> str   # "quyuan" / "zhaojun"

方法（"最简单直接"的 CNN 方案）：
    1. 用 torchvision ResNet18（ImageNet 预训练）去掉分类头，取全局平均池化后的
       512 维语义特征；
    2. 初始化时对每类参考图（屈原/昭君）各算一次 embedding（只算一次）；
       每类可给多张参考图；
    3. 来一张图 → 算 embedding → 与每类参考图逐一比对，取最相似者判类
       （1-NN；也可选 match="mean" 用均值原型）。

为什么能抗"形象变化"：CNN 特征抓的是语义（人物/服装/结构），不是像素或颜色，
因此对换图、光照、姿态、背景等变化比颜色直方图/感知哈希鲁棒得多；而"多张参考
图逐一比对"比"单张参考图"更能覆盖形象变化，正是鲁棒性的关键来源。

依赖：torch + torchvision（已装入 BAMER 环境）。首次运行会自动从
download.pytorch.org 下载 ResNet18 预训练权重（约 45 MB，仅一次）。

默认参考图沿用项目素材 assets/images/{quyuan,zhaojun}.jpeg（只读引用，不改动）。
"""
import os
import sys
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

# 复用项目已有接口（只读 import；不改项目文件）。本文件位于 recognition/ 子目录，
# 需要把仓库根加入 sys.path 才能 import bamer_mouse。
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bamer_mouse.camera import Classifier, load_image  # noqa: E402

_ASSET_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "images")

# 默认参考图（屈原 / 昭君），与项目素材一致；可构造时传入其它参考图覆盖。
DEFAULT_REFERENCES = {
    "quyuan": os.path.join(_ASSET_DIR, "quyuan.jpeg"),
    "zhaojun": os.path.join(_ASSET_DIR, "zhaojun.jpeg"),
}

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class CNNFeatureClassifier:
    """预训练 CNN 特征 + 余弦最近邻识别器。

    实现 ``bamer_mouse.camera.Classifier`` 协议，可直接挂到 ``CameraUnit`` 上
    （与项目里的 ``GTPassthroughClassifier`` 同接口、可互换；GT 直通仍为默认，
    本类按需显式构造使用）。
    """

    def __init__(
        self,
        references: Optional[Dict[str, object]] = None,
        device: str = "cpu",
        backbone: str = "resnet18",
        match: str = "max",
    ):
        # references: {name: 路径 或 [路径, ...]}；缺省用项目素材（单张）
        refs = dict(references) if references else dict(DEFAULT_REFERENCES)
        if not refs:
            raise ValueError("references 不能为空（至少提供一类参考图）")
        # 规整为 {name: [path, ...]}
        self.reference_paths: Dict[str, list] = {}
        for name, val in refs.items():
            paths = list(val) if isinstance(val, (list, tuple)) else [val]
            paths = [str(p) for p in paths if p and os.path.exists(str(p))]
            if not paths:
                raise FileNotFoundError(f"参考图缺失: {name} -> {val!r}")
            self.reference_paths[name] = paths
        self.labels = list(self.reference_paths.keys())
        self.device = device
        self.backbone = backbone
        if match not in ("max", "mean"):
            raise ValueError(f"match 仅支持 'max'/'mean'，得到 {match!r}")
        self.match = match

        # 特征提取器：去掉分类头的 ResNet18 → (B, 512, 1, 1)，flatten 后 512 维
        if backbone == "resnet18":
            net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        elif backbone == "resnet34":
            net = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        else:
            raise ValueError(f"未知 backbone: {backbone!r}（可选 resnet18/resnet34）")
        self._extractor = nn.Sequential(*list(net.children())[:-1]).to(device).eval()

        # 与 ImageNet 训练一致的预处理：缩放到 256 再中心裁 224，再归一化
        self._transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
        ])

        # 每类参考图各自算一次 embedding，存 (n_ref, 512) 矩阵；
        # match="max" 时逐一比对取最相似（1-NN），"mean" 时取均值原型。
        self._embeddings: Dict[str, np.ndarray] = {}
        for name, paths in self.reference_paths.items():
            self._embeddings[name] = np.stack([self._embed(load_image(p)) for p in paths])

    # ---- 内部 ----
    def _embed(self, image: np.ndarray) -> np.ndarray:
        """RGB uint8 (H,W,3) → L2 归一化的 512 维特征向量。"""
        pil = Image.fromarray(np.asarray(image, dtype=np.uint8))
        x = self._transform(pil).unsqueeze(0).to(self.device)   # (1,3,224,224)
        with torch.no_grad():
            f = self._extractor(x).flatten(1)                   # (1, 512)
        f = F.normalize(f, dim=1)
        return f[0].cpu().numpy()

    # ---- 对外接口 ----
    def classify_scores(self, image: np.ndarray) -> Dict[str, float]:
        """来图与各类参考图的余弦相似度（越大越像；约 [-1, 1]）。

        match="max"：取该类所有参考图相似度的最大值（1-NN）；
        match="mean"：取该类均值原型（再归一化）的相似度。
        """
        f = self._embed(image)
        out: Dict[str, float] = {}
        for name in self.labels:
            sims = self._embeddings[name] @ f          # (n_ref,)
            if self.match == "mean":
                proto = sims.mean()
            else:
                proto = float(sims.max())
            out[name] = float(proto)
        return out

    def classify(self, image: np.ndarray, *, gt_label: Optional[str] = None) -> str:
        """实现 ``Classifier`` 协议：返回最相似的身份标识（"quyuan"/"zhaojun"）。"""
        del gt_label   # 真实识别器忽略 GT（评估口径才使用 GT）
        scores = self.classify_scores(image)
        return max(scores, key=scores.get)


if __name__ == "__main__":
    # 快速自检：两类参考图应各自被识别为自身
    clf = CNNFeatureClassifier()
    for name, path in DEFAULT_REFERENCES.items():
        pred = clf.classify(load_image(path))
        scores = clf.classify_scores(load_image(path))
        print(f"{name}: pred={pred} scores={ {k: round(v, 3) for k, v in scores.items()} }")
