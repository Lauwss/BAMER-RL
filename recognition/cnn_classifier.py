"""基于预训练 ResNet 特征和余弦相似度的可插拔识别器。"""
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from bamer_mouse.camera import load_image

_ASSET_DIR = Path(__file__).resolve().parent.parent / "assets" / "images"
DEFAULT_REFERENCES = {name: _ASSET_DIR / f"{name}.jpeg" for name in ("quyuan", "zhaojun")}


class CNNFeatureClassifier:
    """提取图像特征，与每类参考图或归一化的均值原型比较。"""

    def __init__(self, references=None, device="cpu", backbone="resnet18", match="max"):
        if match not in ("max", "mean"):
            raise ValueError(f"未知匹配方式: {match!r}")
        if backbone not in ("resnet18", "resnet34"):
            raise ValueError(f"未知 backbone: {backbone!r}")
        refs = DEFAULT_REFERENCES if references is None else references
        if not refs:
            raise ValueError("references 不能为空")
        self.reference_paths = {}
        for name, value in refs.items():
            paths = list(value) if isinstance(value, (list, tuple)) else [value]
            if not paths:
                raise ValueError(f"参考图列表为空: {name}")
            for path in paths:
                if not path or not Path(path).is_file():
                    raise FileNotFoundError(f"参考图缺失: {name} -> {path!r}")
            self.reference_paths[name] = paths
        self.labels = list(self.reference_paths)
        self.device, self.backbone, self.match = device, backbone, match

        # torchvision 为可选依赖，仅在实际构造分类器时加载。
        from torchvision import models
        weights = (models.ResNet18_Weights.IMAGENET1K_V1 if backbone == "resnet18"
                   else models.ResNet34_Weights.IMAGENET1K_V1)
        net = getattr(models, backbone)(weights=weights)
        self._extractor = nn.Sequential(*list(net.children())[:-1]).to(device).eval()
        self._transform = weights.transforms()
        self._embeddings = {}
        for name, paths in self.reference_paths.items():
            vectors = np.stack([self._embed(load_image(path)) for path in paths])
            if match == "mean":
                mean = vectors.mean(axis=0, keepdims=True)
                norm = np.linalg.norm(mean)
                if norm == 0:
                    raise ValueError(f"参考图均值特征为零: {name}")
                vectors = mean / norm
            self._embeddings[name] = vectors

    def _embed(self, image: np.ndarray) -> np.ndarray:
        x = self._transform(Image.fromarray(np.asarray(image, dtype=np.uint8)))
        with torch.inference_mode():
            features = self._extractor(x.unsqueeze(0).to(self.device)).flatten(1)
            return F.normalize(features, dim=1)[0].cpu().numpy()

    def classify_scores(self, image: np.ndarray) -> dict:
        """返回每类的余弦相似度；max 使用最近邻，mean 使用均值原型。"""
        features = self._embed(image)
        return {name: float((vectors @ features).max())
                for name, vectors in self._embeddings.items()}

    def classify(self, image: np.ndarray, *, gt_label: Optional[str] = None) -> str:
        """实现 camera.Classifier；真实标签不参与预测。"""
        scores = self.classify_scores(image)
        return max(scores, key=scores.get)
