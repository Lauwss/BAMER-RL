"""识别器匹配规则与评估数据检查。测试不下载模型或图片。"""
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch.nn as nn
from PIL import Image

from recognition.cnn_classifier import CNNFeatureClassifier
from recognition import test_classifier as evaluation


def test_reference_validation():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "image.png"
        path.touch()
        for refs, error in [({}, ValueError), ({"a": []}, ValueError),
                            ({"a": [path, Path(tmp) / "missing"]}, FileNotFoundError)]:
            try:
                CNNFeatureClassifier(refs)
            except error:
                continue
            raise AssertionError(f"未拒绝无效参考图: {refs}")


def test_matching_and_gt_isolation():
    with tempfile.TemporaryDirectory() as tmp:
        paths = [Path(tmp) / f"{i}.png" for i in range(3)]
        for i, path in enumerate(paths):
            Image.new("RGB", (1, 1), (i, 0, 0)).save(path)
        vectors = [np.array([1., 0.]), np.array([0., 1.]), np.array([-1., 0.])]
        def embed(self, image):
            return vectors[int(image[0, 0, 0])]
        with patch("torchvision.models.resnet18", return_value=nn.Sequential(nn.Identity())), \
             patch.object(CNNFeatureClassifier, "_embed", embed):
            refs = {"a": paths[:2], "b": paths[2]}
            mean = CNNFeatureClassifier(refs, match="mean")
            maximum = CNNFeatureClassifier(refs, match="max")
            image = np.zeros((1, 1, 3), dtype=np.uint8)
            assert np.isclose(mean.classify_scores(image)["a"], 1 / np.sqrt(2))
            assert maximum.classify_scores(image)["a"] == 1
            assert mean.classify(image, gt_label="b") == "a"


def test_evaluation_rejects_duplicate_and_insufficient_images():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        pool = root / "pool"
        manifest, defaults = {}, {}
        for name in evaluation.LABELS:
            defaults[name] = root / f"{name}.jpeg"
            defaults[name].write_bytes(name.encode())
            (pool / name).mkdir(parents=True)
            manifest[name] = []
            for i in range(5):
                path = pool / name / f"{i}.jpg"
                path.write_bytes(f"{name}{i}".encode())
                manifest[name].append({"file": str(path.relative_to(root))})
        with patch.object(evaluation, "HERE", str(root)), patch.object(evaluation, "POOL_DIR", str(pool)), \
             patch.object(evaluation, "DEFAULT_REFERENCES", defaults):
            assert len(evaluation._validate_pool(manifest)["quyuan"]) == 5
            (pool / "quyuan" / "4.jpg").write_bytes((pool / "quyuan" / "0.jpg").read_bytes())
            try:
                evaluation._validate_pool(manifest)
                raise AssertionError("未拒绝重复图片")
            except ValueError as exc:
                assert "相同" in str(exc)
            manifest["quyuan"].pop()
            try:
                evaluation._validate_pool(manifest)
                raise AssertionError("未拒绝不足的图片")
            except ValueError as exc:
                assert "至少" in str(exc)
