# -*- coding: utf-8 -*-
"""在网络图片池上评估识别器并生成演示数据。

评估口径：
    - 参考图库（机器人"已知"的照片）：项目官方图 assets/images/{quyuan,zhaojun}.jpeg
      + 每类从网络池取前 N_REF 张（recognition/pool/{类}/01..04.jpg），
      默认采用最近邻匹配；
    - 留出测试图（机器人"没见过"的图）：每类剩余 8 张（05..12.jpg），
      以所在目录名作为期望类别，统计识别正确率。

输出：
    - 控制台打印逐张结果表与正确率；
    - recognition/results.js（window.RECOG_RESULTS），供 recognition/index.html
      自包含展示（图片以 base64 缩略图内嵌，无需服务器）。

用法：python recognition/test_classifier.py
"""
import base64
import hashlib
import io
import json
import os
import sys
import time

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bamer_mouse.camera import load_image  # noqa: E402  已知接口：读图
from recognition.cnn_classifier import DEFAULT_REFERENCES  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
POOL_DIR = os.path.join(HERE, "pool")
LABELS = {"quyuan": "屈原", "zhaojun": "昭君"}
N_REF = 4          # 每类从网络池取作补充参考图的前几张
THUMB = 220        # 缩略图最长边（内嵌进 results.js 用）


def _thumb_b64(path: str, max_side: int = THUMB) -> str:
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _load_manifest() -> dict:
    p = os.path.join(POOL_DIR, "manifest.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _pool_files(name: str, manifest: dict):
    # 清单是本次抓取的唯一来源，避免上次抓取的旧文件混入评估。
    files = []
    for entry in manifest.get(name, []):
        path = os.path.realpath(os.path.join(HERE, entry["file"]))
        if os.path.dirname(path) != os.path.realpath(os.path.join(POOL_DIR, name)):
            raise ValueError(f"图片路径不在对应类别目录中: {path}")
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        files.append(path)
    return files


def _meta_for(name: str, file: str, manifest: dict) -> dict:
    fn = os.path.basename(file)
    return next((m for m in manifest.get(name, []) if os.path.basename(m.get("file", "")) == fn), {})


def _validate_pool(manifest: dict) -> dict:
    pools = {name: _pool_files(name, manifest) for name in LABELS}
    seen = {}
    for name, paths in pools.items():
        if len(paths) <= N_REF:
            raise ValueError(f"{name} 需要至少 {N_REF + 1} 张图片，才能划分参考集和测试集")
        for path in [DEFAULT_REFERENCES[name], *paths]:
            with open(path, "rb") as f:
                digest = hashlib.sha256(f.read()).digest()
            if digest in seen:
                raise ValueError(f"发现完全相同的图片: {seen[digest]} 和 {path}")
            seen[digest] = path
    return pools


def main():
    from recognition.cnn_classifier import CNNFeatureClassifier

    t0 = time.time()

    # 参考图库 = 项目官方图 + 每类前 N_REF 张网络图
    manifest = _load_manifest()
    pools = _validate_pool(manifest)
    references = {}
    for name in ("quyuan", "zhaojun"):
        refs = [DEFAULT_REFERENCES[name]]
        pool = pools[name]
        refs += pool[:N_REF]
        references[name] = refs

    clf = CNNFeatureClassifier(references=references)   # 首次运行下载 ResNet18 权重
    print(f"[初始化] backbone={clf.backbone} device={clf.device} "
          f"每类参考 {1 + N_REF} 张，耗时 {time.time() - t0:.1f}s\n")

    print("== 参考图库（机器人已知）==")
    refs_out = []
    for name in ("quyuan", "zhaojun"):
        for p in references[name]:
            rel = os.path.relpath(p, HERE).replace("\\", "/")
            tag = "官方" if rel.endswith(("quyuan.jpeg", "zhaojun.jpeg")) else "网络"
            print(f"  [{tag}] {rel}")
            refs_out.append({
                "name": name, "label": LABELS[name], "file": rel,
                "tag": tag, "img": _thumb_b64(p),
            })

    print("\n== 留出测试图（目录名 = 期望类别）==")
    tests_out = []
    correct = 0
    per_class = {"quyuan": [0, 0], "zhaojun": [0, 0]}
    for name in ("quyuan", "zhaojun"):
        pool = pools[name]
        for f in pool[N_REF:]:                        # 前 N_REF 已作参考，余下作测试
            img = load_image(f)
            scores = clf.classify_scores(img)
            pred = max(scores, key=scores.get)
            ok = pred == name
            per_class[name][0] += 1
            per_class[name][1] += int(ok)
            correct += int(ok)
            meta = _meta_for(name, f, manifest)
            tests_out.append({
                "expected": name, "label": LABELS[name],
                "file": os.path.relpath(f, HERE).replace("\\", "/"),
                "title": meta.get("title", ""), "source": meta.get("source", ""),
                "src_kind": meta.get("src_kind", ""),
                "predicted": pred, "correct": ok,
                "scores": {k: round(v, 3) for k, v in scores.items()},
                "img": _thumb_b64(f),
            })
            mark = "OK" if ok else "X "
            print(f"  [{mark}] {os.path.basename(f)} 期望={LABELS[name]} "
                  f"预测={LABELS.get(pred, pred)}  "
                  f"q={scores['quyuan']:.3f} z={scores['zhaojun']:.3f}")

    n = len(tests_out)
    print("\n== 汇总 ==")
    for name in ("quyuan", "zhaojun"):
        t, c = per_class[name]
        print(f"  {LABELS[name]}: {c}/{t}")
    acc = correct / n if n else 0.0
    print(f"  总正确率: {correct}/{n} = {acc:.1%}")

    data = {
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "backbone": clf.backbone,
        "device": clf.device,
        "n_ref_per_class": 1 + N_REF,
        "references": refs_out,
        "tests": tests_out,
        "accuracy": round(acc, 3),
        "total": n,
        "per_class": {k: {"total": v[0], "correct": v[1]} for k, v in per_class.items()},
    }
    out = os.path.join(HERE, "results.js")
    with open(out, "w", encoding="utf-8") as f:
        f.write("window.RECOG_RESULTS = ")
        f.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c"))
        f.write(";\n")
    print(f"\n[完成] 已写 {os.path.relpath(out)}（{os.path.getsize(out) / 1e6:.2f} MB）")


if __name__ == "__main__":
    main()
