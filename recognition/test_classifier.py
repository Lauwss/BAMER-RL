# -*- coding: utf-8 -*-
"""识别功能测试（新增模块，不改动项目现有文件）。

口径（无泄漏）：
    - 参考图库（机器人"已知"的照片）：项目官方图 assets/images/{quyuan,zhaojun}.jpeg
      + 每类从网络池取前 N_REF 张（recognition/pool/{类}/01..04.jpg），
      多张取均值向量作该类原型；
    - 留出测试图（机器人"没见过"的图）：每类剩余 8 张（05..12.jpg），
      以所在目录名作为期望类别，统计识别正确率。

输出：
    - 控制台打印逐张结果表与正确率；
    - recognition/results.js（window.RECOG_RESULTS），供 recognition/index.html
      自包含展示（图片以 base64 缩略图内嵌，无需服务器）。

用法：python recognition/test_classifier.py
"""
import base64
import glob
import io
import json
import os
import sys
import time

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bamer_mouse.camera import load_image  # noqa: E402  已知接口：读图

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


def _pool_files(name: str):
    return sorted(glob.glob(os.path.join(POOL_DIR, name, "*.jpg")))


def _meta_for(name: str, file: str) -> dict:
    fn = os.path.basename(file)
    manifest = _load_manifest()
    return next((m for m in manifest.get(name, []) if m.get("file", "").endswith(fn)), {})


def main():
    from cnn_classifier import CNNFeatureClassifier, DEFAULT_REFERENCES

    t0 = time.time()

    # 参考图库 = 项目官方图 + 每类前 N_REF 张网络图
    references = {}
    for name in ("quyuan", "zhaojun"):
        refs = [DEFAULT_REFERENCES[name]]
        pool = _pool_files(name)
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
        pool = _pool_files(name)
        for f in pool[N_REF:]:                        # 前 N_REF 已作参考，余下作测试
            img = load_image(f)
            scores = clf.classify_scores(img)
            pred = max(scores, key=scores.get)
            ok = pred == name
            per_class[name][0] += 1
            per_class[name][1] += int(ok)
            correct += int(ok)
            meta = _meta_for(name, f)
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
        f.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
        f.write(";\n")
    print(f"\n[完成] 已写 {os.path.relpath(out)}（{os.path.getsize(out) / 1e6:.2f} MB）")


if __name__ == "__main__":
    main()
