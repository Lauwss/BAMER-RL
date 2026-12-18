# -*- coding: utf-8 -*-
"""从网络抓取屈原 / 王昭君的图片池（新增模块，不改动项目现有文件）。

来源：必应国内站 cn.bing.com 图片搜索（国内可达）。requests 访问会收到 302 跳转
导致拿不到结果，故搜索与下载统一走 curl（已验证可直接拿到结果页与图片）。

下载策略：
    1. 优先原图 murl（各来源 CDN，如百度/新浪等，带来源页 Referer）；
    2. 原图不可达时回退到必应缩略图 turl（重写主机为可达的 th.bing.com）。

输出：recognition/pool/{quyuan,zhaojun}/{序号}.jpg，并写
     recognition/pool/manifest.json（含来源标题/页面，供展示溯源）。

这些图片之后由 test_classifier.py 切分为「补充参考图」（每类前若干张）与
「留出测试图」（其余），与项目官方参考图共同构成无泄漏的测试口径。

用法：python recognition/fetch_test_images.py [--per-class 12]
"""
import argparse
import html
import json
import os
import re
import subprocess
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "pool")

QUERIES = {
    "quyuan": "屈原",
    "zhaojun": "王昭君",
}

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
_BING_THUMB_RE = re.compile(r"https?://[a-z0-9.]*mm\.bing\.net/")

# 常见图片魔数粗判，避免误存 HTML/占位图
_SIGS = (b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n", b"GIF8", b"RIFF")


def _curl(args, timeout=30):
    cmd = ["curl", "-s", "--max-time", str(timeout), "-A", UA] + args
    return subprocess.run(cmd, capture_output=True, timeout=timeout + 10)


def _bing_search_html(query: str, count: int = 35) -> str:
    qs = urllib.parse.urlencode({"q": query, "count": count, "first": 1})
    url = f"https://cn.bing.com/images/search?{qs}"
    r = _curl([url])
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError(f"必应搜索失败: {r.stderr[:200]!r}")
    return r.stdout.decode("utf-8", errors="ignore")


def _parse_results(text: str):
    """解析必应结果页 m="{...}" JSON，返回 [{murl, turl, purl, title}]。"""
    out = []
    for raw in re.findall(r'm="(\{.*?\})"', text):
        try:
            d = json.loads(html.unescape(raw))
        except (ValueError, TypeError):
            continue
        murl = (d.get("murl") or "").strip()
        turl = (d.get("turl") or "").strip()
        if not murl and not turl:
            continue
        out.append({
            "murl": murl,
            "turl": _BING_THUMB_RE.sub("https://th.bing.com/", turl) if turl else "",
            "purl": (d.get("purl") or "").strip(),
            "title": (d.get("t") or "").strip(),
        })
    return out


def _download(url: str, referer: str = "", out_path: str = "") -> bytes:
    args = [url]
    if referer:
        args = ["-e", referer] + args
    if out_path:
        args = args + ["-o", out_path]
    r = _curl(args)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[:120].decode("utf-8", errors="ignore"))
    return r.stdout if not out_path else b""


def _looks_like_image(data: bytes) -> bool:
    return data.startswith(_SIGS) and len(data) > 1024


def fetch_class(name: str, query: str, per_class: int) -> list:
    os.makedirs(os.path.join(OUT_DIR, name), exist_ok=True)
    results = _parse_results(_bing_search_html(query))
    manifest = []
    saved = 0
    for r in results:
        if saved >= per_class:
            break
        for url, referer, kind in [
            (r["murl"], r["purl"], "original"),
            (r["turl"], "", "thumbnail"),
        ]:
            if not url:
                continue
            out_path = os.path.join(OUT_DIR, name, f"{saved + 1:02d}.jpg")
            try:
                _download(url, referer, out_path)
                if not os.path.exists(out_path):
                    continue
                with open(out_path, "rb") as f:
                    data = f.read()
                if not _looks_like_image(data):
                    os.remove(out_path)
                    continue
            except Exception:
                continue
            manifest.append({
                "file": os.path.relpath(out_path, HERE).replace("\\", "/"),
                "title": r["title"],
                "source": r["purl"],
                "src_kind": kind,
            })
            saved += 1
            break
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=12)
    args = ap.parse_args()

    all_manifest = {}
    for name, query in QUERIES.items():
        m = fetch_class(name, query, args.per_class)
        all_manifest[name] = m
        print(f"[{name}] 抓到 {len(m)}/{args.per_class} 张")

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(all_manifest, f, ensure_ascii=False, indent=2)
    print(f"[完成] 已写 {os.path.relpath(os.path.join(OUT_DIR, 'manifest.json'), HERE)}")


if __name__ == "__main__":
    main()
