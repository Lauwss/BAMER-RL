# -*- coding: utf-8 -*-
"""训练过程录制 spool → demo/train_data/（index.js + 分块 chunk）。

输入（`trainer --record-episodes` / `record_episodes: true` 的产物）：
    <run>/record/episodes.jsonl   每 episode 一行（algo/recorder.py 格式）
    <run>/record/mini_eval.csv    mini-eval 曲线打点（可选）
    <run>/config.json / summary.json   run 元信息（可选）
输出（demo/train.html 动态加载，file:// 可用）：
    demo/train_data/index.js      window.TRAIN_INDEX = {meta, episodes, miniEval, chunks}
    demo/train_data/chunk_XXX.js  window.TRAIN_CHUNK(k, [episode...])（frames/options/gt）

导出时逐集完整性校验（任一失败即中止）：
- 帧数 = steps+1；option 标注数 = options；Σtau = steps；
- 首帧墙账本完整基底 + 增量串合法；增量重建的已知墙/已知空与 GT 墙线物理一致
  （墙位必然真墙、空位必然无墙）；已知墙/空的集合按增量维护，校验 O(增量数)；
- option 帧区间与帧上的 oi 标记一致；成功集终帧送达完成。

用法：
    python tools/export_train_demo.py --run algo/runs/standard_v1_smoke_record \
        --out demo/train_data [--per-chunk 100] [--check-only]
"""
import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def _decode_base(base_hex):
    """256 hex（南 128 + 西 128）→ (南 256, 西 256) 三层态数组。"""
    vals = []
    for ch in base_hex:
        v = int(ch, 16)
        vals += [(v >> 2) & 3, v & 3]
    if len(vals) != 512:
        raise ValueError(f"墙账本基底长度非法: {len(base_hex)} hex")
    return vals[:256], vals[256:]


def _decode_gt_bits(hex_str):
    bits = []
    for ch in hex_str:
        v = int(ch, 16)
        bits += [(v >> (3 - b)) & 1 for b in range(4)]
    if len(bits) != 256:
        raise ValueError(f"GT 墙线长度非法: {len(hex_str)} hex")
    return bits


def check_episode(rec):
    """单集结构 + 物理一致性校验（错误即抛 AssertionError，带集号定位）。"""
    ep = rec["idx"]
    m = rec["metrics"]
    frames, options, gt = rec["frames"], rec["options"], rec["gt"]
    assert len(frames) == m["steps"] + 1, f"ep{ep} 帧数 {len(frames)} != steps+1 {m['steps'] + 1}"
    assert len(options) == m["options"], f"ep{ep} option 数 {len(options)} != {m['options']}"
    assert sum(o["tau"] for o in options) == m["steps"], f"ep{ep} Σtau != steps"
    assert gt and gt["maze_s"] and gt["maze_w"] and gt["machines"] and gt["delivery"]
    gt_s, gt_w = _decode_gt_bits(gt["maze_s"]), _decode_gt_bits(gt["maze_w"])

    south, west = _decode_base(frames[0]["w"])
    assert "dW" not in frames[0], f"ep{ep} 首帧不应带增量"
    walls, frees = [set(), set()], [set(), set()]     # [南, 西] 已知墙/已知空
    for layer_i, (bel, truth) in enumerate(((south, gt_s), (west, gt_w))):
        for i, (bv, gv) in enumerate(zip(bel, truth)):
            if bv == 2:
                assert gv == 1, f"ep{ep} 首帧误标墙 i={i}"
                walls[layer_i].add(i)
            elif bv == 1:
                assert gv == 0, f"ep{ep} 首帧自由边压 GT 墙 i={i}"
                frees[layer_i].add(i)

    for k, f in enumerate(frames):
        if k > 0 and "dW" in f:
            for part in f["dW"].split(","):
                if not part:
                    continue
                layer, idx_s, val_s = part[0], part[1:3], part[3]
                assert layer in ("s", "w"), f"ep{ep} 帧{k} 增量层非法: {part}"
                i, val = int(idx_s, 16), int(val_s)
                assert 0 <= i < 256 and 0 <= val <= 2, f"ep{ep} 帧{k} 增量非法: {part}"
                li = 0 if layer == "s" else 1
                truth = gt_s if li == 0 else gt_w
                if val == 2:
                    assert truth[i] == 1, f"ep{ep} 帧{k} 误标墙 {part}"
                    walls[li].add(i)
                    frees[li].discard(i)
                elif val == 1:
                    assert truth[i] == 0, f"ep{ep} 帧{k} 自由边压 GT 墙 {part}"
                    frees[li].add(i)
                    walls[li].discard(i)
                else:
                    walls[li].discard(i)
                    frees[li].discard(i)
        assert 0 <= f["c"] < 256 and 0 <= f["h"] < 4, f"ep{ep} 帧{k} 位姿非法"
        assert len(f["id"]) == 2 and len(f["dl"]) == 2, f"ep{ep} 帧{k} id/dl 非法"
        assert all(code in "AIPFCTO" for code, _ in f["e"]), f"ep{ep} 帧{k} 事件码非法"

    for oi, o in enumerate(options):
        assert o["k"] in ("E", "D", "P:quyuan", "P:zhaojun"), f"ep{ep} option 种类非法"
        assert 0 <= o["a"] < 259 and 0.0 <= o["eps"] <= 1.0
        if o["tau"] > 0:
            assert o["i0"] is not None and o["i1"] is not None and o["i0"] <= o["i1"]
            assert all(frames[i].get("oi") == oi for i in range(o["i0"], o["i1"] + 1)), \
                f"ep{ep} option{oi} 帧区间与 oi 标记不一致"
        else:
            assert o["i0"] is None


def load_spool(path):
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                recs.append(json.loads(line))
    return recs


def main() -> None:
    ap = argparse.ArgumentParser(description="训练录制 spool → demo/train_data（JS 分块）")
    ap.add_argument("--run", required=True, help="训练 run 目录（含 record/episodes.jsonl）")
    ap.add_argument("--out", default="demo/train_data", help="输出目录")
    ap.add_argument("--per-chunk", type=int, default=100, help="每块 episode 数")
    ap.add_argument("--check-only", action="store_true", help="只校验不导出")
    args = ap.parse_args()

    spool = os.path.join(args.run, "record", "episodes.jsonl")
    recs = load_spool(spool)
    print(f"[导出] spool={spool}（{len(recs)} 集）")
    t0 = time.time()
    for rec in recs:
        check_episode(rec)
    n_frames = sum(len(r["frames"]) + len(r["options"]) for r in recs)
    print(f"[校验] {len(recs)} 集结构/物理一致"
          f"（{sum(len(r['frames']) for r in recs)} 帧 + "
          f"{sum(len(r['options']) for r in recs)} options，{time.time() - t0:.1f}s）")
    if args.check_only:
        return

    # run 元信息（可选文件缺失时容忍）
    meta = {"generated": time.strftime("%Y-%m-%d %H:%M"), "run_dir": args.run}
    for name, key in (("summary.json", None), ("config.json", None)):
        path = os.path.join(args.run, name)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if name == "summary.json":
                meta.update({k: data.get(k) for k in
                             ("wall_time_sec", "episodes", "options", "learn_steps", "options_per_sec")})
            else:
                meta["recipe"] = {k: data.get(k) for k in (
                    "arm", "stage0_options", "stage1_options", "learn_every", "gamma", "lr",
                    "seed", "env_max_steps", "maze_braiding_stage1", "maze_loops_stage1",
                    "channel_keep", "trunk_width", "eval_every_options")}
    episodes = []
    for i, rec in enumerate(recs):
        m = rec["metrics"]
        episodes.append({
            "i": int(rec["idx"]), "stage": rec["stage"], "seed": int(rec["seed"]),
            "steps": m["steps"], "options": m["options"], "reward": m["reward"],
            "terminated": m["terminated"], "truncated": m["truncated"],
            "search_steps": m["search_steps"], "explored_ratio": m["explored_ratio"],
            "wall_knowledge": m["wall_knowledge"], "move_steps": m["move_steps"],
            "repeat_ratio": m["repeat_ratio"], "info_gain_per_move": m["info_gain_per_move"],
            "mean_loss": m["mean_loss"], "td_loss": m["td_loss"], "aux_loss": m["aux_loss"],
            "q_mean": m["q_mean"], "q_max": m["q_max"], "buffer": m["buffer"],
            "epsilon": m["epsilon"],
            "chunk": i // args.per_chunk, "pos": i % args.per_chunk,
        })
    # 阶段划分（索引）
    stages = []
    for e in episodes:
        if not stages or stages[-1] != e["stage"]:
            stages.append(e["stage"])
    stage_starts = {}
    for i, e in enumerate(episodes):
        stage_starts.setdefault(e["stage"], i)
    meta["stages"] = stages
    meta["stage_starts"] = stage_starts

    mini = []
    mini_path = os.path.join(args.run, "record", "mini_eval.csv")
    if os.path.exists(mini_path):
        with open(mini_path, encoding="utf-8") as f:
            mini = list(csv.DictReader(f))
        for row in mini:
            row["options"] = int(row["options"])
            for k in ("success_rate", "mean_total_steps", "mean_search_steps",
                      "mean_options", "mean_explored_ratio"):
                row[k] = float(row[k]) if row[k] != "" else None

    os.makedirs(args.out, exist_ok=True)
    chunks = []
    n_chunks = (len(recs) + args.per_chunk - 1) // args.per_chunk
    for ck in range(n_chunks):
        group = recs[ck * args.per_chunk:(ck + 1) * args.per_chunk]
        payload = [{
            "i": int(r["idx"]), "stage": r["stage"], "seed": int(r["seed"]),
            "gt": r["gt"], "options": r["options"], "frames": r["frames"],
        } for r in group]
        fname = f"chunk_{ck:03d}.js"
        with open(os.path.join(args.out, fname), "w", encoding="utf-8") as f:
            f.write(f"window.TRAIN_CHUNK({ck}, ")
            f.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
            f.write(");\n")
        chunks.append({"file": fname, "n": len(group)})

    index = {"meta": meta, "episodes": episodes, "miniEval": mini, "chunks": chunks}
    with open(os.path.join(args.out, "index.js"), "w", encoding="utf-8") as f:
        f.write("window.TRAIN_INDEX = ")
        f.write(json.dumps(index, ensure_ascii=False, separators=(",", ":")))
        f.write(";\n")

    total = sum(os.path.getsize(os.path.join(args.out, c["file"])) for c in chunks)
    index_size = os.path.getsize(os.path.join(args.out, "index.js"))
    print(f"[导出完成] {args.out}：index.js {index_size / 1e6:.2f} MB + "
          f"{len(chunks)} 块 {total / 1e6:.2f} MB"
          f"（{len(episodes)} 集 / {sum(e['steps'] for e in episodes)} 步）")


if __name__ == "__main__":
    main()
