# -*- coding: utf-8 -*-
"""训练过程录制单测（2026-12-01，record_episodes 立项）：

1. 开录制跑冒烟训练 → episodes.jsonl 每 episode 一行，帧数 = steps+1、
   option 标注与掩码统计自洽、帧墙账本增量可无损重建且与 GT 物理一致；
2. 关录制 → 不产生 record/ 目录；开/关两路 episodes.csv、options.csv 逐字节
   一致（录制只读、零 RNG 消耗，语义不变）；
3. mini-eval 落盘：record/mini_eval.csv 行随 options_seen 递增。
"""
import csv
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from algo.trainer import TrainConfig, Trainer

SMOKE_YAML = os.path.join(os.path.dirname(__file__), "..", "algo", "configs", "smoke.yaml")


def tiny_cfg(out_dir, seed=0):
    """冒烟级配置（同 test_trainer_smoke.tiny_cfg，再压到分钟级以内）。"""
    cfg = TrainConfig.from_yaml(SMOKE_YAML)
    cfg.out_dir = out_dir
    cfg.seed = seed
    cfg.arm = "C"
    cfg.stage1_options = 40
    cfg.warmup_options = 10
    cfg.batch_size = 8
    cfg.target_sync_options = 15
    cfg.max_episodes_per_stage = 30
    cfg.env_max_steps = 200
    cfg.lidar_n_beams = 60
    cfg.checkpoint_every_options = 1000
    return cfg


def _decode_base(base_hex):
    """256 hex（南 128 + 西 128）→ (南 256, 西 256) 三层态数组（0 未知 / 1 空 / 2 墙）。"""
    vals = []
    for ch in base_hex:
        v = int(ch, 16)
        vals += [(v >> 2) & 3, v & 3]
    assert len(vals) == 512, len(vals)
    return vals[:256], vals[256:]


def _apply_delta(south, west, dW):
    for part in dW.split(","):
        if not part:
            continue
        layer, idx_s, val_s = part[0], part[1:3], part[3]
        idx, val = int(idx_s, 16), int(val_s)
        assert layer in ("s", "w") and 0 <= idx < 256 and 0 <= val <= 2, part
        (south if layer == "s" else west)[idx] = val


def _decode_gt_bits(hex_str):
    bits = []
    for ch in hex_str:
        v = int(ch, 16)
        bits += [(v >> (3 - b)) & 1 for b in range(4)]
    assert len(bits) == 256
    return bits


def test_recording_structure_and_physics(tmp_root="algo/runs/_test_recorder"):
    """开录制：JSONL 结构自洽 + 增量墙账本重建 + 与 GT 物理一致。"""
    shutil.rmtree(tmp_root, ignore_errors=True)
    cfg = tiny_cfg(tmp_root)
    cfg.record_episodes = True
    cfg.eval_every_options = 20            # 40 options → 触发 ≥1 次 mini-eval
    summary = Trainer(cfg).run()

    spool = os.path.join(tmp_root, "record", "episodes.jsonl")
    assert os.path.exists(spool), "录制 spool 未生成"
    with open(spool, encoding="utf-8") as f:
        eps = [json.loads(line) for line in f if line.strip()]
    assert len(eps) == summary["episodes"], f"spool 集数 {len(eps)} != {summary['episodes']}"

    for ep in eps:
        m = ep["metrics"]
        fr, opts, gt = ep["frames"], ep["options"], ep["gt"]
        assert ep["stage"] == "full" and ep["idx"] >= 0 and ep["seed"] >= 0
        assert len(fr) == m["steps"] + 1, f"ep{ep['idx']} 帧数 {len(fr)} != steps+1 {m['steps']+1}"
        assert len(opts) == m["options"], f"ep{ep['idx']} option 标注数 {len(opts)} != {m['options']}"
        assert sum(o["tau"] for o in opts) == m["steps"]
        assert gt and gt["maze_s"] and gt["machines"] and gt["delivery"]

        # 帧字段与墙账本增量重建
        south, west = _decode_base(fr[0]["w"])
        assert "dW" not in fr[0], "首帧应为完整基底"
        assert len(fr[0]["w"]) == 256
        gt_s, gt_w = _decode_gt_bits(gt["maze_s"]), _decode_gt_bits(gt["maze_w"])
        for k, f in enumerate(fr):
            if k > 0 and "dW" in f:
                _apply_delta(south, west, f["dW"])
            assert 0 <= f["c"] < 256 and 0 <= f["h"] < 4
            assert len(f["id"]) == 2 and len(f["dl"]) == 2
            assert all(code in "AIPFCTO" for code, _ in f["e"])
            # 物理一致：已知墙必须真是墙；已知空不得是墙
            for bel, truth in ((south, gt_s), (west, gt_w)):
                for bv, gv in zip(bel, truth):
                    assert not (bv == 2 and gv != 1), f"ep{ep['idx']} 帧{k} 误标墙"
                    assert not (bv == 1 and gv == 1), f"ep{ep['idx']} 帧{k} 自由边压 GT 墙"

        # option 标注：帧区间与 τ 自洽
        for oi, o in enumerate(opts):
            assert o["k"] in ("E", "D", "P:quyuan", "P:zhaojun")
            assert 0 <= o["a"] < 259 and 0.0 <= o["eps"] <= 1.0
            assert isinstance(o["rand"], bool)
            if o["rand"]:
                assert o["q"] is None
            else:
                assert o["q"] is not None and "q_mean" in o["q"]
            if o["tau"] > 0:
                assert o["i0"] is not None and o["i1"] is not None and o["i0"] <= o["i1"]
                assert all(fr[i].get("oi") == oi for i in range(o["i0"], o["i1"] + 1))
            else:
                assert o["i0"] is None
        # 成功集：终帧送达全完成 + TaskComplete 事件
        if m["terminated"]:
            assert fr[-1]["dl"] == [1, 1]
            assert any(code == "T" for f in fr for code, _ in f["e"])

    # mini-eval 落盘
    mini = os.path.join(tmp_root, "record", "mini_eval.csv")
    assert os.path.exists(mini), "mini_eval.csv 未生成"
    with open(mini, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows, "mini_eval.csv 无数据行"
    seen = [int(r["options"]) for r in rows]
    assert seen == sorted(seen) and all(v > 0 for v in seen)
    print(f"[录制结构] OK：{len(eps)} 集 / 末集 {len(eps[-1]['frames'])} 帧 / "
          f"mini-eval {len(rows)} 行，墙账本增量重建与 GT 物理一致")


def test_recording_off_equivalence(base="algo/runs/_test_rec_equiv"):
    """关录制不产 record/ 且两路 CSV 逐字节一致（只读、零 RNG 消耗）。"""
    root_on, root_off = base + "_on", base + "_off"
    for root in (root_on, root_off):
        shutil.rmtree(root, ignore_errors=True)
    cfg_on = tiny_cfg(root_on)
    cfg_on.record_episodes = True
    s_on = Trainer(cfg_on).run()
    cfg_off = tiny_cfg(root_off)
    s_off = Trainer(cfg_off).run()
    assert not os.path.exists(os.path.join(root_off, "record")), "关闭录制仍产生 record/"
    assert os.path.exists(os.path.join(root_on, "record", "episodes.jsonl"))
    assert s_on["episodes"] == s_off["episodes"] and s_on["options"] == s_off["options"]
    for name in ("episodes.csv", "options.csv"):
        b_on = open(os.path.join(root_on, name), "rb").read()
        b_off = open(os.path.join(root_off, name), "rb").read()
        assert b_on == b_off, f"{name} 开/关录制不一致（录制改变了训练语义）"
    print("[录制开关] OK：关录制零产物；开/关 episodes.csv + options.csv 逐字节一致")


if __name__ == "__main__":
    test_recording_structure_and_physics()
    test_recording_off_equivalence()
    print("\n训练录制单测全部通过 [PASS]")
