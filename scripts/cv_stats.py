"""Confidence intervals and paired tests for a session-level cross-validation run (runs/cv or runs/cv_full).

Reads the per-fold predictions written by scripts/cv_sessions.py (folds that did not complete are skipped) and pools
them: every test clip of the completed folds is used once.

  * pooled accuracy with a 95% session-level cluster bootstrap CI (tinyfeeder.engine.bootstrap_ci)
  * paired differences of pooled accuracy with a 95% session-level cluster bootstrap CI
  * McNemar's test with continuity correction (treats clips as independent: read it together with the cluster CI)
  * per-class F1 and the confusion matrix of the deployed model (variant no_kd)

  python scripts/cv_stats.py --out runs/cv_full            # writes runs/cv_full/stats.{json,md}
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tinyfeeder.engine import bootstrap_ci  # noqa: E402

CLASSES = ["None", "Weak", "Medium", "Strong"]
SHARED = ("baseline_mobilenet_v3_large", "teacher_resnest50d", "teacher_swin_tiny_patch4_window7_224",
          "teacher_convnext_base")
PAIRS = [  # (label, a, b)
    ("Deployed vs MobileNetV3-L", "no_kd/tinyfeeder_final", "baseline_mobilenet_v3_large"),
    ("Deployed vs ResNeSt-50d", "no_kd/tinyfeeder_final", "teacher_resnest50d"),
    ("Deployed vs Swin-T", "no_kd/tinyfeeder_final", "teacher_swin_tiny_patch4_window7_224"),
    ("Deployed vs ConvNeXt-B", "no_kd/tinyfeeder_final", "teacher_convnext_base"),
    ("QAT vs FP32, full pipeline", "full/tinyfeeder_stage2_qat", "full/tinyfeeder_stage1_fp32"),
    ("Deployed vs its FP32 stage-1 model", "no_kd/tinyfeeder_final", "no_kd/tinyfeeder_stage1_fp32"),
    ("Stage-3 fine-tuning vs stage-2 QAT, no KD", "no_kd/tinyfeeder_final", "no_kd/tinyfeeder_stage2_qat"),
    ("Distillation: full vs no KD", "full/tinyfeeder_final", "no_kd/tinyfeeder_final"),
    ("Stage-3 distillation vs stage-2 QAT, full", "full/tinyfeeder_final", "full/tinyfeeder_stage2_qat"),
    ("Modality dropout: full vs no MD", "full/tinyfeeder_final", "no_md/tinyfeeder_final"),
    ("Same settings, two runs (stage-1, full vs no KD)", "full/tinyfeeder_stage1_fp32", "no_kd/tinyfeeder_stage1_fp32"),
    ("MD effect, audio removed", "full/robust_audio_off", "no_md/robust_audio_off"),
    ("MD effect, video removed", "full/robust_visual_off", "no_md/robust_visual_off"),
    ("MD effect, dark video", "full/robust_dark", "no_md/robust_dark"),
    ("MD effect, turbid video", "full/robust_turbidity", "no_md/robust_turbidity"),
    ("No KD vs KD, dark video", "no_kd/robust_dark", "full/robust_dark"),
    ("No KD vs KD, turbid video", "no_kd/robust_turbidity", "full/robust_turbidity"),
]


def load(out: Path):
    folds = sorted(int(p.name[4:]) for p in out.glob("fold*") if (p / "no_kd" / "predictions" / "tinyfeeder_final.npz").exists())
    keys = {}
    for v in ("full", "no_kd", "no_md"):
        for f in (out / f"fold{folds[0]}" / v / "predictions").glob("*.npz"):
            if f.stem not in SHARED:
                keys[f"{v}/{f.stem}"] = (v, f.stem)
    for n in SHARED:
        keys[n] = ("full", n)
    P = {}
    for k, (v, n) in keys.items():
        parts = [dict(np.load(out / f"fold{f}" / v / "predictions" / f"{n}.npz")) for f in folds]
        P[k] = {"y": np.concatenate([d["y"] for d in parts]), "p": np.concatenate([d["p"] for d in parts]),
                "unit": np.concatenate([d["unit"] for d in parts]),
                "fold_acc": [float((d["y"] == d["p"]).mean()) for d in parts]}
    ref = P["no_kd/tinyfeeder_final"]
    for k, d in P.items():                       # every model is scored on the same clips in the same order
        assert np.array_equal(d["y"], ref["y"]) and np.array_equal(d["unit"], ref["unit"]), k
    return folds, P


def macro_f1(y, p):
    f1 = []
    for k in range(4):
        tp = ((p == k) & (y == k)).sum()
        fp, fn = ((p == k) & (y != k)).sum(), ((p != k) & (y == k)).sum()
        f1.append(2 * tp / max(2 * tp + fp + fn, 1))
    return f1


def diff_ci(y, a, b, units, n, seed):
    rng = np.random.default_rng(seed)
    d = (a == y).astype(float) - (b == y).astype(float)
    ug = np.unique(units)
    s = np.array([d[units == u].sum() for u in ug])
    c = np.array([(units == u).sum() for u in ug])
    boot = [s[i].sum() / c[i].sum() for i in (rng.integers(0, len(ug), len(ug)) for _ in range(n))]
    return float(d.mean()), [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def mcnemar(y, a, b):
    ca, cb = a == y, b == y
    n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    chi2 = (abs(n10 - n01) - 1) ** 2 / max(n10 + n01, 1)
    return {"a_only": n10, "b_only": n01, "chi2": chi2, "p": math.erfc(math.sqrt(chi2 / 2))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/cv_full")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = (ROOT / a.out).resolve()
    folds, P = load(out)
    ref = P["no_kd/tinyfeeder_final"]
    y, units = ref["y"], ref["unit"]
    res = {"folds": folds, "clips": int(len(y)), "sessions": int(len(np.unique(units))),
           "class_counts": np.bincount(y, minlength=4).tolist(), "models": {}, "pairs": {}}
    for k, d in P.items():
        acc = np.array(d["fold_acc"])
        res["models"][k] = {"acc_per_fold": acc.round(4).tolist(), "acc_mean": float(acc.mean()),
                            "acc_sd": float(acc.std(ddof=1)) if len(acc) > 1 else 0.0,
                            "pooled_acc": float((d["p"] == y).mean()), "pooled_macro_f1": float(np.mean(macro_f1(y, d["p"]))),
                            "ci95": bootstrap_ci(y, d["p"], n=a.boot, seed=a.seed, groups=units)}
    for label, ka, kb in PAIRS:
        delta, ci = diff_ci(y, P[ka]["p"], P[kb]["p"], units, a.boot, a.seed)
        res["pairs"][label] = {"a": ka, "b": kb, "delta": delta, "ci95": ci, "mcnemar": mcnemar(y, P[ka]["p"], P[kb]["p"])}
    p = ref["p"]
    res["deployed_per_class_f1"] = dict(zip(CLASSES, [float(x) for x in macro_f1(y, p)]))
    res["deployed_confusion"] = [[int(((y == i) & (p == j)).sum()) for j in range(4)] for i in range(4)]
    (out / "stats.json").write_text(json.dumps(res, indent=2))

    pc = lambda x: f"{100 * x:.1f}"  # noqa: E731
    md = [f"# Session-level CV statistics ({out.name})", "",
          f"Folds {folds}; {res['clips']:,} test clips from {res['sessions']} sessions; class counts "
          f"{dict(zip(CLASSES, res['class_counts']))}. Cluster bootstrap: {a.boot} resamples of sessions, seed {a.seed}.", "",
          "| model | accuracy mean ± SD over folds | pooled accuracy [95% CI] | pooled macro-F1 |", "|---|---|---|---|"]
    for k, m in res["models"].items():
        md.append(f"| {k} | {pc(m['acc_mean'])} ± {pc(m['acc_sd'])} | {pc(m['pooled_acc'])} [{pc(m['ci95'][0])}, "
                  f"{pc(m['ci95'][1])}] | {pc(m['pooled_macro_f1'])} |")
    md += ["", "| comparison | a | b | Δ points [95% CI] | McNemar χ² | p |", "|---|---|---|---|---|---|"]
    for label, r in res["pairs"].items():
        m = r["mcnemar"]
        md.append(f"| {label} | {r['a']} | {r['b']} | {100 * r['delta']:+.1f} [{100 * r['ci95'][0]:+.1f}, "
                  f"{100 * r['ci95'][1]:+.1f}] | {m['chi2']:.1f} | {m['p']:.2g} |")
    md += ["", "Deployed model (no_kd/tinyfeeder_final): per-class F1 " +
           ", ".join(f"{c} {v:.3f}" for c, v in res["deployed_per_class_f1"].items()),
           "", "Confusion matrix (rows: true None/Weak/Medium/Strong):", ""]
    md += ["    " + " ".join(f"{v:6d}" for v in row) for row in res["deployed_confusion"]]
    (out / "stats.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
