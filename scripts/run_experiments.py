"""
Ablation experiments for the report. All results on the class VALIDATION split (never test).

  python scripts/run_experiments.py --exp registration      # end-to-end, re-registers val images per variant
  python scripts/run_experiments.py --exp data              # which training data helps (cached bubble tables)
  python scripts/run_experiments.py --exp features          # which feature groups matter (cached bubble tables)
  python scripts/run_experiments.py --exp all

registration: the full pipeline is run with refinement stages added one at a time (the bubble classifier
              is the final one in models/). Metrics: per-question / student-number / exact-form accuracy,
              wrong letters per image, share of images processed, time.
data/features: the bubble classifier is retrained on train-split tables (same settings, same seed), its
              thresholds re-tuned on a val subset, and evaluated on the val tables.
              For speed, 25% of the EMPTY training bubbles are used (weight x4); all filled/sloppy are kept.
Writes outputs/experiments/<exp>.csv and appends to outputs/experiments/experiments.md.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "outputs" / "experiments"
BUB = ROOT / "outputs" / "bubbles"
DATA = ROOT / "data" / "AI-for-Vision-Dataset"

# ------------------------------------------------------------------------------ registration ablation
REG_VARIANTS = [
    ("1 SIFT homography only", dict(second_pass=False, marks=False, blocks=False, rows=False, slipfix=False), False),
    ("2 + 2nd-pass homography", dict(second_pass=True, marks=False, blocks=False, rows=False, slipfix=False), False),
    ("3 + timing-mark correction", dict(second_pass=True, marks=True, blocks=False, rows=False, slipfix=False), False),
    ("4 + block refinement", dict(second_pass=True, marks=True, blocks=True, rows=False, slipfix=False), False),
    ("5 + row refinement", dict(second_pass=True, marks=True, blocks=True, rows=True, slipfix=False), False),
    ("6 + row-slip check", dict(second_pass=True, marks=True, blocks=True, rows=True, slipfix=True), False),
    ("7 + bubble-row relocation (FULL)", dict(), True),
]
_W = {}


def _init(stages, relocate):
    import cv2
    cv2.setNumThreads(1)
    from src.pipeline import OMRPipeline
    _W["pipe"] = OMRPipeline(reg_stages=stages, relocate_rows=relocate)


def _run(job):
    path, rel, fid, kind = job
    pred, diag = _W["pipe"].process(path)
    return {"image": rel, "form_id": fid, "kind": kind, "status": diag.get("status"), "sheet": diag.get("sheet"),
            "time_s": diag.get("time_s"), "pred": pred, "raw": {str(k): v for k, v in diag.get("raw", {}).items()}}


def exp_registration(args):
    import evaluate as ev
    labels = pd.read_csv(DATA / "labels" / "labels.csv", dtype=str).set_index("form_id")
    jobs = ev.list_jobs(DATA, labels, "val")
    forms = sorted({j[2] for j in jobs})
    rng = np.random.default_rng(0)
    keep = set(rng.choice(forms, size=min(args.forms, len(forms)), replace=False))
    jobs = [j for j in jobs if j[2] in keep]
    print(f"registration ablation on {len(jobs)} val images ({len(keep)} forms), {args.workers} workers")
    rows = []
    for name, stages, relocate in REG_VARIANTS:
        t0 = time.time()
        with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(stages, relocate)) as pool:
            res = list(tqdm(pool.imap(_run, jobs, chunksize=2), total=len(jobs), desc=name[:28]))
        q = ev.per_question_table(res, labels)
        i = ev.per_image_table(res, labels, q)
        s = ev.summarise(q, i)
        hard = q[q.kind == "hard"].correct.mean()
        rows.append({"variant": name, "per_question_acc": s["per_question_accuracy"],
                     "per_question_acc_hard": round(float(hard), 4),
                     "student_number_acc": s["student_number_accuracy"], "exact_form_acc": s["exact_form_accuracy"],
                     "wrong_letters_per_image": s["wrong_letters_per_image"], "processed_ok": s["processed_ok"],
                     "time_s_mean_parallel": s["time_s_mean"], "wall_s": round(time.time() - t0, 1)})
        print(pd.DataFrame(rows).tail(1).to_string(index=False, header=len(rows) == 1))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------ classifier experiments
def _fast_train_table(df, frac=0.25, seed=0):
    lab = df[df.target.notna() & df.reliable]
    empty = lab[lab.target == 0].sample(frac=frac, random_state=seed)
    keep = pd.concat([empty, lab[lab.target != 0]])
    w = np.where(keep.target == 0, 1 / frac, np.where(keep.target == 1, 3.0, 6.0))
    return keep, w


def _fit_eval(train_df, val_df, val_sub, features, label):
    from src.mcq_detection import LearnedModel
    import train_bubble_classifier as tb
    t0 = time.time()
    tr, w = _fast_train_table(train_df)
    m = LearnedModel(features=features).fit(tr, tr.target.astype(int).to_numpy(), sample_weight=w)
    best = None
    ps = m.predict_proba(val_sub)
    for tf in (0.4, 0.5, 0.6):
        for t2 in sorted({0.25, tf}):
            r, s = tb.evaluate(val_sub, ps, tf, 0.2, t2)
            sc = r.correct.mean() + 0.2 * s.correct.mean()
            if best is None or sc > best[0]:
                best = (sc, tf, t2)
    r, s = tb.evaluate(val_df, m.predict_proba(val_df), best[1], 0.2, best[2])
    out = {"variant": label, **tb.summary(r, s), "n_train_images": int(train_df.image.nunique()),
           "n_features": len(features), "train_s": round(time.time() - t0, 1)}
    print({k: out[k] for k in ("variant", "question_acc", "invalid_as_null", "student_number_acc", "exact_form_acc")})
    return out


def _load_tables():
    import train_bubble_classifier as tb
    cl = pd.read_csv(DATA / "labels" / "labels.csv", dtype=str).set_index("form_id")
    T = {}
    for k, f in [("class", "AI-for-Vision-Dataset_train"), ("synthetic", "synthetic_train"), ("real09", "stress_test_train")]:
        p = BUB / f"{f}.csv.gz"
        if p.exists():
            print("loading", p.name)
            T[k] = tb.load([p], cl)
    print("loading val")
    va = tb.load([BUB / "AI-for-Vision-Dataset_val.csv.gz"], cl).reset_index(drop=True)
    imgs = pd.Series(va.image.unique()).sample(min(120, va.image.nunique()), random_state=0)
    sub = va[va.image.isin(imgs)].reset_index(drop=True)
    return T, va, sub


def exp_data(args, tables=None):
    from src.mcq_detection import FEATURES
    T, va, sub = tables or _load_tables()
    variants = [("synthetic only", ["synthetic"]), ("class only", ["class"]),
                ("class + synthetic", ["class", "synthetic"]), ("class + synthetic + real 0-9 (FULL)", ["class", "synthetic", "real09"])]
    rows = []
    for name, parts in variants:
        if not all(p in T for p in parts):
            continue
        rows.append(_fit_eval(pd.concat([T[p] for p in parts], ignore_index=True), va, sub, FEATURES, name))
    return pd.DataFrame(rows)


FEATURE_GROUPS = {
    "red channel": ["r_box", "r_ctr", "r_ring", "r_dark", "r_box_ex", "r_ctr_ex", "r_ring_ex", "r_dark_ex", "r_ex_z",
                    "ctr_minus_ring", "rel_sheet_fill", "rel_sheet_ctr"],
    "centre/ring shape": ["g_ctr", "g_ring", "r_ctr", "r_ring", "g_ctr_ex", "g_ring_ex", "r_ctr_ex", "r_ring_ex",
                          "ctr_minus_ring", "rel_sheet_ctr"],
    "own-blank baseline (excess)": ["g_box_ex", "g_ctr_ex", "g_ring_ex", "r_box_ex", "r_ctr_ex", "r_ring_ex", "r_dark_ex",
                                    "r_ex_z", "g_ex_z", "ctr_minus_ring", "rel_sheet_fill", "rel_sheet_fill_g", "rel_sheet_ctr"],
    "writer-relative darkness": ["rel_sheet_fill", "rel_sheet_fill_g", "rel_sheet_ctr"],
    "row context": ["row_rank", "row_gap", "row_ratio", "row_rel"],
}


def exp_features(args, tables=None):
    from src.mcq_detection import FEATURES, RuleModel
    import train_bubble_classifier as tb
    T, va, sub = tables or _load_tables()
    train = pd.concat([T[k] for k in ("class", "synthetic", "real09") if k in T], ignore_index=True)
    rows = []
    # rule baseline for reference
    best = None
    rm = RuleModel()
    for tf in (0.3, 0.4, 0.5):
        r, s = tb.evaluate(sub, rm.predict_proba(sub), tf, 0.2, tf)
        if best is None or r.correct.mean() > best[0]:
            best = (r.correct.mean(), tf)
    r, s = tb.evaluate(va, rm.predict_proba(va), best[1], 0.2, best[1])
    rows.append({"variant": "rule baseline (1 threshold)", **tb.summary(r, s), "n_features": 1})
    rows.append(_fit_eval(train, va, sub, FEATURES, "all features (FULL)"))
    for g, cols in FEATURE_GROUPS.items():
        feats = [f for f in FEATURES if f not in cols]
        rows.append(_fit_eval(train, va, sub, feats, f"without {g}"))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=["registration", "data", "features", "all"], default="all")
    ap.add_argument("--forms", type=int, default=50, help="val forms for the registration ablation (x3 images)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    md = OUT / "experiments.md"
    todo = ["registration", "data", "features"] if args.exp == "all" else [args.exp]
    tables = None
    for e in todo:
        if e in ("data", "features") and tables is None:
            tables = _load_tables()
        df = {"registration": lambda: exp_registration(args), "data": lambda: exp_data(args, tables),
              "features": lambda: exp_features(args, tables)}[e]()
        df.to_csv(OUT / f"{e}.csv", index=False)
        try:
            table = df.to_markdown(index=False)  # needs the 'tabulate' package
        except ImportError:
            table = "```\n" + df.to_string(index=False) + "\n```"
        with open(md, "a") as f:
            f.write(f"\n## {e} ablation ({time.strftime('%Y-%m-%d %H:%M')}, class val)\n\n{table}\n")
        print(f"\n=== {e} ===\n{df.to_string(index=False)}\n-> {OUT / (e + '.csv')}")


if __name__ == "__main__":
    main()
