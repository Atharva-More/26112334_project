"""
Evaluate the full prediction pipeline (exactly what predict.py runs) on a labelled split.

  python evaluate.py --root data/AI-for-Vision-Dataset --split val
  python evaluate.py --root data/AI-for-Vision-Dataset --split test          # report ONCE, at the end
  python evaluate.py --root data/synthetic --split val
  python evaluate.py --root data/stress_test --labels data/AI-for-Vision-Dataset/labels/labels.csv --split train
  python evaluate.py --split val --workers 1 --limit 30 --out outputs/eval_timing   # honest per-image time

Metrics (per image; every image of a form is evaluated separately):
  student-number accuracy  prediction == label (8 digits), or both null when the label is invalid
  per-question accuracy    prediction ('A'-'E' or null) == label (letter, or null for blank/invalid)
  exact-form accuracy      all 120 answers correct (also reported with the student number)
plus: confusion of label category (A-E / blank / invalid) vs prediction (A-E / null), wrong answers
(a letter output that is not the label) kept apart from missed answers (null where a letter was
expected) and from blank/invalid handling, results by image kind and sheet type, failures,
inference time and memory.

Writes <out>/questions.csv, <out>/images.csv, <out>/summary.json, <out>/preds/*.json.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

NAME = re.compile(r"^(p\d+|s\d+)-f?(\d+)-([a-z]+)", re.I)
OPTS = tuple("ABCDE")
_W = {}


# ------------------------------------------------------------------------------ labels
def truth_answer(code):
    return code if isinstance(code, str) and code in OPTS else None


def label_category(code):
    if isinstance(code, str) and code in OPTS:
        return "letter"
    if code in ("-", None) or (isinstance(code, float) and np.isnan(code)):
        return "blank"
    return "invalid"  # '?' (tick/cross/circle/faint/multiple) or 'BD'-style multiple marks


def truth_sn(code):
    return code if isinstance(code, str) and len(code) == 8 and code.isdigit() else None


def list_jobs(root: Path, labels: pd.DataFrame, split: str, limit: int = 0, students: str = ""):
    img_root = root / "images" if (root / "images").exists() else root
    files = sorted(p for p in img_root.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and "clean" not in p.stem)
    keep = {s.strip().lower() for s in students.split(",") if s.strip()}
    jobs = []
    for f in files:
        m = NAME.match(f.name)
        if not m:
            continue
        fid = f"{m.group(1).lower()}-f{int(m.group(2)):02d}"
        if fid not in labels.index or (split and labels.loc[fid, "split"] != split):
            continue
        if keep and m.group(1).lower() not in keep:
            continue
        kind = "hard" if m.group(3).lower().startswith("hard") else m.group(3).lower()
        jobs.append((str(f), str(f.relative_to(img_root)), fid, kind))
    return jobs[:limit] if limit else jobs


# ------------------------------------------------------------------------------ running
def _init(single_thread: bool = True):
    import cv2
    if single_thread:  # parallel workers: one OpenCV thread each, otherwise they fight for cores
        cv2.setNumThreads(1)
    from src.pipeline import OMRPipeline
    _W["pipe"] = OMRPipeline()


def _run(job):
    path, rel, fid, kind = job
    pred, diag = _W["pipe"].process(path)
    return {"image": rel, "form_id": fid, "kind": kind, "status": diag.get("status"), "sheet": diag.get("sheet"),
            "time_s": diag.get("time_s"), "pred": pred, "raw": {str(k): v for k, v in diag.get("raw", {}).items()},
            "sn_raw": diag.get("student_number_raw")}


def run_pipeline(jobs, workers: int):
    if workers <= 1:
        _init(single_thread=False)  # one process: let OpenCV use all cores (= what predict.py does)
        return [_run(j) for j in tqdm(jobs, desc="predict")]
    with mp.get_context("spawn").Pool(workers, initializer=_init) as pool:
        return list(tqdm(pool.imap(_run, jobs, chunksize=2), total=len(jobs), desc="predict"))


# ------------------------------------------------------------------------------ metrics
def per_question_table(results, labels):
    rows = []
    for r in results:
        lab = labels.loc[r["form_id"]]
        for q in range(1, 121):
            code = lab[f"q{q}"]
            rows.append({"image": r["image"], "form_id": r["form_id"], "kind": r["kind"], "sheet": r["sheet"],
                         "status": r["status"], "q": q, "label": code, "category": label_category(code),
                         "truth": truth_answer(code), "pred": r["pred"]["answers"][str(q)],
                         "raw": r["raw"].get(str(q))})
    d = pd.DataFrame(rows)
    same = [(pd.isna(a) and pd.isna(b)) or a == b for a, b in zip(d.pred, d.truth)]  # null == null is correct
    d["correct"] = same
    d["outcome"] = np.select(
        [d.correct & d.truth.notna(), d.correct & d.truth.isna(),
         d.pred.notna() & ~d.correct, d.pred.isna() & d.truth.notna()],
        ["right letter", "right null", "WRONG letter", "missed (null)"], "other")
    return d


def per_image_table(results, labels, qtab):
    rows = []
    g = qtab.groupby("image")
    for r in results:
        lab = labels.loc[r["form_id"]]
        t_sn = truth_sn(str(lab["student_number"]))
        p_sn = r["pred"]["student_number"]
        qa = g.get_group(r["image"])
        rows.append({"image": r["image"], "form_id": r["form_id"], "kind": r["kind"], "sheet": r["sheet"],
                     "status": r["status"], "time_s": r["time_s"],
                     "sn_true": t_sn, "sn_pred": p_sn, "sn_correct": (pd.isna(t_sn) and pd.isna(p_sn)) or t_sn == p_sn,
                     "q_acc": qa.correct.mean(), "all_answers_correct": bool(qa.correct.all()),
                     "n_wrong_letter": int((qa.outcome == "WRONG letter").sum()),
                     "n_missed": int((qa.outcome == "missed (null)").sum())})
    d = pd.DataFrame(rows)
    d["exact_form"] = d.all_answers_correct
    d["exact_form_with_sn"] = d.all_answers_correct & d.sn_correct
    return d


def confusion(qtab):
    lab = np.where(qtab.category == "letter", qtab.label, qtab.category)
    pr = qtab.pred.fillna("null")
    order_r = ["A", "B", "C", "D", "E", "blank", "invalid"]
    order_c = ["A", "B", "C", "D", "E", "null"]
    return pd.crosstab(pd.Series(lab, name="label"), pd.Series(pr, name="prediction")).reindex(index=order_r, columns=order_c, fill_value=0)


def summarise(qtab, itab):
    ok = itab.status == "ok"
    s = {
        "images": int(len(itab)), "forms": int(itab.form_id.nunique()),
        "processed_ok": round(float(ok.mean()), 4),
        "student_number_accuracy": round(float(itab.sn_correct.mean()), 4),
        "per_question_accuracy": round(float(qtab.correct.mean()), 4),
        "exact_form_accuracy": round(float(itab.exact_form.mean()), 4),
        "exact_form_accuracy_incl_student_number": round(float(itab.exact_form_with_sn.mean()), 4),
        "answered_questions_correct": round(float(qtab[qtab.category == "letter"].correct.mean()), 4),
        "blank_output_as_null": round(float(qtab[qtab.category == "blank"].pred.isna().mean()), 4),
        "invalid_output_as_null": round(float(qtab[qtab.category == "invalid"].pred.isna().mean()), 4),
        "wrong_letters_per_image": round(float((qtab.outcome == "WRONG letter").sum() / len(itab)), 3),
        "missed_answers_per_image": round(float((qtab.outcome == "missed (null)").sum() / len(itab)), 3),
        "time_s_mean": round(float(itab.time_s.mean()), 3), "time_s_p95": round(float(itab.time_s.quantile(0.95)), 3),
        "status_counts": itab.status.value_counts().to_dict(),
    }
    return s


def by_group(qtab, itab, col):
    a = qtab.groupby(col).correct.mean().rename("per_question_acc")
    b = itab.groupby(col).agg(images=("image", "size"), student_number_acc=("sn_correct", "mean"),
                              exact_form_acc=("exact_form", "mean"), processed_ok=("status", lambda s: (s == "ok").mean()))
    return b.join(a).round(4)


def peak_memory_mb():
    try:
        import resource  # not available on Windows
    except ImportError:
        return None
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / 1e6 if sys.platform == "darwin" else r / 1e3, 1)


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT / "data" / "AI-for-Vision-Dataset")
    ap.add_argument("--labels", type=Path, help="labels.csv (default <root>/labels/labels.csv)")
    ap.add_argument("--split", default="val", help="train / val / test (test: report once, at the end)")
    ap.add_argument("--students", default="", help="optional subset, e.g. p02,p10")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    labels = pd.read_csv(args.labels or args.root / "labels" / "labels.csv", dtype=str).set_index("form_id")
    out = args.out or ROOT / "outputs" / f"eval_{args.root.name}_{args.split}"
    (out / "preds").mkdir(parents=True, exist_ok=True)

    jobs = list_jobs(args.root, labels, args.split, args.limit, args.students)
    print(f"{len(jobs)} images ({args.root.name}, split={args.split}) -> {out}")
    results = run_pipeline(jobs, args.workers)
    for r in results:
        (out / "preds" / (Path(r["image"]).stem + ".json")).write_text(json.dumps(r["pred"], indent=1))

    qtab = per_question_table(results, labels)
    itab = per_image_table(results, labels, qtab)
    qtab.to_csv(out / "questions.csv", index=False)
    itab.to_csv(out / "images.csv", index=False)
    summ = summarise(qtab, itab)
    summ["peak_memory_mb_main_process"] = peak_memory_mb()
    (out / "summary.json").write_text(json.dumps(summ, indent=1))

    print("\n=== summary ===")
    for k, v in summ.items():
        print(f"  {k:42s} {v}")
    print("\n=== by image kind ===\n" + by_group(qtab, itab, "kind").to_string())
    print("\n=== by sheet type ===\n" + by_group(qtab, itab, "sheet").to_string())
    print("\n=== confusion: label (rows) vs prediction (cols) ===\n" + confusion(qtab).to_string())
    print("\n=== outcome by label category ===\n" + pd.crosstab(qtab.category, qtab.outcome).to_string())


if __name__ == "__main__":
    main()
