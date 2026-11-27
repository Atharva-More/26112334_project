"""
Train the bubble classifier on TRAIN, tune decision thresholds on VAL, compare with the rule baseline.

  python scripts/train_bubble_classifier.py \
      --train outputs/bubbles/AI-for-Vision-Dataset_train.csv.gz outputs/bubbles/synthetic_train.csv.gz \
      --val   outputs/bubbles/AI-for-Vision-Dataset_val.csv.gz

Reports (on VAL, per question = what predict.py outputs):
  accuracy            : prediction (letter or null) equals the label (letter or null)
  answered accuracy   : on questions whose label is a single letter
  blank / invalid     : how often blank ('-') and invalid ('BD', '?') questions are output as null
  false answers       : a letter output where the label is null, or the wrong letter
  student number      : whole-number accuracy (8 digits, or null when invalid)
Saves models/bubble_clf.joblib and models/bubble_thresholds.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.mcq_detection import (FEATURES, FILLED, LearnedModel, OPTIONS, RuleModel, add_sheet_features,  # noqa: E402
                               bubble_targets, decide)


def load(paths, class_labels=None):
    dfs = []
    for p in paths:
        d = pd.read_csv(p, low_memory=False)
        if class_labels is not None and d.form_id.str.startswith("p").any():
            d = retarget(d, class_labels)  # MCQ targets from the current label parser (no rebuild needed)
        if "rel_sheet_fill" not in d:
            d = add_sheet_features(d)
        dfs.append(d)
    return pd.concat(dfs, ignore_index=True)


def retarget(d, labels):
    """Re-derive per-bubble MCQ targets from labels.csv (e.g. 'q5:multiple B D' -> B and D FILLED)."""
    stats = {"multiple": 0, "sloppy": 0, "unparsed": 0}
    new = pd.Series(np.nan, index=d.index)
    mcq = d.kind == "mcq"
    for fid, g in d[mcq].groupby("form_id"):
        t = bubble_targets(labels.loc[fid])
        new.loc[g.index] = [t.get((q, o), np.nan) for q, o in zip(g.q, g.opt)]
    new.loc[~mcq] = d.loc[~mcq, "target"]
    d = d.assign(target=new)
    q = d[mcq & (d.label_code == "?") & (d.opt == "A")]
    for (img, qq), gg in d[mcq & (d.label_code == "?")].groupby(["image", "q"]):
        t = gg.target
        stats["unparsed" if t.isna().all() else ("multiple" if (t == 1).sum() > 1 else "sloppy")] += 1
    print(f"  re-targeted {d.image.nunique()} images; '?' questions -> {stats}")
    return d


def truth_of(code: str):
    return code if (isinstance(code, str) and len(code) == 1 and code in OPTIONS) else None


def category(code: str):
    if isinstance(code, str) and len(code) == 1 and code in OPTIONS:
        return "letter"
    if code in ("-", "nan") or (isinstance(code, float) and np.isnan(code)):
        return "blank"
    if code == "!":
        return "unreliable"
    return "invalid"


def evaluate(df, proba, t_fill, t_sloppy, t_second=None):
    rows, sn_rows = [], []
    for img, g in df.groupby("image", sort=False):
        idx = g.index.to_numpy()
        d = decide(g, proba[idx], t_fill, t_sloppy, t_second=t_second)
        labels = g[g.kind == "mcq"].groupby("q").label_code.first()
        for q, code in labels.items():
            pr = d["answers"].get(q)
            rows.append({"image": img, "q": q, "label": code, "pred": pr, "raw": d["raw"].get(q),
                         "img_kind": g.img_kind.iloc[0], "sheet": g.sheet.iloc[0]})
        sn_label = str(g[g.kind == "sn"].label_code.iloc[0]) if (g.kind == "sn").any() else None
        sn_true = sn_label if sn_label and sn_label.isdigit() and len(sn_label) == 8 else None
        sn_rows.append({"image": img, "true": sn_true, "pred": d["student_number"], "img_kind": g.img_kind.iloc[0]})
    r = pd.DataFrame(rows)
    r["truth"] = r.label.map(truth_of)
    same = lambda a, b: (pd.isna(a) and pd.isna(b)) or a == b  # null == null counts as correct
    r["correct"] = [same(a, b) for a, b in zip(r.pred, r.truth)]
    r["cat"] = r.label.map(category)
    s = pd.DataFrame(sn_rows)
    s["correct"] = [same(a, b) for a, b in zip(s.pred, s.true)]
    return r, s


def summary(r, s):
    out = {
        "question_acc": r.correct.mean(),
        "answered_acc": r[r.cat == "letter"].correct.mean(),
        "blank_as_null": r[r.cat == "blank"].pred.isna().mean(),
        "invalid_as_null": r[r.cat == "invalid"].pred.isna().mean(),
        "false_answers_per_form": ((~r.correct) & r.pred.notna()).sum() / r.image.nunique(),
        "missed_answers_per_form": (r.pred.isna() & r.truth.notna()).sum() / r.image.nunique(),
        "student_number_acc": s.correct.mean(),
        "exact_form_acc": r.groupby("image").correct.all().mean(),
    }
    return {k: round(float(v), 4) for k, v in out.items()}


def tune(df, proba):
    best = None
    for tf in [0.4, 0.5, 0.6, 0.7]:
        for ts in [0.2, 0.3, 0.5]:
            for t2 in sorted({0.15, 0.25, 0.35, tf}):
                if t2 > tf:
                    continue
                r, s = evaluate(df, proba, tf, ts, t2)
                score = r.correct.mean() + 0.2 * s.correct.mean()
                if best is None or score > best[0]:
                    best = (score, tf, ts, t2)
    return best[1], best[2], best[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True, type=Path)
    ap.add_argument("--val", nargs="+", required=True, type=Path)
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--out", type=Path, default=Path("outputs/bubble_eval"))
    ap.add_argument("--tune-subsample", type=int, default=150, help="val images used for threshold search")
    ap.add_argument("--class-labels", type=Path, default=Path("data/AI-for-Vision-Dataset/labels/labels.csv"))
    args = ap.parse_args()
    args.models.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)

    cl = pd.read_csv(args.class_labels, dtype=str).set_index("form_id") if args.class_labels.exists() else None
    print("loading train"); tr = load(args.train, cl)
    print("loading val"); va = load(args.val, cl)
    trl = tr[tr.target.notna() & tr.reliable]
    print(f"train: {tr.image.nunique()} images, {len(trl)} labelled bubbles "
          f"(filled {int((trl.target == 1).sum())}, sloppy {int((trl.target == 2).sum())})")
    print(f"val:   {va.image.nunique()} images")

    # class balance: filled/sloppy are rare -> weight them up
    y = trl.target.astype(int).to_numpy()
    w = np.choose(y, [1.0, 3.0, 6.0])
    model = LearnedModel().fit(trl, y, sample_weight=w)

    va = va.reset_index(drop=True)
    sub_imgs = pd.Series(va.image.unique()).sample(min(args.tune_subsample, va.image.nunique()), random_state=0)
    sub = va[va.image.isin(sub_imgs)].reset_index(drop=True)

    results = {}
    for name, m in [("rule", RuleModel()), ("learned", model)]:
        tf, ts, t2 = tune(sub, m.predict_proba(sub))
        r, s = evaluate(va, m.predict_proba(va), tf, ts, t2)
        results[name] = {"t_fill": tf, "t_sloppy": ts, "t_second": t2, **summary(r, s)}
        r.to_csv(args.out / f"val_questions_{name}.csv", index=False)
        s.to_csv(args.out / f"val_student_numbers_{name}.csv", index=False)
        print(f"\n=== {name} (thresholds fill={tf}, sloppy={ts}, second={t2}) ===")
        for k, v in results[name].items():
            print(f"  {k:24s} {v}")
        print("  by image kind:", r.groupby("img_kind").correct.mean().round(4).to_dict())
        print("  confusion (label category -> output):")
        r["out"] = np.where(r.pred.notna(), "letter", "null")
        print(pd.crosstab(r.cat, r.out).to_string())

    model.save(args.models / "bubble_clf.joblib")
    (args.models / "bubble_thresholds.json").write_text(json.dumps(
        {k: results["learned"][k] for k in ("t_fill", "t_sloppy", "t_second")}, indent=1))
    pd.DataFrame(results).T.to_csv(args.out / "summary.csv")
    print(f"\nsaved {args.models}/bubble_clf.joblib and bubble_thresholds.json; tables in {args.out}")


if __name__ == "__main__":
    main()
