"""
Generate every figure and results table used in the report from the saved outputs, so no number in the
report is typed by hand.

    python scripts/make_report_figures.py

Reads   outputs/eval_AI-for-Vision-Dataset_{val,test}/{questions,images}.csv,
        outputs/experiments/{registration,data,features}.csv, data/templates/, data/synthetic/, data/stress_test/
Writes  report/figures/*.pdf   and   report/tables/*.tex
Missing inputs are skipped with a message.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIG, TAB = ROOT / "report" / "figures", ROOT / "report" / "tables"
OUT = ROOT / "outputs"
DATA = ROOT / "data" / "AI-for-Vision-Dataset"

# palette (validated reference instance): blue, orange; sequential blue ramp; text inks
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
    "font.family": "DejaVu Sans",
})


def ok(path, what):
    if not Path(path).exists():
        print(f"  skip {what}: {path} not found")
        return False
    return True


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=160)
    plt.close(fig)
    print("  figure", name)


def table(df: pd.DataFrame, name: str, caption: str, label: str, fmt=None, bold_row=None):
    """Write a booktabs table (no pandas.to_latex dependency on jinja2)."""
    TAB.mkdir(parents=True, exist_ok=True)
    fmt = fmt or {}
    cols = list(df.columns)
    esc = lambda s: str(s).replace("%", r"\%").replace("_", r"\_").replace("&", r"\&").replace("#", r"\#")
    lines = [r"\begin{table}[t]", r"\centering", r"\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{l" + "r" * (len(cols) - 1) + "}", r"\toprule",
             " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
    for i, (_, row) in enumerate(df.iterrows()):
        cells = []
        for c in cols:
            v = row[c]
            s = fmt[c](v) if c in fmt and pd.notna(v) else ("--" if pd.isna(v) else esc(v))
            cells.append(rf"\textbf{{{s}}}" if bold_row is not None and i == bold_row else s)
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n")
    print("  table ", name)


pct = lambda v: f"{100 * float(v):.1f}"
pct2 = lambda v: f"{100 * float(v):.2f}"
num2 = lambda v: f"{float(v):.2f}"


# ------------------------------------------------------------------------------ main results
def load_eval(split):
    d = OUT / f"eval_AI-for-Vision-Dataset_{split}"
    if not ok(d / "questions.csv", f"{split} results"):
        return None, None
    q = pd.read_csv(d / "questions.csv", dtype={"label": str, "truth": str, "pred": str, "raw": str}, low_memory=False)
    i = pd.read_csv(d / "images.csv", dtype={"sn_true": str, "sn_pred": str})
    q["correct"] = q["correct"].astype(str) == "True"
    return q, i


def main_results(Q, I):
    import evaluate as ev
    rows = []
    for split in ("val", "test"):
        q, i = Q.get(split), I.get(split)
        if q is None:
            continue
        s = ev.summarise(q, i)
        rows.append({"split": split, "images": s["images"], "forms": s["forms"],
                     "per-question acc. (%)": s["per_question_accuracy"], "student-number acc. (%)": s["student_number_accuracy"],
                     "exact-form acc. (%)": s["exact_form_accuracy"], "wrong letters / image": s["wrong_letters_per_image"],
                     "missed / image": s["missed_answers_per_image"], "processed (%)": s["processed_ok"]})
        if split == "test":
            sub = i[i.sheet == "s3231_0to9"]
            if len(sub):
                qs = q[q.image.isin(sub.image)]
                rows.append({"split": "test, real 0-9 sheet", "images": len(sub), "forms": sub.form_id.nunique(),
                             "per-question acc. (%)": qs.correct.mean(), "student-number acc. (%)": sub.sn_correct.mean(),
                             "exact-form acc. (%)": sub.exact_form.mean(),
                             "wrong letters / image": (qs.outcome == "WRONG letter").sum() / len(sub),
                             "missed / image": (qs.outcome == "missed (null)").sum() / len(sub),
                             "processed (%)": (sub.status == "ok").mean()})
    if rows:
        f = {c: pct for c in ("per-question acc. (%)", "student-number acc. (%)", "exact-form acc. (%)", "processed (%)")}
        f.update({"wrong letters / image": num2, "missed / image": num2})
        table(pd.DataFrame(rows), "main_results",
              "Final system on the class dataset. Validation was used for all tuning; the test split was evaluated once. "
              "Metrics per image (each form has up to three images).", "tab:main", f)


def by_kind(Q, I):
    rows = []
    for split in ("val", "test"):
        q, i = Q.get(split), I.get(split)
        if q is None:
            continue
        for k, g in q.groupby("kind"):
            ii = i[i.kind == k]
            rows.append({"split": split, "kind": k, "q": g.correct.mean(), "sn": ii.sn_correct.mean(),
                         "exact": ii.exact_form.mean(), "ok": (ii.status == "ok").mean()})
    if not rows:
        return
    d = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1))
    kinds = ["scan", "photo", "hard"]
    x = np.arange(len(kinds))
    for ax, (m, title, lo) in zip(axes, [("q", "per-question accuracy", 0.94), ("sn", "student-number accuracy", 0.8),
                                         ("ok", "images processed", 0.9)]):
        for j, (split, col) in enumerate([("val", BLUE), ("test", ORANGE)]):
            v = [d[(d.split == split) & (d.kind == k)][m].mean() for k in kinds]
            ax.bar(x + (j - 0.5) * 0.36, v, 0.34, color=col, label=split, edgecolor="white", linewidth=1)
        ax.set_xticks(x, kinds)
        ax.set_ylim(lo, 1.0)
        ax.set_title(title, fontsize=8, color=INK)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[0].legend(loc="lower left", fontsize=7)
    fig.subplots_adjust(wspace=0.45)
    save(fig, "by_kind")
    t = d.pivot_table(index="kind", columns="split", values=["q", "sn", "exact"]).reindex(kinds)
    t.columns = [f"{a} {b}" for a, b in t.columns]
    t = t.reset_index().rename(columns=lambda c: c.replace("q ", "question ").replace("sn ", "stud.no. ").replace("exact ", "exact "))
    table(t, "by_kind", "Accuracy (\\%) by image type.", "tab:kind", {c: pct for c in t.columns if c != "kind"})


def confusion_fig(Q):
    q = Q.get("test")
    if q is None:
        return
    import evaluate as ev
    cm = ev.confusion(q)
    norm = cm.div(cm.sum(1), axis=0)
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    ax.grid(False)
    ax.imshow(norm.values, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#519ced", "#1757ac"]),
              vmin=0, vmax=1)
    ax.set_xticks(range(cm.shape[1]), cm.columns)
    ax.set_yticks(range(cm.shape[0]), cm.index)
    ax.set_xlabel("prediction")
    ax.set_ylabel("label")
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            v = int(cm.values[r, c])
            ax.text(c, r, f"{v}", ha="center", va="center", fontsize=6.5, color="white" if norm.values[r, c] > 0.55 else INK)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "confusion_test")


def invalid_types(Q):
    rows = []
    for split in ("val", "test"):
        q = Q.get(split)
        if q is None or not (DATA / "labels" / "labels.csv").exists():
            continue
        lab = pd.read_csv(DATA / "labels" / "labels.csv", dtype=str).set_index("form_id")

        def kind(r):
            if r["category"] != "invalid":
                return r["category"]
            if r["label"] != "?":
                return "multiple"
            m = re.search(r"q%s\s*:\s*([a-z ]+?)\s+[A-E]" % r["q"], str(lab.loc[r["form_id"], "sloppy"]), re.I)
            k = m.group(1).strip().lower() if m else "other"
            return "multiple" if "multi" in k else k
        t = q.apply(kind, axis=1)
        g = q.groupby(t).correct.agg(["count", "mean"])
        for k, r in g.iterrows():
            rows.append({"label type": k, "split": split, "n": int(r["count"]), "acc": r["mean"]})
    if rows:
        d = pd.DataFrame(rows).pivot_table(index="label type", columns="split", values=["n", "acc"])
        d.columns = [f"{b} {'n' if a == 'n' else 'correct (%)'}" for a, b in d.columns]
        d = d.reset_index()
        order = ["letter", "blank", "multiple", "circle", "cross", "tick", "faint", "other"]
        d["o"] = d["label type"].map({k: i for i, k in enumerate(order)}).fillna(99)
        d = d.sort_values("o").drop(columns="o")
        f = {c: pct for c in d.columns if "correct" in c}
        f.update({c: (lambda v: f"{int(v)}") for c in d.columns if c.endswith(" n")})
        table(d, "label_types", "Per-question accuracy by label type. Blank and invalid questions are correct only when "
              "output as null.", "tab:types", f)


# ------------------------------------------------------------------------------ ablations
def ablations():
    p = OUT / "experiments" / "registration.csv"
    if ok(p, "registration ablation"):
        d = pd.read_csv(p)
        t = d[["variant", "per_question_acc", "per_question_acc_hard", "student_number_acc", "exact_form_acc",
               "wrong_letters_per_image", "processed_ok"]].copy()
        t.columns = ["stages", "question", "question (hard)", "stud. no.", "exact form", "wrong / img", "processed"]
        table(t, "ablation_registration", "Registration ablation (end-to-end, 149 validation images): stages added one "
              "at a time; accuracies in \\%.", "tab:reg",
              {"question": pct, "question (hard)": pct, "stud. no.": pct, "exact form": pct, "wrong / img": num2,
               "processed": pct}, bold_row=len(t) - 1)
        fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2), sharey=True)
        y = np.arange(len(d))[::-1]
        names = [re.sub(r"^\d+ ", "", v).replace(" (FULL)", "") for v in d.variant]
        for ax, (m, title) in zip(axes, [("per_question_acc", "per-question accuracy"),
                                         ("student_number_acc", "student-number accuracy"),
                                         ("exact_form_acc", "exact-form accuracy")]):
            v = d[m].to_numpy()
            ax.barh(y, v, 0.62, color=[BLUE] * (len(d) - 1) + ["#1757ac"], edgecolor="white", linewidth=1)
            lo = max(0, min(v) - 0.08)
            ax.set_xlim(lo, min(1, max(v) + 0.04))
            for yy, vv in zip(y, v):
                ax.text(vv + 0.002, yy, f"{100 * vv:.1f}", va="center", fontsize=6.5, color=INK)
            ax.set_title(title, fontsize=8, color=INK)
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
            ax.grid(axis="y", visible=False)
        axes[0].set_yticks(y, names)
        save(fig, "ablation_registration")

    p = OUT / "experiments" / "data.csv"
    if ok(p, "data ablation"):
        d = pd.read_csv(p)
        t = d[["variant", "question_acc", "answered_acc", "invalid_as_null", "student_number_acc", "exact_form_acc"]].copy()
        t.columns = ["training data", "question", "answered", "invalid→null", "stud. no.", "exact form"]
        t["training data"] = t["training data"].str.replace(" (FULL)", "", regex=False)
        table(t, "ablation_data", "Training-data ablation (bubble classifier retrained, evaluated on validation; "
              "accuracies in \\%).", "tab:data", {c: pct for c in t.columns[1:]}, bold_row=len(t) - 1)

    p = OUT / "experiments" / "features.csv"
    if ok(p, "feature ablation"):
        d = pd.read_csv(p)
        t = d[["variant", "question_acc", "invalid_as_null", "student_number_acc", "exact_form_acc", "false_answers_per_form"]].copy()
        t.columns = ["model / features", "question", "invalid→null", "stud. no.", "exact form", "wrong / img"]
        t["model / features"] = t["model / features"].str.replace(" (FULL)", "", regex=False)
        table(t, "ablation_features", "Bubble-classifier ablation on validation: rule baseline, all features, and each "
              "feature group removed (accuracies in \\%).", "tab:feat",
              {"question": pct, "invalid→null": pct, "stud. no.": pct, "exact form": pct, "wrong / img": num2}, bold_row=1)
        full = d[d.variant.str.contains("FULL")].iloc[0]
        sub = d[d.variant.str.startswith("without")]
        fig, axes = plt.subplots(1, 2, figsize=(6.4, 1.9), sharey=True)
        y = np.arange(len(sub))[::-1]
        for ax, (m, title) in zip(axes, [("question_acc", "Δ per-question accuracy (points)"),
                                         ("exact_form_acc", "Δ exact-form accuracy (points)")]):
            delta = 100 * (sub[m].to_numpy() - full[m])
            ax.barh(y, delta, 0.6, color=BLUE, edgecolor="white", linewidth=1)
            ax.axvline(0, color=INK2, linewidth=0.8)
            for yy, vv in zip(y, delta):
                ax.text(vv + (0.05 if vv >= 0 else -0.05) * (abs(delta).max() / 2 + 0.1), yy, f"{vv:+.1f}",
                        va="center", ha="left" if vv >= 0 else "right", fontsize=6.5, color=INK)
            ax.set_title(title, fontsize=8, color=INK)
            ax.grid(axis="y", visible=False)
            lim = max(abs(delta).max() * 1.35, 0.3)
            ax.set_xlim(-lim, lim * 0.5)
        axes[0].set_yticks(y, [v.replace("without ", "− ") for v in sub.variant])
        save(fig, "ablation_features")


# ------------------------------------------------------------------------------ images
def crop(img, frac):
    h, w = img.shape[:2]
    y0, y1, x0, x1 = frac
    return img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]


def show_row(images, titles, name, height=3.0):
    fig, axes = plt.subplots(1, len(images), figsize=(7.0, height))
    for ax, im, t in zip(np.atleast_1d(axes), images, titles):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(t, fontsize=7.5, color=INK)
        ax.axis("off")
    save(fig, name)


def templates_fig():
    t8, t9 = ROOT / "data/templates/s3231_0to8.png", ROOT / "data/templates/s3231_0to9.png"
    if ok(t8, "templates") and ok(t9, "templates"):
        a, b = cv2.imread(str(t8)), cv2.imread(str(t9))
        f = (0.03, 0.30, 0.35, 1.0)
        show_row([crop(a, f), crop(b, f)], ["spec / class sheet: digits 0–8, grey field boxes",
                                            "real exam sheet (template built from p19 scans): digits 0–9"], "templates", 2.4)


def synthetic_fig():
    d = ROOT / "data/synthetic/images/s001"
    files = [d / f"s001-f01-{k}.jpg" for k in ("scan", "photo", "hard")]
    if all(ok(f, "synthetic example") for f in files):
        show_row([cv2.imread(str(f)) for f in files], ["synthetic: scan", "synthetic: photo", "synthetic: hard"], "synthetic", 3.4)


def examples_fig(I):
    """Annotated success / failure examples on VALIDATION images (ground truth used as the answer key)."""
    i = I.get("val")
    if i is None or not ok(DATA / "labels" / "labels.csv", "examples (labels)"):
        return
    from src.pipeline import OMRPipeline
    from src.visualization import annotate
    from src.registration import draw_registration
    import evaluate as ev
    lab = pd.read_csv(DATA / "labels" / "labels.csv", dtype=str).set_index("form_id")
    pipe = OMRPipeline()
    okd = i[i.status == "ok"]
    picks = [(okd[okd.kind == "hard"].sort_values("q_acc", ascending=False).image.iloc[0], "success: hard photo"),
             (okd.sort_values("q_acc").image.iloc[0], "failure: lowest-accuracy registered image")]
    ims, titles = [], []
    for rel, t in picks:
        fid = i.set_index("image").form_id[rel]
        key = {str(q): ev.truth_answer(lab.loc[fid, f"q{q}"]) for q in range(1, 121)}
        pred, diag = pipe.process(DATA / "images" / rel)
        ims.append(crop(annotate(diag, pred, None, answer_key=key, max_width=1400), (0.0, 0.62, 0.0, 1.0)))
        titles.append(f"{t} ({Path(rel).stem})")
    show_row(ims, titles, "examples_val", 5.2)
    # registration of a curved real 0-9 page (train student p03; geometry only, no labels used)
    p = ROOT / "data/stress_test/p03/p03-f08-scan.jpg"
    if p.exists():
        r = pipe.registrar.register(cv2.imread(str(p)))
        if r.warped is not None:
            show_row([cv2.imread(str(p)), draw_registration(r, 1240)],
                     ["input: curved low-resolution 'scan' (p03, real 0–9 sheet)", "registered grid after timing-mark correction"],
                     "registration_curved", 4.6)


def main():
    print("report figures & tables ->", FIG.parent)
    Q, I = {}, {}
    for s in ("val", "test"):
        Q[s], I[s] = load_eval(s)
    Q = {k: v for k, v in Q.items() if v is not None}
    I = {k: v for k, v in I.items() if v is not None}
    main_results(Q, I)
    by_kind(Q, I)
    confusion_fig(Q)
    invalid_types(Q)
    ablations()
    templates_fig()
    synthetic_fig()
    examples_fig(I)


if __name__ == "__main__":
    main()
