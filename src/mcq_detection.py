"""
Bubble reading: registered sheet -> per-bubble features -> filled / empty / sloppy -> answers.

Features (per bubble, measured on the registered image `RegistrationResult.warped`):
  * two channels, both illumination-normalised (paper ~240):
      g = grey (luminance)       - sees everything, also on greyscale scans
      r = red channel            - the sheet is printed in PINK, which nearly vanishes in red, while
                                   pencil (grey) and pen (blue/black) stay dark -> mark-specific
  * ink = mean(max(0, 232 - pixel)) in three regions: the bubble centre, the whole box, and a ring
    around it. A fill darkens the centre; a circle/tick/cross darkens the ring more than the centre.
  * excess over the bubble's OWN blank appearance: printed letters differ in ink (B/E > C) and prints
    differ in contrast, so each value is compared with the median of the same option in the other rows of
    the same column on the same sheet (most bubbles are unmarked, so the median is a blank bubble).
  * row context: how a bubble compares with the other 4 options of its question (rank, gap, ratio).

Safety net against residual misalignment (bent pages): before reading, each question row is re-located
within +-ROW_SEARCH px from its printed ink profile; if the printed row cannot be found there, the
question is marked unreliable and answered null instead of guessed.

Decision (per question), from per-bubble classes:
  exactly one FILLED          -> that letter
  two or more FILLED          -> invalid  (raw code e.g. 'BD')          -> null
  none FILLED, any SLOPPY     -> invalid  (raw '?': tick/cross/circle/faint) -> null
  none                        -> blank    (raw '-')                      -> null
Student number: same per column (digits 0-8 or 0-9); every column must give exactly one digit,
otherwise the whole number is null (a partly wrong student number is worse than none).
"""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

OPTIONS = "ABCDE"
EMPTY, FILLED, SLOPPY = 0, 1, 2
ROW_SEARCH = 12
FEATURES = [
    "g_box", "g_ctr", "g_ring", "r_box", "r_ctr", "r_ring", "r_dark",
    "g_box_ex", "g_ctr_ex", "g_ring_ex", "r_box_ex", "r_ctr_ex", "r_ring_ex", "r_dark_ex",
    "r_ex_z", "g_ex_z", "ctr_minus_ring", "row_rank", "row_gap", "row_ratio", "row_rel",
    "is_gray", "is_sn", "rel_sheet_fill", "rel_sheet_fill_g", "rel_sheet_ctr",
]


# ============================================================================ low level
def _normalise(ch: np.ndarray) -> np.ndarray:
    f = ch.astype(np.float32) + 1.0
    bg = cv2.GaussianBlur(f, (0, 0), 25)
    return np.clip(f / bg * 240.0, 0, 255)


def _ink(img: np.ndarray, x0, y0, x1, y1, level: float = 232.0) -> float:
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(img.shape[1], int(x1)), min(img.shape[0], int(y1))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float(np.mean(np.clip(level - img[y0:y1, x0:x1], 0, None)))


def _bubble_measures(g, r, box):
    x, y, w, h = box
    cx0, cx1 = x + 0.22 * w, x + 0.78 * w
    cy0, cy1 = y + 0.15 * h, y + 0.85 * h
    mx, my = 12, 9
    out = {}
    for name, im in (("g", g), ("r", r)):
        box_i = _ink(im, x, y, x + w, y + h)
        ctr_i = _ink(im, cx0, cy0, cx1, cy1)
        big = _ink(im, x - mx, y - my, x + w + mx, y + h + my)
        area_big = (w + 2 * mx) * (h + 2 * my)
        ring_i = max(0.0, (big * area_big - box_i * w * h) / max(area_big - w * h, 1))
        out[f"{name}_box"], out[f"{name}_ctr"], out[f"{name}_ring"] = box_i, ctr_i, ring_i
    sub = r[max(0, y):y + h, max(0, x):x + w]
    out["r_dark"] = float(np.mean(sub < 150)) if sub.size else 0.0  # strongly dark pixels (marks)
    return out


# ============================================================================ row safety net
def _relocate_row(g: np.ndarray, boxes: list, search: int = ROW_SEARCH):
    """Return (dy, ok): vertical shift that centres the printed ink of this row of boxes."""
    x0 = boxes[0][0]
    x1 = boxes[-1][0] + boxes[-1][2]
    h = boxes[0][3]
    yc = boxes[0][1] + h / 2
    span = int(search + 2.0 * h)
    y0, y1 = int(yc - span), int(yc + span)
    if y0 < 0 or y1 > g.shape[0]:
        return 0, True
    prof = np.clip(232 - g[y0:y1, x0:x1], 0, None).mean(1)
    k = max(3, int(h * 0.8)) | 1
    prof = np.convolve(prof, np.ones(k) / k, mode="same")  # ~bubble-height box filter
    centre = int(yc) - y0
    lo, hi = centre - 2 * search, centre + 2 * search
    seg = prof[max(0, lo):hi]
    if seg.size == 0 or seg.max() < 2.0:  # no printed ink at all (blank area / faded): trust the grid
        return 0, True
    peak = int(np.argmax(seg)) + max(0, lo) - centre
    if abs(peak) <= search:
        return peak, True
    return 0, False


# ============================================================================ features
def extract_features(warped: np.ndarray, layout: dict, relocate: bool = True) -> pd.DataFrame:
    """One row per bubble (120x5 MCQ + 8xD student number) with the FEATURES columns."""
    bgr = warped if warped.ndim == 3 else cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)
    b, gch, rch = cv2.split(bgr)
    is_gray = float(np.mean(np.abs(rch.astype(np.int16) - gch.astype(np.int16))) < 3.0)
    g = _normalise(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    r = _normalise(rch)
    unreliable = set(layout.get("unreliable_questions", []))
    rows = []
    for q in range(1, 121):
        boxes = [layout["questions"][str(q)][o] for o in OPTIONS]
        dy, ok = _relocate_row(g, boxes) if relocate else (0, True)
        for i, o in enumerate(OPTIONS):
            x, y, w, h = boxes[i]
            m = _bubble_measures(g, r, (x, y + dy, w, h))
            rows.append({"kind": "mcq", "q": q, "opt": o, "col": (q - 1) // 30, "row_dy": dy,
                         "reliable": ok and str(q) not in unreliable, **m})
    sn = layout["student_number"]["boxes"]
    for c, col in enumerate(sn):
        for d, box in enumerate(col):
            m = _bubble_measures(g, r, tuple(box))
            rows.append({"kind": "sn", "q": c, "opt": str(d), "col": d, "row_dy": 0, "reliable": True, **m})
    df = pd.DataFrame(rows)
    df["is_gray"] = is_gray
    df["is_sn"] = (df.kind == "sn").astype(float)

    # --- excess over the bubble's own blank appearance (median of same option/column on this sheet)
    cols = ["g_box", "g_ctr", "g_ring", "r_box", "r_ctr", "r_ring", "r_dark"]
    mcq = df.kind == "mcq"
    base_mcq = df[mcq].groupby(["col", "opt"])[cols].transform("median")
    base_sn = df[~mcq].groupby(["opt"])[cols].transform("median")  # same digit row across the 8 columns
    base = pd.concat([base_mcq, base_sn]).loc[df.index]
    for c in cols:
        df[c + "_ex"] = df[c] - base[c]
    # robust per-sheet scale so thresholds transfer between faded and dark prints
    for ch in ("r", "g"):
        e = df.loc[mcq, f"{ch}_box_ex"]
        scale = 1.4826 * np.median(np.abs(e - np.median(e))) + 1.0
        df[f"{ch}_ex_z"] = df[f"{ch}_box_ex"] / scale
    df["ctr_minus_ring"] = df["r_ctr_ex"] - df["r_ring_ex"]

    # --- row context: compare with the other options of the same question / digits of the same column
    key = np.where(mcq, "q" + df.q.astype(str), "s" + df.q.astype(str))
    grp = df.groupby(key)["r_box_ex"]
    df["row_rank"] = grp.rank(ascending=False, method="first") - 1
    mx = grp.transform("max")
    med = grp.transform("median")
    second = grp.transform(lambda s: s.nlargest(2).iloc[-1] if len(s) > 1 else 0)
    df["row_gap"] = np.where(df["r_box_ex"] >= mx, mx - second, df["r_box_ex"] - mx)
    df["row_ratio"] = df["r_box_ex"] / (mx.abs() + 1.0)
    df["row_rel"] = df["r_box_ex"] - med
    return add_sheet_features(df)


def add_sheet_features(df: pd.DataFrame) -> pd.DataFrame:
    """How dark is this mark compared with THIS writer's normal marks on this sheet? A 'faint' mark,
    tick or cross is faint relative to the writer's own fills, not in absolute terms.
    Reference = median of the clearly marked bubbles (z > 8) on the sheet, else the sheet maximum."""
    def ref(sub, col):
        strong = sub.loc[sub["r_ex_z"] > 8, col]
        return float(strong.median()) if len(strong) >= 3 else float(max(sub[col].max(), 1.0))
    key = df["image"] if "image" in df else pd.Series(0, index=df.index)
    for col, name in (("r_box_ex", "rel_sheet_fill"), ("g_box_ex", "rel_sheet_fill_g"), ("r_ctr_ex", "rel_sheet_ctr")):
        refs = {k: ref(g[g.kind == "mcq"], col) for k, g in df.groupby(key)}
        df[name] = df[col] / np.maximum(key.map(refs).astype(float), 1.0)
    return df


# ============================================================================ labels -> per-bubble classes
_SLOPPY = re.compile(r"q(\d+)\s*:\s*([a-z ]+?)\s+([A-E](?:[\s,+/&]*[A-E](?![a-z]))*)", re.I)
_CHANGED = re.compile(r"q(\d+)\s*:\s*([A-E])\s*>\s*([A-E])", re.I)


def bubble_targets(label_row: pd.Series) -> dict:
    """{(q, opt): class} for MCQ bubbles of one form, from the dataset's label codes.
    Questions whose sloppy mark cannot be located are left out (ambiguous for training)."""
    sloppy, multiple = {}, {}
    for m in _SLOPPY.finditer(str(label_row.get("sloppy", "") or "")):
        letters = re.findall(r"[A-E]", m.group(3).upper())
        kind = m.group(2).lower()
        if "multi" in kind or "double" in kind or len(letters) > 1:
            multiple[int(m.group(1))] = set(letters)  # several bubbles genuinely filled -> FILLED each
        else:
            sloppy[int(m.group(1))] = letters[0]
    erased = {}
    for m in _CHANGED.finditer(str(label_row.get("changed", "") or "")):
        erased[int(m.group(1))] = m.group(2).upper()
    out = {}
    for q in range(1, 121):
        code = str(label_row[f"q{q}"])
        if code == "?" and q in multiple:
            for o in OPTIONS:
                out[(q, o)] = FILLED if o in multiple[q] else EMPTY
        elif code == "?":
            if q not in sloppy:
                continue
            for o in OPTIONS:
                out[(q, o)] = SLOPPY if o == sloppy[q] else EMPTY
        elif code == "-" or code == "nan":
            for o in OPTIONS:
                out[(q, o)] = EMPTY
        elif set(code) <= set(OPTIONS):
            for o in OPTIONS:
                out[(q, o)] = FILLED if o in code else EMPTY  # erased letter stays EMPTY (hard negative)
    return out


def sn_targets(label_row: pd.Series, n_digits: int) -> dict:
    """{(col, digit): class} for student-number bubbles; '?' columns are left out."""
    out = {}
    s = str(label_row["student_number"])
    for c, ch in enumerate(s[:8]):
        if ch == "?":
            continue
        for d in range(n_digits):
            out[(c, str(d))] = FILLED if ch.isdigit() and int(ch) == d else EMPTY
    return out


# ============================================================================ classifiers
class RuleModel:
    """Baseline: one threshold on the red-channel excess (z-scored per sheet), one on the ring."""
    name = "rule"

    def __init__(self, t_fill: float = 4.0, t_sloppy: float = 2.5):
        self.t_fill, self.t_sloppy = t_fill, t_sloppy

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        z = np.where(X["is_gray"] > 0.5, X["g_ex_z"], X["r_ex_z"])
        p_fill = 1 / (1 + np.exp(-(z - self.t_fill)))
        ring = X["r_ring_ex"] / (X["r_box_ex"].abs() + 1)
        p_sloppy = (1 - p_fill) * (1 / (1 + np.exp(-(z - self.t_sloppy)))) * (ring > 0.5)
        return np.stack([1 - p_fill - p_sloppy, p_fill, p_sloppy], 1)


class LearnedModel:
    """Gradient-boosted trees on the bubble features (3 classes). Small, fast, CPU-only."""
    name = "learned"

    def __init__(self, clf=None, features=None):
        self.clf = clf
        self.features = list(features or FEATURES)

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight=None):
        from sklearn.ensemble import HistGradientBoostingClassifier
        self.clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                                  l2_regularization=1.0, random_state=0)
        self.clf.fit(X[self.features], y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(X[self.features])
        out = np.zeros((len(X), 3))
        out[:, self.clf.classes_] = p
        return out

    def save(self, path):
        import joblib
        joblib.dump({"clf": self.clf, "features": self.features}, path)

    @classmethod
    def load(cls, path):
        import joblib
        d = joblib.load(path)
        return cls(d["clf"], d.get("features"))


# ============================================================================ decisions
def decide(df: pd.DataFrame, proba: np.ndarray, t_fill: float = 0.5, t_sloppy: float = 0.5,
           sn_reliable: bool = True, t_second: float | None = None) -> dict:
    """t_second: a second bubble above this (lower) threshold next to a filled one makes the question a
    double mark (invalid). Double marks are often unequal in darkness."""
    t_second = t_fill if t_second is None else t_second
    """Per-question raw codes + final answers, and the student number."""
    df = df.assign(p_fill=proba[:, FILLED], p_sloppy=proba[:, SLOPPY])
    raw, answers, conf, flagged = {}, {}, {}, {}
    m = df[df.kind == "mcq"]
    for q, g in m.groupby("q"):
        if not g.reliable.all():
            raw[q], answers[q], conf[q] = "!", None, 0.0  # could not verify row position
            continue
        filled = g[g.p_fill >= t_fill].opt.tolist()
        if len(filled) == 1 and (g.p_fill >= t_second).sum() > 1:  # lighter second mark
            filled = g[g.p_fill >= t_second].opt.tolist()
        if len(filled) == 1:
            raw[q] = answers[q] = filled[0]
        elif len(filled) > 1:
            raw[q], answers[q] = "".join(sorted(filled)), None
        elif (g.p_sloppy >= t_sloppy).any():
            raw[q], answers[q] = "?", None
            flagged[q] = g[g.p_sloppy >= t_sloppy].opt.tolist()  # where the tick/cross/circle/faint mark is
        else:
            raw[q], answers[q] = "-", None
        conf[q] = float(np.clip(np.abs(g.p_fill - t_fill).min() * 2, 0, 1))
    s = df[df.kind == "sn"]
    digits = []
    for c, g in s.groupby("q"):
        filled = g[g.p_fill >= t_fill].opt.tolist()
        digits.append(filled[0] if len(filled) == 1 else ("-" if not filled else "?"))
    sn_raw = "".join(digits)
    sn = sn_raw if sn_reliable and all(ch.isdigit() for ch in sn_raw) and len(sn_raw) == 8 else None
    return {"answers": answers, "raw": raw, "confidence": conf, "flagged": flagged,
            "student_number": sn, "student_number_raw": sn_raw}


# ============================================================================ convenience
def default_model(models_dir: Path | str = Path(__file__).resolve().parents[1] / "models"):
    """Learned model if trained (models/bubble_clf.joblib + thresholds), else the rule baseline."""
    models_dir = Path(models_dir)
    p = models_dir / "bubble_clf.joblib"
    if p.exists():
        import json
        th = json.loads((models_dir / "bubble_thresholds.json").read_text()) if (models_dir / "bubble_thresholds.json").exists() else {}
        return LearnedModel.load(p), th.get("t_fill", 0.5), th.get("t_sloppy", 0.5), th.get("t_second", th.get("t_fill", 0.5))
    import sys
    print(f"WARNING: {p} not found - using the rule baseline (lower accuracy). "
          f"Download the model files as described in models/README.md.", file=sys.stderr)
    return RuleModel(), 0.5, 0.5, 0.5


def read_sheet(reg_result, model=None, t_fill=None, t_sloppy=None) -> dict:
    t_second = None
    if model is None:
        model, tf, ts, t_second = default_model()
        t_fill = tf if t_fill is None else t_fill
        t_sloppy = ts if t_sloppy is None else t_sloppy
    df = extract_features(reg_result.warped, reg_result.layout)
    return decide(df, model.predict_proba(df), t_fill or 0.5, t_sloppy or 0.5,
                  sn_reliable=reg_result.layout.get("student_number_reliable", True), t_second=t_second)
