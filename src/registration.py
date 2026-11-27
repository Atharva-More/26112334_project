"""
Form registration: align any scan/photo of an S3231 sheet to the template frame.

Pipeline
  1. coarse  : SIFT features (rotation/scale invariant) matched to the template, ratio test,
               RANSAC homography  image -> template.  Handles 90/180 deg photos, tilt, background.
  2. sheet   : count the right-edge timing marks beside the student-number block in the
               aligned image: 9 -> spec/class sheet (s3231_0to8), 10 -> real sheet (s3231_0to9).
  3. marks   : curved paper leaves a smooth y-dependent error after the homography. Every bubble
               row has a timing mark on the right edge: they are found, paired with the template's
               marks in order, and the (dx, dy) curve is used to resample the image (cv2.remap).
  4. refine  : residual shifts are measured per bubble block (24 MCQ blocks + student-number block,
               NCC within +-SEARCH px, outliers -> neighbour median) and then per row (5 bubbles +
               printed number; only confident matches used). Boxes in `result.layout` include them.
  5. verify  : accepted only if the timing marks are within 8 px of the template (or, when the
               photo cuts them off, almost every block matches without correction). Rejected images
               must become all-null predictions, never silently misread ones.

All downstream stages work in template pixels (2481 x 3491, ~300 dpi) on `result.warped`.
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

DEFAULT_TEMPLATES = Path(__file__).resolve().parents[1] / "data" / "templates"
SHEETS = ("s3231_0to8", "s3231_0to9")


# ============================================================================ helpers
def to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def normalise_illumination(gray: np.ndarray, sigma: float = 25) -> np.ndarray:
    """Divide by a blurred background -> removes shadows/gradients, paper ~255."""
    g = gray.astype(np.float32) + 1
    bg = cv2.GaussianBlur(g, (0, 0), sigma)
    return np.clip(g / bg * 240, 0, 255).astype(np.uint8)


def box_union(boxes):
    xs = [b[0] for b in boxes] + [b[0] + b[2] for b in boxes]
    ys = [b[1] for b in boxes] + [b[1] + b[3] for b in boxes]
    return [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]


def smooth_field(xy: np.ndarray, d: np.ndarray, w: np.ndarray, iters: int = 4) -> np.ndarray:
    """Robust quadratic surface d(x, y) fitted to block offsets (IRLS with Cauchy weights x match score).
    Models the smooth deformation of a bent/curved sheet; returns the fitted offsets at xy."""
    x = (xy[:, 0] - xy[:, 0].mean()) / (xy[:, 0].std() + 1e-6)
    y = (xy[:, 1] - xy[:, 1].mean()) / (xy[:, 1].std() + 1e-6)
    A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)
    if len(xy) < 8:
        A = A[:, :3]
    ww = np.clip(w, 0.05, 1.0).astype(np.float64)
    out = np.zeros_like(d, dtype=np.float64)
    for k in range(d.shape[1]):
        wk = ww.copy()
        for _ in range(iters):
            sw = np.sqrt(wk)[:, None]
            coef, *_ = np.linalg.lstsq(A * sw, d[:, k] * sw[:, 0], rcond=None)
            r = d[:, k] - A @ coef
            wk = ww / (1 + (r / 4.0) ** 2)
        out[:, k] = A @ coef
    return out.astype(np.float32)


def align_sequences(e: np.ndarray, o: np.ndarray, max_offset: float = 150, skip: float = 18.0):
    """Monotonic alignment of expected vs observed timing-mark y positions (both sorted).
    Cost of linking consecutive matches (i',j') -> (i,j) is how much the gap between the two observed
    marks differs from the gap between the two expected marks, plus a penalty per skipped mark
    (missing/extra detections). The rhythm of 5 rows + group gap makes the alignment unique even
    when a curved page leaves a varying offset. Returns list of (i_expected, j_observed)."""
    n, m = len(e), len(o)
    INF = 1e18
    dp = np.full((n, m), INF)
    back = np.full((n, m, 2), -1, int)
    for i in range(n):
        for j in range(m):
            if abs(o[j] - e[i]) > max_offset:
                continue
            best, arg = skip * (i + j) * 0.5 + 0.02 * abs(o[j] - e[i]), (-1, -1)
            for i2 in range(max(0, i - 4), i):
                for j2 in range(max(0, j - 4), j):
                    if dp[i2, j2] >= INF:
                        continue
                    c = dp[i2, j2] + abs((o[j] - o[j2]) - (e[i] - e[i2])) + skip * ((i - i2 - 1) + (j - j2 - 1))
                    if c < best:
                        best, arg = c, (i2, j2)
            dp[i, j] = best
            back[i, j] = arg
    end = dp + skip * 0.5 * ((n - 1 - np.arange(n))[:, None] + (m - 1 - np.arange(m))[None, :])
    i, j = np.unravel_index(np.argmin(end), end.shape)
    if end[i, j] >= INF:
        return []
    pairs = []
    while i >= 0 and j >= 0:
        pairs.append((int(i), int(j)))
        i, j = back[i, j]
    return pairs[::-1]


@dataclass
class Template:
    name: str
    img: np.ndarray
    layout: dict

    @property
    def size(self):
        return tuple(self.layout["size"])  # (W, H)


@dataclass
class RegistrationResult:
    ok: bool
    sheet: str | None
    H: np.ndarray | None  # image px -> template px
    warped: np.ndarray | None  # image resampled into the template frame (BGR)
    layout: dict | None  # template layout with locally refined boxes
    info: dict = field(default_factory=dict)
    field: tuple | None = None  # (dx[y], dy[y]): warped = homography(img) resampled by this row-wise shift

    def template_to_image(self, pts: np.ndarray) -> np.ndarray:
        """Map template-frame points (as used by `layout`) back to original image pixels."""
        p = np.asarray(pts, np.float32).reshape(-1, 2).copy()
        if self.field is not None:
            dx, dy = self.field
            yi = np.clip(p[:, 1], 0, len(dy) - 1)
            p[:, 0] += np.interp(yi, np.arange(len(dx)), dx)
            p[:, 1] += np.interp(yi, np.arange(len(dy)), dy)
        return cv2.perspectiveTransform(p[None], np.linalg.inv(self.H))[0]


# ============================================================================ registrar
class Registrar:
    STAGES = ("second_pass", "marks", "blocks", "rows", "slipfix")

    def __init__(self, template_dir: Path | str = DEFAULT_TEMPLATES, work_long: int = 1800,
                 feat_scale: float = 0.5, search: int = 34, stages: dict | None = None):
        """stages: switch refinement stages off for ablation experiments, e.g. {"marks": False}."""
        self.stages = {k: True for k in self.STAGES}
        self.stages.update(stages or {})
        template_dir = Path(template_dir)
        self.templates = {}
        for n in SHEETS:
            img = cv2.imread(str(template_dir / f"{n}.png"))
            if img is None:
                raise FileNotFoundError(f"{template_dir / n}.png - run scripts/build_template.py")
            self.templates[n] = Template(n, img, json.loads((template_dir / f"{n}.json").read_text()))
        self.work_long, self.fs, self.search = work_long, feat_scale, search
        self.sift_ref = cv2.SIFT_create(nfeatures=6000, contrastThreshold=0.02)
        self.sift = cv2.SIFT_create(nfeatures=3000, contrastThreshold=0.02)  # query: fewer -> faster matching
        self.clahe = cv2.createCLAHE(2.0, (8, 8))
        # features from the real-sheet template: its MCQ grid/header are shared by both sheets
        ref = self.templates["s3231_0to9"]
        g = cv2.resize(to_gray(ref.img), None, fx=self.fs, fy=self.fs, interpolation=cv2.INTER_AREA)
        self.ref_kp, self.ref_des = self.sift_ref.detectAndCompute(g, None)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)  # exact + deterministic (FLANN is randomised)
        self._prepare_blocks()

    # ------------------------------------------------------------------ blocks for refinement
    def _prepare_blocks(self):
        self.blocks, self.rows = {}, {}
        for n, t in self.templates.items():
            lay = t.layout
            blocks = []
            for col in range(4):
                for grp in range(6):
                    qs = [str(col * 30 + grp * 5 + r + 1) for r in range(5)]
                    boxes = [b for q in qs for b in lay["questions"][q].values()]
                    blocks.append({"kind": "mcq", "qs": qs, "bbox": box_union(boxes), "grid": (col, grp)})
            sn_boxes = [b for c in lay["student_number"]["boxes"] for b in c]
            blocks.append({"kind": "sn", "bbox": box_union(sn_boxes), "grid": (4, 0)})
            g = normalise_illumination(to_gray(t.img))
            q1, q2 = lay["questions"]["1"]["A"], lay["questions"]["2"]["A"]
            self.row_pitch = q2[1] - q1[1]
            sn_rows = lay["student_number"]["boxes"][0]
            for b in blocks:
                x, y, w, h = b["bbox"]
                # padding (left, top, right, bottom): MCQ blocks include the empty band above/below the
                # group and the question-number column, so a block shifted by ONE ROW no longer matches
                # 4/5 of itself (row-slip ambiguity seen on bent real pages)
                if b["kind"] == "mcq":
                    b["pad"] = (85, 45, 12, 45)
                    b["pitch"] = self.row_pitch
                else:
                    b["pad"] = (12, 12, 12, 30)
                    b["pitch"] = sn_rows[1][1] - sn_rows[0][1]
                pl, pt, pr, pb = b["pad"]
                b["patch"] = g[y - pt : y + h + pb, x - pl : x + w + pr]
            self.blocks[n] = blocks
            # row-level patches: each MCQ row (5 bubbles + its printed number on the left) and each SN row
            rows = []
            for q in range(1, 121):
                bx = list(lay["questions"][str(q)].values())
                x, y, w, h = box_union(bx)
                rows.append({"kind": "q", "id": str(q), "bbox": [x - 75, y - 8, w + 80, h + 16]})
            for d in range(len(lay["student_number"]["digits"])):
                bx = [col[d] for col in lay["student_number"]["boxes"]]
                x, y, w, h = box_union(bx)
                rows.append({"kind": "sn", "id": d, "bbox": [x - 6, y - 6, w + 12, h + 12]})
            for r in rows:
                x, y, w, h = r["bbox"]
                r["patch"] = g[y : y + h, x : x + w]
            self.rows[n] = rows

    # ------------------------------------------------------------------ 1. coarse
    def coarse(self, img: np.ndarray, work_long: int | None = None):
        g = to_gray(img)
        s = min(1.0, (work_long or self.work_long) / max(g.shape))
        gs = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g
        gs = self.clahe.apply(gs)
        kp, des = self.sift.detectAndCompute(gs, None)
        if des is None or len(kp) < 20:
            return None, {"n_kp": 0 if kp is None else len(kp), "n_inliers": 0}
        m = self.matcher.knnMatch(des, self.ref_des, k=2)
        good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < 0.75 * b.distance]
        if len(good) < 12:
            return None, {"n_kp": len(kp), "n_good": len(good), "n_inliers": 0}
        src = np.float32([kp[a.queryIdx].pt for a in good])
        dst = np.float32([self.ref_kp[a.trainIdx].pt for a in good])
        method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
        Hs, inl = cv2.findHomography(src, dst, method, 4.0, maxIters=5000, confidence=0.999)
        if Hs is None:
            return None, {"n_kp": len(kp), "n_good": len(good), "n_inliers": 0}
        Si = np.diag([s, s, 1.0])
        St_inv = np.diag([1 / self.fs, 1 / self.fs, 1.0])
        H = St_inv @ Hs @ Si
        return H / H[2, 2], {"n_kp": len(kp), "n_good": len(good), "n_inliers": int(inl.sum())}

    # ------------------------------------------------------------------ 2. sheet type
    def detect_sheet(self, warped_gray: np.ndarray, max_shift: int = 25):
        """Which sheet? Correlate the darkness profile down the timing-mark column beside the
        student-number block with each sheet's expected mark pattern (9 marks @47 px vs 10 @42 px).
        Robust to a missing/merged/shadowed mark, unlike counting blobs."""
        tms = {n: self.templates[n].layout["student_number"]["timing_marks"] for n in SHEETS}
        allm = [m for v in tms.values() for m in v]
        x0 = min(m[0] for m in allm) + 6
        x1 = max(m[0] + m[2] for m in allm) - 6
        y0 = min(m[1] for m in allm) - 2 * max_shift
        y1 = max(m[1] + m[3] for m in allm) + 2 * max_shift
        band = normalise_illumination(warped_gray[y0:y1, x0 - 30 : x1 + 30], sigma=40).astype(np.float32)
        # darkest ~third of columns per row (tolerates x misalignment / marks cut by the frame)
        dark = 255 - band
        prof = np.sort(dark, axis=1)[:, -max(5, (x1 - x0) // 3):].mean(1)
        prof = (prof - prof.mean()) / (prof.std() + 1e-6)
        scores = {}
        for n, marks in tms.items():
            exp = np.zeros(y1 - y0, np.float32)
            for _, y, _, h in marks:
                exp[y - y0 : y - y0 + h] = 1
            exp = (exp - exp.mean()) / (exp.std() + 1e-6)
            best = max(float(np.dot(prof, np.roll(exp, sh))) / len(exp) for sh in range(-max_shift, max_shift + 1))
            scores[n] = round(best, 3)
        sheet = max(scores, key=scores.get)
        # blob count kept as a diagnostic
        _, bw = cv2.threshold(band.astype(np.uint8), 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        mw, mh = tms["s3231_0to8"][0][2], tms["s3231_0to8"][0][3]
        n, _, st, _ = cv2.connectedComponentsWithStats(bw)
        count = sum(1 for q in st[1:] if 0.4 * mw < q[2] < 1.8 * mw and 0.45 * mh < q[3] < 1.6 * mh)
        return sheet, {"sheet_scores": scores, "sheet_marks": count}

    # ------------------------------------------------------------------ 2b. timing-mark field
    def mark_correction(self, warped_gray: np.ndarray, sheet: str, max_shift: int = 90):
        """Find every right-edge timing mark, pair it with the template's mark *in order*, and return
        per-mark (y, dx, dy). Curved pages leave a smooth, y-dependent error after the homography;
        the marks exist on OMR sheets precisely to measure it."""
        exp = np.array([[m[0] + m[2] / 2, m[1] + m[3] / 2] for m in self.templates[sheet].layout["timing_marks"]], np.float32)
        mw, mh = self.templates[sheet].layout["timing_marks"][0][2:]
        x0 = int(exp[:, 0].min() - mw - 50)
        x1 = int(min(warped_gray.shape[1], exp[:, 0].max() + mw + 50))
        band = normalise_illumination(warped_gray[:, x0:x1], sigma=40)
        _, b = cv2.threshold(band, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        b = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, _, st, cen = cv2.connectedComponentsWithStats(b)
        obs = np.array([[c[0] + x0, c[1]] for s_, c in zip(st[1:], cen[1:])
                        if 0.35 * mw < s_[2] < 1.8 * mw and 0.4 * mh < s_[3] < 1.8 * mh and s_[4] > 0.5 * s_[2] * s_[3]], np.float32)
        if len(obs) < 10:
            return None
        obs = obs[np.argsort(obs[:, 1])]
        obs = obs[np.abs(obs[:, 0] - np.median(exp[:, 0])) < 80]
        if len(obs) < 10:
            return None
        # keep only blobs in line with the mark column: filled bubbles of the last student-number
        # column can fall inside the search band on rotated photos and look mark-sized.
        # The column may lean, so follow it with a robust line x = a*y + b through the blobs.
        a_, b_ = np.polyfit(obs[:, 1], obs[:, 0], 1)
        for _ in range(3):
            res_x = obs[:, 0] - (a_ * obs[:, 1] + b_)
            keep = np.abs(res_x) < max(12.0, 2.5 * np.median(np.abs(res_x)))
            if keep.sum() < 10:
                break
            a_, b_ = np.polyfit(obs[keep, 1], obs[keep, 0], 1)
        obs = obs[np.abs(obs[:, 0] - (a_ * obs[:, 1] + b_)) < 20]
        pairs = align_sequences(exp[:, 1], obs[:, 1], max_offset=max_shift + 60)
        if len(pairs) < 0.7 * len(exp):
            return None
        pairs = np.array([(exp[i, 1], obs[j, 0] - exp[i, 0], obs[j, 1] - exp[i, 1]) for i, j in pairs], np.float32)
        # plausibility (independent of the later resampling): the error curve must be smooth
        if np.abs(np.diff(pairs[:, 2])).max() > 12 or np.abs(np.diff(pairs[:, 1])).max() > 12:
            return None
        return np.array(pairs, np.float32), len(exp)

    def apply_mark_field(self, warped: np.ndarray, pairs: np.ndarray, fade_header: bool = False):
        """Resample so that every row lands on its template y (dx/dy interpolated along y)."""
        Hh, W = warped.shape[:2]
        ys = np.arange(Hh, dtype=np.float32)
        # light smoothing of the offsets (marks are measured to ~1 px)
        k = 3 if len(pairs) >= 5 else 1
        dxs = np.convolve(np.pad(pairs[:, 1], k // 2, mode="edge"), np.ones(k) / k, mode="valid")
        dys = np.convolve(np.pad(pairs[:, 2], k // 2, mode="edge"), np.ones(k) / k, mode="valid")
        dx = np.interp(ys, pairs[:, 0], dxs).astype(np.float32)
        dy = np.interp(ys, pairs[:, 0], dys).astype(np.float32)
        if fade_header:  # no mark correction above the MCQ grid (fades out over 150 px)
            y0 = float(pairs[0, 0])
            fade = np.clip((ys - (y0 - 150)) / 150, 0, 1).astype(np.float32)
            dx *= fade
            dy *= fade
        map_x = np.tile(np.arange(W, dtype=np.float32), (Hh, 1)) + dx[:, None]
        map_y = ys[:, None].repeat(W, axis=1) + dy[:, None]
        return cv2.remap(warped, map_x, map_y, cv2.INTER_LINEAR, borderValue=(255, 255, 255)), (dx, dy)

    # ------------------------------------------------------------------ 3. local refine
    def refine(self, warped_gray: np.ndarray, sheet: str):
        g = normalise_illumination(warped_gray)
        R = self.search
        out = []
        for b in self.blocks[sheet]:
            x, y, w, h = b["bbox"]
            pl, pt, pr, pb = b["pad"]
            X0, Y0 = max(0, x - pl - R), max(0, y - pt - R)
            win = g[Y0 : y + h + pb + R, X0 : x + w + pr + R]
            if win.shape[0] < b["patch"].shape[0] or win.shape[1] < b["patch"].shape[1]:
                out.append((0.0, 0.0, 0.0)); continue
            res = cv2.matchTemplate(win, b["patch"], cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(res)
            ox = loc[0] - (x - pl - X0)
            oy = loc[1] - (y - pt - Y0)
            # sub-pixel peak (parabola fit)
            lx, ly = loc
            if 0 < lx < res.shape[1] - 1:
                l, c, r = res[ly, lx - 1], res[ly, lx], res[ly, lx + 1]
                ox += 0.5 * (l - r) / (l - 2 * c + r + 1e-9)
            if 0 < ly < res.shape[0] - 1:
                u, c, d = res[ly - 1, lx], res[ly, lx], res[ly + 1, lx]
                oy += 0.5 * (u - d) / (u - 2 * c + d + 1e-9)
            out.append((float(ox), float(oy), float(score)))
        off = np.array(out)
        blocks = self.blocks[sheet]
        is_mcq = np.array([b["kind"] == "mcq" for b in blocks])
        centres = np.array([[b["bbox"][0] + b["bbox"][2] / 2, b["bbox"][1] + b["bbox"][3] / 2] for b in blocks])
        border = np.abs(off[:, :2]).max(1) >= R - 1
        bad = (off[:, 2] < 0.25) | border
        # MCQ grid: a bent sheet is a smooth surface -> robust quadratic fit, outliers take the surface value
        pred = smooth_field(centres[is_mcq], off[is_mcq, :2], off[is_mcq, 2])
        resid = np.linalg.norm(off[is_mcq, :2] - pred, axis=1)
        bad_m = bad[is_mcq] | (resid > 6)
        o = off[is_mcq]; o[bad_m, :2] = pred[bad_m]; off[is_mcq] = o
        bad[is_mcq] = bad_m
        # student-number block lies OUTSIDE the MCQ grid: never extrapolate the surface up there.
        # Keep its own measurement; if unreliable, use the top row of MCQ blocks (its nearest neighbours).
        top = np.array([b["kind"] == "mcq" and b["grid"][1] == 0 for b in blocks])
        for i in np.nonzero(~is_mcq)[0]:
            if bad[i]:
                off[i, :2] = np.median(off[top, :2], axis=0)
        return off, bad

    def refine_rows(self, warped_gray: np.ndarray, sheet: str, block_off: np.ndarray, sx: int = 4, sy: int = 14,
                    min_score: float = 0.5):
        """Per-row correction on top of the block offsets (bent paper squashes rows inside a block)."""
        g = normalise_illumination(warped_gray)
        # block offset that applies to each row
        q2b, sn_b = {}, None
        for i, b in enumerate(self.blocks[sheet]):
            if b["kind"] == "mcq":
                for q in b["qs"]:
                    q2b[q] = i
            else:
                sn_b = i
        res = []
        for r in self.rows[sheet]:
            bo = block_off[q2b[r["id"]] if r["kind"] == "q" else sn_b, :2]
            x, y, w, h = r["bbox"]
            X, Y = int(round(x + bo[0])), int(round(y + bo[1]))
            win = g[max(0, Y - sy) : Y + h + sy, max(0, X - sx) : X + w + sx]
            if win.shape[0] < h or win.shape[1] < w:
                res.append((bo[0], bo[1], 0.0)); continue
            m = cv2.matchTemplate(win, r["patch"], cv2.TM_CCOEFF_NORMED)
            _, sc, _, loc = cv2.minMaxLoc(m)
            ox = bo[0] + loc[0] - (X - max(0, X - sx))
            oy = bo[1] + loc[1] - (Y - max(0, Y - sy))
            res.append((ox, oy, sc))
        res = np.array(res, np.float32)
        base = np.array([block_off[q2b[r["id"]] if r["kind"] == "q" else sn_b, :2] for r in self.rows[sheet]], np.float32)
        conf = res[:, 2] >= min_score
        res[~conf, :2] = base[~conf]  # weak match (blur/low-res): keep the block offset
        # consistency: a confident row must agree with its confident neighbours in the same column
        for lo, hi in [(0, 30), (30, 60), (60, 90), (90, 120), (120, len(res))]:
            seg, c = res[lo:hi], conf[lo:hi]
            for i in np.nonzero(c)[0]:
                nb = [j for j in range(max(0, i - 2), min(len(seg), i + 3)) if j != i and c[j]]
                if nb and np.linalg.norm(seg[i, :2] - np.median(seg[nb, :2], axis=0)) > 4:
                    seg[i, :2] = base[lo + i]
            res[lo:hi] = seg
        return res

    def fix_row_slips(self, warped_gray: np.ndarray, lay: dict) -> tuple[list, list]:
        """Detect and repair ONE-ROW slips of MCQ blocks (bent pages) using printed ink, which is present
        whether or not a bubble is marked: in a correctly placed group all 5 box rows contain the printed
        bubbles, while the strips one row-pitch above row 1 and below row 5 are empty paper. A slipped block
        puts one box row into that empty gap (ink ~0). Slipped blocks are moved by +-1 pitch if that
        places them cleanly; otherwise their questions are reported as unreliable (-> null answers)."""
        g = normalise_illumination(warped_gray).astype(np.float32)
        P = self.row_pitch

        def ink(box_row, dy):
            x0 = box_row[0][0]; x1 = box_row[-1][0] + box_row[-1][2]
            y0 = int(round(box_row[0][1] + dy)); h = box_row[0][3]
            if y0 < 0 or y0 + h > g.shape[0]:
                return 0.0
            return float(np.mean(np.clip(225 - g[y0 : y0 + h, x0:x1], 0, None)))

        def state(qs, dy):
            rows = [list(lay["questions"][q].values()) for q in qs]
            inside = min(ink(r, dy) for r in rows)
            outside = max(ink(rows[0], dy - P), ink(rows[-1], dy + P))
            return inside, outside

        fixed, unreliable = [], []
        for col in range(4):
            for grp in range(6):
                qs = [str(col * 30 + grp * 5 + r + 1) for r in range(5)]
                inside, outside = state(qs, 0)
                if not (outside > 3 and inside * 3 < outside):  # no slip signature
                    continue
                best = None
                for dy in (P, -P):
                    i2, o2 = state(qs, dy)
                    if i2 > 2 * o2 + 1 and (best is None or i2 - o2 > best[1]):
                        best = (dy, i2 - o2)
                if best is None:
                    unreliable += qs
                    continue
                for q in qs:
                    lay["questions"][q] = {k: [v[0], int(round(v[1] + best[0])), v[2], v[3]] for k, v in lay["questions"][q].items()}
                fixed.append((col, grp, int(best[0])))
        return fixed, unreliable

    def refined_layout(self, sheet: str, off: np.ndarray, row_off: np.ndarray | None = None) -> dict:
        lay = copy.deepcopy(self.templates[sheet].layout)
        shift = lambda b, o: [int(round(b[0] + o[0])), int(round(b[1] + o[1])), b[2], b[3]]
        for b, o in zip(self.blocks[sheet], off):
            if b["kind"] == "mcq":
                for q in b["qs"]:
                    lay["questions"][q] = {k: shift(v, o) for k, v in lay["questions"][q].items()}
            else:
                lay["student_number"]["boxes"] = [[shift(v, o) for v in col] for col in lay["student_number"]["boxes"]]
                for k in ["name", "module_code", "seat_number", "date"]:
                    lay["fields"][k] = shift(lay["fields"][k], o)
                lay["fields"]["student_number_written"] = [shift(v, o) if v else v for v in lay["fields"]["student_number_written"]]
        if row_off is not None:  # replace block shift by the per-row shift
            base = self.templates[sheet].layout
            for r, o in zip(self.rows[sheet], row_off):
                if r["kind"] == "q":
                    lay["questions"][r["id"]] = {k: shift(v, o) for k, v in base["questions"][r["id"]].items()}
                else:
                    for c in range(len(lay["student_number"]["boxes"])):
                        lay["student_number"]["boxes"][c][r["id"]] = shift(base["student_number"]["boxes"][c][r["id"]], o)
            lay["row_offsets"] = row_off[:, :2].round(2).tolist()
        lay["block_offsets"] = off[:, :2].round(2).tolist()
        return lay

    # ------------------------------------------------------------------ all
    def verify(self, warped_gray: np.ndarray, tol: int = 22) -> float:
        """Fraction of the 30 MCQ timing marks found as a dark mark-sized blob within +-tol px of
        where the template expects them (real pages bend, so a coarse fit can be ~10-20 px off)."""
        g = normalise_illumination(warped_gray, sigma=40).astype(np.float32)
        lay = self.templates["s3231_0to9"].layout
        sn = {tuple(m) for m in lay["student_number"]["timing_marks"]}
        marks = [m for m in lay["timing_marks"] if tuple(m) not in sn][2:-1]  # skip 2 top + bottom mark
        hits = 0
        for x, y, w, h in marks:
            y0, x0 = max(0, y - tol), max(0, x - tol)
            win = g[y0 : y + h + tol, x0 : x + w + tol]
            if win.shape[0] <= h or win.shape[1] <= w:
                continue
            k = (max(3, w // 3), max(3, h - 8))  # a third of the width: marks cut by the photo edge still count
            mean = cv2.boxFilter(win, -1, k, normalize=True, borderType=cv2.BORDER_REPLICATE)
            if mean.min() < 0.65 * np.percentile(win, 90):
                hits += 1
        return hits / max(len(marks), 1)

    def register(self, img: np.ndarray, refine: bool = True) -> RegistrationResult:
        t0 = time.perf_counter()
        W, Ht = self.templates["s3231_0to9"].size
        best = None
        for work_long in (self.work_long, 3000):  # retry at higher resolution for small/blurred pages
            H, info = self.coarse(img, work_long)
            if H is None or info["n_inliers"] < 25 or np.linalg.det(H[:2, :2]) <= 0:
                continue
            warped = cv2.warpPerspective(img, H, (W, Ht), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
            score = self.verify(to_gray(warped))
            info.update(verify=round(score, 3), work_long=work_long)
            if best is None or score > best[3]["verify"]:
                best = (H, warped, None, info)
            if score >= 0.8:
                break
        if best is None or best[3]["verify"] < 0.5:
            info = best[3] if best else (info if "info" in locals() else {})
            info["time_s"] = time.perf_counter() - t0
            return RegistrationResult(False, None, None if best is None else best[0], None, None, info)
        H, warped, _, info = best
        wg = to_gray(warped)
        sheet, sinfo = self.detect_sheet(wg)
        info.update(sinfo)
        # 2nd pass: block offsets measured on the coarse warp are good correspondences -> re-fit H
        S = self.stages
        if refine and S["second_pass"]:
            off0, bad0 = self.refine(wg, sheet)
            if np.abs(off0[:, :2]).max() > 3 and (~bad0).sum() >= 8:
                c = np.float32([[b["bbox"][0] + b["bbox"][2] / 2, b["bbox"][1] + b["bbox"][3] / 2] for b in self.blocks[sheet]])
                Hc, _ = cv2.findHomography(c[~bad0], c[~bad0] + off0[~bad0, :2].astype(np.float32), cv2.RANSAC, 4.0)
                if Hc is not None:
                    H = np.linalg.inv(Hc) @ H
                    H /= H[2, 2]
                    warped = cv2.warpPerspective(img, H, (W, Ht), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
                    wg = to_gray(warped)
                    info["second_pass"] = True
        fld = None
        mc = self.mark_correction(wg, sheet) if (refine and S["marks"]) else None
        if mc is not None:
            pairs, n_exp = mc
            info.update(marks_matched=f"{len(pairs)}/{n_exp}", mark_dy_max=round(float(np.abs(pairs[:, 2]).max()), 1),
                        mark_dx_max=round(float(np.abs(pairs[:, 1]).max()), 1))
            warped, fld = self.apply_mark_field(warped, pairs)
            wg = to_gray(warped)
        else:
            info["marks_matched"] = "0"
        if refine and S["blocks"]:
            off, bad = self.refine(wg, sheet)
            info.update(n_blocks_fixed=int(bad.sum()), max_offset=float(np.abs(off[:, :2]).max()),
                        block_score_median=round(float(np.median(off[:, 2])), 3))
        else:
            off = np.zeros((len(self.blocks[sheet]), 3))
        row_off = None
        if refine and S["rows"]:
            row_off = self.refine_rows(wg, sheet, off)
            info["row_score_median"] = round(float(np.median(row_off[:, 2])), 3)
            if info["row_score_median"] < 0.45:  # too blurry for row-level matching to be trusted
                row_off = None
                info["rows_used"] = False
        lay = self.refined_layout(sheet, off, row_off)
        tight = self.verify(wg, tol=8)
        info["verify_final"] = round(tight, 3)
        lay["unreliable_questions"] = []
        if refine and S["slipfix"]:
            fixed, unreliable = self.fix_row_slips(wg, lay)
            lay["unreliable_questions"] = unreliable  # -> predict null for these
            info.update(row_slips_fixed=len(fixed), unreliable_questions=len(unreliable))
        info["time_s"] = time.perf_counter() - t0
        # accept only if the grid is demonstrably in place: timing marks within 8 px, OR (marks cut off by
        # the photo edge) nearly every bubble block matches the template and needed no correction
        blocks_ok = refine and info.get("n_blocks_fixed", 99) <= 4 and info.get("block_score_median", 0) >= 0.5 \
            and info.get("row_score_median", 0) >= 0.6
        ok = (tight >= 0.8 or bool(blocks_ok)) and len(lay["unreliable_questions"]) <= 40
        return RegistrationResult(ok, sheet, H, warped, lay, info, fld)


# ============================================================================ debug
def draw_registration(res: RegistrationResult, max_w: int = 1240) -> np.ndarray:
    vis = res.warped.copy()
    lay = res.layout
    for q, opts in lay["questions"].items():
        for x, y, w, h in opts.values():
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 170, 0), 2)
    for col in lay["student_number"]["boxes"]:
        for x, y, w, h in col:
            cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 0, 0), 2)
    cv2.putText(vis, f"{res.sheet}  marks={res.info.get('sheet_marks')}  inliers={res.info.get('n_inliers')}",
                (60, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 255), 4)
    s = max_w / vis.shape[1]
    return cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
