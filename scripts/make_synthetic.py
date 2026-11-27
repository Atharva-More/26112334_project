"""
Generate synthetic, fully-labelled S3231 answer sheets.

Why: the class dataset was filled on the spec's 0-8 student-number sheet, while real exam
sheets have digits 0-9. This tool renders forms on either template (default: mostly 0-9),
with the same label protocol as the class dataset (README v1.0):

  answers  q1..q120 : 'A'..'E' | '-' blank | 'BD' multiple | '?' sloppy/faint ; erased+changed -> final letter
  student_number    : 8 chars, '-' empty column, '?' two bubbles in one column
  json/<form>.json  : exactly what a perfect predict.py would output (+ raw, meta)

Each form is rendered once on the clean template and then photographed in up to three ways:
  scan  - flat, near-straight, mild blur/JPEG, sometimes greyscale
  photo - phone photo: perspective, background, lighting gradient
  hard  - strong tilt / 90-180 rotation / shadow / dim / blur / busy background / low-res

Usage:
    python scripts/make_synthetic.py --out data/synthetic --students 60 --forms-per-student 10
    python scripts/make_synthetic.py --out data/synthetic_preview --students 1 --forms-per-student 3 --debug
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # handwriting falls back to OpenCV Hershey fonts
    Image = None

OPTIONS = "ABCDE"
N_Q = 120

FIRST = ["Aoife", "Sean", "Niamh", "Cian", "Priya", "Arjun", "Mei", "Lukas", "Sofia", "Omar", "Chloe",
         "Darragh", "Ananya", "Tomas", "Elena", "Kofi", "Hannah", "Ravi", "Zoe", "Liam", "Fatima", "Jack"]
LAST = ["Murphy", "Kelly", "Byrne", "Walsh", "Sharma", "Patel", "Chen", "Nowak", "Rossi", "Okafor",
        "OBrien", "Doyle", "Gupta", "Silva", "Novak", "Ryan", "Iyer", "Lynch", "Garcia", "Kumar"]
MODULE_PREFIX = ["COMP", "MATH", "STAT", "EEEN", "PHYC", "ECON", "MECH"]


# =============================================================================== labels
@dataclass
class FormSpec:
    form_id: str
    template: str
    student_number: str  # 8 chars incl. '-'/'?'
    sn_marks: list  # per column: list of digits marked
    answers: list  # 120 raw codes
    marks: dict  # q -> list of (option, kind) kind in fill|faint|erased|tick|cross|circle
    n_answered: int
    tool: str
    style: str
    name: str
    module_code: str
    seat_number: str
    date: str
    sloppy: list = field(default_factory=list)
    changed: list = field(default_factory=list)


def sample_form(rng: np.random.Generator, form_id: str, template: str, n_digits: int, p: dict) -> FormSpec:
    # --- student number ---
    digits = rng.integers(0, n_digits, 8)
    if n_digits == 10 and 9 not in digits and rng.random() < p["force_nine"]:
        digits[rng.integers(0, 8)] = 9  # make sure digit 9 is well represented
    sn_chars, sn_marks = [], []
    for d in digits:
        r = rng.random()
        if r < p["sn_blank_col"]:
            sn_chars.append("-"); sn_marks.append([])
        elif r < p["sn_blank_col"] + p["sn_double_col"]:
            other = int(rng.choice([x for x in range(n_digits) if x != d]))
            sn_chars.append("?"); sn_marks.append([int(d), other])
        else:
            sn_chars.append(str(d)); sn_marks.append([int(d)])

    # --- answers ---
    n_answered = int(rng.choice([rng.integers(10, 61), rng.integers(61, N_Q + 1)], p=[0.5, 0.5]))
    answers, marks, sloppy, changed = [], {}, [], []
    for q in range(1, N_Q + 1):
        if q > n_answered:
            answers.append("-"); continue
        r = rng.random()
        opt = OPTIONS[rng.integers(0, 5)]
        cum = np.cumsum([p["blank"], p["double"], p["sloppy"], p["faint"], p["changed"]])
        if r < cum[0]:
            answers.append("-")
        elif r < cum[1]:
            k = int(rng.choice([2, 2, 2, 3]))
            opts = sorted(rng.choice(list(OPTIONS), k, replace=False))
            answers.append("".join(opts)); marks[q] = [(o, "fill") for o in opts]
        elif r < cum[2]:
            kind = str(rng.choice(["tick", "cross", "circle"]))
            answers.append("?"); marks[q] = [(opt, kind)]; sloppy.append(f"q{q}:{kind} {opt}")
        elif r < cum[3]:
            answers.append("?"); marks[q] = [(opt, "faint")]; sloppy.append(f"q{q}:faint {opt}")
        elif r < cum[4]:
            new = OPTIONS[(OPTIONS.index(opt) + int(rng.integers(1, 5))) % 5]
            answers.append(new); marks[q] = [(opt, "erased"), (new, "fill")]; changed.append(f"q{q}:{opt}>{new}")
        else:
            answers.append(opt); marks[q] = [(opt, "fill")]

    # --- handwritten fields ---
    name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    module = f"{rng.choice(MODULE_PREFIX)}{rng.integers(10000, 50000)}"
    seat = f"{chr(65 + rng.integers(0, 8))}-{rng.integers(1, 400)}"
    y, m, d = int(rng.choice([2024, 2025, 2026])), int(rng.integers(1, 13)), int(rng.integers(1, 29))
    date = f"{y:04d}-{m:02d}-{d:02d}"
    tool = "pencil" if rng.random() < p["pencil"] else "pen"
    style = "fill" if rng.random() < p["fill_style"] else "line"
    return FormSpec(form_id, template, "".join(sn_chars), sn_marks, answers, marks, n_answered,
                    tool, style, name, module, seat, date, sloppy, changed)


def to_prediction_json(f: FormSpec) -> dict:
    sn = f.student_number if all(c.isdigit() for c in f.student_number) else None
    ans = {str(q): (a if len(a) == 1 and a in OPTIONS else None) for q, a in enumerate(f.answers, 1)}
    return {"student_number": sn, "answers": ans, "name": f.name, "module_code": f.module_code,
            "seat_number": f.seat_number, "date": f.date}


# =============================================================================== drawing
def _ink(tool: str, rng) -> tuple[np.ndarray, float]:
    """Return BGR ink colour and opacity for a writing tool."""
    if tool == "pencil":
        g = rng.uniform(55, 110)
        return np.array([g, g, g * rng.uniform(0.97, 1.03)]), rng.uniform(0.75, 0.95)
    if rng.random() < 0.5:  # blue biro
        return np.array([rng.uniform(120, 170), rng.uniform(40, 70), rng.uniform(10, 40)]), rng.uniform(0.85, 1.0)
    k = rng.uniform(15, 45)
    return np.array([k, k, k]), rng.uniform(0.9, 1.0)


def _apply(canvas: np.ndarray, alpha: np.ndarray, ink: np.ndarray, rng, tool: str):
    """Multiply-blend an alpha mask of ink onto the canvas (pencil gets grain)."""
    a = alpha.astype(np.float32)
    if tool == "pencil":
        grain = rng.uniform(0.55, 1.0, a.shape).astype(np.float32)
        grain = cv2.GaussianBlur(grain, (0, 0), 0.8)
        a = a * grain
    a = np.clip(a, 0, 1)[..., None]
    c = canvas.astype(np.float32)
    canvas[:] = np.clip(c * (1 - a) + (c * ink[None, None] / 255.0) * a, 0, 255).astype(np.uint8)


def draw_bubble_mark(canvas, box, kind, tool, style, rng, opacity=None):
    x, y, w, h = box
    cx = x + w / 2 + rng.normal(0, 0.06 * w)
    cy = y + h / 2 + rng.normal(0, 0.12 * h)
    ink, op = _ink(tool, rng)
    op = op if opacity is None else opacity
    pad = int(max(w, h))
    x0, y0 = int(max(cx - 1.5 * pad, 0)), int(max(cy - 1.5 * pad, 0))
    x1, y1 = int(min(cx + 1.5 * pad, canvas.shape[1])), int(min(cy + 1.5 * pad, canvas.shape[0]))
    m = np.zeros((y1 - y0, x1 - x0), np.float32)
    lc = (cx - x0, cy - y0)
    S = 4  # sub-pixel drawing shift
    P = lambda px, py: (int(round(px * 2**S)), int(round(py * 2**S)))
    if kind in ("fill", "faint", "erased"):
        if style == "fill":
            ax, ay = w * rng.uniform(0.42, 0.62), h * rng.uniform(0.45, 0.75)
            ang = rng.normal(0, 4)
            cv2.ellipse(m, P(*lc), P(ax, ay), ang, 0, 360, 1.0, -1, cv2.LINE_AA, S)
            # scribble texture: a few strokes that overshoot the ellipse
            for _ in range(int(rng.integers(2, 6))):
                yy = lc[1] + rng.uniform(-ay, ay)
                cv2.line(m, P(lc[0] - ax * rng.uniform(0.8, 1.2), yy), P(lc[0] + ax * rng.uniform(0.8, 1.2), yy + rng.normal(0, 2)),
                         rng.uniform(0.6, 1.0), max(1, int(h * 0.12)), cv2.LINE_AA, S)
        else:  # thick horizontal line, as the sheet instructs
            half = w * rng.uniform(0.45, 0.65)
            th = max(2, int(h * rng.uniform(0.35, 0.7)))
            dy = rng.normal(0, 0.06 * h)
            cv2.line(m, P(lc[0] - half, lc[1] - dy), P(lc[0] + half, lc[1] + dy), 1.0, th, cv2.LINE_AA, S)
        if kind == "faint":
            op = rng.uniform(0.12, 0.28)
        elif kind == "erased":
            op = rng.uniform(0.06, 0.18)
            m = cv2.GaussianBlur(m, (0, 0), rng.uniform(1.5, 3.5))
    elif kind == "tick":
        th = max(2, int(h * 0.18))
        a = (lc[0] - 0.45 * w, lc[1]); b = (lc[0] - 0.1 * w, lc[1] + 0.6 * h); c = (lc[0] + 0.6 * w, lc[1] - 0.9 * h)
        cv2.line(m, P(*a), P(*b), 1.0, th, cv2.LINE_AA, S); cv2.line(m, P(*b), P(*c), 1.0, th, cv2.LINE_AA, S)
    elif kind == "cross":
        th = max(2, int(h * 0.18)); r = 0.55 * w
        cv2.line(m, P(lc[0] - r, lc[1] - r * 0.7), P(lc[0] + r, lc[1] + r * 0.7), 1.0, th, cv2.LINE_AA, S)
        cv2.line(m, P(lc[0] - r, lc[1] + r * 0.7), P(lc[0] + r, lc[1] - r * 0.7), 1.0, th, cv2.LINE_AA, S)
    elif kind == "circle":
        th = max(2, int(h * 0.15))
        cv2.ellipse(m, P(*lc), P(w * 0.7, h * 0.95), rng.normal(0, 8), rng.uniform(0, 40), rng.uniform(320, 380), 1.0, th, cv2.LINE_AA, S)
    m = cv2.GaussianBlur(m, (0, 0), 0.7)
    _apply(canvas[y0:y1, x0:x1], m * op, ink, rng, tool)


_FONT_CACHE: dict = {}


def draw_text(canvas, box, text, rng, fonts: list[Path], tool="pen"):
    """Handwriting-like text inside a field box (TTF fonts if given, else Hershey script)."""
    x, y, w, h = box
    ink, op = _ink(tool, rng)
    target_h = int(h * rng.uniform(0.28, 0.45))
    if fonts and Image is not None:
        fp = fonts[int(rng.integers(0, len(fonts)))]
        key = (fp, target_h)
        font = _FONT_CACHE.get(key) or ImageFont.truetype(str(fp), target_h)
        _FONT_CACHE[key] = font
        l, t, r, b = font.getbbox(text)
        pad = 10
        im = Image.new("L", (r - l + 2 * pad, b - t + 2 * pad), 0)
        ImageDraw.Draw(im).text((pad - l, pad - t), text, fill=255, font=font)
        patch = np.asarray(im, np.float32) / 255.0
    else:
        f = int(rng.choice([cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, cv2.FONT_HERSHEY_SCRIPT_COMPLEX, cv2.FONT_HERSHEY_PLAIN]))
        th = max(1, target_h // 28)
        fs = cv2.getFontScaleFromHeight(f, target_h, th)
        (tw, tht), base = cv2.getTextSize(text, f, fs, th)
        patch = np.zeros((tht + base + 20, tw + 20), np.uint8)
        cv2.putText(patch, text, (10, tht + 10), f, fs, 255, th, cv2.LINE_AA)
        patch = patch.astype(np.float32) / 255.0
    # random slant + rotation
    ph, pw = patch.shape
    sh = rng.uniform(-0.25, 0.1)
    A = np.array([[1, sh, -sh * ph / 2], [0, 1, 0]], np.float32)
    R = cv2.getRotationMatrix2D((pw / 2, ph / 2), rng.normal(0, 2), 1.0)
    patch = cv2.warpAffine(patch, A, (pw, ph))
    patch = cv2.warpAffine(patch, R, (pw, ph))
    max_w = int(w * 0.92)
    if patch.shape[1] > max_w:
        s = max_w / patch.shape[1]
        patch = cv2.resize(patch, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ph, pw = patch.shape
    ox = x + int(rng.uniform(0.03, max(0.04, (w - pw) / w - 0.02)) * w) if pw < w else x
    oy = y + int(h * rng.uniform(0.62, 0.74)) - ph // 2  # below the printed label, as on real sheets
    oy = int(np.clip(oy, y, y + h - ph)); ox = int(np.clip(ox, x, x + w - pw))
    _apply(canvas[oy:oy + ph, ox:ox + pw], patch * op, ink, rng, tool)


def render_form(template: np.ndarray, layout: dict, f: FormSpec, rng, fonts) -> np.ndarray:
    img = template.copy()
    sn = layout["student_number"]
    # bubbles
    for col, digits in enumerate(f.sn_marks):
        for d in digits:
            draw_bubble_mark(img, sn["boxes"][col][d], "fill", f.tool, f.style, rng)
    for q, ms in f.marks.items():
        for opt, kind in ms:
            draw_bubble_mark(img, layout["questions"][str(q)][opt], kind, f.tool, f.style, rng)
    # handwriting
    fl = layout["fields"]
    draw_text(img, fl["name"], f.name, rng, fonts)
    draw_text(img, fl["module_code"], f.module_code, rng, fonts)
    draw_text(img, fl["seat_number"], f.seat_number, rng, fonts)
    d = f.date.split("-")
    written_date = str(rng.choice([f.date, f"{d[2]}/{d[1]}/{d[0]}", f"{int(d[2])}/{int(d[1])}/{d[0][2:]}", f"{d[2]}.{d[1]}.{d[0]}"]))
    draw_text(img, fl["date"], written_date, rng, fonts)
    for c, box in enumerate(fl["student_number_written"]):
        if box is not None and f.student_number[c].isdigit():
            x, y, w, h = box
            draw_text(img, [x + 3, y + 3, w - 6, h - 6], f.student_number[c], rng, fonts)
    # occasional stray pencil mark
    if rng.random() < 0.15:
        H, W = img.shape[:2]
        p0 = (int(rng.uniform(0.05, 0.95) * W), int(rng.uniform(0.3, 0.95) * H))
        p1 = (p0[0] + int(rng.normal(0, 60)), p0[1] + int(rng.normal(0, 30)))
        m = np.zeros(img.shape[:2], np.float32)
        cv2.line(m, p0, p1, 1.0, 3, cv2.LINE_AA)
        _apply(img, m * 0.5, np.array([90.0, 90, 90]), rng, "pencil")
    return img


# =============================================================================== camera
def _background(h, w, rng, busy=False):
    base = rng.uniform(40, 200, 3)
    bg = np.ones((h, w, 3), np.float32) * base
    noise = cv2.GaussianBlur(rng.normal(0, 25, (h // 8 + 1, w // 8 + 1, 3)).astype(np.float32), (0, 0), 3)
    bg += cv2.resize(noise, (w, h))
    if busy:
        for _ in range(int(rng.integers(8, 25))):
            c = tuple(float(v) for v in rng.uniform(0, 255, 3))
            p = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
            if rng.random() < 0.5:
                cv2.circle(bg, p, int(rng.uniform(20, w / 5)), c, -1)
            else:
                cv2.rectangle(bg, p, (p[0] + int(rng.uniform(30, w / 3)), p[1] + int(rng.uniform(30, h / 3))), c, -1)
        bg = cv2.GaussianBlur(bg, (0, 0), 2)
    return np.clip(bg, 0, 255).astype(np.uint8)


def _lighting(img, rng, strength):
    h, w = img.shape[:2]
    gx, gy = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    a = rng.uniform(0, 2 * np.pi)
    grad = 1 - strength * (0.5 + 0.5 * (np.cos(a) * gx + np.sin(a) * gy)) * rng.uniform(0.5, 1)
    tint = rng.uniform(0.92, 1.05, 3)  # colour temperature
    return np.clip(img.astype(np.float32) * grad[..., None] * tint, 0, 255).astype(np.uint8)


def _shadow(img, rng):
    h, w = img.shape[:2]
    pts = np.array([[rng.uniform(-0.2, 1.2) * w, rng.uniform(-0.2, 1.2) * h] for _ in range(4)], np.int32)
    m = np.zeros((h, w), np.float32)
    cv2.fillPoly(m, [cv2.convexHull(pts)], 1.0)
    m = cv2.GaussianBlur(m, (0, 0), rng.uniform(10, 40))
    dark = rng.uniform(0.35, 0.65)
    return np.clip(img.astype(np.float32) * (1 - (1 - dark) * m[..., None]), 0, 255).astype(np.uint8)


def capture(page: np.ndarray, kind: str, rng) -> tuple[np.ndarray, np.ndarray]:
    """Simulate scanning/photographing. Returns (image, H) where H maps template px -> image px."""
    th, tw = page.shape[:2]
    src = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])
    if kind == "scan":
        out_w = int(rng.uniform(1240, 2480))
        s = out_w / tw * rng.uniform(0.95, 1.0)
        ang = rng.normal(0, 0.8)
        jit = 0.002
        margin = rng.uniform(0.0, 0.03)
    elif kind == "photo":
        out_w = int(rng.uniform(1500, 3000))
        s = out_w / tw * rng.uniform(0.75, 0.92)
        ang = rng.normal(0, 4)
        jit = rng.uniform(0.01, 0.05)
        margin = None
    else:  # hard
        out_w = int(rng.uniform(1200, 2400))  # WhatsApp-like low-res is ~1200-1600 px
        s = out_w / tw * rng.uniform(0.72, 0.92)  # the sheet still fills most of the frame
        ang = rng.normal(0, 12) + (float(rng.choice([0, 90, 180, 270], p=[0.6, 0.15, 0.1, 0.15])))
        jit = rng.uniform(0.025, 0.07)
        margin = None
    out_h = int(round(out_w * th / tw)) if kind == "scan" else int(round(out_w * rng.uniform(1.25, 1.45)))
    if kind != "scan" and ang % 180 > 45 and ang % 180 < 135:
        out_w, out_h = out_h, out_w
    # destination corners: scaled + rotated page centred in output, then perspective jitter
    c = np.array([out_w / 2 + rng.normal(0, 0.02 * out_w), out_h / 2 + rng.normal(0, 0.02 * out_h)])
    if kind == "scan":
        s = min(s, (1 - margin) * min(out_w / tw, out_h / th))
    pts = (src - [tw / 2, th / 2]) * s
    t = math.radians(ang)
    Rm = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    noise = rng.normal(0, jit * out_w, (4, 2))
    for _ in range(30):  # the whole sheet must stay inside the frame (as in every real photo)
        dst = (pts @ Rm.T + c + noise).astype(np.float32)
        inside = (dst[:, 0] > 0.01 * out_w).all() and (dst[:, 0] < 0.99 * out_w).all() and \
                 (dst[:, 1] > 0.01 * out_h).all() and (dst[:, 1] < 0.99 * out_h).all()
        if inside:
            break
        pts *= 0.95
        noise *= 0.95
        c = 0.5 * c + 0.5 * np.array([out_w / 2, out_h / 2])
    H = cv2.getPerspectiveTransform(src, dst)

    if kind == "scan":
        bg = np.full((out_h, out_w, 3), rng.uniform(235, 255), np.uint8)
    else:
        bg = _background(out_h, out_w, rng, busy=(kind == "hard" and rng.random() < 0.6))
    warped = cv2.warpPerspective(page, H, (out_w, out_h), flags=cv2.INTER_AREA, borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.ones(page.shape[:2], np.uint8) * 255, H, (out_w, out_h), flags=cv2.INTER_NEAREST)
    img = np.where(mask[..., None] > 0, warped, bg)

    if kind == "scan":
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 0.9))
        if rng.random() < 0.35:
            img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        q = int(rng.uniform(70, 95))
    elif kind == "photo":
        img = _lighting(img, rng, rng.uniform(0.1, 0.35))
        if rng.random() < 0.3:
            img = _shadow(img, rng)
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.4, 1.3))
        q = int(rng.uniform(60, 92))
    else:
        img = _lighting(img, rng, rng.uniform(0.3, 0.6))
        if rng.random() < 0.6:
            img = _shadow(img, rng)
        if rng.random() < 0.5:  # dim
            g = rng.uniform(1.3, 2.0)
            img = (255 * (img / 255.0) ** g).astype(np.uint8)
        if rng.random() < 0.4:  # motion blur
            k = int(rng.integers(5, 13)); kern = np.zeros((k, k), np.float32)
            kern[k // 2] = 1 / k
            kern = cv2.warpAffine(kern, cv2.getRotationMatrix2D((k / 2, k / 2), rng.uniform(0, 180), 1), (k, k))
            img = cv2.filter2D(img, -1, kern / max(kern.sum(), 1e-6))
        else:
            img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.6, 2.0))
        q = int(rng.uniform(40, 80))
    img = np.clip(img.astype(np.float32) + rng.normal(0, rng.uniform(1, 5), img.shape), 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR), H


# =============================================================================== main
DEFAULT_P = dict(
    blank=0.06, double=0.04, sloppy=0.03, faint=0.015, changed=0.03,
    sn_blank_col=0.01, sn_double_col=0.01, force_nine=0.7, pencil=0.7, fill_style=0.6,
)


_W: dict = {}


def _init_worker(templates_dir: str, fonts: list, kinds: list, out: str, p_0to9: float, debug: bool):
    cv2.setNumThreads(1)
    _W["tpl"] = {n: (cv2.imread(str(Path(templates_dir) / f"{n}.png")), json.loads((Path(templates_dir) / f"{n}.json").read_text()))
                 for n in ["s3231_0to8", "s3231_0to9"]}
    _W.update(fonts=[Path(f) for f in fonts], kinds=kinds, out=Path(out), p_0to9=p_0to9, debug=debug)


def generate_writer(job: tuple) -> tuple[list, list]:
    """Render all forms of one synthetic writer. Seeded per writer -> reproducible in parallel."""
    si, split, n_forms, seed = job
    rng = np.random.default_rng([seed, si])
    out, tpl, kinds = _W["out"], _W["tpl"], _W["kinds"]
    sid = f"s{si + 1:03d}"
    (out / "images" / sid).mkdir(parents=True, exist_ok=True)
    tool_bias = "pencil" if rng.random() < DEFAULT_P["pencil"] else "pen"  # writers are consistent-ish
    rows, img_rows = [], []
    for fi in range(n_forms):
        fid = f"{sid}-f{fi + 1:02d}"
        tname = "s3231_0to9" if rng.random() < _W["p_0to9"] else "s3231_0to8"
        timg, lay = tpl[tname]
        p = dict(DEFAULT_P, pencil=0.85 if tool_bias == "pencil" else 0.15)
        f = sample_form(rng, fid, tname, len(lay["student_number"]["digits"]), p)
        page = render_form(timg, lay, f, rng, _W["fonts"])
        if _W["debug"]:
            cv2.imwrite(str(out / "images" / sid / f"{fid}-clean.jpg"), page, [cv2.IMWRITE_JPEG_QUALITY, 90])
        made = []
        for kind in kinds:
            img, H = capture(page, kind, rng)
            fn = f"{fid}-{kind}.jpg"
            cv2.imwrite(str(out / "images" / sid / fn), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            made.append(kind)
            img_rows.append({"image": f"images/{sid}/{fn}", "form_id": fid, "kind": kind, "template": tname,
                             "width": img.shape[1], "height": img.shape[0],
                             "H_template_to_image": json.dumps(H.tolist())})  # full precision: perspective terms are ~1e-6
        row = {"form_id": fid, "contributor": sid, "template": tname, "source": "synthetic",
               "student_number": f.student_number,
               "student_number_written": "".join(c if c.isdigit() else "-" for c in f.student_number)}
        row.update({f"q{i}": a for i, a in enumerate(f.answers, 1)})
        row.update({"name": f.name, "module_code": f.module_code, "seat_number": f.seat_number, "date": f.date,
                    "split": split, "tool": f.tool, "style": f.style, "n_answered": f.n_answered,
                    "sloppy": ";".join(f.sloppy), "changed": ";".join(f.changed),
                    "n_images": len(made), "image_kinds": ",".join(made)})
        rows.append(row)
        pred = to_prediction_json(f)
        pred["raw"] = {"student_number": f.student_number, **{f"q{i}": a for i, a in enumerate(f.answers, 1)}}
        pred["meta"] = {k: row[k] for k in ["template", "split", "tool", "style", "n_answered", "sloppy", "changed", "source"]}
        (out / "labels" / "json" / f"{fid}.json").write_text(json.dumps(pred, indent=1))
    return rows, img_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--templates", type=Path, default=Path("data/templates"))
    ap.add_argument("--out", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--students", type=int, default=60, help="synthetic 'writers'; splits are made by writer")
    ap.add_argument("--forms-per-student", type=int, default=10)
    ap.add_argument("--kinds", default="scan,photo,hard")
    ap.add_argument("--p-0to9", type=float, default=0.8, help="fraction of forms on the real 0-9 sheet")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--fonts", type=Path, default=Path("data/fonts"), help="optional folder of handwriting .ttf/.otf")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--debug", action="store_true", help="also save the clean rendered sheet per form")
    args = ap.parse_args()

    for n in ["s3231_0to8", "s3231_0to9"]:
        assert (args.templates / f"{n}.png").exists(), f"missing {n}.png - run scripts/build_template.py first"
    fonts = sorted([*args.fonts.glob("*.ttf"), *args.fonts.glob("*.otf")]) if args.fonts.exists() else []
    print(f"handwriting fonts: {len(fonts) or 'none (Hershey fallback)'} | workers: {args.workers}")
    (args.out / "labels" / "json").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    n_val = int(round(args.students * args.val_frac))
    splits = ["val"] * n_val + ["train"] * (args.students - n_val)
    rng.shuffle(splits)
    jobs = [(si, splits[si], args.forms_per_student, args.seed) for si in range(args.students)]
    init = (str(args.templates), [str(f) for f in fonts], args.kinds.split(","), str(args.out), args.p_0to9, args.debug)

    rows, img_rows = [], []
    if args.workers > 1:
        with mp.get_context("spawn").Pool(args.workers, initializer=_init_worker, initargs=init) as pool:
            for r, ir in tqdm(pool.imap(generate_writer, jobs), total=len(jobs), desc="writers"):
                rows += r; img_rows += ir
    else:
        _init_worker(*init)
        for job in tqdm(jobs, desc="writers"):
            r, ir = generate_writer(job)
            rows += r; img_rows += ir

    df = pd.DataFrame(rows)
    df.to_csv(args.out / "labels" / "labels.csv", index=False)
    pd.DataFrame(img_rows).to_csv(args.out / "labels" / "images.csv", index=False)
    print(f"\n{len(rows)} forms, {len(img_rows)} images -> {args.out}")
    print(df.groupby(["split", "template"]).size().to_string())
    sn = df["student_number"].str
    print(f"forms whose student number contains a 9: {(sn.contains('9')).sum()}")


if __name__ == "__main__":
    main()
