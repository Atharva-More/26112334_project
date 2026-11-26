"""
Build clean S3231 form templates + machine-readable layout maps.

Renders the blank form (Figure 1, page 2) from the project spec PDF, crops it to the
sheet, and measures every element from the image itself:
  * right-edge timing marks (one per bubble row),
  * student-number bubbles (column x digit),
  * MCQ bubbles (question x option A-E),
  * handwriting boxes (name, module code, seat no, date, 8 written-digit boxes).

It writes two variants:
  s3231_0to8  - exactly the sheet in the spec (student-number digits 0-8, as printed
                for the class dataset)
  s3231_0to9  - the real exam sheet: ten student-number rows (0-9) in the same span as
                the spec's nine, one timing mark per row, no grey field boxes and no pale
                shading. Geometry measured on real 0-9 scans (stress_test/p19).

Usage:
    python scripts/build_template.py --pdf path/to/v1.pdf --out data/templates
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pymupdf

OPTIONS = "ABCDE"


# ----------------------------------------------------------------------------- render
def render_sheet(pdf: Path, page_index: int = 1, target_width: int = 2480) -> np.ndarray:
    """Render the figure page and crop to the sheet's outer frame, ~A4 @ 300 dpi."""
    doc = pymupdf.open(pdf)
    page = doc[page_index]
    # 1st pass at low res to find the frame
    zoom0 = 2.0
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom0, zoom0))
    im0 = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]
    g0 = cv2.cvtColor(im0, cv2.COLOR_RGB2GRAY)
    _, b0 = cv2.threshold(g0, 100, 255, cv2.THRESH_BINARY_INV)
    n, _, st, _ = cv2.connectedComponentsWithStats(b0)
    frame = max(st[1:], key=lambda s: s[2] * s[3])  # the figure border
    x, y, w, h = (frame[:4] / zoom0).tolist()  # in PDF points
    # 2nd pass: render just the frame at the target resolution
    zoom = target_width / w
    clip = pymupdf.Rect(x, y, x + w, y + h)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip)
    im = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]
    im = cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_RGB2BGR)
    # paint out the figure border (not part of the printed sheet)
    m = max(4, int(round(0.004 * im.shape[1])))
    im[:m, :] = im[-m:, :] = 255
    im[:, :m] = im[:, -m:] = 255
    return im


# ----------------------------------------------------------------------------- measure
def find_timing_marks(img: np.ndarray) -> list[list[int]]:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, b = cv2.threshold(g, 90, 255, cv2.THRESH_BINARY_INV)
    n, _, st, _ = cv2.connectedComponentsWithStats(b)
    W = img.shape[1]
    marks = [
        s[:4].tolist()
        for s in st[1:]
        if s[0] > 0.75 * W and 1.6 < s[2] / max(s[3], 1) < 3.5
        and s[4] > 0.85 * s[2] * s[3] and s[2] > 0.015 * W
    ]
    return sorted(marks, key=lambda s: s[1])


def pink_mask(img: np.ndarray) -> np.ndarray:
    B, G, R = [img[..., i].astype(int) for i in range(3)]
    return (((R - G) > 60) & (R > 150)).astype(np.uint8) * 255


def bubbles_in_row(pink: np.ndarray, yc: float, half_h: int, bubble_w: tuple[int, int]):
    """Return bubble boxes (x,y,w,h) left->right in a horizontal strip centred at yc."""
    y0, y1 = int(yc - half_h), int(yc + half_h)
    strip = pink[y0:y1]
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, half_h // 2), 3))
    strip = cv2.morphologyEx(strip, cv2.MORPH_CLOSE, k)
    n, _, st, _ = cv2.connectedComponentsWithStats(strip)
    boxes = [
        [int(s[0]), int(s[1] + y0), int(s[2]), int(s[3])]
        for s in st[1:]
        if bubble_w[0] <= s[2] <= bubble_w[1] and s[3] >= 0.3 * half_h
    ]
    return sorted(boxes, key=lambda b: b[0])


def find_grey_boxes(img: np.ndarray) -> list[list[int]]:
    """Light-grey handwriting fields (Name, Module Code, Seat No, Date)."""
    b, g, r = [img[..., i].astype(int) for i in range(3)]
    grey = (np.abs(r - g) < 6) & (np.abs(g - b) < 6) & (r > 215) & (r < 248)
    grey = cv2.morphologyEx(grey.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(grey)
    H, W = img.shape[:2]
    boxes = [s[:4].tolist() for s in st[1:] if s[2] > 0.08 * W and s[3] > 0.012 * H and s[1] < 0.3 * H]
    return sorted(boxes, key=lambda s: (round(s[1] / 20), s[0]))


def find_written_digit_boxes(img: np.ndarray, sn_cols_x: list[int], sn_top: int) -> list[list[int]]:
    """8 small outlined squares just above the student-number bubbles."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, b = cv2.threshold(g, 200, 255, cv2.THRESH_BINARY_INV)
    cnts, _ = cv2.findContours(b, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    pitch = np.median(np.diff(sn_cols_x))
    cands = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if 0.6 * pitch < w < 1.1 * pitch and 0.6 * pitch < h < 1.3 * pitch and sn_top - 4 * pitch < y < sn_top:
            cands.append([x, y, w, h])
    # one box per column: nearest to each column centre, largest
    out = []
    for cx in sn_cols_x:
        near = [c for c in cands if abs(c[0] + c[2] / 2 - cx) < pitch / 2]
        out.append(max(near, key=lambda c: c[2] * c[3]) if near else None)
    return out


def build_layout(img: np.ndarray, name: str) -> dict:
    H, W = img.shape[:2]
    marks = find_timing_marks(img)
    hs = np.array([m[3] for m in marks])
    ys = np.array([m[1] + m[3] / 2 for m in marks])
    gaps = np.diff(ys)
    # MCQ rows: 6 groups of 5 equally spaced marks; SN rows: run of 9 equally spaced marks
    pink = pink_mask(img)
    bw = (int(0.012 * W), int(0.024 * W))  # plausible bubble glyph width range
    half = int(hs.mean() * 0.9)

    rows = []
    for m, yc in zip(marks, ys):
        bx = bubbles_in_row(pink, yc, half, bw)
        rows.append((m, yc, bx))
    # SN bubbles sit in the right part of the header; ignore pink text elsewhere on the row
    sn_rows = [(m, yc, [b for b in bx if b[0] > 0.6 * W]) for m, yc, bx in rows]
    sn_rows = [r for r in sn_rows if len(r[2]) == 8 and r[1] < 0.35 * H]
    q_rows = [r for r in rows if len(r[2]) == 20]
    assert len(sn_rows) == 9, f"expected 9 student-number rows, got {len(sn_rows)}"
    assert len(q_rows) == 30, f"expected 30 MCQ rows, got {len(q_rows)}"

    student_number = {
        "digits": list(range(9)),
        "boxes": [[sn_rows[d][2][c] for d in range(9)] for c in range(8)],  # [col][digit]
        "timing_marks": [r[0] for r in sn_rows],
    }
    questions = {}
    for r_i, (_, _, bx) in enumerate(q_rows):
        for blk in range(4):
            q = blk * 30 + r_i + 1
            questions[str(q)] = {OPTIONS[o]: bx[blk * 5 + o] for o in range(5)}

    # regularise: every bubble gets the median glyph size, anchored at its left edge / row centre
    allb = [b for col in student_number["boxes"] for b in col] + [b for q in questions.values() for b in q.values()]
    mw, mh = int(np.median([b[2] for b in allb])), int(np.median([b[3] for b in allb]))
    fix = lambda b: [b[0], int(b[1] + b[3] / 2 - mh / 2), mw, mh]
    student_number["boxes"] = [[fix(b) for b in col] for col in student_number["boxes"]]
    questions = {q: {o: fix(b) for o, b in opts.items()} for q, opts in questions.items()}

    grey = find_grey_boxes(img)
    assert len(grey) >= 4, f"expected 4 grey field boxes, got {grey}"
    grey = grey[:4]
    # order: name (top), module (middle), seat (bottom-left), date (bottom-right)
    grey.sort(key=lambda b: (b[1], b[0]))
    fields = {"name": grey[0], "module_code": grey[1], "seat_number": grey[2], "date": grey[3]}
    sn_cols_x = [int(np.mean([b[0] + b[2] / 2 for b in col])) for col in student_number["boxes"]]
    fields["student_number_written"] = find_written_digit_boxes(img, sn_cols_x, student_number["boxes"][0][0][1])

    return {
        "name": name,
        "size": [W, H],
        "timing_marks": marks,
        "student_number": student_number,
        "questions": questions,
        "fields": fields,
    }


# ----------------------------------------------------------------------------- 0-9 variant
def remove_tints(img: np.ndarray, fields: dict) -> np.ndarray:
    """Real sheets have no grey field boxes and no pale-pink row/column shading."""
    out = img.copy()
    b, g, r = [img[..., i].astype(int) for i in range(3)]
    pale_pink = (r > 232) & (g > 195) & (g < r - 6) & (np.abs(g - b) < 14)
    pale_grey = (np.abs(r - g) < 8) & (np.abs(g - b) < 8) & (r > 212) & (r < 250)
    area = cv2.morphologyEx((pale_pink | pale_grey).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    area = cv2.dilate(area, np.ones((3, 3), np.uint8)) & (pale_pink | pale_grey).astype(np.uint8)
    out[area > 0] = 255
    for k in ["name", "module_code", "seat_number", "date"]:  # whole field rectangles -> paper, keep dark label text
        x, y, w, h = fields[k]
        roi = out[y : y + h, x : x + w]
        light = roi.min(axis=2) > 200
        roi[light] = 255
    return out


def make_0to9_variant(img: np.ndarray, layout: dict) -> tuple[np.ndarray, dict]:
    """Real UCD S3231 sheet, measured on the p19 stress-test scans (timing-mark fit, residual < 10 px):
    identical to the spec figure except (a) ten student-number rows 0-9 spread evenly between the
    positions of the spec's rows 0 and 8 (pitch 42 px instead of 47), one timing mark per row, and
    (b) no grey field boxes and no pale-pink row/column shading."""
    lay = json.loads(json.dumps(layout))
    sn = lay["student_number"]
    clean = remove_tints(img, lay["fields"])
    out = clean.copy()

    rows_c = [b[1] + b[3] / 2 for b in sn["boxes"][0]]  # spec row centres 0..8
    new_c = np.linspace(rows_c[0], rows_c[-1], 10)
    bw, bh = sn["boxes"][0][0][2], sn["boxes"][0][0][3]
    pad_y = 10
    # glyph patches (tint-free) for digits 0..8 per column
    patches = [[clean[b[1] - pad_y : b[1] + bh + pad_y, b[0] - 4 : b[0] + bw + 4].copy() for b in col] for col in sn["boxes"]]
    # erase the old block and old SN timing marks
    x0 = min(c[0][0] for c in sn["boxes"]) - 12
    x1 = max(c[0][0] for c in sn["boxes"]) + bw + 12
    out[int(rows_c[0] - bh / 2 - pad_y - 4) : int(rows_c[-1] + bh / 2 + pad_y + 4), x0:x1] = 255
    tm = sn["timing_marks"]
    tm_patch = clean[tm[0][1] - 3 : tm[0][1] + tm[0][3] + 3, tm[0][0] - 3 : tm[0][0] + tm[0][2] + 3].copy()
    for x, y, w, h in tm:
        out[y - 4 : y + h + 4, x - 4 : x + w + 4] = 255

    # digit 9 patch: copy of 8 with the inner glyph redrawn
    nine = []
    for col in patches:
        p8 = col[8].copy()
        pm = pink_mask(p8)
        inner = pm[:, int(0.32 * p8.shape[1]) : int(0.68 * p8.shape[1])]
        ys_, _ = np.nonzero(inner)
        gh, gy0 = ys_.max() - ys_.min() + 1, ys_.min()
        ink = tuple(int(v) for v in np.median(p8[pm > 0], axis=0))
        cx0, cx1 = int(0.32 * p8.shape[1]), int(0.68 * p8.shape[1])
        p8[:, cx0:cx1] = 255
        fs = cv2.getFontScaleFromHeight(cv2.FONT_HERSHEY_SIMPLEX, int(gh), 1) * 1.3
        th = max(1, int(round(gh / 12)))
        (tw, _), _ = cv2.getTextSize("9", cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        cv2.putText(p8, "9", (p8.shape[1] // 2 - tw // 2, gy0 + gh - 1), cv2.FONT_HERSHEY_SIMPLEX, fs, ink, th, cv2.LINE_AA)
        nine.append(p8)

    new_boxes, new_tm = [], []
    for c, col in enumerate(sn["boxes"]):
        bx = col[0][0]
        colb = []
        for d in range(10):
            p = patches[c][d] if d < 9 else nine[c]
            top = int(round(new_c[d] - bh / 2)) - pad_y
            region = out[top : top + p.shape[0], bx - 4 : bx - 4 + p.shape[1]]
            np.minimum(region, p, out=region)  # darken-blend so neighbours never get erased
            colb.append([bx, int(round(new_c[d] - bh / 2)), bw, bh])
        new_boxes.append(colb)
    tx, tw_, th_ = tm[0][0], tm[0][2], tm[0][3]
    for d in range(10):
        y = int(round(new_c[d] - th_ / 2))
        out[y - 3 : y - 3 + tm_patch.shape[0], tx - 3 : tx - 3 + tm_patch.shape[1]] = tm_patch
        new_tm.append([tx, y, tw_, th_])

    old = {tuple(m) for m in tm}
    lay["timing_marks"] = sorted([m for m in lay["timing_marks"] if tuple(m) not in old] + new_tm, key=lambda m: m[1])
    sn.update(boxes=new_boxes, timing_marks=new_tm, digits=list(range(10)))
    lay["name"] = "s3231_0to9"
    lay["provisional"] = False
    lay["calibration"] = "student-number rows and field style measured on real 0-9 scans (stress_test/p19)"
    return out, lay


# ----------------------------------------------------------------------------- debug draw
def draw_layout(img: np.ndarray, lay: dict) -> np.ndarray:
    vis = img.copy()
    for col in lay["student_number"]["boxes"]:
        for x, y, w, h in col:
            cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 0, 0), 2)
    for q, opts in lay["questions"].items():
        for o, (x, y, w, h) in opts.items():
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 160, 0), 2)
    for k, v in lay["fields"].items():
        for x, y, w, h in v if k == "student_number_written" else [v]:
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 120, 255), 3)
    for x, y, w, h in lay["timing_marks"]:
        cv2.rectangle(vis, (x - 3, y - 3), (x + w + 3, y + h + 3), (255, 0, 255), 2)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True, type=Path)
    ap.add_argument("--out", default=Path("data/templates"), type=Path)
    ap.add_argument("--page", default=1, type=int, help="0-based page index of Figure 1")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    img = render_sheet(args.pdf, args.page)
    lay = build_layout(img, "s3231_0to8")
    img9, lay9 = make_0to9_variant(img, lay)

    for im, ly in [(img, lay), (img9, lay9)]:
        cv2.imwrite(str(args.out / f"{ly['name']}.png"), im)
        (args.out / f"{ly['name']}.json").write_text(json.dumps(ly, indent=1))
        cv2.imwrite(str(args.out / f"{ly['name']}_layout_debug.jpg"), draw_layout(im, ly), [cv2.IMWRITE_JPEG_QUALITY, 85])
        n_q = len(ly["questions"])
        print(f"{ly['name']}: size={ly['size']} questions={n_q} sn_digits={ly['student_number']['digits'][-1] + 1} "
              f"timing_marks={len(ly['timing_marks'])}")


if __name__ == "__main__":
    main()
