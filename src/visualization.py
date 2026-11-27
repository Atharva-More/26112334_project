"""
Extension 2 - annotated visualisation of the recognised responses.

annotate(diag, pred, out_path, answer_key=None) draws on the registered sheet (template frame):
  without an answer key:
    blue box    - the recognised answer
    orange      - invalid: several bubbles filled, or a tick/cross/circle/faint mark ('?'); output null
    grey dot    - blank question (answered region only); output null
    purple      - row position could not be verified (output null)
  with an answer key (dict {"1": "A", ...} or a prediction-style JSON with "answers"):
    green       - correct answer
    red         - incorrect answer (the key's answer is outlined in green)
    grey/orange - blank / invalid (ambiguous) answers, both scored as not correct
A header shows the student number and, with a key, the score. Saved separately from the JSON.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

GREEN, RED, BLUE, ORANGE, GREY, PURPLE = (40, 170, 40), (30, 30, 220), (220, 110, 20), (0, 140, 255), (150, 150, 150), (200, 60, 160)


def _key_answers(answer_key):
    if answer_key is None:
        return None
    a = answer_key.get("answers", answer_key)
    return {str(k): v for k, v in a.items()}


def annotate(diag: dict, pred: dict, out_path=None, answer_key=None, max_width: int = 1800) -> np.ndarray:
    reg = diag.get("_reg")
    if reg is None or reg.warped is None:
        raise ValueError(f"no registered image (status: {diag.get('status')})")
    img = reg.warped.copy()
    lay = reg.layout
    raw = diag.get("raw", {})
    key = _key_answers(answer_key)
    th = 3
    n_correct = n_scored = 0
    last_used = max([q for q, c in raw.items() if c not in ("-",)] + [0])

    for q in range(1, 121):
        boxes = lay["questions"][str(q)]
        code = raw.get(q, "-")
        ans = pred["answers"].get(str(q))
        k = key.get(str(q)) if key else None
        xq, yq = boxes["A"][0] - 70, boxes["A"][1] + boxes["A"][3]

        def box(opt, colour, t=th, pad=5):
            x, y, w, h = boxes[opt]
            cv2.rectangle(img, (x - pad, y - pad), (x + w + pad, y + h + pad), colour, t)

        if code == "!":
            cv2.putText(img, "?", (xq - 25, yq), cv2.FONT_HERSHEY_SIMPLEX, 1.0, PURPLE, 3)
            for o in "ABCDE":
                box(o, PURPLE, 2)
        elif ans is not None:
            if key is None:
                box(ans, BLUE)
            elif k == ans:
                box(ans, GREEN, 4)
            else:
                box(ans, RED, 4)
                if k in tuple("ABCDE"):
                    box(k, GREEN, 2, 9)
        elif code not in ("-", None):  # invalid: multiple or sloppy
            marked = [c for c in code if c in "ABCDE"] or diag.get("flagged", {}).get(q) or list("ABCDE")
            for o in marked:
                box(o, ORANGE, 3)
            if key and k in tuple("ABCDE"):
                box(k, GREEN, 2, 9)
        elif q <= last_used or (key and k in tuple("ABCDE")):
            x, y, w, h = boxes["A"]
            cv2.circle(img, (x - 25, y + h // 2), 7, GREY, -1)
            if key and k in tuple("ABCDE"):
                box(k, GREEN, 2, 9)
        if key and k in tuple("ABCDE"):
            n_scored += 1
            n_correct += int(ans == k)

    # student number: box the recognised digit in each column
    sn = pred.get("student_number")
    sn_raw = diag.get("student_number_raw", "")
    for c, col in enumerate(lay["student_number"]["boxes"]):
        ch = sn_raw[c] if c < len(sn_raw) else "-"
        if ch.isdigit() and int(ch) < len(col):
            x, y, w, h = col[int(ch)]
            cv2.rectangle(img, (x - 4, y - 4), (x + w + 4, y + h + 4), BLUE if sn else ORANGE, 3)

    # header
    lines = [f"student number: {sn if sn else 'null (' + (sn_raw or '?') + ')'}   sheet: {diag.get('sheet')}"]
    if key:
        lines.append(f"score: {n_correct} / {n_scored} correct")
    lines.append("legend: " + ("green correct | red incorrect | orange invalid | grey blank | purple unverified"
                               if key else "blue answer | orange invalid | grey blank | purple unverified"))
    pad_h = 60 * len(lines) + 30
    canvas = np.full((img.shape[0] + pad_h, img.shape[1], 3), 255, np.uint8)
    canvas[pad_h:] = img
    for i, t in enumerate(lines):
        cv2.putText(canvas, t, (40, 55 + 60 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 3, cv2.LINE_AA)
    s = min(1.0, max_width / canvas.shape[1])
    out = cv2.resize(canvas, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else canvas
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), out, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return out
