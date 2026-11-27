"""
End-to-end pipeline: image -> registration -> bubble reading (+ text fields) -> prediction dict.

The returned prediction ALWAYS follows the required schema, whatever happens:
    {"student_number": str|None, "answers": {"1".."120": "A".."E"|None},
     "name": str|None, "module_code": str|None, "seat_number": str|None, "date": str|None}
Unreadable images, failed registrations and unexpected errors give all-null predictions rather than a
crash or a guess. Extra diagnostics are returned separately (never written into the JSON).
"""
from __future__ import annotations

import time
import traceback
from pathlib import Path

import numpy as np

from .mcq_detection import decide, default_model, extract_features
from .preprocessing import load_image
from .registration import Registrar
from .text_recognition import FIELDS, recognise_fields

N_QUESTIONS = 120


def empty_prediction() -> dict:
    return {"student_number": None,
            "answers": {str(q): None for q in range(1, N_QUESTIONS + 1)},
            **{f: None for f in FIELDS}}


class OMRPipeline:
    def __init__(self, models_dir: str | Path | None = None, templates_dir: str | Path | None = None,
                 reg_stages: dict | None = None, relocate_rows: bool = True):
        """reg_stages / relocate_rows: only for ablation experiments; defaults = the full system."""
        root = Path(__file__).resolve().parents[1]
        self.registrar = Registrar(templates_dir or root / "data" / "templates", stages=reg_stages)
        self.relocate_rows = relocate_rows
        self.model, self.t_fill, self.t_sloppy, self.t_second = default_model(models_dir or root / "models")

    def process(self, image) -> tuple[dict, dict]:
        """image: path or BGR array. Returns (prediction, diagnostics)."""
        t0 = time.perf_counter()
        pred, diag = empty_prediction(), {"status": "ok"}
        try:
            img = load_image(image) if isinstance(image, (str, Path)) else image
            if img is None:
                diag["status"] = "unreadable_image"
                return pred, diag
            reg = self.registrar.register(img)
            diag.update(sheet=reg.sheet, registration={k: v for k, v in reg.info.items() if not isinstance(v, dict)})
            if not reg.ok:
                diag["status"] = "registration_failed"
                return pred, diag
            feats = extract_features(reg.warped, reg.layout, relocate=self.relocate_rows)
            res = decide(feats, self.model.predict_proba(feats), self.t_fill, self.t_sloppy,
                         sn_reliable=reg.layout.get("student_number_reliable", True), t_second=self.t_second)
            pred["student_number"] = res["student_number"]
            pred["answers"] = {str(q): res["answers"].get(q) for q in range(1, N_QUESTIONS + 1)}
            for k, v in recognise_fields(reg.warped, reg.layout).items():
                pred[k] = v
            diag.update(raw=res["raw"], flagged=res["flagged"], student_number_raw=res["student_number_raw"],
                        model=getattr(self.model, "name", "?"), _reg=reg, _features=feats)
        except Exception as e:  # never crash: fall back to the all-null prediction
            pred = empty_prediction()
            diag.update(status="error", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc())
        finally:
            diag["time_s"] = round(time.perf_counter() - t0, 3)
        return pred, diag


def validate_prediction(pred: dict) -> list[str]:
    """Schema check used by tests/evaluate: returns a list of problems (empty = valid)."""
    problems = []
    for k in ("student_number", "answers", *FIELDS):
        if k not in pred:
            problems.append(f"missing key {k}")
    sn = pred.get("student_number")
    if sn is not None and not (isinstance(sn, str) and sn.isdigit()):
        problems.append("student_number must be a digit string or null")
    ans = pred.get("answers", {})
    if set(ans) != {str(q) for q in range(1, N_QUESTIONS + 1)}:
        problems.append("answers must have keys '1'..'120'")
    bad = [q for q, a in ans.items() if a is not None and a not in ("A", "B", "C", "D", "E")]
    if bad:
        problems.append(f"invalid answer values for {bad[:5]}")
    for f in FIELDS:
        if pred.get(f) is not None and not isinstance(pred.get(f), str):
            problems.append(f"{f} must be a string or null")
    return problems
