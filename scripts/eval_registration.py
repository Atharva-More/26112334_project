"""
Evaluate registration.

Synthetic data (exact ground truth): for every bubble centre p in the template, the true position in
the warped image is E(p) = H_pred(H_true(p)); the error is |E(p) - (p + block offset)| in template px
(~300 dpi, bubble = 43 x 20 px). Reports coarse vs refined error, sheet-type accuracy, failures, time.

Real data (no geometry labels): reports sheet type, inliers, offsets and writes overlay images.

Usage:
  python scripts/eval_registration.py --synthetic data/synthetic --split val --limit 120
  python scripts/eval_registration.py --images data/stress_test --out outputs/registration_debug
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.registration import Registrar, draw_registration  # noqa: E402


def centres(lay):
    pts = [[b[0] + b[2] / 2, b[1] + b[3] / 2] for q in lay["questions"].values() for b in q.values()]
    pts += [[b[0] + b[2] / 2, b[1] + b[3] / 2] for c in lay["student_number"]["boxes"] for b in c]
    return np.float32(pts)


def eval_synthetic(reg, root, split, limit, out):
    labels = pd.read_csv(root / "labels" / "labels.csv", dtype=str)
    ims = pd.read_csv(root / "labels" / "images.csv")
    ims = ims[ims.form_id.isin(labels[labels.split == split].form_id)] if split else ims
    if limit:
        ims = ims.groupby("kind").head(limit // 3 + 1)  # (newer pandas drops the key column in .apply)
    rows = []
    for _, r in ims.iterrows():
        img = cv2.imread(str(root / r.image))
        res = reg.register(img)
        row = {"image": r.image, "kind": r.kind, "true_sheet": r.template, "ok": res.ok, "sheet": res.sheet,
               "inliers": res.info.get("n_inliers", 0), "time_s": res.info.get("time_s")}
        if res.ok:
            Ht = np.array(json.loads(r.H_template_to_image))
            t = reg.templates[r.template].layout
            p = centres(t)
            true_in_warp = cv2.perspectiveTransform(cv2.perspectiveTransform(p[None], Ht), res.H)[0]
            if res.field is not None:  # undo the row-wise resampling: corrected = warped shifted by (dx,dy)(y)
                dx, dy = res.field
                q = true_in_warp.copy()
                for _ in range(3):  # fixed point: q + d(q.y) = true_in_warp
                    yi = np.clip(q[:, 1], 0, len(dy) - 1)
                    q = true_in_warp - np.stack([np.interp(yi, np.arange(len(dx)), dx), np.interp(yi, np.arange(len(dy)), dy)], 1)
                true_in_warp = q
            e_coarse = np.linalg.norm(true_in_warp - p, axis=1)
            if res.sheet == r.template:
                e_ref = np.linalg.norm(true_in_warp - centres(res.layout), axis=1)
            else:
                e_ref = np.full_like(e_coarse, np.nan)
            row.update(coarse_mean=e_coarse.mean(), coarse_max=e_coarse.max(),
                       refined_mean=np.nanmean(e_ref), refined_max=np.nanmax(e_ref))
        rows.append(row)
    df = pd.DataFrame(rows)
    df["sheet_correct"] = df.sheet == df.true_sheet
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "registration_synthetic.csv", index=False)
    print(f"\n=== synthetic ({split or 'all'}): {len(df)} images ===")
    agg = df.groupby("kind").agg(n=("ok", "size"), ok=("ok", "mean"), sheet_acc=("sheet_correct", "mean"),
                                 coarse_mean=("coarse_mean", "mean"), coarse_max=("coarse_max", "max"),
                                 refined_mean=("refined_mean", "mean"), refined_max=("refined_max", "max"),
                                 time_s=("time_s", "mean"))
    print(agg.round(3).to_string())
    print("(errors in template px; one bubble is ~43 x 20 px, so < 5 px is safe)")


def eval_images(reg, root, out, overlays="sample"):
    from tqdm import tqdm
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, f in enumerate(tqdm(files, desc="registering")):
        img = cv2.imread(str(f))
        if img is None:
            rows.append({"image": str(f.relative_to(root)), "ok": False, "sheet": None, "error": "unreadable"}); continue
        res = reg.register(img)
        rows.append({"image": str(f.relative_to(root)), "ok": res.ok, "sheet": res.sheet,
                     **{k: v for k, v in res.info.items() if not isinstance(v, dict)},
                     **{f"score_{k}": v for k, v in res.info.get("sheet_scores", {}).items()}})
        if res.warped is not None and (overlays == "all" or (overlays == "sample" and i % 10 == 0) or not res.ok):
            cv2.imwrite(str(out / (f.stem + "_reg.jpg")), draw_registration(res), [cv2.IMWRITE_JPEG_QUALITY, 80])
    df = pd.DataFrame(rows)
    df.to_csv(out / "registration_real.csv", index=False)
    print(f"\n=== {root}: {len(df)} images ===")
    print(f"registered: {df.ok.mean():.1%}   sheet counts: {df.sheet.value_counts(dropna=False).to_dict()}")
    print(f"timing-mark blobs counted (diagnostic): {df.sheet_marks.value_counts().to_dict() if 'sheet_marks' in df else '-'}")
    print(f"mean time {df.time_s.mean():.2f}s   failures: {df[~df.ok].image.tolist()}")
    df["student"] = df.image.str.split("/").str[0]
    tab = pd.crosstab(df.student, df.sheet.fillna("FAILED"))
    print("\nsheet type per student folder (a student should not be split across sheets):")
    print(tab[tab.get("s3231_0to9", 0) > 0].to_string() if "s3231_0to9" in tab else "no 0-9 sheets found")
    mixed = tab[(tab > 0).sum(1) > 1]
    print(f"students with images on more than one sheet / failures: {len(mixed)}")
    if len(mixed):
        print(mixed.to_string())
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", type=Path)
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--images", type=Path)
    ap.add_argument("--out", type=Path, default=Path("outputs/registration_debug"))
    ap.add_argument("--overlays", choices=["all", "sample", "none"], default="sample",
                    help="save overlay images: all, every 10th (+failures), or none (+failures)")
    args = ap.parse_args()
    reg = Registrar()
    if args.synthetic:
        eval_synthetic(reg, args.synthetic, args.split if args.split != "all" else None, args.limit, args.out)
    if args.images:
        eval_images(reg, args.images, args.out, args.overlays)


if __name__ == "__main__":
    main()
