"""
Catch *silent* registration errors using labels (QA tool, not the recogniser).

For every registered image: at the registered bubble positions, is the labelled answer the darkest of
the five bubbles? (only questions with a single A-E label; same for each student-number column).
A correct registration gives high agreement; a grid shifted by a row collapses it. Images below
--threshold are listed with an overlay so they can be inspected.

Use only TRAIN/VAL labels here (default) - never tune anything on the test split.

  python scripts/qa_registration_labels.py --root data/AI-for-Vision-Dataset --splits train,val
  python scripts/qa_registration_labels.py --root data/synthetic --splits val
  python scripts/qa_registration_labels.py --root data/stress_test --labels data/AI-for-Vision-Dataset/labels/labels.csv --splits train
"""
import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.registration import Registrar, draw_registration, normalise_illumination, to_gray  # noqa: E402

NAME = re.compile(r"^(p\d+|s\d+)-f?(\d+)-", re.I)


def darkness(g, box, mx=6, my=4):
    x, y, w, h = box
    return 255.0 - g[y + my : y + h - my, x + mx : x + w - mx].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="folder containing images/ (or image subfolders)")
    ap.add_argument("--labels", type=Path, help="labels.csv (default: <root>/labels/labels.csv)")
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--limit", type=int, default=0, help="max images (0 = all)")
    ap.add_argument("--students", default="", help="only these students, e.g. p18,p37")
    ap.add_argument("--out", type=Path, default=Path("outputs/registration_qa"))
    args = ap.parse_args()

    labels = pd.read_csv(args.labels or args.root / "labels" / "labels.csv", dtype=str)
    labels = labels[labels.split.isin(args.splits.split(","))].set_index("form_id")
    img_root = args.root / "images" if (args.root / "images").exists() else args.root
    files = sorted(p for p in img_root.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and "clean" not in p.stem)
    files = [f for f in files if (m := NAME.match(f.name)) and f"{m.group(1).lower()}-f{int(m.group(2)):02d}" in labels.index]
    if args.students:
        keep = {x.strip().lower() for x in args.students.split(",")}
        files = [f for f in files if NAME.match(f.name).group(1).lower() in keep]
    if args.limit:
        files = files[: args.limit]
    print(f"{len(files)} images from splits {args.splits}")
    args.out.mkdir(parents=True, exist_ok=True)

    reg = Registrar()
    rows = []
    for f in tqdm(files, desc="QA"):
        m = NAME.match(f.name)
        fid = f"{m.group(1).lower()}-f{int(m.group(2)):02d}"
        lab = labels.loc[fid]
        img = cv2.imread(str(f))
        res = reg.register(img) if img is not None else None
        if res is None or not res.ok:
            rows.append({"image": str(f.relative_to(img_root)), "registered": False}); continue
        g = normalise_illumination(to_gray(res.warped))
        n = ok = 0
        for q in range(1, 121):
            a = lab[f"q{q}"]
            if a not in list("ABCDE"):
                continue
            d = {o: darkness(g, b) for o, b in res.layout["questions"][str(q)].items()}
            ok += max(d, key=d.get) == a
            n += 1
        sn_n = sn_ok = 0
        for c, ch in enumerate(str(lab["student_number"])):
            if ch.isdigit():
                d = [darkness(g, b) for b in res.layout["student_number"]["boxes"][c]]
                sn_ok += int(np.argmax(d)) == int(ch)
                sn_n += 1
        r = {"image": str(f.relative_to(img_root)), "registered": True, "sheet": res.sheet,
             "mcq_agree": ok / n if n else np.nan,  # nan: no single A-E answer to check (e.g. all '?')
             "sn_agree": sn_ok / sn_n if sn_n else np.nan, "n_answers": n}
        rows.append(r)
        if (r["mcq_agree"] < args.threshold) or (r["sn_agree"] < args.threshold):  # nan compares False
            cv2.imwrite(str(args.out / (f.stem + "_SUSPECT.jpg")), draw_registration(res), [cv2.IMWRITE_JPEG_QUALITY, 80])
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "qa.csv", index=False)
    reg_ = df[df.registered]
    print(f"\nregistered {len(reg_)}/{len(df)}   mean agreement: MCQ {reg_.mcq_agree.mean():.3f}   SN {reg_.sn_agree.mean():.3f}"
          f"   (images with nothing to check: {reg_.mcq_agree.isna().sum()})")
    # digit-level SN agreement is the fairer number: one wrong digit should not count as a wrong image
    print(f"images with every SN digit agreeing: {(reg_.sn_agree == 1).mean():.3f}")
    sus = reg_[(reg_.mcq_agree < args.threshold) | (reg_.sn_agree < args.threshold)]
    print(f"suspect (agreement < {args.threshold}): {len(sus)}")
    if len(sus):
        print(sus.sort_values("mcq_agree").head(20).to_string(index=False))
        print(f"overlays: {args.out}/*_SUSPECT.jpg")
    print(f"not registered: {df[~df.registered].image.tolist()}")


if __name__ == "__main__":
    main()
