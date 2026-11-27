"""
Build the per-bubble feature table used to train/tune the bubble classifier.

For every image of the chosen splits: register -> extract_features -> attach per-bubble targets
from the label codes (empty / filled / sloppy). Results are cached per dataset+split, so this runs once.

  python scripts/build_bubble_dataset.py --root data/AI-for-Vision-Dataset --splits train,val
  python scripts/build_bubble_dataset.py --root data/synthetic --splits train,val
  python scripts/build_bubble_dataset.py --root data/stress_test --labels data/AI-for-Vision-Dataset/labels/labels.csv \
        --splits train --only-use extra_train          # the p03 real 0-9 photos

Output: outputs/bubbles/<dataset>_<split>.csv.gz  (one row per bubble; ~680 rows per image)
"""
import argparse
import multiprocessing as mp
import os
import re
import sys
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.mcq_detection import bubble_targets, extract_features, sn_targets  # noqa: E402

NAME = re.compile(r"^(p\d+|s\d+)-f?(\d+)-([a-z]+)", re.I)
_W = {}


def _init():
    cv2.setNumThreads(1)
    from src.registration import Registrar
    _W["reg"] = Registrar()


def _work(job):
    path, rel, fid, kind, lab = job
    img = cv2.imread(path)
    if img is None:
        return None, {"image": rel, "status": "unreadable"}
    res = _W["reg"].register(img)
    if not res.ok:
        return None, {"image": rel, "status": "not_registered"}
    df = extract_features(res.warped, res.layout)
    t = bubble_targets(lab)
    ts = sn_targets(lab, len(res.layout["student_number"]["digits"]))
    tgt = [t.get((q, o)) if k == "mcq" else ts.get((q, o)) for k, q, o in zip(df.kind, df.q, df.opt)]
    df["target"] = tgt
    df["image"], df["form_id"], df["img_kind"], df["sheet"] = rel, fid, kind, res.sheet
    df["label_code"] = [str(lab[f"q{q}"]) if k == "mcq" else str(lab["student_number"]) for k, q in zip(df.kind, df.q)]
    return df, {"image": rel, "status": "ok", "unreliable_q": int((~df[df.kind == "mcq"].reliable).sum() / 5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--only-use", default="", help="stress_test: keep images.csv rows with this 'use' value")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", type=Path, default=Path("outputs/bubbles"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    labels = pd.read_csv(args.labels or args.root / "labels" / "labels.csv", dtype=str).set_index("form_id")
    img_root = args.root / "images" if (args.root / "images").exists() else args.root
    files = sorted(p for p in img_root.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and "clean" not in p.stem)
    if args.only_use:
        use = pd.read_csv(args.root / "images.csv")
        keep = set(use[use["use"] == args.only_use].image)
        files = [f for f in files if str(f.relative_to(img_root)) in keep]
    args.out.mkdir(parents=True, exist_ok=True)
    name = args.root.name

    for split in args.splits.split(","):
        jobs = []
        for f in files:
            m = NAME.match(f.name)
            if not m:
                continue
            fid = f"{m.group(1).lower()}-f{int(m.group(2)):02d}"
            if fid not in labels.index or labels.loc[fid, "split"] != split:
                continue
            kind = "hard" if m.group(3).lower().startswith("hard") else m.group(3).lower()
            jobs.append((str(f), str(f.relative_to(img_root)), fid, kind, labels.loc[fid]))
        if args.limit:
            jobs = jobs[: args.limit]
        if not jobs:
            print(f"[{split}] no images"); continue
        out_file = args.out / f"{name}_{split}.csv.gz"
        print(f"[{split}] {len(jobs)} images -> {out_file}  ({args.workers} workers)")
        parts, log = [], []
        with mp.get_context("spawn").Pool(args.workers, initializer=_init) as pool:
            for df, info in tqdm(pool.imap(_work, jobs, chunksize=2), total=len(jobs)):
                log.append(info)
                if df is not None:
                    df["split"] = split
                    parts.append(df)
        if parts:
            pd.concat(parts).to_csv(out_file, index=False, compression="gzip")
        lg = pd.DataFrame(log)
        lg.to_csv(args.out / f"{name}_{split}_log.csv", index=False)
        print(lg.status.value_counts().to_string())


if __name__ == "__main__":
    main()
