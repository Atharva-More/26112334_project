"""
Normalise stress_test file names to the class-dataset pattern  pXX-fNN-{scan,photo,hard}[N].jpg
  p03-01-scan.jpg       -> p03-f01-scan.jpg
  p03-f01-hardphoto.jpg -> p03-f01-hard.jpg
  p04-f01-hard.jpeg     -> p04-f01-hard.jpg   (extension only; the data are already JPEG)
  p19-04-hard.jpg       -> p19-f04-hard.jpg   (renamed to ...-hard2.jpg if that name is taken)
Writes data/stress_test/images.csv (image, form_id, kind, template) listing every image.

Usage:  python scripts/normalize_stress_names.py --root data/stress_test [--dry-run]
"""
import argparse
import re
from pathlib import Path

import pandas as pd

PAT = re.compile(r"^(p\d+)-f?(\d+)-(scan|photo|hardphoto|hard)(\d*)$", re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/stress_test"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    rows = []
    for p in sorted(args.root.rglob("*")):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        m = PAT.match(p.stem)
        if not m:
            print("SKIP (unrecognised name):", p)
            continue
        pid, num, kind, extra = m.group(1).lower(), int(m.group(2)), m.group(3).lower(), m.group(4)
        kind = "hard" if kind.startswith("hard") else kind
        new = p.with_name(f"{pid}-f{num:02d}-{kind}{extra}.jpg")
        n = 2
        while new != p and new.exists():
            new = p.with_name(f"{pid}-f{num:02d}-{kind}{n}.jpg"); n += 1
        if new != p:
            print(f"{p.name:28s} -> {new.name}")
            if not args.dry_run:
                p.rename(new)
        rows.append({"image": str(new.relative_to(args.root)), "form_id": f"{pid}-f{num:02d}",
                     "kind": kind, "template": "s3231_0to9"})
    df = pd.DataFrame(rows).sort_values("image")
    if not args.dry_run:
        df.to_csv(args.root / "images.csv", index=False)
    print(f"\n{len(df)} images, {df.form_id.nunique()} forms")
    print(df.groupby("kind").size().to_string())


if __name__ == "__main__":
    main()
