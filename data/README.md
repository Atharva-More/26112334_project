# Data

```
data/
├── README.md                  this file
├── AI-for-Vision-Dataset/     class dataset v1.0 (download from Drive, not in git)
├── stress_test/               3 real sheets on the 0-9 student-number layout (p03, p04, p19)
├── templates/                 clean form templates + bubble/field layout maps (generated)
├── synthetic/                 synthetic labelled forms (generated)
└── fonts/                     optional handwriting .ttf/.otf for the synthetic generator
```

## The 0-8 vs 0-9 student-number problem

The blank form in the project spec (Figure 1) has student-number digit rows **0-8 only**, and the
class dataset was printed and filled from it. The real UCD S3231 exam sheet has rows **0-9**, and the
held-back evaluation set consists of real scanned sheets. Three students (p03, p04, p19) filled the real
0-9 sheet: 30 forms x {scan, photo, hard} = 90 images in `stress_test/`.

Measured on the p19 scans (timing marks fitted to the template, residual < 10 px), the real sheet is
the spec sheet with three differences: (1) **ten** digit rows fitted into the **same vertical span** as the
spec's nine (row pitch 42 px instead of 47 px at 300 dpi), one timing mark per row; (2) no grey field
boxes, handwriting is written freely under the labels; (3) no pale-pink row/column shading. The MCQ grid,
title, labels, banner, written-digit boxes and all other timing marks are in the same place. On real
scans the paper is tinted and the pink ink faded, so colour thresholds are unreliable (use luminance).

Consequences:

* No class form contains the digit 9 or the 10-row layout, so a system developed only on the class
  data cannot be evaluated on the case that matters most.
* The class labels themselves are correct (every digit written is 0-8), so they are **kept unchanged**.

Fix: (1) build both template variants, (2) generate synthetic labelled forms, mostly on the 0-9
variant and with digit 9 over-represented, (3) the pipeline detects which layout a sheet uses from the
number of right-edge timing marks in the student-number block (9 vs 10) and reads the matching layout.

## Templates (`scripts/build_template.py`)

```
python scripts/build_template.py --pdf path/to/v1.pdf --out data/templates
```

Renders Figure 1 from the spec PDF (vector, so perfectly clean) at ~A4 300 dpi and measures every
element from the image: 43/42 timing marks, 8x10 / 8x9 student-number bubbles, 120x5 MCQ bubbles,
4 handwriting fields and the 8 written-digit boxes. Writes per variant:

| file | content |
|---|---|
| `s3231_0to8.png/.json` | sheet exactly as in the spec |
| `s3231_0to9.png/.json` | the real sheet: 10 digit rows in the same span, 10 SN timing marks, no field boxes or shading (calibrated on `stress_test/p19`) |
| `*_layout_debug.jpg` | all detected boxes drawn on the template, for checking |

Layout JSON: `student_number.boxes[col][digit] = [x,y,w,h]`, `questions["1".."120"]["A".."E"] = [x,y,w,h]`,
`fields.{name,module_code,seat_number,date,student_number_written}`, `timing_marks`, `size = [W,H]`.

## Synthetic forms (`scripts/make_synthetic.py`)

```
python scripts/make_synthetic.py --out data/synthetic --students 60 --forms-per-student 10   # 600 forms, 1,800 images
```

* Same label protocol and file layout as the class dataset (`labels/labels.csv`, `labels/images.csv`,
  `labels/json/<form_id>.json`), so all loaders and `evaluate.py` work on both. Form ids are
  `s001-f01`, ... (`source = synthetic`), images `images/s001/s001-f01-{scan,photo,hard}.jpg`.
* Answers per question: single mark, blank `-`, multiple `BD` (invalid), tick/cross/circle `?`, faint `?`,
  erased-and-changed (`changed` column, final letter is the label). Unlike the class data, `n_answered`
  spans 10-120 so questions 61-120 are well covered.
* Student number: 80 % of forms on the 0-9 sheet, digit 9 forced into most of them; 1 % empty columns
  (`-`) and 1 % double-marked columns (`?`).
* Marks: pencil (grainy grey) or pen (blue/black), `fill` (coloured-in) or `line` (thick horizontal line)
  style, positional jitter; occasional stray marks; handwriting in all text fields.
* Capture: `scan` (near-straight, mild blur/JPEG, 35 % greyscale), `photo` (perspective, background,
  lighting gradient, shadow), `hard` (strong tilt, 90/180/270 rotation, hard shadow, dim, motion blur,
  busy background, low resolution and heavy JPEG).
* `images.csv` stores `H_template_to_image`, the exact 3x3 homography from template pixels to image
  pixels, which gives ground truth for evaluating registration.
* Split by synthetic writer (`--val-frac 0.2`); deterministic given `--seed`, also in parallel.

## Stress test (`scripts/normalize_stress_names.py`)

```
python scripts/normalize_stress_names.py --root data/stress_test
```
Renames the inconsistent uploads (`p03-01-scan`, `-hardphoto`, `.jpeg`, `p19-04-hard`) to the
`pXX-fNN-{scan,photo,hard}.jpg` pattern and writes `stress_test/images.csv`. The stress-test zips contain
**no labels**; they must be annotated (or matched to existing label rows) before they can be scored.
The p19 scans were used only to measure the printed layout of the 0-9 sheet (no marks or labels), so they
remain usable as test data for recognition.

## How the data are used (no leakage)

| data | train | val (tuning) | test (reported once) |
|---|---|---|---|
| class dataset | `split == train` | `split == val` | `split == test` |
| synthetic | `split == train` | `split == val` | never: synthetic is not a substitute for real test data |
| stress_test (real 0-9) | never | never | reported separately as the real 0-9 check |
