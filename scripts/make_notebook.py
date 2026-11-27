"""Generate evaluate.ipynb (kept as code so the notebook stays reproducible and diff-able)."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
C, M = nbf.v4.new_code_cell, nbf.v4.new_markdown_cell
cells = [
M("""# S3231 answer-sheet reader — evaluation

This notebook evaluates the **complete prediction pipeline** (exactly what `predict.py` runs) on a
**labelled development split** of the class dataset. It never uses held-back data.

**Pipeline:** image → registration (SIFT homography, sheet type from timing marks, timing-mark correction for
curved pages, block/row refinement, row-slip check) → per-bubble features → gradient-boosted bubble classifier
(empty / filled / sloppy) → per-question decision → JSON.

**Metrics** (computed per *image*; each form has up to three images: scan, photo, hard):

| metric | definition |
|---|---|
| student-number accuracy | predicted 8-digit string equals the label; if the label is invalid (empty or double-marked column) the correct output is `null` |
| per-question accuracy | prediction (`A`–`E` or `null`) equals the label (letter, or `null` for blank/invalid) over all 120 questions |
| exact-form accuracy | all 120 answers of the image are correct (also shown including the student number) |

Blank and invalid (ambiguous) responses are reported **separately** from incorrect predictions:
a *wrong letter* (a letter output that is not the label) is the costly error; a *missed answer*
(`null` where a letter was expected) is safer; blank/invalid questions are correct only when output as `null`."""),
C("""import json, sys, re
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
import evaluate as ev
from src.pipeline import OMRPipeline
from src.visualization import annotate

DATA   = ROOT / 'data' / 'AI-for-Vision-Dataset'   # development dataset (class data)
SPLIT  = 'val'      # tuning split. Use 'test' only once, for the final report numbers.
LIMIT  = 0          # 0 = all images of the split; e.g. 60 for a quick run
RERUN  = False      # False: reuse results written by `python evaluate.py --split <SPLIT>` if present
CACHE  = ROOT / 'outputs' / f'eval_{DATA.name}_{SPLIT}'
pd.set_option('display.width', 160)"""),
M("## 1. Development dataset and ground truth"),
C("""labels = pd.read_csv(DATA / 'labels' / 'labels.csv', dtype=str).set_index('form_id')
print('forms per split:', labels.split.value_counts().to_dict())
jobs = ev.list_jobs(DATA, labels, SPLIT, LIMIT)
print(f'{SPLIT}: {len(jobs)} images of {len({j[2] for j in jobs})} forms')
cats = pd.Series([ev.label_category(labels.loc[f, f'q{q}']) for f in {j[2] for j in jobs} for q in range(1, 121)])
print('question labels in this split:', cats.value_counts().to_dict())"""),
M("""Labels come from the answers each student was told to copy (generated before filling), checked against the images.
`-` = blank, a letter = the answer, `BD` / `?` = invalid (several bubbles, or a tick/cross/circle/faint mark).
Both blank and invalid must be output as `null`."""),
M("## 2. Run the pipeline (or load cached results)"),
C("""if not RERUN and (CACHE / 'questions.csv').exists():
    qtab = pd.read_csv(CACHE / 'questions.csv', dtype={'label': str, 'truth': str, 'pred': str, 'raw': str})
    itab = pd.read_csv(CACHE / 'images.csv', dtype={'sn_true': str, 'sn_pred': str})
    if LIMIT: keep = itab.image.head(LIMIT); qtab, itab = qtab[qtab.image.isin(keep)], itab[itab.image.isin(keep)]
    print('loaded cached results from', CACHE)
else:
    results = ev.run_pipeline(jobs, workers=4)
    qtab = ev.per_question_table(results, labels)
    itab = ev.per_image_table(results, labels, qtab)
print(len(itab), 'images evaluated')"""),
M("## 3. Headline metrics"),
C("""summary = ev.summarise(qtab, itab)
pd.Series(summary).to_frame('value')"""),
M("## 4. By image type and sheet type"),
C("""display(ev.by_group(qtab, itab, 'kind'))
display(ev.by_group(qtab, itab, 'sheet'))"""),
M("""## 5. Confusion matrix
Rows: label (`A`–`E`, blank, invalid). Columns: prediction (`A`–`E` or `null`).
Off-diagonal letters are wrong answers; letters in the blank/invalid rows are responses that should have been `null`."""),
C("""cm = ev.confusion(qtab)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, (mat, title) in zip(axes, [(cm, 'counts'), (cm.div(cm.sum(1), axis=0), 'row-normalised')]):
    im = ax.imshow(np.log1p(mat.values) if title == 'counts' else mat.values, cmap='Blues')
    ax.set_xticks(range(mat.shape[1]), mat.columns); ax.set_yticks(range(mat.shape[0]), mat.index)
    ax.set_xlabel('prediction'); ax.set_ylabel('label'); ax.set_title(title)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            ax.text(j, i, f'{v:.2f}' if title != 'counts' else int(v), ha='center', va='center', fontsize=8,
                    color='white' if (np.log1p(v) if title == 'counts' else v) > (np.log1p(mat.values).max() if title == 'counts' else 1) * 0.6 else 'black')
plt.tight_layout(); plt.show()
cm"""),
M("## 6. Blank / invalid vs incorrect"),
C("""pd.crosstab(qtab.category, qtab.outcome, margins=True)"""),
M("""## 7. Error analysis
Which kinds of invalid marks are hardest, and which images/forms concentrate the errors."""),
C("""def invalid_type(row):
    if row['category'] != 'invalid': return row['category']
    if row['label'] != '?': return 'multiple'
    m = re.search(r'q%s\\s*:\\s*([a-z ]+?)\\s+[A-E]' % row['q'], str(labels.loc[row['form_id'], 'sloppy']), re.I)
    return (m.group(1).strip().lower() if m else 'other')
qtab['type'] = qtab.apply(invalid_type, axis=1)
display(qtab.groupby('type').correct.agg(n='count', accuracy='mean').round(3))
worst = itab.sort_values('q_acc').head(10)[['image', 'kind', 'status', 'q_acc', 'n_wrong_letter', 'n_missed', 'sn_true', 'sn_pred']]
worst"""),
C("""fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
itab.time_s.plot.hist(bins=30, ax=ax[0], title='inference time per image (s)')
itab.q_acc.plot.hist(bins=30, ax=ax[1], title='per-image question accuracy')
plt.tight_layout(); plt.show()
print('status:', itab.status.value_counts().to_dict())"""),
M("""## 8. Representative successes and failures
Annotated with the ground truth used as the "answer key": green = correct, red = wrong letter (true answer outlined
in green), orange = output invalid/null, grey = blank, purple = row position not verified."""),
C("""pipe = OMRPipeline()
def show(image_rel, title):
    fid = itab.set_index('image').form_id[image_rel]
    truth = {str(q): ev.truth_answer(labels.loc[fid, f'q{q}']) for q in range(1, 121)}
    pred, diag = pipe.process(DATA / 'images' / image_rel)
    if diag.get('_reg') is None:
        print(image_rel, '->', diag['status']); return
    img = annotate(diag, pred, None, answer_key=truth)
    plt.figure(figsize=(9, 12)); plt.imshow(img[..., ::-1]); plt.axis('off'); plt.title(title); plt.show()

ok = itab[itab.status == 'ok']
show(ok.sort_values('q_acc', ascending=False).image.iloc[0], 'success: best image')
show(ok[ok.kind == 'hard'].sort_values('q_acc', ascending=False).image.iloc[0], 'success: hard photo')
show(ok.sort_values('q_acc').image.iloc[0], 'failure: worst registered image')"""),
M("""## 9. Discussion (to be completed)
* **Principal sources of error:** …
* **Blank vs invalid vs wrong:** …
* **Robustness (scan / photo / hard, 0–8 vs 0–9 sheet):** …
* **Limitations of the evaluation data:** class forms only, synthetic marks for some conditions, label inconsistencies found (e.g. circled marks labelled as letters), the real 0–9 sheet appears for only a few students, no digit 9 in class student numbers …"""),
]
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[1] / "evaluate.ipynb"
nbf.write(nb, out)
print("wrote", out)
