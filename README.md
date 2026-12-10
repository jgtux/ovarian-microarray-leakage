# Ovarian microarray: how much of the accuracy is the pipeline?

One 49-array **ovarian cancer** table, one script, three minutes of CPU. All numbers
below are printed by `src/experiment.py` into `outputs/results.json`; none is copied
from a paper.

The question is the same one the EEG project in `~/eeg-dementia-leakage` asks: when a
small study reports "leave-one-out cross-validated accuracy", how much of that number
survives when the pipeline stops peeking at the test data?

## Data

`/home/splattedbrain/learning/ocw/6.092-january-iap-2005/static_resources/ad43c4aa99ce884aa190fc8b094fc41f_ovary_AD_public.txt`

| | |
|---|---|
| probe sets × samples | 7,129 × 49 |
| supervised task | 38 ovarian tumour vs 5 normal = **43 samples** |
| unused samples | 2 leukaemia lines (unsupervised check), 3 pooled mixes, 1 prostate stroma |
| replays | 4 `(dup)` arrays are re-hybridisations of another sample → 40 groups |
| probes kept | 6,479 (log2, variance > 0.1) |
| majority-class accuracy | 0.8837 |

Three things about this file that bite:

* Values are **Average Difference**, not log intensities, and 30 % of them are negative
  (min −10,867). `log2(max(x,1))` is applied first (`src/prep.py`), or the matrix is
  unusable.
* 5 normals for 38 tumours. **Balanced accuracy**, not accuracy, or the metric is
  dominated by the majority class (predicting "tumour" alone scores 0.88).
* 4 arrays are technical replays (`OVR1(dup)`, `MDAH2774(dup)`, `CAOV3(dup)`,
  `Pool1(dup)`, pairwise r ≈ 0.92). A random split can put a sample and its replay on
  opposite sides, so splits are also run grouped by sample.

## Results

Classifier everywhere: nearest centroid on standardised probes (what microarray papers
of 2002 actually used). Splits: leave-one-out.

**Real labels — the signal is strong enough that leakage is invisible in accuracy:**

| protocol | balanced acc | 95 % CI | errors | AUC |
|---|---|---|---|---|
| leaky (probes chosen on all 43) | 0.900 | [0.70, 1.00] | 1/43 | **1.000** |
| honest (probes chosen in-fold) | 0.900 | [0.70, 1.00] | 1/43 | 0.800 |
| honest, grouped by replay | 0.887 | [0.69, 1.00] | 2/43 | 0.800 |
| honest, nested CV (k inside fold) | 0.900 | [0.70, 1.00] | 1/43 | – |

k chosen inside 42 of 43 outer folds: 30 (once 100).

**Random labels — same pipeline, labels shuffled, so there is nothing to learn:**

| probes k | leaky, mean (max) | honest, mean (max) |
|---|---|---|
| 3 | 0.802 (0.900) | 0.466 (0.774) |
| 10 | **0.863** (0.987) | 0.477 (0.674) |
| 30 | 0.852 (**1.000**) | 0.502 (0.687) |
| 100 | 0.795 (0.974) | 0.495 (0.574) |

Ten shuffles per k. At k=30 one shuffle reached **balanced accuracy 1.000 on labels
that are pure noise**, while the honest pipeline never exceeded 0.687 on the same data.

* **Noise probes + random labels:** append 2,000 Gaussian pseudo-probes, keep k=10 —
  leaky **0.900**, honest **0.461**.
* **Permutation test** (honest pipeline, k=10, 200 label permutations): observed 0.900,
  null mean 0.551, 95th percentile 0.700, **p < 0.005** (0/200 permutations reached the
  observation). The real-label result is not a fluke of 5 normals.
* **Unsupervised check** (PCA on all 49 arrays, 2 components = 21.9 % variance): the two
  leukaemia lines sit **24.9** from the tumour centroid and **39.4** from the normal one —
  nearer ovarian tumours, which is what one expects from carcinoma cell lines sharing an
  epithelial programme, and it required no labels at all.

## What this means

On this dataset the leak does not change the accuracy, because 38 vs 5 is easy enough
that any reasonable probe set works. What it changes is the **AUC (1.000 vs 0.800) and
the honesty of the claim**: the same code that reports 0.900 on real data reports 0.863
on shuffled data and 0.900 on shuffled data diluted with 2,000 noise probes. A leaky
pipeline cannot distinguish signal from noise, so its accuracy on a real dataset carries
no information about whether the signal is real.

The practical rule, and the one worth carrying into any small-n omics study:

> probe selection, scaling, imputation, batch correction and feature engineering are
> part of the model and belong inside the cross-validation loop. If any of them saw the
> full matrix, the reported number is an upper bound of unknown tightness.

Applying it honestly costs about 15 lines (`select()` inside the fold) and, here, zero
accuracy.

## Run

```bash
uv venv --python 3.14 .venv && uv pip install -r requirements.txt
.venv/bin/python src/experiment.py          # ~3 min, 200 permutations + 40 shuffles
.venv/bin/python src/experiment.py --perms 20 --shuffles 3   # ~40 s smoke run
```

Writes `outputs/results.json` and `outputs/oof_predictions.csv` (per-sample scores for
both protocols, so any single sample's contribution can be inspected).

## Limitations

* 43 samples, 5 normals: every CI spans a quarter of the metric's range. The p-value is
  the load-bearing statistic, not the point estimate.
* Probe-level, not gene-level: no probe→gene mapping, no multiple-testing correction on
  the 6,479 F-tests, no shrinkage toward a pooled variance.
* Average Difference values are a 2001-era Affymetrix export; RMA/GCRMA normalisation
  would give different (likely slightly better) numbers.
* The unsupervised check is two samples. It is an illustration, not a test.

## Notebook

`notebooks/ovarian.ipynb` is the narrative version of the same experiments — data checks,
the two protocols side by side, random-label sweep, permutation histogram, PCA of all 49
arrays — with outputs stored, so it reads without being run. Execute it with:

```bash
uv pip install matplotlib jupyterlab        # already in requirements.txt
.venv/bin/jupyter lab notebooks/ovarian.ipynb
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/ovarian.ipynb
```

It runs in ~3 min (5 shuffles per k instead of 10, so shuffle means differ slightly from
the tables above; everything else matches `outputs/results.json`).

## Files

```
src/data.py        loader, label parsing, replay grouping
src/prep.py        log2-clip, variance filter, noise probes
src/experiment.py  all five experiments, writes outputs/
src/run_all.sh     smoke run, then the full run
notebooks/ovarian.ipynb   narrative version, executed
outputs/           results.json + oof_predictions.csv (committed, so the README is auditable)
```
