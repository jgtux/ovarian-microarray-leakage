"""Load the Welsh ovarian cancer microarray table and parse sample labels.

Source: MIT OCW 6.092 (January 2005) course resources, file `ovary_AD_public.txt`
— an Affymetrix "Average Difference" matrix: 7,130 probe sets x 49 samples, one
row per probe set, two text columns (probe id, description), then one column
per sample.

Sample names carry the biology:
  CtrlMix           normal ovary, mixed tissue          -> normal
  StromaMix         normal ovarian stroma               -> normal
  OVR<n>, HUOVR, SKOV8, MDAH2774, CAOV3                 -> ovarian_tumour
  MOLT-4, HL-60     leukaemia cell lines                -> leukaemia
  Pool1/2(...)      pooled multi-tissue references      -> pool
  PRSC              prostate stromal cells (not ovary)  -> excluded
  "<x>(dup)"        re-hybridisation of sample <x>      -> same base sample

The `(dup)` suffix matters: those arrays are technical replays of another array
(pairwise r ~ 0.92-0.93 on log2 scale). A random train/test split can put a
sample and its replay on opposite sides, so the supervised task is also run with
splits grouped by base sample. See README.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(
    "/home/splattedbrain/learning/ocw/6.092-january-iap-2005/static_resources/"
    "ad43c4aa99ce884aa190fc8b094fc41f_ovary_AD_public.txt"
)

# Explicit name -> label table, so every sample's assignment is auditable.
LABELS = {
    "CtrlMix": "normal",
    "StromaMix": "normal",
    "MOLT-4": "leukaemia",
    "HL-60": "leukaemia",
    "PRSC": "excluded",
    "Pool1": "pool",
    "Pool2": "pool",
}
TUMOUR = re.compile(r"^(OVR\d+.*|HUOVR|SKOV8|MDAH2774|CAOV3)$")


def base_name(name: str) -> str:
    """Strip the re-hybridisation marker: 'MDAH2774(dup)' -> 'MDAH2774'."""
    return name.replace("(dup)", "")


def normalise(name: str) -> str:
    """Drop header decorations: 'Pool1(6tissues)' -> 'Pool1', 'OVR1(dup)' -> 'OVR1'."""
    return re.sub(r"\(.*\)$", "", name.replace("(dup)", ""))


def parse_samples(columns: list[str]) -> pd.DataFrame:
    """Map sample column headers ('091201 OVR1') to label / base sample / group.

    `group` is the unit that must not be split across a train/test boundary: a
    sample and its `(dup)` re-hybridisation share one group. Distinct samples that
    merely share a name prefix (four separate `CtrlMix` biopsies) stay separate —
    they are not replays of one array, so only the replay target is grouped.
    """
    names = [c.split(" ", 1)[-1].strip() for c in columns]
    replay_targets = {base_name(n) for n in names if "(dup)" in n}
    rows = {}
    for col in columns:
        name = col.split(" ", 1)[-1].strip()
        key = normalise(name)
        if key in LABELS:
            label = LABELS[key]
        elif TUMOUR.match(key):
            label = "ovarian_tumour"
        else:
            raise ValueError(f"unlabelled sample {col!r} — add it to LABELS or exclude it")
        base = base_name(name)
        group = base if ("(dup)" in name or base in replay_targets) else col
        rows[col] = {"label": label, "base": base, "group": group, "replay": "(dup)" in name}
    meta = pd.DataFrame.from_dict(rows, orient="index")
    meta.index.name = "sample"
    return meta


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (expression matrix samples x probes, sample metadata)."""
    df = pd.read_csv(RAW, sep="\t")
    probe = df["Probe Set Name"].astype(str)
    samples = [c for c in df.columns if c not in ("Probe Set Name", "desc")]
    X = df[samples].T.astype(float)
    X.index.name = "sample"
    X.columns = probe
    meta = parse_samples(samples)
    meta["n_negative"] = (X < 0).sum(axis=1)
    return X, meta


def binary_task(classes: tuple[str, str] = ("normal", "ovarian_tumour")):
    """(X, y, groups, meta) for the two-class task, replays kept and grouped."""
    X, meta = load_raw()
    keep = meta["label"].isin(classes)
    X, meta = X.loc[keep], meta.loc[keep]
    y = (meta["label"] == classes[1]).astype(int).to_numpy()
    groups = meta["group"].to_numpy()
    return X, y, groups, meta
