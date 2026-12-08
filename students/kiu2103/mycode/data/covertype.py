"""
data/covertype.py - Load the Forest Cover Type dataset and turn it into the
94 binary context features used in the paper.

Paper, Section 5:
  581,012 rows, shuffled.
  Each of the 10 continuous columns is cut into 5 equal-frequency bins and
    one-hot encoded  -> 10 x 5 = 50 binary features.
  The categorical columns are already one-hot in the raw file:
        4 wilderness area columns + 40 soil type columns = 44 features.
  50 + 44 = 94 binary features.  The 7 cover-type classes are the 7 actions.
  Paper does not stdize the features, it bins them. No train/ test split because bandit learns online from a single stream. 

Because every row has exactly one on bin per continuous column (10), exactly
one wilderness area (1) and exactly one soil type (1), every context has
exactly 12 features equal to 1. Instead of storing a 94 long vector of mostly zeros, store the 12 positions that are 1.
The models then only touch the weights for those 12 inputs(mathematically identical to multiplying by the full vector,
much faster). 

"""

import os
import numpy as np
import pandas as pd

N_CONTINUOUS = 10 # Elevation, Aspect, Slope, etc 
N_BINS = 5 # equal-frequency bins per continuous column
N_FEATURES = N_CONTINUOUS * N_BINS + 4 + 40 # = 94
N_ACTIVE = N_CONTINUOUS + 1 + 1 # = 12 ones per row
N_ACTIONS = 7

# UCI's documented order of the 10 measurement columns
MEASUREMENTS = ["Elevation", "Aspect", "Slope", "Horizontal_Distance_To_Hydrology",
                "Vertical_Distance_To_Hydrology", "Horizontal_Distance_To_Roadways",
                "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
                "Horizontal_Distance_To_Fire_Points"]


def _load_raw(path=None):
    """Returns the raw table, (raw_features [n x 54] in UCI's standard column order, labels [n] in 1..7)."""
    if path is None:
        try:
            from ucimlrepo import fetch_ucirepo
        except ImportError:
            raise SystemExit("Install ucimlrepo (pip install ucimlrepo), "
                             "or pass --data <path to covtype.data.gz>")
        uci = fetch_ucirepo(id=31) # UCI's id for Covertype
        return _standard_order(uci.data.features, uci.data.targets.iloc[:, 0])
    first = pd.read_csv(path, header=None, nrows=1).iloc[0, 0]
    if str(first).lstrip("-").isdigit(): # raw UCI file: no header
        arr = pd.read_csv(path, header=None).values # already in standard order
        return arr[:, :54], arr[:, 54]
    df = pd.read_csv(path) # CSV with column names
    return _standard_order(df.iloc[:, :54], df.iloc[:, 54])


def _standard_order(features, labels):
    """Put named columns in UCI's standard order: 10 measurements, then
    Wilderness_Area 1 through 4, then Soil_Type 1 through 40 (sorted by their number)."""
    cols = list(features.columns)
    number = lambda c: int("".join(ch for ch in c if ch.isdigit()) or 0)
    wild = sorted([c for c in cols if "wilderness" in c.lower()], key=number)
    soil = sorted([c for c in cols if "soil" in c.lower()], key=number)
    measures = [c for c in cols if c not in wild and c not in soil]
    by_name = {c.lower(): c for c in measures}
    if all(m.lower() in by_name for m in MEASUREMENTS): # known names -> UCI order
        measures = [by_name[m.lower()] for m in MEASUREMENTS]
    assert (len(measures), len(wild), len(soil)) == (10, 4, 40), \
        f"unexpected columns: {len(measures)} measurements, {len(wild)} wilderness, {len(soil)} soil"
    labels = np.asarray(labels).astype(int)
    assert set(np.unique(labels)) <= set(range(1, 8)), "labels should be cover types 1..7"
    return features[measures + wild + soil].to_numpy(), labels


def binarize(raw):
    """Convert the 54 raw columns into the 12 active-feature indices per row.
    Each entry is a column number in 0..93 of the (conceptual) 94-dimensional binary context,
    Ie only stores the positions of the yes features. 
    """
    n = raw.shape[0]
    idx = np.empty((n, N_ACTIVE), dtype=np.int16)

    # continuous columns -> 5 equal-frequency bins each 
    for j in range(N_CONTINUOUS):
        col = pd.Series(raw[:, j])
        # rank(method="first") breaks ties so that each bin really gets 20%
        # of the rows, even for columns with many repeated values.
        bins = pd.qcut(col.rank(method="first"), N_BINS, labels=False).values
        idx[:, j] = j * N_BINS + bins # feature number 0..49

    # wilderness area (raw cols 10..13) -> features 50..53
    wild = raw[:, 10:14].argmax(axis=1)
    idx[:, 10] = 50 + wild

    # soil type (raw cols 14..53) -> features 54..93 
    soil = raw[:, 14:54].argmax(axis=1)
    idx[:, 11] = 54 + soil
    return idx


def load_covertype(path=None, cache="data/covtype_binary.npz", seed=0):
    """Load, binarize, shuffle.  Result is cached to disk so it is fast later.
    Returns
    -------
    X_idx : (n, 12) int16   positions of the 1s in each 94-dim context
    y     : (n,)    int8    correct class, 0..6 (answers/actions)
    """
    if cache and os.path.exists(cache):
        d = np.load(cache)
        return d["X_idx"], d["y"]
    raw, labels = _load_raw(path)
    X_idx = binarize(raw)
    y = (labels - 1).astype(np.int8) # 1..7  ->  0..6
    perm = np.random.default_rng(seed).permutation(len(y)) # shuffled
    X_idx, y = X_idx[perm], y[perm]
    if cache:
        np.savez_compressed(cache, X_idx=X_idx, y=y)
    return X_idx, y


def make_synthetic(n=200_000, seed=0):
    """A fake dataset with the same shape as the real one (12 active features
    out of 94, 7 classes).  Only for checking that the code runs; the numbers
    it produces mean nothing about the paper."""
    rng = np.random.default_rng(seed)
    X_idx = np.empty((n, N_ACTIVE), dtype=np.int16)
    for j in range(N_CONTINUOUS):
        X_idx[:, j] = j * N_BINS + rng.integers(0, N_BINS, n)
    X_idx[:, 10] = 50 + rng.integers(0, 4, n)
    X_idx[:, 11] = 54 + rng.integers(0, 40, n)
    # label = a nonlinear function of a few features, plus 10% noise
    score = (X_idx[:, 0] % 5) + 2 * (X_idx[:, 1] % 5 > 2) * (X_idx[:, 2] % 5) + (X_idx[:, 10] - 50)
    y = (score % N_ACTIONS).astype(np.int8)
    noise = rng.random(n) < 0.1
    y[noise] = rng.integers(0, N_ACTIONS, noise.sum())
    return X_idx, y
