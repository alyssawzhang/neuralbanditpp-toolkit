# load the forest cover type dataset and turn it into the 94 binary features from the paper
#
# the paper says: each continuous column is split into 5 equal-frequency bins,
# and each categorical column is one-hot encoded. that gives
#   10 continuous columns x 5 bins  = 50
#   4 wilderness area columns        =  4
#   40 soil type columns             = 40
#   total                            = 94 binary features, 7 classes (= 7 actions)

import numpy as np
from sklearn.datasets import fetch_covtype

DATA_DIR = "data"


def make_binary_features(raw):
    # raw has 54 columns: 10 continuous, then 4 wilderness + 40 soil (already 0/1)
    n = raw.shape[0]
    X = np.zeros((n, 94), dtype=np.uint8)

    for j in range(10):
        # cut points at the 20/40/60/80 percent quantiles give 5 bins of roughly equal size
        edges = np.quantile(raw[:, j], [0.2, 0.4, 0.6, 0.8])
        bin_index = np.searchsorted(edges, raw[:, j], side="right")  # 0..4
        X[np.arange(n), j * 5 + bin_index] = 1

    X[:, 50:] = raw[:, 10:]
    return X


def load_forest_cover(shuffle_seed=0):
    # returns the indices of the active (=1) features for each row, and the labels 0..6
    data = fetch_covtype(data_home=DATA_DIR)
    X = make_binary_features(data.data)
    y = data.target - 1  # classes 1..7 become actions 0..6

    # the paper shuffles the dataset once, so we do the same with a fixed seed
    order = np.random.default_rng(shuffle_seed).permutation(len(y))
    X = X[order]
    y = y[order]

    assert X.shape[1] == 94
    # every row has exactly 12 ones: one bin for each of the 10 continuous columns,
    # one wilderness area and one soil type
    assert (X.sum(axis=1) == 12).all()

    # storing only the 12 active indices makes every network update much faster
    active = np.nonzero(X)[1].reshape(-1, 12)
    return active, y
