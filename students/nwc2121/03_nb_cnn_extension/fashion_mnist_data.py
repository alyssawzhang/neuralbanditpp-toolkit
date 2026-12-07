# load fashion-MNIST for the image bandit
#
# the bandit plays the 60k training images (reward 1 if the chosen class is right).
# the 10k test images are only used without labels, to get the mean and std for standardizing,
# so nothing learns from a stream image before the stream starts.

import numpy as np
import torch
from torchvision import datasets

DATA_DIR = "data"


def load_fashion_mnist(shuffle_seed=0):
    train = datasets.FashionMNIST(DATA_DIR, train=True, download=True)
    test = datasets.FashionMNIST(DATA_DIR, train=False, download=True)

    # images as floats in [0, 1] with a channel dimension: (N, 1, 28, 28)
    x = train.data.float().unsqueeze(1) / 255.0
    pool = test.data.float().unsqueeze(1) / 255.0
    y = train.targets.numpy()

    # standardize with the mean and std of the unlabeled pool
    mean, std = pool.mean(), pool.std()
    x = (x - mean) / std
    pool = (pool - mean) / std

    # shuffle the stream once with a fixed seed
    order = np.random.default_rng(shuffle_seed).permutation(len(y))
    return x[order], y[order], pool
