"""Shared settings and helpers."""

import random
import subprocess

import numpy as np
import pandas as pd
import torch

LABELS = ["delivery", "quality", "wrong_item", "price", "positive"]
TEST_FILE = "data/test/test.csv"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA and MPS


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_reviews(path):
    """Return the table and its labels as class numbers."""
    df = pd.read_csv(path)
    return df, torch.tensor([LABELS.index(label) for label in df["label"]])


def class_weights(targets):
    """Rare classes get a larger weight: total / (number of classes * class count)."""
    counts = torch.bincount(targets, minlength=len(LABELS))
    return len(targets) / (len(LABELS) * counts.float())


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def check_test_is_pushed():
    """The test set must be on GitHub, unchanged, before any model is trained."""
    commit = git("log", "-1", "--format=%H", "--", TEST_FILE)
    if not commit or not git("branch", "-r", "--contains", commit):
        raise SystemExit(f"Stop: push {TEST_FILE} to GitHub before training.")
    if git("status", "--porcelain", "--", TEST_FILE):
        raise SystemExit(f"Stop: {TEST_FILE} was changed after it was pushed.")
