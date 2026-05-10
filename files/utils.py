"""
utils.py
--------
Shared helpers for the MLOps Assignment 2 project.

Contains:
  - GENRE_URL_DICT: mapping of book genre to UCSD Goodreads dataset URL
  - MyDataset: a torch.utils.data.Dataset wrapper around tokenizer encodings
  - build_label_maps: build label2id / id2label dictionaries
  - compute_metrics: accuracy + weighted F1 used by the HuggingFace Trainer
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score


# ---------------------------------------------------------------------------
# Dataset URLs (UCSD Goodreads, by-genre review files)
# Source: https://mengtingwan.github.io/data/goodreads.html#datasets
# ---------------------------------------------------------------------------
GENRE_URL_DICT: Dict[str, str] = {
    "poetry":                 "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre/goodreads_reviews_poetry.json.gz",
    "children":               "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre/goodreads_reviews_children.json.gz",
    "comics_graphic":         "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre/goodreads_reviews_comics_graphic.json.gz",
    "fantasy_paranormal":     "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre/goodreads_reviews_fantasy_paranormal.json.gz",
    "history_biography":      "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre/goodreads_reviews_history_biography.json.gz",
    "mystery_thriller_crime": "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre/goodreads_reviews_mystery_thriller_crime.json.gz",
    "romance":                "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre/goodreads_reviews_romance.json.gz",
    "young_adult":            "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre/goodreads_reviews_young_adult.json.gz",
}


# ---------------------------------------------------------------------------
# Custom Torch Dataset
# ---------------------------------------------------------------------------
class MyDataset(torch.utils.data.Dataset):
    """Wraps tokenizer encodings + integer labels into a Torch dataset."""

    def __init__(self, encodings, labels: List[int]):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx: int):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self) -> int:
        return len(self.labels)


# ---------------------------------------------------------------------------
# Label maps
# ---------------------------------------------------------------------------
def build_label_maps(labels: List[str]) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Build deterministic label2id / id2label dictionaries from a label list."""
    unique_labels = sorted(set(labels))  # sorted for reproducibility
    label2id = {label: idx for idx, label in enumerate(unique_labels)}
    id2label = {idx: label for label, idx in label2id.items()}
    return label2id, id2label


# ---------------------------------------------------------------------------
# Metrics for HuggingFace Trainer
# ---------------------------------------------------------------------------
def compute_metrics(pred):
    """Return accuracy and weighted F1 from a Trainer prediction object."""
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="weighted"),
    }
