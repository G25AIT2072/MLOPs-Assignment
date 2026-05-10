"""
data.py
-------
Data loading + preparation for the Goodreads genre classification task.

Responsibilities:
  - Download UCSD Goodreads reviews per genre (streamed via HTTP + gzip)
  - Sample a fixed number of reviews per genre
  - Train/test split per genre (so all classes are represented in both splits)
  - Tokenize with the HuggingFace tokenizer
  - Wrap in `MyDataset` for use with the HuggingFace Trainer

Run standalone:
    python data.py --reviews-per-genre 1000 --train-per-genre 800
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import random
from pathlib import Path
from typing import Dict, List, Tuple

import requests
from transformers import DistilBertTokenizerFast

from utils import GENRE_URL_DICT, MyDataset, build_label_maps


# ---------------------------------------------------------------------------
# Download and sample
# ---------------------------------------------------------------------------
def load_reviews(url: str, head: int = 10000, sample_size: int = 2000) -> List[str]:
    """Stream the gzipped review file at `url`, take the first `head` reviews,
    then return a random subsample of size `sample_size`."""
    reviews: List[str] = []
    response = requests.get(url, stream=True, timeout=120)
    with gzip.open(response.raw, "rt", encoding="utf-8") as file:
        for count, line in enumerate(file, start=1):
            d = json.loads(line)
            reviews.append(d["review_text"])
            if head is not None and count >= head:
                break
    return random.sample(reviews, min(sample_size, len(reviews)))


def load_all_genres(
    head: int = 10000,
    sample_size: int = 2000,
    cache_path: str | None = "genre_reviews_dict.pickle",
) -> Dict[str, List[str]]:
    """Load reviews for all genres. Cached to a pickle file to save bandwidth on reruns."""
    if cache_path and Path(cache_path).exists():
        print(f"[data] Loading cached reviews from {cache_path}")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    genre_reviews_dict: Dict[str, List[str]] = {}
    for genre, url in GENRE_URL_DICT.items():
        print(f"[data] Loading reviews for genre: {genre}")
        genre_reviews_dict[genre] = load_reviews(url, head=head, sample_size=sample_size)

    if cache_path:
        with open(cache_path, "wb") as f:
            pickle.dump(genre_reviews_dict, f)
        print(f"[data] Cached reviews to {cache_path}")
    return genre_reviews_dict


# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------
def make_train_test_split(
    genre_reviews_dict: Dict[str, List[str]],
    reviews_per_genre: int = 1000,
    train_per_genre: int = 800,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str], List[str]]:
    """Per-genre split: `train_per_genre` train, the rest test, out of `reviews_per_genre`."""
    rng = random.Random(seed)
    train_texts, train_labels, test_texts, test_labels = [], [], [], []

    for genre, reviews in genre_reviews_dict.items():
        sampled = rng.sample(reviews, min(reviews_per_genre, len(reviews)))
        for review in sampled[:train_per_genre]:
            train_texts.append(review)
            train_labels.append(genre)
        for review in sampled[train_per_genre:]:
            test_texts.append(review)
            test_labels.append(genre)

    return train_texts, train_labels, test_texts, test_labels


# ---------------------------------------------------------------------------
# Tokenize + wrap in MyDataset
# ---------------------------------------------------------------------------
def encode_datasets(
    train_texts: List[str],
    train_labels: List[str],
    test_texts: List[str],
    test_labels: List[str],
    model_name: str = "distilbert-base-cased",
    max_length: int = 512,
):
    """Tokenize texts, encode labels, return (train_dataset, test_dataset, label2id, id2label, tokenizer)."""
    tokenizer = DistilBertTokenizerFast.from_pretrained(model_name)

    label2id, id2label = build_label_maps(train_labels)

    train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=max_length)
    test_encodings = tokenizer(test_texts, truncation=True, padding=True, max_length=max_length)

    train_labels_encoded = [label2id[y] for y in train_labels]
    test_labels_encoded = [label2id[y] for y in test_labels]

    train_dataset = MyDataset(train_encodings, train_labels_encoded)
    test_dataset = MyDataset(test_encodings, test_labels_encoded)

    return train_dataset, test_dataset, label2id, id2label, tokenizer


# ---------------------------------------------------------------------------
# Convenience: full pipeline in one call
# ---------------------------------------------------------------------------
def prepare_data(
    head: int = 10000,
    sample_size: int = 2000,
    reviews_per_genre: int = 1000,
    train_per_genre: int = 800,
    model_name: str = "distilbert-base-cased",
    max_length: int = 512,
    seed: int = 42,
    cache_path: str | None = "genre_reviews_dict.pickle",
):
    random.seed(seed)
    genre_reviews_dict = load_all_genres(head=head, sample_size=sample_size, cache_path=cache_path)
    train_texts, train_labels, test_texts, test_labels = make_train_test_split(
        genre_reviews_dict, reviews_per_genre=reviews_per_genre, train_per_genre=train_per_genre, seed=seed
    )
    print(f"[data] Train size: {len(train_texts)} | Test size: {len(test_texts)}")
    return encode_datasets(
        train_texts, train_labels, test_texts, test_labels,
        model_name=model_name, max_length=max_length,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Goodreads data for DistilBERT fine-tuning.")
    parser.add_argument("--head", type=int, default=10000)
    parser.add_argument("--sample-size", type=int, default=2000)
    parser.add_argument("--reviews-per-genre", type=int, default=1000)
    parser.add_argument("--train-per-genre", type=int, default=800)
    parser.add_argument("--model-name", type=str, default="distilbert-base-cased")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    train_ds, test_ds, label2id, id2label, _ = prepare_data(
        head=args.head,
        sample_size=args.sample_size,
        reviews_per_genre=args.reviews_per_genre,
        train_per_genre=args.train_per_genre,
        model_name=args.model_name,
        max_length=args.max_length,
        seed=args.seed,
    )
    print(f"[data] Built train/test datasets. {len(label2id)} classes: {list(label2id.keys())}")
