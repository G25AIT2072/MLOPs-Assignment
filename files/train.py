"""
train.py
--------
Fine-tune DistilBERT on the Goodreads genre dataset, log to Weights & Biases,
and save the trained model + tokenizer locally.

Run:
    python train.py \
        --epochs 3 \
        --batch-size 16 \
        --learning-rate 3e-5 \
        --wandb-project mlops-assignment2 \
        --run-name distilbert-run-1
"""

from __future__ import annotations

import argparse
import os

import torch
from transformers import DistilBertForSequenceClassification, Trainer, TrainingArguments

import wandb
from data import prepare_data
from utils import compute_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT on Goodreads genre classification.")
    # Model / data
    parser.add_argument("--model-name", type=str, default="distilbert-base-cased")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--reviews-per-genre", type=int, default=1000)
    parser.add_argument("--train-per-genre", type=int, default=800)
    parser.add_argument("--head", type=int, default=10000)
    parser.add_argument("--sample-size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    # Training
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--logging-steps", type=int, default=50)
    # Output
    parser.add_argument("--output-dir", type=str, default="./results")
    parser.add_argument("--model-save-dir", type=str, default="./distilbert-goodreads-genres")
    # W&B
    parser.add_argument("--wandb-project", type=str, default="mlops-assignment2")
    parser.add_argument("--run-name", type=str, default="distilbert-run-1")
    parser.add_argument("--no-wandb", action="store_true", help="Disable Weights & Biases logging.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ------------------------------------------------------------------
    # 1. Device
    # ------------------------------------------------------------------
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train] Using device: {device_name}")

    # ------------------------------------------------------------------
    # 2. Initialize Weights & Biases
    # ------------------------------------------------------------------
    if args.no_wandb:
        os.environ["WANDB_DISABLED"] = "true"
        report_to = []
        print("[train] W&B logging DISABLED.")
    else:
        wandb.init(
            project=args.wandb_project,
            name=args.run_name,
            config={
                "model": args.model_name,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "max_length": args.max_length,
                "weight_decay": args.weight_decay,
                "warmup_steps": args.warmup_steps,
                "dataset": "UCSD Goodreads",
                "reviews_per_genre": args.reviews_per_genre,
                "train_per_genre": args.train_per_genre,
                "seed": args.seed,
            },
        )
        report_to = ["wandb"]
        print(f"[train] W&B run initialized: {wandb.run.name} ({wandb.run.id})")

    # ------------------------------------------------------------------
    # 3. Prepare data
    # ------------------------------------------------------------------
    train_dataset, test_dataset, label2id, id2label, tokenizer = prepare_data(
        head=args.head,
        sample_size=args.sample_size,
        reviews_per_genre=args.reviews_per_genre,
        train_per_genre=args.train_per_genre,
        model_name=args.model_name,
        max_length=args.max_length,
        seed=args.seed,
    )
    print(f"[train] Classes: {list(label2id.keys())}")

    # ------------------------------------------------------------------
    # 4. Load pre-trained model
    # ------------------------------------------------------------------
    model = DistilBertForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(id2label),
        id2label=id2label,
        label2id=label2id,
    ).to(device_name)
    print(f"[train] Loaded {args.model_name} with {len(id2label)} output labels.")

    # ------------------------------------------------------------------
    # 5. Training arguments
    # ------------------------------------------------------------------
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        logging_steps=args.logging_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        report_to=report_to,
        run_name=args.run_name,
        seed=args.seed,
    )

    # ------------------------------------------------------------------
    # 6. Trainer
    # ------------------------------------------------------------------
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    # ------------------------------------------------------------------
    # 7. Train
    # ------------------------------------------------------------------
    print("[train] Starting training...")
    trainer.train()
    print("[train] Training finished.")

    # ------------------------------------------------------------------
    # 8. Save model + tokenizer locally
    # ------------------------------------------------------------------
    trainer.save_model(args.model_save_dir)
    tokenizer.save_pretrained(args.model_save_dir)
    print(f"[train] Saved model + tokenizer to {args.model_save_dir}")

    # Note: we DO NOT call wandb.finish() here so that eval.py (run after) can
    # log final metrics + artifacts to the same run. eval.py will close the run.


if __name__ == "__main__":
    main()
