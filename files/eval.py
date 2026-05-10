"""
eval.py
-------
Evaluate the fine-tuned DistilBERT model on the held-out test set, log final
metrics + classification report to Weights & Biases as a versioned Artifact,
and (optionally) push the model to the Hugging Face Hub.

Run after train.py:
    python eval.py \
        --model-dir ./distilbert-goodreads-genres \
        --hf-repo your-username/distilbert-goodreads-genres \
        --push-to-hub
"""

from __future__ import annotations

import argparse
import json
import os

import torch
from sklearn.metrics import classification_report
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    Trainer,
    TrainingArguments,
)

import wandb
from data import prepare_data
from utils import compute_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned DistilBERT and push to Hugging Face Hub.")
    # Model / data
    parser.add_argument("--model-dir", type=str, default="./distilbert-goodreads-genres")
    parser.add_argument("--model-name", type=str, default="distilbert-base-cased",
                        help="Used by data.py for the *tokenizer* used during prepare_data; should match training.")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--reviews-per-genre", type=int, default=1000)
    parser.add_argument("--train-per-genre", type=int, default=800)
    parser.add_argument("--head", type=int, default=10000)
    parser.add_argument("--sample-size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    # Output
    parser.add_argument("--report-path", type=str, default="eval_report.json")
    parser.add_argument("--metrics-path", type=str, default="final_metrics.json")
    # W&B
    parser.add_argument("--wandb-project", type=str, default="mlops-assignment2")
    parser.add_argument("--run-name", type=str, default="distilbert-run-1-eval")
    parser.add_argument("--no-wandb", action="store_true")
    # Hugging Face Hub
    parser.add_argument("--push-to-hub", action="store_true",
                        help="If set, push model + tokenizer to Hugging Face Hub.")
    parser.add_argument("--hf-repo", type=str, default=None,
                        help="HF repo id, e.g. 'your-username/distilbert-goodreads-genres'.")
    parser.add_argument("--hf-token", type=str, default=None,
                        help="Optional HF token. If omitted, uses the HF_TOKEN env variable.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[eval] Using device: {device_name}")

    # ------------------------------------------------------------------
    # 1. W&B init (resume-friendly: a separate run is fine for eval-only flows)
    # ------------------------------------------------------------------
    use_wandb = not args.no_wandb
    if use_wandb:
        # If a run is already active (e.g. eval.py called right after train.py
        # in the same process), reuse it. Otherwise start a new run.
        if wandb.run is None:
            wandb.init(project=args.wandb_project, name=args.run_name)
        print(f"[eval] W&B run: {wandb.run.name} ({wandb.run.id})")

    # ------------------------------------------------------------------
    # 2. Rebuild test dataset with the SAME seed used in training
    # ------------------------------------------------------------------
    _, test_dataset, label2id, id2label, _ = prepare_data(
        head=args.head,
        sample_size=args.sample_size,
        reviews_per_genre=args.reviews_per_genre,
        train_per_genre=args.train_per_genre,
        model_name=args.model_name,
        max_length=args.max_length,
        seed=args.seed,
    )
    print(f"[eval] Test set size: {len(test_dataset)} | Classes: {list(label2id.keys())}")

    # ------------------------------------------------------------------
    # 3. Load fine-tuned model + tokenizer
    # ------------------------------------------------------------------
    model = DistilBertForSequenceClassification.from_pretrained(args.model_dir).to(device_name)
    tokenizer = DistilBertTokenizerFast.from_pretrained(args.model_dir)
    print(f"[eval] Loaded fine-tuned model from {args.model_dir}")

    # ------------------------------------------------------------------
    # 4. Build a Trainer just for evaluation
    # ------------------------------------------------------------------
    eval_args = TrainingArguments(
        output_dir="./eval_results",
        per_device_eval_batch_size=args.eval_batch_size,
        report_to=["wandb"] if use_wandb else [],
        run_name=args.run_name,
    )
    trainer = Trainer(
        model=model,
        args=eval_args,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    # ------------------------------------------------------------------
    # 5. Evaluate
    # ------------------------------------------------------------------
    eval_results = trainer.evaluate()
    print(f"[eval] Eval results: {eval_results}")

    # ------------------------------------------------------------------
    # 6. Log final metrics
    # ------------------------------------------------------------------
    final_metrics = {
        "final/loss": eval_results["eval_loss"],
        "final/accuracy": eval_results["eval_accuracy"],
        "final/f1": eval_results["eval_f1"],
    }
    with open(args.metrics_path, "w") as f:
        json.dump(final_metrics, f, indent=2)
    print(f"[eval] Saved final metrics to {args.metrics_path}")

    if use_wandb:
        wandb.log(final_metrics)

    # ------------------------------------------------------------------
    # 7. Build a full classification report and log it as a W&B Artifact
    # ------------------------------------------------------------------
    preds = trainer.predict(test_dataset).predictions.argmax(-1)
    labels = [item["labels"].item() for item in test_dataset]
    target_names = [id2label[i] for i in sorted(id2label.keys())]

    report_dict = classification_report(
        labels, preds, target_names=target_names, output_dict=True, zero_division=0,
    )
    report_text = classification_report(
        labels, preds, target_names=target_names, zero_division=0,
    )
    print("\n[eval] Classification report:\n" + report_text)

    with open(args.report_path, "w") as f:
        json.dump(report_dict, f, indent=2)
    print(f"[eval] Saved classification report to {args.report_path}")

    if use_wandb:
        artifact = wandb.Artifact("eval-report", type="evaluation")
        artifact.add_file(args.report_path)
        artifact.add_file(args.metrics_path)
        wandb.log_artifact(artifact)
        print("[eval] Logged eval-report artifact to W&B.")

    # ------------------------------------------------------------------
    # 8. Push to Hugging Face Hub (optional)
    # ------------------------------------------------------------------
    if args.push_to_hub:
        if args.hf_repo is None:
            raise ValueError("--push-to-hub requires --hf-repo (e.g. 'username/distilbert-goodreads-genres')")

        from huggingface_hub import login

        token = args.hf_token or os.environ.get("HF_TOKEN")
        if token:
            login(token=token)
        else:
            print("[eval] No HF_TOKEN provided; relying on cached HF login.")

        print(f"[eval] Pushing model and tokenizer to {args.hf_repo} ...")
        model.push_to_hub(args.hf_repo)
        tokenizer.push_to_hub(args.hf_repo)
        hf_url = f"https://huggingface.co/{args.hf_repo}"
        print(f"[eval] Pushed to: {hf_url}")

        if use_wandb:
            wandb.run.summary["huggingface_model"] = hf_url

    if use_wandb:
        wandb.finish()
    print("[eval] Done.")


if __name__ == "__main__":
    main()
