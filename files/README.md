# MLOps Assignment 2: Fine-Tuning DistilBERT for Goodreads Genre Classification

## Project Description

This project fine-tunes a pre-trained **DistilBERT** model (`distilbert-base-cased`) on the **UCSD Goodreads** book-review dataset to classify each review into one of eight book genres: *poetry, children, comics_graphic, fantasy_paranormal, history_biography, mystery_thriller_crime, romance, young_adult*. The Jupyter notebook provided in class has been refactored into four modular Python scripts (`data.py`, `train.py`, `eval.py`, `utils.py`); experiments are tracked with **Weights & Biases**, and the final model is published to the **Hugging Face Hub**. The aim is the MLOps workflow itself — reproducible training, structured logging, versioned artifacts, public model release — not raw accuracy.

---

## Repository Layout

```
.
├── data.py              # Data loading, sampling, train/test split, tokenization
├── train.py             # Model loading, Trainer setup, training loop, W&B init
├── eval.py              # Test-set evaluation, metrics logging, HF Hub push
├── utils.py             # Shared helpers (label maps, MyDataset, compute_metrics)
├── requirements.txt     # Python dependencies
├── README.md            # This file
└── .gitignore
```

---

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/mlops-assignment2.git
cd mlops-assignment2
```

### 2. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate          # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure credentials

Set your Weights & Biases and Hugging Face tokens as environment variables (or use `wandb login` / `huggingface-cli login` interactively):

```bash
export WANDB_API_KEY=<your_wandb_api_key>
export HF_TOKEN=<your_huggingface_token>
```

### 4. Run the pipeline

**Train (downloads data, fine-tunes, logs to W&B, saves model locally):**

```bash
python train.py \
    --epochs 3 \
    --batch-size 16 \
    --learning-rate 3e-5 \
    --wandb-project mlops-assignment2 \
    --run-name distilbert-run-1
```

**Evaluate, log artifacts to W&B, and push the model to the Hugging Face Hub:**

```bash
python eval.py \
    --model-dir ./distilbert-goodreads-genres \
    --hf-repo <your-username>/distilbert-goodreads-genres \
    --push-to-hub
```

GPU is strongly recommended. Google Colab (free tier) is sufficient. On CPU, lower the per-genre sample size in `data.py` (e.g. `--reviews-per-genre 200`) to keep training time manageable.

---

## Results

Final test-set metrics from the run logged to W&B:

| Metric    | Score |
|-----------|-------|
| Accuracy  | 0.78  |
| F1 Score  | 0.78  |
| Eval Loss | 0.71  |

*Replace the values above with the numbers from your own W&B run summary.*

---

## Links

- **Hugging Face model:** https://huggingface.co/<your-username>/distilbert-goodreads-genres
- **W&B project dashboard:** https://wandb.ai/<your-username>/mlops-assignment2

---

## Acknowledgements

- Starter notebook by Maria Antoniak, Melanie Walsh, and the AI for Humanists team.
- UCSD Goodreads dataset: Wan & McAuley, "Item Recommendation on Monotonic Behavior Chains", RecSys 2018.
- DistilBERT: Sanh et al., "DistilBERT, a distilled version of BERT", 2019.
