"""Train and evaluate an LSTM binary sentiment classifier on IMDb reviews."""

import argparse
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from training import configure, make_loader, fit_model, predict, run_epoch, count_parameters
from imdb_data import get_data, word_index, pad_sequences
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
    ConfusionMatrixDisplay,
)

SEED = 42
START_ID = 1
OOV_ID = 2
INDEX_FROM = 3


def encode_review(text, word_index, vocab_size):
    """Approximate IMDb dataset tokenization for interactive free-text inference."""
    tokens = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text.lower())
    ids = [START_ID]
    for token in tokens:
        rank = word_index.get(token)
        idx = rank + INDEX_FROM if rank is not None else OOV_ID
        ids.append(idx if idx < vocab_size else OOV_ID)
    return ids


class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim=64, units=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, units, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.output = nn.Linear(units, 1)

    def forward(self, x):
        # Inputs are right-padded. Gather the final real token rather than the
        # final padded position, so trailing padding cannot affect the output.
        lengths = x.ne(0).sum(dim=1).clamp(min=1)
        sequence, _ = self.lstm(self.embedding(x))
        last = sequence[torch.arange(x.size(0), device=x.device), lengths - 1]
        return self.output(self.dropout(last))  # logits, not probabilities


def build_model(vocab_size, max_length, embedding_dim=64, units=64):
    if max_length < 1:
        raise ValueError("Maximum length must be positive.")
    return SentimentLSTM(vocab_size, embedding_dim, units)


def sentiment_metrics(actual, probability):
    probability = np.asarray(probability).ravel()
    predicted = (probability >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision_positive": float(precision_score(actual, predicted, zero_division=0)),
        "recall_positive": float(recall_score(actual, predicted, zero_division=0)),
        "f1_positive": float(f1_score(actual, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, probability)),
    }, predicted


def save_plots(history, actual, predicted, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    epochs = range(1, len(history["loss"]) + 1)
    for ax, metric, title in zip(axes, ["loss", "accuracy"], ["Binary cross-entropy", "Accuracy"]):
        ax.plot(epochs, history[metric], label="Training", color="#007F86")
        ax.plot(epochs, history[f"val_{metric}"], label="Validation", color="#D76C36")
        ax.set(xlabel="Epoch", title=title)
        ax.legend()
        ax.grid(alpha=0.18)
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(
        confusion_matrix=confusion_matrix(actual, predicted, labels=[0, 1]),
        display_labels=["Negative", "Positive"],
    ).plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title("Held-out IMDb sentiment predictions")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=180)
    plt.close(fig)


def classify_reviews(model, reviews, vocab_size, max_length, device, directory):
    vocab = word_index(directory)
    sequences = [encode_review(review, vocab, vocab_size) for review in reviews]
    x = pad_sequences(sequences, max_length)
    probabilities = predict(model, x, device, classification=True).ravel()
    return [
        {"review": review, "positive_probability": float(p),
         "label": "Positive" if p >= 0.5 else "Negative"}
        for review, p in zip(reviews, probabilities)
    ]


def run(args):
    device = configure(SEED, args.device, args.threads)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = get_data(
        args.vocab_size, args.max_length, args.limit, args.data_dir
    )
    model = build_model(args.vocab_size, args.max_length, args.embedding_dim, args.units)
    print(f"IMDb LSTM | {count_parameters(model):,} parameters | {device}", flush=True)
    train_loader = make_loader(x_train, y_train, args.batch_size, shuffle=True, classification=True)
    val_loader = make_loader(x_val, y_val, args.batch_size, classification=True)
    test_loader = make_loader(x_test, y_test, args.batch_size, classification=True)
    history, best_epoch = fit_model(model, train_loader, val_loader, device, args.epochs,
                                    args.lr, classification=True)
    test_loss, _ = run_epoch(model, test_loader, nn.BCEWithLogitsLoss(), device,
                             classification=True)
    probability = predict(model, x_test, device, classification=True).ravel()
    metrics, predicted = sentiment_metrics(y_test, probability)
    print("\nHeld-out IMDb test results:")
    print(f"Loss: {test_loss:.4f}")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    report = classification_report(
        y_test, predicted, labels=[0, 1], target_names=["Negative", "Positive"],
        zero_division=0, output_dict=True
    )
    print(classification_report(
        y_test, predicted, labels=[0, 1], target_names=["Negative", "Positive"],
        zero_division=0
    ))
    config = {
        "dataset": "IMDb", "framework": "PyTorch", "seed": SEED,
        "best_epoch": best_epoch, "embedding_dim": args.embedding_dim, "units": args.units,
        "learning_rate": args.lr, "batch_size": args.batch_size, "train_samples": len(y_train),
        "validation_samples": len(y_val), "test_samples": len(y_test),
        "vocab_size": args.vocab_size, "max_length": args.max_length,
        "threshold": 0.5, "test_loss": float(test_loss),
        **metrics,
    }
    (out / "metrics.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    pd.DataFrame(report).transpose().to_csv(out / "classification_report.csv")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    pd.DataFrame({"actual": y_test, "predicted": predicted,
                  "positive_probability": probability}).to_csv(
        out / "test_predictions.csv", index=False
    )
    save_plots(history, y_test, predicted, out)
    torch.save({"model_state_dict": model.state_dict(), "config": config}, out / "sentiment_lstm.pt")
    reviews = args.review or [
        "The acting was excellent and the story was wonderful.",
        "The movie was boring and the writing was terrible.",
    ]
    examples = classify_reviews(model, reviews, args.vocab_size, args.max_length, device, args.data_dir)
    (out / "example_predictions.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")
    print("\nExample predictions (IMDb-style free-text encoding):")
    for example in examples:
        print(f"{example['label']} ({example['positive_probability']:.3f} positive): {example['review']}")
    print(f"Outputs saved to {out.resolve()}")


def predict_only(args):
    device = configure(SEED, args.device, args.threads)
    checkpoint = Path(args.output) / "sentiment_lstm.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Train the sentiment model first; expected {checkpoint}.")
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    config = saved["config"]
    model = build_model(config["vocab_size"], config["max_length"],
                        config["embedding_dim"], config["units"]).to(device)
    model.load_state_dict(saved["model_state_dict"])
    for example in classify_reviews(
        model, args.review, config["vocab_size"], config["max_length"], device, args.data_dir
    ):
        print(f"{example['label']} ({example['positive_probability']:.3f} positive): {example['review']}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab-size", type=int, default=10000)
    parser.add_argument("--max-length", type=int, default=200)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--units", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, help="Optional maximum examples per original IMDb split")
    parser.add_argument("--review", action="append", help="Example text; repeat for several reviews")
    parser.add_argument("--predict-only", action="store_true", help="Load an existing model without training")
    parser.add_argument("--output", default="outputs/sentiment")
    parser.add_argument("--data-dir", default="data/imdb")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.vocab_size < 4 or min(args.max_length, args.embedding_dim, args.units,
                                 args.epochs, args.batch_size, args.threads) < 1 or args.lr <= 0:
        parser.error("Vocabulary must be >= 4; other sizes must be positive.")
    if args.limit is not None and args.limit < 20:
        parser.error("Use at least 20 samples for stratified splits.")
    if args.predict_only and not args.review:
        parser.error("--predict-only requires at least one --review.")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.predict_only:
        predict_only(arguments)
    else:
        run(arguments)
