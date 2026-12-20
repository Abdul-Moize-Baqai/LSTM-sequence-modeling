"""Compare recurrent architectures for one-step stock price forecasting."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from training import configure, make_loader, fit_model, predict, count_parameters
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler

SEED = 42
DEFAULT_LOOKBACK = 60


def load_close_prices(ticker, start, end, csv_path=None):
    """Load one ticker's closing prices as a clean chronological series."""
    if csv_path:
        frame = pd.read_csv(csv_path, parse_dates=["Date"]).set_index("Date")
    else:
        import yfinance as yf

        frame = yf.download(
            ticker, start=start, end=end, auto_adjust=False, progress=False
        )
    if frame.empty or "Close" not in frame.columns:
        raise RuntimeError("No close-price data returned. Check ticker, dates or CSV.")
    close = frame["Close"]
    if isinstance(close, pd.DataFrame):
        if close.shape[1] != 1:
            raise ValueError("Expected closing prices for exactly one ticker.")
        close = close.iloc[:, 0]
    close = pd.to_numeric(close, errors="coerce").dropna().sort_index()
    close = close[~close.index.duplicated(keep="last")]
    if not np.isfinite(close.to_numpy()).all() or (close <= 0).any():
        raise ValueError("Closing prices must be finite and positive.")
    return close.rename("Close")


def make_windows(values, lookback):
    """Return windows (samples, timesteps, features), labels and target indices."""
    values = np.asarray(values, dtype=np.float32).reshape(-1, 1)
    if lookback < 1 or len(values) <= lookback:
        raise ValueError("Need more observations than the positive lookback.")
    indices = np.arange(lookback, len(values))
    x = np.stack([values[i - lookback:i] for i in indices])
    return x, values[indices], indices


def prepare_data(close, lookback=DEFAULT_LOOKBACK):
    """Chronological 70/10/20 split; fit the scaler on training observations only."""
    values = np.asarray(close, dtype=np.float64).reshape(-1, 1)
    if lookback < 1:
        raise ValueError("Lookback must be positive.")
    dev_end = int(len(values) * 0.8)
    train_end = int(dev_end * 0.875)
    if train_end <= lookback or dev_end <= train_end or len(values) <= dev_end:
        raise ValueError("Not enough data for lookback and three nonempty splits.")
    scaler = MinMaxScaler().fit(values[:train_end])
    scaled = scaler.transform(values).astype(np.float32)
    x, y, targets = make_windows(scaled, lookback)
    masks = {
        "train": targets < train_end,
        "val": (targets >= train_end) & (targets < dev_end),
        "test": targets >= dev_end,
    }
    splits = {
        key: (x[mask], y[mask], targets[mask])
        for key, mask in masks.items()
    }
    return splits, scaler, scaled


class RecurrentForecaster(nn.Module):
    def __init__(self, kind, units=50):
        super().__init__()
        if kind not in ("LSTM", "SimpleRNN"):
            raise ValueError(f"Unknown model: {kind}")
        layer = nn.LSTM if kind == "LSTM" else nn.RNN
        self.recurrent = layer(1, units, num_layers=2, batch_first=True)
        self.head = nn.Sequential(nn.Linear(units, 25), nn.Linear(25, 1))

    def forward(self, x):
        sequence, _ = self.recurrent(x)
        return self.head(sequence[:, -1, :])


def build_model(kind, lookback, units=50):
    if lookback < 1:
        raise ValueError("Lookback must be positive.")
    return RecurrentForecaster(kind, units)


def regression_metrics(actual, predicted):
    actual = np.asarray(actual).ravel()
    predicted = np.asarray(predicted).ravel()
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)) if len(actual) > 1 else np.nan,
    }


def plot_results(predictions, histories, metrics, out, label):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(predictions.index, predictions["Actual"], label="Actual", color="#18283B", linewidth=2)
    for name, color in [("LSTM", "#007F86"), ("SimpleRNN", "#D76C36"), ("Persistence", "#7A8491")]:
        ax.plot(predictions.index, predictions[name], label=name, color=color,
                linewidth=1.25, alpha=0.85, linestyle="--" if name == "Persistence" else "-")
    ax.set(title=f"{label} | rolling one-step test predictions", xlabel="Target trading date", ylabel="Closing price (USD)")
    ax.legend(ncol=2)
    ax.grid(alpha=0.18)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / "test_predictions.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (name, history) in zip(axes, histories.items()):
        epochs = np.arange(1, len(history["loss"]) + 1)
        ax.plot(epochs, history["loss"], label="Training", color="#007F86")
        ax.plot(epochs, history["val_loss"], label="Validation", color="#D76C36")
        ax.set(title=name, xlabel="Epoch", ylabel="MSE (normalized price)")
        ax.legend()
        ax.grid(alpha=0.18)
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=180)
    plt.close(fig)

    ax = metrics[["MAE", "RMSE"]].plot.bar(
        figsize=(8, 4), color=["#007F86", "#D76C36"], rot=0
    )
    ax.set(title="Held-out test error (lower is better)", xlabel="", ylabel="USD")
    ax.grid(axis="y", alpha=0.18)
    ax.figure.tight_layout()
    ax.figure.savefig(out / "error_comparison.png", dpi=180)
    plt.close(ax.figure)


def run(args):
    device = configure(SEED, args.device, args.threads)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    close = load_close_prices(args.ticker, args.start, args.end, args.csv)
    splits, scaler, scaled = prepare_data(close, args.lookback)
    x_train, y_train, _ = splits["train"]
    x_val, y_val, _ = splits["val"]
    x_test, y_test, test_targets = splits["test"]
    actual = scaler.inverse_transform(y_test).ravel()
    persistence = close.to_numpy()[test_targets - 1]
    predictions = pd.DataFrame({"Actual": actual, "Persistence": persistence},
                               index=close.index[test_targets])
    predictions.index.name = "Date"
    rows = {"Persistence": {**regression_metrics(actual, persistence), "Parameters": 0}}
    histories = {}
    future = {"Persistence": float(close.iloc[-1])}

    train_loader = make_loader(x_train, y_train, args.batch_size)
    val_loader = make_loader(x_val, y_val, args.batch_size)
    best_epochs = {}
    for name in ["LSTM", "SimpleRNN"]:
        configure(SEED, args.device, args.threads)
        model = build_model(name, args.lookback, args.units).to(device)
        print(f"\n{name} | {count_parameters(model):,} parameters | {device}", flush=True)
        history, best_epoch = fit_model(
            model, train_loader, val_loader, device, args.epochs, args.lr
        )
        predicted = scaler.inverse_transform(predict(model, x_test, device)).ravel()
        predictions[name] = predicted
        rows[name] = {**regression_metrics(actual, predicted),
                       "Parameters": count_parameters(model)}
        histories[name] = history
        best_epochs[name] = best_epoch
        pd.DataFrame(history).to_csv(out / f"{name.lower()}_history.csv", index=False)
        next_input = scaled[-args.lookback:].reshape(1, args.lookback, 1)
        future[name] = float(scaler.inverse_transform(predict(model, next_input, device))[0, 0])
        torch.save({
            "model_state_dict": model.state_dict(), "kind": name,
            "units": args.units, "lookback": args.lookback,
            "scaler_min": float(scaler.data_min_[0]), "scaler_max": float(scaler.data_max_[0]),
        }, out / f"{name.lower()}.pt")

    metrics = pd.DataFrame.from_dict(rows, orient="index")
    metrics.index.name = "Model"
    metrics = metrics.loc[["LSTM", "SimpleRNN", "Persistence"]]
    predictions = predictions[["Actual", "LSTM", "SimpleRNN", "Persistence"]]
    metrics.to_csv(out / "metrics.csv")
    predictions.to_csv(out / "test_predictions.csv")
    plot_results(predictions, histories, metrics, out, args.ticker)

    metadata = {
        "ticker": args.ticker,
        "framework": "PyTorch",
        "seed": SEED,
        "best_epochs": best_epochs,
        "units": args.units,
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "source": "Local CSV" if args.csv else "Yahoo Finance",
        "first_observation": str(close.index[0].date()),
        "last_observation": str(close.index[-1].date()),
        "first_validation_target": str(close.index[splits["val"][2][0]].date()),
        "first_test_target": str(close.index[test_targets[0]].date()),
        "lookback": args.lookback,
        "target_windows": {name: len(split[0]) for name, split in splits.items()},
        "scaler_min": float(scaler.data_min_[0]),
        "scaler_max": float(scaler.data_max_[0]),
        "next_trading_observation_estimates_usd": future,
    }
    (out / "run_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\nHeld-out results (MAE and RMSE in USD):")
    print(metrics.round(4).to_string())
    best_recurrent = metrics.loc[["LSTM", "SimpleRNN"], "RMSE"].idxmin()
    best_overall = metrics["RMSE"].idxmin()
    print(f"Lowest recurrent-model test RMSE: {best_recurrent}")
    print(f"Lowest overall test RMSE: {best_overall}")
    print(f"Next trading observation after {metadata['last_observation']} (historical experiment):")
    for name, value in future.items():
        print(f"  {name}: USD {value:.2f}")
    print(f"Outputs saved to {out.resolve()}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticker", default="GOOGL")
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default="2024-12-01", help="Exclusive end date for Yahoo Finance")
    parser.add_argument("--csv", help="Optional local Date,Close CSV; uses all its observations")
    parser.add_argument("--lookback", type=int, default=DEFAULT_LOOKBACK)
    parser.add_argument("--units", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", default="outputs/stock")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.lookback, args.units, args.epochs, args.batch_size, args.threads) < 1 or args.lr <= 0:
        parser.error("Lookback, units, epochs and batch size must be positive.")
    return args


if __name__ == "__main__":
    run(parse_args())
