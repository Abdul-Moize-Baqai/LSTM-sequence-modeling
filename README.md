# Sequence Modeling with PyTorch | LSTM & RNN

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C)
![Deep Learning](https://img.shields.io/badge/Domain-Deep%20Learning-green)

## Overview

A PyTorch-based implementation of recurrent neural networks for time-series forecasting and natural language processing. The project investigates the performance of Long Short-Term Memory (LSTM) and vanilla Recurrent Neural Network (RNN) architectures across two sequence-learning applications:

- **Stock price forecasting:** Comparative evaluation of LSTM, vanilla RNN and a persistence baseline using historical Alphabet (GOOGL) closing prices.
- **Sentiment analysis:** Binary classification of IMDb movie reviews using an embedding-based LSTM network.

## 1. Stock Price Forecasting

Historical closing prices are retrieved from Yahoo Finance for the period January 2010 to December 2024 (exclusive). Each model uses the previous 60 trading observations to predict the next closing price.

### Model Architecture

```mermaid
flowchart LR
    A[60 x 1 input] --> B[LSTM or RNN: 50 units]
    B --> C[LSTM or RNN: 50 units]
    C --> D[Linear: 25 units]
    D --> E[Predicted closing price]
```

| Configuration | Value |
|---|---|
| Training / validation / test | Approximately 70% / 10% / 20% |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Mean squared error |
| Batch size | 32 |
| Maximum epochs | 10 |
| Evaluation metrics | MAE, RMSE, R² |

The data is split chronologically, and normalization parameters are fitted exclusively on training observations to prevent data leakage. Validation-based early stopping restores the best model weights. Both recurrent architectures are evaluated using the same forecasting protocol.

### Reference Results

| Model | MAE (USD) | RMSE (USD) | R² |
|---|---:|---:|---:|
| LSTM | 35.97 | 42.13 | -1.6605 |
| Vanilla RNN | 51.13 | 56.02 | -3.7040 |
| Persistence baseline | **1.90** | **2.58** | **0.9900** |

The LSTM reduced RMSE by approximately **24.8%** compared with the vanilla RNN. However, neither neural network outperformed the persistence baseline. The negative R² scores indicate poor generalization to the held-out price range, highlighting the difficulty of extrapolating absolute stock prices beyond the training distribution.

These are rolling one-step forecasts, not recursive long-horizon predictions or a validated trading strategy.

## 2. IMDb Sentiment Analysis

An LSTM classifier predicts positive or negative sentiment from English-language movie reviews. The dataset contains 50,000 reviews, divided into 20,000 training, 5,000 validation and 25,000 test samples.

### Model Architecture

```mermaid
flowchart LR
    A[Token IDs] --> B[Embedding: 64]
    B --> C[LSTM: 64 units]
    C --> D[Dropout: 0.3]
    D --> E[Linear: 1 logit]
    E --> F[Sigmoid probability]
```

| Configuration | Value |
|---|---|
| Vocabulary size | 10,000 |
| Maximum sequence length | 200 tokens |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | BCEWithLogitsLoss |
| Batch size | 64 |
| Maximum epochs | 10 |
| Classification threshold | 0.5 |

The model uses the recurrent output corresponding to the last real token, avoiding interference from trailing padding. The original test split remains independent of training and validation.

### Reference Results

| Metric | Value |
|---|---:|
| Accuracy | **81.60%** |
| Precision (positive class) | 83.09% |
| Recall (positive class) | 79.35% |
| F1 score (positive class) | 81.18% |
| ROC-AUC | 0.8907 |

The reported metrics are from the previous reference run documented with the project. Reproduce them using the commands below; results may vary with hardware, library versions and data revisions. Free-text inference uses approximate IMDb tokenization and is not validated for general-domain sentiment analysis.

## Installation

Python 3.11 or 3.12 is recommended. From the repository root, create and activate a virtual environment (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For NVIDIA GPU acceleration, install the appropriate CUDA-enabled PyTorch build using the [official installation guide](https://pytorch.org/get-started/locally/). The scripts automatically select CUDA when available and otherwise use CPU.

## Usage

Train and evaluate the forecasting models:

```bash
python stock_forecasting.py
```

Train and evaluate the sentiment classifier:

```bash
python sentiment_analysis.py
```

Run smaller experiments to verify the pipeline:

```bash
python stock_forecasting.py --epochs 1 --units 8
python sentiment_analysis.py --epochs 1 --limit 500 --units 8
```

Classify custom text after training the sentiment model:

```bash
python sentiment_analysis.py --predict-only --review "The acting was excellent and the story was wonderful."
```

Use local stock data with `Date,Close` columns if Yahoo Finance is unavailable:

```bash
python stock_forecasting.py --csv data/googl.csv
```

Both datasets are downloaded automatically when needed. No TensorFlow or Keras installation is required. Run either script with `--help` to view additional configuration options.

## Generated Outputs

| Directory | Artifacts |
|---|---|
| `outputs/stock/` | Prediction plots, error comparisons, learning curves, metrics, CSV predictions and model checkpoints |
| `outputs/sentiment/` | Confusion matrix, learning curves, classification report, metrics, example predictions and model checkpoint |

Datasets, generated outputs and model weights are excluded from version control by default. To reproduce the full reference experiments, use the default training commands rather than the smaller verification runs.

## Repository Structure

```text
pytorch-sequence-modeling/
├── stock_forecasting.py    # LSTM and RNN forecasting
├── sentiment_analysis.py   # LSTM sentiment classification
├── imdb_data.py            # Dataset loading and preprocessing
├── training.py             # Shared training and evaluation utilities
├── requirements.txt        # Python dependencies
├── .gitignore              # Version control exclusions
└── README.md               # Project documentation
```

## Technologies

Python · PyTorch · NumPy · Pandas · Scikit-learn · Matplotlib · Yahoo Finance

## References

- [PyTorch LSTM documentation](https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html)
- [PyTorch RNN documentation](https://pytorch.org/docs/stable/generated/torch.nn.RNN.html)
- [IMDb dataset](https://keras.io/api/datasets/imdb/)
- [GOOGL historical data](https://finance.yahoo.com/quote/GOOGL/history/)
