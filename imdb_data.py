"""Load the public pre-tokenized IMDb dataset with verified archive hashes.

The archive is the standard 25,000/25,000 IMDb split distributed by Keras.
No TensorFlow or Keras installation is needed.
"""
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from sklearn.model_selection import train_test_split

SEED = 42
START_ID, OOV_ID, INDEX_FROM = 1, 2, 3
BASE_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"
SHA256 = {
    "imdb.npz": "69664113be75683a8fe16e3ed0ab59fda8886cb3cd7ada244f7d9544e4676b9f",
    "imdb_word_index.json": "027313fe9a320280f3bf0fac5baf58c4a683cf39a7ed9c3d3d3912bde4284cf6",
}


def data_file(name, directory="data/imdb"):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / name
    if not destination.exists():
        temporary = destination.with_suffix(destination.suffix + ".download")
        print(f"Downloading verified IMDb data: {name}", flush=True)
        urlretrieve(BASE_URL + name, temporary)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != SHA256[name]:
            temporary.unlink()
            raise RuntimeError(f"IMDb download failed hash verification: {name}")
        temporary.replace(destination)
    if hashlib.sha256(destination.read_bytes()).hexdigest() != SHA256[name]:
        raise RuntimeError(f"IMDb file hash mismatch: remove {destination} and retry.")
    return destination


def word_index(directory="data/imdb"):
    return json.loads(data_file("imdb_word_index.json", directory).read_text(encoding="utf-8"))


def pad_sequences(reviews, max_length):
    """Right-pad token lists with zeros; truncate to their first max_length tokens."""
    x = np.zeros((len(reviews), max_length), dtype=np.int64)
    for i, review in enumerate(reviews):
        n = min(len(review), max_length)
        x[i, :n] = review[:n]
    return x


def get_data(vocab_size, max_length, limit=None, directory="data/imdb"):
    # The standard archive contains ragged object arrays, requiring pickle.
    # Its pinned SHA-256 is verified before loading.
    with np.load(data_file("imdb.npz", directory), allow_pickle=True) as archive:
        x_dev, y_dev = archive["x_train"], archive["y_train"]
        x_test, y_test = archive["x_test"], archive["y_test"]

    # Match the standard IMDb loader's deterministic split ordering.
    rng = np.random.RandomState(SEED)
    order = np.arange(len(y_dev))
    rng.shuffle(order)
    x_dev, y_dev = x_dev[order], y_dev[order]
    order = np.arange(len(y_test))
    rng.shuffle(order)
    x_test, y_test = x_test[order], y_test[order]

    if limit is not None:
        def subset(x, y):
            if limit >= len(y):
                return x, y
            chosen, _ = train_test_split(np.arange(len(y)), train_size=limit,
                                         stratify=y, random_state=SEED)
            return x[chosen], y[chosen]
        x_dev, y_dev = subset(x_dev, y_dev)
        x_test, y_test = subset(x_test, y_test)
    x_train, x_val, y_train, y_val = train_test_split(
        x_dev, y_dev, test_size=0.2, random_state=SEED, stratify=y_dev
    )

    def encode(reviews):
        processed = [
            [START_ID] + [int(t) + INDEX_FROM if int(t) + INDEX_FROM < vocab_size else OOV_ID
                          for t in review[:max_length - 1]]
            for review in reviews
        ]
        return pad_sequences(processed, max_length)
    return (encode(x_train), y_train), (encode(x_val), y_val), (encode(x_test), y_test)
