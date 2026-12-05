import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from scipy.sparse import csr_matrix, save_npz
from implicit.als import AlternatingLeastSquares


ROOT_DIR = Path(__file__).resolve().parents[1]

with open(ROOT_DIR / "config.yaml", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)

PROCESSED_DIR = ROOT_DIR / CONFIG["dataset"]["processed_dir"]
MODELS_DIR = ROOT_DIR / "models"

MODELS_DIR.mkdir(parents=True, exist_ok=True)

ALS_CONFIG = CONFIG["als"]
RANDOM_SEED = CONFIG["project"]["random_seed"]


def load_training_data():

    print("\nLOADING TRAINING DATA")

    train = pd.read_parquet(
        PROCESSED_DIR / "train_als.parquet"
    )

    print(f"Interactions: {len(train):,}")
    print(f"Users: {train['user_id'].nunique():,}")
    print(f"Products: {train['parent_asin'].nunique():,}")

    print("\nFirst training records:")
    print(train.head().to_string(index=False))

    return train


def create_mappings(train):

    print("\nCREATING ID MAPPINGS")

    user_ids = sorted(train["user_id"].unique())
    item_ids = sorted(train["parent_asin"].unique())

    user_to_idx = {
        user_id: idx
        for idx, user_id in enumerate(user_ids)
    }

    item_to_idx = {
        item_id: idx
        for idx, item_id in enumerate(item_ids)
    }

    print(f"Mapped users: {len(user_to_idx):,}")
    print(f"Mapped products: {len(item_to_idx):,}")

    return user_to_idx, item_to_idx


def build_sparse_matrix(
    train,
    user_to_idx,
    item_to_idx
):

    print("\nBUILDING SPARSE MATRIX")

    rows = train["user_id"].map(
        user_to_idx
    ).to_numpy(dtype=np.int32)

    cols = train["parent_asin"].map(
        item_to_idx
    ).to_numpy(dtype=np.int32)

    weights = train["weight"].to_numpy(
        dtype=np.float32
    )

    matrix = csr_matrix(
        (weights, (rows, cols)),
        shape=(
            len(user_to_idx),
            len(item_to_idx)
        ),
        dtype=np.float32
    )

    matrix.sort_indices()

    density = matrix.nnz / (
        matrix.shape[0] * matrix.shape[1]
    )

    memory_bytes = (
        matrix.data.nbytes
        + matrix.indices.nbytes
        + matrix.indptr.nbytes
    )

    print(f"Matrix shape: {matrix.shape}")
    print(f"Non-zero values: {matrix.nnz:,}")
    print(f"Density: {density * 100:.6f}%")
    print(f"Sparsity: {(1-density)*100:.6f}%")
    print(f"Memory: {memory_bytes / 1024**2:.2f} MB")

    assert matrix.nnz == len(train)

    return matrix


def train_model(matrix):

    print("\nTRAINING ALS MODEL")
    print(f"Configuration: {ALS_CONFIG}")

    model = AlternatingLeastSquares(
        factors=ALS_CONFIG["factors"],
        iterations=ALS_CONFIG["iterations"],
        regularization=ALS_CONFIG["regularization"],
        alpha=ALS_CONFIG["alpha"],
        use_gpu=ALS_CONFIG["use_gpu"],
        random_state=RANDOM_SEED,
        num_threads=4,
        calculate_training_loss=True
    )

    start = time.perf_counter()

    model.fit(
        matrix,
        show_progress=True
    )

    training_time = time.perf_counter() - start

    print(f"\nTraining time: {training_time:.2f} seconds")

    print(
        "User factors:",
        model.user_factors.shape
    )

    print(
        "Item factors:",
        model.item_factors.shape
    )

    assert model.user_factors.shape == (
        matrix.shape[0],
        ALS_CONFIG["factors"]
    )

    assert model.item_factors.shape == (
        matrix.shape[1],
        ALS_CONFIG["factors"]
    )

    assert np.isfinite(model.user_factors).all()
    assert np.isfinite(model.item_factors).all()

    return model, training_time


def save_artifacts(
    model,
    matrix,
    user_to_idx,
    item_to_idx,
    training_time
):

    print("\nSAVING MODEL ARTIFACTS")

    model_path = MODELS_DIR / "als_model.npz"

    model.save(str(model_path))

    save_npz(
        MODELS_DIR / "user_item_matrix.npz",
        matrix
    )

    mappings = {
        "user_to_idx": user_to_idx,
        "item_to_idx": item_to_idx
    }

    with open(
        MODELS_DIR / "mappings.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(mappings, file)

    statistics = {
        "model": "Implicit ALS",
        "configuration": ALS_CONFIG,
        "random_seed": RANDOM_SEED,
        "training_interactions": int(matrix.nnz),
        "users": int(matrix.shape[0]),
        "products": int(matrix.shape[1]),
        "factors": ALS_CONFIG["factors"],
        "training_time_seconds": training_time,
        "user_factors_shape": list(
            model.user_factors.shape
        ),
        "item_factors_shape": list(
            model.item_factors.shape
        )
    }

    with open(
        MODELS_DIR / "training_statistics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(statistics, file, indent=4)

    for filename in [
        "als_model.npz",
        "user_item_matrix.npz",
        "mappings.json",
        "training_statistics.json"
    ]:

        path = MODELS_DIR / filename

        print(
            f"Saved: {filename} | "
            f"{path.stat().st_size / 1024**2:.2f} MB"
        )


def main():

    train = load_training_data()

    user_to_idx, item_to_idx = create_mappings(train)

    matrix = build_sparse_matrix(
        train,
        user_to_idx,
        item_to_idx
    )

    model, training_time = train_model(matrix)

    save_artifacts(
        model,
        matrix,
        user_to_idx,
        item_to_idx,
        training_time
    )

    print("\nALS TRAINING COMPLETED")


if __name__ == "__main__":
    main()