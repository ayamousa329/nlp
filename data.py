import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from .config import DATA_PATH, TEXT_COL, SUMMARY_COL, RATING_COL, PRODUCT_COL


def load_reviews(path=DATA_PATH, max_rows=None):
    df = pd.read_csv(path, low_memory=False)

    required = [TEXT_COL, SUMMARY_COL, RATING_COL, PRODUCT_COL]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. Found: {list(df.columns)}"
        )

    df = df.dropna(subset=[TEXT_COL, RATING_COL]).copy()
    df[TEXT_COL] = df[TEXT_COL].astype(str)
    df[SUMMARY_COL] = df[SUMMARY_COL].fillna("").astype(str)
    df[RATING_COL] = pd.to_numeric(df[RATING_COL], errors="coerce")
    df = df.dropna(subset=[RATING_COL])
    df = df[df[RATING_COL].between(1, 5)].copy()

    df["sentiment"] = df[RATING_COL].map(
        lambda x: "negative" if x <= 2
        else ("positive" if x >= 4 else "neutral")
    )

    neutral_rows = int((df["sentiment"] == "neutral").sum())
    binary = df[df["sentiment"] != "neutral"].copy()

    label_counts = binary.groupby(TEXT_COL)["sentiment"].nunique()
    conflicting_texts = label_counts[label_counts > 1].index

    conflict_mask = binary[TEXT_COL].isin(conflicting_texts)
    conflicting_rows = int(conflict_mask.sum())

    binary = binary.loc[~conflict_mask].copy()

    if max_rows is not None:
        max_rows = int(max_rows)
        if max_rows <= 0:
            raise ValueError("max_rows must be greater than zero.")

        pieces = []
        for _, group in binary.groupby("sentiment"):
            n = max(1, round(max_rows * len(group) / len(binary)))
            n = min(n, len(group))
            pieces.append(group.sample(n=n, random_state=42))

        binary = pd.concat(pieces).sample(
            frac=1, random_state=42
        ).reset_index(drop=True)

    binary = binary.reset_index(drop=True)

    binary.attrs["neutral_rows_excluded"] = neutral_rows
    binary.attrs["conflicting_text_groups_excluded"] = len(conflicting_texts)
    binary.attrs["conflicting_rows_excluded"] = conflicting_rows

    return binary


def split_data(df, seed=42):
    if df.empty:
        raise ValueError("Cannot split an empty dataset.")

    splitter = StratifiedGroupKFold(
        n_splits=20,
        shuffle=True,
        random_state=seed
    )

    groups = df[TEXT_COL].astype(str).to_numpy()
    labels = df["sentiment"].to_numpy()

    folds = [
        test_indices
        for _, test_indices in splitter.split(df, labels, groups)
    ]

    test_idx = np.concatenate(folds[:3])
    val_idx = np.concatenate(folds[3:6])
    train_idx = np.concatenate(folds[6:])

    train = df.iloc[train_idx].reset_index(drop=True)
    val = df.iloc[val_idx].reset_index(drop=True)
    test = df.iloc[test_idx].reset_index(drop=True)

    train_groups = set(train[TEXT_COL])
    val_groups = set(val[TEXT_COL])
    test_groups = set(test[TEXT_COL])

    if train_groups & val_groups:
        raise RuntimeError("Data leakage detected between train and validation.")

    if train_groups & test_groups:
        raise RuntimeError("Data leakage detected between train and test.")

    if val_groups & test_groups:
        raise RuntimeError("Data leakage detected between validation and test.")

    return train, val, test
