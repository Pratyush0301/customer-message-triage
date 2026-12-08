"""Make the train and validation split from the publisher's training file."""

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from triage.data import normalise


def drop_conflicting(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove messages whose near-identical copies carry different labels."""
    key = normalise(frame["text"])
    labels = frame["category"].groupby(key).transform("nunique")
    return frame[labels == 1].reset_index(drop=True)


def train_validation_split(
    frame: pd.DataFrame, validation_fraction: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by intent, keeping near-identical messages on the same side."""
    folds = StratifiedGroupKFold(
        n_splits=round(1 / validation_fraction), shuffle=True, random_state=seed
    )
    groups = normalise(frame["text"])
    train_rows, valid_rows = next(folds.split(frame, frame["category"], groups))
    return (
        frame.iloc[train_rows].reset_index(drop=True),
        frame.iloc[valid_rows].reset_index(drop=True),
    )
