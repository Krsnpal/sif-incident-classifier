"""Data loader and split provider for SIF incident dataset."""
from pathlib import Path
from typing import Dict, Optional, Tuple
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sif_cleaned.csv"


def load_sif_data(
    filepath: Optional[Path] = None,
) -> pd.DataFrame:
    """Load the cleaned OSHA SIF dataset from disk.

    Args:
        filepath: Optional path override for sif_cleaned.csv.

    Returns:
        DataFrame containing all cleaned incident narratives and metadata.
    """
    path = filepath or DATA_PATH
    if not path.exists():
        raise FileNotFoundError(f"SIF cleaned dataset not found at {path}")

    df = pd.read_csv(path, low_memory=False)
    # Ensure string types for narratives to prevent vectorizer issues
    df["narrative_masked"] = df["narrative_masked"].fillna("").astype(str)
    df["narrative_clean"] = df["narrative_clean"].fillna("").astype(str)
    df["narrative_raw"] = df["narrative_raw"].fillna("").astype(str)
    df["label"] = df["label"].astype(int)
    return df


def get_splits(
    df: Optional[pd.DataFrame] = None,
    text_column: str = "narrative_masked",
) -> Dict[str, Tuple[pd.Series, pd.Series]]:
    """Extract train, validation, and test subsets based on the pre-assigned split.

    Args:
        df: Optional DataFrame. If None, load_sif_data() is called.
        text_column: Text column to use ('narrative_masked' or 'narrative_clean').

    Returns:
        Dictionary mapping split name ('train', 'val', 'test') to (X_series, y_series).
    """
    if df is None:
        df = load_sif_data()

    splits = {}
    for split_name in ["train", "val", "test"]:
        sub = df[df["split"] == split_name]
        splits[split_name] = (sub[text_column], sub["label"])

    return splits


if __name__ == "__main__":
    df = load_sif_data()
    print(f"Loaded {len(df):,} incidents from {DATA_PATH}")
    for s_name, (X, y) in get_splits(df).items():
        print(f"Split '{s_name}': {len(X):,} samples | SIF rate: {y.mean():.2%}")
