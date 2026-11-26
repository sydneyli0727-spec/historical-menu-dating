"""Replay the outer five-fold and inner four-fold assignments used by the legacy split."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]


def first_fold(frame, n, seed):
    splitter = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    return next(splitter.split(frame, frame.provisional_period, frame.duplicate_group))


if __name__ == "__main__":
    df = pd.read_csv(ROOT / "model/data/processed/menus_model.csv.gz", keep_default_na=False)
    dev, test = first_fold(df, 5, 2026)
    _, validation = first_fold(df.iloc[dev], 4, 2027)
    result = df[["menu_id", "year", "provisional_period", "duplicate_group", "text_sha256"]].copy()
    result["split"] = "train"
    result.loc[test, "split"] = "test"
    result.loc[dev[validation], "split"] = "validation"
    assert result.groupby("duplicate_group").split.nunique().max() == 1
    frozen = pd.read_csv(ROOT / "model/outputs/models/split_assignments.csv")
    pd.testing.assert_frame_equal(result, frozen)
    out = ROOT / "generated/data/split_assignments.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    print("Identical frozen split:", result.split.value_counts().to_dict())
