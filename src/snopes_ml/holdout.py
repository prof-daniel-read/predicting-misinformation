"""Load the list of held-out items (the ones humans judge).

Any CSV with a `url` column works, so the human-comparison set can be swapped
(e.g. for the photo subset) without touching the modelling code.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import DATA_DIR

DEFAULT_HOLDOUT = DATA_DIR / "screening_decisions.csv"


def _read_csv_any(path: Path) -> pd.DataFrame:
    # screening_decisions.csv is not valid UTF-8 (a few Windows-1252 characters).
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"could not decode {path}")


def load_holdout(path: str | Path = DEFAULT_HOLDOUT, decisions: list[str] | None = None) -> pd.DataFrame:
    """Return the held-out item table.

    decisions: optionally keep only rows whose `decision` column is in this list,
    e.g. ["in"] for items that passed screening outright.
    """
    df = _read_csv_any(Path(path))
    if "url" not in df.columns:
        raise ValueError(f"{path} has no `url` column")
    if decisions is not None:
        if "decision" not in df.columns:
            raise ValueError(f"{path} has no `decision` column to filter on")
        df = df[df["decision"].isin(decisions)]
    return df.drop_duplicates("url").reset_index(drop=True)
