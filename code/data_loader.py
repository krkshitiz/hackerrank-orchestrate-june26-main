from __future__ import annotations

from pathlib import PurePosixPath
from typing import Any, Iterator

import pandas as pd


def load_and_merge_claims(claims_path: str, history_path: str) -> pd.DataFrame:
    """Load claims and user history, then attach history fields to each claim.

    The merge is left-sided on ``user_id`` so every input claim is preserved. If
    a claim has no matching history row, ``history_flags`` is filled with
    ``"none"`` for downstream risk handling.
    """
    claims_df = pd.read_csv(claims_path)
    history_df = pd.read_csv(history_path)

    _require_columns(claims_df, {"user_id", "image_paths"}, source=claims_path)
    _require_columns(history_df, {"user_id", "history_flags"}, source=history_path)
    _require_unique_user_history(history_df)

    merged_df = claims_df.merge(history_df, on="user_id", how="left")
    merged_df["history_flags"] = merged_df["history_flags"].fillna("none")

    return merged_df


def parse_image_paths(image_paths_str: str) -> list[dict[str, str]]:
    """Parse semicolon-delimited image paths into path and image ID records.

    The ``image_id`` is the image filename without its extension. Empty path
    segments are ignored, which keeps iteration stable if a CSV row contains a
    trailing semicolon or extra whitespace.
    """
    if pd.isna(image_paths_str):
        return []

    image_records: list[dict[str, str]] = []

    for raw_path in str(image_paths_str).split(";"):
        image_path = raw_path.strip()
        if not image_path:
            continue

        image_id = PurePosixPath(image_path.replace("\\", "/")).stem
        image_records.append({"path": image_path, "image_id": image_id})

    return image_records


def yield_claim_records(df: pd.DataFrame) -> Iterator[dict[str, Any]]:
    """Yield merged claim rows as dictionaries with parsed image metadata.

    Each yielded record contains all columns from ``df`` and replaces the raw
    ``image_paths`` string with a list of ``{"path": ..., "image_id": ...}``
    dictionaries for downstream image review.
    """
    _require_columns(df, {"image_paths"}, source="merged claims DataFrame")

    for record in df.to_dict(orient="records"):
        record["image_paths"] = parse_image_paths(record.get("image_paths", ""))
        yield record


def _require_columns(df: pd.DataFrame, required_columns: set[str], *, source: str) -> None:
    missing_columns = sorted(required_columns - set(df.columns))
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"{source} is missing required column(s): {missing}")


def _require_unique_user_history(history_df: pd.DataFrame) -> None:
    duplicated_users = history_df.loc[
        history_df["user_id"].duplicated(keep=False),
        "user_id",
    ].dropna()

    if not duplicated_users.empty:
        duplicates = ", ".join(sorted(duplicated_users.astype(str).unique()))
        raise ValueError(f"user_history contains duplicate user_id value(s): {duplicates}")
