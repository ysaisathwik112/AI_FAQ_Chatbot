"""
Helper Utilities
Data loading, validation, export, and miscellaneous helpers.
"""

import io
import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json"}


# ─── Data Loading ─────────────────────────────────────────────────────────────

def load_faq_dataframe(source) -> pd.DataFrame:
    """
    Load FAQ data from a file path (str/Path) or an uploaded file-like object.

    Supports: CSV, Excel (.xlsx/.xls), JSON.
    The resulting DataFrame must contain at least 'question' and 'answer' columns.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        suffix = path.suffix.lower()
        if suffix == ".csv":
            df = pd.read_csv(path)
        elif suffix in {".xlsx", ".xls"}:
            df = pd.read_excel(path)
        elif suffix == ".json":
            df = pd.read_json(path)
        else:
            raise ValueError(f"Unsupported file type: {suffix}. Use CSV, Excel, or JSON.")
    else:
        # Streamlit UploadedFile or any file-like object
        name = getattr(source, "name", "upload.csv")
        suffix = Path(name).suffix.lower()
        if suffix == ".csv":
            df = pd.read_csv(source)
        elif suffix in {".xlsx", ".xls"}:
            df = pd.read_excel(source)
        elif suffix == ".json":
            content = source.read()
            df = pd.read_json(io.BytesIO(content) if isinstance(content, bytes) else io.StringIO(content))
        else:
            raise ValueError(f"Unsupported file type: {suffix}. Use CSV, Excel, or JSON.")

    return _clean_dataframe(df)


def _clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names and fill missing optional columns."""
    df.columns = [c.strip().lower() for c in df.columns]

    if "question" not in df.columns or "answer" not in df.columns:
        raise ValueError(
            "Dataset must contain 'question' and 'answer' columns. "
            f"Found columns: {list(df.columns)}"
        )

    if "category" not in df.columns:
        df["category"] = "General"

    df["question"] = df["question"].astype(str).str.strip()
    df["answer"] = df["answer"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()

    df = df.dropna(subset=["question", "answer"])
    df = df[df["question"] != ""]
    df = df[df["answer"] != ""]
    df = df.drop_duplicates(subset=["question"])
    df = df.reset_index(drop=True)

    return df


# ─── Export ───────────────────────────────────────────────────────────────────

def export_chat_to_csv(chat_history: list) -> bytes:
    """Convert a chat history list of dicts to CSV bytes."""
    df = pd.DataFrame(chat_history)
    return df.to_csv(index=False).encode("utf-8")


def export_chat_to_json(chat_history: list) -> str:
    """Serialize chat history to a JSON string."""
    return json.dumps(chat_history, indent=2, ensure_ascii=False)


def export_query_log(query_log: list) -> bytes:
    """Export query log to CSV bytes."""
    df = pd.DataFrame(query_log)
    return df.to_csv(index=False).encode("utf-8")


# ─── Dataset Statistics ───────────────────────────────────────────────────────

def dataset_stats(df: pd.DataFrame) -> dict:
    """Return summary statistics for the FAQ dataset."""
    stats = {
        "total_faqs": len(df),
        "unique_categories": df["category"].nunique() if "category" in df.columns else 1,
        "categories": df["category"].value_counts().to_dict() if "category" in df.columns else {},
        "avg_question_length": round(df["question"].str.split().str.len().mean(), 1),
        "avg_answer_length": round(df["answer"].str.split().str.len().mean(), 1),
    }
    return stats


# ─── Misc ─────────────────────────────────────────────────────────────────────

def confidence_color(pct: float) -> str:
    """Return a color hex string based on confidence percentage."""
    if pct >= 75:
        return "#22c55e"   # green
    elif pct >= 50:
        return "#f59e0b"   # amber
    else:
        return "#ef4444"   # red


def confidence_label(pct: float) -> str:
    if pct >= 75:
        return "High"
    elif pct >= 50:
        return "Medium"
    elif pct >= 35:
        return "Low"
    else:
        return "Very Low"
