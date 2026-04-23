"""
src/data_handler.py
===================
Handles all data persistence and cleaning for the lead pipeline.

Responsibilities:
    1. Convert raw Lead dataclass instances into a Pandas DataFrame.
    2. Merge AI-enrichment results into the DataFrame.
    3. Deduplicate on (company_name, website).
    4. Save intermediate raw CSV and final enriched CSV.
    5. Print a summary report to the log.

Output files (paths driven by .env):
    data/leads_raw.csv        — scraped leads before enrichment
    data/leads_enriched.csv   — final output with AI columns
"""

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
from dotenv import load_dotenv

if TYPE_CHECKING:
    from src.scraper import Lead
    from src.ai_engine import EnrichedLead

load_dotenv()

log = logging.getLogger("lead_gen.data_handler")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OUTPUT_CSV: str = os.getenv("OUTPUT_CSV", "data/leads_enriched.csv")
RAW_CSV: str = str(Path(OUTPUT_CSV).parent / "leads_raw.csv")

# Columns that uniquely identify a lead for deduplication
_DEDUP_KEYS: list[str] = ["company_name", "website"]

# Final column order in the exported CSV
_COLUMN_ORDER: list[str] = [
    "company_name",
    "website",
    "industry",
    "about_text",
    "source_url",
    "summary",
    "pain_point",
    "cold_email",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ensure_output_dir(path: str) -> None:
    """
    Create the output directory if it does not already exist.

    Parameters
    ----------
    path : str
        File path whose parent directory should be created.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def leads_to_dataframe(leads: list["Lead"]) -> pd.DataFrame:
    """
    Convert a list of ``Lead`` dataclass instances to a Pandas DataFrame.

    Parameters
    ----------
    leads : list[Lead]
        Raw leads from the scraper.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns matching Lead field names.
        Returns an empty DataFrame (with correct columns) if ``leads`` is empty.
    """
    if not leads:
        log.warning("No leads provided — returning empty DataFrame.")
        return pd.DataFrame(columns=["company_name", "website", "industry", "about_text", "source_url"])

    records = [
        {
            "company_name": lead.company_name,
            "website": lead.website,
            "industry": lead.industry,
            "about_text": lead.about_text,
            "source_url": lead.source_url,
        }
        for lead in leads
    ]
    df = pd.DataFrame(records)
    log.info("Converted %d leads to DataFrame.", len(df))
    return df


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate leads based on company name and website.

    Keeps the first occurrence when duplicates are found. Rows with an
    empty ``company_name`` are also dropped.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame (may contain duplicates).

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with duplicates removed.
    """
    before = len(df)
    df = df[df["company_name"].str.strip().ne("")]  # drop blank names
    df = df.drop_duplicates(subset=_DEDUP_KEYS, keep="first")
    after = len(df)
    removed = before - after
    if removed:
        log.info("Deduplication removed %d duplicate rows. %d leads remain.", removed, after)
    else:
        log.info("No duplicates found. %d leads remain.", after)
    return df.reset_index(drop=True)


def save_raw(df: pd.DataFrame) -> None:
    """
    Persist the raw (pre-enrichment) DataFrame to ``data/leads_raw.csv``.

    Parameters
    ----------
    df : pd.DataFrame
        Raw leads DataFrame.
    """
    _ensure_output_dir(RAW_CSV)
    df.to_csv(RAW_CSV, index=False, encoding="utf-8-sig")
    log.info("Raw leads saved → %s (%d rows)", RAW_CSV, len(df))


def merge_enrichment(
    df: pd.DataFrame,
    enrichments: list["EnrichedLead"],
) -> pd.DataFrame:
    """
    Merge AI enrichment results back into the leads DataFrame.

    The ``enrichments`` list must be aligned with the DataFrame rows
    (same order, same length).

    Parameters
    ----------
    df : pd.DataFrame
        Deduplicated leads DataFrame.
    enrichments : list[EnrichedLead]
        AI-generated enrichment dicts, one per row.

    Returns
    -------
    pd.DataFrame
        DataFrame with three new columns: ``summary``, ``pain_point``,
        ``cold_email``.
    """
    enrichment_df = pd.DataFrame(enrichments)
    merged = pd.concat([df.reset_index(drop=True), enrichment_df], axis=1)
    log.info("Enrichment columns merged into DataFrame.")
    return merged


def save_enriched(df: pd.DataFrame) -> str:
    """
    Reorder columns and save the final enriched DataFrame to CSV.

    Parameters
    ----------
    df : pd.DataFrame
        Fully enriched DataFrame (must contain all ``_COLUMN_ORDER`` columns).

    Returns
    -------
    str
        Absolute path to the saved CSV file.
    """
    _ensure_output_dir(OUTPUT_CSV)

    # Add any missing columns as empty strings so column reorder always works
    for col in _COLUMN_ORDER:
        if col not in df.columns:
            df[col] = ""

    df = df[_COLUMN_ORDER]
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    abs_path = str(Path(OUTPUT_CSV).resolve())
    log.info("✅ Enriched CSV saved → %s (%d rows)", abs_path, len(df))
    return abs_path


def print_summary(df: pd.DataFrame) -> None:
    """
    Log a human-readable pipeline summary report.

    Parameters
    ----------
    df : pd.DataFrame
        Final enriched DataFrame.
    """
    total = len(df)
    enriched_count = df["cold_email"].str.strip().ne("").sum()
    industries = df["industry"].value_counts().head(5).to_dict()

    log.info("=" * 55)
    log.info("📊  PIPELINE SUMMARY")
    log.info("  Total leads exported : %d", total)
    log.info("  Leads with email     : %d", enriched_count)
    log.info("  Top industries       : %s", industries)
    log.info("=" * 55)
