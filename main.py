"""
Automated Lead Generation & Enrichment System
==============================================
Main entry point. Orchestrates the full pipeline:

    1. Scrape   → src/scraper.py      → list[Lead]
    2. Clean    → src/data_handler.py → deduplicated DataFrame + raw CSV
    3. Enrich   → src/ai_engine.py    → AI summary / pain-point / cold-email
    4. Export   → src/data_handler.py → data/leads_enriched.csv

Usage:
    python main.py
    python main.py --query "SaaS startups in Austin TX" --max-leads 20
"""

import argparse
import logging
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

from rich.logging import RichHandler
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)

# ---------------------------------------------------------------------------
# Logging — configure before importing project modules so all loggers inherit
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True, markup=True)],
)
log = logging.getLogger("lead_gen")

# ---------------------------------------------------------------------------
# Project imports (after logging is set up)
# ---------------------------------------------------------------------------
from src.scraper import run_scraper                          # noqa: E402
from src.ai_engine import enrich_lead                       # noqa: E402
from src.data_handler import (                              # noqa: E402
    deduplicate,
    leads_to_dataframe,
    merge_enrichment,
    print_summary,
    save_enriched,
    save_raw,
)

# ---------------------------------------------------------------------------
# CLI argument parser
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for the pipeline.

    Returns
    -------
    argparse.Namespace
        Parsed arguments: ``query`` and ``max_leads``.
    """
    parser = argparse.ArgumentParser(
        description="Automated Lead Generation & Enrichment System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py
  python main.py --query "digital marketing agencies in Chicago" --max-leads 30
        """,
    )
    parser.add_argument(
        "--query",
        type=str,
        default=os.getenv("DEFAULT_QUERY", "SaaS startups in New York"),
        help="Search query for the scraper (default: 'SaaS startups in New York')",
    )
    parser.add_argument(
        "--max-leads",
        type=int,
        default=int(os.getenv("MAX_LEADS", "20")),
        help="Maximum number of leads to collect (default: 20)",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Run the full lead generation and enrichment pipeline.

    Steps
    -----
    1. Scrape raw leads from Google Maps using Selenium.
    2. Convert to DataFrame and deduplicate.
    3. Save raw CSV snapshot.
    4. Enrich each lead with the LLM (summary, pain point, cold email).
    5. Merge enrichment results and export final CSV.
    6. Print pipeline summary.
    """
    args = _parse_args()
    log.info("🚀 [bold]Lead Generation & Enrichment System[/bold] starting...")
    log.info("   Query     : %s", args.query)
    log.info("   Max leads : %d", args.max_leads)

    # ------------------------------------------------------------------
    # Step 1 — Scrape
    # ------------------------------------------------------------------
    log.info("\n[bold cyan]── Step 1: Scraping[/bold cyan]")
    raw_leads = run_scraper(query=args.query, max_leads=args.max_leads)

    if not raw_leads:
        log.error("Scraper returned no leads. Exiting.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Step 2 — Clean & deduplicate
    # ------------------------------------------------------------------
    log.info("\n[bold cyan]── Step 2: Cleaning & Deduplication[/bold cyan]")
    df = leads_to_dataframe(raw_leads)
    df = deduplicate(df)
    save_raw(df)

    if df.empty:
        log.error("No leads remain after deduplication. Exiting.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Step 3 — AI Enrichment (with progress bar)
    # ------------------------------------------------------------------
    log.info("\n[bold cyan]── Step 3: AI Enrichment[/bold cyan]")

    enrichments = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        transient=False,
    ) as progress:
        task = progress.add_task("Enriching leads...", total=len(df))

        for _, row in df.iterrows():
            result = enrich_lead(
                company_name=row["company_name"],
                about_text=row["about_text"],
            )
            enrichments.append(result)
            progress.advance(task)

    # ------------------------------------------------------------------
    # Step 4 — Merge & export
    # ------------------------------------------------------------------
    log.info("\n[bold cyan]── Step 4: Exporting[/bold cyan]")
    df_final = merge_enrichment(df, enrichments)
    output_path = save_enriched(df_final)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print_summary(df_final)
    log.info("✅ Pipeline complete. Results saved to [bold]%s[/bold]", output_path)


if __name__ == "__main__":
    main()
