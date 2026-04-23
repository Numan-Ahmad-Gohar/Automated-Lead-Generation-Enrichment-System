"""
app.py
======
Flask backend for the Lead Generation & Enrichment System.
Provides a web UI and a REST API to trigger the scraping pipeline.
"""

import logging
import os
import sys

from flask import Flask, jsonify, render_template, request, send_file
from dotenv import load_dotenv

# Ensure stdout/stderr handles Unicode (emojis) correctly
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

# Import our existing pipeline modules
from src.scraper import run_scraper
from src.ai_engine import enrich_lead
from src.data_handler import (
    deduplicate,
    leads_to_dataframe,
    merge_enrichment,
    print_summary,
    save_enriched,
    save_raw,
)

load_dotenv()

app = Flask(__name__)
log = logging.getLogger("werkzeug")


@app.route("/")
def index():
    """Render the main search UI."""
    return render_template("index.html")


@app.route("/start-search", methods=["POST"])
def start_search():
    """
    API endpoint to trigger the scraping & enrichment pipeline.
    Expects JSON payload: {"niche": "...", "location": "..."}
    """
    data = request.json
    if not data or not data.get("niche") or not data.get("location"):
        return jsonify({"error": "Niche and location are required."}), 400

    niche = data["niche"].strip()
    location = data["location"].strip()
    query = f"{niche} in {location}"
    
    # We'll use the max_leads from the environment or default to 10
    max_leads = int(os.getenv("MAX_LEADS", "10"))
    
    try:
        # Step 1: Scrape
        app.logger.info(f"Starting pipeline for query: {query}")
        raw_leads = run_scraper(query=query, max_leads=max_leads)
        
        if not raw_leads:
            return jsonify({"error": "Scraper found no leads for this query."}), 404

        # Step 2: Clean & Deduplicate
        df = leads_to_dataframe(raw_leads)
        df = deduplicate(df)
        save_raw(df)
        
        if df.empty:
            return jsonify({"error": "No valid leads remained after deduplication."}), 404

        # Step 3: AI Enrichment
        app.logger.info("Enriching leads with AI...")
        enrichments = []
        for _, row in df.iterrows():
            result = enrich_lead(
                company_name=row["company_name"],
                about_text=row["about_text"]
            )
            enrichments.append(result)

        # Step 4: Export
        df_final = merge_enrichment(df, enrichments)
        output_path = save_enriched(df_final)
        print_summary(df_final)
        
        return jsonify({
            "message": "Success",
            "total_leads": len(df_final),
            "csv_path": output_path
        })
        
    except Exception as e:
        app.logger.error(f"Pipeline failed: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/download")
def download_csv():
    """Endpoint to download the generated CSV file."""
    # Use absolute path resolving to the configured output path
    csv_path = os.path.abspath(os.getenv("OUTPUT_CSV", "data/leads_enriched.csv"))
    if not os.path.exists(csv_path):
        return "File not found", 404
        
    return send_file(
        csv_path,
        mimetype="text/csv",
        as_attachment=True,
        download_name="leads_enriched.csv"
    )

if __name__ == "__main__":
    # Run the server
    app.run(host="127.0.0.1", port=5000, debug=True)
