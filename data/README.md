# Automated Lead Generation & Enrichment System 🚀

A powerful Python-based tool designed to automate the process of finding, scraping, and enriching business leads using AI. This system streamlines the transition from raw data to actionable business insights.

## 🌟 Features

- **Automated Scraping**: Efficiently extracts raw lead data from targeted web sources.
- **AI-Powered Enrichment**: Integrates with LLMs to analyze and categorize leads based on custom criteria.
- **Data Management**: Cleanly handles data storage and processing via structured CSV outputs.
- **Web Interface**: User-friendly Flask-based dashboard to manage and visualize your leads.
- **Secure Configuration**: Uses environment variables to keep API keys and sensitive data safe.

## 🛠️ Tech Stack

- **Language:** Python 3.x
- **Web Framework:** Flask
- **AI/ML:** OpenAI / Hugging Face API (for enrichment)
- **Data Handling:** Pandas / CSV
- **Frontend:** HTML5, CSS3 (Custom Responsive UI)

## 📂 Project Structure

```text
├── data/               # Raw and enriched lead files
├── src/                # Core logic (scrapers, AI engine, data handlers)
├── static/             # Frontend assets (CSS, JS)
├── templates/          # HTML templates for the dashboard
├── .env.example        # Template for environment variables
├── app.py              # Main Flask application entry point
├── main.py             # CLI execution script
└── requirements.txt    # Project dependencies
🚀 Getting Started
1. Clone the repository
Bash
git clone [https://github.com/Numan-Ahmad-Gohar/Automated-Lead-Generation-Enrichment-System.git](https://github.com/Numan-Ahmad-Gohar/Automated-Lead-Generation-Enrichment-System.git)
cd Automated-Lead-Generation-Enrichment-System
2. Set up a Virtual Environment

python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
3. Install Dependencies

pip install -r requirements.txt
4. Configuration
Create a .env file in the root directory and add your API keys:

Code snippet
OPENAI_API_KEY=your_key_here
SCRAPER_API_KEY=your_key_here
5. Run the Application
Bash
python app.py