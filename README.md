# News Sentiment Dashboard

An end-to-end AI/ML project that collects news, performs sentiment analysis (rule-based and ML), and visualizes insights in a Streamlit dashboard.

## Features
- Data collection via NewsAPI or web scraping fallback
- Preprocessing and cleaning
- Rule-based (VADER/TextBlob) and ML classifier (scikit-learn)
- Visualizations: distribution, trends, and word clouds
- Streamlit dashboard with filters

## Quickstart
1. Create and activate a virtual environment.
2. Install dependencies:
```bash
pip install -r requirements.txt
```
3. Set environment variables (create a `.env` file):
```
NEWSAPI_KEY=your_api_key_here
DATA_DIR=data
```
4. Run the Streamlit app:
```bash
streamlit run streamlit_app.py
```

## Commands
- Collect data and save CSV: use `src/data/collector.py` functions or integrate in notebooks.
- Train ML model: run functions in `src/sentiment/ml_model.py`.

## Project Structure
```
src/
  data/collector.py
  preprocessing/text.py
  sentiment/rule_based.py
  sentiment/ml_model.py
  viz/plots.py
  utils/config.py
streamlit_app.py
requirements.txt
```

## Notes
- Ensure `nltk` resources are downloaded on first run; the app will attempt to download missing packages.
- This project targets 500+ articles; adjust collection parameters accordingly.
