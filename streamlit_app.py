import os
import pandas as pd
import streamlit as st
from datetime import datetime, timedelta
import json
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from io import BytesIO
import feedparser
from bs4 import BeautifulSoup

# Must be the first Streamlit call
st.set_page_config(
    page_title="News Sentiment Dashboard", 
    layout="wide",
    initial_sidebar_state="expanded"
)

from src.utils.config import RAW_DATA_PATH, PROCESSED_DATA_PATH
from src.preprocessing.text import preprocess_series
from src.sentiment.rule_based import apply_rule_based
from src.sentiment.ml_model import predict_sentiment
from src.viz.plots import sentiment_distribution, sentiment_over_time, wordcloud_from_text

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .section-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2c3e50;
        margin: 1.5rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 3px solid #3498db;
    }
    
    .form-container {
        background: #f8f9fa;
        padding: 2rem;
        border-radius: 10px;
        border: 1px solid #e9ecef;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
    }
    
    .success-message {
        background: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 5px;
        border: 1px solid #c3e6cb;
        margin: 1rem 0;
    }
    
    .info-box {
        background: #d1ecf1;
        color: #0c5460;
        padding: 1rem;
        border-radius: 5px;
        border: 1px solid #bee5eb;
        margin: 1rem 0;
    }
    
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 5px;
        padding: 0.5rem 1rem;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
    }
    
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    
    .stSelectbox > div > div {
        background: white;
        border-radius: 5px;
    }
    
    .stTextInput > div > div > input {
        border-radius: 5px;
        border: 2px solid #e9ecef;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 0.2rem rgba(102, 126, 234, 0.25);
    }
</style>
""", unsafe_allow_html=True)

# Header and Alerts
col_header2, col_header3 = st.columns([2, 1])
with col_header2:
    st.markdown('<h1 class="main-header">News Sentiment Dashboard</h1>', unsafe_allow_html=True)
with col_header3:
    if st.button("🔔 Alerts", help="View sentiment alerts"):
        st.info("🚨 Alert: No significant sentiment shifts detected")

# Use a single light Plotly template
plotly_template = "plotly"

# Global light theme CSS to ensure contrast
st.markdown("""
<style>
/* Base app text color on light background */
.stApp { color: #111827; }
.section-header { color: #1f2937; border-bottom-color: #2563eb; }

/* Forms and containers */
.form-container { background: #ffffff; border-color: #e5e7eb; }

/* Inputs */
.stTextInput > div > div > input,
.stSelectbox > div > div,
.stMultiSelect > div > div,
.stDateInput input,
.stTimeInput input {
    background: #ffffff !important;
    color: #111827 !important;
    border-radius: 8px !important;
    border: 1px solid #e5e7eb !important;
}
.stTextInput > div > div > input:focus {
    border-color: #2563eb !important;
    box-shadow: 0 0 0 0.2rem rgba(37, 99, 235, 0.20) !important;
}

/* Tabs (light) */
[data-testid="stTabs"] [role="tablist"] { gap: 0.25rem; }
[data-testid="stTabs"] [role="tab"] {
    background: #f3f4f6 !important;
    color: #374151 !important;
    border-radius: 8px !important;
    border: 1px solid #e5e7eb !important;
    opacity: 1 !important;
}
[data-testid="stTabs"] [role="tab"]:hover {
    background: #e5e7eb !important;
    color: #111827 !important;
    border-color: #d1d5db !important;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    background: #ffffff !important;
    color: #111827 !important;
    border: 1px solid #cbd5e1 !important;
    box-shadow: inset 0 -2px 0 0 #2563eb !important;
}
[data-testid="stTabs"] [role="tab"] * { color: inherit !important; opacity: 1 !important; fill: currentColor !important; }

/* Tables */
.stDataFrame { color: #111827; }
.stDataFrame thead tr th { background: #f9fafb !important; color: #111827 !important; }
.stDataFrame tbody tr td { border-color: #e5e7eb !important; }
.stDataFrame tbody tr:hover td { background: #f3f4f6 !important; }

/* Links */
a, .stMarkdown a { color: #2563eb; }
a:hover, .stMarkdown a:hover { color: #1d4ed8; }
</style>
""", unsafe_allow_html=True)

CACHE_VERSION = "3"  # bump to invalidate cached data when schema/conversion changes

# Load data early for alerts
@st.cache_data
def load_data(_cache_version: str = CACHE_VERSION):
    path = PROCESSED_DATA_PATH if os.path.exists(PROCESSED_DATA_PATH) else RAW_DATA_PATH
    if os.path.exists(path):
        df = pd.read_csv(path)
        if "publishedAt" in df.columns:
            # Parse as UTC then drop timezone to avoid tz-aware vs naive comparisons
            df["publishedAt"] = pd.to_datetime(df["publishedAt"], errors="coerce", utc=True).dt.tz_localize(None)
        return df
    return pd.DataFrame()

# Quick Alerts Section
df_early = load_data(CACHE_VERSION)
if len(df_early) > 0:
    pos_ratio = (df_early['sentiment'] == 'Positive').mean() if 'sentiment' in df_early.columns else 0
    neg_ratio = (df_early['sentiment'] == 'Negative').mean() if 'sentiment' in df_early.columns else 0
    
    if pos_ratio > 0.7:
        st.success("📈 Alert: High positive sentiment detected! ({}% positive)".format(int(pos_ratio*100)))
    elif neg_ratio > 0.7:
        st.error("📉 Alert: High negative sentiment detected! ({}% negative)".format(int(neg_ratio*100)))
    elif abs(pos_ratio - neg_ratio) < 0.1 and pos_ratio > 0:
        st.info("⚖️ Alert: Balanced sentiment detected - equal positive and negative sentiment")

# Precompute filter options from data
available_sources = sorted(df_early['source'].dropna().unique().tolist()) if 'source' in df_early.columns else []
available_categories = sorted(df_early['category'].dropna().unique().tolist()) if 'category' in df_early.columns else []

# Enhanced Data Ingestion Section
st.markdown('<div class="section-header">📰 Data Ingestion & Sources</div>', unsafe_allow_html=True)

# Create tabs for different data sources
tab1, tab2, tab3, tab4 = st.tabs(["📝 Add Article", "📤 Upload File", "🌐 News APIs", "📊 Data Sources"])

with tab1:
    st.markdown("### Add New Article")
    with st.expander("➕ Add New Article", expanded=False):
        st.markdown('<div class="form-container">', unsafe_allow_html=True)
        
        with st.form("add_news_form"):
            st.markdown("### 📝 Article Details")
            
            col1, col2 = st.columns(2)
            
            with col1:
                source = st.text_input("📰 Source", placeholder="e.g., BBC, CNN, TechCrunch", help="The news source or publication")
                author = st.text_input("✍️ Author", placeholder="e.g., John Doe", help="Article author name")
                title = st.text_area("📄 Title", placeholder="Enter the article title", help="Main article headline")
                
            with col2:
                url = st.text_input("🔗 URL", placeholder="https://example.com/article", help="Link to the original article")
                published_date = st.date_input("📅 Published Date", value=datetime.today(), help="When the article was published")
                published_time = st.time_input("⏰ Published Time", value=datetime.now().time(), help="Time of publication")
            
            st.markdown("### 📋 Content")
            description = st.text_area("📝 Description", placeholder="Enter article description or summary", help="Brief summary of the article")
            content = st.text_area("📄 Full Content", placeholder="Enter full article content", height=100, help="Complete article text for analysis")
            
            col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
            with col_btn2:
                submitted = st.form_submit_button("🚀 Add Article", type="primary", use_container_width=True)
            
            if submitted:
                if title and source:  # Basic validation
                    # Create new article data
                    new_article = {
                        "source": source,
                        "author": author if author else "Unknown",
                        "title": title,
                        "description": description if description else "",
                        "content": content if content else "",
                        "url": url if url else "",
                        "publishedAt": f"{published_date}T{published_time.strftime('%H:%M:%S')}Z",
                        "sentiment": ""  # Will be calculated later
                    }
                    
                    # Load existing data
                    existing_data = df_early
                    
                    # Add new article
                    new_df = pd.DataFrame([new_article])
                    if not existing_data.empty:
                        combined_df = pd.concat([existing_data, new_df], ignore_index=True)
                    else:
                        combined_df = new_df
                    
                    # Save to CSV
                    combined_df.to_csv(PROCESSED_DATA_PATH, index=False)
                    
                    st.markdown(f'<div class="success-message">✅ Article "{title}" added successfully!</div>', unsafe_allow_html=True)
                    st.rerun()
                else:
                    st.error("❌ Please fill in at least the Source and Title fields.")
        
        st.markdown('</div>', unsafe_allow_html=True)

with tab2:
    st.markdown("### Upload Data Files")
    uploaded_file = st.file_uploader("Choose a file", type=['csv', 'xlsx', 'json'])
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.csv'):
                df_uploaded = pd.read_csv(uploaded_file)
            elif uploaded_file.name.endswith('.xlsx'):
                df_uploaded = pd.read_excel(uploaded_file)
            elif uploaded_file.name.endswith('.json'):
                df_uploaded = pd.read_json(uploaded_file)
            
            st.success(f"✅ File uploaded successfully! {len(df_uploaded)} rows loaded.")
            st.dataframe(df_uploaded.head())
            
            if st.button("Add to Dataset"):
                # Load existing data and merge
                existing_data = load_data(CACHE_VERSION)
                if not existing_data.empty:
                    combined_df = pd.concat([existing_data, df_uploaded], ignore_index=True)
                else:
                    combined_df = df_uploaded
                combined_df.to_csv(PROCESSED_DATA_PATH, index=False)
                st.success("✅ Data added to dataset!")
                st.rerun()
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")

with tab3:
    st.markdown("### News API Collection")
    col1, col2 = st.columns(2)
    with col1:
        api_query = st.text_input("Search Query", placeholder="e.g., artificial intelligence")
        api_language = st.selectbox("Language", ["en", "es", "fr", "de", "it"])
    with col2:
        api_country = st.selectbox("Country", ["us", "gb", "ca", "au", "in"])
        api_sources = st.multiselect("Sources", ["newsapi", "rss", "google"], default=["rss"])
    
    if st.button("🔍 Fetch News", type="primary"):
        rss_urls = [
            'http://feeds.bbci.co.uk/news/rss.xml',
            'https://rss.cnn.com/rss/edition.rss',
            'https://feeds.reuters.com/reuters/topNews'
        ]
        articles = []
        for rss_url in rss_urls:
            try:
                feed = feedparser.parse(rss_url)
                for entry in feed.entries[:50]:
                    raw = entry.get('summary', '') or ''
                    clean = BeautifulSoup(raw, 'html.parser').get_text()
                    published = entry.get('published', '')
                    articles.append({
                        'source': feed.feed.get('title', 'RSS'),
                        'author': entry.get('author', 'Unknown'),
                        'title': entry.get('title', ''),
                        'description': raw,
                        'content': clean,
                        'url': entry.get('link', ''),
                        'publishedAt': published,
                        'category': 'rss'
                    })
            except Exception:
                continue
        if articles:
            df_new = pd.DataFrame(articles)
            df_new['publishedAt'] = pd.to_datetime(df_new['publishedAt'], errors='coerce')
            base = load_data(CACHE_VERSION)
            merged = pd.concat([base, df_new], ignore_index=True) if not base.empty else df_new
            merged.drop_duplicates(subset=['title', 'source'], inplace=True)
            merged.to_csv(PROCESSED_DATA_PATH, index=False)
            st.success(f"✅ Fetched {len(df_new)} articles from RSS feeds.")
            st.rerun()
        else:
            st.info("No articles fetched.")

with tab4:
    st.markdown("### Available Data Sources")
    st.info("""
    **Current Data Sources:**
    - 📝 Manual Entry
    - 📤 File Upload (CSV, Excel, JSON)
    - 🌐 NewsAPI (coming soon)
    - 📰 RSS Feeds (basic fetch wired)
    - 🐦 Twitter API (coming soon)
    """)

@st.cache_data
def load_data(_cache_version: str = CACHE_VERSION):
    path = PROCESSED_DATA_PATH if os.path.exists(PROCESSED_DATA_PATH) else RAW_DATA_PATH
    if os.path.exists(path):
        df = pd.read_csv(path)
        if "publishedAt" in df.columns:
            # Parse as UTC then drop timezone to avoid tz-aware vs naive comparisons
            df["publishedAt"] = pd.to_datetime(df["publishedAt"], errors="coerce", utc=True).dt.tz_localize(None)
        return df
    return pd.DataFrame()

with st.sidebar:
    st.markdown("## 🎛️ Control Panel")
    
    # Data Management
    st.markdown("### 📊 Data Management")
    if st.button("🔄 Refresh Data", type="secondary", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    
    if st.button("📥 Fetch News via API", type="secondary", use_container_width=True):
        st.info("Use the '🌐 News APIs' tab above to fetch RSS now.")
    
    st.markdown("---")
    
    # Analysis Controls
    st.markdown("### 🔍 Analysis Settings")
    method = st.radio("🤖 Sentiment Method", ["Rule-based", "ML"], horizontal=True, help="Choose between rule-based or machine learning sentiment analysis")

    # Enhanced Filters
    st.markdown("#### 📊 Advanced Filters")
    date_range = st.date_input(
        "📅 Date Range",
        value=(datetime(2024, 1, 1), datetime.today()),
        help="Filter articles by publication date"
    )
    
    col1, col2 = st.columns(2)
    with col1:
        sentiment_filter = st.multiselect("🎯 Sentiment", ["Positive", "Neutral", "Negative"], [], help="Filter by sentiment")
        intensity_filter = st.multiselect("⚡ Intensity", ["Very Strong", "Strong", "Moderate", "Weak", "Very Weak"], [], help="Filter by sentiment intensity")
    with col2:
        source_filter = st.multiselect("📰 Sources", available_sources, help="Filter by news source")
        category_filter = st.multiselect("📂 Categories", available_categories, help="Filter by article category")
    
    text_source = st.selectbox("📝 Text Source", ["title", "description", "content"], help="Which text field to analyze for sentiment")
    
    # Export Options
    st.markdown("#### 📤 Export Options")
    csv_bytes = df_early.to_csv(index=False).encode('utf-8') if not df_early.empty else b''
    st.download_button("⬇️ Download CSV", data=csv_bytes, file_name="news_dataset.csv", mime="text/csv", use_container_width=True)
    if not df_early.empty:
        towrite = BytesIO()
        with pd.ExcelWriter(towrite, engine='xlsxwriter') as writer:
            df_early.to_excel(writer, index=False, sheet_name='data')
        towrite.seek(0)
        st.download_button("⬇️ Download Excel", data=towrite, file_name="news_dataset.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)
    
    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.info("""
    **News Sentiment Dashboard** 📰
    
    Analyze news articles for sentiment using:
    - Rule-based analysis
    - Machine Learning models
    
    Add articles manually or fetch via API!
    """)


df = df_early
if df.empty:
    st.warning("No data found. Add data using the form above or add data to the data folder and refresh.")
    st.stop()

# Preprocess selected text column for ML or improve rule-based
df["clean_text"] = preprocess_series(df.get(text_source, pd.Series(dtype=str)))

# Check if there are articles without sentiment scores and calculate them
if "sentiment" in df.columns:
    missing_sentiment = df["sentiment"].isna() | (df["sentiment"] == "")
    if missing_sentiment.any():
        st.info(f"🔄 Calculating sentiment for {missing_sentiment.sum()} new articles...")
        
        # Apply sentiment to missing articles
        if method == "Rule-based":
            df_missing = apply_rule_based(df[missing_sentiment], text_col="clean_text")
            df.loc[missing_sentiment, "sentiment"] = df_missing["sentiment"]
        else:
            texts = df.loc[missing_sentiment, "clean_text"].fillna("").astype(str).tolist()
            labels = predict_sentiment(texts)
            df.loc[missing_sentiment, "sentiment"] = labels
        
        # Save updated data
        df.to_csv(PROCESSED_DATA_PATH, index=False)
        st.success("✅ Sentiment analysis completed for new articles!")
        st.rerun()

# Apply sentiment to all data for display
if method == "Rule-based":
    df_sent = apply_rule_based(df, text_col="clean_text")
else:
    texts = df["clean_text"].fillna("").astype(str).tolist()
    labels = predict_sentiment(texts)
    df_sent = df.copy()
    df_sent["sentiment"] = labels

# Filters
if "publishedAt" in df_sent.columns:
    # Ensure normalization just before filtering in case of cached/legacy data
    df_sent["publishedAt"] = pd.to_datetime(df_sent["publishedAt"], errors="coerce", utc=True).dt.tz_localize(None)
    start_date, end_date = date_range if isinstance(date_range, (list, tuple)) and len(date_range) == 2 else (None, None)
    if start_date and end_date:
        start_ts = pd.to_datetime(start_date)
        # Include the entire end day
        end_ts = pd.to_datetime(end_date) + pd.Timedelta(days=1)
        mask = (df_sent["publishedAt"] >= start_ts) & (df_sent["publishedAt"] < end_ts)
        df_sent = df_sent.loc[mask]

if sentiment_filter:
    df_sent = df_sent[df_sent["sentiment"].isin(sentiment_filter)]
if 'intensity' in df_sent.columns and intensity_filter:
    df_sent = df_sent[df_sent["intensity"].isin(intensity_filter)]
if source_filter:
    df_sent = df_sent[df_sent["source"].isin(source_filter)]
if category_filter and 'category' in df_sent.columns:
    df_sent = df_sent[df_sent["category"].isin(category_filter)]

# Show recently added articles
if len(df_sent) > 0:
    st.markdown('<div class="section-header">📈 Recent Articles</div>', unsafe_allow_html=True)
    recent_articles = df_sent.head(5)[["publishedAt", "source", "title", "sentiment"]].copy()
    if "publishedAt" in recent_articles.columns:
        recent_articles["publishedAt"] = recent_articles["publishedAt"].dt.strftime("%Y-%m-%d %H:%M")
    
    # Style the dataframe
    st.dataframe(
        recent_articles, 
        use_container_width=True,
        column_config={
            "publishedAt": "📅 Published",
            "source": "📰 Source",
            "title": "📄 Title",
            "sentiment": "😊 Sentiment"
        }
    )

# KPIs with enhanced styling
st.markdown('<div class="section-header">📊 Dashboard Metrics</div>', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f"""
    <div class="metric-card">
        <h3>📰 Total Articles</h3>
        <h2>{len(df_sent)}</h2>
    </div>
    """, unsafe_allow_html=True)

with col2:
    pos_pct = (df_sent["sentiment"].eq("Positive").mean() * 100) if not df_sent.empty else 0
    st.markdown(f"""
    <div class="metric-card">
        <h3>😊 Positive</h3>
        <h2>{pos_pct:.1f}%</h2>
    </div>
    """, unsafe_allow_html=True)

with col3:
    neg_pct = (df_sent["sentiment"].eq("Negative").mean() * 100) if not df_sent.empty else 0
    st.markdown(f"""
    <div class="metric-card">
        <h3>😞 Negative</h3>
        <h2>{neg_pct:.1f}%</h2>
    </div>
    """, unsafe_allow_html=True)

with col4:
    neu_pct = (df_sent["sentiment"].eq("Neutral").mean() * 100) if not df_sent.empty else 0
    st.markdown(f"""
    <div class="metric-card">
        <h3>😐 Neutral</h3>
        <h2>{neu_pct:.1f}%</h2>
    </div>
    """, unsafe_allow_html=True)

# Enhanced Charts Section
st.markdown('<div class="section-header">📊 Advanced Visualizations</div>', unsafe_allow_html=True)

# Interactive Plotly Charts
c1, c2 = st.columns([1, 1])
with c1:
    st.markdown("### 📈 Sentiment Distribution")
    # Create interactive pie chart
    sentiment_counts = df_sent['sentiment'].value_counts()
    fig_pie = px.pie(values=sentiment_counts.values, names=sentiment_counts.index, 
                     title="Sentiment Distribution",
                     color_discrete_map={'Positive': '#2ca02c', 'Neutral': '#1f77b4', 'Negative': '#d62728'})
    fig_pie.update_layout(template=plotly_template, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig_pie, use_container_width=True)
    
with c2:
    st.markdown("### 📅 Sentiment Over Time")
    if 'publishedAt' in df_sent.columns and not df_sent['publishedAt'].isna().all():
        # Create time series chart
        df_time = df_sent.copy()
        df_time['date'] = pd.to_datetime(df_time['publishedAt']).dt.date
        daily_sentiment = df_time.groupby(['date', 'sentiment']).size().reset_index(name='count')
        
        fig_line = px.line(daily_sentiment, x='date', y='count', color='sentiment',
                          title="Sentiment Trends Over Time",
                          color_discrete_map={'Positive': '#2ca02c', 'Neutral': '#1f77b4', 'Negative': '#d62728'})
        fig_line.update_layout(template=plotly_template, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_line, use_container_width=True)
    else:
        st.info("No date information available for time series")

# Additional Visualizations
c3, c4 = st.columns([1, 1])
with c3:
    st.markdown("### 📊 Sentiment by Source")
    if 'source' in df_sent.columns:
        source_sentiment = df_sent.groupby(['source', 'sentiment']).size().reset_index(name='count')
        fig_bar = px.bar(source_sentiment, x='source', y='count', color='sentiment',
                        title="Sentiment Distribution by News Source",
                        color_discrete_map={'Positive': '#2ca02c', 'Neutral': '#1f77b4', 'Negative': '#d62728'})
        fig_bar.update_xaxes(tickangle=45)
        fig_bar.update_layout(template=plotly_template, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_bar, use_container_width=True)
    else:
        st.info("No source information available")

with c4:
    st.markdown("### ☁️ Word Cloud")
    st.pyplot(wordcloud_from_text(df_sent, text_col=text_source))

# Sample Articles with enhanced styling
st.markdown('<div class="section-header">📋 All Articles</div>', unsafe_allow_html=True)
show_cols = [c for c in ["publishedAt", "source", "title", "description", "sentiment"] if c in df_sent.columns]

if not df_sent.empty:
    st.dataframe(
        df_sent[show_cols].head(100),
        use_container_width=True,
        column_config={
            "publishedAt": "📅 Published",
            "source": "📰 Source", 
            "title": "📄 Title",
            "description": "📝 Description",
            "sentiment": "😊 Sentiment"
        }
    )
else:
    st.info("No articles to display. Add some articles using the form above!")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 2rem;">
    <h4>News Sentiment Dashboard</h4>
    <p>Powered by Streamlit • Built with ❤️ for sentiment analysis</p>
</div>
""", unsafe_allow_html=True)
