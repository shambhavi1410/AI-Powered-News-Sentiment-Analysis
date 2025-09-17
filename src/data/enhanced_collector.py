"""
Enhanced Data Collection Module
Supports multiple news sources, APIs, and data formats
"""

import os
import json
import pandas as pd
import requests
import feedparser
import tweepy
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Union
import streamlit as st
from bs4 import BeautifulSoup
import openpyxl
from io import BytesIO
import pytz

class NewsCollector:
    """Enhanced news collector supporting multiple sources and formats"""
    
    def __init__(self):
        self.newsapi_key = os.getenv('NEWSAPI_KEY')
        self.twitter_bearer_token = os.getenv('TWITTER_BEARER_TOKEN')
        self.openai_api_key = os.getenv('OPENAI_API_KEY')
        
    def collect_newsapi(self, query: str, language: str = 'en', 
                       country: str = 'us', category: str = None,
                       from_date: str = None, to_date: str = None,
                       page_size: int = 100) -> List[Dict]:
        """Collect news from NewsAPI"""
        if not self.newsapi_key:
            st.error("NewsAPI key not found. Please set NEWSAPI_KEY in environment variables.")
            return []
            
        url = "https://newsapi.org/v2/everything"
        params = {
            'apiKey': self.newsapi_key,
            'q': query,
            'language': language,
            'pageSize': min(page_size, 100),
            'sortBy': 'publishedAt'
        }
        
        if from_date:
            params['from'] = from_date
        if to_date:
            params['to'] = to_date
            
        try:
            response = requests.get(url, params=params)
            response.raise_for_status()
            data = response.json()
            
            articles = []
            for article in data.get('articles', []):
                articles.append({
                    'source': article.get('source', {}).get('name', 'Unknown'),
                    'author': article.get('author', 'Unknown'),
                    'title': article.get('title', ''),
                    'description': article.get('description', ''),
                    'content': article.get('content', ''),
                    'url': article.get('url', ''),
                    'publishedAt': article.get('publishedAt', ''),
                    'urlToImage': article.get('urlToImage', ''),
                    'category': category or 'general'
                })
            return articles
            
        except Exception as e:
            st.error(f"Error fetching from NewsAPI: {str(e)}")
            return []
    
    def collect_rss_feeds(self, rss_urls: List[str]) -> List[Dict]:
        """Collect news from RSS feeds"""
        articles = []
        
        for rss_url in rss_urls:
            try:
                feed = feedparser.parse(rss_url)
                
                for entry in feed.entries:
                    # Extract content
                    content = ""
                    if hasattr(entry, 'content'):
                        content = entry.content[0].value if entry.content else ""
                    elif hasattr(entry, 'summary'):
                        content = entry.summary
                    
                    # Clean HTML content
                    soup = BeautifulSoup(content, 'html.parser')
                    clean_content = soup.get_text()
                    
                    articles.append({
                        'source': feed.feed.get('title', 'RSS Feed'),
                        'author': entry.get('author', 'Unknown'),
                        'title': entry.get('title', ''),
                        'description': entry.get('summary', ''),
                        'content': clean_content,
                        'url': entry.get('link', ''),
                        'publishedAt': entry.get('published', ''),
                        'category': 'rss'
                    })
                    
            except Exception as e:
                st.warning(f"Error parsing RSS feed {rss_url}: {str(e)}")
                continue
                
        return articles
    
    def collect_twitter_sentiment(self, query: str, count: int = 100) -> List[Dict]:
        """Collect tweets for sentiment analysis"""
        if not self.twitter_bearer_token:
            st.error("Twitter Bearer Token not found. Please set TWITTER_BEARER_TOKEN in environment variables.")
            return []
            
        try:
            client = tweepy.Client(bearer_token=self.twitter_bearer_token)
            
            tweets = tweepy.Paginator(
                client.search_recent_tweets,
                query=query,
                tweet_fields=['created_at', 'author_id', 'public_metrics'],
                max_results=min(count, 100)
            ).flatten(limit=count)
            
            articles = []
            for tweet in tweets:
                articles.append({
                    'source': 'Twitter',
                    'author': f"@{tweet.author_id}",
                    'title': tweet.text[:100] + "..." if len(tweet.text) > 100 else tweet.text,
                    'description': tweet.text,
                    'content': tweet.text,
                    'url': f"https://twitter.com/i/web/status/{tweet.id}",
                    'publishedAt': tweet.created_at.isoformat() if tweet.created_at else '',
                    'category': 'social_media',
                    'retweet_count': tweet.public_metrics.get('retweet_count', 0),
                    'like_count': tweet.public_metrics.get('like_count', 0)
                })
                
            return articles
            
        except Exception as e:
            st.error(f"Error fetching tweets: {str(e)}")
            return []
    
    def process_uploaded_file(self, uploaded_file) -> pd.DataFrame:
        """Process uploaded CSV, Excel, or JSON files"""
        try:
            file_extension = uploaded_file.name.split('.')[-1].lower()
            
            if file_extension == 'csv':
                df = pd.read_csv(uploaded_file)
            elif file_extension in ['xlsx', 'xls']:
                df = pd.read_excel(uploaded_file)
            elif file_extension == 'json':
                df = pd.read_json(uploaded_file)
            else:
                st.error("Unsupported file format. Please upload CSV, Excel, or JSON files.")
                return pd.DataFrame()
            
            # Standardize column names
            column_mapping = {
                'headline': 'title',
                'text': 'content',
                'summary': 'description',
                'date': 'publishedAt',
                'source_name': 'source',
                'author_name': 'author'
            }
            
            df = df.rename(columns=column_mapping)
            
            # Ensure required columns exist
            required_columns = ['title', 'source']
            missing_columns = [col for col in required_columns if col not in df.columns]
            
            if missing_columns:
                st.error(f"Missing required columns: {missing_columns}")
                return pd.DataFrame()
            
            # Fill missing optional columns
            optional_columns = ['author', 'description', 'content', 'url', 'publishedAt', 'category']
            for col in optional_columns:
                if col not in df.columns:
                    df[col] = ''
            
            # Add category if not present
            if 'category' not in df.columns or df['category'].isna().all():
                df['category'] = 'uploaded'
            
            return df
            
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")
            return pd.DataFrame()
    
    def collect_google_news(self, query: str, language: str = 'en', 
                           country: str = 'US', max_results: int = 100) -> List[Dict]:
        """Collect news from Google News (web scraping)"""
        try:
            from GoogleNews import GoogleNews
            
            googlenews = GoogleNews(lang=language, country=country)
            googlenews.search(query)
            googlenews.get_page(1)
            
            articles = []
            results = googlenews.results()[:max_results]
            
            for article in results:
                articles.append({
                    'source': article.get('media', 'Google News'),
                    'author': 'Unknown',
                    'title': article.get('title', ''),
                    'description': article.get('desc', ''),
                    'content': article.get('desc', ''),
                    'url': article.get('link', ''),
                    'publishedAt': article.get('date', ''),
                    'category': 'google_news'
                })
                
            return articles
            
        except Exception as e:
            st.warning(f"Google News collection failed: {str(e)}")
            return []
    
    def collect_all_sources(self, query: str, sources: List[str], 
                           language: str = 'en', country: str = 'us',
                           from_date: str = None, to_date: str = None) -> pd.DataFrame:
        """Collect news from multiple sources"""
        all_articles = []
        
        if 'newsapi' in sources:
            articles = self.collect_newsapi(query, language, country, 
                                          from_date=from_date, to_date=to_date)
            all_articles.extend(articles)
        
        if 'rss' in sources:
            # Common RSS feeds
            rss_urls = [
                'http://feeds.bbci.co.uk/news/rss.xml',
                'https://rss.cnn.com/rss/edition.rss',
                'https://feeds.reuters.com/reuters/topNews',
                'https://feeds.feedburner.com/oreilly/radar'
            ]
            articles = self.collect_rss_feeds(rss_urls)
            all_articles.extend(articles)
        
        if 'twitter' in sources:
            articles = self.collect_twitter_sentiment(query)
            all_articles.extend(articles)
        
        if 'google' in sources:
            articles = self.collect_google_news(query, language, country)
            all_articles.extend(articles)
        
        # Convert to DataFrame
        df = pd.DataFrame(all_articles)
        
        if not df.empty:
            # Clean and standardize data
            df['publishedAt'] = pd.to_datetime(df['publishedAt'], errors='coerce')
            df = df.dropna(subset=['title'])  # Remove articles without titles
            df = df.drop_duplicates(subset=['title', 'source'])  # Remove duplicates
            
        return df

# RSS Feed URLs for different categories
RSS_FEEDS = {
    'general': [
        'http://feeds.bbci.co.uk/news/rss.xml',
        'https://rss.cnn.com/rss/edition.rss',
        'https://feeds.reuters.com/reuters/topNews'
    ],
    'technology': [
        'https://feeds.feedburner.com/oreilly/radar',
        'https://techcrunch.com/feed/',
        'https://www.wired.com/feed/rss'
    ],
    'business': [
        'https://feeds.bloomberg.com/markets/news.rss',
        'https://feeds.reuters.com/news/wealth',
        'https://feeds.finance.yahoo.com/rss/2.0/headline'
    ],
    'health': [
        'https://feeds.webmd.com/rss/rss.aspx?RSSSource=RSS_PUBLIC',
        'https://www.medicalnewstoday.com/rss',
        'https://feeds.feedburner.com/medicalnewstoday'
    ]
}
