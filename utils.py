import re
import nltk
from nltk.corpus import stopwords
from collections import Counter
import time
import pandas as pd

nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)          # keep only letters
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = [word for word in text.split() if word not in stop_words and len(word) > 2]
    return ' '.join(tokens)

def get_top_keywords(df, n=20):
    all_text = ' '.join(df['clean_comment'].dropna())
    words = all_text.split()
    return Counter(words).most_common(n)

def get_top_keywords_per_sentiment(df, n=15):
    return {
        sentiment: get_top_keywords(df[df['Sentiment'] == sentiment], n)
        for sentiment in ['Positive', 'Negative', 'Neutral']
    }