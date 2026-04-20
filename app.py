import streamlit as st
import pandas as pd
import time
import torch
from transformers import pipeline
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
import utils
from wordcloud import WordCloud
import matplotlib.pyplot as plt

st.set_page_config(page_title="YouTube Sentiment Analyzer", layout="wide")
st.title("🎥 YouTube Comments Sentiment Analysis")
st.markdown("**RoBERTa (BERT) Model + GPU Acceleration** | Dataset by Amaan Poonawala")

# --------------------- GPU Setup ---------------------
device = 0 if torch.cuda.is_available() else -1
device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

st.sidebar.success(f"🚀 Running on: **{device_name}** (CUDA 11.8)")

# --------------------- Load Model on GPU ---------------------
@st.cache_resource
def load_model():
    return pipeline(
        "sentiment-analysis",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest",
        device=device,           # 0 = GPU
        return_all_scores=True,
        batch_size=8             # Smaller batch for 4GB VRAM
    )

classifier = load_model()

# --------------------- Load Data ---------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/youtube_comments_cleaned.csv")
    return df

df = load_data()

st.sidebar.info(f"Total comments in dataset: {len(df):,}")

# --------------------- Settings ---------------------
st.sidebar.header("Analysis Settings")
sample_size = st.sidebar.slider("Sample size for analysis", 2000, 40000, 6000, step=1000)
run_evaluation = st.sidebar.checkbox("Run BERT Model Evaluation", value=True)

if run_evaluation:
    analysis_df = df.sample(n=min(sample_size, len(df)), random_state=42).copy()
else:
    analysis_df = df.sample(n=min(8000, len(df)), random_state=42).copy()

# Preprocessing
start_time = time.time()
analysis_df['clean_comment'] = analysis_df['CommentText'].apply(utils.clean_text)

# --------------------- KPIs ---------------------
st.header("📊 Key Performance Indicators")

col1, col2, col3, col4 = st.columns(4)
total = len(analysis_df)
pos = (analysis_df['Sentiment'] == 'Positive').mean() * 100
neg = (analysis_df['Sentiment'] == 'Negative').mean() * 100
neu = (analysis_df['Sentiment'] == 'Neutral').mean() * 100

col1.metric("Total Comments Analyzed", f"{total:,}")
col2.metric("Positive", f"{pos:.1f}%")
col3.metric("Negative", f"{neg:.1f}%")
col4.metric("Neutral", f"{neu:.1f}%")

# --------------------- BERT Evaluation (GPU) ---------------------
st.subheader("🤖 BERT Model Performance")

if run_evaluation:
    eval_size = min(1000, len(analysis_df))   # Safe for 4GB VRAM
    
    with st.spinner(f"Running RoBERTa inference on {eval_size} comments using {device_name}..."):
        texts = analysis_df['CommentText'].head(eval_size).tolist()
        
        label_map = {"positive": "Positive", "negative": "Negative", "neutral": "Neutral"}
        
        results = classifier(texts, truncation=True, max_length=512)
        preds_raw = [max(res, key=lambda x: x['score'])['label'] for res in results]
        preds = [label_map.get(p.lower(), "Neutral") for p in preds_raw]
        
        true_labels = analysis_df['Sentiment'].head(eval_size).tolist()
        
        accuracy = accuracy_score(true_labels, preds)
        precision, recall, f1, _ = precision_recall_fscore_support(true_labels, preds, average='weighted', zero_division=0)
        
        st.success(f"✅ Evaluation Completed on {device_name}!")
        st.write(f"**Accuracy**: {accuracy:.1%} | **Precision**: {precision:.1%} | **Recall**: {recall:.1%} | **F1-Score**: {f1:.1%}")
        
        report_df = pd.DataFrame(classification_report(true_labels, preds, output_dict=True)).transpose().round(3)
        st.dataframe(report_df)
else:
    st.info("Check 'Run BERT Model Evaluation' in sidebar to see model performance.")

processing_time = time.time() - start_time
st.caption(f"⏱️ Total Processing Time: **{processing_time:.2f} seconds** on {device_name}")

# --------------------- Top Keywords & Word Clouds ---------------------
st.header("🔤 Top Keywords & Word Clouds")

tab1, tab2, tab3 = st.tabs(["Overall Keywords", "Per Sentiment", "Word Clouds"])

with tab1:
    top_keywords = utils.get_top_keywords(analysis_df)
    st.write("**Top 20 Overall Keywords**")
    st.bar_chart({word: count for word, count in top_keywords[:20]})

with tab2:
    per_sent = utils.get_top_keywords_per_sentiment(analysis_df)
    for sent, words in per_sent.items():
        st.write(f"**{sent} - Top 15 Keywords**")
        st.bar_chart({word: count for word, count in words[:15]})

with tab3:
    colA, colB, colC = st.columns(3)
    for i, sentiment in enumerate(['Positive', 'Negative', 'Neutral']):
        text = ' '.join(analysis_df[analysis_df['Sentiment'] == sentiment]['clean_comment'].dropna())
        if text:
            wc = WordCloud(width=800, height=400, background_color='white', max_words=150).generate(text)
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.imshow(wc)
            ax.axis('off')
            ax.set_title(f"{sentiment} Word Cloud")
            if i == 0:
                colA.pyplot(fig)
            elif i == 1:
                colB.pyplot(fig)
            else:
                colC.pyplot(fig)

# --------------------- Live Prediction ---------------------
st.header("🔮 Live Sentiment Prediction")
user_input = st.text_area("Paste YouTube comments (one per line):", height=150)

if st.button("Analyze with BERT"):
    if user_input.strip():
        comments = [line.strip() for line in user_input.split("\n") if line.strip()]
        with st.spinner(f"Analyzing on {device_name}..."):
            results = classifier(comments, truncation=True, max_length=512)
        for comment, res in zip(comments, results):
            top = max(res, key=lambda x: x['score'])
            label = top['label'].capitalize()
            score = top['score']
            emoji = "🟢" if label == "Positive" else "🔴" if label == "Negative" else "⚪"
            st.write(f"{emoji} **{label}** ({score:.1%}) → {comment[:120]}...")

st.caption("Project KPIs: Total Comments | Sentiment % | Accuracy | Precision | Recall | F1 | Top Keywords | Processing Time")