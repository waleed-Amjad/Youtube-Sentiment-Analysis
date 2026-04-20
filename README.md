# 🎥 YouTube Comments Sentiment Analysis

**A powerful sentiment analysis tool that classifies YouTube comments into Positive, Negative, and Neutral categories using state-of-the-art Transformer models.**

This project performs end-to-end sentiment analysis on real-world YouTube comments using the **YouTube Comments Sentiment Dataset** (by Amaan Poonawala). It features a clean, interactive **Streamlit web application** that displays key insights and allows live prediction on new comments.

---

### ✨ Key Features

- **Deep Learning Model**: Uses **RoBERTa** (twitter-roberta-base-sentiment-latest) from Hugging Face for high-accuracy sentiment classification
- **Interactive Streamlit Dashboard** with GPU acceleration support
- **Complete KPI Dashboard**:
  - Total Comments Analyzed
  - Positive / Negative / Neutral Sentiment Percentages
  - Model Accuracy, Precision, Recall, and F1-Score
  - Top Frequent Keywords (overall + per sentiment class)
  - Processing Time tracking
- **Beautiful Visualizations**: Word clouds and bar charts for each sentiment
- **Live Prediction**: Paste any YouTube comments and get instant sentiment analysis
- **Efficient Preprocessing**: Tokenization, stop-word removal, text cleaning using NLTK

---

### 🛠️ Tech Stack

- **Backend**: Python, Transformers (Hugging Face), PyTorch
- **Frontend**: Streamlit
- **Data Processing**: pandas, scikit-learn, NLTK
- **Visualization**: Matplotlib, Seaborn, WordCloud
- **Deployment Ready**: Easy to run locally or deploy on Streamlit Cloud

---

### 📊 Dataset

- **YouTube Comments Sentiment Dataset** by Amaan Poonawala (Kaggle)
- Contains real YouTube comments labeled as Positive, Negative, or Neutral
- Suitable for understanding audience opinions and engagement patterns

---

### 🚀 How to Run

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/youtube-sentiment-analysis.git
cd youtube-sentiment-analysis

# 2. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate    # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download NLTK data
python -m nltk.downloader stopwords punkt

# 5. Place the dataset
# Put youtube_comments_cleaned.csv inside the "data/" folder

# 6. Run the app
streamlit run app.py