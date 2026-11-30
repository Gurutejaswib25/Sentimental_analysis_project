```python
import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd
import plotly.express as px
import seaborn as sns
import re
import string

# NLP and ML
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# --- PAGE CONFIG ---
st.set_page_config(page_title="Yelp Sentiment Dashboard", layout="wide")

# --- NLTK SETUP ---
@st.cache_resource
def setup_nltk():
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)

setup_nltk()

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|<.*?>', '', text)
    text = re.sub(f"[{re.escape(string.punctuation)}0-9]", "", text)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    return " ".join([lemmatizer.lemmatize(w) for w in tokens if w not in stop_words])

# --- APP UI ---
st.title("📊 Yelp Sentiment Enterprise Dashboard")
st.markdown(
    "This application analyzes the **Yelp Academic Dataset** using "
    "**Logistic Regression** and **TF-IDF Vectorization**."
)

# --- DATA LOADING ---
@st.cache_data
def get_default_data():
    url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/yelp.csv"
    df = pd.read_csv(url)

    def categorize_stars(stars):
        if stars <= 2:
            return 'negative'
        elif stars == 3:
            return 'neutral'
        else:
            return 'positive'

    df['label'] = df['stars'].apply(categorize_stars)
    return df[['text', 'label']]

df = get_default_data()

# --- SIDEBAR ---
st.sidebar.header("Model Controls")
st.sidebar.info(f"Connected to Yelp Dataset: {len(df)} reviews")

# --- MAIN ANALYSIS ---
if st.sidebar.button("🚀 Run Full Analysis"):
    with st.spinner("Analyzing Yelp reviews..."):
        # 1. Preprocess
        df['cleaned_text'] = df['text'].apply(preprocess_text)

        # 2. Vectorization
        tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        X = tfidf.fit_transform(df['cleaned_text'])
        y = df['label']

        # 3. Train Model
        model = LogisticRegression(max_iter=1000)
        model.fit(X, y)

        st.session_state['model'] = model
        st.session_state['tfidf'] = tfidf
        st.session_state['trained'] = True

        # --- VISUAL DASHBOARD ---
        st.header("📈 Data Insights & Model Metrics")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Sentiment Distribution")
            fig_pie = px.pie(
                df,
                names='label',
                hole=0.4,
                color_discrete_map={
                    'positive': '#00CC96',
                    'neutral': '#636EFA',
                    'negative': '#EF553B'
                }
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with col2:
            st.subheader("Confusion Matrix")
            y_pred = model.predict(X)
            cm = confusion_matrix(y, y_pred)

            fig_cm, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(
                cm,
                annot=True,
                fmt='d',
                cmap='YlGnBu',
                xticklabels=model.classes_,
                yticklabels=model.classes_
            )
            plt.xlabel("Predicted")
            plt.ylabel("Actual")
            st.pyplot(fig_cm)

        # --- CLASSIFICATION REPORT ---
        st.divider()
        report = classification_report(y, y_pred, output_dict=True)
        report_df = pd.DataFrame(report).transpose().round(2)

        st.markdown(
            "<h2 style='color:black; font-weight:bold;'>📝 Classification Report</h2>",
            unsafe_allow_html=True
        )

        st.markdown("""
        <style>
        table { color:black; width:100%; border-collapse:collapse; }
        th { font-weight:bold; text-align:center; border-bottom:2px solid black; }
        td { text-align:center; padding:6px; }
        </style>
        """, unsafe_allow_html=True)

        st.markdown(report_df.iloc[:-3].to_html(index=True), unsafe_allow_html=True)

        accuracy = accuracy_score(y, y_pred)
        st.markdown(
            f"<h3 style='color:black; font-weight:bold;'>Overall Accuracy</h3>"
            f"<p style='color:black; font-size:16px;'><b>{accuracy:.2f}</b></p>",
            unsafe_allow_html=True
        )

# --- LIVE PREDICTION (NEUTRAL ENABLED) ---
if st.session_state.get('trained'):
    st.divider()
    st.header("✨ Live Prediction")

    user_input = st.text_input(
        "Enter a review to test the model:",
        "The food was okay and the service was average."
    )

    if user_input:
        cleaned = preprocess_text(user_input)
        vec = st.session_state['tfidf'].transform([cleaned])

        probs = st.session_state['model'].predict_proba(vec)[0]
        classes = st.session_state['model'].classes_

        prob_dict = dict(zip(classes, probs))

        # --- NEUTRAL FRIENDLY LOGIC ---
        if prob_dict.get("neutral", 0) >= 0.35:
            final_prediction = "neutral"
        else:
            final_prediction = max(prob_dict, key=prob_dict.get)

        if final_prediction == "positive":
            st.success(f"Prediction: {final_prediction.upper()}")
        elif final_prediction == "negative":
            st.error(f"Prediction: {final_prediction.upper()}")
        else:
            st.warning(f"Prediction: {final_prediction.upper()}")

        # Show confidence
        st.caption(
            f"Confidence → "
            f"Positive: {prob_dict.get('positive',0):.2f} | "
            f"Neutral: {prob_dict.get('neutral',0):.2f} | "
            f"Negative: {prob_dict.get('negative',0):.2f}"
        )

else:
    st.warning("Click **Run Full Analysis** in the sidebar to train the model.")
```