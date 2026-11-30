# Yelp Sentiment Enterprise Dashboard

An interactive Streamlit application that performs sentiment classification and visual analytics on Yelp review data using NLP preprocessing, TF-IDF vectorization, and Logistic Regression.

## Key Features
- **Automated Dataset Loading:** Fetches Yelp review data (`yelp.csv`) and converts star ratings into three sentiment classes:
  - **Negative:** `1–2` stars
  - **Neutral:** `3` stars
  - **Positive:** `4–5` stars
- **Text Preprocessing & Feature Engineering:** Cleans text (lowercasing, URL/HTML/punctuation/digit removal, tokenization, stopword removal, and WordNet lemmatization) and extracts unigram and bigram TF-IDF features (`max_features=5000`).
- **Model Training & Evaluation:** Trains a `LogisticRegression` classifier (`max_iter=1000`) and displays a sentiment distribution chart, confusion matrix heatmap, classification report, and overall accuracy.
- **Interactive Live Prediction:** Lets users enter custom reviews to predict sentiment in real time with a `0.35` probability threshold for neutral predictions and confidence scores across all classes.

## Repository Contents
- `sentiment_analysis.py` *(update to match your exact `.py` filename)* – Main Streamlit dashboard script.
- `final code.txt` – Original text version of the project code.

## Tech Stack & Libraries
- **App Framework:** Streamlit
- **Data & Visualization:** Pandas, Plotly Express, Seaborn, Matplotlib
- **NLP & Machine Learning:** NLTK, Scikit-learn

## How to Run Locally
1. Install the required packages:
   ```bash
   pip install streamlit pandas plotly seaborn matplotlib nltk scikit-learn
   ## UML Diagrams

### System Architecture
![System Architecture](SystemArchitecture.png)

### Use Case Diagram
![Use Case Diagram](Usecase%20diagram.png)

### Activity Diagram
![Activity Diagram](Activity%20Diagram.png)

### Sequence Diagram
![Sequence Diagram](Sequence%20Diagram%20(2).png)

### Class Diagram
![Class Diagram](Class%20Diagram.png)

### Entity Diagram
![Entity Diagram](Entity%20Diagram.png)

---

## Output Screenshots

### Data Visualization
![Visualization](Visualisation.jpeg)

### Classification Report & Metrics
![Classification Report](classification_report.jpeg)

### Positive Sentiment Prediction
![Positive Prediction](Positive.jpeg)

### Negative Sentiment Prediction
![Negative Prediction](Negative.jpeg)

### Live Prediction Interface
![Neutral Prediction](live_pre.jpeg)
