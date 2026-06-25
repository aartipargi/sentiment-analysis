import streamlit as st
import joblib
import re
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# ---- NLTK setup (cached so downloads run only ONCE, not on every rerun) ----
@st.cache_resource
def setup_nltk():
    nltk.download('punkt')
    nltk.download('punkt_tab')
    nltk.download('stopwords')
    nltk.download('wordnet')
    nltk.download('omw-1.4')

setup_nltk()

# Keep negation words OUT of the stopword removal step.
# Must match explore_data.py exactly, or predictions won't match training.
negation_words = {"not", "no", "nor", "never", "none", "neither", "cannot"}
stop_words = set(stopwords.words('english')) - negation_words

lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    tokens = word_tokenize(text)
    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word not in stop_words and len(word) > 1
    ]
    return ' '.join(tokens)


@st.cache_resource
def load_model():
    model = joblib.load('sentiment_model.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    return model, vectorizer


model, vectorizer = load_model()

# ---- Page config ----
st.set_page_config(page_title="Sentiment Analyzer", page_icon="💬", layout="centered")

# ---- Custom CSS ----
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1.5rem 0 0.5rem 0;
    }
    .main-header h1 {
        font-size: 2.4rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .main-header p {
        color: #888;
        font-size: 1rem;
    }
    .result-card {
        padding: 1.5rem;
        border-radius: 14px;
        text-align: center;
        margin: 1rem 0;
        border: 1px solid rgba(255,255,255,0.1);
    }
    .result-emoji {
        font-size: 3rem;
        margin-bottom: 0.3rem;
    }
    .result-label {
        font-size: 1.6rem;
        font-weight: 700;
        margin: 0;
    }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        font-weight: 600;
        padding: 0.6rem 0;
    }
    div[data-testid="stMetric"] {
        background: rgba(255,255,255,0.04);
        border-radius: 10px;
        padding: 0.6rem;
    }
</style>
""", unsafe_allow_html=True)

SENTIMENT_META = {
    "Positive": {"color": "#2ecc71", "bg": "rgba(46,204,113,0.12)", "emoji": "😊"},
    "Neutral":  {"color": "#95a5a6", "bg": "rgba(149,165,166,0.12)", "emoji": "😐"},
    "Negative": {"color": "#e74c3c", "bg": "rgba(231,76,60,0.12)", "emoji": "😞"},
}

SAMPLES = [
    "This product completely exceeded my expectations, I love it!",
    "It's okay, does the job but nothing special.",
    "This is not good, I did not like it at all.",
]

# ---- Header ----
st.markdown("""
<div class="main-header">
    <h1>💬 Sentiment Analyzer</h1>
    <p>Paste any text and get an instant Positive / Neutral / Negative prediction</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["✍️ Single Text", "📂 Batch (CSV)", "ℹ️ About"])

# ================= TAB 1: Single prediction =================
with tab1:
    if "text_input" not in st.session_state:
        st.session_state.text_input = ""

    cols = st.columns(3)
    for i, sample in enumerate(SAMPLES):
        if cols[i].button(f"Try example {i+1}", use_container_width=True):
            st.session_state.text_input = sample

    user_input = st.text_area(
        "Your text",
        value=st.session_state.text_input,
        height=130,
        placeholder="e.g. This product is amazing, I love it!",
        label_visibility="collapsed"
    )

    predict_clicked = st.button("🔍 Predict Sentiment", type="primary")

    if predict_clicked:
        if user_input.strip() == "":
            st.warning("Please enter some text first.")
        else:
            cleaned = clean_text(user_input)
            vector = vectorizer.transform([cleaned])

            prediction = model.predict(vector)[0]
            probabilities = model.predict_proba(vector)[0]
            classes = model.classes_
            meta = SENTIMENT_META.get(prediction, {"color": "#3498db", "bg": "rgba(52,152,219,0.1)", "emoji": "🤔"})

            st.markdown(f"""
            <div class="result-card" style="background:{meta['bg']}; border-color:{meta['color']}55;">
                <div class="result-emoji">{meta['emoji']}</div>
                <p class="result-label" style="color:{meta['color']};">{prediction}</p>
            </div>
            """, unsafe_allow_html=True)

            prob_df = pd.DataFrame({
                "Sentiment": classes,
                "Confidence": probabilities
            }).sort_values("Confidence", ascending=False).reset_index(drop=True)

            m1, m2, m3 = st.columns(3)
            metric_cols = [m1, m2, m3]
            for i, row in prob_df.iterrows():
                metric_cols[i].metric(row["Sentiment"], f"{row['Confidence']*100:.1f}%")

            st.write("")
            st.bar_chart(prob_df.set_index("Sentiment"), color=meta["color"])

# ================= TAB 2: Batch prediction =================
with tab2:
    st.caption("Upload a CSV file with a column named **text** to classify multiple rows at once.")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)

        if 'text' not in batch_df.columns:
            st.error("CSV must contain a column named 'text'.")
        else:
            with st.spinner("Classifying..."):
                batch_df['clean_text'] = batch_df['text'].astype(str).apply(clean_text)
                vectors = vectorizer.transform(batch_df['clean_text'])
                batch_df['predicted_sentiment'] = model.predict(vectors)

            st.success(f"Classified {len(batch_df)} rows")

            counts = batch_df['predicted_sentiment'].value_counts()
            c1, c2, c3 = st.columns(3)
            c1.metric("😊 Positive", int(counts.get("Positive", 0)))
            c2.metric("😐 Neutral", int(counts.get("Neutral", 0)))
            c3.metric("😞 Negative", int(counts.get("Negative", 0)))

            st.dataframe(batch_df[['text', 'predicted_sentiment']], use_container_width=True)

            csv_output = batch_df[['text', 'predicted_sentiment']].to_csv(index=False)
            st.download_button(
                "⬇️ Download Results as CSV",
                data=csv_output,
                file_name="sentiment_predictions.csv",
                mime="text/csv",
                use_container_width=True
            )

# ================= TAB 3: About =================
with tab3:
    st.markdown("""
    **How it works:**
    1. Text is cleaned (lowercased, URLs/special characters removed, lemmatized)
    2. Cleaned text is converted into TF-IDF features
    3. A Logistic Regression model predicts the sentiment class
    4. Confidence scores are shown for all three classes

    **Model:** Logistic Regression + TF-IDF (1-2 grams, top 5000 features)
    """)