import streamlit as st
import joblib
import pandas as pd

# Load trained model and vectorizer
model = joblib.load("model/sentiment_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

st.set_page_config(
    page_title="AI Review Intelligence Tool",
    layout="centered"
)

st.title("🛒 AI Product Review Intelligence Tool")
st.write("Analyze customer reviews and extract actionable insights")

# Single review analysis
st.subheader("🔍 Single Review Analysis")
input_text = st.text_area("Paste Product Review")

if st.button("Analyze Review"):
    if input_text.strip() == "":
        st.warning("Please enter a review")
    else:
        vec = vectorizer.transform([input_text])
        prediction = model.predict(vec)[0]
        confidence = model.predict_proba(vec).max() * 100

        if prediction == "positive":
            st.success(f"✅ Positive Review ({confidence:.2f}%)")
        else:
            st.error(f"❌ Negative Review ({confidence:.2f}%)")

st.divider()

# Bulk review analysis
st.subheader("📊 Bulk Review Analysis")
uploaded_file = st.file_uploader("Upload Reviews CSV", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    if "review" not in df.columns:
        st.error("CSV must contain a 'review' column")
    else:
        vectors = vectorizer.transform(df["review"])
        df["sentiment"] = model.predict(vectors)

        st.dataframe(df)

        pos_pct = (df["sentiment"] == "positive").mean() * 100
        neg_pct = (df["sentiment"] == "negative").mean() * 100

        st.metric("Positive %", f"{pos_pct:.2f}%")
        st.metric("Negative %", f"{neg_pct:.2f}%")
