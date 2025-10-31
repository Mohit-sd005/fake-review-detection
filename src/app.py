import streamlit as st
import joblib
import numpy as np
import os

@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), "..", "models", "fake_review_model.joblib")
    model = joblib.load(model_path)
    return model

def top_influential_terms(model, text, topn=5):
    tfidf = model.named_steps['tfidf']
    clf = model.named_steps['clf']
    vect = tfidf.transform([text])
    feature_names = np.array(tfidf.get_feature_names_out())
    coefs = clf.coef_[0]
    contrib = vect.toarray()[0] * coefs
    top_idx = np.argsort(contrib)[-topn:][::-1]
    return list(zip(feature_names[top_idx], contrib[top_idx]))

def main():
    st.set_page_config(page_title="Fake Review Detector", layout="centered")
    st.title("Fake Review Detector — Simple Demo")
    st.write("Paste a review below to get a *fake score* (percentage). No signup required.")

    model = load_model()
    review = st.text_area("Enter review text", height=200)

    if st.button("Evaluate"):
        if not review.strip():
            st.warning("Please enter some text.")
        else:
            proba = model.predict_proba([review])[0][1]
            fake_pct = round(float(proba) * 100, 2)
            st.metric("Fake score", f"{fake_pct}%")
            label = "Likely Fake / Suspicious" if proba >= 0.5 else "Likely Genuine"
            st.write("Prediction:", label)
            terms = top_influential_terms(model, review, topn=6)
            if terms:
                st.write("Top words influencing prediction (word — contribution):")
                for w, c in terms:
                    st.write(f"- {w} ({c:.4f})")
            st.write("Raw probability:", proba)

if __name__ == "__main__":
    main()
