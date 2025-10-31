import pandas as pd
import re, os
import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score
import joblib
from io import StringIO

STOPWORDS = set(stopwords.words('english'))

def clean_text(s):
    if pd.isna(s):
        return ""
    s = str(s).lower()
    s = re.sub(r'http\S+', '', s)
    s = re.sub(r'[^a-z0-9\s]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    tokens = [w for w in s.split() if w not in STOPWORDS]
    return " ".join(tokens)

def robust_read_csv(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV not found at: {path}")
    encodings = ['utf-8', 'utf-8-sig', 'latin1', 'cp1252']
    with open(path, 'rb') as f:
        raw = f.read()
    for enc in encodings:
        try:
            text = raw.decode(enc)
            df = pd.read_csv(StringIO(text))
            print(f"Loaded CSV using encoding: {enc}")
            return df
        except Exception as e:
            print(f"Encoding {enc} failed: {e}")
    # Last resort
    text = raw.decode('utf-8', errors='replace')
    df = pd.read_csv(StringIO(text))
    print("Loaded CSV using utf-8 with errors='replace'")
    return df

def main():
    csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "final_dataset.csv")
    df = robust_read_csv(csv_path)

    # Combine text columns
    text_col = 'review_bold' if 'review_bold' in df.columns else 'review'
    df['text'] = df[text_col].fillna('') + ' ' + df.get('review', '').fillna('')
    df['text'] = df['text'].apply(clean_text)

    # Heuristic labeling
    df['ratings'] = pd.to_numeric(df.get('ratings', 5), errors='coerce').fillna(5)
    df['verified'] = pd.to_numeric(df.get('verified', 0), errors='coerce').fillna(0)
    df['most_rev'] = pd.to_numeric(df.get('most_rev', 0), errors='coerce').fillna(0)
    df['helpful'] = pd.to_numeric(df.get('helpful', 0), errors='coerce').fillna(0)

    df['label'] = 0
    df.loc[(df['ratings'] >= 4) & (df['most_rev'] >= 5) & (df['helpful'] <= 1), 'label'] = 1
    df.loc[(df['verified'] == 0) & (df['most_rev'] >= 10), 'label'] = 1

    df = df[df['text'].str.strip() != ''].reset_index(drop=True)

    X = df['text']
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=20000, ngram_range=(1,2))),
        ('clf', LogisticRegression(max_iter=1000))
    ])

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    probs = pipeline.predict_proba(X_test)[:,1]
    print(classification_report(y_test, preds))
    if len(set(y_test)) > 1:
        print("AUC:", roc_auc_score(y_test, probs))

    model_path = os.path.join(os.path.dirname(__file__), "..", "models", "fake_review_model.joblib")
    joblib.dump(pipeline, model_path)
    print(f"Saved model to {model_path}")

if __name__ == "__main__":
    main()
