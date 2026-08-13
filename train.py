import pandas as pd
import joblib
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score

# 1. Load dataset
df = pd.read_csv("dataset.csv" , encoding="utf-8")  
df = df.dropna(subset=["Text", "language"])

# 2. Light cleaning
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["Text"] = df["Text"].astype(str).apply(clean_text)
df = df[df["Text"].str.len() > 0]

# 3. Split
X_train, X_test, y_train, y_test = train_test_split(
    df["Text"], df["language"], test_size=0.2, random_state=42, stratify=df["language"]
)

# 4. Pipeline: char n-gram TF-IDF + Logistic Regression
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(1, 3),
        max_features=20000,
        sublinear_tf=True
    )),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
])

# 5. Train
pipeline.fit(X_train, y_train)

# 6. Evaluate
y_pred = pipeline.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# 7. Save
joblib.dump(pipeline, "lang_detect_model.pkl")
print("Model saved to lang_detect_model.pkl")