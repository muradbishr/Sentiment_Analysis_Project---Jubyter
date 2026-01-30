# scripts/train_pipeline.py
import pandas as pd
import joblib, pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

def main():
    os.makedirs("models", exist_ok=True)

    train = pd.read_csv("data/processed/train.csv")
    X_train, y_train = train["review"], train["sentiment"]

    # TF-IDF vectorizer
    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)

    # Logistic Regression model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    # Save vectorizer + model
    with open("models/tfidf.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    joblib.dump(model, "models/lr.pkl")

    print("✅ Model and vectorizer trained and saved in models/")

if __name__ == "__main__":
    main()
