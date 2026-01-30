# scripts/evaluate.py
import pandas as pd
import joblib, pickle
from sklearn.metrics import classification_report, confusion_matrix

def main():
    test = pd.read_csv("data/processed/test.csv")
    X_test, y_test = test["review"], test["sentiment"]

    # Load model + vectorizer
    with open("models/tfidf.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    model = joblib.load("models/lr.pkl")

    X_test_vec = vectorizer.transform(X_test)
    y_pred = model.predict(X_test_vec)

    print("✅ Evaluation Results")
    print(classification_report(y_test, y_pred, digits=3))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

if __name__ == "__main__":
    main()
