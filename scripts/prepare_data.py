# scripts/prepare_data.py
import pandas as pd
from sklearn.model_selection import train_test_split
import os

def load_data():
    # Example: replace with your dataset path
    df = pd.read_csv("data/imdb_reviews.csv")
    df = df.dropna(subset=["review", "sentiment"])
    return df

def main():
    os.makedirs("data/processed", exist_ok=True)

    df = load_data()
    X = df["review"].astype(str)
    y = df["sentiment"].map({"positive": 1, "negative": 0})  # binary labels

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Save splits
    pd.DataFrame({"review": X_train, "sentiment": y_train}).to_csv(
        "data/processed/train.csv", index=False
    )
    pd.DataFrame({"review": X_test, "sentiment": y_test}).to_csv(
        "data/processed/test.csv", index=False
    )

    print("✅ Data prepared and saved in data/processed/")

if __name__ == "__main__":
    main()
