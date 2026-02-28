import joblib
import pandas as pd
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score

MODEL_PATH = "model.joblib"

def load_and_prepare_data():
    # NOTE: seaborn.load_dataset("titanic") downloads the dataset.
    # That's fine for training locally. The Streamlit app will NOT use seaborn.
    df = sns.load_dataset("titanic")
    df = df[["survived", "age", "pclass", "sex"]].copy()

    age_median = float(df["age"].median())
    df["age"] = df["age"].fillna(age_median)
    df["sex"] = df["sex"].map({"male": 0, "female": 1})

    X = df[["age", "pclass", "sex"]]
    y = df["survived"]
    return X, y, age_median

def train():
    X, y, age_median = load_and_prepare_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = DecisionTreeClassifier(
        max_depth=4,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = float(accuracy_score(y_test, preds))
    f1 = float(f1_score(y_test, preds))

    artifact = {
        "model": model,
        "age_median": age_median,
        "feature_names": list(X.columns),
        "metrics": {"accuracy": acc, "f1": f1},
    }

    joblib.dump(artifact, MODEL_PATH)
    print(f"Saved model artifact to: {MODEL_PATH}")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1 Score:  {f1:.4f}")

if __name__ == "__main__":
    train()