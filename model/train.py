from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = Path("data/diabetic_data.csv")
MODEL_PATH = Path("model/model.pkl")

TARGET_COL = "readmitted"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    # ---- Missing value cleanup ----
    # diabetic_data commonly uses "?" for missing values
    df = df.replace(["?", ""], np.nan)

    # IMPORTANT: Convert any pandas missing (pd.NA) to real np.nan for sklearn compatibility
    # This avoids: TypeError: boolean value of NA is ambiguous
    df = df.astype("object").where(df.astype("object").notna(), np.nan)

    # Drop rows with missing target (if any)
    df = df.dropna(subset=[TARGET_COL])

    # ---- Target mapping (3-class -> binary) ----
    # 1 = Readmitted (<30 or >30)
    # 0 = Not readmitted (NO)
    y_raw = df[TARGET_COL].astype(str).str.strip().str.upper()
    y = y_raw.map({"NO": 0, ">30": 1, "<30": 1})

    if y.isna().any():
        raise ValueError(
            f"Unexpected target values in '{TARGET_COL}': {sorted(y_raw.unique())}"
        )

    # ---- Features ----
    X = df.drop(columns=[TARGET_COL])

    # Extra safety: ensure no pd.NA remains
    X = X.replace({pd.NA: np.nan})

    # Identify numeric vs categorical columns
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    model = LogisticRegression(max_iter=3000)

    clf = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )

    # Split with stratify to keep class balance stable
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf.fit(X_train, y_train)

    # ---- Evaluation ----
    y_proba = clf.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred))

    try:
        auc = roc_auc_score(y_test, y_proba)
        print(f"ROC-AUC: {auc:.4f}")
    except Exception:
        pass

    # ---- Save pipeline ----
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, MODEL_PATH)
    print(f"\nSaved pipeline model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
