"""Train the delay model on the REAL Amazon Delivery dataset (Kaggle).

Put the file here:   data/raw/amazon_delivery.csv
Run (project folder): python src/train_real.py
Optional:             python src/train_real.py --data path/to/file.csv

Outputs (same names the app and API already read):
  data/processed/clean_data.csv, train.csv, test.csv
  models/best_model.joblib
  reports/model_comparison.csv, best_params.json, final_metrics.json
  reports/feature_options.json   (real category values for the app's dropdowns)
  reports/delay_rule.json        (how "delayed" was defined)
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
NUMERIC = ["distance_km", "agent_age", "agent_rating", "order_hour", "order_weekday"]
CATEGORICAL = ["weather", "traffic", "vehicle", "area", "category"]
FEATURES = NUMERIC + CATEGORICAL
SEED = 42
DELAY_QUANTILE = 0.75   # slower than 75% of deliveries of a similar distance = delayed
DISTANCE_BINS = 5

# column name in the Kaggle file (lower-case) -> our name
RENAME = {
    "agent_age": "agent_age", "agent_rating": "agent_rating",
    "store_latitude": "store_lat", "store_longitude": "store_lon",
    "drop_latitude": "drop_lat", "drop_longitude": "drop_lon",
    "order_date": "order_date", "order_time": "order_time",
    "weather": "weather", "traffic": "traffic", "vehicle": "vehicle",
    "area": "area", "category": "category", "delivery_time": "delivery_time",
}


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def load_and_clean(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    raw.columns = [c.strip().lower() for c in raw.columns]
    missing = [c for c in RENAME if c not in raw.columns]
    if missing:
        raise SystemExit(f"These columns are missing from the file: {missing}\nFound: {list(raw.columns)}")
    df = raw[list(RENAME)].rename(columns=RENAME)
    n0 = len(df)

    for col in ["agent_age", "agent_rating", "store_lat", "store_lon", "drop_lat", "drop_lon", "delivery_time"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["weather", "traffic", "vehicle", "area", "category"]:
        df[col] = df[col].astype("string").str.strip().str.title()
        df.loc[df[col].str.lower().isin(["nan", "none", ""]), col] = pd.NA

    # bad values -> missing (they get imputed later), impossible rows -> dropped
    df.loc[~df["agent_age"].between(18, 70), "agent_age"] = np.nan
    df.loc[~df["agent_rating"].between(1, 5), "agent_rating"] = np.nan
    df = df.dropna(subset=["delivery_time", "store_lat", "store_lon", "drop_lat", "drop_lon"])
    df = df[(df["delivery_time"] > 0) & (df[["store_lat", "store_lon"]].abs().sum(axis=1) > 0)]

    df["distance_km"] = haversine_km(df["store_lat"], df["store_lon"], df["drop_lat"], df["drop_lon"]).round(2)
    df = df[(df["distance_km"] >= 0.1) & (df["distance_km"] <= 100)]

    dt = pd.to_datetime(df["order_date"], errors="coerce", format="mixed", dayfirst=True)
    df["order_weekday"] = dt.dt.weekday
    df["order_hour"] = pd.to_datetime(df["order_time"].astype("string"), errors="coerce", format="mixed").dt.hour
    df[CATEGORICAL] = df[CATEGORICAL].astype(object).where(df[CATEGORICAL].notna(), np.nan)  # sklearn-friendly missing
    df = df.drop_duplicates()
    print(f"Rows: {n0} raw -> {len(df)} after cleaning")
    return df.reset_index(drop=True)


def add_delay_label(df: pd.DataFrame):
    """delayed = took longer than 75% of deliveries of a similar distance."""
    bins = pd.qcut(df["distance_km"], DISTANCE_BINS, duplicates="drop")
    thresholds = df.groupby(bins, observed=True)["delivery_time"].quantile(DELAY_QUANTILE)
    df["delayed"] = (df["delivery_time"] > bins.map(thresholds).astype(float)).astype(int)
    rule = {
        "definition": f"delayed = delivery_time above the {int(DELAY_QUANTILE * 100)}th percentile "
                      f"for deliveries in the same distance band ({DISTANCE_BINS} bands)",
        "bands": [{"from_km": float(i.left), "to_km": float(i.right), "delay_after_min": float(v)}
                  for i, v in thresholds.items()],
    }
    return df, rule


def build_pipeline(model):
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "raw" / "amazon_delivery.csv"))
    args = ap.parse_args()
    path = Path(args.data)
    if not path.exists():
        raise SystemExit(f"File not found: {path}\nDownload amazon_delivery.csv from Kaggle into data/raw/")

    df = load_and_clean(path)
    df, rule = add_delay_label(df)
    print(f"Delayed share: {df['delayed'].mean():.1%}")

    (ROOT / "data" / "processed").mkdir(parents=True, exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    keep = FEATURES + ["delivery_time", "delayed"]
    df[keep].to_csv(ROOT / "data" / "processed" / "clean_data.csv", index=False)

    X, y = df[FEATURES], df["delayed"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    pd.concat([X_tr, y_tr], axis=1).to_csv(ROOT / "data" / "processed" / "train.csv", index=False)
    extras = ["store_lat", "store_lon", "drop_lat", "drop_lon", "delivery_time"]   # not used for training
    pd.concat([X_te, y_te, df.loc[X_te.index, extras]], axis=1).to_csv(ROOT / "data" / "processed" / "test.csv", index=False)

    # Step 5: compare 4 models
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, n_jobs=-1, class_weight="balanced", random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
    }
    rows = []
    for name, m in candidates.items():
        pipe = build_pipeline(m).fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)
        rows.append({"model": name, "accuracy": accuracy_score(y_te, pred), "precision": precision_score(y_te, pred),
                     "recall": recall_score(y_te, pred), "f1": f1_score(y_te, pred), "roc_auc": roc_auc_score(y_te, proba)})
        print(f"  {name:20s} AUC={rows[-1]['roc_auc']:.3f}  F1={rows[-1]['f1']:.3f}")
    comp = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    comp.to_csv(ROOT / "reports" / "model_comparison.csv", index=False)
    best_name = comp.iloc[0]["model"]

    # Step 6: tune the best model
    grids = {
        "Logistic Regression": {"model__C": [0.1, 1, 10]},
        "Decision Tree": {"model__max_depth": [5, 8, 12], "model__min_samples_leaf": [5, 20]},
        "Random Forest": {"model__max_depth": [10, 16, None], "model__min_samples_leaf": [1, 5]},
        "Gradient Boosting": {"model__n_estimators": [150, 300], "model__learning_rate": [0.05, 0.1], "model__max_depth": [3, 4]},
    }
    search = GridSearchCV(build_pipeline(candidates[best_name]), grids[best_name], cv=3, scoring="roc_auc", n_jobs=-1)
    search.fit(X_tr, y_tr)
    best = search.best_estimator_

    # Step 7: evaluate on unseen data
    proba = best.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {"accuracy": accuracy_score(y_te, pred), "precision": precision_score(y_te, pred),
               "recall": recall_score(y_te, pred), "f1": f1_score(y_te, pred), "roc_auc": roc_auc_score(y_te, proba)}
    print(f"Best: {best_name} {search.best_params_}")
    print({k: round(v, 3) for k, v in metrics.items()})

    joblib.dump(best, ROOT / "models" / "best_model.joblib")
    (ROOT / "reports" / "final_metrics.json").write_text(json.dumps(metrics, indent=2))
    params = {"model": best_name, **{k.replace("model__", ""): v for k, v in search.best_params_.items()},
              "train_rows": int(len(X_tr)), "test_rows": int(len(X_te)), "data_source": "Amazon Delivery Dataset (Kaggle)"}
    (ROOT / "reports" / "best_params.json").write_text(json.dumps(params, indent=2, default=str))
    options = {c: sorted(df[c].dropna().unique().tolist()) for c in CATEGORICAL}
    options["distance_km_max"] = float(df["distance_km"].quantile(0.99))
    (ROOT / "reports" / "feature_options.json").write_text(json.dumps(options, indent=2))
    (ROOT / "reports" / "delay_rule.json").write_text(json.dumps(rule, indent=2))
    print("Saved model and reports.")


if __name__ == "__main__":
    main()