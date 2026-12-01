"""Data loading and the wine-quality model.

Everything in this file runs once, when the app starts.
"""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_FILE = "data/winequality-red.csv"

# Tasters scored each wine from 0 to 10. We call a wine "good" if it scored
# 6 or higher. With this cutoff about half the wines are good.
GOOD_THRESHOLD = 6

# The 11 lab measurements, in the same order as the data file.
FEATURES = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
    "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
    "pH", "sulphates", "alcohol",
]

# What each measurement is, with units (from the dataset documentation).
DESCRIPTIONS = {
    "fixed acidity": "Acids that don't evaporate, mostly tartaric acid (g/L).",
    "volatile acidity": "Acetic acid (g/L). At high levels it tastes like vinegar.",
    "citric acid": "Citric acid (g/L). Adds freshness in small amounts.",
    "residual sugar": "Sugar left after fermentation (g/L). All wines here are dry.",
    "chlorides": "Salt content, as sodium chloride (g/L).",
    "free sulfur dioxide": "SO2 that is still active as a preservative (mg/L).",
    "total sulfur dioxide": "Free plus bound SO2 (mg/L).",
    "density": "Density (g/mL). Depends mainly on alcohol and sugar.",
    "pH": "Acidity on the pH scale. Lower is more acidic.",
    "sulphates": "Potassium sulphate (g/L), an additive that helps produce SO2.",
    "alcohol": "Alcohol content (% by volume).",
}

# ---- Data -------------------------------------------------------------------

raw = pd.read_csv(DATA_FILE)
n_raw = len(raw)

# 240 rows are exact copies of other rows. Dropping them keeps the same wine
# from appearing in both the training and the test data.
wine = raw.drop_duplicates().reset_index(drop=True)
n_duplicates = n_raw - len(wine)

wine["good"] = (wine["quality"] >= GOOD_THRESHOLD).astype(int)

# ---- Model ------------------------------------------------------------------

X = wine[FEATURES]
y = wine["good"]

# Hold out 20% of wines to test on. stratify keeps the good/not-good mix the
# same in both parts; random_state makes the split and model repeatable.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# A random forest splits on thresholds, so features don't need scaling.
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
metrics = {
    "accuracy": accuracy_score(y_test, pred),
    # Accuracy you'd get by always guessing the more common class.
    "baseline": max(y_test.mean(), 1 - y_test.mean()),
    "precision": precision_score(y_test, pred),
    "recall": recall_score(y_test, pred),
    "n_train": len(X_train),
    "n_test": len(X_test),
    "share_good": y.mean(),
}

importance = (pd.Series(model.feature_importances_, index=FEATURES)
              .sort_values())

# ---- Checking the result ----------------------------------------------------

# Cross-validation: split the data 5 different ways, train and test each time,
# and report the average and spread. This shows whether 1 test split was lucky.
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# A simpler model to compare against. Logistic regression draws one straight
# boundary, so it needs the features on the same scale (StandardScaler).
simple_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

cv = {}
for name, est in [("Random forest", RandomForestClassifier(n_estimators=200, random_state=42)),
                  ("Logistic regression", simple_model)]:
    scores = cross_val_score(est, X, y, cv=folds, scoring="accuracy")
    cv[name] = {"mean": scores.mean(), "sd": scores.std()}

# ---- Unusual wines ----------------------------------------------------------

# 98% of real wines fall between the 1st and 99th percentile of each
# measurement. Outside that range, the model has seen very few examples.
typical_range = {f: (wine[f].quantile(0.01), wine[f].quantile(0.99))
                 for f in FEATURES}


def unusual_features(values):
    """Names of measurements outside the range where 98% of real wines fall."""
    return [f for f in FEATURES
            if not typical_range[f][0] <= values[f] <= typical_range[f][1]]

# Slider settings: the full range seen in the data, starting at the median
# (a typical wine).
slider_specs = {
    f: {"min": float(wine[f].min()), "max": float(wine[f].max()),
        "value": float(wine[f].median())}
    for f in FEATURES
}


def chance_good(values):
    """Probability that a wine with these measurements is rated 6 or higher.

    values: dict of {feature name: number}. The row is built by name, so the
    columns always line up with the training data.
    """
    row = pd.DataFrame([values])[FEATURES]
    return float(model.predict_proba(row)[0, 1])
