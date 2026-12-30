"""Step 4: tune logistic regression and random forest with 5-fold
cross-validation on TRAINING data. The test set is not touched here."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_predict)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

train = pd.read_csv("data/train.csv")
y = train["Target"]

# Number codes that are really categories
categorical = [
    "Marital status", "Application mode", "Course", "Previous qualification",
    "Nacionality", "Mother's qualification", "Father's qualification",
    "Mother's occupation", "Father's occupation",
]
money = ["Tuition fees up to date", "Debtor"]  # recording time is uncertain
first_sem = [c for c in train.columns if "1st sem" in c]
# Enrolment features: everything except the target and semester results
enrolment = [c for c in train.columns if c != "Target" and "sem" not in c]
no_money = [c for c in enrolment if c not in money]

versions = {
    "Enrolment, no fee/debtor": no_money,
    "Enrolment, with fee/debtor": enrolment,
    "+ 1st sem, no fee/debtor": no_money + first_sem,
    "+ 1st sem, with fee/debtor": enrolment + first_sem,
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
models = {
    "Logistic regression": (
        LogisticRegression(class_weight="balanced", max_iter=5000),
        {"model__C": [0.01, 0.1, 1, 10]},
    ),
    "Random forest": (
        RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=42
        ),
        {"model__max_depth": [10, None], "model__min_samples_leaf": [1, 5, 10]},
    ),
}
rows = []
for name, features in versions.items():
    cats = [c for c in features if c in categorical]
    nums = [c for c in features if c not in categorical]
    prepare = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), cats),
        ("num", StandardScaler(), nums),
    ])
    for model_name, (estimator, grid) in models.items():
        pipe = Pipeline([("prepare", prepare), ("model", estimator)])
        search = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=-1)
        search.fit(train[features], y)
        pred = cross_val_predict(search.best_estimator_, train[features], y, cv=cv)
        only_dropout = {"labels": ["Dropout"], "average": "macro"}
        rows.append({
            "Version": name,
            "Model": model_name,
            "Precision": precision_score(y, pred, **only_dropout),
            "Recall": recall_score(y, pred, **only_dropout),
            "F1": f1_score(y, pred, **only_dropout),
            "Macro F1": f1_score(y, pred, average="macro"),
            "Best settings": {k[7:]: v for k, v in search.best_params_.items()},
        })
        print("Done:", name, "|", model_name)

results = pd.DataFrame(rows).round(3)
print(results.drop(columns="Best settings").to_string(index=False))
print(results[["Version", "Model", "Best settings"]].to_string(index=False))
results.to_csv("data/model_cv_results.csv", index=False)
