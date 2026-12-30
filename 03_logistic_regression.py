"""Step 3: logistic regression baseline, 5-fold cross-validation on TRAINING data.
The test set is not touched here."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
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
rows = []
for name, features in versions.items():
    cats = [c for c in features if c in categorical]
    nums = [c for c in features if c not in categorical]
    # Encoding and scaling sit inside the pipeline, so each fold learns them
    # from its own training part only (no leakage between folds)
    prepare = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), cats),
        ("num", StandardScaler(), nums),
    ])
    model = Pipeline([
        ("prepare", prepare),
        # balanced: give the smaller classes more weight
        ("model", LogisticRegression(class_weight="balanced", max_iter=5000)),
    ])
    pred = cross_val_predict(model, train[features], y, cv=cv)
    only_dropout = {"labels": ["Dropout"], "average": "macro"}
    rows.append({
        "Version": name,
        "Dropout precision": precision_score(y, pred, **only_dropout),
        "Dropout recall": recall_score(y, pred, **only_dropout),
        "Dropout F1": f1_score(y, pred, **only_dropout),
        "Macro F1": f1_score(y, pred, average="macro"),
    })

results = pd.DataFrame(rows).set_index("Version").round(3)
print(results.to_string())
results.to_csv("data/logistic_cv_results.csv")
