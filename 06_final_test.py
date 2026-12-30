"""Step 6: final evaluation. Settings were chosen by cross-validation in step 4.
Run once; do not change the models after seeing the test results."""
import warnings

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, f1_score, precision_score,
                             recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# scikit-learn 1.10 warns that C will be renamed; results are unaffected
warnings.filterwarnings("ignore", category=FutureWarning)

test = pd.read_csv("data/test.csv")
train = pd.read_csv("data/train.csv")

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
# Best settings from step 4: logistic C, then forest min_samples_leaf
best = {
    "Enrolment, no fee/debtor": (1, 5),
    "Enrolment, with fee/debtor": (0.1, 5),
    "+ 1st sem, no fee/debtor": (0.1, 5),
    "+ 1st sem, with fee/debtor": (0.1, 1),
}
order = ["Dropout", "Enrolled", "Graduate"]
rows, fitted = [], {}
for name, features in versions.items():
    cats = [c for c in features if c in categorical]
    nums = [c for c in features if c not in categorical]
    c_value, leaf = best[name]
    models = {
        "Logistic regression": LogisticRegression(
            C=c_value, class_weight="balanced", max_iter=5000),
        "Random forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=leaf,
            class_weight="balanced", random_state=42),
    }
    for model_name, estimator in models.items():
        prepare = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), cats),
            ("num", StandardScaler(), nums),
        ])
        model = Pipeline([("prepare", prepare), ("model", estimator)])
        model.fit(train[features], train["Target"])
        fitted[name, model_name] = model
        for data_name, data in [("Train", train), ("Test", test)]:
            true, pred = data["Target"], model.predict(data[features])
            only_dropout = {"labels": ["Dropout"], "average": "macro"}
            rows.append({
                "Version": name, "Model": model_name, "Data": data_name,
                "Precision": precision_score(true, pred, **only_dropout),
                "Recall": recall_score(true, pred, **only_dropout),
                "F1": f1_score(true, pred, **only_dropout),
                "Macro F1": f1_score(true, pred, average="macro"),
            })

results = pd.DataFrame(rows).round(3)
results.to_csv("data/final_results.csv", index=False)
for data_name in ["Train", "Test"]:
    print(f"\n{data_name} results")
    print(results[results["Data"] == data_name].drop(columns="Data").to_string(index=False))

# Figure 6: model comparison on the test set
chart = results[results["Data"] == "Test"].pivot(
    index="Version", columns="Model", values="Macro F1").loc[list(versions)]
chart.plot(kind="barh", figsize=(9, 4.5), xlim=(0, 1))
plt.gca().invert_yaxis()
plt.xlabel("Macro F1 (test set)")
plt.ylabel("")
plt.title("Model comparison")
plt.tight_layout()
plt.savefig("figures/6_model_comparison.png", dpi=200)
plt.close()

# Figures 7 and 8: random forest without the fee/debtor columns
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, name in zip(axes, ["Enrolment, no fee/debtor", "+ 1st sem, no fee/debtor"]):
    features, model = versions[name], fitted[name, "Random forest"]
    ConfusionMatrixDisplay.from_estimator(
        model, test[features], test["Target"], labels=order, ax=ax, colorbar=False)
    ax.set_title(name)
plt.tight_layout()
plt.savefig("figures/7_confusion_matrices.png", dpi=200)
plt.close()

# Permutation importance: how much macro F1 falls when one column is shuffled
for name, file in [("Enrolment, no fee/debtor", "8_importance_enrolment"),
                   ("+ 1st sem, no fee/debtor", "9_importance_first_sem")]:
    features, model = versions[name], fitted[name, "Random forest"]
    result = permutation_importance(
        model, test[features], test["Target"], scoring="f1_macro",
        n_repeats=10, random_state=42)
    top = pd.Series(result.importances_mean, index=features).nlargest(8)
    print(f"\nTop features: {name}\n{top.round(3).to_string()}")
    top[::-1].plot(kind="barh", figsize=(9, 4.5))
    plt.xlabel("Fall in macro F1 when shuffled")
    plt.title(f"Random forest: {name}")
    plt.tight_layout()
    plt.savefig(f"figures/{file}.png", dpi=200)
    plt.close()
