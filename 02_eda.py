"""Step 2: exploratory analysis on the TRAINING data only.
Run from the project folder after 01_checks_and_split.py."""
import os
import pandas as pd
import matplotlib.pyplot as plt

train = pd.read_csv("data/train.csv")
os.makedirs("figures", exist_ok=True)
order = ["Dropout", "Enrolled", "Graduate"]


def save(name):
    plt.tight_layout()
    plt.savefig(f"figures/{name}.png", dpi=200)
    plt.close()


# Figure 1: class balance
train["Target"].value_counts()[order].plot(kind="bar", rot=0)
plt.title("Student outcomes (training data)")
plt.xlabel("Outcome")
plt.ylabel("Number of students")
save("1_class_balance")

# Figure 2: first-semester results by outcome
cols = {
    "Curricular units 1st sem (approved)": "Units passed",
    "Curricular units 1st sem (grade)": "Average grade",
}
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (col, label) in zip(axes, cols.items()):
    ax.boxplot([train.loc[train["Target"] == c, col] for c in order])
    ax.set_xticklabels(order)
    ax.set_title(f"First semester: {label.lower()}")
    ax.set_ylabel(label)
save("2_first_semester")
print("Median first-semester results:")
print(train.groupby("Target")[list(cols)].median().T.round(2))

# Figure 3: outcome mix for financial factors (1 = yes, 0 = no)
factors = ["Tuition fees up to date", "Scholarship holder", "Debtor"]
fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
for ax, col in zip(axes, factors):
    table = pd.crosstab(train[col], train["Target"], normalize="index") * 100
    table[order].plot(kind="bar", stacked=True, ax=ax, rot=0, legend=False)
    ax.set_title(col)
    ax.set_xlabel("0 = no, 1 = yes")
    ax.set_ylabel("Percentage of students")
    print(f"\n{col} (% by outcome):")
    print(table[order].round(1))
    print("Group sizes:", train[col].value_counts().to_dict())
axes[-1].legend(order, loc="center left", bbox_to_anchor=(1, 0.5))
save("3_financial_factors")

print("\nMedian age at enrolment:")
print(train.groupby("Target")["Age at enrollment"].median())
