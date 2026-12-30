"""Step 5: distributions, outliers and correlations (TRAINING data only)."""
import matplotlib.pyplot as plt
import pandas as pd

train = pd.read_csv("data/train.csv")
numeric = [
    "Previous qualification (grade)", "Admission grade", "Age at enrollment",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (approved)", "Curricular units 1st sem (grade)",
]

# Figure 4: histograms
train[numeric].hist(bins=25, figsize=(12, 7))
plt.suptitle("Distributions of numeric features (training data)")
plt.tight_layout()
plt.savefig("figures/4_distributions.png", dpi=200)
plt.close()

# Outliers by the 1.5 x IQR rule (counted, not removed)
print("Outliers per feature:")
for col in numeric:
    q1, q3 = train[col].quantile([0.25, 0.75])
    low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    n = ((train[col] < low) | (train[col] > high)).sum()
    print(f"  {col}: {n} ({n / len(train):.1%})")

# Figure 5: Spearman correlations (copes better with skewed data than Pearson)
corr = train[numeric].corr(method="spearman")
short = ["Prev. grade", "Admission grade", "Age", "1st sem enrolled",
         "1st sem passed", "1st sem grade"]
fig, ax = plt.subplots(figsize=(8, 6.5))
image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(short)), short, rotation=45, ha="right")
ax.set_yticks(range(len(short)), short)
for i in range(len(short)):
    for j in range(len(short)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
fig.colorbar(image)
ax.set_title("Spearman correlation (training data)")
plt.tight_layout()
plt.savefig("figures/5_correlations.png", dpi=200)
print("\nCorrelations:\n", corr.set_axis(short).set_axis(short, axis=1).round(2).to_string())
