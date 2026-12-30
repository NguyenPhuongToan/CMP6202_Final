"""Step 1: basic data checks, then a stratified train/test split.
Run from the project folder, with the dataset at data/data.csv."""
import pandas as pd
from sklearn.model_selection import train_test_split

# The UCI file is separated by semicolons, not commas
df = pd.read_csv("data/data.csv", sep=";", encoding="utf-8-sig")
# Remove stray tabs/spaces from column names
df.columns = df.columns.str.strip()

print("Shape:", df.shape)
print("\nData types:\n", df.dtypes.value_counts())
print("\nMissing values:", df.isna().sum().sum())
print("Duplicate rows:", df.duplicated().sum())
print("\nClass counts:\n", df["Target"].value_counts())
print("\nClass percentages:\n", (df["Target"].value_counts(normalize=True) * 100).round(1))

# Keep 20% aside for the final test; stratify keeps class proportions the same
train, test = train_test_split(
    df, test_size=0.20, stratify=df["Target"], random_state=42
)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
print("\nTrain:", train.shape, " Test:", test.shape)
