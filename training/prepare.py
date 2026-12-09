import pandas as pd

# Read the raw data that was downloaded from S3
data = pd.read_csv("data/spam.csv")
print(len(data), "rows downloaded")

# Keep only the two columns we need and remove empty rows
data = data[["label", "message"]].dropna().copy()

# Clean up the labels: " Spam " -> "spam"
data["label"] = data["label"].str.strip().str.lower()

# Keep only rows with a valid label
data = data[data["label"].isin(["ham", "spam"])]

# Remove duplicate messages
data = data.drop_duplicates(subset="message")

data.to_csv("data/prepared.csv", index=False)
print(len(data), "rows after preparing")