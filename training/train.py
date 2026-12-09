import os
import json
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score

# Paths (inside the container these folders are mounted from your PC)
DATA_PATH = os.getenv("DATA_PATH", "data/spam.csv")
MODEL_PATH = os.getenv("MODEL_PATH", "model/model.joblib")

# Load the data
data = pd.read_csv(DATA_PATH)
data["spam"] = data["label"].apply(lambda x: 1 if x == "spam" else 0)
data = data.drop_duplicates(subset="message")
print(len(data), "messages loaded")

# Split into train and test set
X_train, X_test, y_train, y_test = train_test_split(
    data["message"], data["spam"],
    test_size=0.2, random_state=42, stratify=data["spam"]
)

# Turn text into word counts
cv = CountVectorizer(stop_words="english")
X_train_count = cv.fit_transform(X_train)
X_test_count = cv.transform(X_test)

# Train the model
model = MultinomialNB()
model.fit(X_train_count, y_train)

# Evaluate
y_pred = model.predict(X_test_count)
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
print("Accuracy:", accuracy)
print("F1 (spam):", f1)

# Save: first to a temporary file, then rename it.
# The rename happens in one step, so the app never reads a half-written file.
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
joblib.dump({"vectorizer": cv, "model": model}, MODEL_PATH + ".tmp")
os.replace(MODEL_PATH + ".tmp", MODEL_PATH)
print("Model saved to", MODEL_PATH)

# Save the scores next to the model, so the pipeline can check them
with open(os.path.join(os.path.dirname(MODEL_PATH), "metrics.json"), "w") as f:
    json.dump({"accuracy": accuracy, "f1": f1}, f)