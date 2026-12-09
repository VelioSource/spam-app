import json
import os
import sys

MIN_F1 = float(os.getenv("MIN_F1", "0.90"))

with open("model/metrics.json") as f:
    metrics = json.load(f)

print("Accuracy:", metrics["accuracy"])
print("F1 (spam):", metrics["f1"], "- minimum needed:", MIN_F1)

if metrics["f1"] < MIN_F1:
    print("Model is NOT good enough. Stopping: the production model stays the same.")
    sys.exit(1)

print("Model is good enough.")