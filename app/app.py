import os
import joblib
from flask import Flask, render_template, request, jsonify

MODEL_PATH = os.getenv("MODEL_PATH", "model/model.joblib")

app = Flask(__name__)

# The loaded model and the time the file was last changed
loaded = {"vectorizer": None, "model": None, "mtime": None}


def get_model():
    """Load the model again if the file on disk has changed."""
    if not os.path.exists(MODEL_PATH):
        return None, None
    mtime = os.path.getmtime(MODEL_PATH)
    if mtime != loaded["mtime"]:
        saved = joblib.load(MODEL_PATH)
        loaded["vectorizer"] = saved["vectorizer"]
        loaded["model"] = saved["model"]
        loaded["mtime"] = mtime
        print("New model loaded", flush=True)
    return loaded["vectorizer"], loaded["model"]


def predict(message):
    """Return (label, percentage) for one message."""
    vectorizer, model = get_model()
    if model is None:
        return None, None
    message_count = vectorizer.transform([message])
    spam_prob = model.predict_proba(message_count)[0][1]
    if spam_prob >= 0.5:
        return "Spam", round(spam_prob * 100, 1)
    return "Not spam", round((1 - spam_prob) * 100, 1)


@app.route("/", methods=["GET", "POST"])
def home():
    message = request.form.get("message", "")
    label, percentage = None, None
    error = None
    if request.method == "POST" and message.strip():
        label, percentage = predict(message)
        if label is None:
            error = "No model found yet. Run the training container first."
    return render_template("index.html", message=message, label=label,
                           percentage=percentage, error=error)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    message = request.get_json(force=True).get("message", "")
    label, percentage = predict(message)
    if label is None:
        return jsonify({"error": "no model"}), 503
    return jsonify({"label": label, "percentage": percentage})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)