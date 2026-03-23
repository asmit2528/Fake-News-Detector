"""
TruthLens — Fake News Detector
Flask Backend: loads trained ML model and exposes a /predict API
"""

from flask import Flask, request, jsonify, render_template
import joblib
import re
import os

app = Flask(__name__)

# ── Load model ────────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join("model", "best_fake_news_model.pkl")

model = None
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    print(f"✅ Model loaded from {MODEL_PATH}")
else:
    print("⚠️  No trained model found. Run model/train.py first.")


# ── Text preprocessing ────────────────────────────────────────────────────────
def preprocess(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "No text provided"}), 400

    if model is None:
        return jsonify({"error": "Model not loaded. Run train.py first."}), 503

    cleaned = preprocess(text)

    prediction = model.predict([cleaned])[0]
    verdict = "REAL" if prediction == 1 else "FAKE"

    confidence = 50
    if hasattr(model.named_steps["clf"], "predict_proba"):
        proba = model.predict_proba([cleaned])[0]
        confidence = round(max(proba) * 100, 1)
    elif hasattr(model.named_steps["clf"], "decision_function"):
        score = model.decision_function([cleaned])[0]
        confidence = round(min(99, max(51, 50 + abs(score) * 10)), 1)

    return jsonify({
        "verdict":    verdict,
        "confidence": confidence,
        "label":      int(prediction),
        "text":       text[:200]
    })


@app.route("/health")
def health():
    return jsonify({
        "status":       "ok",
        "model_loaded": model is not None
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
