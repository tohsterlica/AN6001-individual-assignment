from pathlib import Path

import joblib
from flask import Flask, render_template, request

app = Flask(__name__)

model_path = Path(__file__).resolve().parent / "sentiment_model.joblib"
model = joblib.load(model_path)

LABELS = {0: "Negative", 1: "Neutral", 2: "Positive"}


@app.route("/", methods=["GET", "POST"])
def index():
    review = ""
    sentiment = None
    error = None

    if request.method == "POST":
        review = request.form.get("review", "").strip()

        if not review:
            error = "Please enter a product review."
        else:
            prediction = model.predict([review])[0]
            sentiment = LABELS[prediction]

    return render_template(
        "index.html",
        review=review,
        sentiment=sentiment,
        error=error,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
