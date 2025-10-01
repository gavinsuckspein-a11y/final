import os
import datetime
import yfinance as yf
import numpy as np
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# =============================
# CONFIG
# =============================
FINNHUB_API_KEY = os.getenv("d3ehkn9r01qrd38ufml0d3ehkn9r01qrd38ufmlg")  # set this in Replit secrets

app = Flask(__name__)
CORS(app)  # allow requests from your extension/frontend

# =============================
# HELPER FUNCTIONS
# =============================

def train_model(ticker):
    data = yf.download(ticker, period="6mo", interval="1d")
    if data.empty:
        return None, None, None

    # Target: 1 if next day's close is higher
    data["Target"] = np.where(data["Close"].shift(-1) > data["Close"], 1, 0)

    # Features
    data["Return"] = data["Close"].pct_change()
    data["MA5"] = data["Close"].rolling(5).mean()
    data["MA10"] = data["Close"].rolling(10).mean()
    data = data.dropna()

    X = data[["Return", "MA5", "MA10"]]
    y = data["Target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))

    return model, data, acc


def make_prediction(model, data):
    X = data[["Return", "MA5", "MA10"]]
    latest = X.iloc[-1].values.reshape(1, -1)

    proba = model.predict_proba(latest)[0]
    prob_down, prob_up = proba

    today_close = float(data["Close"].iloc[-1])
    avg_return = data["Return"].mean()
    predicted_close = today_close * (1 + avg_return)

    ma5 = float(data["MA5"].iloc[-1])
    ma10 = float(data["MA10"].iloc[-1])

    # Suggested trading action
    if prob_up > 0.6 and ma5 > ma10:
        action = "BUY"
    elif prob_down > 0.6 and ma5 < ma10:
        action = "SELL"
    else:
        action = "HOLD (uncertain)"

    return {
        "today_close": round(today_close, 2),
        "predicted_close": round(predicted_close, 2),
        "prob_up": round(prob_up * 100, 1),
        "prob_down": round(prob_down * 100, 1),
        "action": action,
    }


def get_news(ticker):
    today = datetime.date.today()
    last_week = today - datetime.timedelta(days=7)

    url = f"https://finnhub.io/api/v1/company-news?symbol={ticker}&from={last_week}&to={today}&token={FINNHUB_API_KEY}"
    response = requests.get(url)

    if response.status_code == 200:
        news = response.json()
        return [{"headline": n["headline"], "source": n["source"]} for n in news[:5]]
    else:
        return []


# =============================
# API ROUTES
# =============================

@app.route("/predict", methods=["GET"])
def predict():
    ticker = request.args.get("ticker", "").upper()
    if not ticker:
        return jsonify({"error": "No ticker provided"}), 400

    model, data, acc = train_model(ticker)
    if not model:
        return jsonify({"error": "Could not fetch stock data"}), 400

    result = make_prediction(model, data)
    result["accuracy"] = round(acc * 100, 1)
    result["ticker"] = ticker
    return jsonify(result)


@app.route("/news", methods=["GET"])
def news():
    ticker = request.args.get("ticker", "").upper()
    if not ticker:
        return jsonify({"error": "No ticker provided"}), 400

    headlines = get_news(ticker)
    return jsonify({"ticker": ticker, "headlines": headlines})


# =============================
# RUN APP
# =============================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0
