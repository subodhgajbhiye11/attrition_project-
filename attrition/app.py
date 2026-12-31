"""Employee attrition: model, fairness audit, simulated live feed and API."""
import threading, time
from collections import deque
import numpy as np, pandas as pd
from flask import Flask, jsonify, request
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Gender and age are deliberately NOT model inputs; they are used only for auditing.
FEATURES = ["salary_k", "years", "satisfaction", "overtime", "distance_km", "promotion_gap"]
LIMITS = {"salary_k": (20, 250), "years": (0, 40), "satisfaction": (1, 5),
          "overtime": (0, 1), "distance_km": (0, 100), "promotion_gap": (0, 20)}
rng = np.random.default_rng(42)

def make_employees(n):
    """Synthetic data. Replace with real HR records for real use."""
    age = rng.integers(21, 60, n)
    years = np.minimum(rng.poisson((age - 20) / 4), 30)
    df = pd.DataFrame({
        "gender": rng.choice(["Female", "Male"], n), "age": age, "years": years,
        "salary_k": (35 + 2.5 * years + rng.normal(0, 10, n)).clip(20, 250).round(1),
        "satisfaction": rng.integers(1, 6, n), "overtime": rng.binomial(1, 0.3, n),
        "distance_km": rng.integers(1, 40, n),
        "promotion_gap": np.minimum(rng.poisson(2, n), years)})
    z = (0.3 - 0.8 * df.satisfaction + 1.4 * df.overtime - 0.025 * df.salary_k
         + 0.04 * df.distance_km + 0.3 * df.promotion_gap + 0.5)
    df["left"] = rng.binomial(1, 1 / (1 + np.exp(-z)))
    return df

data = make_employees(5000)
train, test = train_test_split(data, test_size=0.3, stratify=data.left, random_state=42)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(train[FEATURES], train.left)
THRESHOLD = 0.35

def risk(df):
    return model.predict_proba(df[FEATURES])[:, 1]

def age_group(a):
    return "Under 30" if a < 30 else "30 to 44" if a < 45 else "45 and over"

def audit():
    """Compare outcomes across groups on unseen test data."""
    t = test.assign(flag=(risk(test) >= THRESHOLD).astype(int),
                    age_group=test.age.map(age_group))
    out = {}
    for col in ["gender", "age_group"]:
        rows = [{"group": name, "count": len(g),
                 "flagged": float(g.flag.mean()),
                 "caught": float(g[g.left == 1].flag.mean()),
                 "false_alarm": float(g[g.left == 0].flag.mean())}
                for name, g in t.groupby(col)]
        rates = [r["flagged"] for r in rows]
        out[col] = {"groups": rows, "ratio": min(rates) / max(rates) if max(rates) else 1}
    return out

prob = risk(test)
METRICS = {"accuracy": accuracy_score(test.left, prob >= THRESHOLD),
           "auc": roc_auc_score(test.left, prob)}
AUDIT = audit()

feed, lock, next_id = deque(maxlen=200), threading.Lock(), 1000

def add_employees(n):
    global next_id
    df = make_employees(n).drop(columns="left")
    with lock:
        for row, p in zip(df.to_dict("records"), risk(df)):
            next_id += 1
            feed.appendleft({**row, "id": next_id, "risk": float(p)})

def simulator():
    while True:
        time.sleep(3)
        add_employees(2)

app = Flask(__name__, static_folder="static")

@app.get("/")
def home():
    return app.send_static_file("index.html")

@app.get("/api/dashboard")
def dashboard():
    with lock:
        rows = list(feed)
    return jsonify(metrics=METRICS, audit=AUDIT, threshold=THRESHOLD, total=len(rows),
                   at_risk=sum(r["risk"] >= THRESHOLD for r in rows),
                   average=float(np.mean([r["risk"] for r in rows])),
                   latest=rows[:8],
                   highest=sorted(rows, key=lambda r: -r["risk"])[:8])

@app.post("/api/predict")
def predict():
    body = request.get_json(silent=True) or {}
    try:
        row = {f: float(body[f]) for f in FEATURES}
        assert all(lo <= row[f] <= hi for f, (lo, hi) in LIMITS.items())
    except (KeyError, TypeError, ValueError, AssertionError):
        return jsonify(error="Fill every field with a value in range."), 400
    return jsonify(risk=float(risk(pd.DataFrame([row]))[0]))

add_employees(40)
threading.Thread(target=simulator, daemon=True).start()

if __name__ == "__main__":
    app.run(port=5000)
