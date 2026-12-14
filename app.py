"""Flask dashboard and JSON prediction/analytics API."""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parent
app = Flask(__name__)
MODEL_PATH = ROOT / "models" / "roi_model.joblib"
DATA_PATH = ROOT / "dataset" / "synthetic_loans.csv"
METRICS_PATH = ROOT / "models" / "metrics.json"
GRADES = list("ABCDEFG")


def resources():
    missing = [p.name for p in (MODEL_PATH, DATA_PATH, METRICS_PATH) if not p.exists()]
    if missing:
        raise RuntimeError("Model assets missing: " + ", ".join(missing) + ". Run python train_model.py first.")
    return joblib.load(MODEL_PATH), pd.read_csv(DATA_PATH), json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def risk_label(roi):
    if roi >= 12:
        return "Higher expected return", "high"
    if roi >= 5:
        return "Moderate expected return", "moderate"
    return "Lower expected return", "low"


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/analytics")
def analytics():
    try:
        model, df, metrics = resources()
    except RuntimeError as exc:
        return jsonify(error=str(exc)), 503
    x = df[["grade", "dti", "employment_length"]]
    df["predicted_roi"] = model.predict(x)
    valid = df.dropna(subset=["dti", "employment_length"])
    grade = valid.groupby("grade").agg(avg_roi=("predicted_roi", "mean"),
                                        avg_dti=("dti", "mean"), count=("grade", "size")).reindex(GRADES).reset_index()
    dti_bins = pd.cut(valid["dti"], bins=[0, 10, 20, 30, 40, 60],
                      labels=["0–10", "10–20", "20–30", "30–40", "40+"])
    dti_chart = valid.assign(dti_band=dti_bins).groupby("dti_band", observed=False)["predicted_roi"].mean()
    emp = valid.assign(emp_band=pd.cut(valid["employment_length"],
                                       bins=[-1, 1, 3, 5, 8, 10],
                                       labels=["0–1", "2–3", "4–5", "6–8", "9–10"]))
    emp_chart = emp.groupby("emp_band", observed=False)["predicted_roi"].mean()
    actual = pd.read_csv(ROOT / "models" / "holdout_predictions.csv")
    return jsonify({
        "metrics": metrics, "total_loans": int(len(df)),
        "average_roi": float(df.predicted_roi.mean()),
        "average_dti": float(df.dti.mean()),
        "grade": {"labels": grade.grade.tolist(), "roi": grade.avg_roi.round(2).tolist(), "count": grade["count"].tolist()},
        "dti": {"labels": [str(v) for v in dti_chart.index], "roi": dti_chart.round(2).tolist()},
        "employment": {"labels": [str(v) for v in emp_chart.index], "roi": emp_chart.round(2).tolist()},
        "distribution": {"labels": ["Below 0%", "0–5%", "5–10%", "10–15%", "15–20%", "Above 20%"],
                         "counts": np.histogram(df.predicted_roi, bins=[-100, 0, 5, 10, 15, 20, 100])[0].tolist()},
        "actual_vs_predicted": {"actual": actual.actual_roi.round(2).tolist(),
                                "predicted": actual.predicted_roi.round(2).tolist()},
        "risk_mix": {"labels": ["Lower", "Moderate", "Higher"], "counts": [
            int((df.predicted_roi < 5).sum()), int(((df.predicted_roi >= 5) & (df.predicted_roi < 12)).sum()), int((df.predicted_roi >= 12).sum())]},
        "data_notice": "Synthetic demonstration data. Returns are simulated and are not historical or investment forecasts."
    })


@app.post("/api/predict")
def predict():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify(error="Send a JSON object with grade, dti, and employment_length."), 400
    grade = body.get("grade")
    if grade not in GRADES:
        return jsonify(error="Grade must be one of A, B, C, D, E, F, or G."), 400
    try:
        dti, employment = float(body.get("dti")), float(body.get("employment_length"))
    except (TypeError, ValueError):
        return jsonify(error="DTI and employment length must be numbers."), 400
    if not np.isfinite(dti) or not 0 <= dti <= 100:
        return jsonify(error="DTI must be between 0 and 100 percent."), 400
    if not np.isfinite(employment) or not 0 <= employment <= 50:
        return jsonify(error="Employment length must be between 0 and 50 years."), 400
    try:
        model, _, _ = resources()
        roi = float(model.predict(pd.DataFrame([{"grade": grade, "dti": dti,
                                                 "employment_length": employment}]))[0])
    except (RuntimeError, OSError) as exc:
        return jsonify(error=str(exc)), 503
    label, tier = risk_label(roi)
    return jsonify(predicted_roi=round(roi, 2), interpretation=label,
                   risk_category=tier, grade=grade, dti=dti,
                   employment_length=employment,
                   note="Simulated cohort estimate for demonstration; not a historical outcome or investment advice.")


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
