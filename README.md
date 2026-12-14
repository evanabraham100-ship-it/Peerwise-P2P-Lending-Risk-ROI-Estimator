# Peerwise — P2P Lending Risk & ROI Estimator

A local Flask dashboard that uses a scikit-learn `RandomForestRegressor` to estimate continuous total ROI from borrower grade, debt-to-income ratio (DTI), and employment length. It includes a validated JSON prediction API, portfolio analytics, model evaluation charts, and a reproducible training pipeline.

> **Data and use notice:** The included data is synthetic demonstration data, not historical LendingClub or other marketplace data. The returns, model scores, and predictions are simulated and are not forecasts, investment advice, or evidence of real-world model performance.

## Run locally

Requires Python 3.10 or later. From the project directory:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train_model.py
python app.py
```

Open <http://127.0.0.1:5000>. The training command reproducibly writes the synthetic cohort to `dataset/synthetic_loans.csv`, the fitted pipeline to `models/roi_model.joblib`, holdout predictions to `models/holdout_predictions.csv`, and evaluation metrics to `models/metrics.json`. Re-run it whenever changing the generator or model.

The page loads Chart.js and web fonts from public CDNs, so those visual assets require internet access. The Flask API and trained model run locally.

## What the data represents

`train_model.py` creates 6,000 hypothetical 36-month amortizing loans with seed 42. Borrower grade controls the assumed APR and baseline default risk; DTI and employment length adjust default probability. Each loan receives a simulated default month (or completes its term), monthly payments up to default, and a partial recovery of outstanding balance after default. The target is **simple total ROI**, `100 × (cash repayments + recovery − principal) / principal`, over the 36-month loan life. It is not annualized and does not include fees, taxes, or discounting.

The generated cohort includes a small amount of missing DTI and employment data; the scikit-learn pipeline handles these with training-set median imputation. The grade feature uses most-frequent imputation followed by one-hot encoding with unknown-grade tolerance. An 80/20 seeded train/test split is made before fitting preprocessing and model, avoiding holdout leakage. Reported R², MAE, and RMSE are calculated only on the held-out rows.

## Application features

- Portfolio overview with cohort size, mean model ROI, average DTI, and holdout R².
- Grade comparison, ROI distribution and risk mix, DTI and employment trend charts, and holdout actual-versus-predicted plot.
- Borrower estimator with server-side input validation and understandable return bands.
- Responsive dark navy and green fintech layout.

The risk bands (below 5%, 5–12%, and 12%+) describe the model's simulated ROI estimate. Higher expected return does not imply lower borrower risk; this is a simple presentation label and not a credit decision.

## API

`GET /api/analytics` returns dashboard metrics and chart series.

`POST /api/predict` accepts JSON:

```json
{"grade":"C","dti":18.5,"employment_length":5}
```

Grade must be A–G, DTI 0–100 percent, and employment length 0–50 years. A valid response contains `predicted_roi`, `interpretation`, and `risk_category`. Invalid values return a clear message with HTTP 400. If generated assets are missing, the page/API directs the operator to run the training script.

## Project layout

```text
app.py
train_model.py
requirements.txt
dataset/synthetic_loans.csv      # generated
models/roi_model.joblib          # generated sklearn Pipeline
models/metrics.json              # generated holdout metrics
models/holdout_predictions.csv   # generated evaluation rows
templates/index.html
static/css/style.css
static/js/app.js
```
