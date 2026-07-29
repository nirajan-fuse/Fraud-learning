"""Synthetic fraud transaction generator.

Run this once to create the three CSV files the notebooks read:

    data/month1_train.csv    6000 rows, 3% fraud  -> train and validate the model
    data/inference_batch.csv   20 rows, 3% fraud  -> score with the saved model
    data/month2.csv           800 rows, 5% fraud  -> warm-start on "next month"

Why not sklearn's make_classification: it draws every feature from a standard normal, so
a column named acct_age_days comes out negative half the time and billing_ship_match is
not 0/1. Once a column has a name it has to obey that name, so each feature is drawn from
a distribution that fits its own meaning instead.

Usage:  python generate_data.py
"""

import numpy as np
import pandas as pd

DATA_DIR = "data"

FEATURES = [
    "amount",               # transaction value, currency units
    "txn_hour",             # hour of day, 0-23
    "merchant_risk_score",  # 0-100, higher = riskier merchant
    "acct_age_days",        # how long the account has existed
    "txns_last_24h",        # recent transaction count
    "avg_amount_30d",       # the account's normal spend
    "amount_to_avg_ratio",  # amount / avg_amount_30d  (derived)
    "device_trust_score",   # 0-100, higher = more trusted device
    "geo_distance_km",      # distance from the account's usual location
    "cvv_retry_count",      # failed CVV attempts
    "billing_ship_match",   # 1 if billing and shipping addresses agree
    "prior_chargebacks",    # past disputes on the account
]
TARGET = "is_fraud"

# Transactions per hour of day: quiet overnight, busy early evening.
# Relative weights, normalised to probabilities below. Chosen to look plausible.
HOUR_WEIGHTS = np.array([
    0.8, 0.5, 0.35, 0.3, 0.35, 0.6,   # 00-05
    1.2, 2.2, 3.2, 3.6, 3.8, 4.0,     # 06-11
    4.4, 4.2, 3.9, 3.9, 4.1, 4.8,     # 12-17
    5.4, 5.6, 4.9, 3.6, 2.3, 1.4,     # 18-23
])

# How much each feature pushes a transaction toward fraud. Positive = riskier.
# This is the ground truth the model has to rediscover from the data.
RISK_WEIGHTS = {
    "amount_to_avg_ratio": 1.00,   # spending far above your own normal
    "cvv_retry_count": 0.90,       # failed card verification
    "acct_age_days": -0.85,        # older account = safer
    "merchant_risk_score": 0.80,
    "prior_chargebacks": 0.75,
    "device_trust_score": -0.75,   # trusted device = safer
    "billing_ship_match": -0.70,   # addresses agree = safer
    "txns_last_24h": 0.60,         # sudden burst of activity
    "geo_distance_km": 0.55,
}


def _standardize(values):
    """Rescale to mean 0, std 1 so the risk weights above are comparable.

    In a small batch a rare column can be constant (e.g. cvv_retry_count all zeros in
    20 rows), which would divide by zero. A constant feature carries no information, so
    it contributes 0 to the risk score.
    """
    values = np.asarray(values, dtype=float)
    spread = values.std()
    if spread == 0:
        return np.zeros_like(values)
    return (values - values.mean()) / spread


def generate_transactions(n_rows, fraud_rate, seed=None):
    """Build a transaction table with `n_rows` rows and exactly `fraud_rate` fraud.

    Features come first, then the label is generated FROM the features, so the
    relationship the model learns is one we chose on purpose.
    """
    rng = np.random.default_rng(seed)

    # --- 1. features, each from a distribution that suits its meaning ---------
    acct_age_days = np.clip(rng.gamma(2.0, 340.0, n_rows), 1, 3650).round().astype(int)
    device_trust_score = (rng.beta(5.0, 2.0, n_rows) * 100).round(1)   # most devices trusted
    merchant_risk_score = (rng.beta(2.0, 5.0, n_rows) * 100).round(1)  # most merchants safe

    avg_amount_30d = np.exp(rng.normal(3.6, 0.7, n_rows)).round(2)     # lognormal money
    amount = (avg_amount_30d * np.exp(rng.normal(0.0, 0.8, n_rows))).clip(0.5).round(2)

    txn_hour = rng.choice(24, size=n_rows, p=HOUR_WEIGHTS / HOUR_WEIGHTS.sum())
    txns_last_24h = rng.poisson(2.2, n_rows)

    # 82% of transactions happen near home, the rest far away
    near_home = rng.random(n_rows) < 0.82
    geo_distance_km = np.where(
        near_home, rng.gamma(1.4, 5.0, n_rows), rng.gamma(2.0, 320.0, n_rows)
    ).round(1)

    cvv_retry_count = np.clip(rng.poisson(0.12, n_rows), 0, 5)     # usually 0
    billing_ship_match = (rng.random(n_rows) > 0.08).astype(int)   # usually 1
    prior_chargebacks = np.clip(rng.poisson(0.07, n_rows), 0, 4)   # usually 0

    df = pd.DataFrame({
        "amount": amount,
        "txn_hour": txn_hour,
        "merchant_risk_score": merchant_risk_score,
        "acct_age_days": acct_age_days,
        "txns_last_24h": txns_last_24h,
        "avg_amount_30d": avg_amount_30d,
        "amount_to_avg_ratio": (amount / avg_amount_30d).round(4),
        "device_trust_score": device_trust_score,
        "geo_distance_km": geo_distance_km,
        "cvv_retry_count": cvv_retry_count,
        "billing_ship_match": billing_ship_match,
        "prior_chargebacks": prior_chargebacks,
    })[FEATURES]

    # --- 2. risk score: weighted sum of the standardized features ------------
    # Money and distance are log-scaled first because they have long tails.
    scaled = {
        "amount_to_avg_ratio": _standardize(np.log(df["amount_to_avg_ratio"])),
        "cvv_retry_count": _standardize(df["cvv_retry_count"]),
        "acct_age_days": _standardize(np.log(df["acct_age_days"])),
        "merchant_risk_score": _standardize(df["merchant_risk_score"]),
        "prior_chargebacks": _standardize(df["prior_chargebacks"]),
        "device_trust_score": _standardize(df["device_trust_score"]),
        "billing_ship_match": df["billing_ship_match"].to_numpy(float),
        "txns_last_24h": _standardize(df["txns_last_24h"]),
        "geo_distance_km": _standardize(np.log1p(df["geo_distance_km"])),
    }
    risk = sum(weight * scaled[name] for name, weight in RISK_WEIGHTS.items())

    # Two combinations that are riskier together than apart. These are what make the
    # problem non-linear, so a tree model can beat a plain weighted sum.
    risk += 0.55 * scaled["geo_distance_km"] * -scaled["device_trust_score"]
    risk += 0.40 * _standardize(np.log(df["amount"])) * -scaled["acct_age_days"]

    # --- 3. label: pick exactly n_fraud rows, riskier rows more likely -------
    # Keeping the count exact makes the fraud rate reproducible. Selection is random,
    # so a low-risk row can still be fraud and most high-risk rows are not -- real data
    # is noisy and a model that scored 100% here would be a red flag.
    probability = np.exp(risk - risk.max())
    probability /= probability.sum()

    n_fraud = round(n_rows * fraud_rate)
    fraud_rows = rng.choice(n_rows, size=n_fraud, replace=False, p=probability)

    df[TARGET] = 0
    df.loc[fraud_rows, TARGET] = 1
    return df


def main():
    """Write the three datasets the notebooks use."""
    datasets = [
        # filename,               rows, fraud rate, seed, what it is for
        ("month1_train.csv",      6000, 0.03, 1, "train and validate the model"),
        ("inference_batch.csv",     20, 0.03, 7, "score with the saved model"),
        ("month2.csv",             800, 0.05, 2, "warm-start, fraud rate has risen"),
    ]

    for filename, n_rows, fraud_rate, seed, purpose in datasets:
        df = generate_transactions(n_rows, fraud_rate, seed=seed)
        path = f"{DATA_DIR}/{filename}"
        df.to_csv(path, index=False)
        print(f"{path:<28} {len(df):>5} rows  "
              f"{df[TARGET].sum():>3} fraud ({df[TARGET].mean():.1%})  - {purpose}")


if __name__ == "__main__":
    main()
