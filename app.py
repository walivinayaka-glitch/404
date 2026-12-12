import io
import json
import math
import os
import urllib.error
import urllib.parse
import urllib.request
import warnings
from datetime import timedelta
from typing import Dict, List, Optional, Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")

app = FastAPI(title="MandiPulse AI — PS02 Predictive Market Intelligence")
app.mount("/static", StaticFiles(directory="static"), name="static")

# Global in-memory store for hackathon single-instance demo
STATE: Dict[str, Any] = {
    "df": None,
    "cleaning_report": None,
    "source_name": None,
    "arrival_data_available": True,
}

DATA_GOV_RESOURCE_URL = "https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070"
DATA_GOV_PAGE_SIZE = 1000
DATA_GOV_MAX_RECORDS = 200000
MAX_MARKETS_PER_ANALYSIS = 100

# Realistic default assumptions for Karnataka regional mandis (auto-extends for unseen markets)
PRESET_MARKET_META = {
    "Hubballi": {"demand_qtl": 1250.0, "storage_capacity_qtl": 4200.0, "transport_cost_per_qtl": 45.0},
    "Belagavi": {"demand_qtl": 1100.0, "storage_capacity_qtl": 3600.0, "transport_cost_per_qtl": 115.0},
    "Bengaluru": {"demand_qtl": 2800.0, "storage_capacity_qtl": 8500.0, "transport_cost_per_qtl": 285.0},
}

INTER_MARKET_DISTANCE_COST = {
    ("Hubballi", "Belagavi"): 95.0,
    ("Belagavi", "Hubballi"): 95.0,
    ("Hubballi", "Bengaluru"): 255.0,
    ("Bengaluru", "Hubballi"): 255.0,
    ("Belagavi", "Bengaluru"): 310.0,
    ("Bengaluru", "Belagavi"): 310.0,
}


def safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return f
    except Exception:
        return default


# ---------------------------------------------------------------------------
# 1. SYNTHETIC REALISTIC DATASET GENERATOR (Hubballi, Bengaluru, Belagavi)
# ---------------------------------------------------------------------------
def build_realistic_dataset(dirty: bool = False) -> pd.DataFrame:
    np.random.seed(42)
    end_date = pd.Timestamp("2026-12-11")
    dates = pd.date_range(end=end_date, periods=180, freq="D")

    configs = [
        # Onion across 3 Karnataka markets
        ("Onion", "Hubballi", 2150, 1320, 0.22, 180),
        ("Onion", "Belagavi", 2320, 1120, 0.18, 160),
        ("Onion", "Bengaluru", 2780, 2650, 0.14, 210),
        # Tomato across 3 Karnataka markets (higher volatility)
        ("Tomato", "Hubballi", 1650, 980, 0.34, 260),
        ("Tomato", "Belagavi", 1820, 860, 0.30, 240),
        ("Tomato", "Bengaluru", 2290, 2100, 0.26, 290),
    ]

    rows = []
    for crop, market, base_p, base_arr, vol, trend_amp in configs:
        t = np.arange(len(dates))
        seasonal = np.sin(2 * np.pi * t / 45.0) * trend_amp + np.cos(2 * np.pi * t / 7.0) * 45.0
        # Add recent supply surge in Hubballi Onion & Tomato to showcase mismatch detection!
        recent_arrival_surge = np.where((market == "Hubballi") & (t > 162), 1.38, 1.0)
        # Bengaluru steady festival/urban demand uplift
        recent_demand_lift = np.where((market == "Bengaluru") & (t > 160), 1.12, 1.0)

        rain = np.maximum(0, np.sin(2 * np.pi * t / 30.0) * 18 + np.random.normal(4, 6, len(dates)))
        arrivals = base_arr * recent_arrival_surge * (1 - 0.15 * np.sin(2 * np.pi * t / 45.0)) + np.random.normal(0, base_arr * 0.08, len(dates))
        arrivals = np.maximum(150, arrivals)

        # Inverse price response to arrival pressure + noise
        arrival_pressure = (base_arr / arrivals) ** 0.42
        prices = (base_p + seasonal) * arrival_pressure * recent_demand_lift + np.random.normal(0, base_p * 0.03 * (1 + vol), len(dates))
        prices = np.maximum(400, prices)

        for i, d in enumerate(dates):
            district = {
                "Hubballi": "Dharwad",
                "Belagavi": "Belagavi",
                "Bengaluru": "Bengaluru Urban",
            }[market]
            rows.append({
                "date": d.strftime("%Y-%m-%d"),
                "commodity": crop,
                "market": market,
                "state": "Karnataka",
                "district": district,
                "modal_price": round(float(prices[i]), 2),
                "arrival_qty": round(float(arrivals[i]), 2),
                "price_unit": "INR/Quintal",
                "qty_unit": "Quintal",
                "rainfall_mm": round(float(rain[i]), 1),
            })

    df = pd.DataFrame(rows)

    if dirty:
        # Inject realistic messy records to demonstrate Data Cleaning & Normalization
        idx_missing_p = df.sample(frac=0.03, random_state=7).index
        df.loc[idx_missing_p, "modal_price"] = np.nan

        idx_missing_a = df.sample(frac=0.025, random_state=11).index
        df.loc[idx_missing_a, "arrival_qty"] = np.nan

        # Convert some rows to KG and Tons to test unit normalization
        idx_kg = df.sample(frac=0.05, random_state=19).index
        df.loc[idx_kg, "modal_price"] = (df.loc[idx_kg, "modal_price"] / 100.0).round(2)
        df.loc[idx_kg, "price_unit"] = "INR/Kg"
        df.loc[idx_kg, "arrival_qty"] = (df.loc[idx_kg, "arrival_qty"] * 100.0).round(1)
        df.loc[idx_kg, "qty_unit"] = "Kg"

        idx_ton = df.sample(frac=0.03, random_state=23).index
        df.loc[idx_ton, "arrival_qty"] = (df.loc[idx_ton, "arrival_qty"] / 10.0).round(2)
        df.loc[idx_ton, "qty_unit"] = "Ton"

        # Mixed date formats (DD/MM/YYYY)
        idx_date = df.sample(frac=0.06, random_state=31).index
        df.loc[idx_date, "date"] = pd.to_datetime(df.loc[idx_date, "date"]).dt.strftime("%d/%m/%Y")

        # Outlier spike
        df.loc[10, "modal_price"] = df.loc[10, "modal_price"] * 4.5

    return df


# ---------------------------------------------------------------------------
# 2. DATA INGESTION, STANDARDIZATION & CLEANING ENGINE
# ---------------------------------------------------------------------------
def clean_and_normalize_csv(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, Dict[str, Any]]:
    df = raw_df.copy()
    raw_rows = len(df)
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    # Flexible column alias mapping for unseen judge CSVs
    alias_map = {
        "date": ["date", "arrival_date", "reported_date", "price_date", "timestamp"],
        "commodity": ["commodity", "crop", "item", "product", "variety"],
        "market": ["market", "mandi", "market_name", "location", "apmc", "district"],
        "state": ["state", "state_name"],
        "district": ["district", "district_name"],
        "modal_price": ["modal_price", "price", "modal_rs_qtl", "price_per_quintal", "avg_price"],
        "arrival_qty": ["arrival_qty", "arrivals", "arrival_quantity", "quantity", "volume", "qty"],
        "price_unit": ["price_unit", "p_unit"],
        "qty_unit": ["qty_unit", "unit", "q_unit", "arrival_unit"],
        "rainfall_mm": ["rainfall_mm", "rainfall", "rain_mm", "precip_mm"],
    }

    rename_dict = {}
    for canonical, aliases in alias_map.items():
        if canonical not in df.columns:
            for a in aliases:
                if a in df.columns:
                    rename_dict[a] = canonical
                    break
    df = df.rename(columns=rename_dict)

    arrival_data_available = "arrival_qty" in df.columns or any(
        alias in df.columns for alias in alias_map["arrival_qty"]
    )
    required = ["date", "commodity", "market", "modal_price"]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise HTTPException(
            status_code=400,
            detail=f"CSV missing required columns: {missing_cols}. Found columns: {list(df.columns)}"
        )

    # Clean text fields
    df["commodity"] = df["commodity"].astype(str).str.strip().str.title()
    df["market"] = df["market"].astype(str).str.strip().str.title()
    for location_field in ("state", "district"):
        if location_field not in df.columns:
            df[location_field] = ""
        df[location_field] = df[location_field].fillna("").astype(str).str.strip().str.title()
    if not arrival_data_available:
        # A neutral feature keeps price-only feeds usable by the forecasters.
        # Arrival-based alerts are disabled unless the source contains real volumes.
        df["arrival_qty"] = 1.0

    # Parse mixed dates safely
    df["date"] = pd.to_datetime(df["date"], format="mixed", dayfirst=True, errors="coerce")
    dropped_bad_dates = int(df["date"].isna().sum())
    df = df.dropna(subset=["date"]).copy()

    # Numeric coercion
    df["modal_price"] = pd.to_numeric(df["modal_price"], errors="coerce")
    df["arrival_qty"] = pd.to_numeric(df["arrival_qty"], errors="coerce")
    if "rainfall_mm" not in df.columns:
        df["rainfall_mm"] = 0.0
    else:
        df["rainfall_mm"] = pd.to_numeric(df["rainfall_mm"], errors="coerce").fillna(0.0)

    # Unit Standardization -> INR/Quintal & Quintals
    units_converted = {"kg_to_quintal": 0, "ton_to_quintal": 0, "inr_kg_to_quintal": 0, "inr_ton_to_quintal": 0}

    if "price_unit" in df.columns:
        pu = df["price_unit"].astype(str).str.lower().str.strip()
        mask_p_kg = pu.str.contains("kg")
        mask_p_ton = pu.str.contains("ton|mt")
        units_converted["inr_kg_to_quintal"] = int(mask_p_kg.sum())
        units_converted["inr_ton_to_quintal"] = int(mask_p_ton.sum())
        df.loc[mask_p_kg, "modal_price"] = df.loc[mask_p_kg, "modal_price"] * 100.0
        df.loc[mask_p_ton, "modal_price"] = df.loc[mask_p_ton, "modal_price"] * 0.1

    if "qty_unit" in df.columns:
        qu = df["qty_unit"].astype(str).str.lower().str.strip()
        mask_q_kg = qu.str.contains("kg")
        mask_q_ton = qu.str.contains("ton|mt")
        units_converted["kg_to_quintal"] = int(mask_q_kg.sum())
        units_converted["ton_to_quintal"] = int(mask_q_ton.sum())
        df.loc[mask_q_kg, "arrival_qty"] = df.loc[mask_q_kg, "arrival_qty"] * 0.01
        df.loc[mask_q_ton, "arrival_qty"] = df.loc[mask_q_ton, "arrival_qty"] * 10.0

    # Aggregate duplicates on same (commodity, market, date)
    group_fields = ["commodity", "market", "state", "district", "date"]
    duplicates_merged = int(df.duplicated(subset=group_fields).sum())
    df = df.groupby(group_fields, as_index=False).agg({
        "modal_price": "mean",
        "arrival_qty": "sum",
        "rainfall_mm": "mean",
    })

    # Reindex each location's daily calendar to fill gaps without merging same-named mandis.
    cleaned_frames = []
    missing_dates_filled = 0
    missing_prices_imputed = 0
    missing_arrivals_imputed = 0
    outliers_winsorized = 0

    for (crop, mkt, state, district), grp in df.groupby(
        ["commodity", "market", "state", "district"]
    ):
        grp = grp.sort_values("date").set_index("date")
        full_idx = pd.date_range(grp.index.min(), grp.index.max(), freq="D")
        missing_dates_filled += max(0, len(full_idx) - len(grp))
        grp = grp.reindex(full_idx)
        grp.index.name = "date"
        grp["commodity"] = crop
        grp["market"] = mkt
        grp["state"] = state
        grp["district"] = district

        # Count missing before imputation
        missing_prices_imputed += int(grp["modal_price"].isna().sum())
        missing_arrivals_imputed += int(grp["arrival_qty"].isna().sum())

        # Outlier detection using IQR (3.0x IQR) on modal_price before interpolation
        valid_p = grp["modal_price"].dropna()
        if len(valid_p) >= 10:
            q1, q3 = valid_p.quantile(0.25), valid_p.quantile(0.75)
            iqr = max(q3 - q1, valid_p.median() * 0.1)
            upper = q3 + 3.0 * iqr
            lower = max(10.0, q1 - 3.0 * iqr)
            out_mask = (grp["modal_price"] > upper) | (grp["modal_price"] < lower)
            outliers_winsorized += int(out_mask.sum())
            grp.loc[out_mask, "modal_price"] = grp.loc[out_mask, "modal_price"].clip(lower, upper)

        # Time-aware linear interpolation + edge backfill/ffill
        grp["modal_price"] = grp["modal_price"].interpolate(method="linear").bfill().ffill()
        grp["arrival_qty"] = grp["arrival_qty"].interpolate(method="linear").bfill().ffill()
        grp["arrival_qty"] = grp["arrival_qty"].clip(lower=1.0)
        grp["rainfall_mm"] = grp["rainfall_mm"].interpolate(method="linear").fillna(0.0)

        cleaned_frames.append(grp.reset_index())

    clean_df = pd.concat(cleaned_frames, ignore_index=True).sort_values(["commodity", "market", "date"])

    report = {
        "raw_rows": raw_rows,
        "cleaned_rows": int(len(clean_df)),
        "dropped_bad_dates": dropped_bad_dates,
        "duplicates_merged": duplicates_merged,
        "missing_dates_filled": missing_dates_filled,
        "missing_prices_imputed": missing_prices_imputed,
        "missing_arrivals_imputed": missing_arrivals_imputed,
        "outliers_winsorized": outliers_winsorized,
        "units_converted": units_converted,
        "standardized_price_unit": "INR/Quintal",
        "standardized_qty_unit": "Quintals",
        "arrival_data_available": arrival_data_available,
        "date_range": f"{clean_df['date'].min().strftime('%Y-%m-%d')} to {clean_df['date'].max().strftime('%Y-%m-%d')}",
    }
    clean_df.attrs["arrival_data_available"] = arrival_data_available
    return clean_df, report


# ---------------------------------------------------------------------------
# 3. MULTI-MODEL FORECASTING & HELD-OUT VALIDATION ENGINE
# ---------------------------------------------------------------------------
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mape = float(np.mean(np.abs(y_true - y_pred) / np.maximum(np.abs(y_true), 1.0)) * 100.0)
    return {"mae": round(mae, 2), "rmse": round(rmse, 2), "mape": round(mape, 2)}


def forecast_naive(train_y: np.ndarray, steps: int) -> np.ndarray:
    return np.full(steps, float(train_y[-1]))


def forecast_moving_avg(train_y: np.ndarray, steps: int, window: int = 7) -> np.ndarray:
    w = min(window, len(train_y))
    return np.full(steps, float(np.mean(train_y[-w:])))


def forecast_holtwinters(train_y: np.ndarray, steps: int) -> np.ndarray:
    try:
        if len(train_y) >= 28:
            model = ExponentialSmoothing(
                train_y, trend="add", damped_trend=True, seasonal="add", seasonal_periods=7
            ).fit(optimized=True)
            return np.maximum(10.0, np.asarray(model.forecast(steps)))
        elif len(train_y) >= 10:
            model = ExponentialSmoothing(train_y, trend="add", damped_trend=True).fit(optimized=True)
            return np.maximum(10.0, np.asarray(model.forecast(steps)))
    except Exception:
        pass
    return forecast_moving_avg(train_y, steps)


def forecast_ridge_ml(
    train_df: pd.DataFrame, steps: int, future_arrivals: Optional[np.ndarray] = None
) -> np.ndarray:
    y = train_df["modal_price"].values.astype(float)
    arr = train_df["arrival_qty"].values.astype(float)
    rain = train_df["rainfall_mm"].values.astype(float)
    dates = pd.to_datetime(train_df["date"])

    if len(y) < 20:
        return forecast_holtwinters(y, steps)

    arr_baseline = max(float(np.mean(arr[-30:])), 1.0)
    X_rows, Y_rows = [], []

    for i in range(7, len(y)):
        dow = dates.iloc[i].dayofweek
        feats = [
            y[i - 1],
            y[i - 2],
            y[i - 3],
            y[i - 7],
            float(np.mean(y[i - 7:i])),
            float(np.std(y[i - 7:i])),
            arr[i - 1] / arr_baseline,
            float(np.mean(rain[max(0, i - 3):i])),
            math.sin(2 * math.pi * dow / 7.0),
            math.cos(2 * math.pi * dow / 7.0),
        ]
        X_rows.append(feats)
        Y_rows.append(y[i])

    pipe = make_pipeline(StandardScaler(), Ridge(alpha=5.0))
    pipe.fit(np.array(X_rows), np.array(Y_rows))

    # Recursive multi-step forecast
    hist_y = list(y)
    hist_arr = list(arr)
    last_date = dates.iloc[-1]
    mean_rain = float(np.mean(rain[-7:]))
    preds = []

    for s in range(steps):
        cur_date = last_date + timedelta(days=s + 1)
        dow = cur_date.dayofweek
        a_prev = future_arrivals[s] if (future_arrivals is not None and s < len(future_arrivals)) else float(np.mean(hist_arr[-7:]))
        feats = np.array([[
            hist_y[-1],
            hist_y[-2],
            hist_y[-3],
            hist_y[-7],
            float(np.mean(hist_y[-7:])),
            float(np.std(hist_y[-7:])),
            a_prev / arr_baseline,
            mean_rain,
            math.sin(2 * math.pi * dow / 7.0),
            math.cos(2 * math.pi * dow / 7.0),
        ]])
        p_hat = max(10.0, float(pipe.predict(feats)[0]))
        preds.append(p_hat)
        hist_y.append(p_hat)
        hist_arr.append(a_prev)

    return np.array(preds)


def run_market_forecast(
    mkt_df: pd.DataFrame, horizon: int, model_choice: str
) -> Dict[str, Any]:
    mkt_df = mkt_df.sort_values("date").reset_index(drop=True)
    y_all = mkt_df["modal_price"].values.astype(float)
    arr_all = mkt_df["arrival_qty"].values.astype(float)
    n = len(y_all)

    # Holdout split (last 14 days, or scaled if shorter dataset)
    test_len = min(14, max(3, n // 5))
    train_df = mkt_df.iloc[:-test_len].copy()
    test_y = y_all[-test_len:]
    train_y = train_df["modal_price"].values.astype(float)

    # Evaluate all 4 models on held-out dates
    preds_test = {
        "naive": forecast_naive(train_y, test_len),
        "moving_avg": forecast_moving_avg(train_y, test_len),
        "holtwinters": forecast_holtwinters(train_y, test_len),
        "ridge": forecast_ridge_ml(train_df, test_len),
    }

    leaderboard = {}
    naive_rmse = max(compute_metrics(test_y, preds_test["naive"])["rmse"], 1e-6)
    for m_name, p_arr in preds_test.items():
        m = compute_metrics(test_y, p_arr)
        skill = ((naive_rmse - m["rmse"]) / naive_rmse) * 100.0
        leaderboard[m_name] = {**m, "skill_vs_naive_pct": round(skill, 1)}

    # Select winning or user-requested model
    if model_choice == "auto":
        best_model = min(["holtwinters", "ridge", "moving_avg"], key=lambda k: leaderboard[k]["rmse"])
    else:
        best_model = model_choice if model_choice in leaderboard else "ridge"

    # Estimate residual std from holdout test errors for Prediction Intervals
    test_residuals = test_y - preds_test[best_model]
    resid_std = max(float(np.std(test_residuals)), float(np.std(y_all[-30:]) * 0.25), 15.0)

    # Retrain on 100% of historical observations for future horizon
    future_arr_baseline = np.array([
        float(np.mean(arr_all[-7:])) * (1 + 0.03 * math.sin(i)) for i in range(horizon)
    ])

    if best_model == "naive":
        fut_preds = forecast_naive(y_all, horizon)
    elif best_model == "moving_avg":
        fut_preds = forecast_moving_avg(y_all, horizon)
    elif best_model == "holtwinters":
        fut_preds = forecast_holtwinters(y_all, horizon)
    else:
        fut_preds = forecast_ridge_ml(mkt_df, horizon, future_arr_baseline)

    # Horizon-widening 90% prediction interval (z = 1.645)
    steps_idx = np.arange(1, horizon + 1)
    half_width = 1.645 * resid_std * np.sqrt(1.0 + 0.14 * steps_idx)
    ci_lower = np.maximum(10.0, fut_preds - half_width)
    ci_upper = fut_preds + half_width

    last_date = pd.to_datetime(mkt_df["date"].iloc[-1])
    forecast_dates = [(last_date + timedelta(days=i + 1)).strftime("%Y-%m-%d") for i in range(horizon)]

    # Return last 45 observed days for crisp visualization
    vis_slice = mkt_df.tail(45)

    return {
        "selected_model": best_model,
        "leaderboard": leaderboard,
        "observed_dates": [d.strftime("%Y-%m-%d") for d in pd.to_datetime(vis_slice["date"])],
        "observed_prices": [round(safe_float(x), 2) for x in vis_slice["modal_price"]],
        "observed_arrivals": [round(safe_float(x), 1) for x in vis_slice["arrival_qty"]],
        "forecast_dates": forecast_dates,
        "forecast_prices": [round(safe_float(x), 2) for x in fut_preds],
        "ci_lower": [round(safe_float(x), 2) for x in ci_lower],
        "ci_upper": [round(safe_float(x), 2) for x in ci_upper],
        "baseline_daily_arrival": round(safe_float(np.mean(arr_all[-7:])), 1),
        "latest_observed_price": round(safe_float(y_all[-1]), 2),
        "test_window_days": test_len,
    }


# ---------------------------------------------------------------------------
# 4. API ENDPOINTS
# ---------------------------------------------------------------------------
class MarketConfig(BaseModel):
    demand_qtl: float
    storage_capacity_qtl: float
    transport_cost_per_qtl: float


class AnalyzeRequest(BaseModel):
    commodity: str
    state: Optional[str] = None
    district: Optional[str] = None
    horizon: int = 7
    model_choice: str = "auto"
    batch_qty_qtl: float = 100.0
    arrival_shock_pct: float = 0.0
    demand_shift_pct: float = 0.0
    rainfall_anomaly_mm: float = 0.0
    market_configs: Optional[Dict[str, MarketConfig]] = None


def extract_metadata(df: pd.DataFrame) -> Dict[str, Any]:
    crops = sorted(df["commodity"].unique().tolist())
    markets = sorted(df["market"].unique().tolist())
    states = sorted(value for value in df["state"].dropna().unique().tolist() if value)
    districts_by_state = {
        state: sorted(
            value for value in df.loc[df["state"] == state, "district"].dropna().unique().tolist()
            if value
        )
        for state in states
    }
    history = (
        df.groupby(["commodity", "state", "district", "market"])["date"]
        .nunique()
        .reset_index(name="days")
    )
    viable = history[history["days"] >= 5].groupby(
        ["commodity", "state", "district"]
    ).size()
    default_selection = None
    if not viable.empty:
        commodity, state, district = viable.sort_values(ascending=False).index[0]
        default_selection = {
            "commodity": commodity,
            "state": state,
            "district": district,
        }
    defaults = {}
    has_arrivals = bool(df.attrs.get("arrival_data_available", True))
    for m in markets:
        if has_arrivals and m in PRESET_MARKET_META:
            defaults[m] = PRESET_MARKET_META[m]
        else:
            avg_arr = float(df[df["market"] == m]["arrival_qty"].mean())
            defaults[m] = {
                "demand_qtl": round(avg_arr * 0.98, 0),
                "storage_capacity_qtl": round(avg_arr * 4.2, 0),
                "transport_cost_per_qtl": 140.0,
            }
    return {
        "commodities": crops,
        "markets": markets,
        "states": states,
        "districts_by_state": districts_by_state,
        "default_selection": default_selection,
        "arrival_data_available": has_arrivals,
        "default_market_configs": defaults,
    }


def qualify_market_labels(df: pd.DataFrame) -> pd.DataFrame:
    if not df["state"].ne("").any() or not df["district"].ne("").any():
        return df
    labeled_df = df.copy()
    labeled_df["market"] = labeled_df.apply(
        lambda row: " / ".join(
            part for part in [row["state"], row["district"], row["market"]] if part
        ),
        axis=1,
    )
    labeled_df.attrs["arrival_data_available"] = df.attrs.get("arrival_data_available", True)
    return labeled_df


def fetch_official_mandi_records(api_key: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    offset = 0
    total_records: Optional[int] = None

    while offset < DATA_GOV_MAX_RECORDS:
        query = urllib.parse.urlencode({
            "api-key": api_key,
            "format": "json",
            "limit": DATA_GOV_PAGE_SIZE,
            "offset": offset,
        })
        request = urllib.request.Request(
            f"{DATA_GOV_RESOURCE_URL}?{query}",
            headers={"Accept": "application/json", "User-Agent": "MandiPulse/1.0"},
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:500]
            raise HTTPException(
                status_code=502,
                detail=f"Official mandi API returned HTTP {error.code}: {detail}",
            ) from error
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            raise HTTPException(
                status_code=502,
                detail=f"Could not retrieve official mandi prices: {error}",
            ) from error

        if not isinstance(payload, dict):
            raise HTTPException(status_code=502, detail="Official mandi API returned an invalid response.")
        page = payload.get("records")
        if not isinstance(page, list):
            raise HTTPException(status_code=502, detail="Official mandi API response has no records list.")
        if total_records is None:
            try:
                total_records = int(payload.get("total", 0))
            except (TypeError, ValueError):
                total_records = 0
        records.extend(record for record in page if isinstance(record, dict))
        if not page or (total_records > 0 and len(records) >= total_records):
            break
        if len(page) < DATA_GOV_PAGE_SIZE and total_records <= 0:
            break
        offset += len(page)

    if offset >= DATA_GOV_MAX_RECORDS and (
        total_records <= 0 or total_records > len(records)
    ):
        raise HTTPException(
            status_code=413,
            detail=(
                f"Official feed exceeds or cannot be confirmed within the "
                f"{DATA_GOV_MAX_RECORDS:,} record safety limit; refusing a partial import."
            ),
        )
    if total_records > 0 and len(records) < total_records:
        raise HTTPException(
            status_code=502,
            detail=(
                f"Official feed returned {len(records)} of {total_records} records; "
                "refusing to load incomplete mandi coverage."
            ),
        )
    if not records:
        raise HTTPException(status_code=502, detail="Official mandi API returned no market records.")
    return records


@app.get("/")
def serve_home():
    return FileResponse("static/index.html")


@app.get("/api/demo")
def load_demo():
    raw_df = build_realistic_dataset(dirty=True)
    clean_df, report = clean_and_normalize_csv(raw_df)
    STATE["df"] = clean_df
    STATE["cleaning_report"] = report
    STATE["source_name"] = "Karnataka_AgriMandi_180d_Demo.csv"
    STATE["arrival_data_available"] = report["arrival_data_available"]
    meta = extract_metadata(clean_df)
    return {"source_name": STATE["source_name"], "cleaning_report": report, **meta}


@app.get("/api/official-data")
def load_official_data():
    api_key = os.getenv("MANDIPULSE_DATA_GOV_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail=(
                "Official data.gov.in access needs an API key. Set the "
                "MANDIPULSE_DATA_GOV_API_KEY environment variable, then refresh."
            ),
        )

    raw_df = pd.DataFrame(fetch_official_mandi_records(api_key))
    clean_df, report = clean_and_normalize_csv(raw_df)
    if not {"state", "district"}.issubset(clean_df.columns):
        raise HTTPException(
            status_code=502,
            detail="Official feed is missing State or District fields; no data was loaded.",
        )
    if clean_df["state"].eq("").all() or clean_df["district"].eq("").all():
        raise HTTPException(
            status_code=502,
            detail="Official feed contains no state or district values; no data was loaded.",
        )
    clean_df = qualify_market_labels(clean_df)
    STATE["df"] = clean_df
    STATE["cleaning_report"] = report
    STATE["source_name"] = "data.gov.in AGMARKNET daily prices"
    STATE["arrival_data_available"] = report["arrival_data_available"]
    return {
        "source_name": STATE["source_name"],
        "cleaning_report": report,
        **extract_metadata(clean_df),
    }


@app.get("/api/download-dirty-sample")
def download_dirty_sample():
    raw_df = build_realistic_dataset(dirty=True)
    buf = io.StringIO()
    raw_df.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=messy_mandi_test_dataset.csv"},
    )


@app.post("/api/upload")
async def upload_csv(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")
    content = await file.read()
    try:
        raw_df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {str(e)}")

    clean_df, report = clean_and_normalize_csv(raw_df)
    clean_df = qualify_market_labels(clean_df)
    STATE["df"] = clean_df
    STATE["cleaning_report"] = report
    STATE["source_name"] = file.filename
    STATE["arrival_data_available"] = report["arrival_data_available"]
    meta = extract_metadata(clean_df)
    return {"source_name": file.filename, "cleaning_report": report, **meta}


@app.post("/api/analyze")
def analyze_market(req: AnalyzeRequest):
    if STATE["df"] is None:
        load_demo()

    df: pd.DataFrame = STATE["df"]
    crop_df = df[df["commodity"] == req.commodity].copy()
    if req.state:
        crop_df = crop_df[crop_df["state"].str.casefold() == req.state.casefold()]
    if req.district:
        crop_df = crop_df[crop_df["district"].str.casefold() == req.district.casefold()]
    if crop_df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No data found for {req.commodity} in the selected state/district.",
        )

    markets = sorted(crop_df["market"].unique().tolist())
    available_markets = []
    for market in markets:
        market_df = crop_df[crop_df["market"] == market]
        if market_df["date"].nunique() >= 5:
            available_markets.append(market)
    if not available_markets:
        raise HTTPException(
            status_code=422,
            detail="Not enough dated price history in this selection to generate a forecast. Choose another district or upload more historical records.",
        )
    if len(available_markets) > MAX_MARKETS_PER_ANALYSIS:
        raise HTTPException(
            status_code=422,
            detail=(
                f"This selection contains {len(available_markets)} mandis. "
                "Choose a district to keep the forecast responsive."
            ),
        )
    markets = available_markets
    horizon = max(3, min(30, req.horizon))

    # What-If Elasticity Calculation
    supply_factor = max(0.35, 1.0 + req.arrival_shock_pct / 100.0)
    demand_factor = max(0.35, 1.0 + req.demand_shift_pct / 100.0)
    # Unseasonal heavy rainfall disrupts harvest & logistics -> upward price pressure + higher spoilage
    weather_price_factor = 1.0 + max(-0.10, min(0.22, (req.rainfall_anomaly_mm / 100.0) * 0.09))
    weather_arrival_factor = 1.0 - max(-0.10, min(0.18, (req.rainfall_anomaly_mm / 100.0) * 0.07))
    elasticity_multiplier = ((demand_factor / supply_factor) ** 0.45) * weather_price_factor

    market_results = {}
    market_rankings = []
    surplus_mandis = []
    deficit_mandis = []

    for mkt in markets:
        mdf = crop_df[crop_df["market"] == mkt]
        fc = run_market_forecast(mdf, horizon, req.model_choice)

        # Retrieve configs
        if req.market_configs and mkt in req.market_configs:
            cfg = req.market_configs[mkt]
            demand_qtl = max(10.0, cfg.demand_qtl)
            storage_cap = max(50.0, cfg.storage_capacity_qtl)
            transport_qtl = max(0.0, cfg.transport_cost_per_qtl)
        else:
            meta = PRESET_MARKET_META.get(mkt, {
                "demand_qtl": fc["baseline_daily_arrival"] * 0.98,
                "storage_capacity_qtl": fc["baseline_daily_arrival"] * 4.2,
                "transport_cost_per_qtl": 140.0,
            })
            if not STATE["arrival_data_available"]:
                meta = {
                    "demand_qtl": fc["baseline_daily_arrival"] * 0.98,
                    "storage_capacity_qtl": fc["baseline_daily_arrival"] * 4.2,
                    "transport_cost_per_qtl": 140.0,
                }
            demand_qtl = meta["demand_qtl"]
            storage_cap = meta["storage_capacity_qtl"]
            transport_qtl = meta["transport_cost_per_qtl"]

        # Simulated prices under What-If shock
        sim_prices = [round(p * elasticity_multiplier, 2) for p in fc["forecast_prices"]]
        avg_sim_price = float(np.mean(sim_prices))
        avg_base_price = float(np.mean(fc["forecast_prices"]))

        # Supply-Demand Mismatch Math
        proj_arrival = fc["baseline_daily_arrival"] * supply_factor * weather_arrival_factor
        eff_demand = demand_qtl * demand_factor
        net_daily_flow = proj_arrival - eff_demand

        # Estimate starting buffer stock from recent 7d imbalance
        recent_7d_arr = float(np.mean(fc["observed_arrivals"][-7:]))
        initial_stock = max(storage_cap * 0.35, min(storage_cap * 0.90, storage_cap * 0.45 + (recent_7d_arr - demand_qtl) * 3.0))
        proj_stock = max(0.0, initial_stock + net_daily_flow * horizon)
        storage_util_pct = (proj_stock / storage_cap) * 100.0
        sd_ratio = proj_arrival / eff_demand

        if not STATE["arrival_data_available"]:
            status = "ARRIVAL VOLUME DATA UNAVAILABLE"
            severity = "ok"
            spoilage_pct = 0.015
        elif storage_util_pct >= 95.0 or sd_ratio >= 1.25:
            status = "EXCESS SUPPLY (Crash & Wastage Risk)"
            severity = "danger"
            spoilage_pct = 0.055 + max(0.0, (req.rainfall_anomaly_mm / 100.0) * 0.02)
            surplus_qtl = max(0.0, (proj_arrival - eff_demand) * horizon + max(0.0, proj_stock - storage_cap * 0.85))
            surplus_mandis.append({"market": mkt, "surplus_qtl": round(surplus_qtl, 0), "price": avg_sim_price})
        elif sd_ratio <= 0.82 or proj_stock <= storage_cap * 0.12:
            status = "ACUTE SHORTAGE (Price Spike Risk)"
            severity = "warning"
            spoilage_pct = 0.015 + max(0.0, (req.rainfall_anomaly_mm / 100.0) * 0.015)
            deficit_qtl = max(0.0, (eff_demand - proj_arrival) * horizon)
            deficit_mandis.append({"market": mkt, "deficit_qtl": round(deficit_qtl, 0), "price": avg_sim_price})
        elif sd_ratio >= 1.10 or storage_util_pct >= 82.0:
            status = "MODERATE SURPLUS"
            severity = "amber"
            spoilage_pct = 0.030
            surplus_qtl = max(0.0, (proj_arrival - eff_demand) * horizon)
            if surplus_qtl > 50:
                surplus_mandis.append({"market": mkt, "surplus_qtl": round(surplus_qtl, 0), "price": avg_sim_price})
        else:
            status = "BALANCED"
            severity = "ok"
            spoilage_pct = 0.015

        # Net-Revenue Recommendation Math for Farmer/FPO Batch
        gross_rev = req.batch_qty_qtl * avg_sim_price
        spoilage_cost = gross_rev * spoilage_pct
        transport_cost = req.batch_qty_qtl * transport_qtl
        net_rev = gross_rev - spoilage_cost - transport_cost
        net_price_per_qtl = net_rev / max(req.batch_qty_qtl, 1.0)

        mismatch = {
            "status": status,
            "severity": severity,
            "proj_daily_arrival_qtl": round(proj_arrival, 1) if STATE["arrival_data_available"] else None,
            "eff_daily_demand_qtl": round(eff_demand, 1) if STATE["arrival_data_available"] else None,
            "sd_ratio": round(sd_ratio, 2) if STATE["arrival_data_available"] else None,
            "storage_utilization_pct": round(min(150.0, storage_util_pct), 1) if STATE["arrival_data_available"] else None,
            "storage_capacity_qtl": round(storage_cap, 0) if STATE["arrival_data_available"] else None,
            "wastage_risk_pct": round(spoilage_pct * 100.0, 1) if STATE["arrival_data_available"] else None,
        }

        market_results[mkt] = {
            **fc,
            "simulated_prices": sim_prices,
            "avg_forecast_price": round(avg_base_price, 2),
            "avg_simulated_price": round(avg_sim_price, 2),
            "mismatch": mismatch,
        }

        market_rankings.append({
            "market": mkt,
            "avg_sim_price": round(avg_sim_price, 2),
            "gross_revenue": round(gross_rev, 0),
            "transport_cost": round(transport_cost, 0),
            "spoilage_cost": round(spoilage_cost, 0),
            "net_revenue": round(net_rev, 0),
            "net_price_per_qtl": round(net_price_per_qtl, 2),
            "mismatch_status": status,
            "severity": severity,
        })

    market_rankings.sort(key=lambda x: x["net_revenue"], reverse=True)
    for idx, r in enumerate(market_rankings):
        r["rank"] = idx + 1

    # Cost-Constrained Redistribution Planner (Bonus Extension)
    transfers = []
    for s in sorted(surplus_mandis, key=lambda x: x["price"]):
        rem_surplus = s["surplus_qtl"]
        for d in sorted(deficit_mandis, key=lambda x: x["price"], reverse=True):
            if rem_surplus <= 10 or d["deficit_qtl"] <= 10:
                continue
            inter_cost = INTER_MARKET_DISTANCE_COST.get((s["market"], d["market"]), 180.0)
            unit_margin = d["price"] - s["price"] - inter_cost
            if unit_margin > 25.0:
                move_qty = min(rem_surplus, d["deficit_qtl"])
                rem_surplus -= move_qty
                d["deficit_qtl"] -= move_qty
                transfers.append({
                    "from_market": s["market"],
                    "to_market": d["market"],
                    "qty_qtl": round(move_qty, 0),
                    "inter_mandi_transport_qtl": round(inter_cost, 0),
                    "unit_arbitrage_gain": round(unit_margin, 2),
                    "total_net_gain": round(move_qty * unit_margin, 0),
                })

    # Overall model skill summary
    avg_skill = float(np.mean([
        v["leaderboard"][v["selected_model"]]["skill_vs_naive_pct"]
        for v in market_results.values()
    ]))

    best = market_rankings[0]
    runner_up = market_rankings[1] if len(market_rankings) > 1 else best
    advantage = round(best["net_revenue"] - runner_up["net_revenue"], 0)
    best_market_forecast = market_results[best["market"]]
    best_day_index = int(np.argmax(best_market_forecast["simulated_prices"]))

    return {
        "commodity": req.commodity,
        "state": req.state,
        "district": req.district,
        "horizon": horizon,
        "arrival_data_available": STATE["arrival_data_available"],
        "batch_qty_qtl": req.batch_qty_qtl,
        "elasticity_multiplier": round(elasticity_multiplier, 3),
        "avg_skill_vs_naive_pct": round(avg_skill, 1),
        "recommended_market": best["market"],
        "recommended_sell_date": best_market_forecast["forecast_dates"][best_day_index],
        "recommended_sell_price": best_market_forecast["simulated_prices"][best_day_index],
        "advantage_over_second_inr": advantage,
        "market_results": market_results,
        "market_rankings": market_rankings,
        "redistribution_plan": transfers,
        "explainability": {
            "recommendation_reason": (
                f"{best['market']} yields the highest net realization of ₹{best['net_revenue']:,.0f} "
                f"(₹{best['net_price_per_qtl']:,.0f}/qtl net of ₹{best['transport_cost']:,.0f} transport & "
                f"₹{best['spoilage_cost']:,.0f} spoilage risk), outperforming {runner_up['market']} by ₹{advantage:,.0f}."
            ),
            "uncertainty_note": (
                "Forecasts use held-out backtesting against a Naive Persistence baseline. Prediction intervals (90% CI) "
                "widen with horizon via √(1 + 0.14·t) residual scaling. What-If shocks model an agricultural price-supply "
                "elasticity exponent of 0.45 plus rainfall spoilage/logistics factors."
            ),
        },
    }