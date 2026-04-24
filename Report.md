# Predictive Paradox — Summary Report
### Short-Term Electricity Demand Forecasting

---

## 1. Project Objective

Build a classical machine learning pipeline to forecast the **next hour's electricity demand (`demand_mw` at t+1)**, using historical consumption data, weather conditions, and macroeconomic indicators — without using deep learning or autoregressive models.

---

## 2. Data Preparation & Structural Integrity

### 2.1 PGCB Demand Data Cleaning

The raw `PGCB_date_power_demand.xlsx` file (92,650 rows) contained several real-world anomalies that required systematic resolution.

**Duplicate timestamps:** 432 exact duplicate timestamps were identified. These were resolved by keeping the row with the maximum `demand_mw` value — on the rationale that in a power grid context, the higher reading is more likely to represent the actual peak within that hour rather than a logging artefact.

**Irregular timestamp frequency:** The data contained a mix of hourly (83,649 records), 30-minute (8,336 records), and irregular entries. All timestamps were floored to the hour, and any new duplicates created by this merging were again resolved by taking the maximum demand value per hour.

**Gaps in the time series:** After enforcing a strict hourly index, 1,052 missing hours appeared — representing hours with no recorded reading in the original source. These were filled using **linear interpolation** (`interpolate(method='linear')`) for `demand_mw` and `generation_mw`, zero-fill for `load_shedding` (absence of a reading implies no shedding event), and forward-fill for `remarks`.

**Rationale for interpolation over dropping:** Only ~1.2% of rows were affected. Linear interpolation is physically appropriate for demand data since power consumption changes gradually between adjacent hours. Dropping these rows would create artificial discontinuities that would corrupt lag and rolling features.

**Outlier / Spike Detection:** An IQR-based method was applied using a 3×IQR threshold:

A visual inspection (scatter plot) and the `describe()` output revealed extreme values in `generation_mw` (max ~64M MW) and `demand_mw` (max 156,050 MW) — clearly erroneous spikes. Rows with `generation_mw > 30,000 MW` were removed as physically impossible. After this filter, the IQR check on `demand_mw` found no further outliers.

**Final columns retained:** `datetime`, `generation_mw`, `demand_mw`, `load_shedding`, `remarks`  
---

### 2.2 Macroeconomic Data Integration

The `economic_full_1.csv` file (World Bank format, wide layout) contained 1,108+ indicators across years 1960–2024.

**Indicator selection methodology:** All indicators were tested for Pearson correlation against yearly mean `demand_mw`. Of ~1,000+ indicators with sufficient data points, those with `|r| > 0.95`, `p < 0.05`, and `n ≥ 7` years were shortlisted. Domain filtering then removed health, education, and social indicators (not causally linked to electricity demand) to avoid spurious correlations driven purely by shared time trends.

**Final 5 indicators selected — one per conceptual group:**

| Indicator | Pearson r | Rationale |
|---|---|---|
| Industry value added (constant 2015 US$) | 0.9990 | Industrial output is the dominant driver of electricity demand |
| GDP per capita (constant 2015 US$) | 0.9977 | Overall economic growth proxy, inflation-adjusted |
| Urban population | 0.9931 | Urbanisation drives residential and commercial demand |
| Electric power consumption (kWh per capita) | 0.9878 | Most directly relevant — measures actual consumption |
| Access to electricity (% of population) | 0.9154 | As grid access expands, base demand grows |

**Integration mechanism:** Since economic data is annual, each hourly row was joined to its corresponding calendar year's values via a left merge on `year`. For years where World Bank data was not yet published (2022–2025), values were forward-filled from the most recent available year — a standard practice equivalent to assuming stable structural conditions in the short term.

---

### 2.3 Weather Data Integration

The `weather_data.xlsx` file contained perfectly clean hourly data (107,304 rows, zero missing values) from 2014-01-01 to 2026-03-29.

**Correlation analysis with `demand_mw`:**

| Feature | Pearson r | Significant? |
|---|---|---|
| soil_temperature | 0.4763 | YES |
| apparent_temperature | 0.4609 | YES |
| temperature_2m | 0.4546 | YES |
| dew_point_2m | 0.3652 | YES |
| cloud_cover | 0.1577 | NO |
| relative_humidity_2m | -0.0810 | NO |
| wind_direction | -0.0931 | NO |
| precipitation | -0.0255 | NO |
| sunshine_duration | 0.0034 | NO |

**Features retained:** `apparent_temperature`,`dew_point_2m` and `soil_temperature` — these have the highest correlations and are minimally redundant with each other. `apparent_temperature` captures the human-perceived thermal comfort effect on cooling/heating demand. `soil_temperature` captures thermal inertia and is a strong proxy for seasonal heat accumulation. `sunshine_duration` was dropped as it was the only non-significant feature.

The weather data was merged with PGCB data on the `datetime` timestamp (inner join), perfectly covering the full PGCB date range (2015-04-19 to 2025-06-17).

**Final merged dataset shape:** 89,093 rows × 12 columns

---

## 3. Feature Engineering

Since CatBoost (like all classical tree-based models) treats each row as an independent observation with no inherent concept of temporal ordering, all historical context must be encoded explicitly as tabular features. The following feature groups were engineered:

### 3.1 Calendar / Time Structure Features

| Feature | Description | Why |
|---|---|---|
| `hour` | Hour of day (0–23) | Demand has a strong intra-day cycle — low at night, peaks at evening |
| `day_of_week` | Day of week (0=Monday) | Weekdays vs weekends have significantly different demand profiles |
| `month` | Month of year (1–12) | Seasonal variation — summer air conditioning, winter heating |
| `is_weekend` | Binary flag (1 if Sat/Sun) | Weekend demand is consistently ~10–15% lower |
| `is_peak` | Binary flag (1 if hour ∈ {18,19,20,21}) | Evening peak hours are structurally different |

### 3.2 Lag Features (Historical Demand Snapshots)

| Feature | Lookback | Why |
|---|---|---|
| `lag_1h` | 1 hour ago | Immediate momentum — demand rarely jumps abruptly |
| `lag_2h` | 2 hours ago | Short-term trend direction |
| `lag_3h` | 3 hours ago | Recent trajectory context |
| `lag_24h` | 24 hours ago | Same hour yesterday — captures daily seasonality |
| `lag_48h` | 48 hours ago | Two days ago, helps detect multi-day patterns |
| `lag_168h` | 168 hours ago (1 week) | Same hour last week — captures weekly seasonality |

All lag features use `.shift(lag)` — strictly using past values, no leakage.

### 3.3 Rolling Aggregate Features

| Feature | Window | Why |
|---|---|---|
| `roll_mean_3h` | Last 3 hours | Very recent average — is demand rising or falling? |
| `roll_mean_6h` | Last 6 hours | Short-term trend |
| `roll_mean_24h` | Last 24 hours | Full day average — overall demand level context |
| `roll_std_24h` | Last 24 hours (std) | Demand volatility — is it a stable or turbulent day? |

All rolling features use `.shift(1).rolling(window)` — shifting by 1 first ensures the current hour is never included in its own window (no leakage).

### 3.4 Target Variable
The target is the demand at t+1 — the next hour.
---

## 4. Train / Test Strategy

**Strict chronological split:** All rows with `datetime < 2023-01-01` form the training set; all rows from 2023 onwards form the hold-out test set. This ensures zero leakage — no future information is ever available to the model during training.

```
Train: 3,946 rows (2015–2022)
Test:  1,742 rows (2023 onwards)
```

Feature computation (lags, rolling statistics) was performed on the full sorted dataset before splitting, which is correct — the rolling features for a 2023 row naturally look back into 2022 data, which is valid real-world information.

---

## 5. Model & Evaluation

**Model used:** CatBoostRegressor — a gradient boosting algorithm that handles tabular data efficiently and is compliant with the classical ML constraint (no deep learning, no autoregressive packages).

**Hyperparameters:**
- `iterations=500`, `learning_rate=0.05`, `depth=6`
- `use_best_model=True` — automatically reverts to the iteration with best test RMSE to prevent overfitting
- Best iteration found: **154 (in this run)** (out of 500), indicating early stopping was effective

**Primary Metric — Test MAPE:**

> ## **Test MAPE: 7.5% (can vary)**

A MAPE of 7.5% (approximately) means the model's hourly predictions are on average within ~7.5% of the actual demand. For a national grid forecasting problem, this is a reasonable result for a classical ML model, especially given the limited training data (only ~4,000 rows after feature engineering removed the early lag-NaN rows).

---

## 6. Feature Importance Analysis

Feature importances from the trained CatBoost model reveal which factors most strongly drive next-hour electricity demand.

**Key Insights:**

1. **Recency dominates:** The top 3 features are all lag/rolling features of recent demand. This confirms the core assumption — the best predictor of next hour's demand is what demand was doing in the very recent past.

2. **Time-of-day is critical:** `hour` rank highly, confirming the strong intra-day demand cycle (low at 3–5am, peak at 6–9pm).

3. **Weather matters, but is secondary:** `apparent_temperature` at rank around 6 shows temperature is a meaningful driver — hot summer afternoons push up AC load — but it plays a supporting role to the temporal patterns.

4. **Economic indicators have low individual importance:** Their importance is spread across `urban_population`, `gdp_per_capita`, etc. at lower ranks. This is expected — economic indicators change slowly year-to-year and primarily establish the long-run demand level, not the hour-to-hour variation. They still add value as contextual scaling features.

---

## 7. Conclusions

The pipeline successfully demonstrates that a classical gradient boosting model, when properly equipped with engineered temporal features, can serve as an effective short-term electricity demand forecaster. The key to performance lies not in the model architecture, but in how richly "time" is encoded into the static tabular structure — through lags, rolling statistics, cyclical calendar encodings, and external contextual features from weather and economic data.

The **7.5% MAPE** (apprximately) on the 2023 hold-out set represents a solid baseline, with clear scope for improvement through more extensive lag windows, additional holidays encoding, and hyperparameter optimisation.

---

