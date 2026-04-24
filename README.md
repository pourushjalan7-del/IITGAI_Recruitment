# Predictive Paradox — Electricity Demand Forecasting

> **IITG.ai Recruitment Task** | Short-term grid power demand forecasting using classical ML

---

## Problem Statement

Accurate electricity demand forecasting is critical for power grid stability. Overestimating demand leads to wasted generation and financial losses; underestimating causes grid instability and load shedding.

This project builds a machine learning pipeline to **forecast the next hour's electricity demand (`demand_mw`)**  using historical consumption data, environmental factors, and macroeconomic indicators.

---

## Repository Structure

```
├── Submission.ipynb                  # End-to-end pipeline: EDA → preprocessing → modelling
├── Report.md                  # Summary report (data handling, features, insights)
├── Dataset/
│   ├── PGCB_date_power_demand.xlsx   # Hourly demand & generation data (target source)
│   ├── weather_data.xlsx             # Hourly environmental data
│   └── economic_full_1.csv           # Annual macroeconomic indicators (World Bank)
└── README.md
```

---

## Datasets

| File | Description | Granularity |
|------|-------------|-------------|
| `PGCB_date_power_demand.xlsx` | Hourly demand, generation, load shedding, and generation mix by source | Hourly |
| `weather_data.xlsx` | Temperature, humidity, precipitation, dew point, soil temperature, cloud cover | Hourly |
| `economic_full_1.csv` | World Bank macroeconomic indicators for Bangladesh (GDP, urban population, electricity access, etc.) | Annual |

---

## Pipeline Overview

```
Raw Data
   │
   ├── EDA (raw distributions, missing values, timestamp gaps, outlier profiling)
   │
   ├── Data Preparation
   │     ├── Timestamp standardisation (floor to hour, deduplicate)
   │     ├── Hourly reindex + linear interpolation for gaps
   │     ├── IQR 3× anomaly removal on demand_mw
   │     └── Economic data joined by calendar year (forward-filled)
   │
   ├── Feature Engineering
   │     ├── Calendar features (hour, day of week, month, is_weekend, is_peak)
   │     ├── Lag features (1h, 2h, 3h, 24h, 48h, 168h)
   │     ├── Rolling aggregates (mean/std over 3h, 6h, 24h windows)
   │     └── Weather + economic features
   │
   ├── Train / Test Split
   │     └── Chronological — train: up to 2022, test: all of 2023 (zero leakage)
   │
   └── Modelling
         └── CatBoostRegressor (tree-based, compliant with task constraints)
```

---

## Author

Pourush Jalan — submitted for IITG.ai Recruitment | Predictive Paradox
