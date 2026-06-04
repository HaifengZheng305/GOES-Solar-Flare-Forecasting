Project Presentation:

https://www.youtube.com/watch?v=w5FbteSx8R4

GOES XRS Data Pipeline & Database Setup

[!CAUTION] **Resource Warning:** The fully compiled database is approximately **5 GB** in size. Operations involving stitching, resampling, or converting large time-series segments to DataFrames can be memory-intensive. Ensure your system has sufficient RAM (16GB+ recommended) to avoid crashes during the initial build or large incremental updates.


## Table of Contents:

- Project Overview
- Part 1 — Data Pipeline & Database Setup
- Part 2 — Radio Blackout Forecasting Model
- Part 3 — Interactive Viewer

##Project Overview:

Solar activity, while relatively infrequent, has the potential to disrupt critical communication systems. Currently, the interpretation of X-ray radiation data is primarily limited to aviation, satellite, and communication professionals, who use it to monitor solar conditions and take preventative measures. These disruptions can have immediate operational consequences; for example, collision risk in aviation can increase within one minute of a radio communication blackout (Palacios & Hansman, 2018).

Despite the availability of this data, there is no accessible platform that enables the general public to easily understand or interpret radio blackout risk.

Problem Definition:
Although X-ray flux data is publicly available and has been shown to correlate with solar flare intensity (Winter & Balasubramaniam, 2015), existing tools are largely designed for experts and focus on displaying current or historical measurements rather than forecasting future events. As a result, non-expert users lack the ability to anticipate disruptions or understand their geographic impact.   

This project addresses two key gaps: (1) the absence of short-term forecasting of X-ray flux and (2) the lack of intuitive, geographically contextualized representations of radio blackout risk.
We propose a system that forecasts short-term changes in X-ray flux based on Solar X-ray flux data aggregated from multiple generations of the Geostationary Operational Environmental Satellite (GOES) series and translates these predictions into visual maps of radio blackout risk across the sunlit side of Earth. By combining prediction with clear visualization, the system aims to make space weather information more accessible and actionable for both experts and the general public.


[!Part 1 -  GOES XRS Data Pipeline & Database Setup]


## Prerequisites

Ensure you have the following Python libraries installed:

- Data Handling: xarray, pandas, numpy, netCDF4
- Web/Scraping: requests, beautifulsoup4
- Progress Tracking: tqdm

## Core Features

- Schema Normalization: Automatically maps historical and modern GOES variable names to a canonical format.
- Feature Engineering: Calculates flux logs, ratios, 5-minute rolling means, and flare classifications (A, B, C, M, X).
- Smart Stitching: When satellite coverage overlaps, the pipeline applies a linear blend and scaling factor to ensure a smooth transition between sensors.
- Incremental Updates: Logic to check the latest timestamp in the database and fetch only the missing 1-day, 7-day, or historical files needed to bring it current.

## Database Setup Guide

Starting from the ProcessDB.py file:

1. Initializing from Local Files

If you have a collection of .nc files locally, use the run_pipeline function to create a master NetCDF, then initialize the database:

```python
# 1. Process and combine local files 
filepaths = ['file1.nc', 'file2.nc'] 
combined_ds = run_pipeline(filepaths) 

# 2. Load into SQLite 
init_DB_from_ds(combined_ds, "Goes_xrs.db", table="GOES_xrs_data")
```
  

2. Initializing from Web (Recommended for Fresh Setup)

You can build the entire database from scratch using NOAA's remote repositories. The init_DB_from_web function iterates through a list of satellite URLs, processes them, and populates the database.

```python
# Uncomment the initialization call in the __main__ block:
init_DB_from_web(web_addresses, "Goes_xrs.db", "GOES_xrs_data")
```
  

3. Incremental Updates

To keep your database up to date without re-downloading historical data, use update_incremental. This function detects the "gap" between your local data and the current time and selects the appropriate source.

```python
update_incremental("Goes_xrs.db", "GOES_xrs_data")
```

Once the chosen functions have been initialized run the file with
```bash
python ProcessDB.py
```
## Data Schema

The resulting SQLite table (GOES_xrs_data) includes:

- time: Primary index (UTC).
- xrsa_flux / xrsb_flux: Cleaned solar flux values.
- flare_class: Categorical flare intensity.
- satellite: Source satellite ID (e.g., "GOES-16").
- Engineered Features: log_xrsb, flux_ratio, is_flare, and future_60min_peak.

## Important Notes

Timezones: The pipeline strictly enforces UTC.

Duplicate Prevention: The stitching logic identifies overlapping time ranges and ensures that data from a new satellite is merged into the existing record rather than creating duplicate timestamps.


[!Part 2 - Radio Blackout Forecasting Model]

## Requirements
To run the associated notebook, the following environment is required:
* **Python Libraries:** `pandas`, `numpy`, `xgboost`, `scikit-learn`, `sqlite3`, `matplotlib`, `seaborn`, `xarray`, `pickle`.
* **Data Access:** Steps for GCS bucket authentication to download the database file.

## Instructions
1. **Authentication:** Run the GCP authentication cells if pulling data from the cloud storage bucket.
2. **Preprocessing:** Execute cells for filtering flags, handling temporal gaps, and calculating derivatives.
3. **Training:** The XGBoost model is trained on the pre-2022 dataset.
4. **Evaluation:** Evaluation metrics on the 2026 test set.

## Data Source
The model utilizes Solar X-ray flux data from the **Geostationary Operational Environmental Satellite (GOES)** series, spanning 1995 to 2026. 
* **Storage Format:** SQLite database (`Goes_xrs.db`).
* **Data Range:** Covers Solar Cycles 23, 24, and 25.
* **Filtering:** Only reliable observations with valid measurement flags (`xrsa_flag = 0` and `xrsb_flag = 0`) are used to ensure data quality.

## Methodology
### 1. Feature Engineering
The model incorporates physics-informed features to capture flare dynamics: 
* **Logarithmic Transformation:** Applied to flux values to stabilize variance across multiple orders of magnitude. 
* **Flux Ratio:** Proxy for plasma temperature (`XRSA / XRSB`). 
* **Rolling Mean:** 5-minute smoothing for transient spikes. 
* **Kinematic Features:** Flux velocity (1st derivative) and acceleration (2nd derivative) to capture rapid flare onset.

### 2. Modeling
An **XGBoost (Gradient Boosting)** model is used to predict the logarithm of future X-ray flux peaks over a **30-minute horizon**. 
* **Training Set:** Historical GOES data from 1995 to 2022 (Cycles 23 and 24). 
* **Testing Set:** Isolated 2026 dataset (Cycle 25) to test generalization across unseen solar cycles. 
* **Hyperparameters:** `max_depth` is constrained to 5 to prevent cycle-specific overfitting. 

## Performance Metrics
The model demonstrated strong predictive capability on the 2026 test set: 
* **R² Score:** 0.8295 (Explains ~83% of flux variance). 
* **MAE:** 0.1022.
* **Key Predictors:** `log_xrsb` and its 5-minute mean are the strongest predictors.

[!Part 3 — Interactive Viewer]

1. Run the database setup script to generate the database:
```bash
   python create_db.py   # or whatever the command is
```
   This will create `db_final.db` in the project root.

2. Open `index.html` in your browser (or serve it locally with `npx serve .`).

3. When prompted, select the `db_final.db` file. 
** please use the sample.db when running for the sample**
