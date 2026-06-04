import xarray as xr
import pandas as pd
import numpy as np
import re
import sys
from tqdm import tqdm


CANONICAL_VARS = [
    "xrsa_flux", "xrsb_flux",
    "xrsa_flux_observed", "xrsa_flux_electrons",
    "xrsb_flux_observed", "xrsb_flux_electrons",
    "xrsa_flag", "xrsb_flag",
    "xrsa_flag_excluded", "xrsb_flag_excluded",
    "xrsa1_flag_excluded", "xrsa2_flag_excluded",
    "xrsb1_flag_excluded", "xrsb2_flag_excluded",
    "yaw_flip_flag", "electron_correction_flag",
    "satellite",
]


def load_xrs(path):
    ds = xr.open_dataset(path, decode_times=True)
    ds.attrs["source_file"] = path
    return ds


def normalize_names(ds: xr.Dataset) -> xr.Dataset:
    rename_dict = {}
    for var in ds.variables:
        if re.match(r".*_flags_excluded$", var):
            rename_dict[var] = var.replace("_flags_excluded", "_flag_excluded")
        elif re.match(r".*_flags$", var):
            rename_dict[var] = var.replace("_flags", "_flag")
    return ds.rename(rename_dict)


def enforce_schema(ds: xr.Dataset) -> xr.Dataset:
    for var in CANONICAL_VARS:
        if var not in ds:
            if "flag" in var or "satellite" in var:
                fill_data = np.full(ds.time.shape, "", dtype=object)
            else:
                fill_data = np.full(ds.time.shape, np.nan, dtype=np.float32)
            ds[var] = xr.DataArray(fill_data, dims=["time"], coords={"time": ds.time})
    return ds


def add_flare_class(ds: xr.Dataset) -> xr.Dataset:
    if "xrsb_flux" not in ds:
        ds["flare_class"] = xr.full_like(ds["xrsa_flux"], "", dtype=object)
        return ds

    flux = ds["xrsb_flux"]
    flare = xr.full_like(flux, "A", dtype=object)
    flare = xr.where(flux >= 1e-4, "X", flare)
    flare = xr.where((flux >= 1e-5) & (flux < 1e-4), "M", flare)
    flare = xr.where((flux >= 1e-6) & (flux < 1e-5), "C", flare)
    flare = xr.where((flux >= 1e-7) & (flux < 1e-6), "B", flare)
    ds["flare_class"] = flare
    return ds


def engineer_features(ds: xr.Dataset) -> xr.Dataset:
    # Log features (avoid log10(0) errors)
    ds["log_xrsa"] = xr.where(ds["xrsa_flux"] > 0, np.log10(ds["xrsa_flux"]), np.nan)
    ds["log_xrsb"] = xr.where(ds["xrsb_flux"] > 0, np.log10(ds["xrsb_flux"]), np.nan)

    # Ratio (avoid divide by zero)
    ds["flux_ratio"] = xr.where(ds["xrsa_flux"] != 0, ds["xrsb_flux"] / ds["xrsa_flux"], np.nan)

    # 5-minute rolling mean
    ds["xrsb_5min_mean"] = ds["xrsb_flux"].rolling(time=5, min_periods=1).mean()

    # Electron fraction
    if "xrsa_flux_electrons" in ds and "xrsa_flux_observed" in ds:
        ds["electron_fraction"] = xr.where(
            ds["xrsa_flux_observed"] != 0,
            ds["xrsa_flux_electrons"] / ds["xrsa_flux_observed"],
            np.nan
        )

    ds = add_flare_class(ds)

    ds["is_flare"] = (ds["xrsb_flux"] >= 1e-6)
    ds["is_m_or_x"] = (ds["xrsb_flux"] >= 1e-5).astype(int)
    ds["is_m_or_x"] = ds["is_m_or_x"].rolling(time=10, center=True).max()

    # Peak flux in next 30 / 60 minutes
    ds["future_30min_peak"] = ds["xrsb_flux"].rolling(time=30, min_periods=1).max().shift(time=-30)
    ds["future_60min_peak"] = ds["xrsb_flux"].rolling(time=60, min_periods=1).max().shift(time=-60)

    return ds


def process_file(path):
    ds = xr.open_dataset(path)
    ds = normalize_names(ds)
    ds = enforce_schema(ds)
    ds = engineer_features(ds)
    return ds

def process_dataset(ds):
    ds = normalize_names(ds)
    print("Data Normalized")
    ds = enforce_schema(ds)
    print("Data Schema Enforced")
    ds = engineer_features(ds)
    print("Data Features Engineered")
    return ds


def prepare_overlap(ds):
    ds = ds.sortby("time")
    ds = ds.resample(time="1min").mean()
    return ds

def get_overlap(ds1, ds2):
    ds1 = prepare_overlap(ds1)
    ds2 = prepare_overlap(ds2)
    common_times = np.intersect1d(ds1.time.values, ds2.time.values)
    if len(common_times) == 0:
        return None
    return pd.Timestamp(common_times[0]), pd.Timestamp(common_times[-1])


def normalize_time_index(df):
    idx = pd.to_datetime(df.index, utc=True)  
    idx = idx.tz_convert("UTC").tz_localize(None)  
    df.index = idx
    return df


def stitch_with_scaling_rolling(ds_old, ds_new, flag_keywords=("flag", "flare_class")):
    df_old = ds_old.to_dataframe()
    df_new = ds_new.to_dataframe()
    df_old = normalize_time_index(df_old)
    df_new = normalize_time_index(df_new)

    df_old = df_old[~df_old.index.duplicated(keep="first")]
    df_new = df_new[~df_new.index.duplicated(keep="first")]
    all_cols = df_old.columns.union(df_new.columns)
    df_old = df_old.reindex(columns=all_cols)
    df_new = df_new.reindex(columns=all_cols)

    df = df_old.combine_first(df_new)
    overlap = df_old.index.intersection(df_new.index)
    if len(overlap) == 0:
        return df.sort_index().to_xarray()

    A = df_old.loc[overlap]
    B = df_new.loc[overlap]

    weights = pd.Series(np.linspace(0.0, 1.0, len(overlap)), index=overlap)

    for col in all_cols:
        if col not in A or col not in B:
            continue

        a = A[col]
        b = B[col]

        if not np.issubdtype(a.dtype, np.number):
            df.loc[overlap, col] = b.where(b.notna(), a)
            continue

        if any(k in col.lower() for k in flag_keywords):
            df.loc[overlap, col] = np.maximum(a.fillna(0), b.fillna(0))
            continue

        a_aligned, b_aligned = a.align(b, join="inner")
        valid = a_aligned.notna() & b_aligned.notna()

        scale = a_aligned[valid].mean() / b_aligned[valid].mean() if valid.any() else 1.0
        b_scaled = b_aligned * scale

        w = pd.Series(np.linspace(0.0, 1.0, len(a_aligned)), index=a_aligned.index)
        blended = a_aligned * (1 - w) + b_scaled * w

        blended = blended.where(valid, a_aligned.combine_first(b_aligned))

        df.loc[a_aligned.index, col] = blended

    return df.sort_index().to_xarray()


def run_pipeline(filepaths):
    for index, path in enumerate(filepaths):
        processed_ds = process_file(path)

        if index ==0:
            final_ds = processed_ds
            continue

        final_ds = stitch_with_scaling_rolling(processed_ds, final_ds, window=5, flag_keywords=("flag",))

    return final_ds



if __name__ == "__main__":
    filepaths = [
        'sci_xrsf-l2-avg1m_g08_s19950103_e20030616_v1-0-0.nc',
        'sci_xrsf-l2-avg1m_g10_s19980701_e20091201_v1-0-0.nc',
        'sci_xrsf-l2-avg1m_g11_s20060601_e20080210_v1-0-0.nc',
        'sci_xrsf-l2-avg1m_g14_s20090919_e20200304_v2-2-1.nc',
        'sci_xrsf-l2-avg1m_g15_s20100407_e20200304_v2-2-1.nc',
        'sci_xrsf-l2-avg1m_g16_s20170207_e20250406_v2-2-1.nc',
        'sci_xrsf-l2-avg1m_g17_s20180601_e20230110_v2-2-1.nc',
        'sci_xrsf-l2-avg1m_g18_s20220617_e20260216_v2-2-1.nc'
    ]

    ds = run_pipeline(filepaths)
    encoding = {var: {'zlib': True, 'complevel': 4} for var in ds.data_vars}
    ds.to_netcdf('combined_ds.nc', format='NETCDF4', encoding=encoding)