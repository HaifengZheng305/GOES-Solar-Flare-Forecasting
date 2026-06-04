import sqlite3
import xarray as xr
import pandas as pd
import numpy as np
import re
import sys
import requests
from datetime import datetime, timezone
import io
from bs4 import BeautifulSoup
from urllib.parse import urljoin

from ProcessDataSet import process_dataset, stitch_with_scaling_rolling

BASE = "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goes18/l2/data/xrsf-l2-avg1m_science/"

def add_missing_columns(conn, table, df):
    cur = conn.cursor()
    cur.execute(f"PRAGMA table_info({table})")
    existing_cols = [col[1] for col in cur.fetchall()]

    for col in df.columns:
        if col not in existing_cols:
            if df[col].dtype.kind in ("i", "f"):  
                col_type = "REAL"
            else:  
                col_type = "TEXT"
            cur.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_type}")
    conn.commit()

def ensure_indexes(conn, table):
    """Ensures necessary indexes exist for fast lookups."""
    cur = conn.cursor()
    # Index on 'time' for the 24-hour lookups
    cur.execute(f"CREATE INDEX IF NOT EXISTS idx_{table}_time ON {table}(time)")
    # Index on 'satellite' for the membership checks
    cur.execute(f"CREATE INDEX IF NOT EXISTS idx_{table}_sat ON {table}(satellite)")
    conn.commit()

def stitch_nc_with_db(
    ds_new,
    db_path,
    table="GOES_xrs_data",
    window=5,
    flag_keywords=("flag", "flare_class")
):
    if "satellite" not in ds_new:
        raise ValueError("ds_new must contain a 'satellite' variable")

    new_sat = str(ds_new["satellite"].values[0])
    new_start = pd.to_datetime(ds_new.time.values.min(), utc=True) - pd.Timedelta(hours=24)
    new_end   = pd.to_datetime(ds_new.time.values.max(), utc=True)

    conn = sqlite3.connect(db_path)

    # --- NEW: Ensure indexes exist before querying for better performance ---
    ensure_indexes(conn, table)

    query = f"""
        SELECT *
        FROM {table}
        WHERE time BETWEEN ?
        AND ?
    """

    df_old = pd.read_sql(
        query,
        conn,
        params=(
            new_start.strftime('%Y-%m-%dT%H:%M:%SZ'),
            new_end.strftime('%Y-%m-%dT%H:%M:%SZ')
        ),
        parse_dates=["time"]
    )

    if df_old.empty:
        df_new = ds_new.to_dataframe().reset_index()
        df_new["satellite"] = new_sat
        add_missing_columns(conn, table, df_new)

        max_sql_vars = 999
        cols = len(df_new.columns)
        chunksize = max(1, max_sql_vars // cols)

        df_new.to_sql(
            table,
            conn,
            if_exists="append",
            index=False,
            method="multi",
            chunksize=chunksize
        )
        conn.commit() # Ensure data is written
        conn.close()
        return ds_new

    existing_sats = set(
        s for row in df_old["satellite"].dropna()
        for s in str(row).split(",")
    )

    if new_sat in existing_sats:
        conn.close()
        return None

    df_old["time"] = pd.to_datetime(df_old["time"], utc=True)
    ds_old = df_old.set_index("time").to_xarray()
    ds_combined = stitch_with_scaling_rolling(
        ds_old,
        ds_new,
        flag_keywords=flag_keywords
    )

    df_combined = ds_combined.to_dataframe().reset_index()
    existing_times = set(df_old["time"])

    df_insert = df_combined[
        ~df_combined["time"].isin(existing_times)
    ]

    if df_insert.empty:
        conn.close()
        return ds_combined

    add_missing_columns(conn, table, df_insert)
    max_sql_vars = 999
    cols = len(df_insert.columns)
    chunksize = max(1, max_sql_vars // cols)

    df_insert.to_sql(
        table,
        conn,
        if_exists="append",
        index=False,
        method="multi",
        chunksize=chunksize
    )

    conn.commit()
    conn.close()

    return ds_combined


def fetch_goes_data(url):
    """
    Fetch GOES data from SWPC/NOAA.
    Automatically handles JSON or NetCDF files.
    Returns an xarray.Dataset.
    """
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()

    content_type = resp.headers.get("Content-Type", "").lower()
    
    if "application/json" in content_type or url.endswith(".json"):
        data = resp.json()
        if not data:
            print("No data returned from JSON feed")
            return None
        df = pd.DataFrame(data)
        df = df.pivot(index="time_tag", columns="energy", values="observed_flux")
        df.rename(columns={"0.05-0.4nm": "flux_short", "0.1-0.8nm": "flux_long"}, inplace=True)
        df = df.reset_index()
        df["time"] = pd.to_datetime(df["time_tag"], utc=True)
        df = df.drop(columns=["time_tag"])
        ds = df.set_index("time").to_xarray()
        return ds

    elif "application/x-netcdf" in content_type or url.endswith(".nc"):
        ds = xr.open_dataset(io.BytesIO(resp.content))
        return ds

    else:
        print(f"Unknown content type: {content_type}")
        return None


def update_goes_flux(db_path, table="GOES_xrs_data", URL = "https://services.swpc.noaa.gov/json/goes/primary/xrays-1-day.json"):
    ds = fetch_goes_data(URL)
    if ds is None:
        print("Skipping update, no data fetched.")
        return
    print("Retrieved Data")
    ds = process_dataset(ds)
    stitch_nc_with_db(ds, db_path, table)


def get_latest_timestamp(db_path, table="GOES_xrs_data"):
    conn = sqlite3.connect(db_path)
    result = pd.read_sql(f"SELECT MAX(time) as max_time FROM {table}", conn)
    conn.close()

    if result["max_time"][0] is None:
        return None

    return pd.to_datetime(result["max_time"][0], utc=True)


def get_missing_range(db_path, table="GOES_xrs_data"):
    latest_db_time = get_latest_timestamp(db_path, table)
    now = datetime.now(timezone.utc)

    if latest_db_time is None:
        raise ValueError("Database is empty — need initial backfill.")

    delta = now - latest_db_time
    return latest_db_time, now, delta


def update_incremental(db_path, table="GOES_xrs_data"):

    latest_db_time, now, delta = get_missing_range(db_path)
    if delta.days <= 1:
        update_goes_flux(db_path, table, URL="https://services.swpc.noaa.gov/json/goes/secondary/xrays-1-day.json")
    elif delta.days <= 7:
        update_goes_flux(db_path, table, URL="https://services.swpc.noaa.gov/json/goes/secondary/xrays-7-day.json")
    else:
        update_goes_flux(db_path, table, URL=get_latest_goes_file())


def init_DB_from_nc(nc_filepath, db_path, table="GOES_xrs_data"):
    ds = xr.open_dataset(nc_filepath)
    df = ds.to_dataframe().reset_index()
    conn = sqlite3.connect(db_path)
    df.to_sql(table, conn, if_exists="replace", index=False)
    cur = conn.cursor()
    cur.execute(f"CREATE INDEX IF NOT EXISTS idx_{table}_time ON {table}(time)")
    cur.execute(f"CREATE INDEX IF NOT EXISTS idx_{table}_sat ON {table}(satellite)")
    conn.commit()
    conn.close()


def init_DB_from_ds(ds, db_path, table="GOES_xrs_data"):
    df = ds.to_dataframe().reset_index()
    conn = sqlite3.connect(db_path)
    df.to_sql(table, conn, if_exists="replace", index=False)
    cur = conn.cursor()
    cur.execute(f"CREATE INDEX IF NOT EXISTS idx_{table}_time ON {table}(time)")
    cur.execute(f"CREATE INDEX IF NOT EXISTS idx_{table}_sat ON {table}(satellite)")
    conn.commit()
    conn.close()


def get_latest_goes_file():
    r = requests.get(BASE)
    soup = BeautifulSoup(r.text, "html.parser")
    files = []
    for link in soup.find_all("a"):
        href = link.get("href")
        if href and href.endswith(".nc"):
            files.append(href)
    if not files:
        raise RuntimeError("No NetCDF files found")
    files.sort()
    latest = files[-1]
    return urljoin(BASE, latest)


def init_DB_from_web(web_addresses, db_path, table="GOES_xrs_data"):
    for index, address in enumerate(web_addresses):
        print(f"Processing dataset {index+1}")
        if index ==0:
            ds = fetch_goes_data(address)
            ds = process_dataset(ds)
            init_DB_from_ds(ds, db_path, table)
        else:
            update_goes_flux(db_path, table, URL=address)

    print(f"Processing latest dataset")
    latest = get_latest_goes_file()
    update_goes_flux(db_path, table, URL=latest)
            

if __name__ == "__main__":
    nc_filepath = "combined_ds.nc"
    db_path = "Goes_xrs.db"
    table_name="GOES_xrs_data"
    web_addresses = [
        "https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/science/xrs/goes08/xrsf-l2-avg1m_science/sci_xrsf-l2-avg1m_g08_s19950103_e20030616_v1-0-0.nc",
        "https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/science/xrs/goes09/xrsf-l2-avg1m_science/sci_xrsf-l2-avg1m_g09_s19960401_e19980728_v1-0-0.nc",
        "https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/science/xrs/goes10/xrsf-l2-avg1m_science/sci_xrsf-l2-avg1m_g10_s19980701_e20091201_v1-0-0.nc",
        "https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/science/xrs/goes11/xrsf-l2-avg1m_science/sci_xrsf-l2-avg1m_g11_s20060601_e20080210_v1-0-0.nc",
        "https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/science/xrs/goes12/xrsf-l2-avg1m_science/sci_xrsf-l2-avg1m_g12_s20030110_e20070412_v1-0-0.nc",
        "https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/science/xrs/goes13/xrsf-l2-avg1m_science/sci_xrsf-l2-avg1m_g13_s20130607_e20171214_v2-2-1.nc",
        "https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/science/xrs/goes14/xrsf-l2-avg1m_science/sci_xrsf-l2-avg1m_g14_s20090919_e20200304_v2-2-1.nc",
        "https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/science/xrs/goes15/xrsf-l2-avg1m_science/sci_xrsf-l2-avg1m_g15_s20100407_e20200304_v2-2-1.nc",
        "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goes16/l2/data/xrsf-l2-avg1m_science/sci_xrsf-l2-avg1m_g16_s20170207_e20250406_v2-2-1.nc",
        "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goes17/l2/data/xrsf-l2-avg1m_science/sci_xrsf-l2-avg1m_g17_s20180601_e20230110_v2-2-1.nc",
    ]


    init_DB_from_web(web_addresses, db_path, table_name)

    #update_incremental(db_path, table_name)
    
