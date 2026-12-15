"""Loading, cleaning and feature engineering."""
import numpy as np
import pandas as pd

FEATURES = [
    "Global_active_power", "Global_reactive_power", "Voltage", "Global_intensity",
    "Sub_metering_1", "Sub_metering_2", "Sub_metering_3", "Sub_metering_remainder",
    "Hour_sin", "Hour_cos", "Month_sin", "Month_cos",
    "is_peak_hour", "is_winter", "is_weekend",
]


def load_data(path):
    """Read the raw UCI file; '?' marks a missing value."""
    df = pd.read_csv(path, sep=";", na_values="?", low_memory=False)
    df["Datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    return df.drop(columns=["Date", "Time"]).set_index("Datetime")


def clean_data(df):
    """Drop missing rows and repeated timestamps."""
    df = df.dropna()
    return df[~df.index.duplicated()]


def add_features(df):
    """Add time features and the energy not covered by the sub-meters."""
    df = df.copy()
    hour, month = df.index.hour, df.index.month
    df["Hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["Hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["Month_sin"] = np.sin(2 * np.pi * month / 12)
    df["Month_cos"] = np.cos(2 * np.pi * month / 12)
    df["is_peak_hour"] = hour.isin([19, 20, 21]).astype(int)
    df["is_winter"] = month.isin([12, 1, 2]).astype(int)
    df["is_weekend"] = df.index.dayofweek.isin([5, 6]).astype(int)
    used = df[["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]].sum(axis=1)
    df["Sub_metering_remainder"] = (df["Global_active_power"] * 1000 / 60 - used).clip(lower=0)
    return df
