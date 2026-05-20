"""
Module 1 – Data Ingestion
==========================
Handles Kaggle API download, local CSV loading, and synthetic
data generation as a fallback for the ADAS-EV dataset.
"""

import os
import glob
import numpy as np
import pandas as pd


class DataIngestion:
    """
    Responsible for all data acquisition paths:
    1. Kaggle API download  →  preferred
    2. Local file detection →  if already downloaded
    3. Synthetic generation →  fallback for offline / demo runs
    """

    # Realistic ADAS-EV column schema inferred from dataset description
    SYNTHETIC_COLUMNS = [
        "timestamp",
        "vehicle_speed_kmh",
        "battery_soc_pct",
        "motor_torque_nm",
        "regen_braking_power_kw",
        "acceleration_ms2",
        "steering_angle_deg",
        "ambient_temp_c",
        "road_friction_coeff",
        "radar_front_dist_m",
        "camera_lane_offset_m",
        "lidar_obstacle_dist_m",
        "gps_speed_kmh",
        "throttle_pct",
        "brake_pressure_bar",
        "adas_alert_level",        # 0 = safe, 1 = warning, 2 = critical
        "driving_mode",            # 0 = normal, 1 = sport, 2 = eco
        "road_type",               # 0 = urban, 1 = highway, 2 = rural
    ]

    def __init__(self, kaggle_dataset: str, data_dir: str = "data"):
        self.kaggle_dataset = kaggle_dataset
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

    # ── Public API ────────────────────────────────────────────────────────

    def load(self) -> pd.DataFrame | None:
        """Try Kaggle API, then local files. Returns None if both fail."""
        df = self._try_kaggle_download()
        if df is not None:
            return df
        df = self._try_local_csv()
        return df

    def generate_synthetic(self, n_rows: int = 5_000, seed: int = 42) -> pd.DataFrame:
        """
        Generates a realistic ADAS-EV dataset with controlled noise,
        missing values, duplicates, and type corruptions so every
        cleaning / analysis step has something meaningful to work on.
        """
        rng = np.random.default_rng(seed)
        n = n_rows

        # Time axis – 1 Hz sampling
        timestamps = pd.date_range("2024-01-01", periods=n, freq="1s")

        # Physics-inspired signals
        speed       = np.clip(rng.normal(60, 25, n), 0, 130)           # km/h
        soc         = np.clip(80 - np.cumsum(rng.uniform(0, 0.02, n)), 10, 100)
        torque      = np.clip(rng.normal(120, 40, n), -200, 300)       # Nm
        regen       = np.where(torque < 0, np.abs(torque) * 0.008, 0)  # kW
        accel       = np.clip(rng.normal(0, 2.5, n), -8, 8)            # m/s²
        steering    = rng.normal(0, 12, n)                             # deg
        temp        = rng.normal(28, 6, n)                             # °C
        friction    = np.clip(rng.beta(5, 2, n), 0.2, 1.0)
        radar_dist  = np.clip(rng.exponential(40, n), 1, 200)          # m
        lane_offset = rng.normal(0, 0.15, n)                           # m
        lidar_dist  = np.clip(rng.exponential(30, n), 1, 150)
        gps_speed   = speed + rng.normal(0, 1.5, n)                    # slight noise
        throttle    = np.clip(rng.beta(2, 3, n) * 100, 0, 100)        # %
        brake_psi   = np.clip(rng.exponential(3, n), 0, 30)           # bar

        # Categorical
        alert_level  = rng.choice([0, 1, 2], n, p=[0.80, 0.15, 0.05])
        driving_mode = rng.choice([0, 1, 2], n, p=[0.60, 0.20, 0.20])
        road_type    = rng.choice([0, 1, 2], n, p=[0.45, 0.35, 0.20])

        df = pd.DataFrame({
            "timestamp":              timestamps,
            "vehicle_speed_kmh":      speed,
            "battery_soc_pct":        soc,
            "motor_torque_nm":        torque,
            "regen_braking_power_kw": regen,
            "acceleration_ms2":       accel,
            "steering_angle_deg":     steering,
            "ambient_temp_c":         temp,
            "road_friction_coeff":    friction,
            "radar_front_dist_m":     radar_dist,
            "camera_lane_offset_m":   lane_offset,
            "lidar_obstacle_dist_m":  lidar_dist,
            "gps_speed_kmh":          gps_speed,
            "throttle_pct":           throttle,
            "brake_pressure_bar":     brake_psi,
            "adas_alert_level":       alert_level,
            "driving_mode":           driving_mode,
            "road_type":              road_type,
        })

        # ── Inject realistic data quality issues ──────────────────────────
        # 1. Missing values (~3 % across sensor columns)
        sensor_cols = [c for c in df.columns
                       if c not in ("timestamp", "adas_alert_level",
                                    "driving_mode", "road_type")]
        for col in sensor_cols:
            mask = rng.random(n) < 0.03
            df.loc[mask, col] = np.nan

        # 2. Duplicate rows (~0.5 %)
        dup_idx = rng.choice(n, size=int(n * 0.005), replace=False)
        df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)

        # 3. Type corruption – speed column gets some string entries
        corrupt_idx = rng.choice(len(df), size=20, replace=False)
        # Cast to object dtype first so strings can be stored
        df["vehicle_speed_kmh"] = df["vehicle_speed_kmh"].astype(object)
        for idx in corrupt_idx:
            df.at[idx, "vehicle_speed_kmh"] = "ERROR"

        # 4. Physical outliers – a handful of impossible sensor readings
        outlier_idx = rng.choice(len(df), size=10, replace=False)
        df.loc[outlier_idx, "battery_soc_pct"]   = 999.0
        df.loc[outlier_idx, "motor_torque_nm"]   = -9999.0

        print(f"  ✓  Synthetic dataset: {len(df):,} rows, "
              f"{df.isnull().sum().sum()} NaN cells, "
              f"{len(dup_idx)} duplicates injected.")
        return df

    # ── Private helpers ───────────────────────────────────────────────────

    def _try_kaggle_download(self) -> pd.DataFrame | None:
        """
        Download via the Kaggle CLI.  Requires ~/.kaggle/kaggle.json
        (or KAGGLE_USERNAME / KAGGLE_KEY env vars).
        """
        try:
            import subprocess, json, pathlib

            cred_file = pathlib.Path.home() / ".kaggle" / "kaggle.json"
            has_env   = ("KAGGLE_USERNAME" in os.environ and
                         "KAGGLE_KEY"      in os.environ)

            if not cred_file.exists() and not has_env:
                print("  ℹ  Kaggle credentials not found – skipping API download.")
                return None

            print(f"  ↓  Downloading {self.kaggle_dataset} via Kaggle API …")
            result = subprocess.run(
                ["kaggle", "datasets", "download", "-d", self.kaggle_dataset,
                 "-p", self.data_dir, "--unzip"],
                capture_output=True, text=True, timeout=120
            )
            if result.returncode != 0:
                print(f"  ✗  Kaggle CLI error: {result.stderr.strip()}")
                return None

            return self._try_local_csv()

        except Exception as exc:
            print(f"  ✗  Kaggle download failed: {exc}")
            return None

    def _try_local_csv(self) -> pd.DataFrame | None:
        """Scan data_dir for any CSV files and load the first one found."""
        try:
            csv_files = (glob.glob(os.path.join(self.data_dir, "*.csv")) +
                         glob.glob(os.path.join(self.data_dir, "**", "*.csv"),
                                   recursive=True))
            if not csv_files:
                print("  ℹ  No CSV files found in data/")
                return None

            path = csv_files[0]
            print(f"  ↑  Loading local file: {path}")
            df = pd.read_csv(path, low_memory=False)
            return df

        except Exception as exc:
            print(f"  ✗  Local CSV load failed: {exc}")
            return None
