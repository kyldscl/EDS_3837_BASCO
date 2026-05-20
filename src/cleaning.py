"""
Module 2 – Data Cleaning
=========================
Handles all data-quality steps:
  • Type coercion / corruption repair
  • Missing-value detection & imputation
  • Duplicate removal
  • Physical-range validation (outlier clipping)
"""

import numpy as np
import pandas as pd


class DataCleaner:
    """
    Applies a deterministic, auditable cleaning pipeline.
    Every step is wrapped in try-except so a single bad column
    never aborts the entire run.
    """

    # Physical plausibility bounds for ADAS-EV signals
    BOUNDS = {
        "vehicle_speed_kmh":      (0,    180),
        "battery_soc_pct":        (0,    100),
        "motor_torque_nm":        (-300, 300),
        "regen_braking_power_kw": (0,    150),
        "acceleration_ms2":       (-15,  15),
        "steering_angle_deg":     (-540, 540),
        "ambient_temp_c":         (-40,  60),
        "road_friction_coeff":    (0,    1),
        "radar_front_dist_m":     (0,    300),
        "camera_lane_offset_m":   (-3,   3),
        "lidar_obstacle_dist_m":  (0,    200),
        "gps_speed_kmh":          (0,    180),
        "throttle_pct":           (0,    100),
        "brake_pressure_bar":     (0,    50),
    }

    # ── Public API ────────────────────────────────────────────────────────

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        original_len = len(df)

        df = self._repair_dtypes(df)
        df = self._remove_duplicates(df, original_len)
        df = self._handle_missing(df)
        df = self._clip_outliers(df)
        df = self._ensure_numeric_categories(df)

        print(f"  ✓  Cleaning done — "
              f"{original_len:,} → {len(df):,} rows retained.")
        return df

    # ── Private steps ─────────────────────────────────────────────────────

    def _repair_dtypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Coerce columns that should be numeric but contain strings."""
        print("    [clean] Repairing data types …")
        numeric_candidates = [c for c in df.columns if c != "timestamp"]
        repaired = 0
        for col in numeric_candidates:
            if df[col].dtype == object:
                try:
                    before_nulls = df[col].isnull().sum()
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                    after_nulls  = df[col].isnull().sum()
                    n_corrupted  = after_nulls - before_nulls
                    if n_corrupted > 0:
                        print(f"       {col}: {n_corrupted} corrupted → NaN")
                    repaired += 1
                except Exception as exc:
                    print(f"       WARNING – could not coerce {col}: {exc}")
        print(f"       Checked {repaired} columns for type corruption.")
        return df

    def _remove_duplicates(self, df: pd.DataFrame, original_len: int) -> pd.DataFrame:
        """Drop exact duplicate rows, ignoring the timestamp if present."""
        print("    [clean] Removing duplicates …")
        try:
            cols = [c for c in df.columns if c != "timestamp"]
            before = len(df)
            df = df.drop_duplicates(subset=cols).reset_index(drop=True)
            removed = before - len(df)
            print(f"       Removed {removed} duplicate rows.")
        except Exception as exc:
            print(f"       WARNING – duplicate removal failed: {exc}")
        return df

    def _handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Strategy:
          • Numeric sensor columns  → median imputation (robust to outliers)
          • Categorical columns     → mode imputation
        """
        print("    [clean] Handling missing values …")
        try:
            total_missing = df.isnull().sum().sum()
            print(f"       Total NaN cells found: {total_missing}")

            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            cat_cols     = df.select_dtypes(exclude=[np.number]).columns.tolist()
            cat_cols     = [c for c in cat_cols if c != "timestamp"]

            for col in numeric_cols:
                n_missing = df[col].isnull().sum()
                if n_missing > 0:
                    median_val = np.nanmedian(df[col].values)
                    df[col].fillna(median_val, inplace=True)
                    print(f"       {col}: {n_missing} NaN → median={median_val:.3f}")

            for col in cat_cols:
                n_missing = df[col].isnull().sum()
                if n_missing > 0:
                    mode_val = df[col].mode()[0]
                    df[col].fillna(mode_val, inplace=True)
                    print(f"       {col}: {n_missing} NaN → mode='{mode_val}'")

        except Exception as exc:
            print(f"       WARNING – missing-value handling error: {exc}")
        return df

    def _clip_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clip readings outside physical plausibility bounds."""
        print("    [clean] Clipping physical outliers …")
        for col, (lo, hi) in self.BOUNDS.items():
            if col not in df.columns:
                continue
            try:
                out_of_range = ((df[col] < lo) | (df[col] > hi)).sum()
                if out_of_range > 0:
                    df[col] = df[col].clip(lo, hi)
                    print(f"       {col}: {out_of_range} values clipped to [{lo}, {hi}]")
            except Exception as exc:
                print(f"       WARNING – clip failed for {col}: {exc}")
        return df

    def _ensure_numeric_categories(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure categorical integer columns are stored as int."""
        cat_int_cols = [c for c in ["adas_alert_level", "driving_mode", "road_type"]
                        if c in df.columns]
        for col in cat_int_cols:
            try:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
            except Exception as exc:
                print(f"       WARNING – int cast failed for {col}: {exc}")
        return df
