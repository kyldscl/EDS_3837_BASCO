"""
ADAS-EV Machine Learning Pipeline
===================================
Production-level ML pipeline for Advanced Driver Assistance Systems
applied to Electric Vehicle sensor/telemetry data.

Dataset:
https://www.kaggle.com/datasets/ziya07/adas-ev-dataset
"""

import sys
import os
import warnings

# ─────────────────────────────────────────────────────────────
# ADD SRC DIRECTORY TO PYTHON PATH
# ─────────────────────────────────────────────────────────────
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(CURRENT_DIR, "src")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# ─────────────────────────────────────────────────────────────
# IMPORT MODULES
# ─────────────────────────────────────────────────────────────
from ingestion import DataIngestion
from cleaning import DataCleaner
from analysis import DataAnalyzer
from visualization import DataVisualizer
from model import MLModel

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────
def main():

    print("=" * 70)
    print("     ADAS-EV MACHINE LEARNING PIPELINE")
    print("     Production Engineering Execution")
    print("=" * 70)

    # =========================================================
    # 1. DATA INGESTION
    # =========================================================
    print("\n[1/5] DATA INGESTION")

    ingestion = DataIngestion(
        kaggle_dataset="ziya07/adas-ev-dataset",
        data_dir="datasets"
    )

    try:
        df_raw = ingestion.load()

        if df_raw is None:
            raise ValueError("Dataset loading returned None.")

        print(f"✓ Dataset Loaded Successfully")
        print(f"✓ Rows: {len(df_raw):,}")
        print(f"✓ Columns: {df_raw.shape[1]}")

    except Exception as e:

        print(f"✗ Real dataset unavailable.")
        print(f"✗ Error: {e}")

        print("\nGenerating synthetic ADAS-EV dataset...")
        df_raw = ingestion.generate_synthetic()

        print(f"✓ Synthetic Dataset Generated")
        print(f"✓ Rows: {len(df_raw):,}")
        print(f"✓ Columns: {df_raw.shape[1]}")

    # =========================================================
    # 2. DATA CLEANING
    # =========================================================
    print("\n[2/5] DATA CLEANING")

    try:
        cleaner = DataCleaner()

        df_clean = cleaner.clean(df_raw)

        print("✓ Data cleaning completed")
        print(f"✓ Clean Rows: {len(df_clean):,}")
        print(f"✓ Clean Columns: {df_clean.shape[1]}")

    except Exception as e:

        print(f"✗ Data cleaning failed")
        print(f"✗ Error: {e}")

        return

    # =========================================================
    # 3. ENGINEERING DATA ANALYTICS
    # =========================================================
    print("\n[3/5] ENGINEERING DATA ANALYTICS")

    try:
        analyzer = DataAnalyzer()

        analyzer.run_full_analysis(df_clean)

        print("✓ Statistical analysis completed")

    except Exception as e:

        print(f"✗ Analysis failed")
        print(f"✗ Error: {e}")

    # =========================================================
    # 4. VISUALIZATION
    # =========================================================
    print("\n[4/5] VISUALIZATION")

    try:
        viz = DataVisualizer(output_dir="outputs")

        viz.plot_static(df_clean)
        viz.plot_animated(df_clean)

        print("✓ Visualization completed")
        print("✓ Charts saved to outputs/")

    except Exception as e:

        print(f"✗ Visualization failed")
        print(f"✗ Error: {e}")

    # =========================================================
    # 5. MACHINE LEARNING MODEL
    # =========================================================
    print("\n[5/5] MACHINE LEARNING MODEL")

    try:
        model = MLModel()

        model.train_and_evaluate(df_clean)

        print("✓ Model training completed")

    except Exception as e:

        print(f"✗ Model training failed")
        print(f"✗ Error: {e}")

    # =========================================================
    # PIPELINE COMPLETE
    # =========================================================
    print("\n" + "=" * 70)
    print("                PIPELINE COMPLETE")
    print("=" * 70)


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()