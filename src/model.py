"""
Module 5 – Machine Learning Model
====================================
Task: Multi-class classification of ADAS alert level (0=Safe, 1=Warning, 2=Critical)
      using sensor and telemetry features.

Pipeline:
  • Feature engineering (NumPy-based normalisation)
  • Train / validation / test split (stratified)
  • Random Forest classifier (interpretable, handles mixed scales)
  • Evaluation: accuracy, classification report, confusion matrix
  • Feature importance chart
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

try:
    from sklearn.ensemble          import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.model_selection   import train_test_split, cross_val_score
    from sklearn.metrics           import (classification_report,
                                           confusion_matrix,
                                           accuracy_score)
    from sklearn.preprocessing     import StandardScaler
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False


class MLModel:

    FEATURES = [
        "vehicle_speed_kmh", "battery_soc_pct", "motor_torque_nm",
        "regen_braking_power_kw", "acceleration_ms2", "steering_angle_deg",
        "ambient_temp_c", "road_friction_coeff", "radar_front_dist_m",
        "camera_lane_offset_m", "lidar_obstacle_dist_m",
        "throttle_pct", "brake_pressure_bar",
    ]
    TARGET = "adas_alert_level"

    def __init__(self, output_dir: str = "outputs"):
        self.out = output_dir
        os.makedirs(output_dir, exist_ok=True)

    # ── Public API ────────────────────────────────────────────────────────

    def train_and_evaluate(self, df: pd.DataFrame):
        if not SKLEARN_OK:
            print("  ✗  scikit-learn not installed. Skipping ML step.")
            return

        try:
            X, y = self._prepare_features(df)
            if X is None:
                return

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.20, random_state=42, stratify=y
            )
            X_train, X_val, y_train, y_val = train_test_split(
                X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
            )

            print(f"  Splits — train={len(X_train):,}  "
                  f"val={len(X_val):,}  test={len(X_test):,}")

            # Normalise using NumPy (μ/σ) then sklearn for convenience
            scaler  = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_val   = scaler.transform(X_val)
            X_test  = scaler.transform(X_test)

            clf = RandomForestClassifier(
                n_estimators=200, max_depth=12,
                min_samples_leaf=5, n_jobs=-1, random_state=42
            )
            clf.fit(X_train, y_train)

            # Validation
            val_acc  = accuracy_score(y_val, clf.predict(X_val))
            test_acc = accuracy_score(y_test, clf.predict(X_test))

            print(f"\n  Validation Accuracy : {val_acc:.4f}")
            print(f"  Test Accuracy       : {test_acc:.4f}")

            # Cross-validation
            cv_scores = cross_val_score(clf, X_train, y_train, cv=5, scoring="accuracy")
            print(f"  5-Fold CV Accuracy  : {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")

            print("\n  Classification Report (Test Set):")
            print(classification_report(y_test, clf.predict(X_test),
                                        target_names=["Safe", "Warning", "Critical"]))

            self._plot_confusion_matrix(y_test, clf.predict(X_test))
            self._plot_feature_importance(clf, self._get_feature_names(df))

        except Exception as exc:
            print(f"  ✗  ML training failed: {exc}")
            import traceback; traceback.print_exc()

    # ── Private helpers ───────────────────────────────────────────────────

    def _prepare_features(self, df: pd.DataFrame):
        """Select available features and target; return numpy arrays."""
        try:
            avail_feat = [c for c in self.FEATURES if c in df.columns]
            if self.TARGET not in df.columns:
                print(f"  ✗  Target column '{self.TARGET}' not found.")
                return None, None
            if len(avail_feat) < 3:
                print(f"  ✗  Not enough feature columns found.")
                return None, None

            sub = df[avail_feat + [self.TARGET]].dropna()
            X   = sub[avail_feat].values.astype(np.float64)
            y   = sub[self.TARGET].values.astype(int)

            print(f"  Features used: {len(avail_feat)}")
            print(f"  Class distribution: "
                  + "  ".join(f"{v}:{np.sum(y==v)}" for v in np.unique(y)))
            return X, y

        except Exception as exc:
            print(f"  ✗  Feature prep failed: {exc}")
            return None, None

    def _get_feature_names(self, df: pd.DataFrame):
        return [c for c in self.FEATURES if c in df.columns]

    def _plot_confusion_matrix(self, y_true, y_pred):
        try:
            cm = confusion_matrix(y_true, y_pred)
            labels = ["Safe", "Warning", "Critical"]

            fig, ax = plt.subplots(figsize=(6, 5))
            fig.patch.set_facecolor("#FFFFFF")
            ax.set_facecolor("#F8F9FA")

            im = ax.imshow(cm, cmap="Blues")
            plt.colorbar(im, ax=ax)

            ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels)
            ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
            ax.set_xlabel("Predicted", color="#202124")
            ax.set_ylabel("Actual",    color="#202124")
            ax.set_title("Confusion Matrix – ADAS Alert Classifier",
                         color="#1A73E8", fontweight="bold")
            ax.tick_params(colors="#202124")

            for i in range(len(labels)):
                for j in range(len(labels)):
                    ax.text(j, i, str(cm[i, j]),
                            ha="center", va="center",
                            color="white" if cm[i, j] < cm.max() * 0.6 else "#FFFFFF",
                            fontsize=14, fontweight="bold")

            plt.tight_layout()
            path = os.path.join(self.out, "model_01_confusion_matrix.png")
            plt.savefig(path, bbox_inches="tight", facecolor="#FFFFFF")
            plt.close()
            print(f"  ✓  model_01_confusion_matrix.png")
        except Exception as exc:
            print(f"  ✗  Confusion matrix plot failed: {exc}")

    def _plot_feature_importance(self, clf, feature_names: list):
        try:
            importances = clf.feature_importances_
            idx  = np.argsort(importances)[::-1]
            vals = importances[idx]
            nms  = [feature_names[i] for i in idx]

            fig, ax = plt.subplots(figsize=(10, 6))
            fig.patch.set_facecolor("#FFFFFF")
            ax.set_facecolor("#F8F9FA")

            colors = plt.cm.plasma(np.linspace(0.2, 0.85, len(nms)))
            ax.barh(range(len(nms)), vals[::-1], color=colors[::-1], alpha=0.9)
            ax.set_yticks(range(len(nms)))
            ax.set_yticklabels([n.replace("_", " ").title() for n in nms[::-1]],
                               fontsize=8, color="#202124")
            ax.set_xlabel("Feature Importance (Gini)", color="#202124", fontsize=10)
            ax.set_title("Random Forest — Feature Importance for ADAS Alert Prediction",
                         color="#1A73E8", fontweight="bold")
            ax.tick_params(colors="#202124")
            ax.grid(True, axis="x", alpha=0.3)

            plt.tight_layout()
            path = os.path.join(self.out, "model_02_feature_importance.png")
            plt.savefig(path, bbox_inches="tight", facecolor="#FFFFFF")
            plt.close()
            print(f"  ✓  model_02_feature_importance.png")
        except Exception as exc:
            print(f"  ✗  Feature importance plot failed: {exc}")
