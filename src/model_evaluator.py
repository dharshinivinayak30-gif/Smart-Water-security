"""Model evaluation metrics, classification reports, and visualization generator."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.feature_engineering import FeatureEngineer
from src.utils import resolve_path


class ModelEvaluator:
    """Computes evaluation metrics and generates publication-ready figures."""

    def __init__(
        self,
        config: dict[str, Any],
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.logger = logger or logging.getLogger("SmartWaterML")
        self.figures_dir = resolve_path(config["paths"]["figures_dir"])
        self.targets = config["columns"]["targets"]
        sns.set_theme(style="whitegrid", context="notebook")

    @staticmethod
    def _compute_fpr_fnr(cm: np.ndarray, binary: bool = False) -> tuple[float, float]:
        """Compute FPR and FNR from confusion matrix (exact for binary, macro for multiclass)."""
        cm = np.asarray(cm, dtype=float)
        if binary and cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
            return float(fpr), float(fnr)

        total = cm.sum()
        fprs: list[float] = []
        fnrs: list[float] = []
        for idx in range(cm.shape[0]):
            tp = cm[idx, idx]
            fn = cm[idx, :].sum() - tp
            fp = cm[:, idx].sum() - tp
            tn = total - tp - fn - fp
            fprs.append(fp / (fp + tn) if (fp + tn) > 0 else 0.0)
            fnrs.append(fn / (fn + tp) if (fn + tp) > 0 else 0.0)
        return float(np.mean(fprs)), float(np.mean(fnrs))

    def compute_metrics(
        self,
        y_true: np.ndarray | pd.Series,
        y_pred: np.ndarray | pd.Series,
        labels: list[Any],
        prediction_time_sec: float,
        training_time_sec: float | None = None,
        binary: bool = False,
        feature_importance: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Compute comprehensive classification metrics dictionary."""
        y_t = np.asarray(y_true)
        y_p = np.asarray(y_pred)
        cm = confusion_matrix(y_t, y_p, labels=labels)
        fpr, fnr = self._compute_fpr_fnr(cm, binary=binary)

        if binary:
            precision = float(precision_score(y_t, y_p, pos_label=1, zero_division=0))
            recall = float(recall_score(y_t, y_p, pos_label=1, zero_division=0))
            f1_main = float(f1_score(y_t, y_p, pos_label=1, zero_division=0))
        else:
            precision = float(precision_score(y_t, y_p, average="weighted", zero_division=0))
            recall = float(recall_score(y_t, y_p, average="weighted", zero_division=0))
            f1_main = float(f1_score(y_t, y_p, average="weighted", zero_division=0))

        macro_f1 = float(f1_score(y_t, y_p, average="macro", zero_division=0))
        macro_precision = float(precision_score(y_t, y_p, average="macro", zero_division=0))
        macro_recall = float(recall_score(y_t, y_p, average="macro", zero_division=0))

        report_dict = classification_report(
            y_t,
            y_p,
            labels=labels,
            target_names=[str(lbl) for lbl in labels],
            output_dict=True,
            zero_division=0,
        )
        report_text = classification_report(
            y_t,
            y_p,
            labels=labels,
            target_names=[str(lbl) for lbl in labels],
            zero_division=0,
        )

        return {
            "samples": int(len(y_t)),
            "accuracy": float(accuracy_score(y_t, y_p)),
            "precision": precision,
            "recall": recall,
            "f1_score": f1_main,
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "macro_f1": macro_f1,
            "false_positive_rate": fpr,
            "false_negative_rate": fnr,
            "labels": [str(lbl) for lbl in labels],
            "confusion_matrix": cm.astype(int).tolist(),
            "training_time_sec": float(training_time_sec) if training_time_sec is not None else None,
            "prediction_time_sec": float(prediction_time_sec),
            "avg_prediction_time_ms": float((prediction_time_sec / max(len(y_t), 1)) * 1000.0),
            "feature_importance": feature_importance or {},
            "classification_report": report_dict,
            "classification_report_text": report_text,
        }

    def evaluate_all(
        self,
        models: dict[str, Any],
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        feature_engineer: FeatureEngineer,
        full_df: pd.DataFrame | None = None,
        generate_figures: bool = True,
    ) -> dict[str, Any]:
        """Evaluate all four models on validation and test datasets."""
        X_val = feature_engineer.extract_feature_matrix(val_df)
        X_test = feature_engineer.extract_feature_matrix(test_df)

        results: dict[str, Any] = {"models": {}}

        # 1. Anomaly Detector
        anom_model = models["anomaly"]
        anom_labels = [0, 1]
        for split_name, X_split, df_split in [
            ("validation", X_val, val_df),
            ("test", X_test, test_df),
        ]:
            t0 = time.perf_counter()
            preds = anom_model.predict(X_split)
            pred_time = time.perf_counter() - t0
            metrics = self.compute_metrics(
                y_true=df_split[self.targets["anomaly"]],
                y_pred=preds,
                labels=anom_labels,
                prediction_time_sec=pred_time,
                training_time_sec=getattr(anom_model, "training_time_sec", None),
                binary=True,
            )
            results["models"].setdefault("anomaly_detector", {})[split_name] = metrics

        # 2. Fault Classifier
        fault_model = models["fault"]
        fault_labels = list(self.config["labels"]["fault_classes"])
        for split_name, X_split, df_split in [
            ("validation", X_val, val_df),
            ("test", X_test, test_df),
        ]:
            t0 = time.perf_counter()
            preds = fault_model.predict(X_split)
            pred_time = time.perf_counter() - t0
            metrics = self.compute_metrics(
                y_true=df_split[self.targets["fault"]],
                y_pred=preds,
                labels=fault_labels,
                prediction_time_sec=pred_time,
                training_time_sec=getattr(fault_model, "training_time_sec", None),
                binary=False,
                feature_importance=fault_model.get_feature_importance(),
            )
            results["models"].setdefault("fault_classifier", {})[split_name] = metrics

        # 3. Risk Classifier
        risk_model = models["risk"]
        risk_labels = list(self.config["labels"]["risk_classes"])
        for split_name, X_split, df_split in [
            ("validation", X_val, val_df),
            ("test", X_test, test_df),
        ]:
            t0 = time.perf_counter()
            preds = risk_model.predict(X_split)
            pred_time = time.perf_counter() - t0
            metrics = self.compute_metrics(
                y_true=df_split[self.targets["risk"]],
                y_pred=preds,
                labels=risk_labels,
                prediction_time_sec=pred_time,
                training_time_sec=getattr(risk_model, "training_time_sec", None),
                binary=False,
                feature_importance=risk_model.get_feature_importance(),
            )
            results["models"].setdefault("risk_classifier", {})[split_name] = metrics

        # 4. Leak Localizer (evaluated separately on actual leak records only)
        loc_model = models["location"]
        loc_labels = list(self.config["labels"]["location_classes"])
        leak_col = self.targets["leak_status"]
        loc_col = self.targets["location"]
        for split_name, X_split, df_split in [
            ("validation", X_val, val_df),
            ("test", X_test, test_df),
        ]:
            leak_mask = df_split[leak_col].to_numpy(dtype=int) == 1
            X_leak = X_split.loc[leak_mask]
            y_leak = df_split.loc[leak_mask, loc_col]
            t0 = time.perf_counter()
            preds = loc_model.predict(X_leak)
            pred_time = time.perf_counter() - t0
            metrics = self.compute_metrics(
                y_true=y_leak,
                y_pred=preds,
                labels=loc_labels,
                prediction_time_sec=pred_time,
                training_time_sec=getattr(loc_model, "training_time_sec", None),
                binary=False,
                feature_importance=loc_model.get_feature_importance(),
            )
            results["models"].setdefault("leak_localizer", {})[split_name] = metrics

        # Also evaluate end-to-end derived Leak_Status from predicted Fault_Type
        leak_map = self.config["labels"]["leak_fault_mapping"]
        fault_test_preds = fault_model.predict(X_test)
        derived_leak_preds = np.array([leak_map[str(f)] for f in fault_test_preds], dtype=int)
        results["derived_leak_detection_test"] = self.compute_metrics(
            y_true=test_df[leak_col],
            y_pred=derived_leak_preds,
            labels=[0, 1],
            prediction_time_sec=results["models"]["fault_classifier"]["test"]["prediction_time_sec"],
            binary=True,
        )

        # Log summary table
        for name, data in results["models"].items():
            tm = data["test"]
            self.logger.info(
                "TEST %-18s | acc=%.4f | macro_f1=%.4f | fpr=%.4f | fnr=%.4f | n=%d",
                name,
                tm["accuracy"],
                tm["macro_f1"],
                tm["false_positive_rate"],
                tm["false_negative_rate"],
                tm["samples"],
            )

        if generate_figures:
            self.figures_dir.mkdir(parents=True, exist_ok=True)
            if full_df is not None:
                self.plot_eda_figures(full_df, feature_engineer.model_features)
            self.plot_model_figures(results, models)

        return results

    def plot_eda_figures(self, df: pd.DataFrame, model_features: list[str]) -> list[Path]:
        """Generate dataset distribution, correlation heatmap, fault and risk charts."""
        saved: list[Path] = []
        self.figures_dir.mkdir(parents=True, exist_ok=True)

        # 1. Dataset sensor distributions
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        raw_cols = self.config["columns"]["raw_features"]
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
        for ax, col, color in zip(axes.ravel(), raw_cols, colors):
            if col == "Tank_Low_Switch":
                counts = df[col].value_counts().sort_index()
                ax.bar([str(k) for k in counts.index], counts.values, color=color, edgecolor="black")
                ax.set_ylabel("Count")
            else:
                sns.histplot(data=df, x=col, kde=True, ax=ax, color=color, bins=25)
            ax.set_title(f"Distribution of {col}")
        fig.suptitle("Smart Water Sensor Dataset Distributions", fontsize=14, fontweight="bold")
        fig.tight_layout()
        p = self.figures_dir / "dataset_distribution.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p)

        # 2. Correlation heatmap
        corr_cols = list(model_features) + [
            self.targets["anomaly"],
            self.targets["leak_status"],
        ]
        corr_cols = [c for c in corr_cols if c in df.columns]
        corr_matrix = df[corr_cols].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(11, 8.5))
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            square=True,
            linewidths=0.5,
            ax=ax,
        )
        ax.set_title("Feature and Target Correlation Heatmap", fontsize=13, fontweight="bold")
        fig.tight_layout()
        p = self.figures_dir / "correlation_heatmap.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p)

        # 3. Fault distribution chart
        fault_order = list(self.config["labels"]["fault_classes"])
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.countplot(
            data=df,
            x=self.targets["fault"],
            order=fault_order,
            palette="Set2",
            hue=self.targets["fault"],
            legend=False,
            ax=ax,
        )
        for container in ax.containers:
            ax.bar_label(container)
        ax.set_title("Fault Type Distribution (1000 Readings)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Fault Type")
        ax.set_ylabel("Count")
        fig.tight_layout()
        p = self.figures_dir / "fault_distribution.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p)

        # 4. Risk distribution chart
        risk_order = list(self.config["labels"]["risk_classes"])
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.countplot(
            data=df,
            x=self.targets["risk"],
            order=risk_order,
            palette=["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"],
            hue=self.targets["risk"],
            legend=False,
            ax=ax,
        )
        for container in ax.containers:
            ax.bar_label(container)
        ax.set_title("Risk Level Distribution (1000 Readings)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Risk Level")
        ax.set_ylabel("Count")
        fig.tight_layout()
        p = self.figures_dir / "risk_distribution.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p)

        return saved

    def _plot_confusion_matrix(
        self,
        cm: list[list[int]],
        labels: list[str],
        title: str,
        filename: str,
        cmap: str = "Blues",
    ) -> Path:
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        sns.heatmap(
            np.asarray(cm),
            annot=True,
            fmt="d",
            cmap=cmap,
            xticklabels=labels,
            yticklabels=labels,
            cbar=True,
            ax=ax,
        )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")
        fig.tight_layout()
        path = self.figures_dir / filename
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def plot_model_figures(
        self,
        eval_results: dict[str, Any],
        models: dict[str, Any],
    ) -> list[Path]:
        """Generate confusion matrices, feature importances, and model comparison charts."""
        saved: list[Path] = []
        m = eval_results["models"]

        # Confusion matrices (test split)
        saved.append(
            self._plot_confusion_matrix(
                m["anomaly_detector"]["test"]["confusion_matrix"],
                ["Normal (0)", "Abnormal (1)"],
                "Anomaly Detection Confusion Matrix (Test)",
                "anomaly_confusion_matrix.png",
                cmap="Purples",
            )
        )
        saved.append(
            self._plot_confusion_matrix(
                m["fault_classifier"]["test"]["confusion_matrix"],
                m["fault_classifier"]["test"]["labels"],
                "Fault Classification Confusion Matrix (Test)",
                "fault_confusion_matrix.png",
                cmap="Blues",
            )
        )
        saved.append(
            self._plot_confusion_matrix(
                m["risk_classifier"]["test"]["confusion_matrix"],
                m["risk_classifier"]["test"]["labels"],
                "Risk Level Confusion Matrix (Test)",
                "risk_confusion_matrix.png",
                cmap="Oranges",
            )
        )
        saved.append(
            self._plot_confusion_matrix(
                m["leak_localizer"]["test"]["confusion_matrix"],
                m["leak_localizer"]["test"]["labels"],
                "Leak Location Confusion Matrix (Test Leak Rows)",
                "leak_location_confusion_matrix.png",
                cmap="Greens",
            )
        )

        # Feature importance comparison across the 3 RF models
        fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
        rf_specs = [
            ("Fault Classifier", models["fault"].get_feature_importance(), "#1f77b4"),
            ("Risk Classifier", models["risk"].get_feature_importance(), "#ff7f0e"),
            ("Leak Localizer", models["location"].get_feature_importance(), "#2ca02c"),
        ]
        for ax, (title, imp, color) in zip(axes, rf_specs):
            items = list(reversed(list(imp.items())))
            names = [k for k, _ in items]
            vals = [v for _, v in items]
            ax.barh(names, vals, color=color, edgecolor="black", alpha=0.85)
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_xlabel("Importance")
        fig.suptitle("Random Forest Feature Importances", fontsize=14, fontweight="bold")
        fig.tight_layout()
        p = self.figures_dir / "feature_importance.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p)

        # Model accuracy comparison
        display_names = [
            "Anomaly\nDetector",
            "Fault\nClassifier",
            "Risk\nClassifier",
            "Leak\nLocalizer*",
        ]
        keys = ["anomaly_detector", "fault_classifier", "risk_classifier", "leak_localizer"]
        val_acc = [m[k]["validation"]["accuracy"] for k in keys]
        test_acc = [m[k]["test"]["accuracy"] for k in keys]

        x = np.arange(len(display_names))
        width = 0.35
        fig, ax = plt.subplots(figsize=(9, 5.5))
        b1 = ax.bar(x - width / 2, val_acc, width, label="Validation", color="#6baed6")
        b2 = ax.bar(x + width / 2, test_acc, width, label="Test", color="#2171b5")
        ax.bar_label(b1, fmt="%.3f", padding=2)
        ax.bar_label(b2, fmt="%.3f", padding=2)
        ax.set_ylim(0, 1.12)
        ax.set_xticks(x)
        ax.set_xticklabels(display_names)
        ax.set_ylabel("Accuracy")
        ax.set_title(
            "Model Accuracy Comparison (Validation vs Test)\n*Leak Localizer evaluated on leak records only",
            fontsize=12,
            fontweight="bold",
        )
        ax.legend()
        fig.tight_layout()
        p = self.figures_dir / "model_accuracy_comparison.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p)

        # Multi-metric performance comparison (Test)
        metric_keys = ["accuracy", "precision", "recall", "macro_f1"]
        metric_labels = ["Accuracy", "Precision", "Recall", "Macro F1"]
        fig, ax = plt.subplots(figsize=(10.5, 5.8))
        bar_w = 0.19
        palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
        for i, (mk, ml, col) in enumerate(zip(metric_keys, metric_labels, palette)):
            vals = [m[k]["test"][mk] for k in keys]
            bars = ax.bar(x + (i - 1.5) * bar_w, vals, bar_w, label=ml, color=col)
            ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
        ax.set_ylim(0, 1.15)
        ax.set_xticks(x)
        ax.set_xticklabels(display_names)
        ax.set_ylabel("Score")
        ax.set_title("Test Set Performance Comparison Across All Four Models", fontsize=12, fontweight="bold")
        ax.legend(ncol=4, loc="upper center")
        fig.tight_layout()
        p = self.figures_dir / "model_performance_comparison.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p)

        self.logger.info("Saved %d figures to %s", len(saved), self.figures_dir)
        return saved

    def save_classification_report_text(
        self,
        eval_results: dict[str, Any],
        output_path: str | Path,
    ) -> Path:
        """Write human-readable evaluation and classification reports to a text file."""
        lines: list[str] = [
            "SMART WATER INFRASTRUCTURE MANAGEMENT SYSTEM",
            "MACHINE LEARNING EVALUATION REPORT",
            "=" * 64,
            "",
        ]
        for model_name, split_data in eval_results["models"].items():
            lines.append(f"MODEL: {model_name.upper()}")
            lines.append("-" * 64)
            for split_name in ["validation", "test"]:
                if split_name not in split_data:
                    continue
                d = split_data[split_name]
                lines.append(f"[{split_name.upper()} SET] (n={d['samples']})")
                lines.append(
                    f"Accuracy={d['accuracy']:.4f} | Precision={d['precision']:.4f} | "
                    f"Recall={d['recall']:.4f} | F1={d['f1_score']:.4f} | MacroF1={d['macro_f1']:.4f}"
                )
                lines.append(
                    f"FPR={d['false_positive_rate']:.4f} | FNR={d['false_negative_rate']:.4f} | "
                    f"PredTime={d['prediction_time_sec']:.4f}s"
                )
                lines.append(d["classification_report_text"])
            lines.append("")

        if "derived_leak_detection_test" in eval_results:
            dl = eval_results["derived_leak_detection_test"]
            lines.append("DERIVED LEAK DETECTION (TEST SET - from Fault_Type)")
            lines.append("-" * 64)
            lines.append(
                f"Accuracy={dl['accuracy']:.4f} | Precision={dl['precision']:.4f} | "
                f"Recall={dl['recall']:.4f} | F1={dl['f1_score']:.4f} | "
                f"FPR={dl['false_positive_rate']:.4f} | FNR={dl['false_negative_rate']:.4f}"
            )
            lines.append(dl["classification_report_text"])

        target = resolve_path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines), encoding="utf-8")
        self.logger.info("Saved classification report to %s", target)
        return target
