"""Mô hình LightGBM cho bài toán Phát hiện Gian lận Thẻ tín dụng (INT3405E-4 / Kaggle S6E11).

Chức năng chính:
- Huấn luyện nhanh trên dữ liệu DataSolve/output/raw_fe/*_fe.csv (hỗ trợ biến phân loại gốc)
  hoặc trên toàn bộ tập train.csv gốc (--full-data).
- So sánh các bộ đặc trưng từ DataSolve (v1_raw, v2_raw_plus_fe, v3_no_redundant, v4_top20).
- Đánh giá mô hình trên console và chỉ xuất duy nhất file nộp .csv trong thư mục lightgbm_result/.
"""
from __future__ import annotations

import argparse
import gc
import inspect
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
DATASOLVE_DIR = ROOT / "DataSolve"
DATA_OUTPUT_DIR = DATASOLVE_DIR / "output"
RAW_FE_DIR = DATA_OUTPUT_DIR / "raw_fe"
FEATURE_SET_DIR = DATA_OUTPUT_DIR / "feature_sets"
RESULT_DIR = ROOT / "lightgbm_result"

if str(DATASOLVE_DIR) not in sys.path:
    sys.path.insert(0, str(DATASOLVE_DIR))

# Các module tiền xử lý và cấu hình dùng chung từ DataSolve:
# - clean_data: làm sạch dữ liệu thô
# - add_features: tạo các đặc trưng mới (feature engineering)
# - split_data: chia tập train / validation / local_test theo tầng (stratified)
import config  # noqa: E402
from feature_engineering import add_features  # noqa: E402
from preprocessing import clean_data, split_data  # noqa: E402

TARGET = config.TARGET
ID_COL = config.ID_COL
ALL_CAT_COLS = set(config.CATEGORICAL_COLS + config.ENGINEERED_CAT)
FEATURE_SET_NAMES = ["v1_raw", "v2_raw_plus_fe", "v3_no_redundant", "v4_top20"]


def load_feature_list(version: str) -> list[str]:
    """Đọc danh sách tên cột đặc trưng từ file .txt trong DataSolve/output/feature_sets/."""
    path = FEATURE_SET_DIR / f"{version}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Feature set file not found: {path}")
    return path.read_text(encoding="utf-8").split()


def load_datasets(
    full_data: bool = False,
    local_test_size: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Nạp dữ liệu train/val (và local_test nếu có) từ raw_fe hoặc từ train.csv gốc sau khi làm sạch và tạo đặc trưng."""
    if not full_data:
        print("Loading pre-split raw_fe datasets from DataSolve/output/raw_fe/ ...")
        train_df = pd.read_csv(RAW_FE_DIR / "train_fe.csv")
        val_df = pd.read_csv(RAW_FE_DIR / "validation_fe.csv")
        local_test_df = None
        if local_test_size:
            # Gộp lại và dùng split_data để tách thêm tập local_test độc lập
            combined = pd.concat([train_df, val_df], ignore_index=True)
            del train_df, val_df
            gc.collect()
            train_df, val_df, local_test_df = split_data(
                combined,
                val_size=config.VAL_SIZE,
                local_test_size=local_test_size,
                random_state=config.RANDOM_STATE,
            )
            del combined
            gc.collect()
        return train_df, val_df, local_test_df

    print("Loading full dataset from root train.csv ...")
    raw_train = pd.read_csv(ROOT / "train.csv")
    print("Applying DataSolve clean_data + add_features ...")
    train_fe = add_features(clean_data(raw_train))
    del raw_train
    gc.collect()

    train_df, val_df, local_test_df = split_data(
        train_fe,
        val_size=config.VAL_SIZE,
        local_test_size=local_test_size,
        random_state=config.RANDOM_STATE,
    )
    del train_fe
    gc.collect()
    return train_df, val_df, local_test_df


def apply_feature_schema(
    df: pd.DataFrame,
    feature_cols: list[str],
    cat_cols: list[str],
    categories_map: dict[str, list],
) -> pd.DataFrame:
    """Chuẩn hóa kiểu dữ liệu các đặc trưng: ép cột phân loại sang CategoricalDtype (học từ train) và cột số sang float32."""
    cat_set = set(cat_cols)
    cols_dict: dict[str, pd.Series] = {}
    for c in feature_cols:
        if c in cat_set:
            cat_dtype = pd.CategoricalDtype(categories=categories_map[c], ordered=False)
            cols_dict[c] = df[c].astype(str).where(df[c].notna(), np.nan).astype(cat_dtype)
        else:
            cols_dict[c] = df[c].astype(np.float32)
    return pd.DataFrame(cols_dict, index=df.index, copy=False)


def prepare_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, list[str], dict[str, list]]:
    """Xác định cột phân loại, lấy danh sách giá trị danh mục từ tập train (tránh rò rỉ dữ liệu) rồi chuẩn hóa các tập dữ liệu."""
    cat_cols = [c for c in feature_cols if c in ALL_CAT_COLS]
    categories_map: dict[str, list] = {
        c: sorted(train_df[c].dropna().astype(str).unique().tolist()) for c in cat_cols
    }
    X_train = apply_feature_schema(train_df, feature_cols, cat_cols, categories_map)
    X_val = apply_feature_schema(val_df, feature_cols, cat_cols, categories_map)
    X_test = apply_feature_schema(test_df, feature_cols, cat_cols, categories_map) if test_df is not None else None
    return X_train, X_val, X_test, cat_cols, categories_map


def predict_submission_chunked(
    model: lgb.LGBMClassifier,
    test_path: Path,
    feature_cols: list[str],
    cat_cols: list[str],
    categories_map: dict[str, list],
    sub_path: Path,
    apply_fe: bool = False,
    chunk_size: int = 50_000,
) -> None:
    """Đọc tập test theo từng lô (chunk), dự đoán xác suất gian lận bằng predict_proba và ghi trực tiếp file nộp .csv để tiết kiệm RAM."""
    total_rows = 0
    prob_sum = 0.0
    prob_min = float("inf")
    prob_max = float("-inf")
    head_df = None

    for i, chunk in enumerate(pd.read_csv(test_path, chunksize=chunk_size)):
        if apply_fe:
            chunk = add_features(clean_data(chunk))
        X_chunk = apply_feature_schema(chunk, feature_cols, cat_cols, categories_map)
        probs = model.predict_proba(X_chunk)[:, 1]
        if not np.isfinite(probs).all():
            raise ValueError("Predicted test probabilities contain NaN or Inf values!")

        sub_chunk = pd.DataFrame({ID_COL: chunk[ID_COL].values, TARGET: probs})
        sub_chunk.to_csv(sub_path, mode="w" if i == 0 else "a", header=(i == 0), index=False)

        if head_df is None:
            head_df = sub_chunk.head()
        total_rows += len(probs)
        prob_sum += float(probs.sum())
        prob_min = min(prob_min, float(probs.min()))
        prob_max = max(prob_max, float(probs.max()))

    print(f"\nSaved Kaggle submission: {sub_path}")
    print(
        f"Submission shape: ({total_rows}, 2), "
        f"prob min={prob_min:.6f}, mean={prob_sum / max(total_rows, 1):.6f}, max={prob_max:.6f}"
    )
    if head_df is not None:
        print(head_df)


def build_lgbm_params(
    y_train: np.ndarray,
    class_weight: str = "none",
    learning_rate: float = 0.02,
    num_leaves: int = 11,
    max_depth: int = 4,
    min_child_samples: int = 600,
    n_estimators: int = 10000,
    random_state: int = config.RANDOM_STATE,
) -> dict:
    """Tạo bộ siêu tham số cho LGBMClassifier; tự tính scale_pos_weight nếu chọn cân bằng lớp."""
    params = {
        "objective": "binary",
        "metric": ["auc", "binary_logloss"],
        "boosting_type": "gbdt",
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "num_leaves": num_leaves,
        "max_depth": max_depth,
        "min_child_samples": min_child_samples,
        "subsample": 0.7,
        "subsample_freq": 1,
        "colsample_bytree": 0.6,
        "reg_alpha": 1.0,
        "reg_lambda": 10.0,
        "random_state": random_state,
        "n_jobs": -1,
        "verbose": -1,
    }
    if class_weight == "balanced":
        n_pos = int((y_train == 1).sum())
        n_neg = int((y_train == 0).sum())
        params["scale_pos_weight"] = n_neg / max(n_pos, 1)
    return params


def train_lightgbm(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    cat_cols: list[str],
    params: dict,
    early_stopping_rounds: int = 100,
    log_period: int = 100,
) -> lgb.LGBMClassifier:
    """Huấn luyện mô hình LGBMClassifier trên tập train, theo dõi tập val bằng early_stopping và log_evaluation."""
    model = lgb.LGBMClassifier(**params)
    # Dừng sớm khi chỉ số đầu tiên (AUC) trên tập val không còn cải thiện
    callbacks = [
        lgb.early_stopping(stopping_rounds=early_stopping_rounds, first_metric_only=True, verbose=False),
    ]
    if log_period > 0:
        callbacks.append(lgb.log_evaluation(period=log_period))

    fit_kwargs = {
        "eval_names": ["val"],
        "eval_metric": ["auc", "binary_logloss"],
        "categorical_feature": cat_cols if cat_cols else "auto",
        "callbacks": callbacks,
    }
    # Kiểm tra chữ ký hàm model.fit bằng inspect.signature để tương thích nhiều phiên bản LightGBM
    if "eval_X" in inspect.signature(model.fit).parameters:
        fit_kwargs["eval_X"] = X_val
        fit_kwargs["eval_y"] = y_val
    else:
        fit_kwargs["eval_set"] = [(X_val, y_val)]

    model.fit(X_train, y_train, **fit_kwargs)
    return model


def find_best_f1_threshold(y_true: np.ndarray, y_probs: np.ndarray) -> tuple[float, float]:
    """Dùng precision_recall_curve để tìm ngưỡng xác suất cho điểm F1 cao nhất."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    f1s = 2 * precisions[:-1] * recalls[:-1] / np.clip(precisions[:-1] + recalls[:-1], 1e-12, None)
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx]), float(f1s[best_idx])


def evaluate_model(
    model: lgb.LGBMClassifier,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> dict:
    """Đánh giá mô hình trên tập train/val (ROC-AUC, PR-AUC, LogLoss, Accuracy, F1, Confusion Matrix) và in ra console."""
    train_probs = model.predict_proba(X_train)[:, 1]
    val_probs = model.predict_proba(X_val)[:, 1]

    train_auc = float(roc_auc_score(y_train, train_probs))
    val_auc = float(roc_auc_score(y_val, val_probs))
    train_ap = float(average_precision_score(y_train, train_probs))
    val_ap = float(average_precision_score(y_val, val_probs))
    val_logloss = float(log_loss(y_val, val_probs))

    best_thr, best_f1 = find_best_f1_threshold(y_val, val_probs)

    print("\n" + "=" * 65)
    print("LIGHTGBM EVALUATION SUMMARY")
    print("=" * 65)
    print(f"Best iteration:      {model.best_iteration_}")
    print(f"Train ROC-AUC:       {train_auc:.6f}")
    print(f"Validation ROC-AUC:  {val_auc:.6f}")
    print(f"Train PR-AUC (AP):   {train_ap:.6f}")
    print(f"Validation PR-AUC:   {val_ap:.6f}")
    print(f"Validation LogLoss:  {val_logloss:.6f}")
    print(f"Best F1 threshold:   {best_thr:.4f} (F1 = {best_f1:.4f})")

    thresholds = sorted(set([0.1, 0.2, 0.3, 0.4, 0.5, round(best_thr, 4)]))
    print("\nTHRESHOLD COMPARISON (Validation)")
    print("-" * 80)
    print(
        f"{'Threshold':<12}{'Precision':<12}{'Recall':<12}"
        f"{'F1':<12}{'False Pos.':<14}{'Fraud Caught':<14}"
    )

    threshold_rows = []
    for thr in thresholds:
        preds = (val_probs >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, preds, labels=[0, 1]).ravel()
        prec = float(precision_score(y_val, preds, zero_division=0))
        rec = float(recall_score(y_val, preds, zero_division=0))
        f1 = float(f1_score(y_val, preds, zero_division=0))
        tag = " *" if abs(thr - round(best_thr, 4)) < 1e-6 else ""
        print(f"{thr:<12.4f}{prec:<12.4f}{rec:<12.4f}{f1:<12.4f}{fp:<14}{tp:<14}{tag}")
        threshold_rows.append(
            {
                "threshold": thr,
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )

    best_preds = (val_probs >= best_thr).astype(int)
    val_acc_best = float(accuracy_score(y_val, best_preds))
    val_bal_acc_best = float(balanced_accuracy_score(y_val, best_preds))
    val_acc_05 = float(accuracy_score(y_val, (val_probs >= 0.5).astype(int)))
    print(f"\nValidation Accuracy (thr=0.5000):         {val_acc_05:.4%}")
    print(f"Validation Accuracy (thr={best_thr:.4f}):         {val_acc_best:.4%}")
    print(f"Validation Balanced Acc (thr={best_thr:.4f}):     {val_bal_acc_best:.4%}")
    print(f"\nConfusion Matrix (threshold={best_thr:.4f}):")
    print(confusion_matrix(y_val, best_preds))
    print(f"\nClassification Report (threshold={best_thr:.4f}):")
    print(classification_report(y_val, best_preds, digits=4, zero_division=0))

    return {
        "best_iteration": int(model.best_iteration_),
        "train_roc_auc": train_auc,
        "val_roc_auc": val_auc,
        "train_pr_auc": train_ap,
        "val_pr_auc": val_ap,
        "val_logloss": val_logloss,
        "val_accuracy_05": val_acc_05,
        "val_accuracy_best_f1": val_acc_best,
        "val_balanced_accuracy_best_f1": val_bal_acc_best,
        "best_f1_threshold": best_thr,
        "best_f1": best_f1,
        "threshold_table": threshold_rows,
    }


def evaluate_holdout_test(
    model: lgb.LGBMClassifier,
    X_local_test: pd.DataFrame,
    y_local_test: np.ndarray,
    threshold: float,
) -> dict:
    """Đánh giá mô hình trên tập local test tách riêng (chưa dùng trong quá trình huấn luyện) theo ngưỡng đã chọn."""
    probs = model.predict_proba(X_local_test)[:, 1]
    preds_thr = (probs >= threshold).astype(int)
    preds_05 = (probs >= 0.5).astype(int)

    auc = float(roc_auc_score(y_local_test, probs))
    ap = float(average_precision_score(y_local_test, probs))
    ll = float(log_loss(y_local_test, probs))
    acc_05 = float(accuracy_score(y_local_test, preds_05))
    acc_thr = float(accuracy_score(y_local_test, preds_thr))
    bal_acc_thr = float(balanced_accuracy_score(y_local_test, preds_thr))
    prec = float(precision_score(y_local_test, preds_thr, zero_division=0))
    rec = float(recall_score(y_local_test, preds_thr, zero_division=0))
    f1 = float(f1_score(y_local_test, preds_thr, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_local_test, preds_thr, labels=[0, 1]).ravel()

    print("\n" + "=" * 65)
    print("UNSEEN LOCAL TEST EVALUATION")
    print("=" * 65)
    print(f"Test rows:                      {len(y_local_test):,} (fraud={int(y_local_test.sum()):,})")
    print(f"Test ROC-AUC:                   {auc:.6f}")
    print(f"Test PR-AUC (AP):               {ap:.6f}")
    print(f"Test LogLoss:                   {ll:.6f}")
    print(f"Test Accuracy (thr=0.5000):     {acc_05:.4%}")
    print(f"Test Accuracy (thr={threshold:.4f}):     {acc_thr:.4%}")
    print(f"Test Balanced Acc (thr={threshold:.4f}): {bal_acc_thr:.4%}")
    print(f"Test Precision / Recall / F1:   {prec:.4f} / {rec:.4f} / {f1:.4f}")
    print(f"\nLocal Test Confusion Matrix (threshold={threshold:.4f}):")
    print(confusion_matrix(y_local_test, preds_thr))

    return {
        "n_rows": int(len(y_local_test)),
        "n_fraud": int(y_local_test.sum()),
        "threshold": float(threshold),
        "roc_auc": auc,
        "pr_auc": ap,
        "logloss": ll,
        "accuracy_05": acc_05,
        "accuracy_at_threshold": acc_thr,
        "balanced_accuracy_at_threshold": bal_acc_thr,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def get_feature_importance(model: lgb.LGBMClassifier, feature_cols: list[str]) -> pd.DataFrame:
    """Trích xuất độ quan trọng đặc trưng theo gain và split từ booster LightGBM, sắp xếp giảm dần theo gain."""
    booster = model.booster_
    imp_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "gain": booster.feature_importance(importance_type="gain"),
            "split": booster.feature_importance(importance_type="split"),
        }
    ).sort_values("gain", ascending=False, ignore_index=True)
    total_gain = imp_df["gain"].sum()
    imp_df["gain_pct"] = (100.0 * imp_df["gain"] / total_gain) if total_gain > 0 else 0.0
    return imp_df


def compare_feature_sets(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[str, list[dict]]:
    """Huấn luyện thử và so sánh cả 4 bộ đặc trưng DataSolve, trả về bộ có Validation ROC-AUC cao nhất."""
    y_train = train_df[TARGET].to_numpy(dtype=np.int64)
    y_val = val_df[TARGET].to_numpy(dtype=np.int64)
    params = build_lgbm_params(
        y_train,
        class_weight=args.class_weight,
        learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        max_depth=args.max_depth,
        min_child_samples=args.min_child_samples,
        n_estimators=args.n_estimators,
    )

    print("\n" + "=" * 65)
    print("COMPARING DATASOLVE FEATURE SETS WITH LIGHTGBM")
    print("=" * 65)
    print(f"{'Feature Set':<18}{'N Feats':<10}{'Best Iter':<12}{'Val ROC-AUC':<14}{'Val PR-AUC':<12}{'Time(s)':<8}")

    results = []
    for fs_name in FEATURE_SET_NAMES:
        cols = load_feature_list(fs_name)
        X_tr, X_va, _, cat_cols, _ = prepare_features(train_df, val_df, None, cols)
        t0 = time.perf_counter()
        model = train_lightgbm(
            X_tr, y_train, X_va, y_val, cat_cols, params,
            early_stopping_rounds=args.early_stopping_rounds,
            log_period=0,
        )
        elapsed = time.perf_counter() - t0
        val_probs = model.predict_proba(X_va)[:, 1]
        val_auc = float(roc_auc_score(y_val, val_probs))
        val_ap = float(average_precision_score(y_val, val_probs))
        print(
            f"{fs_name:<18}{len(cols):<10}{model.best_iteration_:<12}"
            f"{val_auc:<14.6f}{val_ap:<12.6f}{elapsed:<8.2f}"
        )
        results.append(
            {
                "feature_set": fs_name,
                "n_features": len(cols),
                "best_iteration": int(model.best_iteration_),
                "val_roc_auc": val_auc,
                "val_pr_auc": val_ap,
                "train_seconds": round(elapsed, 2),
            }
        )

    best_entry = max(results, key=lambda r: r["val_roc_auc"])
    print(f"\nBest feature set by Validation ROC-AUC: {best_entry['feature_set']} ({best_entry['val_roc_auc']:.6f})")
    return best_entry["feature_set"], results


def parse_args() -> argparse.Namespace:
    """Khai báo và phân tích các tham số dòng lệnh (CLI) bằng argparse để tùy chỉnh quá trình chạy mô hình."""
    parser = argparse.ArgumentParser(description="Train and evaluate LightGBM for Credit Card Fraud Detection.")
    parser.add_argument(
        "--feature-set",
        default="v3_no_redundant",
        choices=FEATURE_SET_NAMES + ["auto"],
        help="Feature set from DataSolve/output/feature_sets/ (default: v3_no_redundant; 'auto' picks best from comparison).",
    )
    parser.add_argument(
        "--compare-feature-sets",
        action="store_true",
        help="Benchmark all 4 DataSolve feature sets before training the final model.",
    )
    parser.add_argument(
        "--full-data",
        action="store_true",
        help="Train on full root train.csv (699,960 rows) instead of DataSolve/output/raw_fe (100,000 rows).",
    )
    parser.add_argument(
        "--local-test-size",
        type=float,
        default=None,
        help="Hold out a labeled local test split (e.g. 0.15) untouched by training/early-stopping to measure true test accuracy & AUC.",
    )
    parser.add_argument(
        "--class-weight",
        default="none",
        choices=["none", "balanced"],
        help="Class weighting strategy (default: none for calibrated probabilities & ROC-AUC).",
    )
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--num-leaves", type=int, default=15)
    parser.add_argument("--max-depth", type=int, default=-1)
    parser.add_argument("--min-child-samples", type=int, default=80)
    parser.add_argument("--n-estimators", type=int, default=2000)
    parser.add_argument("--early-stopping-rounds", type=int, default=100)
    parser.add_argument("--no-submission", action="store_true", help="Skip generating lightgbm_result/submission.csv.")
    return parser.parse_args()


def main() -> None:
    """Điều phối toàn bộ quy trình: nạp dữ liệu, chuẩn bị đặc trưng, huấn luyện, đánh giá và xuất file nộp .csv vào lightgbm_result/."""
    args = parse_args()

    t_start = time.perf_counter()
    # 1. Nạp dữ liệu train/val (và local_test nếu được chỉ định)
    train_df, val_df, local_test_df = load_datasets(
        full_data=args.full_data,
        local_test_size=args.local_test_size,
    )
    extra_msg = f", local_test: {local_test_df.shape}" if local_test_df is not None else ""
    print(
        f"Loaded shapes -> train: {train_df.shape}, val: {val_df.shape}{extra_msg} "
        f"(fraud rate train={train_df[TARGET].mean():.4%}, val={val_df[TARGET].mean():.4%})"
    )

    # 2. (Tùy chọn) So sánh các bộ đặc trưng và chọn bộ tốt nhất
    selected_fs = args.feature_set
    if args.compare_feature_sets or args.feature_set == "auto":
        best_fs, _ = compare_feature_sets(train_df, val_df, args)
        if args.feature_set == "auto":
            selected_fs = best_fs

    # 3. Chuẩn bị tập đặc trưng và nhãn
    feature_cols = load_feature_list(selected_fs)
    X_train, X_val, _, cat_cols, categories_map = prepare_features(
        train_df, val_df, None, feature_cols
    )
    y_train = train_df[TARGET].to_numpy(dtype=np.int64)
    y_val = val_df[TARGET].to_numpy(dtype=np.int64)

    # 4. Tạo siêu tham số và huấn luyện LightGBM
    params = build_lgbm_params(
        y_train,
        class_weight=args.class_weight,
        learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        max_depth=args.max_depth,
        min_child_samples=args.min_child_samples,
        n_estimators=args.n_estimators,
    )

    print(f"\nTraining LightGBM on feature set '{selected_fs}' ({len(feature_cols)} features, {len(cat_cols)} categorical)...")
    t_fit = time.perf_counter()
    model = train_lightgbm(
        X_train,
        y_train,
        X_val,
        y_val,
        cat_cols,
        params,
        early_stopping_rounds=args.early_stopping_rounds,
        log_period=100,
    )
    fit_seconds = time.perf_counter() - t_fit
    print(f"Training completed in {fit_seconds:.2f}s.")

    # 5. Đánh giá mô hình và hiển thị top đặc trưng quan trọng trên console
    metrics = evaluate_model(model, X_train, y_train, X_val, y_val)
    if local_test_df is not None:
        X_local_test = apply_feature_schema(local_test_df, feature_cols, cat_cols, categories_map)
        y_local_test = local_test_df[TARGET].to_numpy(dtype=np.int64)
        evaluate_holdout_test(
            model, X_local_test, y_local_test, threshold=metrics["best_f1_threshold"]
        )

    imp_df = get_feature_importance(model, feature_cols)
    print("\nTOP 15 FEATURES BY GAIN:")
    print(imp_df.head(15).to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

    # 6. Chỉ xuất duy nhất file nộp .csv trong thư mục lightgbm_result/
    if not args.no_submission:
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        del train_df, val_df, local_test_df, X_train, X_val
        gc.collect()
        test_path = (ROOT / "test.csv") if args.full_data else (RAW_FE_DIR / "test_fe.csv")
        sub_path = RESULT_DIR / "submission.csv"
        predict_submission_chunked(
            model=model,
            test_path=test_path,
            feature_cols=feature_cols,
            cat_cols=cat_cols,
            categories_map=categories_map,
            sub_path=sub_path,
            apply_fe=args.full_data,
        )

    print(f"\nTotal runtime: {time.perf_counter() - t_start:.2f}s")


if __name__ == "__main__":
    main()
