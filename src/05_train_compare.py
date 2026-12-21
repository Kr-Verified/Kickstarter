"""3차시: 기준선 2개와 모델 5개를 Train으로 학습하고 Valid로 비교해 scoreboard.csv를 생성합니다.

주의:
- data/test.csv 는 절대 읽지 않습니다.
- 모든 모델은 build_preprocessing_pipeline()을 포함한 Pipeline으로 묶어 Train에서만 기준값을 학습합니다.
"""

import os
import time
from pathlib import Path

# matplotlib 캐시 경고 방지용 임시 설정
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from features import build_preprocessing_pipeline
from metrics import evaluate_predictions, human_rule_predict

RANDOM_STATE = 42

plt.rcParams["font.family"] = ["AppleGothic", "Apple SD Gothic Neo", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


def build_result_row(
    name: str,
    model_type: str,
    train_metrics: dict,
    valid_metrics: dict,
    fit_time_sec: float,
) -> dict:
    """순위표 한 행에 들어갈 지표를 정리합니다."""
    return {
        "model": name,
        "type": model_type,
        "train_precision_at_50": train_metrics["precision_at_50"],
        "valid_precision_at_50": valid_metrics["precision_at_50"],
        "valid_precision_at_500": valid_metrics["precision_at_500"],
        "train_pr_auc": train_metrics["pr_auc"],
        "valid_pr_auc": valid_metrics["pr_auc"],
        "train_roc_auc": train_metrics["roc_auc"],
        "valid_roc_auc": valid_metrics["roc_auc"],
        "valid_f1": valid_metrics["f1"],
        "valid_precision": valid_metrics["precision"],
        "valid_recall": valid_metrics["recall"],
        "valid_accuracy": valid_metrics["accuracy"],
        "fit_time_sec": round(fit_time_sec, 2),
    }


def plot_scoreboard(scoreboard_df: pd.DataFrame, overall_rate: float, out_path: Path) -> None:
    """보고서 필수 그림 #3: 기준선 2개와 모델 5개의 Valid 성능 비교 막대그래프."""
    plot_df = scoreboard_df.sort_values(
        by=["valid_precision_at_50", "valid_pr_auc", "valid_roc_auc"],
        ascending=[True, True, True],
    )

    colors = [
        "#8c96a0" if m == "Baseline_Dummy" else ("#e68a00" if t == "baseline" else "#2b7bba")
        for m, t in zip(plot_df["model"], plot_df["type"])
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)

    # 왼쪽: 1순위 지표 Valid Precision@50
    p50_pct = plot_df["valid_precision_at_50"] * 100
    bars1 = axes[0].barh(plot_df["model"], p50_pct, color=colors)
    axes[0].axvline(
        overall_rate * 100,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"전체 평균 성공률 ({overall_rate * 100:.1f}%)",
    )
    axes[0].set_title("Valid Precision@50 (%) — 높을수록 우수", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("상위 50개 중 실제 성공 비율 (%)")
    axes[0].set_xlim(0, 112)
    axes[0].legend(loc="lower right")
    axes[0].grid(axis="x", linestyle=":", alpha=0.5)
    for bar, val in zip(bars1, p50_pct):
        axes[0].text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9)

    # 오른쪽: 보조 순위 지표 Valid PR-AUC
    bars2 = axes[1].barh(plot_df["model"], plot_df["valid_pr_auc"], color=colors)
    axes[1].axvline(
        overall_rate,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"무작위 기준선 ({overall_rate:.3f})",
    )
    axes[1].set_title("Valid PR-AUC — 전체 순위 판별력", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("PR-AUC (Average Precision)")
    axes[1].set_xlim(0, max(0.85, plot_df["valid_pr_auc"].max() * 1.18))
    axes[1].legend(loc="lower right")
    axes[1].grid(axis="x", linestyle=":", alpha=0.5)
    for bar, val in zip(bars2, plot_df["valid_pr_auc"]):
        axes[1].text(val + 0.012, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    train_df = pd.read_csv("data/train.csv")
    valid_df = pd.read_csv("data/valid.csv")

    X_train = train_df.drop(columns=["target"])
    y_train = train_df["target"].to_numpy()
    X_valid = valid_df.drop(columns=["target"])
    y_valid = valid_df["target"].to_numpy()

    rows = []

    # 1. 기준선 ①: 아무것도 안 함 (항상 다수 클래스인 실패=0 예측)
    t0 = time.perf_counter()
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    dummy_fit_time = time.perf_counter() - t0
    dummy_tr_metrics = evaluate_predictions(y_train, dummy.predict_proba(X_train)[:, 1], dummy.predict(X_train))
    dummy_va_metrics = evaluate_predictions(y_valid, dummy.predict_proba(X_valid)[:, 1], dummy.predict(X_valid))
    rows.append(build_result_row("Baseline_Dummy", "baseline", dummy_tr_metrics, dummy_va_metrics, dummy_fit_time))
    print(f"[완료] Baseline_Dummy -> Valid P@50: {dummy_va_metrics['precision_at_50']:.4f}, PR-AUC: {dummy_va_metrics['pr_auc']:.4f}")

    # 2. 기준선 ②: 사람이 정한 규칙 (목표액 <= $5,000 & 기간 <= 45일 & 평균 이상 카테고리)
    t0 = time.perf_counter()
    hr_tr_pred, hr_tr_score = human_rule_predict(X_train)
    hr_va_pred, hr_va_score = human_rule_predict(X_valid)
    hr_time = time.perf_counter() - t0
    hr_tr_metrics = evaluate_predictions(y_train, hr_tr_score, hr_tr_pred)
    hr_va_metrics = evaluate_predictions(y_valid, hr_va_score, hr_va_pred)
    rows.append(build_result_row("Baseline_HumanRule", "baseline", hr_tr_metrics, hr_va_metrics, hr_time))
    print(f"[완료] Baseline_HumanRule -> Valid P@50: {hr_va_metrics['precision_at_50']:.4f}, PR-AUC: {hr_va_metrics['pr_auc']:.4f}")

    # 3. 머신러닝 모델 5개 학습 (모두 전처리 Pipeline으로 묶어 누수 차단)
    estimators = [
        ("LogisticRegression", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ("DecisionTree", DecisionTreeClassifier(max_depth=10, min_samples_leaf=50, random_state=RANDOM_STATE)),
        (
            "RandomForest",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                min_samples_leaf=20,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "XGBoost",
            XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.08,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        (
            "LightGBM",
            LGBMClassifier(
                n_estimators=300,
                num_leaves=31,
                learning_rate=0.08,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbose=-1,
            ),
        ),
    ]

    trained_models = {}
    for name, est in estimators:
        pipe = Pipeline(
            steps=[
                ("prep", build_preprocessing_pipeline(min_category_freq=50)),
                ("model", est),
            ]
        )
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_sec = time.perf_counter() - t0

        tr_prob = pipe.predict_proba(X_train)[:, 1]
        tr_pred = pipe.predict(X_train)
        va_prob = pipe.predict_proba(X_valid)[:, 1]
        va_pred = pipe.predict(X_valid)

        tr_metrics = evaluate_predictions(y_train, tr_prob, tr_pred)
        va_metrics = evaluate_predictions(y_valid, va_prob, va_pred)
        rows.append(build_result_row(name, "model", tr_metrics, va_metrics, fit_sec))
        trained_models[name] = (pipe, va_metrics)

        print(
            f"[완료] {name} ({fit_sec:.1f}s) -> "
            f"Valid P@50: {va_metrics['precision_at_50']:.4f}, "
            f"P@500: {va_metrics['precision_at_500']:.4f}, "
            f"PR-AUC: {va_metrics['pr_auc']:.4f}, "
            f"ROC-AUC: {va_metrics['roc_auc']:.4f}"
        )

    # 4. scoreboard.csv 저장 (Valid Precision@50 -> PR-AUC -> ROC-AUC 내림차순)
    scoreboard_df = pd.DataFrame(rows).sort_values(
        by=["valid_precision_at_50", "valid_pr_auc", "valid_roc_auc"],
        ascending=[False, False, False],
    )
    scoreboard_df.to_csv("scoreboard.csv", index=False)
    print("\n=== scoreboard.csv 저장 완료 ===")
    print(scoreboard_df.to_string(index=False))

    # 5. 모델 중 Valid PR-AUC + P@50 기준 최고 1개 참고 저장
    best_model_name = max(
        trained_models.keys(),
        key=lambda n: (trained_models[n][1]["valid_pr_auc"] if "valid_pr_auc" in trained_models[n][1] else trained_models[n][1]["pr_auc"], trained_models[n][1]["precision_at_50"]),
    )
    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(trained_models[best_model_name][0], artifacts_dir / "best_baseline_model.joblib")
    print(f"\n참고용 최고 순위 모델 저장: artifacts/best_baseline_model.joblib ({best_model_name})")

    # 6. 비교 그래프 저장
    figures_dir = Path("figures")
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_scoreboard(scoreboard_df, float(y_valid.mean()), figures_dir / "scoreboard_comparison.png")
    print("저장 완료: figures/scoreboard_comparison.png")


if __name__ == "__main__":
    main()
