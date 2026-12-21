"""4차시: 과적합 실험, 임계값 이동 분석, 특성 중요도 해석을 수행하고 최종 후보 모델을 저장합니다.

주의:
- data/test.csv 는 절대 읽지 않습니다.
- 모든 분석과 하이퍼파라미터 선택은 Train과 Valid만 사용합니다.
"""

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

from features import build_preprocessing_pipeline
from metrics import evaluate_predictions, precision_at_k

RANDOM_STATE = 42
NUM_LEAVES_LIST = [4, 8, 16, 31, 63, 127, 255, 511]

plt.rcParams["font.family"] = ["AppleGothic", "Apple SD Gothic Neo", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


def run_overfitting_experiment(X_train_proc, y_train, X_valid_proc, y_valid) -> pd.DataFrame:
    """LightGBM의 num_leaves를 늘려 가며 Train vs Valid 과적합 곡선을 측정합니다."""
    rows = []
    for leaves in NUM_LEAVES_LIST:
        model = LGBMClassifier(
            n_estimators=300,
            num_leaves=leaves,
            learning_rate=0.08,
            min_child_samples=10,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(X_train_proc, y_train)

        tr_prob = model.predict_proba(X_train_proc)[:, 1]
        tr_pred = (tr_prob >= 0.5).astype(int)
        va_prob = model.predict_proba(X_valid_proc)[:, 1]
        va_pred = (va_prob >= 0.5).astype(int)

        tr_m = evaluate_predictions(y_train, tr_prob, tr_pred)
        va_m = evaluate_predictions(y_valid, va_prob, va_pred)

        rows.append(
            {
                "num_leaves": leaves,
                "train_pr_auc": tr_m["pr_auc"],
                "valid_pr_auc": va_m["pr_auc"],
                "pr_auc_gap": round(tr_m["pr_auc"] - va_m["pr_auc"], 4),
                "train_roc_auc": tr_m["roc_auc"],
                "valid_roc_auc": va_m["roc_auc"],
                "train_precision_at_50": tr_m["precision_at_50"],
                "valid_precision_at_50": va_m["precision_at_50"],
                "valid_precision_at_500": va_m["precision_at_500"],
            }
        )
        print(
            f"[과적합 실험] num_leaves={leaves:>3} | "
            f"Train PR-AUC={tr_m['pr_auc']:.4f}, Valid PR-AUC={va_m['pr_auc']:.4f} "
            f"(격차 {tr_m['pr_auc'] - va_m['pr_auc']:+.4f}) | Valid P@50={va_m['precision_at_50']:.4f}"
        )
    return pd.DataFrame(rows)


def select_best_num_leaves(sweep_df: pd.DataFrame) -> int:
    """Valid PR-AUC가 가장 높고 과적합 격차가 과도하지 않은 num_leaves를 선택합니다."""
    max_valid_pr = sweep_df["valid_pr_auc"].max()
    # 최고 Valid PR-AUC와 0.001 이내로 사실상 동급인 후보 중, 과적합 격차가 가장 작은 단순한 모델 선택
    near_best = sweep_df[sweep_df["valid_pr_auc"] >= max_valid_pr - 0.001].copy()
    best_row = near_best.sort_values(
        by=["valid_pr_auc", "valid_precision_at_50", "pr_auc_gap", "num_leaves"],
        ascending=[False, False, True, True],
    ).iloc[0]
    return int(best_row["num_leaves"])


def plot_overfitting_curve(sweep_df: pd.DataFrame, best_leaves: int, out_path: Path) -> None:
    """보고서 필수 그림 #4: num_leaves 변화에 따른 Train vs Valid 과적합 그래프."""
    x_pos = np.arange(len(sweep_df))
    x_labels = [str(v) for v in sweep_df["num_leaves"]]
    best_idx = int(sweep_df.index[sweep_df["num_leaves"] == best_leaves][0])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # 왼쪽: PR-AUC
    axes[0].plot(x_pos, sweep_df["train_pr_auc"], marker="o", linewidth=2, color="#1f77b4", label="Train PR-AUC")
    axes[0].plot(x_pos, sweep_df["valid_pr_auc"], marker="s", linewidth=2, color="#ff7f0e", label="Valid PR-AUC")
    axes[0].axvline(best_idx, color="#2ca02c", linestyle="--", linewidth=1.5, label=f"선택 지점 (num_leaves={best_leaves})")
    axes[0].set_title("모델 복잡도(num_leaves)에 따른 PR-AUC 변화", fontsize=12, fontweight="bold")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(x_labels)
    axes[0].set_xlabel("LightGBM num_leaves (오른쪽일수록 복잡한 모델)")
    axes[0].set_ylabel("PR-AUC")
    axes[0].legend()
    axes[0].grid(True, linestyle=":", alpha=0.5)

    # 오른쪽: Precision@50
    axes[1].plot(x_pos, sweep_df["train_precision_at_50"] * 100, marker="o", linewidth=2, color="#1f77b4", label="Train Precision@50")
    axes[1].plot(x_pos, sweep_df["valid_precision_at_50"] * 100, marker="s", linewidth=2, color="#ff7f0e", label="Valid Precision@50")
    axes[1].axvline(best_idx, color="#2ca02c", linestyle="--", linewidth=1.5, label=f"선택 지점 (num_leaves={best_leaves})")
    axes[1].set_title("모델 복잡도에 따른 Precision@50 (%) 변화", fontsize=12, fontweight="bold")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(x_labels)
    axes[1].set_xlabel("LightGBM num_leaves")
    axes[1].set_ylabel("Precision@50 (%)")
    axes[1].set_ylim(75, 103)
    axes[1].legend()
    axes[1].grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def analyze_thresholds(y_valid: np.ndarray, y_prob: np.ndarray, out_path: Path) -> tuple[pd.DataFrame, float]:
    """임계값 이동에 따른 정밀도·재현율·F1 변화를 계산하고 그래프를 저장합니다."""
    thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)
    rows = []
    for t in thresholds:
        pred = (y_prob >= t).astype(int)
        rows.append(
            {
                "threshold": float(t),
                "precision": round(float(precision_score(y_valid, pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_valid, pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_valid, pred, zero_division=0)), 4),
                "n_pred_pos": int(pred.sum()),
            }
        )
    th_df = pd.DataFrame(rows)
    top50_threshold = float(np.sort(y_prob)[-50])

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.plot(th_df["threshold"], th_df["precision"], marker="o", linewidth=2, label="정밀도 (Precision)")
    ax.plot(th_df["threshold"], th_df["recall"], marker="s", linewidth=2, label="재현율 (Recall)")
    ax.plot(th_df["threshold"], th_df["f1"], marker="^", linewidth=2, label="F1 점수")
    ax.axvline(0.50, color="#666666", linestyle="--", linewidth=1.3, label="기본 임계값 (0.50)")
    ax.axvline(
        top50_threshold,
        color="#d62728",
        linestyle="-.",
        linewidth=1.6,
        label=f"상위 50개 컷오프 ({top50_threshold:.3f})",
    )
    ax.set_title("임계값(Threshold) 이동에 따른 정밀도·재현율 변화 (Valid)", fontsize=12, fontweight="bold")
    ax.set_xlabel("판정 임계값 (예측 확률 기준)")
    ax.set_ylabel("점수 (0 ~ 1)")
    ax.set_xlim(0.08, 0.96)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="best")
    ax.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return th_df, top50_threshold


def map_feature_group(raw_name: str) -> str:
    """인코딩된 특성 이름을 원래 오픈 전 변수 그룹 이름으로 묶습니다."""
    clean = raw_name.replace("num__", "").replace("cat__", "")
    if clean in {"usd_goal_real", "log_usd_goal"}:
        return "목표 금액 (usd_goal_real + log)"
    if clean == "duration_days":
        return "펀딩 기간 (duration_days)"
    if clean in {"launch_month", "launch_dayofweek", "launch_hour"}:
        return "출시 시점 (월·요일·시각)"
    if clean in {"name_length", "name_word_count", "has_exclamation", "has_question"}:
        return "제목 특성 (길이·단어·부호)"
    if clean.startswith("main_category_"):
        return "대분류 카테고리 (main_category)"
    if clean.startswith("category_"):
        return "세부 카테고리 (category)"
    if clean.startswith("currency_"):
        return "통화 (currency)"
    if clean.startswith("country_"):
        return "국가 (country)"
    return clean


def format_feature_label(raw_name: str) -> str:
    """그래프 표기용으로 prefix를 간결하게 정리합니다."""
    return raw_name.replace("num__", "").replace("cat__", "")


def analyze_feature_importance(final_pipe: Pipeline, out_path: Path) -> pd.DataFrame:
    """최종 모델의 Gain 기반 특성 중요도를 그룹별 및 세부 특성 Top 15로 정리합니다."""
    col_tf = final_pipe.named_steps["prep"].named_steps["transform"]
    model = final_pipe.named_steps["model"]

    feature_names = list(col_tf.get_feature_names_out())
    gains = model.booster_.feature_importance(importance_type="gain").astype(float)
    total_gain = float(gains.sum()) if gains.sum() > 0 else 1.0

    feat_df = pd.DataFrame(
        {
            "level": "feature",
            "name": [format_feature_label(n) for n in feature_names],
            "group": [map_feature_group(n) for n in feature_names],
            "gain": gains,
            "share_pct": (gains / total_gain) * 100.0,
        }
    ).sort_values("gain", ascending=False)

    group_df = (
        feat_df.groupby("group", as_index=False)[["gain", "share_pct"]]
        .sum()
        .sort_values("gain", ascending=False)
    )
    group_df.insert(0, "level", "group")
    group_df = group_df.rename(columns={"group": "name"})
    group_df["group"] = group_df["name"]

    # 그래프 2-panel 시각화
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

    g_plot = group_df.sort_values("share_pct", ascending=True)
    bars1 = axes[0].barh(g_plot["name"], g_plot["share_pct"], color="#2b7bba")
    axes[0].set_title("원본 오픈 전 변수 그룹별 중요도 비중 (%)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Gain 비중 (%)")
    axes[0].set_xlim(0, g_plot["share_pct"].max() * 1.22)
    axes[0].grid(axis="x", linestyle=":", alpha=0.5)
    for bar, val in zip(bars1, g_plot["share_pct"]):
        axes[0].text(val + 0.6, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9)

    top15 = feat_df.head(15).sort_values("share_pct", ascending=True)
    bars2 = axes[1].barh(top15["name"], top15["share_pct"], color="#4c9f70")
    axes[1].set_title("개별 인코딩 특성 중요도 Top 15 (Gain %)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Gain 비중 (%)")
    axes[1].set_xlim(0, top15["share_pct"].max() * 1.22)
    axes[1].grid(axis="x", linestyle=":", alpha=0.5)
    for bar, val in zip(bars2, top15["share_pct"]):
        axes[1].text(val + 0.4, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    combined = pd.concat([group_df, feat_df.head(30)], ignore_index=True)
    combined["gain"] = combined["gain"].round(2)
    combined["share_pct"] = combined["share_pct"].round(3)
    return combined


def main() -> None:
    scoreboard_df = pd.read_csv("scoreboard.csv")
    print("3차시 최고 순위 모델 확인:", scoreboard_df.iloc[0]["model"])

    train_df = pd.read_csv("data/train.csv")
    valid_df = pd.read_csv("data/valid.csv")

    X_train = train_df.drop(columns=["target"])
    y_train = train_df["target"].to_numpy()
    X_valid = valid_df.drop(columns=["target"])
    y_valid = valid_df["target"].to_numpy()

    # 1. 전처리 Pipeline을 Train에만 fit하고 Valid에는 transform만 적용
    prep = build_preprocessing_pipeline(min_category_freq=50)
    X_train_proc = prep.fit_transform(X_train)
    X_valid_proc = prep.transform(X_valid)

    # 2. 과적합 실험 (num_leaves 스윕)
    sweep_df = run_overfitting_experiment(X_train_proc, y_train, X_valid_proc, y_valid)
    artifacts_dir = Path("artifacts")
    figures_dir = Path("figures")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    sweep_df.to_csv(artifacts_dir / "overfitting_results.csv", index=False)
    best_leaves = select_best_num_leaves(sweep_df)
    print(f"\n선정된 최적 num_leaves = {best_leaves}")
    plot_overfitting_curve(sweep_df, best_leaves, figures_dir / "overfitting_curve.png")

    # 3. 최종 후보 모델을 전체 Pipeline으로 묶어 Train에 재학습 후 저장
    final_pipe = Pipeline(
        steps=[
            ("prep", build_preprocessing_pipeline(min_category_freq=50)),
            (
                "model",
                LGBMClassifier(
                    n_estimators=300,
                    num_leaves=best_leaves,
                    learning_rate=0.08,
                    min_child_samples=10,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    verbose=-1,
                ),
            ),
        ]
    )
    final_pipe.fit(X_train, y_train)
    joblib.dump(final_pipe, artifacts_dir / "final_model.joblib")

    y_valid_prob = final_pipe.predict_proba(X_valid)[:, 1]
    y_valid_pred = (y_valid_prob >= 0.5).astype(int)
    final_valid_metrics = evaluate_predictions(y_valid, y_valid_prob, y_valid_pred)

    # 4. 임계값 이동 분석
    th_df, top50_threshold = analyze_thresholds(y_valid, y_valid_prob, figures_dir / "threshold_pr_curve.png")
    th_df.to_csv(artifacts_dir / "threshold_analysis.csv", index=False)

    # 5. 특성 중요도 해석
    imp_df = analyze_feature_importance(final_pipe, figures_dir / "feature_importance.png")
    imp_df.to_csv(artifacts_dir / "feature_importance.csv", index=False)

    # 6. 최종 모델 메타데이터 저장 (5차시 Test 평가에서 재사용)
    meta = {
        "model_name": "LightGBM",
        "hyperparameters": {
            "n_estimators": 300,
            "num_leaves": best_leaves,
            "learning_rate": 0.08,
            "min_child_samples": 10,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": RANDOM_STATE,
        },
        "valid_metrics": final_valid_metrics,
        "top50_threshold_valid": round(top50_threshold, 4),
    }
    with open(artifacts_dir / "final_model_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n=== 최종 후보 모델 Valid 요약 ===")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print("\n=== 원본 변수 그룹별 중요도 (%) ===")
    print(imp_df[imp_df["level"] == "group"][["name", "share_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
