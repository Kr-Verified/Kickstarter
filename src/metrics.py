"""3~4차시 공통 평가 지표 및 사람 규칙 기준선 모듈."""

from typing import Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from features import PrelaunchFeatureExtractor

# 2차시 Train 탐색에서 전체 평균(40.39%)보다 성공률이 높았던 8개 카테고리
HIGH_SUCCESS_CATEGORIES = {
    "Dance",
    "Theater",
    "Comics",
    "Music",
    "Art",
    "Games",
    "Design",
    "Film & Video",
}


def precision_at_k(y_true, y_score, k: int = 50) -> float:
    """예측 확률(점수)이 가장 높은 상위 k개 중 실제 성공(1)의 비율을 계산합니다."""
    y_true_arr = np.asarray(y_true)
    y_score_arr = np.asarray(y_score, dtype=float)
    # 동점일 때도 입력 순서가 유지되도록 안정 정렬(mergesort) 사용
    top_idx = np.argsort(-y_score_arr, kind="mergesort")[:k]
    return float(np.mean(y_true_arr[top_idx]))


def evaluate_predictions(y_true, y_prob, y_pred, k: int = 50) -> Dict[str, float]:
    """Precision@50을 비롯한 주요 분류 평가 지표를 한 번에 계산해 소수점 4자리로 반환합니다."""
    y_true_arr = np.asarray(y_true)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred_arr = np.asarray(y_pred)

    return {
        "precision_at_50": round(precision_at_k(y_true_arr, y_prob_arr, k=k), 4),
        "precision_at_500": round(precision_at_k(y_true_arr, y_prob_arr, k=500), 4),
        "pr_auc": round(float(average_precision_score(y_true_arr, y_prob_arr)), 4),
        "roc_auc": round(float(roc_auc_score(y_true_arr, y_prob_arr)), 4),
        "f1": round(float(f1_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred_arr)), 4),
    }


def human_rule_predict(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """사람이 정한 규칙 기준선으로 예측 이진값(y_pred)과 만족 비율 점수(y_score)를 계산합니다.

    규칙: 목표액 $5,000 이하 AND 펀딩 기간 45일 이하 AND 평균 이상 성공률 카테고리
    """
    feat_df = PrelaunchFeatureExtractor().transform(df)
    c1 = feat_df["usd_goal_real"] <= 5000
    c2 = feat_df["duration_days"] <= 45
    c3 = feat_df["main_category"].isin(HIGH_SUCCESS_CATEGORIES)

    y_pred = (c1 & c2 & c3).astype(int).to_numpy()
    y_score = ((c1.astype(float) + c2.astype(float) + c3.astype(float)) / 3.0).to_numpy()
    return y_pred, y_score
