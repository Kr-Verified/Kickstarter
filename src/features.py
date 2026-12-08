"""오픈 전 정보 추출 및 Train 기준 이상치 클리핑을 담당하는 전처리 변환기 모음."""

from typing import List, Optional
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 펀딩 오픈 전에 확정되는 수치형/범주형 입력 열 이름
NUMERIC_FEATURES: List[str] = [
    "usd_goal_real",
    "log_usd_goal",
    "duration_days",
    "launch_month",
    "launch_dayofweek",
    "launch_hour",
    "name_length",
    "name_word_count",
    "has_exclamation",
    "has_question",
]

CATEGORICAL_FEATURES: List[str] = [
    "main_category",
    "category",
    "currency",
    "country",
]


class PrelaunchFeatureExtractor(BaseEstimator, TransformerMixin):
    """오픈 전 원시 열(날짜, 제목, 국가, 목표액)을 모델 입력용 정형 열로 바꿉니다.

    각 행 안에서만 계산되므로 Train/Valid/Test 간 데이터 누수가 발생하지 않습니다.
    """

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # 1. 날짜 파생변수 (펀딩 기간, 출시 월/요일/시각)
        launched = pd.to_datetime(df["launched"], errors="coerce")
        deadline = pd.to_datetime(df["deadline"], errors="coerce")
        duration_days = (deadline - launched).dt.total_seconds() / 86400.0

        # 음수 기간 등 명백한 날짜 오류는 결측으로 돌려 중앙값 대치 대상에 포함
        duration_days = duration_days.where(duration_days > 0, np.nan)

        # 2. 제목 길이·단어 수·문장부호 파생변수 (결측치는 빈 문자열로 처리)
        name_series = df["name"].fillna("").astype(str)

        # 3. 잘못 기록된 국가 코드('N,0"')는 결측치(NaN)로 바꿔 UNKNOWN 처리되도록 통일
        country_clean = df["country"].replace('N,0"', np.nan)

        # 4. 목표 금액은 치우침이 매우 크므로 로그 변환 열을 함께 생성
        goal_clean = pd.to_numeric(df["usd_goal_real"], errors="coerce")
        log_usd_goal = np.log1p(np.maximum(goal_clean, 0.0))

        out = pd.DataFrame(
            {
                "usd_goal_real": goal_clean,
                "log_usd_goal": log_usd_goal,
                "duration_days": duration_days,
                "launch_month": launched.dt.month,
                "launch_dayofweek": launched.dt.dayofweek,
                "launch_hour": launched.dt.hour,
                "name_length": name_series.str.len(),
                "name_word_count": name_series.str.split().str.len(),
                "has_exclamation": name_series.str.contains("!", regex=False).astype(int),
                "has_question": name_series.str.contains("?", regex=False).astype(int),
                "main_category": df["main_category"],
                "category": df["category"],
                "currency": df["currency"],
                "country": country_clean,
            },
            index=df.index,
        )
        return out[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


class TrainQuantileClipper(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    """Train 데이터의 분위수(기본 하위 0.5% ~ 상위 99.5%) 기준으로 극단 이상치를 잘라냅니다.

    반드시 fit() 시점의 Train 데이터에서만 상한/하한 기준값을 학습합니다.
    """

    def __init__(self, lower_quantile: float = 0.005, upper_quantile: float = 0.995):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        arr = np.asarray(X, dtype=float)
        self.n_features_in_ = arr.shape[1]
        self.lower_bounds_ = np.nanquantile(arr, self.lower_quantile, axis=0)
        self.upper_bounds_ = np.nanquantile(arr, self.upper_quantile, axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_bounds_, self.upper_bounds_)


def build_preprocessing_pipeline(min_category_freq: int = 50) -> Pipeline:
    """결측치 처리, 이상치 클리핑, 스케일링, 원-핫 인코딩을 하나로 묶은 Pipeline을 반환합니다."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("clipper", TrainQuantileClipper(lower_quantile=0.005, upper_quantile=0.995)),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=min_category_freq,
                ),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ]
    )

    return Pipeline(
        steps=[
            ("extract", PrelaunchFeatureExtractor()),
            ("transform", column_transformer),
        ]
    )
