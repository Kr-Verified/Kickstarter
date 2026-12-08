"""2차시 (2/3): Train 데이터만으로 전처리 Pipeline을 학습하고 Valid 변환을 검증합니다.

주의:
- data/test.csv 는 절대 읽지 않습니다.
- 중앙값, 이상치 상하한, 스케일링 평균/표준편차, 희소 범주 기준은 모두 Train에서만 구합니다.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from features import NUMERIC_FEATURES, build_preprocessing_pipeline


def main() -> None:
    train_df = pd.read_csv("data/train.csv")
    valid_df = pd.read_csv("data/valid.csv")

    X_train = train_df.drop(columns=["target"])
    X_valid = valid_df.drop(columns=["target"])

    # 1. 전처리 Pipeline 생성 및 Train에만 fit
    preprocessor = build_preprocessing_pipeline(min_category_freq=50)
    X_train_proc = preprocessor.fit_transform(X_train)
    X_valid_proc = preprocessor.transform(X_valid)

    # 2. Train에서 학습된 기준값(중앙값, 이상치 클리핑 범위) 출력 -> 누수 여부 확인용
    col_tf = preprocessor.named_steps["transform"]
    num_pipe = col_tf.named_transformers_["num"]
    medians = num_pipe.named_steps["imputer"].statistics_
    clipper = num_pipe.named_steps["clipper"]

    print("=== Train 기준 수치형 전처리 기준값 ===")
    stats_df = pd.DataFrame(
        {
            "변수": NUMERIC_FEATURES,
            "중앙값(Train)": np.round(medians, 3),
            "클리핑_하한(0.5%)": np.round(clipper.lower_bounds_, 3),
            "클리핑_상한(99.5%)": np.round(clipper.upper_bounds_, 3),
        }
    )
    print(stats_df.to_string(index=False))

    # 3. 변환 결과 크기 및 결측치(NaN) 없음 검증
    feature_names = col_tf.get_feature_names_out()
    print("\n=== 전처리 변환 결과 확인 ===")
    print(f"변환 후 입력 변수 수: {len(feature_names)}개")
    print(f"X_train 변환 shape: {X_train_proc.shape}")
    print(f"X_valid 변환 shape: {X_valid_proc.shape}")

    train_nan = np.isnan(X_train_proc.data).sum() if hasattr(X_train_proc, "data") else np.isnan(X_train_proc).sum()
    valid_nan = np.isnan(X_valid_proc.data).sum() if hasattr(X_valid_proc, "data") else np.isnan(X_valid_proc).sum()
    print(f"결측치(NaN) 개수 -> Train: {train_nan}, Valid: {valid_nan}")

    # 4. 학습된 전처리 파이프라인 저장
    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, artifacts_dir / "preprocessor.joblib")
    print("저장 완료: artifacts/preprocessor.joblib")


if __name__ == "__main__":
    main()
