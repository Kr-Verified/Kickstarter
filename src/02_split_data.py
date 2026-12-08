"""2차시 (1/3): 원본 데이터를 누수 열 제거 후 Train / Valid / Test(60/20/20)로 분할합니다.

주의:
- random_state=42, 계층적 분할(stratify)을 사용합니다.
- 이 스크립트에서 data/test.csv 를 저장한 뒤에는 최종 판정 전까지 절대 읽지 않습니다.
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42

# 펀딩 오픈 전에는 알 수 없는 미래 정보(누수 열)와 식별자 열
LEAKAGE_AND_ID_COLS = [
    "ID",                # 고유 번호 (수집 순서 등 간접 누수 방지)
    "state",             # 정답 열 자체 (target으로 변환 후 제거)
    "backers",           # 펀딩 진행 후 누적 후원자 수
    "pledged",           # 펀딩 진행 후 누적 모금액
    "usd pledged",       # 펀딩 진행 후 달러 환산 모금액
    "usd_pledged_real",  # 펀딩 진행 후 보정 달러 모금액
    "goal",              # 통화가 섞여 있어 혼동을 주는 원본 목표액 (usd_goal_real 사용)
]


def main() -> None:
    raw_path = Path("data/raw.csv")
    df = pd.read_csv(raw_path)

    # 1. 종료 상태가 명확한 successful(1), failed(0)만 남김
    df = df[df["state"].isin(["successful", "failed"])].copy()
    df["target"] = (df["state"] == "successful").astype(int)

    # 2. 누수 열과 불필요한 열을 분할 전에 아예 제거
    keep_cols = [col for col in df.columns if col not in LEAKAGE_AND_ID_COLS]
    df = df[keep_cols]

    # 3. 1차 분할: Train+Valid (80%) vs Test (20%)
    train_valid_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=df["target"],
    )

    # 4. 2차 분할: Train (전체의 60%) vs Valid (전체의 20%)
    train_df, valid_df = train_test_split(
        train_valid_df,
        test_size=0.25,  # 0.8 * 0.25 = 0.20
        random_state=RANDOM_STATE,
        stratify=train_valid_df["target"],
    )

    # 5. CSV 파일로 저장
    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train.csv", index=False)
    valid_df.to_csv(out_dir / "valid.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)

    print("=== 데이터 분할 완료 (60% / 20% / 20%) ===")
    print(f"Train 행 수: {len(train_df):,} (성공 비율: {train_df['target'].mean() * 100:.2f}%)")
    print(f"Valid 행 수: {len(valid_df):,}")
    print(f"Test  행 수: {len(test_df):,} (저장 완료 — 최종 판정 전까지 미열람)")
    print(f"남긴 오픈 전 열({len(train_df.columns)}개): {list(train_df.columns)}")


if __name__ == "__main__":
    main()
