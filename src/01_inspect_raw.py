"""1차시: 원본 데이터 크기, 열 정보, 결측치, 정답(state) 비율을 확인하는 스크립트."""

import pandas as pd


def main() -> None:
    # 원본 CSV 파일 불러오기
    df = pd.read_csv("data/raw.csv")

    print("=== 1. 데이터 크기 (행, 열) ===")
    print(df.shape)

    print("\n=== 2. 열 이름과 자료형 ===")
    print(df.dtypes)

    print("\n=== 3. 결측치 개수 ===")
    print(df.isna().sum())

    print("\n=== 4. state(펀딩 결과) 분포 ===")
    state_counts = df["state"].value_counts(dropna=False)
    state_ratios = df["state"].value_counts(normalize=True, dropna=False) * 100
    summary = pd.DataFrame({"건수": state_counts, "비율(%)": state_ratios.round(2)})
    print(summary)

    # successful vs failed 만 남겼을 때의 크기와 성공률 확인
    binary_df = df[df["state"].isin(["successful", "failed"])]
    print("\n=== 5. successful / failed 만 남긴 경우 ===")
    print(f"행 수: {len(binary_df):,} / 전체 대비 {(len(binary_df) / len(df) * 100):.2f}%")
    success_rate = (binary_df["state"] == "successful").mean() * 100
    print(f"성공(successful) 비율: {success_rate:.2f}%")
    print(f"실패(failed) 비율: {100 - success_rate:.2f}%")

    print("\n=== 6. 상위 3행 미리보기 ===")
    print(df.head(3).T)


if __name__ == "__main__":
    main()
