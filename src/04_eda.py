"""2차시 (3/3): Train 데이터(data/train.csv)만 사용해 탐색 그래프 2개를 생성합니다.

주의:
- Valid 및 Test 데이터는 탐색 그래프 작성 시 절대 사용하지 않습니다.
"""

import os
from pathlib import Path

# matplotlib 캐시 경고 방지용 임시 설정
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from features import PrelaunchFeatureExtractor

# macOS 한글 폰트 및 마이너스 기호 깨짐 방지 설정
plt.rcParams["font.family"] = ["AppleGothic", "Apple SD Gothic Neo", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


def plot_category_summary(df: pd.DataFrame, out_path: Path) -> None:
    """그림 1: 주요 카테고리별 펀딩 성공률과 프로젝트 수 비교."""
    cat_stats = (
        df.groupby("main_category")["target"]
        .agg(건수="count", 성공률=lambda s: s.mean() * 100)
        .sort_values("성공률", ascending=True)
    )
    overall_rate = df["target"].mean() * 100

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)

    # 왼쪽: 카테고리별 성공률
    colors = ["#2b7bba" if rate >= overall_rate else "#9aa5b1" for rate in cat_stats["성공률"]]
    bars = axes[0].barh(cat_stats.index, cat_stats["성공률"], color=colors)
    axes[0].axvline(overall_rate, color="#d62728", linestyle="--", linewidth=1.5, label=f"전체 평균 ({overall_rate:.1f}%)")
    axes[0].set_title("카테고리별 펀딩 성공률 (%) — Train 기준", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("성공률 (%)")
    axes[0].set_xlim(0, 80)
    axes[0].legend(loc="lower right")
    axes[0].grid(axis="x", linestyle=":", alpha=0.5)
    for bar, val in zip(bars, cat_stats["성공률"]):
        axes[0].text(val + 1.0, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9)

    # 오른쪽: 카테고리별 프로젝트 건수
    bars2 = axes[1].barh(cat_stats.index, cat_stats["건수"], color="#5c85d6", alpha=0.85)
    axes[1].set_title("카테고리별 프로젝트 건수 — Train 기준", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("프로젝트 수 (건)")
    axes[1].set_xlim(0, cat_stats["건수"].max() * 1.18)
    axes[1].grid(axis="x", linestyle=":", alpha=0.5)
    for bar, cnt in zip(bars2, cat_stats["건수"]):
        axes[1].text(cnt + 400, bar.get_y() + bar.get_height() / 2, f"{cnt:,}", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("\n=== [탐색 1] 주요 카테고리별 건수 및 성공률 (Train) ===")
    print(cat_stats.sort_values("성공률", ascending=False).round(2))


def plot_goal_and_duration(df: pd.DataFrame, out_path: Path) -> None:
    """그림 2: 목표 금액 분포(성공 vs 실패) 및 펀딩 기간 구간별 성공률."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    # 왼쪽: 로그 스케일 목표 금액 분포 비교 (성공 vs 실패)
    goal_success = np.log10(np.clip(df.loc[df["target"] == 1, "usd_goal_real"], 1, None))
    goal_fail = np.log10(np.clip(df.loc[df["target"] == 0, "usd_goal_real"], 1, None))

    bins = np.linspace(1, 7, 35)
    axes[0].hist(goal_fail, bins=bins, density=True, alpha=0.5, color="#d95f02", label="실패 (failed)")
    axes[0].hist(goal_success, bins=bins, density=True, alpha=0.5, color="#1b9e77", label="성공 (successful)")
    axes[0].set_title("목표 금액 분포 비교 (성공 vs 실패) — Train 기준", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("목표 금액 (USD, log10 스케일)")
    axes[0].set_ylabel("밀도 (Density)")
    axes[0].set_xticks([1, 2, 3, 4, 5, 6, 7])
    axes[0].set_xticklabels(["$10", "$100", "$1K", "$10K", "$100K", "$1M", "$10M"])
    axes[0].legend()
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    # 오른쪽: 펀딩 기간 구간별 성공률
    dur_bins = [0, 15, 30, 45, 60, 100]
    dur_labels = ["1~15일", "16~30일", "31~45일", "46~60일", "60일 초과"]
    df = df.copy()
    df["dur_group"] = pd.cut(df["duration_days"], bins=dur_bins, labels=dur_labels)
    dur_stats = df.groupby("dur_group", observed=False)["target"].agg(건수="count", 성공률=lambda s: s.mean() * 100)

    bars = axes[1].bar(dur_stats.index.astype(str), dur_stats["성공률"], color="#3b75af", width=0.58)
    axes[1].set_title("펀딩 기간 구간별 성공률 (%) — Train 기준", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("펀딩 기간 구간")
    axes[1].set_ylabel("성공률 (%)")
    axes[1].set_ylim(0, 60)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)
    for bar, (_, row) in zip(bars, dur_stats.iterrows()):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            row["성공률"] + 1.2,
            f"{row['성공률']:.1f}%\n({int(row['건수']):,}건)",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("\n=== [탐색 2] 목표 금액 중앙값 및 기간별 성공률 (Train) ===")
    print(f"성공 프로젝트 목표 금액 중앙값: ${df.loc[df['target'] == 1, 'usd_goal_real'].median():,.2f}")
    print(f"실패 프로젝트 목표 금액 중앙값: ${df.loc[df['target'] == 0, 'usd_goal_real'].median():,.2f}")
    print(dur_stats.round(2))


def main() -> None:
    train_df = pd.read_csv("data/train.csv")

    # 파생변수 추출 (행 단위 계산만 수행)
    extractor = PrelaunchFeatureExtractor()
    feat_df = extractor.transform(train_df)
    feat_df["target"] = train_df["target"].values

    figures_dir = Path("figures")
    figures_dir.mkdir(parents=True, exist_ok=True)

    plot_category_summary(feat_df, figures_dir / "eda_01_category_success_rate.png")
    plot_goal_and_duration(feat_df, figures_dir / "eda_02_goal_duration_vs_success.png")
    print("\n저장 완료: figures/eda_01_category_success_rate.png, figures/eda_02_goal_duration_vs_success.png")


if __name__ == "__main__":
    main()
