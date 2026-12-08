# 데이터 카드 (2차시 — 데이터 분할 및 전처리)

## 1. 원본 데이터 개요 (`data/raw.csv`)
- **출처**: Kickstarter Projects (`ks-projects-201801.csv`)
- **원본 크기**: `378,661`행 × `15`열
- **원본 `state` 분포**:
  - `failed`: 197,719건 (52.22%)
  - `successful`: 133,956건 (35.38%)
  - `canceled`: 38,779건 (10.24%)
  - `undefined`: 3,562건 (0.94%)
  - `live`: 2,799건 (0.74%)
  - `suspended`: 1,846건 (0.49%)

## 2. 정답(`target`) 정의 및 데이터 분할 (`src/02_split_data.py`)
- **대상 필터링**: 종료 결과가 명확한 `successful` (`1`)과 `failed` (`0`)만 사용 → **`331,675`행** (원본 대비 87.59%, 성공 비율 `40.39%`)
- **분할 방식**: `random_state=42`, `stratify=target` 기준 **60% / 20% / 20%** 분할
  - `data/train.csv`: **`199,005`행** (성공 비율 `40.39%`)
  - `data/valid.csv`: **`66,335`행**
  - `data/test.csv`: **`66,335`행** *(저장 후 최종 판정 전까지 미열람)*

## 3. 데이터 누수(Leakage) 제거 내역
펀딩이 시작된 뒤에만 알 수 있는 결과 정보와 식별자 열은 분할 단계에서 즉시 제거했습니다.
- 제거 열: `ID`, `state`, `backers`(후원자 수), `pledged`, `usd pledged`, `usd_pledged_real`(실제 모금액), `goal`(통화 혼재 원본 목표액 — USD 보정값 `usd_goal_real` 사용)
- 남은 오픈 전 열(9개): `name`, `category`, `main_category`, `currency`, `deadline`, `launched`, `country`, `usd_goal_real`, `target`

## 4. 전처리 파이프라인 및 Train 기준값 (`src/features.py`, `src/03_preprocess.py`)
모든 기준값은 **`data/train.csv`에서만** `Pipeline` 내부에서 학습(`.fit()`)하고 `Valid`에는 `.transform()`만 적용했습니다.

1. **행 단위 오픈 전 파생변수 (`PrelaunchFeatureExtractor`)**
   - `duration_days`: `(deadline - launched)` 일수 (0 이하 오류는 결측 처리)
   - `launch_month`, `launch_dayofweek`, `launch_hour`: 출시 시점
   - `name_length`, `name_word_count`, `has_exclamation`, `has_question`: 제목 길이 및 문장부호
   - `log_usd_goal`: `log1p(usd_goal_real)` (극단적 오른쪽 치우침 완화)
   - `country == 'N,0"'` 이상 표기(Train 124건) → 결측(`NaN`) 변환 후 `"UNKNOWN"`으로 통합
2. **수치형 전처리 (`SimpleImputer(median)` → `TrainQuantileClipper(0.5%~99.5%)` → `StandardScaler`)**
   - Train 결측 현황: `name` 3건 외 결측 없음 (`usd_goal_real` 범위가 `$0.01` ~ `$110,169,800`로 극단값이 커서 분위수 클리핑 적용)
   - 주요 Train 기준값:
     - `usd_goal_real`: 중앙값 `5,000.0`, 클리핑 `25.0 ~ 550,000.0`
     - `duration_days`: 중앙값 `29.657일`, 클리핑 `6.110 ~ 89.051일`
     - `name_length`: 중앙값 `33자`, 클리핑 `5 ~ 62자`
3. **범주형 전처리 (`SimpleImputer(constant="UNKNOWN")` → `OneHotEncoder(min_frequency=50, handle_unknown="ignore")`)**
   - 대상: `main_category`(15개), `category`(159개), `currency`(14개), `country`(23개)
   - 변환 결과: **`213`개 입력 변수** 생성 (`X_train`: `199,005 × 213`, `X_valid`: `66,335 × 213`, 결측치 `0`개)

## 5. 탐색 그래프 인사이트 (`src/04_eda.py`, Train 데이터만 사용)
1. **카테고리별 성공률 (`figures/eda_01_category_success_rate.png`)**
   - `Dance` (`66.79%`), `Theater` (`64.04%`), `Comics` (`59.21%`), `Music` (`52.83%`)가 전체 평균(`40.39%`)보다 크게 높음
   - `Journalism` (`23.05%`), `Technology` (`23.80%`), `Crafts` (`27.00%`), `Food` (`27.72%`)는 상대적으로 성공률이 낮음
2. **목표 금액 및 펀딩 기간 (`figures/eda_02_goal_duration_vs_success.png`)**
   - 목표 금액 중앙값: 성공 프로젝트 **`$3,868.66`** vs 실패 프로젝트 **`$7,500.00`** (목표 금액이 낮을수록 성공 비중이 높음)
   - 펀딩 기간: `1~15일` (`49.65%`), `31~45일` (`46.43%`) 대비 `46~60일` 장기 설정은 **`27.23%`**로 성공률이 크게 낮음
