# Kickstarter 크라우드펀딩 성공 예측 프로젝트

오픈 전 설정 정보(목표 금액, 카테고리, 펀딩 기간, 출시 시점, 제목 특성 등)만을 사용해 크라우드펀딩 프로젝트의 목표 금액 달성(`successful`) 여부를 예측하고, 플랫폼 MD가 메인 배너에 노출할 상위 50개(`Precision@50`)를 선별하는 머신러닝 분류 프로젝트입니다.

## 프로젝트 구조
- `CLAUDE.md` : 데이터 누수 방지, `test.csv` 잠금, 재현성(`random_state=42`) 규칙
- `topic_card.md` : 1차시 산출물 — 문제 정의(질문, 결정자, 예산 K=50, 틀림 비용, 지표)
- `data_card.md` : 2차시 산출물 — 데이터 분할, 누수 제거, Train 기준 전처리 및 탐색 요약
- `ai_log.md` : 실험 전 예상과 결과·검증 기록
- `src/01_inspect_raw.py` : 1차시 — 원본 데이터 크기·열·결측치·`state` 비율 확인
- `src/02_split_data.py` : 2차시 — 누수 열 제거 후 Train/Valid/Test(60/20/20) 분할
- `src/features.py` : 행 단위 파생변수 추출기 및 Train 기준 이상치 클리핑 `Pipeline`
- `src/03_preprocess.py` : 2차시 — `Pipeline` Train 학습 및 Valid 변환 검증 (`artifacts/preprocessor.joblib` 저장)
- `src/04_eda.py` : 2차시 — Train 데이터 기반 탐색 그래프 2개 생성 (`figures/`)
- `data/` : 원본 및 분할 데이터 (`raw.csv`, `train.csv`, `valid.csv`, `test.csv` — Git 제외)

## 환경 설정 및 실행 방법
1. 가상환경 활성화 및 패키지 설치
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. 데이터 준비
   - Kaggle([Kickstarter Projects](https://www.kaggle.com/datasets/kemical/kickstarter-projects))에서 `ks-projects-201801.csv`를 받아 `data/raw.csv`로 저장합니다.
3. 1~2차시 재현 실행 순서
   ```bash
   .venv/bin/python src/01_inspect_raw.py
   .venv/bin/python src/02_split_data.py
   .venv/bin/python src/03_preprocess.py
   .venv/bin/python src/04_eda.py
   ```
