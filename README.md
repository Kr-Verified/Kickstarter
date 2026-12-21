# Kickstarter 크라우드펀딩 성공 예측 프로젝트

오픈 전 설정 정보(목표 금액, 카테고리, 펀딩 기간, 출시 시점, 제목 특성 등)만을 사용해 크라우드펀딩 프로젝트의 목표 금액 달성(`successful`) 여부를 예측하고, 플랫폼 MD가 메인 배너에 노출할 상위 50개(`Precision@50`)를 선별하는 머신러닝 분류 프로젝트입니다.

## 프로젝트 구조
- `CLAUDE.md` : 데이터 누수 방지, `test.csv` 잠금, 재현성(`random_state=42`) 규칙
- `topic_card.md` : 1차시 산출물 — 문제 정의(질문, 결정자, 예산 K=50, 틀림 비용, 지표)
- `data_card.md` : 2차시 산출물 — 데이터 분할, 누수 제거, Train 기준 전처리 및 탐색 요약
- `model_selection.md` : 3~4차시 산출물 — 기준선·모델 비교, 과적합 실험, 임계값·특성 중요도 해석 및 최종 모델 선택 이유
- `scoreboard.csv` : 기준선 2개와 모델 5개의 Train/Valid 순위표. 05에서 새로 쓰며 08에서 `final_test` 한 줄을 별도 시험 열에 추가합니다.
- `ai_log.md` : 실험 전 예상과 결과·검증 기록
- `src/01_inspect_raw.py` : 1차시 — 원본 데이터 크기·열·결측치·`state` 비율 확인
- `src/02_split_data.py` : 2차시 — 누수 열 제거 후 Train/Valid/Test(60/20/20) 분할
- `src/features.py` : 행 단위 파생변수 추출기 및 Train 기준 이상치 클리핑 `Pipeline`
- `src/metrics.py` : 3~4차시 공통 평가 지표(`Precision@50`, `PR-AUC`, `ROC-AUC`, `F1`) 및 사람 규칙 기준선
- `src/03_preprocess.py` : 2차시 — `Pipeline` Train 학습 및 Valid 변환 검증 (`artifacts/preprocessor.joblib` 저장)
- `src/04_eda.py` : 2차시 — Train 데이터 기반 탐색 그래프 2개 생성 (`figures/`)
- `src/05_train_compare.py` : 3차시 — 기준선 2개 + 모델 5개 학습·비교 (`scoreboard.csv`, `figures/scoreboard_comparison.png`)
- `src/06_overfit_threshold_interpret.py` : 4차시 — 과적합 실험, 임계값 분석, 특성 중요도 해석 및 최종 후보 모델 저장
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
3. 1~4차시 재현 실행 순서
   ```bash
   .venv/bin/python src/01_inspect_raw.py
   .venv/bin/python src/02_split_data.py
   .venv/bin/python src/03_preprocess.py
   .venv/bin/python src/04_eda.py
   .venv/bin/python src/05_train_compare.py
   .venv/bin/python src/06_overfit_threshold_interpret.py
   ```

## 5~6차시 검증 재현과 최종 자료 생성

분할 CSV와 저장 모델이 있으면 원본 없이 아래부터 실행합니다. PDF에는 나눔바른고딕, AppleGothic, 맑은 고딕, Noto Sans CJK KR 중 하나가 필요합니다.

```bash
.venv/bin/python src/07_evaluate.py
.venv/bin/python src/08_drafts.py
```

- 기본 실행은 Valid 전용입니다. 저장된 지표 8개와 비교하고 별도 정렬·행별 계산으로 3개를 대조합니다. 결과는 `artifacts/valid_evaluation.json`, `figures/valid_confusion_matrix.png`입니다.
- `report.pdf`는 7쪽 보고서, `presentation.pdf`는 5장 발표 자료, `presentation.md`는 대본입니다. 08은 저장된 시험 집계와 그림을 사용합니다.
- 짝은 01~08을 순서대로 실행하고 Valid 상위 50개 48건, 500개 461건, 전체 66,335개 중 46,250건 정답인지 대조합니다. 05 순위표의 기본 모델과 06에서 선택한 잎 63개 모델은 다릅니다.
- **최종 판정 1회 완료.** 예상 46개, 실제 49개(98%), 상위 500개 442개(88.4%), 전체 46,018개 정답(69.37%). 시험을 반복하지 않습니다. `artifacts/test_started.lock`, `artifacts/test_evaluation.json`, `figures/test_confusion_matrix.png`를 유지합니다.
- 학생의 운영 제안과 회고는 보고서와 대본에 반영했습니다. 직접 검산과 짝의 재현 결과는 실제 확인 후 기록합니다.
