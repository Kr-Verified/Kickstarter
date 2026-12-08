# 프로젝트 규칙
- 목표: 크라우드펀딩 오픈 전 설정 정보만으로 목표 금액 달성(successful) 여부를 예측한다. 1순위 지표: Precision@50
- data/test.csv 는 내가 '최종 판정'이라고 말하기 전까지 절대 읽지 않는다.
- 펀딩 결과 및 진행 중 미래 정보 열(backers, pledged, usd pledged, usd_pledged_real, state 등)은 입력 변수에서 반드시 제외한다.
- 전처리는 Pipeline 으로 묶고 기준값은 Train 에서만 구한다.
- random_state=42 로 고정한다.
- 모델 결과는 scoreboard.csv 에 한 줄씩 남긴다.
- 코드를 실행하기 전에 무엇을 할지 3줄로 먼저 설명한다.
- 주석과 설명은 한국어로, 고등학생이 이해할 수 있게 쓴다.
- 내가 요청하지 않은 모델이나 라이브러리를 추가하지 않는다.
