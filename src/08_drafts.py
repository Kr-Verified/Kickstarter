"""저장된 최종 판정 결과와 기존 그림으로 보고서와 발표 자료를 만든다."""
from textwrap import fill
import json
from pathlib import Path
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import font_manager

fonts = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams['font.family'] = next(f for f in ['NanumBarunGothic', 'AppleGothic', 'Malgun Gothic', 'Noto Sans CJK KR'] if f in fonts)
plt.rcParams['pdf.fonttype'] = 42
result = json.loads(Path('artifacts/test_evaluation.json').read_text())
(tn, fp), (fn, tp) = result['matrix']
a, b = result['hits']
n, correct = result['rows'], result['correct']

# 검증 순위와 섞지 않고 최종 판정 한 줄만 별도로 유지한다.
board = pd.read_csv('scoreboard.csv')
board = board[board['type'] != 'final_test']
final = {'model': 'LightGBM_leaves63', 'type': 'final_test'}
final.update({f'test_{key}': value for key, value in result['scores'].items()})
pd.concat([board, pd.DataFrame([final])], ignore_index=True).to_csv('scoreboard.csv', index=False)

# 제목, 발표 핵심 문장, 그림, 보고서 설명
pages = [
    ('배너 50자리를 어떻게 채울까?', f'최종 시험에서 추천한 50개 중 {a}개가 목표액을 달성했다. 예상보다 {a-46}개 많았다.', None,
     '결정자와 비용\n플랫폼 담당자는 매주 신규 프로젝트 50개를 메인에 노출할 수 있다.\n실패할 사업을 고르면 자리를 낭비하고, 성공할 사업을 놓치면 수익 기회를 잃는다.\n\n평가 기준\n성공 확률이 높은 순서로 50개를 뽑아 실제 성공한 비율을 구한다.\n한 자리만 달라져도 2%p가 바뀌므로 상위 500개 성적도 비교한다.\n\n자료와 분할\nKaggle의 Kickstarter Projects (ks-projects-201801.csv) 378,661건 중\n성공과 실패가 확정된 331,675건만 사용했다. 취소나 진행 중인 사례는 제외했다.\n성공 비율을 유지하며 난수 42로 학습 199,005건, 검증과 시험 각 66,335건으로 나눴다.\n\n적용 범위\n서로 다른 시기의 프로젝트를 섞은 시험 집합에서 한 번 선별한 결과다.\n실제 주간 추천 성적이나 배너 노출로 인한 성공률 상승을 측정한 것은 아니다.'),
    ('목표 금액과 기간은 어떻게 달랐나?', '성공한 쪽의 목표액 중앙값은 약 3,869달러, 실패한 쪽은 7,500달러였다.', 'eda_02_goal_duration_vs_success',
     '학습 자료에서 46~60일 그룹의 성공률은 27.23%로 31~45일 그룹의 46.43%보다 낮았다.\n기간을 줄이면 성공한다는 인과관계는 이 비교만으로 알 수 없다.'),
    ('사람 규칙과 모델 비교', '사람 규칙은 26개, 첫 비교의 LightGBM과 랜덤 포레스트는 49개를 맞혔다.', 'scoreboard_comparison',
     '목표액 5천 달러 이하, 기간 45일 이하, 평균 이상 성공률 분야라는 세 조건으로\n충족 비율을 구했다. 동점이면 입력 순서를 유지했다. 전부 실패로 분류하는 기준선은\n점수가 모두 같아 첫 50개 중 성공한 16개가 그대로 성적이 됐다.\n\n검증 상위 50개 중 성공 수\n로지스틱 회귀 46개   /   결정나무 48개   /   XGBoost 48개\n랜덤 포레스트 49개   /   LightGBM 49개\n\n동점인 두 모델을 500개로 비교하면 각각 440개와 459개였다.\n이후 LightGBM의 복잡도를 바꿔 별도로 후보를 선정했다.'),
    ('학습 점수가 높을수록 좋을까?', '잎을 63개에서 511개로 늘리자 학습 점수는 올랐지만 검증 점수는 떨어졌다.', 'overfitting_curve',
     '성공 후보를 앞에 놓는 능력을 평균 정밀도(AP, 코드의 PR-AUC)로 비교했다.\n잎 63개에서 학습 0.7169, 검증 0.6655였고 511개에서는 0.9185와 0.6545였다.\n학습 자료에만 잘 맞는 과적합의 징후다.\n\n선택의 대가\n잎 16개는 상위 50개 전부, 63개는 48개를 맞혔다. 기존 후보는 63개다.\n상위 500개에서 457개 대신 461개를 맞히고 검증 AP가 가장 높았기 때문이다.\n주 지표의 최고 모델은 아니며 작은 차이가 다른 표본에서도 유지된다는 보장은 없다.\n\n모델이 자주 활용한 정보\n분할 이득 기준 목표액 27.85%, 세부 분야 22.00%, 기간 15.68% 순이었다.\n이 값은 성공 확률의 증가 폭이 아니다.'),
    ('최종 판정   /   추천과 전체 분류', f'상위 50개 성공률 {a/50:.0%}   |   상위 500개 성공률 {b/500:.1%}   |   전체 정확도 {correct/n:.2%}', 'test_confusion_matrix',
     f'시험 자료 {n:,}건을 한 번 평가했다. 행은 실제 결과, 열은 예측이다.\n확률 0.50을 기준으로 실패를 성공으로 분류한 건수는 {fp:,}개, 놓친 성공은 {fn:,}개다.\n검증 단계에서 기준을 0.50에서 0.35로 낮추면 재현율은 55.38%에서 78.98%로\n오르고 정밀도는 64.60%에서 56.00%로 내렸다. 배너는 기준값 대신 순위로 뽑았다.\n\n사전 예상과 비교\n약간의 과적합을 예상해 46개로 추정했지만 실제로는 {a}개가 성공했다.\n검증보다 상위 50개에서 1개 늘고 500개에서는 19개 줄었다. 상위 50개의 결과만으로\n과적합 여부나 원인을 단정할 수 없다. 시험 평균 정밀도는 0.6569, F1은 0.5926이다.'),
]


def draw(pdf, number, page, slide):
    title, lead, image, body = page
    fig = plt.figure(figsize=(13.33, 7.5) if slide else (8.27, 11.69))
    def text(y, value, size, color='#163044'):
        fig.text(.07, y, value, fontsize=size, color=color, va='top', linespacing=1.65)
    text(.956, f'KICKSTARTER   /   LightGBM     +     최종 판정                                          {number:02}', 11, '#007769')
    text(.88, title, 32 if slide else 21)
    text(.78 if slide else .816, lead, 18 if slide else 12, '#007769')
    if image:
        ax = fig.add_axes([.065, .07 if slide else .405, .87, .62 if slide else .35])
        ax.imshow(plt.imread(f'figures/{image}.png'))
        ax.axis('off')
    if not slide:
        text(.38 if image else .74, body, 10.7)
        if image == 'test_confusion_matrix':
            text(.109, '운영 제안  |  AI가 후보를 추리고 사람이 최종 검토한다.', 12, '#007769')
            text(.079, '추천한 50개 중 1개는 목표액을 채우지 못했다. 오탐이 남아 있는 만큼\n추천 목록을 그대로 게시하지 않고 담당자가 한 번 더 확인한 뒤 배너에 올리겠다.', 10.7)
        elif image == 'eda_02_goal_duration_vs_success':
            text(.275, '회고  |  예상과 달랐던 두 가지', 12, '#007769')
            text(.23, '춤 분야의 성공률이 66.79%로 가장 높다는 점이 뜻밖이었다. 영화·영상도\n41.70%로 전체 평균인 40.39%를 넘었다.\n\n오픈 전 정보만으로도 AI가 성공할 프로젝트를 이렇게 잘 골라낼 줄은 몰랐다.\n50개 중 46개가 성공할 것으로 예상했는데 실제로는 49개가 성공했다.', 10.7)
        elif title.startswith('부록'):
            draw_ai_log_table(fig)
    elif not image:
        text(.56, '50자리 중 실제 성공한 수  /  50', 33)
        text(.35, f'시험 후보 {n:,}개     |     예상 46개 성공     |     실제 {a}개 성공', 18)
    elif image == 'test_confusion_matrix':
        text(.068, '추천 50개 중 1개는 목표 미달  |  AI가 후보를 추리고 사람이 최종 검토한다.', 16, '#007769')
    pdf.savefig(fig)
    plt.close(fig)


def draw_ai_log_table(fig) -> None:
    """ai_log.md 표를 보고서 부록 하단에 표 형태로 그린다."""
    rows = [
        [c.strip() for c in line.strip('|').split('|')]
        for line in Path('ai_log.md').read_text().splitlines()
        if line.startswith('| ') and not line.startswith('| ---')
    ]
    if len(rows) < 2:
        return
    col_widths = [0.095, 0.145, 0.275, 0.305, 0.18]
    wrap_widths = [7, 10, 21, 23, 13]
    wrapped = [
        [fill(cell, width=w) for cell, w in zip(row, wrap_widths)]
        for row in rows
    ]
    line_counts = [max(cell.count('\n') + 1 for cell in row) for row in wrapped]
    weights = [1.8 if i == 0 else lc + 0.9 for i, lc in enumerate(line_counts)]
    total_w = sum(weights)

    fig.text(.07, .505, 'AI 활용 기록', fontsize=11.5, color='#007769', va='top')
    ax = fig.add_axes([.07, .055, .86, .425])
    ax.axis('off')
    table = ax.table(
        cellText=wrapped[1:],
        colLabels=wrapped[0],
        colWidths=col_widths,
        loc='upper center',
        cellLoc='left',
        bbox=[0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.4)
    for (r, c), cell in table.get_celld().items():
        cell.set_height(weights[r] / total_w)
        cell.set_edgecolor('#cfd8dc')
        cell.set_linewidth(0.7)
        cell.PAD = 0.04
        if r == 0:
            cell.set_facecolor('#e8f3f1')
            cell.set_text_props(weight='bold', color='#163044', ha='left', va='center')
        else:
            cell.set_facecolor('#ffffff' if r % 2 == 1 else '#f8fafb')
            cell.set_text_props(color='#163044', ha='left', va='center')


with PdfPages('presentation.pdf') as deck:
    for i, page in enumerate(pages, 1):
        draw(deck, i, page, True)

pages.insert(1, ('분야별 출발점은 다르다', '학습 자료에서 Dance는 66.79%, Journalism은 23.05%가 성공했다.', 'eda_01_category_success_rate',
    '전체 성공률 40.39%를 넘는 분야를 사람 규칙의 조건으로 사용했다.\n분야별 차이는 프로젝트 구성의 차이도 반영하므로 개별 결과를 확정할 수는 없다.\n\n결과 정보 차단\n후원자 수, 실제 모금액, 종료 상태와 식별자를 제외했다. 제목 길이와 단어 수,\n출시 시점, 마감일까지의 기간 등을 만들었다. 달러 환산 목표액은 실제 적용 전에\n환율 기준일이 출시 시점보다 늦지 않은지 확인해야 한다.\n\n전처리\n학습 자료에서만 중앙값, 하위와 상위 0.5% 경계, 표준화 기준을 구했다.\n범주 결측은 UNKNOWN으로 바꾸고 원핫 인코딩해 총 213개 입력을 만들었다.'))
pages.append(('부록   /   수치 검산과 AI 활용', '별도 계산은 코드로 진행했다. 학생의 직접 검산과 짝의 재현 확인은 아직 남아 있다.', None,
    f'최종 판정 검산\n상위 50개 성공률       {a} / 50 = {a/50:.2%}\n상위 500개 성공률     {b} / 500 = {b/500:.2%}\n전체 정확도              ({tn:,} + {tp:,}) / {n:,} = {correct/n:.2%}\n\n기본 정렬과 별도로 pandas에서 큰 점수 순으로 행을 골라 정답을 합했다.\n정확도는 각 행의 예측과 정답을 직접 비교해 맞은 수를 세었다.'))
with PdfPages('report.pdf') as report:
    for i, page in enumerate(pages, 1):
        draw(report, i, page, False)
