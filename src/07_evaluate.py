"""기본은 Valid 재현. 최종 판정은 승인 문구와 최초 실행이 모두 필요합니다."""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from metrics import evaluate_predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--confirm', choices=['최종 판정'])
    final = bool(parser.parse_args().confirm)
    split = 'test' if final else 'valid'
    out = Path('artifacts') / f'{split}_evaluation.json'
    model = joblib.load('artifacts/final_model.joblib')
    meta = json.loads(Path('artifacts/final_model_meta.json').read_text())
    if final:
        # 읽기 전 잠금을 만들어 동시 실행이나 중단 후 재실행도 막습니다.
        if out.exists():
            raise SystemExit('이미 최종 판정 결과가 있습니다.')
        Path('artifacts/test_started.lock').touch(exist_ok=False)
    data = pd.read_csv(f'data/{split}.csv')
    y = data.pop('target')
    prob = model.predict_proba(data)[:, 1]
    pred = (prob >= 0.5).astype(int)
    scores = evaluate_predictions(y, prob, pred)
    matrix = confusion_matrix(y, pred, labels=[0, 1])

    # numpy 정렬 대신 pandas로 동점 시 앞 행부터 뽑고, 행별 정답도 직접 셉니다.
    ranked = y.iloc[pd.Series(prob).nlargest(500, keep='first').index]
    hits = [int(ranked.iloc[:k].sum()) for k in (50, 500)]
    correct = sum(int(a == b) for a, b in zip(y, pred))
    checks = {'precision_at_50': hits[0]/50, 'precision_at_500': hits[1]/500,
              'accuracy': correct/len(y)}
    if any(round(v, 4) != scores[k] for k, v in checks.items()):
        raise ValueError('독립 검산 불일치')
    if not final and scores != meta['valid_metrics']:
        raise ValueError(f'저장된 Valid 점수와 다릅니다: {scores}')
    result = dict(split=split, scores=scores, matrix=matrix.tolist(), hits=hits,
                  correct=correct, rows=len(y))
    text = json.dumps(result, indent=2)
    out.write_text(text + '\n')
    print(text)
    display = ConfusionMatrixDisplay(matrix, display_labels=['Failed', 'Successful'])
    display.plot(cmap='BuGn', colorbar=False, values_format='d')
    display.ax_.set_title(f'{split.title()} | LightGBM | threshold = 0.50')
    plt.savefig(f'figures/{split}_confusion_matrix.png', dpi=160, bbox_inches='tight')


if __name__ == '__main__':
    main()
