"""2번 HTML 만들기. 사용: python3 build_2.py <출력 html> <npz> [npz ...]"""
import sys, json
from pathlib import Path
import numpy as np
from anim import load
W = Path(__file__).parent; runs = []
TXT = {2048: dict(title='먼저 깨닫고, 원은 한참 뒤에 나타났다',
    m=['아직 규칙을 모른다.', '처음 보는 문제도 이미 다 맞힌다. 뚜렷한 원은 아직 없다.', '이미 맞히던 모델 안에서, 숫자들이 원으로 모인다.', '이 원은 계속 유지되지 않고 다시 흐려진다.'],
    foot='원이 생겨서 깨달은 것이 아니다. 예제가 많아 외우기와 깨닫기는 거의 동시에 일어났다. 학습 1번(seed 0)의 결과.'),
  768: dict(title='외운 뒤 한참 지나서야 깨달았다',
    m=['외운 문제만 맞힌다. 처음 보는 문제는 아직 틀린다.', '처음 보는 문제도 맞히게 되었다.', '', ''],
    foot='임베딩 변화는 깨달음과 비슷한 때 시작해 앞뒤를 가릴 수 없고, 뚜렷한 원(0.9 이상)은 끝까지 없었다. 학습 1번(seed 0)의 결과.')}
for f in sys.argv[2:]:
    d = load(f); s = d['step']
    # 화면은 로그 눈금이라 로그 간격으로 약 320장만 고른다
    ix = np.unique(np.concatenate([[0], [np.abs(s - v).argmin() for v in np.geomspace(5, s[-1], 420)], np.flatnonzero((s > 300) & (np.minimum(d['train'], d['test'] if d['N'] > 1000 else d['train']) < .95)), np.flatnonzero((s > 25000) & (d['test'] < .95)), [d['ring'].argmax()]]))
    g = lambda c, t: int(s[np.argmax(c >= t)]) if (c >= t).any() else None
    m = np.abs(d['P']).max()
    runs.append(dict(N=d['N'], k=d['k'], step=s[ix].tolist(), train=d['train'][ix].round(4).tolist(), test=d['test'][ix].round(4).tolist(),
                     ring=d['ring'][ix].round(4).tolist(), med=d['med'][ix].round(4).tolist(), ax=d['ax'], var=round(d['var'] * 100), peak=round(float(d['ring'].max()), 2), P=(d['P'][ix] / m).round(3).reshape(len(ix), -1).tolist(), max=1.0,
                     gen=g(d['test'], .95), r90=g(d['ring'], .9), **TXT[d['N']]))
    print(f, len(ix), 'gen', runs[-1]['gen'], 'r90', runs[-1]['r90'], 'k', d['k'])
h = (W / '2_grok.src.html').read_text().replace('/*BASE*/', (W / 'base.css').read_text()).replace('/*DATA*/', json.dumps(runs, separators=(',', ':')))
Path(sys.argv[1]).write_text(h); print(len(h) // 1024, 'KB')
