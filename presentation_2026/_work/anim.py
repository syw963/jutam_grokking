"""2번: grokking 순간 애니메이션. 사용: python3 anim.py <emb npz> <출력 이름> [--still]
오른쪽 PCA 축은 원이 가장 뚜렷한 시점의 임베딩으로 한 번만 정하고 모든 프레임에 같은 축을 쓴다(프레임마다 축이 돌지 않게).
아래 곡선: 매 시점 PCA를 새로 해서(나중 정보를 쓰지 않음) 잰, 1·2축 점들의 분산 중 주파수 하나로 설명되는 비율(완전한 원이면 1)."""
import sys, json, subprocess
from pathlib import Path
import numpy as np
from style import *
W = Path(__file__).parent
def ringof(P):
    F = (np.abs(np.fft.rfft(P, axis=0)) ** 2).sum(1)[1:]; F[:-1] *= 2; return F.max() / F.sum(), int(F.argmax()) + 1
def load(f):
    z = np.load(f); r = z['rows']; E = z['emb'].astype(np.float64); E -= E.mean(1, keepdims=True)
    S = [np.linalg.svd(e, full_matrices=False)[1:] for e in E]
    ring = np.array([ringof(e @ v[1][:2].T)[0] for e, v in zip(E, S)]); i = int(ring.argmax())
    P = E @ S[i][1][:2].T; k = ringof(P[i])[1]; var = (S[i][0][:2] ** 2).sum() / (S[i][0] ** 2).sum()
    med = np.array([np.median(ring[max(0, j - 4):j + 5]) for j in range(len(ring))])
    return dict(step=r[:, 0].astype(int), train=r[:, 3], test=r[:, 6], P=P, ring=ring, med=med, k=k, ax=int(r[i, 0]), var=var, N=int(z['N']))
if __name__ == '__main__':
    d = load(sys.argv[1]); s = d['step']; g = lambda c, t: s[np.argmax(c >= t)] if (c >= t).any() else None
    print('N', d['N'], 'k', d['k'], 't_fit', g(d['train'], .99), 't_gen', g(d['test'], .95), 'ring>=.5', g(d['ring'], .5), 'ring>=.9', g(d['ring'], .9), 'final', d['ring'][-1], 'ax', d['ax'], 'var', d['var'])
    for t in (0, 100, 150, 200, 300, 500, 1000, 2000, 5000, 10000, 15000, 20000, 30000, 40000, 50000):
        i = np.abs(s - t).argmin(); print(s[i], *(round(float(d[c][i]), 3) for c in ('train', 'test', 'ring', 'med')))
