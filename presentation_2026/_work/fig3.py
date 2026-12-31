"""3번 탐색: 세 기준 임베딩 PCA 후보를 seed별로 그려 본다"""
import sys
from pathlib import Path
import numpy as np
from style import *
W = Path(__file__).parent
def pca(f):
    z = np.load(f); w = z['emb'][-1].astype(np.float64); w -= w.mean(0)
    u, s, _ = np.linalg.svd(w, full_matrices=False); return u * s, s**2 / (s**2).sum(), z['rows']
if __name__ == '__main__':
    fig, ax = plt.subplots(2, 3, figsize=(18, 11))
    for j, L in enumerate('ABC'):
        for i in (0, 1):
            f = W / f'emb/sort{L}_s{i}.npz'
            if not f.exists(): continue
            p, e, r = pca(f); a = ax[i, j]; v = np.arange(1, 51)
            a.scatter(p[:, 0], p[:, 1], c=(v % 3 if L == 'B' else v), cmap='viridis', s=120); a.set_aspect('equal')
            for q in range(50): a.text(p[q, 0], p[q, 1], v[q], fontsize=8)
            gen = r[r[:, 6] >= .95]; fit = r[r[:, 3] >= .99]
            a.set_title(f'{L} s{i} ev {e[:3].round(2)} final {r[-1, [3, 5, 6]].round(3)} fit {fit[0, 0] if len(fit) else None} gen {gen[0, 0] if len(gen) else None}', fontsize=10)
            print(L, i, 'corr PC1/PC2 with value', *(round(abs(np.corrcoef(p[:, c], v)[0, 1]), 3) for c in range(3)))
    fig.savefig(sys.argv[1], dpi=60)
