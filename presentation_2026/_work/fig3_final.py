"""3번 최종 그림: 정렬 기준 A·B·C를 배운 모델의 토큰 임베딩 PCA (위 seed 0, 아래 seed 1)"""
import numpy as np
from pathlib import Path
from style import *
from fig3 import pca
W = Path(__file__).parent; v = np.arange(1, 51)
CL = [BLUE, ORANGE, AQUA]
info = {'A': ('A  오름차순', '예: 2 7 12 30 49', '예상: 수직선', '결과: 휘었지만, 1→50 순서로 한 줄'),
        'B': ('B  3으로 나눈 나머지 → 크기', '예: 12 30 | 7 49 | 2', '예상: 나머지별 군집 3개', '결과: 떨어진 군집이 아니라, 이어진 세 구간'),
        'C': ('C  최솟값·최댓값 번갈아', '예: 2 49 7 30 12', '출력 순서는 A와 다르다', '결과: A처럼 1→50 순서로 한 줄')}
fig = plt.figure(figsize=(16, 9))
fig.text(.035, .925, '정렬을 배운 모델은 숫자를 기준에 맞는 순서로 한 줄로 늘어놓는다', fontsize=31, weight='bold')
fig.text(.035, .882, '점 하나가 숫자 하나의 임베딩(128차원을 PCA로 2차원에 비춤). 모델에게는 정답 수열만 보여 주었다.', fontsize=16, color=INK2)
for j, L in enumerate('ABC'):
    x0 = .035 + j * .318; t = info[L]
    fig.text(x0, .825, t[0], fontsize=22, weight='bold'); fig.text(x0, .792, t[1], fontsize=15, color=INK2)
    for i in (0, 1):
        p, e, r = pca(W / f'emb/sort{L}_s{i}.npz'); p = p[:, :2].copy()
        order = np.argsort((v % 3) * 100 + v) if L == 'B' else np.arange(50)
        if p[order[0], 0] > p[order[-1], 0]: p[:, 0] *= -1          # PCA 부호는 임의 → 방향만 통일
        if p[order[[0, -1]], 1].mean() < p[order[25], 1]: p[:, 1] *= -1
        ax = fig.add_axes([x0, .355, .296, .42] if i == 0 else [x0 + .15, .085, .146, .165])
        for s in ax.spines.values(): s.set_color(LINE)
        ax.set_xticks([]); ax.set_yticks([])
        ax.plot(*p[order].T, color='#3a4555', lw=1.6 if i == 0 else 1, zorder=1)
        col = [CL[q % 3] for q in v] if L == 'B' else SEQ((v - 1) / 49)
        ax.scatter(*p.T, c=col, s=250 if i == 0 else 26, edgecolors=PANEL, linewidths=1.2 if i == 0 else .4, zorder=2)
        if i == 0:
            for q in range(50): ax.text(*p[q], v[q], ha='center', va='center', fontsize=8.5, weight='bold', color='#06101c', zorder=3)
        ax.margins(.08); ax.set_aspect('equal', 'datalim')
        if i == 0:
            fig.text(x0, .315, t[2], fontsize=15, color=INK2); fig.text(x0, .277, t[3], fontsize=16.5, weight='bold')
            fig.text(x0, .222, f'처음 보는 문제 정답률', fontsize=13, color=INK2); fig.text(x0, .172, f'{r[-1, 6]*100:.1f}%', fontsize=28, weight='bold'); acc = r[-1, 6]
            var = globals().setdefault('var', []); var.append(e[:2].sum())
        else:
            fig.text(x0, .09, f'오른쪽: 다른 초기값(seed 1)\n정답률 {r[-1, 6]*100:.1f}%', fontsize=11.5, color=INK2, linespacing=1.4)
    if L == 'B':
        for k, n in enumerate(('나머지 0', '나머지 1', '나머지 2')):
            fig.text(x0 + .124 + k * .061, .792, '●', color=CL[k], fontsize=13); fig.text(x0 + .136 + k * .061, .793, n, fontsize=13, color=INK2)
    else: fig.text(x0 + .296, .793, '어두움 = 작은 수, 밝음 = 큰 수', fontsize=13, color=INK2, ha='right')
fig.text(.035, .022, '숫자 1~50, 수열 길이 5, 예제 2,048개, 2층 Transformer, 1만 step. 가는 선은 기준 순서대로(C는 크기순) 우리가 이은 것이다. 기준당 학습 2번이라 탐색적 결과다.\n두 축이 담은 분산은 위 그림 기준 ' + ', '.join(f'{L} {q*100:.0f}%' for L, q in zip('ABC', var)) + '. PCA 축의 부호는 방향이 같아 보이게 맞추었다.', linespacing=1.4, fontsize=12, color=INK2)
fig.savefig(W.parent / '3_정렬기준_임베딩.png', dpi=150)
