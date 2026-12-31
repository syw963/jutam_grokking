"""4번 정적 그림: 2층 attention을 끄기 전·후"""
import json
from pathlib import Path
from style import *
W = Path(__file__).parent; d = json.load(open(W / 'ablate_e39.json'))['wd3']
fig = plt.figure(figsize=(16, 9))
fig.text(.04, .925, '외운 오답이 지나는 길을 끄면, 오답만 사라지고 규칙은 남는다', fontsize=31, weight='bold')
fig.text(.04, .877, '오답을 섞은 205자리에서 모델이 낸 답. 숫자는 모델의 실제 출력이다.', fontsize=17, color=INK2)
for k, (key, t) in enumerate((('before', '2층 attention 켬'), ('after', '2층 attention 끔'))):
    r = d[key]; x0 = .04 + k * .475
    fig.text(x0, .815, t, fontsize=22, weight='bold')
    ax = fig.add_axes([x0, .34, .445, .455]); ax.set_xlim(-.6, 20.6); ax.set_ylim(9.6, -.6); ax.axis('off')
    for i, (c, p) in enumerate(zip(d['cells'], r['pred'])):
        ok = p == c['true']
        ax.scatter(i % 21, i // 21, s=520 if ok else 430, marker='o' if ok else 's', color=BLUE if ok else ORANGE, linewidths=0)
        ax.text(i % 21, i // 21 + .03, p, ha='center', va='center', fontsize=11, weight='bold', color='#0a0d12')
    for j, (lab, v, col) in enumerate((('외운 오답을 낸 비율', r['mem'], ORANGE), ('원래 정답을 낸 비율', r['fixed'], BLUE), ('처음 보는 문제 정답률', r['test_exact'], AQUA))):
        xx = x0 + j * .15; s = f'{v*100:.0f}%' if v in (0, 1) else f'{v*100:.1f}%'
        fig.text(xx, .285, lab, fontsize=15, color=INK2); fig.text(xx, .19, s, fontsize=43, weight='bold')
        b = fig.add_axes([xx, .155, .13, .016]); b.set_xlim(0, 1); b.set_ylim(0, 1); b.axis('off')
        b.barh(.5, 1, 1, color='#1d2430'); b.barh(.5, v, 1, color=col)
fig.text(.04, .104, '■', color=ORANGE, fontsize=16); fig.text(.057, .105, '외운 오답', fontsize=15, color=INK2)
fig.text(.13, .104, '●', color=BLUE, fontsize=16); fig.text(.147, .105, '원래 정답', fontsize=15, color=INK2)
fig.text(.04, .026, 'E39 체크포인트 한 개(이웃 덧셈, n = 50, 예제 2,048개, 흩어진 오답 10%, weight decay 3, seed 0). 끄기 = 출력을 train 평균으로 바꿈.\n처음 보는 문제 20,000개 중 틀린 문제: 켬 35개 → 끔 0개. 같은 칸에 일관되게 넣은 오답은 이 방법으로 깨끗이 지워지지 않는다.', fontsize=12.5, color=INK2, linespacing=1.35)
fig.savefig(W.parent / '4_오답경로_전후.png', dpi=150)
