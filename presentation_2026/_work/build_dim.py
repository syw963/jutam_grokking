"""발표자료 6·8번의 데이터. dim_scan.py → dim_runs.py가 만든 학습 목록으로 deck/js/dim-data.js를 쓴다. 사용: python3 build_dim.py <R.json>
출력 일부를 가리고 학습한 E15의 120번은 화면의 7가지 변인에 없는 조건이라 뺀다."""
import json, sys, collections
from pathlib import Path
R = [r for r in json.load(open(sys.argv[1])) if not r['mask']]; W = Path(__file__).parent
EDGE = [250, 400, 520, 600, 700, 770, 900, 1100, 1700, 2600]
ns = sorted({r['n'] for r in R}); ws = sorted({r['wd'] for r in R}); ms = [('m0', 128), ('m0', 256), ('gpt', 128)]
def fam(q):  # 규칙 37가지를 층 10개로 묶는다. 0층은 기본 규칙(이웃 덧셈)만
    if q == 'w5_next': return 0
    if q == 'w5_next_mul': return 1
    if q == 'w5_next_n3': return 2
    if q.endswith('_n3'): return 3
    for i, k in enumerate(['p_', 'comp', 'w1', 'w2', ('w5', 'w6')]):
        if q.startswith(k): return 4 + i
    return 9
ax = lambda r: (r['seed'], sum(r['N'] >= e for e in EDGE), fam(r['rule']), ns.index(r['n']), ws.index(r['wd']), ms.index((r['model'], r['d'])), r['noise'])
base = (0, 5, 0, ns.index(50), ws.index(1.0), 0, 0)
lev = lambda a: max([k + 1 for k in range(7) if a[k] != base[k]], default=0)
C = collections.defaultdict(list)
for r in R: C[ax(r)].append(r['gen'])
cells = [[*a, len(g), round(sum(g) / len(g), 2), lev(a)] for a, g in C.items()]
L = collections.Counter(max(2, lev(ax(r))) for r in R); cnt = [1, 10]; s = 0
for k in range(2, 8): s += L[k]; cnt.append(s)
src = [('w5_next', 23, 'E24', 276, 211), ('w5_next', 31, 'E13', 496, 329), ('w5_next', 50, 'E12', 1275, 623), ('w5_next', 61, 'E21', 1891, 880), ('w5_next', 71, 'E13', 2556, 1180),
       ('w5_next', 101, 'E24', 5151, 2063), ('w5_next_n3', 31, 'E13', 961, 533), ('w5_next_n3', 41, 'E21', 1681, 827), ('*', 50, 'E07', 2500, 993)]
law = []
for i, (q, n, e, *_ ) in enumerate(src):
    v = [r for r in R if r['e'] == e and r['n'] == n and (q == '*' or r['rule'] == q) and r['wd'] == 1 and not (e == 'E12' and r['N'] == 768)]
    print(q, n, e, len(v)); law += [[*ax(r), i, r['gen']] for r in v]
assert cnt[-1] == len(R)
NAME = ['시작값', '예제 수', '규칙', '숫자 범위', '규제 세기', '모델', '오답']; KEY = [lambda r: r['seed'], lambda r: r['N'], lambda r: r['rule'], lambda r: r['n'], lambda r: r['wd'], lambda r: (r['model'], r['d']), lambda r: r['noise']]
# 단계마다 그때까지 나온 학습에서 센 가짓수
chips = [[nm, [len({f(r) for r in R if lev(ax(r)) <= k}) for k in range(8)]] for nm, f in zip(NAME, KEY)]
D = dict(base=base, size=[10, len(EDGE) + 1, 10, len(ns), len(ws), 3, 2], cells=cells, blocks=sorted({a[3:] for a in C}), count=cnt, chips=chips, law=law, points=[x[3:] for x in src])
print('count', cnt, 'cells', len(cells), 'law', len(law))
print(chips)
(W.parent / 'deck/js/dim-data.js').write_text(f'// 실제 학습 기록 {len(R):,}번 (_work/build_dim.py가 만든 값)\nwindow.DIM_DATA=' + json.dumps(D, separators=(',', ':'), ensure_ascii=False) + ';\n')
