"""발표자료 4번의 데이터. train_board.py 결과로 deck/js/grok-data.js를 쓴다. 사용: python3 build_board.py <npz>
정답률은 한 문제의 다섯 칸을 모두 맞힌 비율. 채점판은 test 파일의 앞 240문제(고르지 않음)."""
import json, sys
from pathlib import Path
import numpy as np
z = np.load(sys.argv[1]); r = z['rows']; s = r[:, 0].astype(int); ok = z['ok'][:, :240].all(2)
fit, gen = int(s[np.argmax(r[:, 3] >= .99)]), int(s[np.argmax(r[:, 6] >= .95)])
assert (r[:, 6] >= .95).any()
U, idx = [], []
for o in ok:
    h = ''.join(f'{int("".join(map(str, o[i:i + 4].astype(int))), 2):x}' for i in range(0, 240, 4))
    if not U or U[-1] != h: U.append(h)
    idx.append(len(U) - 1)
D = dict(N=int(z['N']), step=s.tolist(), train=r[:, 3].round(4).tolist(), test=r[:, 6].round(4).tolist(), fit=fit, gen=gen, idx=idx, ok=U)
out = Path(__file__).parent.parent / 'deck/js/grok-data.js'
out.write_text(f'// 예제 {D["N"]}개 학습 기록 (_work/build_board.py가 만든 값)\nwindow.GROK_DATA=' + json.dumps(D, separators=(',', ':')) + ';\n')
print('fit', fit, 'gen', gen, 'points', len(s), 'bytes', out.stat().st_size, 'board end', ok[-1].mean(), 'test end', r[-1, 6])
for t in range(gen - 2600, gen + 800, 300): i = np.abs(s - t).argmin(); print(s[i], r[i, 6].round(3), ok[i].mean().round(3))
