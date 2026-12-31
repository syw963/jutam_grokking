"""E39 체크포인트(scatter, N 2,048, seed 0, 5만 step)에서 2층 attention을 train 평균으로 바꾸기 전·후를 다시 계산.
사용: python3 ablate_e39.py <E39_ckpt_subset.tgz를 푼 폴더> <출력 json>"""
import sys, json, glob
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.data import load_split, compute_targets
from src.rules import Rule
from src.model import build_model
from src.noise import make_noise
from analyze_noise_internal import forward, component_means
torch.set_grad_enabled(False)
sp = load_split(Path(__file__).parent / 'data/c2048'); rule = Rule('w5_next', 50)
xtr, xte = sp['train'], sp['test']
ytr, yte = (compute_targets(rule, a).astype(np.int64) - 1 for a in (xtr, xte))
T = lambda a: torch.tensor(np.asarray(a, dtype=np.int64))
out = {}
for wd in (1, 3):
    f = f'{sys.argv[1]}/runs_e39_c2048_scatter/w5_next_m0_c2048_wd{wd}_s0/ckpt_00050000.pt'
    d = torch.load(f, map_location='cpu', weights_only=False); c = d['config']
    nz = make_noise(rule, xtr, ytr, c['noise_frac'], c['noise_mode'], c['noise_seed'])
    r, p = nz['mask'].nonzero()
    m = build_model('m0', 50, 5).eval(); m.load_state_dict(d['model'])
    mu = component_means(m, T(xtr - 1)); res = {}
    for name, kw in (('before', {}), ('after', dict(ablate={'attn1'}, means=mu))):
        a = forward(m, T(xtr - 1), **kw).argmax(-1).numpy()
        b = torch.cat([forward(m, t, **kw).argmax(-1) for t in T(xte - 1).split(4096)]).numpy()
        res[name] = dict(mem=float((a[r, p] == nz['y_noisy'][r, p]).mean()), fixed=float((a[r, p] == ytr[r, p]).mean()),
                         train_clean_tok=float((a == ytr)[~nz['mask']].mean()),
                         test_exact=float((b == yte).all(1).mean()), test_tok=float((b == yte).mean()),
                         test_wrong_rows=int((~(b == yte).all(1)).sum()), pred=(a[r, p] + 1).tolist())
    res['cells'] = [dict(x=xtr[i].tolist(), pos=int(j), true=int(ytr[i, j]) + 1, wrong=int(nz['y_noisy'][i, j]) + 1) for i, j in zip(r, p)]
    out[f'wd{wd}'] = res
    print(wd, len(r), len(xte), {k: {a: b for a, b in v.items() if a != 'pred'} for k, v in res.items() if k != 'cells'})
json.dump(out, open(sys.argv[2], 'w'))
