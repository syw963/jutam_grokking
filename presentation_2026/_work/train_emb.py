"""발표 그림용 학습. 촘촘한 간격으로 토큰 임베딩과 지표를, 띄엄띄엄 전체 모델(ckpt/)을 저장한다. 설정은 연구와 같다
(m0, lr 3e-4, wd 1, warmup 100, betas .9/.98, full batch, fp32).
사용: python3 train_emb.py <규칙> <N> <seed> <step 수> <출력.npz>"""
import sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.data import load_split, compute_targets, make_split, save_split
from src.rules import Rule
from src.model import build_model
spec, N, seed, steps, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
dev = 'mps'
dd = Path(__file__).parent / f'data/c{N}'
if not dd.exists(): save_split(make_split(50, 5, N, None, 20000, 1, 0), dd)
sp, rule = load_split(dd), Rule(spec, 50)
T = lambda a: torch.tensor(a.astype(np.int64) - 1, device=dev)
X, Y = T(sp['train']), T(compute_targets(rule, sp['train']))
Xt, Yt = T(sp['test'][:4096]), T(compute_targets(rule, sp['test'][:4096]))
torch.manual_seed(seed)
model = build_model('m0', 50, 5).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(.9, .98), weight_decay=1.0)
snap = lambda s: s % 5 == 0 if s <= 300 else s % 25 == 0 if s <= 3000 else s % 100 == 0
rows, embs, t0 = [], [], time.time()
ck = Path(__file__).parent / 'ckpt' / Path(out).stem; ck.mkdir(parents=True, exist_ok=True)
full = lambda s: s % 50 == 0 if s <= 500 else s % 1000 == 0
@torch.no_grad()
def ev(s):
    a, b = model.logits(X), model.logits(Xt)
    f = lambda l, y: [F.cross_entropy(l.reshape(-1, 50), y.reshape(-1)), (l.argmax(-1) == y).float().mean(), (l.argmax(-1) == y).all(1).float().mean()]
    rows.append([s] + torch.stack(f(a, Y) + f(b, Yt)).tolist())
    embs.append(model.tok_emb.weight.detach().cpu().numpy().copy())
def save():
    np.savez(out, rows=np.array(rows), cols=['step', 'train_loss', 'train_tok', 'train_exact', 'test_loss', 'test_tok', 'test_exact'],
             emb=np.array(embs), head=model.head.weight.detach().cpu().numpy(), spec=spec, N=N, seed=seed)
ev(0)
for s in range(1, steps + 1):
    for g in opt.param_groups: g['lr'] = 3e-4 * min(1.0, s / 100)
    loss = F.cross_entropy(model.logits(X).reshape(-1, 50), Y.reshape(-1))
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    if snap(s): ev(s)
    if full(s): torch.save({'model': {k: v.cpu() for k, v in model.state_dict().items()}, 'step': s, 'spec': spec, 'N': N, 'seed': seed}, ck / f'ckpt_{s:08d}.pt')
    if s % 1000 == 0:
        print(spec, N, seed, s, [round(v, 4) for v in rows[-1][1:]], f'{time.time()-t0:.0f}s', flush=True)
    if s % 5000 == 0: save()
save()
