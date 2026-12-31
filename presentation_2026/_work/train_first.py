"""발표 '직접 만든 모델' 장면용. train_board.py와 같은 설정(예제 768개, seed 0)으로 처음 300 step을 학습하며
학습 예제 하나에 대한 모델의 답, 오차, attention을 매 step 기록해 deck/js/model-data.js로 쓴다.
사용: python3 train_first.py"""
import sys, json
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.data import load_split, compute_targets
from src.rules import Rule
from src.model import build_model
N, STEPS = 768, 300
b = np.load(Path(__file__).parent / 'emb/board_c768_s0.npz'); spec = str(b['spec'])
sp = load_split(Path(__file__).parent / 'data/c768'); rule = Rule(spec, 50)
T = lambda a: torch.tensor(a.astype(np.int64) - 1, device='mps')
X, Y = T(sp['train']), T(compute_targets(rule, sp['train']))
torch.manual_seed(0)
model = build_model('m0', 50, 5).to('mps'); params = sum(p.numel() for p in model.parameters())
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(.9, .98), weight_decay=1.0)
pred, loss_, acc, att = [], [], [], []
@torch.no_grad()
def rec():
    l = model.logits(X); loss_.append(F.cross_entropy(l.reshape(-1, 50), Y.reshape(-1)).item())
    p = l.argmax(-1); pred.append((p[:40] + 1).cpu().numpy()); acc.append((p == Y).all(1).float().mean().item())
    model.hidden(X[:40], record_attn=True); att.append(np.stack([k.attn.last_attn.mean(1).cpu().numpy() for k in model.blocks], 1))
rec()
for s in range(1, STEPS + 1):
    for g in opt.param_groups: g['lr'] = 3e-4 * min(1.0, s / 100)
    loss = F.cross_entropy(model.logits(X).reshape(-1, 50), Y.reshape(-1))
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); rec()
pred, att = np.array(pred), np.array(att)            # [step, 예제, 5], [step, 예제, 층, 10, 10]
E = int(sys.argv[1]) if len(sys.argv) > 1 else 0
y = (Y[:40] + 1).cpu().numpy(); x = sp['train'][:40]
print(spec, 'params', params, 'acc', [(s, round(acc[s], 3)) for s in range(0, 301, 30)], 'loss', [round(loss_[s], 3) for s in range(0, 301, 30)])
for i in range(8): print(i, x[i], y[i], 'step0', pred[0, i], '다 맞은 step', next((s for s in range(301) if (pred[s:, i] == y[i]).all()), None))
r = b['rows']; print('board', [(int(a[0]), round(a[3], 3), round(a[1], 3)) for a in r if a[0] % 30 == 0 and a[0] <= 300])
D = dict(params=params, x=x[E].tolist(), y=y[E].tolist(), pred=pred[:, E].tolist(), loss=[round(v, 3) for v in loss_], acc=[round(v, 4) for v in acc],
         att=(att[::5, E] * 100).round().astype(int).tolist())   # 5 step마다
(ROOT / 'presentation_2026/deck/js/model-data.js').write_text('// 실제 학습 기록: 예제 768개, 처음 300 step (_work/train_first.py가 만든 값)\nwindow.MODEL_DATA=' + json.dumps(D, separators=(',', ':')) + '\n')
