#!/bin/bash
# 3번(정렬 세 기준) → 2번(원형 구조) 순서로 하나씩 학습
cd "$(dirname "$0")"; export PYTHONDONTWRITEBYTECODE=1; mkdir -p emb
for seed in 0 1; do
  python3 train_emb.py "A:asc"   2048 $seed 10000 emb/sortA_s$seed.npz
  python3 train_emb.py "AM:residue" 2048 $seed 10000 emb/sortB_s$seed.npz
  python3 train_emb.py "A:low"   2048 $seed 10000 emb/sortC_s$seed.npz
done
python3 train_emb.py w5_next 2048 0 50000 emb/ring_c2048_s0.npz
python3 train_emb.py w5_next 768  0 50000 emb/ring_c768_s0.npz
echo ALL_DONE
