#!/bin/bash
# Feature-learning check at N=2048 rows: init, after k = 1, 10, 100 steps of the tuned run (validation only), and the
# theory-only first-step proxy at the init prediction. Usage: run_feature.sh ARCH
cd "$(dirname "$0")"
a=$1
k=(--n-seq 64 --threads 2)
[ -f data/f_${a}_k0.npz ] || python lm_kernel.py $a "${k[@]}" --out data/f_${a}_k0.npz >> logs/feature.log 2>&1
for s in 1 10 100; do
  [ -f data/f_${a}_k$s.npz ] || python lm_kernel.py $a "${k[@]}" --state data/ckpt/${a}_k$s.pt --out data/f_${a}_k$s.npz >> logs/feature.log 2>&1
done
c=$(python -c "import analyze; print(analyze.kernel_predictions('data/f_${a}_k0.npz')[0]['oracle']['c'])")
echo "$a proxy lr $c" >> logs/feature.log
[ -f data/f_${a}_proxy.npz ] || python lm_kernel.py $a "${k[@]}" --proxy-lr $c --out data/f_${a}_proxy.npz >> logs/feature.log 2>&1
