# The runs behind out/fans_w256_demo_s*.json (REF_TOKENS set; from the repository root; about 5-10 GB each, one at a time).
export TRACE_CHECK=0 OMP_NUM_THREADS=2
for s in 1 2 3; do python results/pro_answers/verify/HARD_crossover_demo_2.d/fans.py 256 256 1024 $s 2 2>/dev/null | tail -1 > results/pro_answers/verify/HARD_crossover_demo_2.d/out/fans_w256_demo_s$s.json; done
