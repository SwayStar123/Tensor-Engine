# The collapse runs behind out/collapse_*.json (REF_TOKENS set; one thread each).
export OMP_NUM_THREADS=1
run() { [ -s out/collapse_w$1_lr$2_s$3${5:+_$5}.json ] && [ "$(wc -c < out/collapse_w$1_lr$2_s$3${5:+_$5}.json)" -gt 500 ] || python collapse.py $1 $2 $3 8 128 $4 $5 2>/dev/null | tail -1 > out/collapse_w$1_lr$2_s$3${5:+_$5}.json; }
for s in 1 2 3; do run 128 -8 $s 12; done
for s in 1 2 3; do run 64 -8 $s 12; run 256 -8 $s 12; done
for s in 1 2 3; do run 128 -7 $s 10; run 128 -9 $s 16; run 128 -10 $s 22; done
run 128 -8 1 20 uniform
