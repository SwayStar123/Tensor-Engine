export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ulimit -v 2500000
while pgrep -f runs.sh >/dev/null; do sleep 5; done
python toy.py mode=trained T=512 seeds=5 > v_T512.out 2>&1
python toy.py mode=frozen T=512 seeds=5 > v_T512_frozen.out 2>&1
