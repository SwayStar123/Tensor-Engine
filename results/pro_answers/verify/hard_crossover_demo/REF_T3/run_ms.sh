export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for n in 32 64 128 256 512 1024; do python3 multistep.py 16 $n zipf -0.5 6.5 0.3333333 3; done
python3 multistep.py 4096 32 zipf -1.5 3.5 0.3333333 3
python3 multistep.py 4096 64 zipf -0.5 4.5 0.3333333 3
python3 multistep.py 4096 128 zipf 0.5 5.5 0.3333333 3
python3 multistep.py 4096 256 zipf 1.5 6.5 0.3333333 3
python3 multistep.py 4096 512 zipf 2.0 7.5 0.3333333 3
python3 multistep.py 4096 1024 zipf 2.5 7.5 0.3333333 3
