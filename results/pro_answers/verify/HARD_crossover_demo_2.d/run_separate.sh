# The runs behind out/separate.out.
export OMP_NUM_THREADS=1
for d in 0 0.25 -0.25; do python separate.py 128 $d 128,256,512,1024,2048,4096 6; done > out/separate.out
for d in 0 0.25 0.5 -0.25; do python separate.py 2048 $d 64,128,256,512 6; done >> out/separate.out
