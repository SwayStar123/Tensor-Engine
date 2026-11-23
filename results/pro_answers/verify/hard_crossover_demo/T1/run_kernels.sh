export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 0 1 2 3 4 5; do python3 init_kernels.py 0 1,2,4 $seed k_s0_uniform_seed$seed.json 256 1024 50304 uniform; done
for seed in 0 1 2; do python3 init_kernels.py 1.0 1,2,4 $seed k_s1_unigram_seed$seed.json 256 1024 50304 unigram; done
for seed in 0 1 2; do python3 init_kernels.py 1.0 1,2,4 $seed k_s1_uniformtg_seed$seed.json 256 1024 50304 uniform; done
