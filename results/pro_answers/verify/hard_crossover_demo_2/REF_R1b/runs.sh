export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ulimit -v 2500000
python toy.py mode=trained elr=isqrt seeds=5 > v_elr_isqrt.out 2>&1
python toy.py mode=trained winit=sp seeds=5 > v_winit_sp.out 2>&1
python toy.py mode=frozen winit=sp seeds=5 > v_winit_sp_frozen.out 2>&1
python toy.py mode=trained V=128 widths=128,256,512,1024,2048 seeds=5 > v_V128_trained.out 2>&1
python toy.py mode=frozen V=128 widths=128,256,512,1024,2048 seeds=5 > v_V128_frozen.out 2>&1
python toy.py mode=trained m=n/2 seeds=5 > v_m_half.out 2>&1
python toy.py mode=frozen m=n/2 seeds=5 > v_m_half_frozen.out 2>&1
python toy.py mode=trained hidden=1 seeds=5 > v_hidden.out 2>&1
python toy.py mode=frozen hidden=1 seeds=5 > v_hidden_frozen.out 2>&1
