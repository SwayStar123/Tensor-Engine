export OMP_NUM_THREADS=1
(python p83decomp.py sweep 32 4000 1; python p83decomp.py sweep 64 4000 1; python p83decomp.py sweep 128 2000 1; python p83decomp.py sweep 256 2000 1; python p83decomp.py sweep 1024 70 3) &
(python p83decomp.py sweep 512 600 1; python p83decomp.py sweep 1024 70 2) &
(python p83decomp.py sweep 1024 70 1) &
wait
