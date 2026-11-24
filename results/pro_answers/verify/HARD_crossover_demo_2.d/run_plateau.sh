# The runs behind out/plateau.out (ENGINE_ROOT = a checkout of PR #418).
(python plateau.py 8 128,256,512,1024 6; python plateau.py 64 512,1024,2048 6) 2>&1 | grep -v "Warn\|detach" > out/plateau.out
(BASE_WIDTH=512 python plateau.py 64 512,1024,2048 6; BASE_WIDTH=256 python plateau.py 8 128,256,512,1024 6) 2>&1 | grep -v "Warn\|detach" > out/plateau_base256.out
