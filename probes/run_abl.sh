cd /home/user/Tensor-Engine/probes
for p in p7_qknorm p9_act p8_moe; do PYTHONPATH=. VOCAB=${VOCAB:-256} python -u $p.py > out/${p}_v${VOCAB:-256}.txt 2>&1; done
echo finished > out/abl_v${VOCAB:-256}.done
