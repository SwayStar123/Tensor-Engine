cd /home/user/Tensor-Engine/probes
export TB=1 VOCAB=50304 PYTHONPATH=.
python -u p6_crossovers.py 2>&1 | cut -c1-420 > out/p6_crossovers_v50304_tb1.txt
for p in p7_qknorm p9_act p8_moe p8b_moe_experts_axis; do python -u $p.py > out/${p}_v50304_tb1.txt 2>&1; done
echo finished > out/abl_v50304.done
