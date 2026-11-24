# The joint-row runs behind out/joint_*.json (REF_TOKENS set).
export OMP_NUM_THREADS=1
for w in 64 128 256; do for s in 1 2 3; do [ -s out/joint_w${w}_s$s.json ] || python joint_rows.py $w $s 2>/dev/null | tail -1 > out/joint_w${w}_s$s.json; done; done
python joint_rows.py 128 1 uniform 2>/dev/null | tail -1 > out/joint_w128_s1_uniform.json
