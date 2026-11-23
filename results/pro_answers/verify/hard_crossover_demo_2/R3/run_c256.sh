for s in 205 206 207; do python c_kernel.py win 256 $s 32 > c_kernel_B256_win_$s.out 2>&1; done
python c_kernel.py iid 256 208 32 > c_kernel_B256_iid_208.out 2>&1
for s in 100 101 102; do python c_torch.py 4 $((s-100)) $s gauss 2>&1 | grep -v -i warn > c_torch_B4_${s}_g.out; done
