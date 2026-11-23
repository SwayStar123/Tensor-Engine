for s in 100 101 102 103 104 105; do
  python c_torch.py 4 $((s-100)) $s 2>&1 | grep -v -i warn > c_torch_B4_$s.out
  python c_kernel.py win 4 $s 32 > c_kernel_B4_$s.out 2>&1
  BSEQ=4 python b_w2.py win 1 704 64 $s 2>/dev/null | grep SUMMARY > b_w2_B4_$s.out
done
