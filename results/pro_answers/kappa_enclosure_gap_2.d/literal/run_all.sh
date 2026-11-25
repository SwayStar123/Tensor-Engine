#!/bin/sh
# Regenerates every log of this directory, one process at a time. Run from the repo root.
d=results/pro_answers/kappa_enclosure_gap_2.d/literal
run() { log=$1; shift; python3 "$@" 2>&1 | grep --line-buffered -v -i warn > "$d/$log"; }
run validate.log $d/validate.py
run change_1.log $d/change.py 1
run change_2.log $d/change.py 2
run change_3.log $d/change.py 3
run lam_merge.log $d/lam.py merge 2 16 1 40000
run lam_dup.log $d/lam.py dup 2 16 1 40000
run lam_rank1.log $d/lam.py rank1 2 16 1 40000
run lam_defic.log $d/lam.py defic 2 16 1 40000
run lam_dup_4.log $d/lam.py dup 4 16 1 20000
run refpoint.log $d/refpoint.py
run singular.log $d/singular.py
run singular_B.log $d/singular.py B
run search_2.log $d/search.py 2
run search_3.log $d/search.py 3
