# Lean checks (Lean v4.34.1, Mathlib v4.34.1)

Setup (about 4 min total: elan install ~10 s, `lake exe cache get` 2m22s):

    curl -sSf https://elan.lean-lang.org/elan-init.sh | sh -s -- -y --default-toolchain none
    export PATH=$HOME/.elan/bin:$PATH
    cd formal && lake exe cache get          # Mathlib oleans only; no repo build

Check one file at a time (each ~10-60 s):

    cd formal && for f in L4 L1 L2 L5 L3 L1m; do
      LEAN_NUM_THREADS=2 lake env lean ../results/pro_answers/kappa_enclosure_gap_2.d/lean/$f.lean; done

Files: L4 tube_increment; L1 chisq_transfer_finite; L2 theta_prod_bound, theta_prod_bound_320;
L5 softmax_centered_l1_index, softmax_centered_l1_variance; L3 taylor_second_order;
L1m chisq_transfer_measure (L1'). No Open.lean: nothing is open.
