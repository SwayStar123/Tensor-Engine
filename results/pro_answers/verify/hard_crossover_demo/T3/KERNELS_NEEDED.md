# Target 3: what a torch worker must compute

The law (REPORT.md §1–§2) reads second-order kernels at init. They were evaluated here only on a numpy net
(`net.py`) and, for the Llama, through the per-matrix rows already in `first_step_*.json`. The Llama's own backward
kernels need torch. Everything below is read at init, at each width, on the shipped path (`GraphModel` for the graph
path, the module for the module path), in float64, same data law as `watch.py` (uniform ids, uniform targets).

Notation: Z logits (P positions × V), e = dL/dZ, group g with gradient G_g (matrix m × n, rows = output coordinates),
lr_g the group's lr per unit base lr, c = 2/π. r_i = RMS of row i of G_g, c_j = RMS of column j (over rows with a
non-zero gradient; the embedding's rows are width coordinates, its columns tokens, absent tokens are dropped).

## A. Per group, K Hutchinson probes (K = 64 is enough at these sizes; one backward pass each)
For ρ ~ N(0, I) on the logits let H = ∇_g ⟨ρ, Z⟩ (same shape as G_g). With Δ a weight direction:

    tot(Δ)  = E ⟨H, Δ⟩²                    = |JVP_g(Δ)|²
    row(Δ)  = E Σ_i (Σ_j H_ij Δ_ij)²
    col(Δ)  = E Σ_j (Σ_i H_ij Δ_ij)²
    self(Δ) = E Σ_ij H_ij² Δ_ij²
    tr K_g  = E |H|²_F

Report for Δ ∈ {sign(G), G ⊘ r (row-normalised), G ⊘ c (column-normalised)}:
- classes a = self, b = row − self, c = col − self, d = tot − row − col + self;
- counts P^J = c (n−1) trK / b̂, V_eff = c (m−1) trK / ĉ, Q_eff = c (m−1)(n−1) trK / d̂ with
  b̂ = c·b(G⊘r), ĉ = c·c(G⊘c), d̂ = c·d(G⊘r), beside the same counts from the classes of sign(G) (the measured ones);
- P300's own count (d_iᵀS²d_i / (P⟨s⟩ d_iᵀS d_i), already in `first_step.py`), to show where P^J ≠ P_eff.

## B. Per group, exact tangents (torch.func.jvp, or the difference quotient `watch.py` already uses)
- t_g = JVP_g(G_g ⊘ r) as a full P × V array (embedding and gains: G ⊘ c);
- the measured δZ_g of the sign step alone (already `watch.py`), and δZ_all.

## C. Predictions to compare (no constant fitted)
- one group: RMS² = lr_g² [tr K_g + b̂ + ĉ + d̂] / (P V);
- joint: RMS² = [c |Σ_g lr_g t_g|² + Σ_g lr_g² (tr K_g − c·self(G ⊘ r))] / (P V);
- slopes over widths 32–512 and by doubling, both paths, dense / GDN / KDA;
- the counts' width dependence (the scaling claim): P^J, V_eff, Q_eff flat in width for stream writers; Q_eff ∝ width
  for readers until width ≫ V.

Acceptance on the numpy net (`net_analyze.out`): one group |log(measured/law)| ≤ 0.04, slopes within 0.012; joint
−0.045 ± 0.003 in level, doublings within 0.01. Negative controls that must fail: "incoherent only" (tr K alone; slope
−1.0 for matrices), "own action − ½" (−0.75 to −0.83 on the diagnosis rows), quadrature of the groups for the joint row.

## D. KDA gate, blocks 1 and 2
- rms of the normed stream's change δz_l at each delta block's input, per group and under the joint step
  (tensor rows of `watch.py`: add the block's `attn_norm` output to `parts`);
- check a_l² = D_l² + U_l² + (σ_d² n · σ_up² m_d) rms(δz_l,all)² (REPORT §4) on the module path, where the diagnosis
  reported −0.33 / −0.44 on 128–1024;
- ρ_R^l = (σ_d(n0)/lr_d(n0))² rms(δz_l,all per unit lr)² / s_z at the base width gives n_gate^l.

## E. Demo shape
At the proxy (width 256, sequence 1024, V = 50304; 1, 2, 4 sequences, as `release_shape.py`): P^J, V_eff, Q_eff per
group (probes on the logits are 1024·B × 50304 arrays: use K = 16 and sparse probes on a random subset of 2048 logit
columns plus the target columns, rescaled), tr K_g, and the head's own P_eff. These fix ρ_H in REPORT §3's joint table.
