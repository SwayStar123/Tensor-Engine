import TensorEngine.Proofs.SinkhornSensitivity.ColumnIdentity
import TensorEngine.Proofs.SinkhornSensitivity.Potential
import TensorEngine.Proofs.SinkhornSensitivity.Contraction
import TensorEngine.Proofs.SinkhornSensitivity.Readout
import TensorEngine.Proofs.SinkhornSensitivity.Iterates
import TensorEngine.Proofs.SinkhornSensitivity.Uniform

/-! Taylor interpolation bound for column-sum sensitivity. -/

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

variable {n : ℕ} {ε H M : ℝ} {Z E : Fin n → Fin n → ℝ}

/-- The column sensitivity bound obtained from a second derivative bound. -/
theorem column_sensitivity_taylor (hn : 1 ≤ n) (hε0 : 0 < ε) (hε1 : ε < 1)
    (hH : 0 ≤ H) (hZ : ∀ a b, |Z a b| ≤ H) (hE : ∀ a b, |E a b| ≤ 1)
    (Bs B1 : ℝ → Fin n → Fin n → ℝ)
    (hBs : Bs = fun t => logInput ε (fun a b => Z a b + t * E a b))
    (hB1 : ∀ t i j, |B1 t i j| ≤ 2)
    (hBderiv : ∀ t i j, HasDerivAt (fun r => Bs r i j) (B1 t i j) t)
    (j : Fin n) (k : ℕ)
    (hsec : ∀ t ∈ Set.Icc (0 : ℝ) 1, ∃ v v' : ℝ,
      HasDerivAt (fun r => (potDeriv ε Bs B1 k r).2 j) v t ∧
      HasDerivAt (fun r => (potDeriv ε Bs B1 (k + 1) r).2 j) v' t ∧ |v' - v| ≤ M) :
    ∃ d, HasDerivAt (fun s => ∑ i, Ops.sinkhorn (k + 2) ε
      (fun a b => Z a b + s * E a b) i j) d 0 ∧
      |d| ≤ ε / (sinkFloor ε H + ε) * (2 * sinkD ε (H + 1) + M / 2) *
        Real.sqrt (sinkQ ε (H + 1)) ^ k := by
  classical
  let _ : Nonempty (Fin n) := Fin.pos_iff_nonempty.mp hn
  let H1 := H + 1
  let q := sinkQ ε H1
  let T := Real.sqrt q ^ k
  let g : ℝ → ℝ := fun t =>
    (pot ε (Bs t) (k + 1)).2 j - (pot ε (Bs t) k).2 j
  let gp : ℝ → ℝ := fun t =>
    (potDeriv ε Bs B1 (k + 1) t).2 j - (potDeriv ε Bs B1 k t).2 j
  have hH1 : 0 ≤ H1 := by dsimp [H1]; linarith
  have hq := sinkQ_general hε0 hε1 hH1
  have hqpos : 0 < q := by
    have hf := sinkFloor_general hε0 hε1 hH1
    have ht := sinkTau_bounds hH1
    dsimp [q, sinkQ, sinkGap]
    have hd : 0 < sinkFloor ε H1 + ε := by linarith
    have hr : sinkFloor ε H1 / (sinkFloor ε H1 + ε) < 1 :=
      (div_lt_one hd).2 (by linarith)
    have hr0 : 0 ≤ sinkFloor ε H1 / (sinkFloor ε H1 + ε) :=
      div_nonneg hf.1.le hd.le
    have hs : (sinkFloor ε H1 / (sinkFloor ε H1 + ε)) ^ 2 < 1 := by nlinarith
    have ht0 : 0 ≤ 1 - sinkTau H1 := by linarith [ht.1]
    have ht1 : 1 - sinkTau H1 ≤ 1 := by linarith [ht.1]
    nlinarith [mul_lt_mul_of_pos_right hs (show 0 < (1 : ℝ) by norm_num),
      mul_le_mul_of_nonneg_left ht1 (sq_nonneg (sinkFloor ε H1 / (sinkFloor ε H1 + ε)))]
  have hT0 : 0 < T := pow_pos (Real.sqrt_pos.2 hqpos) _
  have hT1 : T ≤ 1 := pow_le_one₀ (Real.sqrt_nonneg _) (Real.sqrt_le_one.2 hq.2.le)
  have hgderiv : ∀ t, HasDerivAt g (gp t) t := by
    intro t
    exact ((pot_hasDerivAt ε hε0.le Bs B1 hBderiv (k + 1) t).2 j).sub
      ((pot_hasDerivAt ε hε0.le Bs B1 hBderiv k t).2 j)
  let gpp : ℝ → ℝ := fun t => deriv gp t
  have hgpderiv : ∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivAt gp (gpp t) t := by
    intro t ht
    obtain ⟨v, v', hv, hv', _⟩ := hsec t ht
    have hd : HasDerivAt gp (v' - v) t := by
      convert hv'.sub hv using 1
    rw [show gpp t = v' - v by simpa [gpp] using hd.deriv]
    exact hd
  have hgpp_bound : ∀ t ∈ Set.Icc (0 : ℝ) 1, |gpp t| ≤ M := by
    intro t ht
    obtain ⟨v, v', hv, hv', hb⟩ := hsec t ht
    have hd : HasDerivAt gp (v' - v) t := by convert hv'.sub hv using 1
    have he : gpp t = v' - v := by simpa [gpp] using hd.deriv
    rw [he]
    exact hb
  have hg_bound : ∀ t ∈ Set.Icc (0 : ℝ) 1,
      |g t| ≤ sinkD ε H1 * q ^ k := by
    intro t ht
    have hzt : ∀ a b, |Z a b + t * E a b| ≤ H1 := by
      intro a b
      calc
        |Z a b + t * E a b| ≤ |Z a b| + |t| * |E a b| := by
          simpa [abs_mul] using abs_add_le (Z a b) (t * E a b)
        _ ≤ H + 1 := by
          rw [abs_of_nonneg ht.1]
          exact add_le_add (hZ a b) (by nlinarith [ht.2, hE a b, abs_nonneg (E a b)])
    obtain ⟨zs, a, b, hab, ha, hb, habD, hfix, hrfix, hinit, hpots, hhalves, hfloors⟩ :=
      executed_interval hn ε H1 (fun a b => Z a b + t * E a b) hε0 hε1 hzt
    have hstar : InInterval zs a b zs :=
      ⟨fun _ => ⟨by linarith, by linarith⟩, fun _ => ⟨by linarith, by linarith⟩⟩
    have hfloor : ∀ w, InInterval zs a b w →
        (∀ i, sinkFloor ε H1 ≤ ∑ j, scaled (logInput ε (fun a b => Z a b + t * E a b)) w i j) ∧
        (∀ j, sinkFloor ε H1 ≤ ∑ i, scaled (logInput ε (fun a b => Z a b + t * E a b)) w i j) := by
      intro w hw
      exact ⟨by simpa [sinkR, sinkD, sinkFloor] using (hfloors w hw).1,
        by simpa [sinkR, sinkD, sinkFloor] using (hfloors w hw).2.1⟩
    have hc := (pot_contract hn ε H1 (fun a b => Z a b + t * E a b) hε0 hε1 hzt
      zs a b habD hfix (Prod.ext hrfix rfl) hinit hstar hpots hfloor).1 k
    have hr := (readout_bound ε (logInput ε (fun a b => Z a b + t * E a b)) zs a b
      hε0.le hfix _ _ (hpots k) hc).2 j
    simpa [g, hBs, H1, q, pot, Function.iterate_succ_apply'] using hr
  have hTaylor := deriv_le_of_taylor g gp gpp T (sinkD ε H1 * q ^ k) M hT0
    (fun t ht => hgderiv t)
    (fun t ht => hgpderiv t ⟨ht.1, ht.2.trans hT1⟩)
    (fun t ht => hgpp_bound t ⟨ht.1, ht.2.trans hT1⟩)
    (hg_bound 0 ⟨le_rfl, zero_le_one⟩)
    (hg_bound T ⟨hT0.le, hT1⟩)
  have hpow : q ^ k = T ^ 2 := by
    dsimp [T]
    rw [show T ^ 2 = (Real.sqrt q ^ 2) ^ k by simp [T, ← pow_mul, mul_comm],
      Real.sq_sqrt (by simpa [q] using hq.1)]
  have hgp0 : |gp 0| ≤ (2 * sinkD ε H1 + M / 2) * T := by
    rw [hpow] at hTaylor
    calc
      |gp 0| ≤ 2 * (sinkD ε H1 * T ^ 2) / T + M * T / 2 := hTaylor
      _ = (2 * sinkD ε H1 + M / 2) * T := by field_simp
  have hread := column_sum_readout ε hε0.le (Bs 0) (pot ε (Bs 0) k) j
  let d := -ε * Real.exp (g 0) * gp 0
  have hout : HasDerivAt (fun s => 1 - ε * Real.exp (g s)) d 0 := by
    simpa [d, mul_assoc] using ((hgderiv 0).exp.const_mul ε).const_sub 1
  have heq : (fun s => ∑ i, Ops.sinkhorn (k + 2) ε
      (fun a b => Z a b + s * E a b) i j) = fun s => 1 - ε * Real.exp (g s) := by
    funext s
    rw [show k + 2 = (k + 1) + 1 by omega, sinkhorn_eq_scaled (k + 1) ε hε0.le hn]
    rw [show pot ε (logInput ε (fun a b => Z a b + s * E a b)) (k + 1) =
      sweep ε (logInput ε (fun a b => Z a b + s * E a b))
        (pot ε (logInput ε (fun a b => Z a b + s * E a b)) k) by
          simp [pot, Function.iterate_succ_apply']]
    simpa [g, hBs, pot, Function.iterate_succ_apply'] using
      (column_sum_readout ε hε0.le (Bs s) (pot ε (Bs s) k) j).2
  refine ⟨d, heq.symm ▸ hout, ?_⟩
  have hf := sinkFloor_general hε0 hε1 hH
  have hM : 0 ≤ M := by
    obtain ⟨v, v', _, _, hb⟩ := hsec 0 ⟨le_rfl, zero_le_one⟩
    exact (abs_nonneg (v' - v)).trans hb
  have hcoef : 0 ≤ 2 * sinkD ε H1 + M / 2 := by
    have := sinkD_general hε0 hε1 hH1
    positivity
  have hfloor0 : sinkFloor ε H ≤ ∑ i, scaled (Bs 0)
      (rowPot ε (Bs 0) (pot ε (Bs 0) k).1 (pot ε (Bs 0) k).2,
        (pot ε (Bs 0) k).2) i j := by
    obtain ⟨zs, a, b, _, _, _, _, _, _, _, _, hhalves, hfloors⟩ :=
      executed_interval hn ε H Z hε0 hε1 hZ
    rw [hBs]
    simpa [sinkR, sinkD, sinkFloor] using (hfloors _ (hhalves k)).2.1 j
  have hexp : Real.exp (g 0) ≤ 1 / (sinkFloor ε H + ε) := by
    rw [show g 0 = (sweep ε (Bs 0) (pot ε (Bs 0) k)).2 j -
      (pot ε (Bs 0) k).2 j by simp [g, pot, Function.iterate_succ_apply'], hread.1]
    exact one_div_le_one_div_of_le (by linarith [hf.1]) (by simpa [hBs] using hfloor0)
  rw [abs_mul, abs_mul, abs_neg, abs_of_pos hε0, abs_of_pos (Real.exp_pos _)]
  calc
    ε * Real.exp (g 0) * |gp 0| ≤ ε * (1 / (sinkFloor ε H + ε)) *
      ((2 * sinkD ε H1 + M / 2) * T) := by
        exact mul_le_mul
          (mul_le_mul_of_nonneg_left hexp hε0.le) hgp0
          (abs_nonneg _) (mul_nonneg hε0.le (one_div_nonneg.mpr (by linarith [hf.1])))
    _ = ε / (sinkFloor ε H + ε) * (2 * sinkD ε H1 + M / 2) * T := by ring

#print axioms column_sensitivity_taylor

end TensorEngine.SinkhornSensitivity
