import TensorEngine.Proofs.SinkhornSensitivity.ColumnIdentity
import TensorEngine.Proofs.SinkhornSensitivity.Contraction
import TensorEngine.Proofs.SinkhornSensitivity.Readout
import TensorEngine.Proofs.SinkhornSensitivity.Uniform

/-! Column-value error for the executed Sinkhorn operation. -/

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

variable {n : ℕ} {ε H : ℝ} {Z : Fin n → Fin n → ℝ}

/-- Each executed column sum is within the geometric readout error of `1 - ε`. -/
theorem sinkhorn_column_value (hn : 1 ≤ n) (hε0 : 0 < ε) (hε1 : ε < 1)
    (hZ : ∀ a b, |Z a b| ≤ H) (K : ℕ) (hK : 2 ≤ K) (j : Fin n) :
    |∑ i, Ops.sinkhorn K ε Z i j - (1 - ε)| ≤
      ε * sinkD ε H / (sinkFloor ε H + ε) * sinkQ ε H ^ (K - 2) := by
  classical
  let _ : Nonempty (Fin n) := Fin.pos_iff_nonempty.mp hn
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hK
  have hH : 0 ≤ H := by
    have hz := hZ ⟨0, hn⟩ ⟨0, hn⟩
    exact (abs_nonneg _).trans hz
  have hf := sinkFloor_general hε0 hε1 hH
  have hi := executed_interval hn ε H Z hε0 hε1 hZ
  obtain ⟨zstar, a, b, hab, ha, hb, habD, hfix, hrowfix, hinit, hpots,
    hhalves, hfloors⟩ := hi
  have hstar : InInterval zstar a b zstar := by
    exact ⟨fun _ => ⟨by linarith, by linarith⟩, fun _ => ⟨by linarith, by linarith⟩⟩
  have hfloor : ∀ w, InInterval zstar a b w →
      (∀ i, sinkFloor ε H ≤ ∑ j, scaled (logInput ε Z) w i j) ∧
      (∀ j, sinkFloor ε H ≤ ∑ i, scaled (logInput ε Z) w i j) := by
    intro w hw
    exact ⟨by simpa [sinkR, sinkD, sinkFloor] using (hfloors w hw).1,
      by simpa [sinkR, sinkD, sinkFloor] using (hfloors w hw).2.1⟩
  have hc := (pot_contract hn ε H Z hε0 hε1 hZ zstar a b habD hfix
    (Prod.ext hrowfix rfl) hinit hstar hpots hfloor).1 k
  have hr := (readout_bound ε (logInput ε Z) zstar a b hε0.le hfix
    (pot ε (logInput ε Z) k) (sinkD ε H * sinkQ ε H ^ k) (hpots k) hc).2 j
  let w : State n :=
    (rowPot ε (logInput ε Z) (pot ε (logInput ε Z) k).1
      (pot ε (logInput ε Z) k).2, (pot ε (logInput ε Z) k).2)
  let g := (sweep ε (logInput ε Z) (pot ε (logInput ε Z) k)).2 j -
    (pot ε (logInput ε Z) k).2 j
  have hread := column_sum_readout ε hε0.le (logInput ε Z)
    (pot ε (logInput ε Z) k) j
  have hS : sinkFloor ε H ≤ ∑ i, scaled (logInput ε Z) w i j := by
    exact (hfloor w (hhalves k)).2 j
  have heg : Real.exp g ≤ 1 / (sinkFloor ε H + ε) := by
    rw [hread.1]
    exact one_div_le_one_div_of_le (by linarith [hf.1]) (by linarith)
  have hg : |g| ≤ sinkD ε H * sinkQ ε H ^ k := by simpa [g] using hr
  have he := exp_sub_one_le g (sinkFloor ε H + ε) (by linarith [hf.1]) hf.2 heg
  rw [show 2 + k = (k + 1) + 1 by omega,
    sinkhorn_eq_scaled (k + 1) ε hε0.le hn Z]
  rw [show pot ε (logInput ε Z) (k + 1) =
      sweep ε (logInput ε Z) (pot ε (logInput ε Z) k) by
        simp [pot, Function.iterate_succ_apply']]
  rw [hread.2]
  have he' : |Real.exp g - 1| ≤
      (sinkD ε H * sinkQ ε H ^ k) / (sinkFloor ε H + ε) :=
    he.trans (div_le_div_of_nonneg_right hg (by linarith [hf.1]))
  rw [show |1 - ε * Real.exp g - (1 - ε)| = ε * |Real.exp g - 1| by
    rw [show 1 - ε * Real.exp g - (1 - ε) = ε * (1 - Real.exp g) by ring,
      abs_mul, abs_of_pos hε0, abs_sub_comm]]
  calc
    ε * |Real.exp g - 1| ≤ ε * ((sinkD ε H * sinkQ ε H ^ k) /
        (sinkFloor ε H + ε)) := mul_le_mul_of_nonneg_left he' hε0.le
    _ = ε * sinkD ε H / (sinkFloor ε H + ε) * sinkQ ε H ^ ((k + 1 + 1) - 2) := by
      simp
      ring

#print axioms sinkhorn_column_value

end TensorEngine.SinkhornSensitivity
