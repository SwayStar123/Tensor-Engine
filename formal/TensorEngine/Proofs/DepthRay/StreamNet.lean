/- The single-matrix pre-norm network is a `gstream`, so its stream keeps the embedding scale at init (`netX_min_ms`,
   `netX_min_ms_ray`): the init attainment of the stream norms' eps (`norm eps attainment at <op>`) of the forward
   α ≥ ½ reading, from `stream_min_ms` with the
   executed RMS norm's branch bound. This is where the DepthRay stream proofs read the norm. -/
import TensorEngine.Proofs.DepthRay.StreamScale
import TensorEngine.Proofs.PreNormLimit.OneStepScaled

noncomputable section

namespace TensorEngine.DepthRay

/-- The single-matrix network is a gstream (the side family unused). -/
theorem netX_eq_gstream (act : ℝ → ℝ) (ε γ c : ℝ) {L n : ℕ} (u : Fin n → ℝ) (Ws : Programs.Idx (2 * L) n → ℝ)
    (l : ℕ) : Programs.PreNorm.netX act ε γ c (wOf Ws) u l
      = gstream c u (fun _ _ x j => act (Programs.PreNorm.nz ε γ x j)) Ws l := by
  induction l with
  | zero => rfl
  | succ l ih =>
    funext i
    simp only [Programs.PreNorm.netX, Programs.PreNorm.blockMap, gstream, ih]

lemma nz_meas {n : ℕ} (ε γ : ℝ) (j : Fin n) : Measurable fun x : Fin n → ℝ => Programs.PreNorm.nz ε γ x j := by
  simp only [Programs.PreNorm.nz_apply, Programs.PreNorm.rr, Programs.Stab.ms]
  fun_prop

/-- The single-matrix pre-norm network: the stream keeps its embedding scale at init, with Y = A²γ². -/
theorem netX_min_ms {L n : ℕ} (hn : 0 < n) {act : ℝ → ℝ} {A ε γ c t : ℝ} (hε : 0 ≤ ε) (ht : 0 < t)
    (hA : 0 ≤ A) (h0 : act 0 = 0) (hlip : ∀ x y, |act x - act y| ≤ A * |x - y|) (hm : Measurable act)
    (u : Fin n → ℝ) :
    Programs.matsLaw (2 * L) n {Ws | ∃ l ≤ L, Programs.Stab.ms (Programs.PreNorm.netX act ε γ c (wOf Ws) u l)
        < Programs.Stab.ms u - t}
      ≤ ENNReal.ofReal (4 * c ^ 2 * L * (A ^ 2 * γ ^ 2) * (Programs.Stab.ms u + c ^ 2 * L * (A ^ 2 * γ ^ 2))
          / (n * t ^ 2)) := by
  have hb : Programs.ResNet.Bounds act (fun _ => 0) (fun _ => 0) A 0 0 :=
    ⟨hA, le_rfl, le_rfl, h0, hlip, fun _ => by simp, fun _ => by simp⟩
  simp only [netX_eq_gstream]
  refine stream_min_ms hn ht (by positivity) u _ (fun k => ?_) (fun _ _ _ _ _ => rfl) (fun k Ws x => ?_)
  · refine measurable_pi_iff.2 fun j => hm.comp ?_
    exact (nz_meas ε γ j).comp measurable_snd
  · have h1 := Programs.PreNorm.nrm_branch_le0 (γ := γ) (dact := fun _ => 0) (dl := fun _ => 0)
      (Bd := 0) (Bl := 0) hε hb x
    rw [← Programs.ResNet.nrm_sq]
    calc _ ≤ (A * |γ|) ^ 2 := by gcongr; exact Programs.ResNet.nrm_nonneg _
      _ = A ^ 2 * γ ^ 2 := by rw [mul_pow, sq_abs]

/-- On the engine's ray c = c₀ L^-α, α ≥ ½: the bound is uniform in L and tends to 0 as n → ∞. -/
theorem netX_min_ms_ray {L n : ℕ} (hn : 0 < n) {act : ℝ → ℝ} {A ε γ c₀ α t : ℝ} (hε : 0 ≤ ε) (ht : 0 < t)
    (hA : 0 ≤ A) (h0 : act 0 = 0) (hlip : ∀ x y, |act x - act y| ≤ A * |x - y|) (hm : Measurable act)
    (hα : 1 / 2 ≤ α) (hL : 1 ≤ L) (u : Fin n → ℝ) :
    Programs.matsLaw (2 * L) n {Ws | ∃ l ≤ L, Programs.Stab.ms
        (Programs.PreNorm.netX act ε γ (c₀ * (L : ℝ) ^ (-α)) (wOf Ws) u l) < Programs.Stab.ms u - t}
      ≤ ENNReal.ofReal (4 * c₀ ^ 2 * (A ^ 2 * γ ^ 2) * (Programs.Stab.ms u + c₀ ^ 2 * (A ^ 2 * γ ^ 2))
          / (n * t ^ 2)) := by
  refine (netX_min_ms hn hε ht hA h0 hlip hm u).trans (ENNReal.ofReal_le_ofReal ?_)
  have hL' : (1 : ℝ) ≤ L := by exact_mod_cast hL
  have hc : (c₀ * (L : ℝ) ^ (-α)) ^ 2 * L ≤ c₀ ^ 2 := by
    have h1 : ((L : ℝ) ^ (-α)) ^ 2 * L = (L : ℝ) ^ (1 - 2 * α) := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul (by linarith), ← Real.rpow_add_one (by linarith)]
      ring_nf
    have h2 : (L : ℝ) ^ (1 - 2 * α) ≤ 1 := Real.rpow_le_one_of_one_le_of_nonpos hL' (by linarith)
    calc (c₀ * (L : ℝ) ^ (-α)) ^ 2 * L = c₀ ^ 2 * (((L : ℝ) ^ (-α)) ^ 2 * L) := by ring
      _ ≤ c₀ ^ 2 * 1 := by rw [h1]; gcongr
      _ = c₀ ^ 2 := mul_one _
  have hY : 0 ≤ A ^ 2 * γ ^ 2 := by positivity
  have hms : 0 ≤ Programs.Stab.ms u := by
    unfold Programs.Stab.ms
    positivity
  rw [div_le_div_iff_of_pos_right (by positivity)]
  have hq : 0 ≤ (c₀ * (L : ℝ) ^ (-α)) ^ 2 * L := by positivity
  have e : ∀ Y' : ℝ, 4 * (c₀ * (L : ℝ) ^ (-α)) ^ 2 * L * Y' * (Programs.Stab.ms u + (c₀ * (L : ℝ) ^ (-α)) ^ 2 * L * Y')
      = 4 * ((c₀ * (L : ℝ) ^ (-α)) ^ 2 * L) * Y' * (Programs.Stab.ms u + ((c₀ * (L : ℝ) ^ (-α)) ^ 2 * L) * Y') :=
    fun Y' => by ring
  rw [e]
  generalize (c₀ * (L : ℝ) ^ (-α)) ^ 2 * L = P at hc hq
  generalize A ^ 2 * γ ^ 2 = Y' at hY
  have hd : 0 ≤ c₀ ^ 2 - P := by linarith
  nlinarith [mul_nonneg (mul_nonneg hY hms) hd, mul_nonneg (mul_nonneg (sq_nonneg Y') hd) (by positivity : 0 ≤ c₀ ^ 2 + P)]

end TensorEngine.DepthRay
