/- A first-use coordinate times a parametrised test: the coordinate weighs only its own oscillation, so the tagged test
   is a parametrised oscillation and its cross moment moves with the parameter by the budget of the untagged weights. -/
import TensorEngine.Proofs.DyckTracking.Affine
import TensorEngine.Proofs.DyckTracking.FitTest

open MeasureTheory Finset Real

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k p : ℕ} {R : WithTop ℝ} {U : Usage C M}
  {ρ : PosProfile C → ℝ} {bw : PosProfile C → ℕ → ℕ → ℝ} {Λ : ∀ k : ℕ, PosProfile C → Param p → Measure (Row k)}
  {Mn : ∀ k : ℕ, PosProfile C → Row k → Jet p} {Sd : ℕ → PosProfile C → Jet p}

/-- The weights of a tagged test: the weights of the test plus two on the coordinate of the tag. -/
def tagWeights (t : ℕ) (w : ℕ → ℝ) : Mask p → ℕ → ℝ := fun _ j => w j + if j = t then 2 else 0

lemma abs_eg_le (u : Row k) (t : ℕ) : |eg u t| ≤ 1 + ‖u‖ := by
  unfold eg
  split_ifs with h
  · exact (norm_eq_abs _).symm.trans_le ((norm_le_pi_norm u _).trans (le_add_of_nonneg_left zero_le_one))
  · rw [abs_zero]
    positivity

lemma abs_eg_sub_le {j t : ℕ} {u v : Row k} (huv : apart j u v) : |eg u t - eg v t| ≤ if j = t then 2 * ‖(u, v)‖ else 0 := by
  by_cases hj : j = t
  · simp only [hj, ite_true]
    unfold eg
    split_ifs with h
    · calc |u ⟨t, h⟩ - v ⟨t, h⟩| ≤ |u ⟨t, h⟩| + |v ⟨t, h⟩| := abs_sub _ _
        _ ≤ ‖u‖ + ‖v‖ := add_le_add (by simpa using norm_le_pi_norm u _) (by simpa using norm_le_pi_norm v _)
        _ ≤ 2 * ‖(u, v)‖ := by
          have := norm_fst_le (u, v)
          have := norm_snd_le (u, v)
          simp only at *
          linarith
    · simp
  · simp only [hj, ite_false]
    unfold eg
    split_ifs with h
    · rw [huv ⟨t, h⟩ (fun e => hj e.symm), sub_self, abs_zero]
    · simp

/-- The coordinate `t` times a parametrised test is a parametrised test with the weights `tagWeights t w`. -/
lemma POsc.tag {A : ℝ} {q : ℕ} {w : ℕ → ℝ} {F : Row k → Jet p} (h : POsc A q (fun _ => w) F) (t : ℕ) :
    POsc A (q + 1) (tagWeights t w) fun u a x => eg u t * F u a x where
  nonneg := h.nonneg
  weights _ j := add_nonneg (h.weights (base p) j) (by split_ifs <;> norm_num)
  mono _ _ _ _ := le_rfl
  meas a := ((measurable_eg k t).comp measurable_fst).mul (h.meas a)
  reg u := JReg.smul (eg u t) (h.reg u)
  growth u a x hx :=
    calc |eg u t * F u a x| = |eg u t| * |F u a x| := abs_mul _ _
      _ ≤ (1 + ‖u‖) * (A * (1 + ‖u‖) ^ q) :=
          mul_le_mul (abs_eg_le u t) (h.growth u a x hx) (abs_nonneg _) (by positivity)
      _ = A * (1 + ‖u‖) ^ (q + 1) := by ring
  osc j hj u v huv a x hx := by
    have hn : 0 ≤ ‖(u, v)‖ := norm_nonneg _
    have e : eg u t * F u a x - eg v t * F v a x = (eg u t - eg v t) * F u a x + eg v t * (F u a x - F v a x) := by ring
    have h1 := abs_eg_sub_le (t := t) huv
    have h2 := h.osc j hj u v huv a x hx
    have hu : |F u a x| ≤ A * (1 + ‖(u, v)‖) ^ q :=
      (h.growth u a x hx).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
        (by linarith [norm_fst_le (u, v)]) q) h.nonneg)
    have hv : |eg v t| ≤ 1 + ‖(u, v)‖ := (abs_eg_le v t).trans (by linarith [norm_snd_le (u, v)])
    have hA := h.nonneg
    have hw := h.weights a j
    rw [e]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul]
    have t1 : |eg u t - eg v t| * |F u a x| ≤ (if j = t then 2 else 0) * (A * (1 + ‖(u, v)‖) ^ (q + 1)) := by
      by_cases hj' : j = t
      · simp only [hj', ite_true] at h1 ⊢
        calc _ ≤ 2 * ‖(u, v)‖ * (A * (1 + ‖(u, v)‖) ^ q) := mul_le_mul h1 hu (abs_nonneg _) (by positivity)
          _ ≤ 2 * (1 + ‖(u, v)‖) * (A * (1 + ‖(u, v)‖) ^ q) := by gcongr; linarith
          _ = _ := by ring
      · simp only [hj', ite_false] at h1 ⊢
        rw [abs_nonpos_iff.mp h1]
        simp
    have t2 : |eg v t| * |F u a x - F v a x| ≤ A * w j * (1 + ‖(u, v)‖) ^ (q + 1) := by
      calc _ ≤ (1 + ‖(u, v)‖) * (A * w j * (1 + ‖(u, v)‖) ^ q) := mul_le_mul hv h2 (abs_nonneg _) (by positivity)
        _ = _ := by ring
    refine (add_le_add t1 t2).trans (le_of_eq ?_)
    simp only [tagWeights]
    ring


/-- The coordinate of a first use times a test of its class, through the chain: the local errors, and the parameter
distance weighed by the read-path budget of the test's weights. -/
theorem test_cross (ha : Admissible U K) (hkK : k ≤ K) {tt : ℕ → ℕ} (htt : ∀ j < K, Link U j (tt j))
    (h1 : ∀ i, 1 ≤ ρ i) (hs : ∀ j < k, PStep U ρ bw Λ Mn Sd j)
    (hp : ∀ j ≤ k, ∀ i x, inside x → IsProbabilityMeasure (Λ j i x))
    (hΛ0 : ∀ i x, Λ 0 i x = Measure.dirac Fin.elim0)
    (hcls : ∀ i k' j, 0 < bw i k' j → U.skeleton.outputClass j = U.skeleton.outputClass k') (q : ℕ) (a : C) :
    ∃ (B B₁ : ℝ) (c c₁ : ℕ) (r : ℕ → ℕ), 0 ≤ B ∧ 0 ≤ B₁ ∧ ∀ (i : PosProfile C) (t : ℕ), t < k → U.partners t = ∅ →
      U.skeleton.outputClass t = a → ∀ (A : ℝ) (w : ℕ → ℝ) (F : Row k → Jet p), POsc A q (fun _ => w) F →
      (∀ j < k, U.skeleton.outputClass j ≠ a → w j = 0) →
      ∃ (G : ∀ j, Row j → Jet p) (v : ℕ → Mask p → ℕ → ℝ),
        (∀ j ≤ k, POsc (A * B₁ * ρ i ^ c₁) (r j) (v j) (G j)) ∧
        (∀ j ≤ k, ∀ a' y, inside y → Reads U a fun u => G j u a' y) ∧
        ∀ (x : Sample U K R k), x.i.val = i → ∀ (thr ε : ℕ → ℝ) (z z' : Param p) (d : ℝ),
          inside z → inside z' → Matches tt Mn Sd z x → (∀ j, |z j - z' j| ≤ d) → LocalGood a tt G thr ε x →
          (∀ j, 0 ≤ thr j + ε j) →
          |emp x a (tag t fun u => F u (base p) z) - ∫ u, eg u t * F u (base p) z' ∂Λ k i z'| ≤
            ∑ j ∈ range k, (thr j + ε j) + p * (B * ρ i ^ c * A * wbudget (bw i) k t w) * d := by
  obtain ⟨B₁, c₁, r, hB₁, H⟩ := test_core (R := R) ha hkK htt h1 hs hp hΛ0 hcls (q + 1) a
  obtain ⟨B, c, hB, hst⟩ := stability_cross h1 hs hp hΛ0 q
  refine ⟨B, B₁, c, c₁, r, hB, hB₁, fun i t htk hu hta A w F hF hw => ?_⟩
  obtain ⟨G, v, -, hG, hR, hX⟩ := H i A (tagWeights t w) (fun u a x => eg u t * F u a x) (hF.tag t)
    (fun _ j hj hc => by
      have hjt : j ≠ t := fun e => hc (e ▸ hta)
      simp [tagWeights, hw j hj hc, hjt])
  refine ⟨G, v, hG, hR, fun x hxi thr ε z z' d hz hz' hm hd hgood hη => ?_⟩
  calc _ ≤ |emp x a (tag t fun u => F u (base p) z) - ∫ u, eg u t * F u (base p) z ∂Λ k i z| +
        |∫ u, eg u t * F u (base p) z ∂Λ k i z - ∫ u, eg u t * F u (base p) z' ∂Λ k i z'| := abs_sub_le _ _ _
    _ ≤ _ := add_le_add (hX x hxi thr ε z hz hm hgood hη) (hst i t htk hu A w F hF z z' d hz hz' hd)

end TensorEngine.DyckTracking
