/- A test independent of the parameter, read through the fitted chain: its empirical average of one class is its
   population average up to the summed local errors and the parameter distance of the sample to the cube centre. -/
import TensorEngine.Proofs.DyckTracking.FitCross
import TensorEngine.Proofs.DyckTracking.FitCube

open MeasureTheory Finset Real

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k p : ℕ} {R : WithTop ℝ} {U : Usage C M 0}

/-- The product of two oscillations is an oscillation with the summed weights. -/
lemma Osc.mul {V₁ V₂ : ℝ} {d₁ d₂ : ℕ} {b₁ b₂ : ℕ → ℝ} {f g : Row k → ℝ} (hf : Osc V₁ d₁ b₁ f) (hg : Osc V₂ d₂ b₂ g) :
    Osc (V₁ * V₂) (d₁ + d₂) (fun j => b₁ j + b₂ j) fun u => f u * g u where
  meas := hf.meas.mul hg.meas
  nonneg := mul_nonneg hf.nonneg hg.nonneg
  weights j := add_nonneg (hf.weights j) (hg.weights j)
  growth u := by
    rw [abs_mul, pow_add]
    calc |f u| * |g u| ≤ V₁ * (1 + ‖u‖) ^ d₁ * (V₂ * (1 + ‖u‖) ^ d₂) :=
          mul_le_mul (hf.growth u) (hg.growth u) (abs_nonneg _) (by have := hf.nonneg; positivity)
      _ = _ := by ring
  osc j hj u v huv := by
    have hn : 1 ≤ 1 + ‖(u, v)‖ := le_add_of_nonneg_right (norm_nonneg _)
    have hA := hf.nonneg
    have hB := hg.nonneg
    have hu : |g u| ≤ V₂ * (1 + ‖(u, v)‖) ^ d₂ :=
      (hg.growth u).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
        (by linarith [norm_fst_le (u, v)]) d₂) hB)
    have hv : |f v| ≤ V₁ * (1 + ‖(u, v)‖) ^ d₁ :=
      (hf.growth v).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
        (by linarith [norm_snd_le (u, v)]) d₁) hA)
    have e : f u * g u - f v * g v = (f u - f v) * g u + f v * (g u - g v) := by ring
    have h1 := hf.osc j hj u v huv
    have h2 := hg.osc j hj u v huv
    have w1 := hf.weights j
    have w2 := hg.weights j
    rw [e]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul, pow_add]
    calc |f u - f v| * |g u| + |f v| * |g u - g v| ≤ V₁ * b₁ j * (1 + ‖(u, v)‖) ^ d₁ * (V₂ * (1 + ‖(u, v)‖) ^ d₂) +
          V₁ * (1 + ‖(u, v)‖) ^ d₁ * (V₂ * b₂ j * (1 + ‖(u, v)‖) ^ d₂) :=
          add_le_add (mul_le_mul h1 hu (abs_nonneg _) (by positivity)) (mul_le_mul hv h2 (abs_nonneg _) (by positivity))
      _ = _ := by ring

/-- A link's feature is an oscillation whose weights vanish off the class of the step. -/
lemma Link.feature_osc_class (h : Admissible U K) {k t : ℕ} (hk : k < K) (ht : Link U k t) :
    ∃ (V : ℝ) (d : ℕ) (w : ℕ → ℝ), 1 ≤ d ∧ Osc V d w (feature U k t 0) ∧
      ∀ j < k, U.skeleton.outputClass j ≠ U.skeleton.outputClass k → w j = 0 := by
  rcases ht with ⟨rfl, he⟩ | ho
  · refine ⟨0, 1, fun _ => 0, le_rfl, ?_, fun _ _ _ => rfl⟩
    rw [feature_first rfl]
    exact ⟨measurable_const, le_rfl, fun _ => le_rfl, fun u => by simp, fun _ _ _ _ _ => by simp⟩
  · obtain ⟨A, d, e, hA, hd, hf⟩ := Link.feature_osc (Or.inr ho) h hk
    refine ⟨A * (2 + ‖(0 : Row 0)‖) ^ e, d, touched U t, hd, hf 0, fun j hj hc => ?_⟩
    simp only [touched, ite_eq_right_iff, one_ne_zero, imp_false]
    exact fun hr => hc ((U.causal t j hr).2.trans (opp_classes ho).1)

/-- A function of the row that is an oscillation with weights vanishing off the class `a`. -/
def ClassOsc (U : Usage C M 0) (a : C) (f : Row k → ℝ) : Prop :=
  ∃ (A : ℝ) (q : ℕ) (w : ℕ → ℝ), Osc A q w f ∧ ∀ j < k, U.skeleton.outputClass j ≠ a → w j = 0

lemma ClassOsc.mul {a : C} {f g : Row k → ℝ} (hf : ClassOsc U a f) (hg : ClassOsc U a g) :
    ClassOsc U a fun u => f u * g u := by
  obtain ⟨A, q, w, hA, hw⟩ := hf
  obtain ⟨A', q', w', hA', hw'⟩ := hg
  exact ⟨A * A', q + q', fun j => w j + w' j, hA.mul hA', fun j hj hc =>
    by simp only [hw j hj hc, hw' j hj hc, add_zero]⟩

lemma ClassOsc.sq {a : C} {f : Row k → ℝ} (hf : ClassOsc U a f) : ClassOsc U a fun u => f u ^ 2 := by
  obtain ⟨A, q, w, hA, hw⟩ := hf.mul hf
  exact ⟨A, q, w, by simpa only [pow_two] using hA, hw⟩

/-- A link's feature is a test of the output class of its step. -/
lemma Link.feature_classOsc (h : Admissible U K) {k t : ℕ} (hk : k < K) (ht : Link U k t) :
    ClassOsc U (U.skeleton.outputClass k) (feature U k t 0) := by
  obtain ⟨V, d, w, -, hf, hw⟩ := ht.feature_osc_class h hk
  exact ⟨V, d, w, hf, hw⟩

/-- The gate of a step is a test of its input class. -/
lemma Admissible.gate_classOsc (h : Admissible U K) {k : ℕ} (hk : k < K) :
    ClassOsc U (U.skeleton.inputClass k) (gate₀ U k) := by
  obtain ⟨A, d, -, hg⟩ := h.gate_osc₀ hk
  exact ⟨A, d, touched U k, hg, fun j _ hc => by
    simp only [touched, ite_eq_right_iff, one_ne_zero, imp_false]
    exact fun hr => hc (U.causal k j hr).2⟩

/-- P483 (59): the Stein factor carries the input floor to the output floor. -/
lemma edgeRatio_mul_profFloor (n : PosProfile C) (k : ℕ) :
    U.edgeRatio k n * profFloor n (U.skeleton.inputClass k) = profFloor n (U.skeleton.outputClass k) := by
  have hi : (0 : ℝ) < n.val (U.skeleton.inputClass k) := Nat.cast_pos.mpr (n.property _)
  have ho : (0 : ℝ) < n.val (U.skeleton.outputClass k) := Nat.cast_pos.mpr (n.property _)
  unfold Usage.edgeRatio profFloor
  rw [← sqrt_mul (by positivity)]
  congr 1
  change (n.val (U.skeleton.inputClass k) : ℝ) / n.val (U.skeleton.outputClass k) *
    ((minDim n.val : ℝ) / n.val (U.skeleton.inputClass k)) = _
  field_simp

/-- The read-path budget of the floor span, weighed by the Stein factor, is the refocusing sum plus a floor term. -/
lemma edgeRatio_budget_le {k t : ℕ} (hk : k < K) (ht : U.Opp t k) (n : PosProfile C)
    {ρ : ℝ} (hρ : size U K n ≤ ρ) :
    U.edgeRatio k n * wbudget (floorSpan U (profFloor n) n) k t (touched U k) ≤ U.refocusSum n k t +
      (k * k * k * (1 + k * k * (ρ + 1)) ^ (2 * k)) * profFloor n (U.skeleton.outputClass k) :=
  floorSpan_return n (fl := profFloor n) (S := ρ + 1) (N := k) (fun c => (profFloor_pos n c).le)
    (by linarith [one_le_size (U := U) (k := K) (n := n)]) (fun k' hk' r hr => by
      have ho := U.mem_partners.mp hr
      have := refocusSum_le_size (U := U) (n := n) (k := K) (hk'.trans_lt hk) ho.1
      linarith [profFloor_le_one n (U.skeleton.outputClass k')]) ht le_rfl (edgeRatio_mul_profFloor n k)

namespace FitData

variable (D : FitData U p)

/-- The steps of the fitted chain are parametrised transitions; without scalars the θ-amplitudes vanish. -/
lemma psteps₀ (hJ : D.Jets K) (h : Admissible U K) (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ n, 1 ≤ D.ρ n)
    (hρ : ∀ n, size U K n ≤ D.ρ n) (hB : ∀ j, 0 ≤ D.B j) (H : Population U id D.ρ K) :
    ∀ k ≤ K, ∀ j < k, PStep U D.ρ (fitWeights U id profFloor) (chainLaw D.Mn D.Sd) D.Mn D.Sd j :=
  D.psteps hJ (fun j _ => by simpa only [thetaStar_zero, norm_zero] using Ctl.const D.ρ 0) h htt h1 hρ hB H

/-- The chain laws of the fitted chain are probability measures at every parameter of the cube. -/
lemma isProbability (hJ : D.Jets K) (h : Admissible U K) (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ n, 1 ≤ D.ρ n)
    (hρ : ∀ n, size U K n ≤ D.ρ n) (hB : ∀ j, 0 ≤ D.B j) (H : Population U id D.ρ K) {k : ℕ} (hk : k ≤ K)
    (n : PosProfile C) {x : Param p} (hx : inside x) : IsProbabilityMeasure (chainLaw D.Mn D.Sd k n x) :=
  isProbability_chainLaw n k fun j hj => ((D.psteps₀ hJ h htt h1 hρ hB H K le_rfl j (hj.trans_le hk)).bounds n hx).1

/-- A bound on the average of a test about its chain integral at the cube centre is one about its population. -/
lemma centre_close (hJ : D.Jets K) (h : Admissible U K) (htt : ∀ j < K, Link U j (D.tt j)) {k : ℕ} (hk : k ≤ K)
    (H : Population U id D.ρ K) {a : C} {f : Row k → ℝ} {X : ℝ} {n : PosProfile C} (x : Sample U K R k)
    (hx : x.i.val = n) (hb : |emp x a f - ∫ u, f u ∂chainLaw D.Mn D.Sd k n (fun _ => 1 / 2)| ≤ X) :
    |emp x a f - pop x.i f| ≤ X := by
  subst hx
  rw [D.chain_centre hJ h htt hk (fun j hj => H.steps j (hj.trans_le hk))] at hb
  exact hb

/-- A test free of the parameter and reading class `a`, through the fitted chain at a sample matching the cube. -/
theorem const_test_close (hJ : D.Jets K) (h : Admissible U K) (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ n, 1 ≤ D.ρ n)
    (hρ : ∀ n, size U K n ≤ D.ρ n) (hB : ∀ j, 0 ≤ D.B j) (H : Population U id D.ρ K) (hk : k ≤ K) (q : ℕ) (a : C)
    (κ0 : Fin p) :
    ∃ (B B₁ : ℝ) (c c₁ : ℕ) (r : ℕ → ℕ), 0 ≤ B ∧ 0 ≤ B₁ ∧ ∀ (n : PosProfile C) (A : ℝ) (w : ℕ → ℝ) (f : Row k → ℝ),
      Osc A q w f → (∀ j < k, U.skeleton.outputClass j ≠ a → w j = 0) →
      ∃ (G : ∀ j, Row j → Jet p) (v : ℕ → Mask p → ℕ → ℝ),
        (∀ j ≤ k, POsc (A * B₁ * D.ρ n ^ c₁) (r j) (v j) (G j)) ∧
        (∀ j ≤ k, ∀ a' y, inside y → Reads U a fun u => G j u a' y) ∧
        ∀ (x : Sample U K R k), x.i.val = n → ∀ (thr ε : ℕ → ℝ) (z : Param p) (d : ℝ), inside z →
          (∀ j, |z j - 1 / 2| ≤ d) → Matches D.tt D.Mn D.Sd z x → LocalGood a D.tt G thr ε x →
          (∀ j, 0 ≤ thr j + ε j) →
          |emp x a f - pop x.i f| ≤ ∑ j ∈ range k, (thr j + ε j) + p * (A * B * D.ρ n ^ c) * d := by
  have hs := D.psteps₀ hJ h htt h1 hρ hB H K le_rfl
  obtain ⟨B, B₁, c, c₁, r, hB0, hB1, T⟩ :=
    test_close (R := R) (Λ := chainLaw D.Mn D.Sd) (bw := fitWeights U id profFloor)
    h hk htt h1 (fun j hj => hs j (hj.trans_le hk))
    (fun j hj n x hx => D.isProbability hJ h htt h1 hρ hB H (hj.trans hk) n hx) (fun n x => by
      rw [chainLaw, Subsingleton.elim (0 : Row 0) Fin.elim0])
    (fun n k' j hj => floorSpan_class U hj) q a
  refine ⟨B, B₁, c, c₁, r, hB0, hB1, fun n A w f hf hw => ?_⟩
  have hF := hf.affine_one κ0
  obtain ⟨G, v, -, hG, hR, T'⟩ := T n A (fun _ => w) _ hF (fun _ j hj hc => hw j hj hc)
  refine ⟨G, v, hG, hR, fun x hx thr ε z d hz hd hm hg hη => D.centre_close hJ h htt hk H x hx ?_⟩
  have := T' x hx thr ε z (fun _ => 1 / 2) d hz (fun _ => ⟨by norm_num, by norm_num⟩) hm hd hg hη
  simpa only [affJ_base, zero_mul, add_zero, mul_one] using this

/-- The coordinate of a first use times a parameter-free test of its class, through the fitted chain at the centre. -/
theorem cross_test_close (hJ : D.Jets K) (h : Admissible U K) (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ n, 1 ≤ D.ρ n)
    (hρ : ∀ n, size U K n ≤ D.ρ n) (hB : ∀ j, 0 ≤ D.B j) (H : Population U id D.ρ K) (hk : k ≤ K) (q : ℕ) (a : C)
    (κ0 : Fin p) :
    ∃ (B B₁ : ℝ) (c c₁ : ℕ) (r : ℕ → ℕ), 0 ≤ B ∧ 0 ≤ B₁ ∧ ∀ (n : PosProfile C) (t : ℕ), t < k → U.partners t = ∅ →
      U.skeleton.outputClass t = a → ∀ (A : ℝ) (w : ℕ → ℝ) (f : Row k → ℝ), Osc A q w f →
      (∀ j < k, U.skeleton.outputClass j ≠ a → w j = 0) →
      ∃ (G : ∀ j, Row j → Jet p) (v : ℕ → Mask p → ℕ → ℝ),
        (∀ j ≤ k, POsc (A * B₁ * D.ρ n ^ c₁) (r j) (v j) (G j)) ∧
        (∀ j ≤ k, ∀ a' y, inside y → Reads U a fun u => G j u a' y) ∧
        ∀ (x : Sample U K R k), x.i.val = n → ∀ (thr ε : ℕ → ℝ) (z : Param p) (d : ℝ), inside z →
          (∀ j, |z j - 1 / 2| ≤ d) → Matches D.tt D.Mn D.Sd z x → LocalGood a D.tt G thr ε x →
          (∀ j, 0 ≤ thr j + ε j) →
          |emp x a (tag t f) - pop x.i (tag t f)| ≤ ∑ j ∈ range k, (thr j + ε j) +
            p * (B * D.ρ n ^ c * A * wbudget (fitWeights U id profFloor n) k t w) * d := by
  have hs := D.psteps₀ hJ h htt h1 hρ hB H K le_rfl
  obtain ⟨B, B₁, c, c₁, r, hB0, hB1, T⟩ := test_cross (R := R) (Λ := chainLaw D.Mn D.Sd)
    (bw := fitWeights U id profFloor) h hk htt h1 (fun j hj => hs j (hj.trans_le hk))
    (fun j hj n x hx => D.isProbability hJ h htt h1 hρ hB H (hj.trans hk) n hx) (fun n x => by
      rw [chainLaw, Subsingleton.elim (0 : Row 0) Fin.elim0])
    (fun n k' j hj => floorSpan_class U hj) q a
  refine ⟨B, B₁, c, c₁, r, hB0, hB1, fun n t htk hu hta A w f hf hw => ?_⟩
  have hF := hf.affine_one κ0
  obtain ⟨G, v, hG, hR, T'⟩ := T n t htk hu hta A w _ hF (fun j hj hc => hw j hj hc)
  refine ⟨G, v, hG, hR, fun x hx thr ε z d hz hd hm hg hη => D.centre_close hJ h htt hk H x hx ?_⟩
  have := T' x hx thr ε z (fun _ => 1 / 2) d hz (fun _ => ⟨by norm_num, by norm_num⟩) hm hd hg hη
  simpa only [tag, affJ_base, zero_mul, add_zero, mul_one] using this

end FitData

end TensorEngine.DyckTracking
