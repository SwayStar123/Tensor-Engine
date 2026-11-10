import TensorEngine.Proofs.DepthRay.Basic
import TensorEngine.Proofs.DepthRay.StreamScale
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.Programs.Stability.Basic
import TensorEngine.Proofs.Programs.Stability.Tail

/-! The Euler iterates `qseq` of q' = c² F(q) and the discrete Gronwall comparison of a perturbed path with them. -/

set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

open scoped ENNReal

noncomputable section

namespace TensorEngine.DepthRay

open Programs (Idx stdG matsLaw)
open Programs.Stab (ms_nonneg)

/-- The Euler recursion q_{l+1} = q_l + c² F(q_l). -/
def qseq (c : ℝ) (F : ℝ → ℝ) (q0 : ℝ) : ℕ → ℝ
  | 0 => q0
  | l + 1 => qseq c F q0 l + c ^ 2 * F (qseq c F q0 l)

lemma le_qseq {c : ℝ} {F : ℝ → ℝ} (hF0 : ∀ M, 0 ≤ F M) (q0 : ℝ) (l : ℕ) : q0 ≤ qseq c F q0 l := by
  induction l with
  | zero => exact le_rfl
  | succ l ih =>
    have := mul_nonneg (sq_nonneg c) (hF0 (qseq c F q0 l))
    simp only [qseq]
    linarith

section Euler

variable {c0 Y Λ m : ℝ} {F : ℝ → ℝ} {q : ℝ → ℝ}

lemma lip_sub (hΛ : 0 ≤ Λ) (hFL : LipschitzOnWith (Real.toNNReal Λ) F (Set.Ici m)) {a b : ℝ} (ha : m ≤ a)
    (hb : m ≤ b) : |F a - F b| ≤ Λ * |a - b| := by
  have := hFL.dist_le_mul a ha b hb
  simpa [Real.dist_eq, Real.coe_toNNReal _ hΛ] using this

lemma q_ge (hF0 : ∀ M, 0 ≤ F M) (hqm : m ≤ q 0)
    (hq : ∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivWithinAt q (c0 ^ 2 * F (q t)) (Set.Icc 0 1) t) :
    ∀ t ∈ Set.Icc (0 : ℝ) 1, m ≤ q t := by
  have hqmono : MonotoneOn q (Set.Icc 0 1) := by
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc 0 1) ?_ (f' := fun t => c0 ^ 2 * F (q t))
      (fun t ht => ?_) (fun t _ => mul_nonneg (sq_nonneg _) (hF0 _))
    · exact fun t ht => (hq t ht).continuousWithinAt
    · exact (hq t (interior_subset ht)).mono interior_subset
  exact fun t ht => hqm.trans (hqmono ⟨le_rfl, zero_le_one⟩ ht ht.1)

/-- One Euler step on [a, b] ⊆ [0, 1] is exact up to c₀⁴ΛY (b − a)². -/
lemma euler_step (hΛ : 0 ≤ Λ) (hF0 : ∀ M, 0 ≤ F M) (hFY : ∀ M, F M ≤ Y)
    (hFL : LipschitzOnWith (Real.toNNReal Λ) F (Set.Ici m)) (hqm : m ≤ q 0)
    (hq : ∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivWithinAt q (c0 ^ 2 * F (q t)) (Set.Icc 0 1) t)
    {a b : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) (hb : b ≤ 1) :
    |q b - q a - c0 ^ 2 * (b - a) * F (q a)| ≤ c0 ^ 4 * Λ * Y * (b - a) ^ 2 := by
  have hY : 0 ≤ Y := (hF0 0).trans (hFY 0)
  have hqm' := q_ge hF0 hqm hq
  -- q is c₀²Y-Lipschitz on [0, 1]
  have hlip : ∀ s ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1, |q t - q s| ≤ c0 ^ 2 * Y * |t - s| := by
    intro s hs t ht
    have := (convex_Icc (0 : ℝ) 1).norm_image_sub_le_of_norm_hasDerivWithin_le (f := q)
      (f' := fun t => c0 ^ 2 * F (q t)) (C := c0 ^ 2 * Y) (fun t ht => hq t ht)
      (fun t _ => by
        rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (sq_nonneg _) (hF0 _))]
        exact mul_le_mul_of_nonneg_left (hFY _) (sq_nonneg _)) hs ht
    simpa [Real.norm_eq_abs] using this
  have ha1 : a ∈ Set.Icc (0 : ℝ) 1 := ⟨ha, hab.trans hb⟩
  have hI : Set.Icc a b ⊆ Set.Icc (0 : ℝ) 1 := Set.Icc_subset_Icc ha hb
  set φ : ℝ → ℝ := fun t => q t - c0 ^ 2 * (t - a) * F (q a) with hφ
  have hφd : ∀ t ∈ Set.Icc a b, HasDerivWithinAt φ (c0 ^ 2 * (F (q t) - F (q a))) (Set.Icc a b) t := by
    intro t ht
    have h1 := (hq t (hI ht)).mono hI
    have h2 : HasDerivWithinAt (fun t : ℝ => c0 ^ 2 * (t - a) * F (q a)) (c0 ^ 2 * F (q a)) (Set.Icc a b) t := by
      have := (((hasDerivAt_id t).sub_const a).const_mul (c0 ^ 2)).mul_const (F (q a))
      simpa using this.hasDerivWithinAt
    have := h1.sub h2
    convert this using 1
    ring
  have hbound := (convex_Icc a b).norm_image_sub_le_of_norm_hasDerivWithin_le (f := φ)
    (f' := fun t => c0 ^ 2 * (F (q t) - F (q a))) (C := c0 ^ 4 * Λ * Y * (b - a)) hφd (fun t ht => by
      have h1 := lip_sub hΛ hFL (hqm' t (hI ht)) (hqm' a ha1)
      have h2 := hlip a ha1 t (hI ht)
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (sq_nonneg c0)]
      have hta : |t - a| ≤ b - a := by
        rw [abs_of_nonneg (by linarith [ht.1])]
        linarith [ht.2]
      calc c0 ^ 2 * |F (q t) - F (q a)| ≤ c0 ^ 2 * (Λ * |q t - q a|) := by gcongr
        _ ≤ c0 ^ 2 * (Λ * (c0 ^ 2 * Y * (b - a))) := by
            gcongr
            exact h2.trans (by gcongr)
        _ = _ := by ring) (Set.left_mem_Icc.2 hab) (Set.right_mem_Icc.2 hab)
  simp only [hφ, Real.norm_eq_abs] at hbound
  have e : q b - c0 ^ 2 * (b - a) * F (q a) - (q a - c0 ^ 2 * (a - a) * F (q a)) =
      q b - q a - c0 ^ 2 * (b - a) * F (q a) := by ring
  rw [e, abs_of_nonneg (by linarith : 0 ≤ b - a)] at hbound
  calc _ ≤ _ := hbound
    _ = _ := by ring

/-- The Euler iterates track the ODE solution on the ray c = c₀/√L: error ≤ c₀⁴ΛY e^{c₀²Λ}/L. -/
theorem qseq_euler {L : ℕ} (hL : 0 < L) (hΛ : 0 ≤ Λ) (F : ℝ → ℝ) (hF0 : ∀ M, 0 ≤ F M) (hFY : ∀ M, F M ≤ Y)
    (hFL : LipschitzOnWith (Real.toNNReal Λ) F (Set.Ici m)) {q : ℝ → ℝ} (hqm : m ≤ q 0)
    (hq : ∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivWithinAt q (c0 ^ 2 * F (q t)) (Set.Icc 0 1) t) :
    ∀ l ≤ L, |qseq (c0 / Real.sqrt L) F (q 0) l - q (l / L)| ≤ c0 ^ 4 * Λ * Y * Real.exp (c0 ^ 2 * Λ) / L := by
  have hL' : (0 : ℝ) < L := by exact_mod_cast hL
  have hc : (c0 / Real.sqrt L) ^ 2 = c0 ^ 2 / L := by rw [div_pow, Real.sq_sqrt hL'.le]
  have hY : 0 ≤ Y := (hF0 0).trans (hFY 0)
  set a : ℝ := c0 ^ 2 * Λ / L with ha
  set τ : ℝ := c0 ^ 4 * Λ * Y / L ^ 2 with hτ
  have ha0 : 0 ≤ a := by positivity
  have hτ0 : 0 ≤ τ := by positivity
  have key : ∀ l ≤ L, |qseq (c0 / Real.sqrt L) F (q 0) l - q (l / L)| ≤ τ * l * (1 + a) ^ l := by
    intro l
    induction l with
    | zero => intro _; simp [qseq]
    | succ l ih =>
      intro hl
      have ih' := ih (by omega)
      have hlL : (l : ℝ) / L ≤ ((l + 1 : ℕ) : ℝ) / L := by gcongr; linarith
      have hst := euler_step hΛ hF0 hFY hFL hqm hq (a := (l : ℝ) / L) (b := ((l + 1 : ℕ) : ℝ) / L)
        (by positivity) hlL (by rw [div_le_one hL']; exact_mod_cast hl)
      have hba : ((l + 1 : ℕ) : ℝ) / L - l / L = 1 / L := by
        rw [← sub_div]
        push_cast
        ring_nf
      rw [hba] at hst
      have hmem : (l : ℝ) / L ∈ Set.Icc (0 : ℝ) 1 := ⟨by positivity, by
        rw [div_le_one hL']; exact_mod_cast (by omega : l ≤ L)⟩
      have hs : m ≤ qseq (c0 / Real.sqrt L) F (q 0) l := hqm.trans (le_qseq hF0 _ l)
      have hr := q_ge hF0 hqm hq _ hmem
      have hF := lip_sub hΛ hFL hs hr
      set s := qseq (c0 / Real.sqrt L) F (q 0) l with hs'
      have e : qseq (c0 / Real.sqrt L) F (q 0) (l + 1) - q (((l + 1 : ℕ) : ℝ) / L)
          = (s - q (l / L)) + c0 ^ 2 / L * (F s - F (q (l / L)))
            - (q (((l + 1 : ℕ) : ℝ) / L) - q (l / L) - c0 ^ 2 * (1 / L) * F (q (l / L))) := by
        simp only [qseq, hc, ← hs']
        ring
      have h1 : |c0 ^ 2 / L * (F s - F (q (l / L)))| ≤ c0 ^ 2 / L * (Λ * |s - q (l / L)|) := by
        rw [abs_mul, abs_of_nonneg (by positivity)]
        gcongr
      have h2 : |q (((l + 1 : ℕ) : ℝ) / L) - q (l / L) - c0 ^ 2 * (1 / L) * F (q (l / L))| ≤ τ := by
        refine hst.trans (le_of_eq ?_)
        rw [hτ]
        field_simp
      have h3 : (1 : ℝ) ≤ (1 + a) ^ (l + 1) := one_le_pow₀ (by linarith)
      rw [e]
      calc _ ≤ |s - q (l / L)| + |c0 ^ 2 / L * (F s - F (q (l / L)))|
              + |q (((l + 1 : ℕ) : ℝ) / L) - q (l / L) - c0 ^ 2 * (1 / L) * F (q (l / L))| := by
            refine (abs_sub _ _).trans ?_
            gcongr
            exact abs_add_le _ _
        _ ≤ (1 + a) * (τ * l * (1 + a) ^ l) + τ := by
            have : c0 ^ 2 / L * (Λ * |s - q (l / L)|) = a * |s - q (l / L)| := by rw [ha]; ring
            nlinarith [ih', h1, h2, abs_nonneg (s - q (l / L))]
        _ ≤ τ * ((l + 1 : ℕ) : ℝ) * (1 + a) ^ (l + 1) := by
            push_cast
            rw [pow_succ] at h3 ⊢
            nlinarith [mul_nonneg hτ0 (sub_nonneg.2 h3)]
  intro l hl
  have hl' : (l : ℝ) ≤ L := by exact_mod_cast hl
  have h1 : (1 + a) ^ l ≤ Real.exp (c0 ^ 2 * Λ) := by
    calc (1 + a) ^ l ≤ (Real.exp a) ^ l := by
          gcongr
          linarith [Real.add_one_le_exp a]
      _ = Real.exp (l * a) := by rw [← Real.exp_nat_mul]
      _ ≤ Real.exp (c0 ^ 2 * Λ) := by
          apply Real.exp_le_exp.2
          have : (l : ℝ) * a ≤ L * a := by gcongr
          calc _ ≤ (L : ℝ) * a := this
            _ = c0 ^ 2 * Λ := by rw [ha]; field_simp
  calc _ ≤ τ * l * (1 + a) ^ l := key l hl
    _ ≤ τ * L * Real.exp (c0 ^ 2 * Λ) := by gcongr
    _ = _ := by rw [hτ]; field_simp

end Euler


section Path

variable {F : ℝ → ℝ} {Λ m c T : ℝ} {Ms N : ℕ → ℝ}

/-- Discrete Gronwall for Ms_{l+1} = Ms_l + c² F(Ms_l) + (N_{l+1} − N_l) against the Euler iterates:
    while Ms stays in [m, ∞) and |N| ≤ T, the deviation is at most (1 + c²Λ)^l T. -/
lemma path_gronwall (hΛ : 0 ≤ Λ) (hFL : LipschitzOnWith (Real.toNNReal Λ) F (Set.Ici m)) (hF0 : ∀ M, 0 ≤ F M)
    (hm0 : m ≤ Ms 0) (hrec : ∀ l, Ms (l + 1) = Ms l + c ^ 2 * F (Ms l) + (N (l + 1) - N l)) (hN0 : N 0 = 0) :
    ∀ j, (∀ k < j, m ≤ Ms k) → (∀ i ≤ j, |N i| ≤ T) →
      |Ms j - qseq c F (Ms 0) j| ≤ (1 + c ^ 2 * Λ) ^ j * T
        ∧ |Ms j - qseq c F (Ms 0) j - N j| ≤ ((1 + c ^ 2 * Λ) ^ j - 1) * T := by
  intro j
  induction j with
  | zero =>
    intro _ hN
    have := (abs_nonneg _).trans (hN 0 le_rfl)
    simp [qseq, hN0, this]
  | succ j ih =>
    intro hM hN
    obtain ⟨he, hd⟩ := ih (fun k hk => hM k (by omega)) (fun i hi => hN i (by omega))
    set a := c ^ 2 * Λ with ha
    have ha0 : 0 ≤ a := by positivity
    have hT : 0 ≤ T := (abs_nonneg _).trans (hN 0 (by omega))
    have hqm : m ≤ qseq c F (Ms 0) j := hm0.trans (le_qseq hF0 _ j)
    have hF := lip_sub hΛ hFL (hM j (by omega)) hqm
    have hrec' : Ms (j + 1) - qseq c F (Ms 0) (j + 1) - N (j + 1)
        = (Ms j - qseq c F (Ms 0) j - N j) + c ^ 2 * (F (Ms j) - F (qseq c F (Ms 0) j)) := by
      simp only [qseq]
      rw [hrec j]
      ring
    have h1 : |c ^ 2 * (F (Ms j) - F (qseq c F (Ms 0) j))| ≤ a * ((1 + a) ^ j * T) := by
      rw [abs_mul, abs_of_nonneg (sq_nonneg c)]
      calc c ^ 2 * |F (Ms j) - F (qseq c F (Ms 0) j)| ≤ c ^ 2 * (Λ * |Ms j - qseq c F (Ms 0) j|) := by gcongr
        _ ≤ c ^ 2 * (Λ * ((1 + a) ^ j * T)) := by gcongr
        _ = a * ((1 + a) ^ j * T) := by rw [ha]; ring
    have hd' : |Ms (j + 1) - qseq c F (Ms 0) (j + 1) - N (j + 1)| ≤ ((1 + a) ^ (j + 1) - 1) * T := by
      rw [hrec']
      calc _ ≤ |Ms j - qseq c F (Ms 0) j - N j| + |c ^ 2 * (F (Ms j) - F (qseq c F (Ms 0) j))| := abs_add_le _ _
        _ ≤ ((1 + a) ^ j - 1) * T + a * ((1 + a) ^ j * T) := add_le_add hd h1
        _ = _ := by ring
    refine ⟨?_, hd'⟩
    calc |Ms (j + 1) - qseq c F (Ms 0) (j + 1)|
        = |(Ms (j + 1) - qseq c F (Ms 0) (j + 1) - N (j + 1)) + N (j + 1)| := by ring_nf
      _ ≤ |Ms (j + 1) - qseq c F (Ms 0) (j + 1) - N (j + 1)| + |N (j + 1)| := abs_add_le _ _
      _ ≤ ((1 + a) ^ (j + 1) - 1) * T + T := add_le_add hd' (hN _ le_rfl)
      _ = (1 + a) ^ (j + 1) * T := by ring

lemma pow_le_exp_LΛ {L : ℕ} (hΛ : 0 ≤ Λ) {l : ℕ} (hl : l ≤ L) : (1 + c ^ 2 * Λ) ^ l ≤ Real.exp (c ^ 2 * L * Λ) := by
  have ha : 0 ≤ c ^ 2 * Λ := by positivity
  calc (1 + c ^ 2 * Λ) ^ l ≤ (Real.exp (c ^ 2 * Λ)) ^ l := by
        gcongr
        linarith [Real.add_one_le_exp (c ^ 2 * Λ)]
    _ = Real.exp (l * (c ^ 2 * Λ)) := by rw [← Real.exp_nat_mul]
    _ ≤ Real.exp (c ^ 2 * L * Λ) := by
        apply Real.exp_le_exp.2
        have : (l : ℝ) ≤ L := by exact_mod_cast hl
        nlinarith [mul_le_mul_of_nonneg_right this ha]

/-- While |N| ≤ T on [0, L] with e^{c²LΛ} T < Ms 0 − m, Ms stays above m, within e^{c²LΛ} T of the Euler iterates. -/
lemma path_boot {L : ℕ} (hΛ : 0 ≤ Λ) (hFL : LipschitzOnWith (Real.toNNReal Λ) F (Set.Ici m)) (hF0 : ∀ M, 0 ≤ F M)
    (hrec : ∀ l, Ms (l + 1) = Ms l + c ^ 2 * F (Ms l) + (N (l + 1) - N l)) (hN0 : N 0 = 0)
    (hN : ∀ i ≤ L, |N i| ≤ T) (hgap : Real.exp (c ^ 2 * L * Λ) * T < Ms 0 - m) :
    ∀ l ≤ L, m ≤ Ms l ∧ |Ms l - qseq c F (Ms 0) l| ≤ Real.exp (c ^ 2 * L * Λ) * T := by
  have hT : 0 ≤ T := (abs_nonneg _).trans (hN 0 (Nat.zero_le _))
  have hm0 : m ≤ Ms 0 := by
    have := Real.exp_pos (c ^ 2 * L * Λ)
    nlinarith [mul_nonneg this.le hT]
  have key : ∀ l, l ≤ L → ∀ k < l, m ≤ Ms k := by
    intro l
    induction l using Nat.strong_induction_on with
    | _ l ih =>
      intro hl k hk
      have hb := path_gronwall hΛ hFL hF0 hm0 hrec hN0 k (fun k' hk' => ih k hk (by omega) k' hk')
        (fun i hi => hN i (by omega))
      have h1 : (1 + c ^ 2 * Λ) ^ k * T ≤ Real.exp (c ^ 2 * L * Λ) * T :=
        mul_le_mul_of_nonneg_right (pow_le_exp_LΛ hΛ (by omega)) hT
      have h2 := le_qseq hF0 (Ms 0) (c := c) k
      have := (abs_le.1 hb.1).1
      linarith
  intro l hl
  have hm : ∀ k < l, m ≤ Ms k := key l hl
  have hb := path_gronwall hΛ hFL hF0 hm0 hrec hN0 l hm (fun i hi => hN i (by omega))
  have h1 : (1 + c ^ 2 * Λ) ^ l * T ≤ Real.exp (c ^ 2 * L * Λ) * T :=
    mul_le_mul_of_nonneg_right (pow_le_exp_LΛ hΛ hl) hT
  refine ⟨?_, hb.1.trans h1⟩
  have h2 := le_qseq hF0 (Ms 0) (c := c) l
  have := (abs_le.1 (hb.1.trans h1)).1
  linarith

end Path

end TensorEngine.DepthRay
