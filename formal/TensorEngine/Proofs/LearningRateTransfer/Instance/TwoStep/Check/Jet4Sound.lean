import TensorEngine.Proofs.Core.Program
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Check.Jet4

/-! Soundness of the interval 4-jets: over an input interval, the jet of every slot encloses the value and the Taylor
coefficients f′, f″/2, f‴/6, f⁗/24 of the real function the slot denotes, which has these derivatives there; in x for
`jet4Ops`, and in x and in y (the parameter after the box) for `jxyOps`. -/

open TensorEngine.Ops

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance.TwoStep.Check

open TensorEngine.Core.Interval

/-- Componentwise membership. -/
abbrev J4.Mem (A : J4) (a₀ a₁ a₂ a₃ a₄ : ℝ) : Prop :=
  A.v.Mem a₀ ∧ A.d1.Mem a₁ ∧ A.d2.Mem a₂ ∧ A.d3.Mem a₃ ∧ A.d4.Mem a₄

/-- A encloses f and normalised derivatives c₁, …, c₄ of f (c_k = f^(k)/k!) at every t of T. -/
def Jet4Rel (T : ℝ → Prop) (f : ℝ → ℝ) (A : J4) : Prop :=
  ∃ c₁ c₂ c₃ c₄ : ℝ → ℝ, ∀ t, T t → A.Mem (f t) (c₁ t) (c₂ t) (c₃ t) (c₄ t) ∧ HasDerivAt f (c₁ t) t ∧
    HasDerivAt c₁ (2 * c₂ t) t ∧ HasDerivAt c₂ (3 * c₃ t) t ∧ HasDerivAt c₃ (4 * c₄ t) t

namespace Jet4Rel

variable {T : ℝ → Prop} {f g : ℝ → ℝ} {A B : J4}

lemma isZero_eq {I : Ival} {x : ℝ} (h : J4.isZero I = true) (hx : I.Mem x) : x = 0 := by
  simp only [J4.isZero, Bool.and_eq_true, Ival.nonneg_iff] at h
  have hp : (0 : ℝ) < 2 ^ P := Ival.two_pow_pos P
  have c1 : (0 : ℝ) ≤ I.lo := by exact_mod_cast h.1
  have c2 : (I.hi : ℝ) ≤ 0 := by exact_mod_cast (neg_nonneg.mp h.2)
  exact le_antisymm (hx.2.trans (div_nonpos_of_nonpos_of_nonneg c2 hp.le)) ((div_nonneg c1 hp.le).trans hx.1)

lemma derivs_zero {a₁ a₂ a₃ a₄ : ℝ} (h : A.isConst = true) (h₁ : A.d1.Mem a₁) (h₂ : A.d2.Mem a₂)
    (h₃ : A.d3.Mem a₃) (h₄ : A.d4.Mem a₄) : a₁ = 0 ∧ a₂ = 0 ∧ a₃ = 0 ∧ a₄ = 0 := by
  simp only [J4.isConst, Bool.and_eq_true] at h
  exact ⟨isZero_eq h.1.1.1 h₁, isZero_eq h.1.1.2 h₂, isZero_eq h.1.2 h₃, isZero_eq h.2 h₄⟩

lemma mem_two {I : Ival} {x : ℝ} (h : I.Mem x) : (I.mulNat 2).Mem (x * 2) := by
  simpa using Ival.memAt_mulNat h 2

lemma mem_three {I : Ival} {x : ℝ} (h : I.Mem x) : (I.mulNat 3).Mem (x * 3) := by
  simpa using Ival.memAt_mulNat h 3

lemma mem_five {I : Ival} {x : ℝ} (h : I.Mem x) : (I.mulNat 5).Mem (x * 5) := by
  simpa using Ival.memAt_mulNat h 5

/-- The constant 0 has derivative k · 0. -/
lemma hasDerivAt_zero (k t : ℝ) : HasDerivAt (fun _ : ℝ => (0 : ℝ)) (k * 0) t := by
  simpa using hasDerivAt_const t (0 : ℝ)

lemma const {c : ℝ} {C : Ival} (h : C.Mem c) : Jet4Rel T (fun _ => c) (J4.const C) :=
  ⟨fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0, fun t _ => ⟨⟨h, Ival.mem_zero, Ival.mem_zero, Ival.mem_zero,
    Ival.mem_zero⟩, hasDerivAt_const _ _, hasDerivAt_zero 2 t, hasDerivAt_zero 3 t, hasDerivAt_zero 4 t⟩⟩

lemma seed {X : Ival} : Jet4Rel X.Mem id ⟨X, Ival.one, Ival.zero, Ival.zero, Ival.zero⟩ :=
  ⟨fun _ => 1, fun _ => 0, fun _ => 0, fun _ => 0, fun t ht => ⟨⟨ht, Ival.mem_one, Ival.mem_zero, Ival.mem_zero,
    Ival.mem_zero⟩, hasDerivAt_id t, by simpa using hasDerivAt_const t (1 : ℝ),
    hasDerivAt_zero 3 t, hasDerivAt_zero 4 t⟩⟩

lemma add (hA : Jet4Rel T f A) (hB : Jet4Rel T g B) :
    Jet4Rel T (fun t => f t + g t) ⟨A.v.add B.v, A.d1.add B.d1, A.d2.add B.d2, A.d3.add B.d3, A.d4.add B.d4⟩ := by
  obtain ⟨a₁, a₂, a₃, a₄, ha⟩ := hA
  obtain ⟨b₁, b₂, b₃, b₄, hb⟩ := hB
  refine ⟨fun t => a₁ t + b₁ t, fun t => a₂ t + b₂ t, fun t => a₃ t + b₃ t, fun t => a₄ t + b₄ t, fun t ht => ?_⟩
  obtain ⟨⟨m₀, m₁, m₂, m₃, m₄⟩, d₀, d₁, d₂, d₃⟩ := ha t ht
  obtain ⟨⟨n₀, n₁, n₂, n₃, n₄⟩, e₀, e₁, e₂, e₃⟩ := hb t ht
  exact ⟨⟨Ival.memAt_add m₀ n₀, Ival.memAt_add m₁ n₁, Ival.memAt_add m₂ n₂, Ival.memAt_add m₃ n₃,
    Ival.memAt_add m₄ n₄⟩, d₀.add e₀, (d₁.add e₁).congr_deriv (by ring), (d₂.add e₂).congr_deriv (by ring),
    (d₃.add e₃).congr_deriv (by ring)⟩

lemma neg (hA : Jet4Rel T f A) : Jet4Rel T (fun t => -f t) ⟨A.v.neg, A.d1.neg, A.d2.neg, A.d3.neg, A.d4.neg⟩ := by
  obtain ⟨a₁, a₂, a₃, a₄, ha⟩ := hA
  refine ⟨fun t => -a₁ t, fun t => -a₂ t, fun t => -a₃ t, fun t => -a₄ t, fun t ht => ?_⟩
  obtain ⟨⟨m₀, m₁, m₂, m₃, m₄⟩, d₀, d₁, d₂, d₃⟩ := ha t ht
  exact ⟨⟨Ival.memAt_neg m₀, Ival.memAt_neg m₁, Ival.memAt_neg m₂, Ival.memAt_neg m₃, Ival.memAt_neg m₄⟩, d₀.neg,
    d₁.neg.congr_deriv (by ring), d₂.neg.congr_deriv (by ring), d₃.neg.congr_deriv (by ring)⟩

lemma sub (hA : Jet4Rel T f A) (hB : Jet4Rel T g B) :
    Jet4Rel T (fun t => f t - g t) ⟨A.v.sub B.v, A.d1.sub B.d1, A.d2.sub B.d2, A.d3.sub B.d3, A.d4.sub B.d4⟩ := by
  obtain ⟨a₁, a₂, a₃, a₄, ha⟩ := hA
  obtain ⟨b₁, b₂, b₃, b₄, hb⟩ := hB
  refine ⟨fun t => a₁ t - b₁ t, fun t => a₂ t - b₂ t, fun t => a₃ t - b₃ t, fun t => a₄ t - b₄ t, fun t ht => ?_⟩
  obtain ⟨⟨m₀, m₁, m₂, m₃, m₄⟩, d₀, d₁, d₂, d₃⟩ := ha t ht
  obtain ⟨⟨n₀, n₁, n₂, n₃, n₄⟩, e₀, e₁, e₂, e₃⟩ := hb t ht
  exact ⟨⟨Ival.memAt_sub m₀ n₀, Ival.memAt_sub m₁ n₁, Ival.memAt_sub m₂ n₂, Ival.memAt_sub m₃ n₃,
    Ival.memAt_sub m₄ n₄⟩, d₀.sub e₀, (d₁.sub e₁).congr_deriv (by ring), (d₂.sub e₂).congr_deriv (by ring),
    (d₃.sub e₃).congr_deriv (by ring)⟩

/-- Leibniz's rule: the Taylor coefficients of a product are the Cauchy products. -/
lemma mul (hA : Jet4Rel T f A) (hB : Jet4Rel T g B) : Jet4Rel T (fun t => f t * g t) (A.mul B) := by
  obtain ⟨a₁, a₂, a₃, a₄, ha⟩ := hA
  obtain ⟨b₁, b₂, b₃, b₄, hb⟩ := hB
  refine ⟨fun t => f t * b₁ t + a₁ t * g t, fun t => f t * b₂ t + a₁ t * b₁ t + a₂ t * g t,
    fun t => f t * b₃ t + a₁ t * b₂ t + a₂ t * b₁ t + a₃ t * g t,
    fun t => f t * b₄ t + a₁ t * b₃ t + a₂ t * b₂ t + a₃ t * b₁ t + a₄ t * g t, fun t ht => ?_⟩
  obtain ⟨⟨m₀, m₁, m₂, m₃, m₄⟩, d₀, d₁, d₂, d₃⟩ := ha t ht
  obtain ⟨⟨n₀, n₁, n₂, n₃, n₄⟩, e₀, e₁, e₂, e₃⟩ := hb t ht
  refine ⟨?_, (d₀.mul e₀).congr_deriv (by ring), ((d₀.mul e₁).add (d₁.mul e₀)).congr_deriv (by ring),
    (((d₀.mul e₂).add (d₁.mul e₁)).add (d₂.mul e₀)).congr_deriv (by ring),
    ((((d₀.mul e₃).add (d₁.mul e₂)).add (d₂.mul e₁)).add (d₃.mul e₀)).congr_deriv (by ring)⟩
  cases hAc : A.isConst
  · cases hBc : B.isConst
    · simpa only [J4.mul, hAc, hBc, Bool.cond_false] using ⟨Ival.mem_mul m₀ n₀,
        Ival.memAt_add (Ival.mem_mul m₀ n₁) (Ival.mem_mul m₁ n₀),
        Ival.memAt_add (Ival.memAt_add (Ival.mem_mul m₀ n₂) (Ival.mem_mul m₁ n₁)) (Ival.mem_mul m₂ n₀),
        Ival.memAt_add (Ival.memAt_add (Ival.memAt_add (Ival.mem_mul m₀ n₃) (Ival.mem_mul m₁ n₂))
          (Ival.mem_mul m₂ n₁)) (Ival.mem_mul m₃ n₀),
        Ival.memAt_add (Ival.memAt_add (Ival.memAt_add (Ival.memAt_add (Ival.mem_mul m₀ n₄)
          (Ival.mem_mul m₁ n₃)) (Ival.mem_mul m₂ n₂)) (Ival.mem_mul m₃ n₁)) (Ival.mem_mul m₄ n₀)⟩
    · obtain ⟨z₁, z₂, z₃, z₄⟩ := derivs_zero hBc n₁ n₂ n₃ n₄
      simpa only [J4.mul, hAc, hBc, Bool.cond_false, Bool.cond_true, z₁, z₂, z₃, z₄, mul_zero, zero_add] using
        ⟨Ival.mem_mul m₀ n₀, Ival.mem_mul m₁ n₀, Ival.mem_mul m₂ n₀, Ival.mem_mul m₃ n₀, Ival.mem_mul m₄ n₀⟩
  · obtain ⟨z₁, z₂, z₃, z₄⟩ := derivs_zero hAc m₁ m₂ m₃ m₄
    simpa only [J4.mul, hAc, Bool.cond_true, z₁, z₂, z₃, z₄, zero_mul, add_zero] using
      ⟨Ival.mem_mul m₀ n₀, Ival.mem_mul m₀ n₁, Ival.mem_mul m₀ n₂, Ival.mem_mul m₀ n₃, Ival.mem_mul m₀ n₄⟩

lemma sq (hA : Jet4Rel T f A) : Jet4Rel T (fun t => f t ^ 2) A.sq := by
  obtain ⟨a₁, a₂, a₃, a₄, ha⟩ := hA
  refine ⟨fun t => f t * a₁ t * 2, fun t => f t * a₂ t * 2 + a₁ t ^ 2, fun t => (f t * a₃ t + a₁ t * a₂ t) * 2,
    fun t => (f t * a₄ t + a₁ t * a₃ t) * 2 + a₂ t ^ 2, fun t ht => ?_⟩
  obtain ⟨⟨m₀, m₁, m₂, m₃, m₄⟩, d₀, d₁, d₂, d₃⟩ := ha t ht
  refine ⟨⟨Ival.mem_sq m₀, mem_two (Ival.mem_mul m₀ m₁),
    Ival.memAt_add (mem_two (Ival.mem_mul m₀ m₂)) (Ival.mem_sq m₁),
    mem_two (Ival.memAt_add (Ival.mem_mul m₀ m₃) (Ival.mem_mul m₁ m₂)),
    Ival.memAt_add (mem_two (Ival.memAt_add (Ival.mem_mul m₀ m₄) (Ival.mem_mul m₁ m₃))) (Ival.mem_sq m₂)⟩,
    (d₀.fun_pow 2).congr_deriv (by ring),
    ((d₀.mul d₁).mul_const 2).congr_deriv (by ring),
    (((d₀.mul d₂).mul_const 2).add (d₁.fun_pow 2)).congr_deriv (by ring),
    (((d₀.mul d₃).add (d₁.mul d₂)).mul_const 2).congr_deriv (by ring)⟩

/-- Faà di Bruno's formula: the jet of g ∘ f from a jet of g over a set V holding the values of f. -/
lemma comp {V : ℝ → Prop} {G0 G1 G2 G3 G4 : Ival} (hA : Jet4Rel T f A) (hV : ∀ t, T t → V (f t))
    (hg : Jet4Rel V g ⟨G0, G1, G2, G3, G4⟩) : Jet4Rel T (fun t => g (f t)) (A.comp G0 G1 G2 G3 G4) := by
  obtain ⟨a₁, a₂, a₃, a₄, ha⟩ := hA
  obtain ⟨g₁, g₂, g₃, g₄, hg⟩ := hg
  refine ⟨fun t => g₁ (f t) * a₁ t, fun t => g₁ (f t) * a₂ t + g₂ (f t) * a₁ t ^ 2,
    fun t => g₁ (f t) * a₃ t + g₂ (f t) * (a₁ t * a₂ t * 2) + g₃ (f t) * (a₁ t * a₁ t ^ 2),
    fun t => g₁ (f t) * a₄ t + g₂ (f t) * (a₁ t * a₃ t * 2 + a₂ t ^ 2) +
      (g₃ (f t) * (a₁ t ^ 2 * a₂ t * 3) + g₄ (f t) * (a₁ t ^ 2) ^ 2), fun t ht => ?_⟩
  obtain ⟨⟨m₀, m₁, m₂, m₃, m₄⟩, d₀, d₁, d₂, d₃⟩ := ha t ht
  obtain ⟨⟨G₀, G₁, G₂, G₃, G₄⟩, h₀, h₁, h₂, h₃⟩ := hg _ (hV t ht)
  have c₁ : HasDerivAt (fun t => g₁ (f t)) (2 * g₂ (f t) * a₁ t) t := h₁.comp t d₀
  have c₂ : HasDerivAt (fun t => g₂ (f t)) (3 * g₃ (f t) * a₁ t) t := h₂.comp t d₀
  have c₃ : HasDerivAt (fun t => g₃ (f t)) (4 * g₄ (f t) * a₁ t) t := h₃.comp t d₀
  refine ⟨?_, h₀.comp t d₀, (c₁.mul d₁).congr_deriv (by ring),
    ((c₁.mul d₂).add (c₂.mul (d₁.fun_pow 2))).congr_deriv (by ring),
    (((c₁.mul d₃).add (c₂.mul ((d₁.fun_mul d₂).mul_const 2))).add (c₃.mul (d₁.fun_mul (d₁.fun_pow 2)))).congr_deriv
      (by ring)⟩
  cases hc : A.isConst
  · simpa only [J4.comp, J4.compCore, hc, Bool.cond_false] using ⟨G₀, Ival.mem_mul G₁ m₁,
      Ival.memAt_add (Ival.mem_mul G₁ m₂) (Ival.mem_mul G₂ (Ival.mem_sq m₁)),
      Ival.memAt_add (Ival.memAt_add (Ival.mem_mul G₁ m₃) (Ival.mem_mul G₂ (mem_two (Ival.mem_mul m₁ m₂))))
        (Ival.mem_mul G₃ (Ival.mem_mul m₁ (Ival.mem_sq m₁))),
      Ival.memAt_add (Ival.memAt_add (Ival.mem_mul G₁ m₄)
          (Ival.mem_mul G₂ (Ival.memAt_add (mem_two (Ival.mem_mul m₁ m₃)) (Ival.mem_sq m₂))))
        (Ival.memAt_add (Ival.mem_mul G₃ (mem_three (Ival.mem_mul (Ival.mem_sq m₁) m₂)))
          (Ival.mem_mul G₄ (Ival.mem_sq (Ival.mem_sq m₁))))⟩
  · obtain ⟨z₁, z₂, z₃, z₄⟩ := derivs_zero hc m₁ m₂ m₃ m₄
    simpa only [J4.comp, J4.const, hc, Bool.cond_true, z₁, z₂, z₃, z₄, mul_zero, add_zero, ne_eq,
      OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_mul] using
      ⟨G₀, Ival.mem_zero, Ival.mem_zero, Ival.mem_zero, Ival.mem_zero⟩

/-! ### The unary operations' jets -/

lemma mem_divNat {I : Ival} {x : ℝ} (h : I.Mem x) (n : ℕ) [n.AtLeastTwo] : (I.divNat n).Mem (x / OfNat.ofNat n) :=
  Ival.memAt_divNat h (lt_of_lt_of_le zero_lt_two Nat.AtLeastTwo.prop)

lemma exp_rule (V : Ival) :
    Jet4Rel V.Mem Real.exp ⟨V.exp, V.exp, V.exp.divNat 2, V.exp.divNat 6, V.exp.divNat 24⟩ := by
  refine ⟨Real.exp, fun u => Real.exp u / 2, fun u => Real.exp u / 6, fun u => Real.exp u / 24, fun u hu => ?_⟩
  have hE := Ival.mem_exp hu
  have d := Real.hasDerivAt_exp u
  exact ⟨⟨hE, hE, mem_divNat hE 2, mem_divNat hE 6, mem_divNat hE 24⟩, d, d.congr_deriv (by ring),
    (d.div_const 2).congr_deriv (by ring), (d.div_const 6).congr_deriv (by ring)⟩

lemma inv_rule {V : Ival} (h : V.invOk = true) :
    Jet4Rel V.Mem (·⁻¹) ⟨V.inv, V.inv.sq.neg, V.inv.mul V.inv.sq, V.inv.sq.sq.neg, V.inv.mul V.inv.sq.sq⟩ := by
  refine ⟨fun u => -(u⁻¹ ^ 2), fun u => u⁻¹ * u⁻¹ ^ 2, fun u => -((u⁻¹ ^ 2) ^ 2), fun u => u⁻¹ * (u⁻¹ ^ 2) ^ 2,
    fun u hu => ?_⟩
  have hI := Ival.mem_inv hu h
  have hu0 := Ival.ne_zero_of_invOk h hu
  have d : HasDerivAt (·⁻¹) (-(u⁻¹ ^ 2)) u := (hasDerivAt_inv hu0).congr_deriv (by rw [inv_pow])
  exact ⟨⟨hI, Ival.memAt_neg (Ival.mem_sq hI), Ival.mem_mul hI (Ival.mem_sq hI),
    Ival.memAt_neg (Ival.mem_sq (Ival.mem_sq hI)), Ival.mem_mul hI (Ival.mem_sq (Ival.mem_sq hI))⟩,
    d, (d.fun_pow 2).neg.congr_deriv (by ring), (d.mul (d.fun_pow 2)).congr_deriv (by ring),
    ((d.fun_pow 2).fun_pow 2).neg.congr_deriv (by ring)⟩

lemma sqrt_rule {V : Ival} (hp : V.pos = true) (hs : V.sqrt.invOk = true) :
    Jet4Rel V.Mem Real.sqrt ⟨V.sqrt, V.sqrt.inv.divNat 2, ((V.sqrt.inv.mul V.sqrt.inv.sq).divNat 8).neg,
      ((V.sqrt.inv.mul V.sqrt.inv.sq).mul V.sqrt.inv.sq).divNat 16,
      (((((V.sqrt.inv.mul V.sqrt.inv.sq).mul V.sqrt.inv.sq).mul V.sqrt.inv.sq).mulNat 5).divNat 128).neg⟩ := by
  set r := fun u : ℝ => (Real.sqrt u)⁻¹
  refine ⟨fun u => r u / 2, fun u => -(r u * r u ^ 2 / 8), fun u => r u * r u ^ 2 * r u ^ 2 / 16,
    fun u => -(r u * r u ^ 2 * r u ^ 2 * r u ^ 2 * 5 / 128), fun u hu => ?_⟩
  have hu0 := Ival.pos_sound hp hu
  have hS := Ival.mem_sqrt hu
  have hR := Ival.mem_inv hS hs
  have hs0 : Real.sqrt u ≠ 0 := (Real.sqrt_pos.mpr hu0).ne'
  have d : HasDerivAt r (-(r u * r u ^ 2) / 2) u :=
    ((hasDerivAt_sqrt' hu0).inv hs0).congr_deriv (by
      simp only [r]
      field_simp)
  exact ⟨⟨hS, mem_divNat hR 2, Ival.memAt_neg (mem_divNat (Ival.mem_mul hR (Ival.mem_sq hR)) 8),
    mem_divNat (Ival.mem_mul (Ival.mem_mul hR (Ival.mem_sq hR)) (Ival.mem_sq hR)) 16,
    Ival.memAt_neg (mem_divNat (mem_five (Ival.mem_mul (Ival.mem_mul (Ival.mem_mul hR (Ival.mem_sq hR))
      (Ival.mem_sq hR)) (Ival.mem_sq hR))) 128)⟩,
    (hasDerivAt_sqrt' hu0).congr_deriv (by ring), (d.div_const 2).congr_deriv (by ring),
    (d.mul (d.fun_pow 2)).div_const 8 |>.neg |>.congr_deriv (by ring),
    (((d.fun_mul (d.fun_pow 2)).fun_mul (d.fun_pow 2)).div_const 16).congr_deriv (by ring)⟩

lemma tanh_rule (V : Ival) :
    Jet4Rel V.Mem Real.tanh ⟨V.tanh, Ival.one.sub V.tanh.sq, (V.tanh.mul (Ival.one.sub V.tanh.sq)).neg,
      ((Ival.one.sub V.tanh.sq).mul ((V.tanh.sq.mulNat 3).sub Ival.one)).divNat 3,
      ((V.tanh.mul (Ival.one.sub V.tanh.sq)).mul ((Ival.ofInt 2).sub (V.tanh.sq.mulNat 3))).divNat 3⟩ := by
  refine ⟨fun u => 1 - Real.tanh u ^ 2, fun u => -(Real.tanh u * (1 - Real.tanh u ^ 2)),
    fun u => (1 - Real.tanh u ^ 2) * (Real.tanh u ^ 2 * 3 - 1) / 3,
    fun u => Real.tanh u * (1 - Real.tanh u ^ 2) * (2 - Real.tanh u ^ 2 * 3) / 3, fun u hu => ?_⟩
  have hT := Ival.mem_tanh hu
  have hU := Ival.memAt_sub Ival.mem_one (Ival.mem_sq hT)
  have h2 : (Ival.ofInt 2).Mem 2 := by simpa using Ival.mem_ofInt 2
  have d : HasDerivAt Real.tanh (1 - Real.tanh u ^ 2) u := hasDerivAt_tanh' u
  exact ⟨⟨hT, hU, Ival.memAt_neg (Ival.mem_mul hT hU),
    mem_divNat (Ival.mem_mul hU (Ival.memAt_sub (mem_three (Ival.mem_sq hT)) Ival.mem_one)) 3,
    mem_divNat (Ival.mem_mul (Ival.mem_mul hT hU) (Ival.memAt_sub h2 (mem_three (Ival.mem_sq hT)))) 3⟩, d,
    ((d.fun_pow 2).const_sub 1).congr_deriv (by ring),
    (d.mul ((d.fun_pow 2).const_sub 1)).neg.congr_deriv (by ring),
    ((((d.fun_pow 2).const_sub 1).mul (((d.fun_pow 2).mul_const 3).sub_const 1)).div_const 3).congr_deriv
      (by ring)⟩

/-- erf's jet, its value enclosed by W and its derivatives by V. -/
lemma erf_rule (V W : Ival) :
    Jet4Rel (fun u => V.Mem u ∧ W.Mem u) ScalarErf.erf ⟨W.erf, Ival.erfC.mul V.sq.neg.exp,
      (V.mul (Ival.erfC.mul V.sq.neg.exp)).neg,
      ((Ival.erfC.mul V.sq.neg.exp).mul ((V.sq.mulNat 2).sub Ival.one)).divNat 3,
      ((V.mul (Ival.erfC.mul V.sq.neg.exp)).mul ((Ival.ofInt 3).sub (V.sq.mulNat 2))).divNat 6⟩ := by
  refine ⟨RJ.erf1, fun u => -(u * RJ.erf1 u), fun u => RJ.erf1 u * (u ^ 2 * 2 - 1) / 3,
    fun u => u * RJ.erf1 u * (3 - u ^ 2 * 2) / 6, fun u hu => ?_⟩
  have hE : (Ival.erfC.mul V.sq.neg.exp).Mem (RJ.erf1 u) :=
    Ival.mem_mul Ival.mem_erfC (Ival.mem_exp (Ival.memAt_neg (Ival.mem_sq hu.1)))
  have h3 : (Ival.ofInt 3).Mem 3 := by simpa using Ival.mem_ofInt 3
  have d := hasDerivAt_erf1 u
  have dx := hasDerivAt_pow 2 u
  exact ⟨⟨Ival.mem_erf hu.2, hE, Ival.memAt_neg (Ival.mem_mul hu.1 hE),
    mem_divNat (Ival.mem_mul hE (Ival.memAt_sub (mem_two (Ival.mem_sq hu.1)) Ival.mem_one)) 3,
    mem_divNat (Ival.mem_mul (Ival.mem_mul hu.1 hE) (Ival.memAt_sub h3 (mem_two (Ival.mem_sq hu.1)))) 6⟩,
    hasDerivAt_erf u, d, ((hasDerivAt_id' u).mul d).neg.congr_deriv (by ring),
    ((d.mul ((dx.mul_const 2).sub_const 1)).div_const 3).congr_deriv (by ring)⟩

end Jet4Rel


/-! ### Programs -/

/-- Real values of the slots as functions of a point s, at parameters ρ s and input x s. -/
def ptOps {σ : Type} (ρ : σ → ℕ → ℝ) (x : σ → ℝ) : Ops (σ → ℝ) where
  rat q _ := q
  pi _ := Real.pi
  param i s := ρ s i
  var := x
  add a b s := a s + b s
  sub a b s := a s - b s
  mul a b s := a s * b s
  neg a s := -a s
  sq a s := a s ^ 2
  inv a := some fun s => (a s)⁻¹
  sqrt a := some fun s => Real.sqrt (a s)
  exp a s := Real.exp (a s)
  log1p a := some fun s => Real.log (1 + a s)
  tanh a s := Real.tanh (a s)
  erf a s := ScalarErf.erf (a s)
  sin a := some fun s => Real.sin (a s)
  softplus a := some fun s => softplusR (a s)
  atan a := some fun s => Real.arctan (a s)
  abs a := some fun s => |(a s)|
  sign a := some fun s => Real.sign (a s)

lemma pt_val {σ : Type} (ρ : σ → ℕ → ℝ) (x : σ → ℝ) (s : σ) :
    Ops.Sound (fun F a => F s = a) (ptOps ρ x) (valOps (ρ s) (x s)) where
  rat _ := rfl
  pi := rfl
  param _ := rfl
  var := rfl
  add ha hb := by simp only [ptOps, valOps, ← ha, ← hb]
  sub ha hb := by simp only [ptOps, valOps, ← ha, ← hb]
  mul ha hb := by simp only [ptOps, valOps, ← ha, ← hb]
  neg ha := by simp only [ptOps, valOps, ← ha]
  sq ha := by simp only [ptOps, valOps, ← ha]
  inv ha hB := ⟨_, rfl, by simpa only [valOps, ← ha, Option.some_inj] using hB⟩
  sqrt ha hB := ⟨_, rfl, by simpa only [valOps, ← ha, Option.some_inj] using hB⟩
  exp ha := by simp only [ptOps, valOps, ← ha]
  log1p ha hB := ⟨_, rfl, by simpa only [valOps, ← ha, Option.some_inj] using hB⟩
  tanh ha := by simp only [ptOps, valOps, ← ha]
  erf ha := by simp only [ptOps, valOps, ← ha]
  sin ha hB := ⟨_, rfl, by simpa only [valOps, ← ha, Option.some_inj] using hB⟩
  softplus ha hB := ⟨_, rfl, by simpa only [valOps, ← ha, Option.some_inj] using hB⟩
  atan ha hB := ⟨_, rfl, by simpa only [valOps, ← ha, Option.some_inj] using hB⟩
  abs ha hB := ⟨_, rfl, by simpa only [valOps, ← ha, Option.some_inj] using hB⟩
  sign ha hB := ⟨_, rfl, by simpa only [valOps, ← ha, Option.some_inj] using hB⟩

/-- An algebra related to `ptOps` relates each output slot's real function to its output. -/
theorem pt_outs {σ β : Type} {ρ : σ → ℕ → ℝ} {x : σ → ℝ} {R : (σ → ℝ) → β → Prop} {O : Ops β}
    (h : Ops.Sound R (ptOps ρ x) O) {p : List Instr} {ks : List ℕ} {Bs : List β} (hB : O.outs p ks = some Bs) :
    ∃ H : ℕ → β, Bs = ks.map H ∧ ∀ k ∈ ks, R (fun s => denote p k (ρ s) (x s)) (H k) := by
  obtain ⟨St, hSt, rfl⟩ := Option.map_eq_some_iff.mp hB
  obtain ⟨st, hst, hrel⟩ := Ops.slot_rel h hSt
  refine ⟨_, rfl, fun k _ => ?_⟩
  have he : (ptOps ρ x).slot st p.length k = fun s => denote p k (ρ s) (x s) := funext fun s => by
    obtain ⟨st', h'⟩ := valOps_run (ρ s) (x s) p [] 0
    obtain ⟨st'', h1, h2⟩ := Ops.run_rel (pt_val ρ x s) p 0 .nil h'
    obtain rfl := Option.some_inj.mp (hst.symm.trans h1)
    simp only [denote, h', Option.elim_some, Ops.slot]
    exact Slots.get_rel (R := fun (F : σ → ℝ) a => F s = a) rfl h2 _
  exact he ▸ hrel k

lemma Jet4Rel.val {T : ℝ → Prop} {f : ℝ → ℝ} {A : J4} (h : Jet4Rel T f A) (t : ℝ) (ht : T t) : A.v.Mem (f t) := by
  obtain ⟨_, _, _, _, h⟩ := h
  exact (h t ht).1.1

lemma jet4_sound {box : List Ival} {ρ : ℕ → ℝ} {X : Ival} (hρ : InBox box ρ) :
    Ops.Sound (Jet4Rel X.Mem) (ptOps (fun _ : ℝ => ρ) id) (jet4Ops box X) where
  rat q := Jet4Rel.const (Ival.mem_rat q)
  pi := Jet4Rel.const Ival.mem_pi
  param i := Jet4Rel.const (hρ i)
  var := Jet4Rel.seed
  add := Jet4Rel.add
  sub := Jet4Rel.sub
  mul := Jet4Rel.mul
  neg := Jet4Rel.neg
  sq := Jet4Rel.sq
  inv {a A B} ha hB := by
    cases h : A.v.invOk <;>
      simp only [jet4Ops, h, Bool.cond_false, Bool.cond_true, reduceCtorEq, Option.some_inj] at hB
    exact ⟨_, rfl, hB ▸ ha.comp ha.val (Jet4Rel.inv_rule h)⟩
  sqrt {a A B} ha hB := by
    cases h : A.v.pos && A.v.sqrt.invOk <;>
      simp only [jet4Ops, h, Bool.cond_false, Bool.cond_true, reduceCtorEq, Option.some_inj] at hB
    obtain ⟨hp, hs⟩ := Bool.and_eq_true_iff.mp h
    exact ⟨_, rfl, hB ▸ ha.comp ha.val (Jet4Rel.sqrt_rule hp hs)⟩
  exp ha := ha.comp ha.val (Jet4Rel.exp_rule _)
  tanh ha := ha.comp ha.val (Jet4Rel.tanh_rule _)
  erf ha := ha.comp (fun t ht => ⟨ha.val t ht, ha.val t ht⟩) (Jet4Rel.erf_rule _ _)
  sin _ hB := absurd hB (by simp [jet4Ops])
  log1p _ hB := absurd hB (by simp [jet4Ops])
  softplus _ hB := absurd hB (by simp [jet4Ops])
  atan _ hB := absurd hB (by simp [jet4Ops])
  abs _ hB := absurd hB (by simp [jet4Ops])
  sign _ hB := absurd hB (by simp [jet4Ops])

/-- Jet evaluation over X encloses the jet of every output slot's function of x, for every ρ in the box. -/
theorem jet4_mem {box : List Ival} {ρ : ℕ → ℝ} {X : Ival} {p : List Instr} {ks : List ℕ} {As : List J4}
    (hρ : InBox box ρ) (h : (jet4Ops box X).outs p ks = some As) :
    ∃ H : ℕ → J4, As = ks.map H ∧ ∀ k ∈ ks, Jet4Rel X.Mem (denote p k ρ) (H k) :=
  pt_outs (jet4_sound hρ) h

/-- The x-jets over X (y in Y) and the y-jets over Y (x in X) of a function of (x, y). -/
def Jet2Rel (X Y : Ival) (F : ℝ × ℝ → ℝ) (A : J4 × J4) : Prop :=
  (∀ y, Y.Mem y → Jet4Rel X.Mem (fun x => F (x, y)) A.1) ∧ ∀ x, X.Mem x → Jet4Rel Y.Mem (fun y => F (x, y)) A.2

lemma Jet2Rel.comp {X Y : Ival} {F : ℝ × ℝ → ℝ} {A : J4 × J4} {g : ℝ → ℝ} {G0 G1 G2 G3 G4 : Ival}
    (h : Jet2Rel X Y F A) (hg : Jet4Rel A.1.v.Mem g ⟨G0, G1, G2, G3, G4⟩) :
    Jet2Rel X Y (fun s => g (F s)) (A.1.comp G0 G1 G2 G3 G4, A.2.comp G0 G1 G2 G3 G4) :=
  ⟨fun y hy => (h.1 y hy).comp (h.1 y hy).val hg, fun x hx => (h.2 x hx).comp (fun y hy => (h.1 y hy).val x hx) hg⟩

/-- The parameter `B.length` is y; the others are ρ's, in the box B. -/
lemma jxy_sound {B : List Ival} {ρ : ℕ → ℝ} {X Y : Ival} (hρ : ∀ i, i ≠ B.length → (nth Ival.zero B i).Mem (ρ i)) :
    Ops.Sound (Jet2Rel X Y) (ptOps (fun s => Function.update ρ B.length s.2) Prod.fst) (jxyOps B X Y) where
  rat q := ⟨fun _ _ => Jet4Rel.const (Ival.mem_rat q), fun _ _ => Jet4Rel.const (Ival.mem_rat q)⟩
  pi := ⟨fun _ _ => Jet4Rel.const Ival.mem_pi, fun _ _ => Jet4Rel.const Ival.mem_pi⟩
  param i := by
    cases h : Nat.beq i B.length
    · have hi : i ≠ B.length := fun e => by simp [e] at h
      simp only [jxyOps, ptOps, h, Bool.cond_false, Function.update_of_ne hi]
      exact ⟨fun _ _ => Jet4Rel.const (hρ i hi), fun _ _ => Jet4Rel.const (hρ i hi)⟩
    · obtain rfl := Nat.eq_of_beq_eq_true h
      simp only [jxyOps, ptOps, h, Bool.cond_true, Function.update_self]
      exact ⟨fun y hy => Jet4Rel.const hy, fun _ _ => Jet4Rel.seed⟩
  var := ⟨fun _ _ => Jet4Rel.seed, fun x hx => Jet4Rel.const hx⟩
  add ha hb := ⟨fun y hy => (ha.1 y hy).add (hb.1 y hy), fun x hx => (ha.2 x hx).add (hb.2 x hx)⟩
  sub ha hb := ⟨fun y hy => (ha.1 y hy).sub (hb.1 y hy), fun x hx => (ha.2 x hx).sub (hb.2 x hx)⟩
  mul ha hb := ⟨fun y hy => (ha.1 y hy).mul (hb.1 y hy), fun x hx => (ha.2 x hx).mul (hb.2 x hx)⟩
  neg ha := ⟨fun y hy => (ha.1 y hy).neg, fun x hx => (ha.2 x hx).neg⟩
  sq ha := ⟨fun y hy => (ha.1 y hy).sq, fun x hx => (ha.2 x hx).sq⟩
  inv {a A C} ha hC := by
    cases h : A.1.v.invOk <;>
      simp only [jxyOps, h, Bool.cond_false, Bool.cond_true, reduceCtorEq, Option.some_inj] at hC
    exact ⟨_, rfl, hC ▸ ha.comp (Jet4Rel.inv_rule h)⟩
  sqrt {a A C} ha hC := by
    cases h : A.1.v.pos && A.1.v.sqrt.invOk <;>
      simp only [jxyOps, h, Bool.cond_false, Bool.cond_true, reduceCtorEq, Option.some_inj] at hC
    obtain ⟨hp, hs⟩ := Bool.and_eq_true_iff.mp h
    exact ⟨_, rfl, hC ▸ ha.comp (Jet4Rel.sqrt_rule hp hs)⟩
  exp ha := ha.comp (Jet4Rel.exp_rule _)
  tanh ha := ha.comp (Jet4Rel.tanh_rule _)
  erf ha := ⟨fun y hy => (ha.1 y hy).comp (fun t ht => ⟨(ha.1 y hy).val t ht, (ha.1 y hy).val t ht⟩)
      (Jet4Rel.erf_rule _ _),
    fun x hx => (ha.2 x hx).comp (fun t ht => ⟨(ha.1 t ht).val x hx, (ha.2 x hx).val t ht⟩) (Jet4Rel.erf_rule _ _)⟩
  sin _ hC := absurd hC (by simp [jxyOps])
  log1p _ hC := absurd hC (by simp [jxyOps])
  softplus _ hC := absurd hC (by simp [jxyOps])
  atan _ hC := absurd hC (by simp [jxyOps])
  abs _ hC := absurd hC (by simp [jxyOps])
  sign _ hC := absurd hC (by simp [jxyOps])

/-- Jet evaluation over X × Y encloses the x- and y-jets of every output slot's function of (x, y), y the parameter
`B.length`. -/
theorem jxy_mem {B : List Ival} {ρ : ℕ → ℝ} {X Y : Ival} {p : List Instr} {ks : List ℕ} {As : List (J4 × J4)}
    (hρ : ∀ i, i ≠ B.length → (nth Ival.zero B i).Mem (ρ i)) (h : (jxyOps B X Y).outs p ks = some As) :
    ∃ H : ℕ → J4 × J4, As = ks.map H ∧
      ∀ k ∈ ks, Jet2Rel X Y (fun s => denote p k (Function.update ρ B.length s.2) s.1) (H k) :=
  pt_outs (jxy_sound hρ) h

end TensorEngine.LearningRateTransfer.Instance.TwoStep.Check
