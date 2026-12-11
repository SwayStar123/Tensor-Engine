/- The feature-learning witness of G2 (`Witness`): its loss condition and the squared, logistic and softmax
   cross-entropy instances, and that it satisfies the hypotheses of the width limit (`Witness.reg`); concrete instances (`witnessCfg`,
   `ceWitnessCfg`) show the class is nonempty. -/
import TensorEngine.Proofs.AttentionLimit.Softmax
import TensorEngine.Proofs.Coefficients.ActSups
import TensorEngine.Proofs.Programs.General.X.YLogistic
import TensorEngine.Proofs.Transformer.Cfg

noncomputable section

namespace TensorEngine.Programs.Transformer

variable (c : Cfg)

/-- The witness loss condition on ℓ'_p (`Cfg.dl`): Lipschitz (as `Reg` needs) and nonzero somewhere at the init limit
    output f* = 0 (`fStar_zero`), so the step-0 readout gradient correlates with the readout init. -/
structure Loss {S O : ℕ} (dl : Fin S → (Fin O → ℝ) → Fin O → ℝ) : Prop where
  lip : ∀ p, ∃ K, LipschitzWith K (dl p)
  ne : ∃ p o, dl p (fun _ => 0) o ≠ 0

/-- The feature-learning witness: orthonormal inputs (so d ≥ S), act gelu or tanh with dact its executed VJP at
    dy = 1, a `Loss` (squared or logistic with a nonzero label, softmax cross-entropy with y_po ≠ 1/O somewhere:
    `Loss.squared`, `Loss.logistic`, `Loss.ce`), c₀ ≠ 0, εN > 0, 0 ≤ β₁ < 1, 0 < β₂ < 1, every epsilon and every
    base lr (the lr ratios r_g of `Cfg.scaleLr`) positive; L and H arbitrary. -/
structure Witness : Prop where
  tokens : ∀ p q, ∑ a, c.x p a * c.x q a = if p = q then 1 else 0
  act : (c.act = Ops.gelu ∧ ∀ z, c.dact z = Ops.geluVjp 1 z) ∨ (c.act = Ops.tanhAct ∧ ∀ z, c.dact z = Ops.tanhVjp 1 z)
  loss : Loss c.dl
  c₀ : c.c₀ ≠ 0
  εN : 0 < c.εN
  β₁ : 0 ≤ c.β₁ ∧ c.β₁ < 1
  β₂ : 0 < c.β₂ ∧ c.β₂ < 1
  eps : ∀ g, 0 < c.eps g
  lr : ∀ g, 0 < c.lr g

/-- A map acting coordinatewise by Lipschitz maps is Lipschitz (sup norm). -/
lemma lipschitzWith_coord {O : ℕ} {g : Fin O → ℝ → ℝ} (hg : ∀ o, GenX.Lip (g o)) :
    ∃ K, LipschitzWith K fun (f : Fin O → ℝ) o => g o (f o) := by
  choose L hL0 hL using hg
  have hs : 0 ≤ ∑ o, L o := Finset.sum_nonneg fun o _ => hL0 o
  refine ⟨(∑ o, L o).toNNReal, LipschitzWith.of_dist_le_mul fun f f' => ?_⟩
  rw [Real.coe_toNNReal _ hs]
  refine (dist_pi_le_iff (mul_nonneg hs dist_nonneg)).2 fun o => ?_
  rw [Real.dist_eq]
  calc |g o (f o) - g o (f' o)| ≤ L o * |f o - f' o| := hL o _ _
    _ ≤ L o * dist f f' := by
        rw [← Real.dist_eq]
        exact mul_le_mul_of_nonneg_left (dist_le_pi_dist f f' o) (hL0 o)
    _ ≤ (∑ o, L o) * dist f f' :=
        mul_le_mul_of_nonneg_right (Finset.single_le_sum (fun o _ => hL0 o) (Finset.mem_univ o)) dist_nonneg

variable {S O : ℕ}

/-- The squared loss ½|f − y_p|² with some nonzero label is a witness loss. -/
lemma Loss.squared (y : Fin S → Fin O → ℝ) (hy : ∃ p o, y p o ≠ 0) : Loss fun p f o => f o - y p o := by
  obtain ⟨p, o, h⟩ := hy
  exact ⟨fun p => lipschitzWith_coord (g := fun o z => z - y p o) fun o =>
    ⟨1, zero_le_one, fun a b => by rw [sub_sub_sub_cancel_right, one_mul]⟩, p, o, by simpa using h⟩

/-- The logistic loss log(1 + e^(−y f)) per coordinate with some nonzero label is a witness loss. -/
lemma Loss.logistic (y : Fin S → Fin O → ℝ) (hy : ∃ p o, y p o ≠ 0) :
    Loss fun p f o => GenX.ylogistic (y p o) (f o) := by
  obtain ⟨p, o, h⟩ := hy
  exact ⟨fun p => lipschitzWith_coord fun o => GenX.lip_ylogistic (y p o), p, o, GenX.ylogistic_ne_zero h 0⟩

/-- ℓ'(f)_o of softmax cross-entropy with target distribution y: softmax(f)_o − y_o, the softmax being the causal one
    at the last row (no logit masked). -/
def ceDeriv (y f : Fin O → ℝ) (o : Fin O) : ℝ :=
  Ops.causalSoftmaxRow ⟨O - 1, by have := o.isLt; omega⟩ f o - y o

/-- The softmax cross-entropy −Σ_o y_o log softmax(f)_o, the softmax being the causal one at the last row. -/
def ceLoss (y f : Fin O → ℝ) : ℝ :=
  -∑ o, y o * Real.log (Ops.causalSoftmaxRow ⟨O - 1, by have := o.isLt; omega⟩ f o)

/-- Softmax cross-entropy with y_po ≠ 1/O somewhere (e.g. a one-hot target, O ≥ 2) is a witness loss
    (ℓ'_p(0) = 1/O − y_p). -/
lemma Loss.ce (y : Fin S → Fin O → ℝ) (hy : ∃ p o, y p o ≠ 1 / O) : Loss fun p => ceDeriv (y p) := by
  refine ⟨fun p => ⟨2, LipschitzWith.of_dist_le_mul fun f f' => ?_⟩, ?_⟩
  · refine (dist_pi_le_iff (by positivity)).2 fun o => ?_
    rw [Real.dist_eq, ceDeriv, ceDeriv, sub_sub_sub_cancel_right, NNReal.coe_ofNat, dist_eq_norm]
    exact AttnNet.softmaxRow_lip _ o f' f
  · obtain ⟨p, o, h⟩ := hy
    refine ⟨p, o, sub_ne_zero.2 fun he => h ?_⟩
    have hO : (((O - 1 : ℕ) : ℝ) + 1) = O := by
      have := o.isLt
      rw [← Nat.cast_add_one, Nat.sub_add_cancel (by omega)]
    rw [← he, causalSoftmaxRow_const, ite_eq_left (Fin.mk_le_mk.2 (by have := o.isLt; omega)), hO]

/-- Softmax cross-entropy with one-hot targets t_p is a witness loss when O ≥ 2 and S ≥ 1. -/
lemma Loss.ce_oneHot (hO : 2 ≤ O) (t : Fin S → Fin O) (p₀ : Fin S) :
    Loss fun p => ceDeriv fun o => if o = t p then 1 else 0 := by
  refine Loss.ce _ ⟨p₀, t p₀, ?_⟩
  rw [ite_eq_left rfl]
  exact (div_lt_one (by positivity)).2 (by exact_mod_cast hO) |>.ne'

/-- The witness satisfies the hypotheses of the width limit (G1). -/
theorem Witness.reg {c : Cfg} (hw : Witness c) : Reg c := by
  have hact : GenX.Lip c.act ∧ GenX.Lip c.dact ∧ ∃ B, ∀ z, |c.dact z| ≤ B := by
    rcases hw.act with ⟨ha, hd⟩ | ⟨ha, hd⟩
    · obtain ⟨-, hb, hl⟩ := Coefficients.gelu_sups
      rw [ha, funext hd]
      exact ⟨⟨5 / 4, by norm_num, Gelu.gelu_lipschitz⟩, ⟨4 / 5, by norm_num, hl⟩, ⟨5 / 4, hb⟩⟩
    · obtain ⟨hder, hb, hl⟩ := Coefficients.tanh_sups
      rw [ha, funext hd]
      exact ⟨⟨1, zero_le_one, abs_sub_le_of_deriv hder hb⟩, ⟨4 / 5, by norm_num, hl⟩, ⟨1, hb⟩⟩
  exact ⟨hw.loss.lip, hact.1, hact.2.1, hact.2.2, hw.εN, hw.β₂.1, hw.β₂.2, hw.eps⟩

/-- A witness: two orthonormal tokens in d = 2, one output, gelu, squared loss with label 1, β = (0.9, 0.99), every
    ε and lr 1, any L and H. -/
def witnessCfg (L H : ℕ) : Cfg where
  L := L
  H := H
  S := 2
  d := 2
  O := 1
  x := fun p a => if p.val = a.val then 1 else 0
  loss := fun _ f => ∑ o, (f o - 1) ^ 2 / 2
  dl := fun _ f o => f o - 1
  act := Ops.gelu
  dact := fun z => Ops.geluVjp 1 z
  c₀ := 1
  εN := 1
  β₁ := 9 / 10
  β₂ := 99 / 100
  lr := fun _ => 1
  eps := fun _ => 1

theorem witnessCfg_witness (L H : ℕ) : Witness (witnessCfg L H) where
  tokens p q := by
    show (∑ a : Fin 2, _) = _
    fin_cases p <;> fin_cases q <;> simp [witnessCfg, Fin.sum_univ_two]
  act := Or.inl ⟨rfl, fun _ => rfl⟩
  loss := Loss.squared (fun _ _ => 1) ⟨(0 : Fin 2), (0 : Fin 1), one_ne_zero⟩
  c₀ := one_ne_zero
  εN := one_pos
  β₁ := by norm_num [witnessCfg]
  β₂ := by norm_num [witnessCfg]
  eps _ := one_pos
  lr _ := one_pos

/-- The squared loss Σ_o (f_o − 1)²/2 has the gradient f − 1. -/
lemma hasFDerivAt_squaredLoss {O : ℕ} (f : Fin O → ℝ) :
    HasFDerivAt (fun f : Fin O → ℝ => ∑ o, (f o - 1) ^ 2 / 2)
      (∑ o, (f o - 1) • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin O => ℝ) o) f := by
  refine HasFDerivAt.fun_sum fun o _ => ?_
  have h := (((hasFDerivAt_apply (𝕜 := ℝ) (F' := fun _ : Fin O => ℝ) o f).sub
    (hasFDerivAt_const (1 : ℝ) f)).pow 2).const_mul (1 / 2 : ℝ)
  rw [show (fun f : Fin O → ℝ => (f o - 1) ^ 2 / 2) = fun f => 1 / 2 * (f o - 1) ^ 2 from funext fun _ => by ring]
  refine h.congr_fderiv ?_
  ext
  simp
  ring

/-- `witnessCfg`'s loss has gradient `dl`: the loss hypothesis of `transformer_adam_gradient` is satisfiable. -/
theorem witnessCfg_hloss (L H : ℕ) (p : Fin 2) (f : Fin 1 → ℝ) :
    HasFDerivAt ((witnessCfg L H).loss p)
      (∑ o, (witnessCfg L H).dl p f o •
        ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin (witnessCfg L H).O => ℝ) o) f :=
  hasFDerivAt_squaredLoss f

/-- The cross-entropy witness: `witnessCfg` with two logits and softmax cross-entropy, target one-hot at logit 0. -/
def ceWitnessCfg (L H : ℕ) : Cfg :=
  { witnessCfg L H with
    O := 2
    loss := fun _ => ceLoss (fun o => if o = 0 then 1 else 0)
    dl := fun _ => ceDeriv (fun o => if o = 0 then 1 else 0) }

theorem ceWitnessCfg_witness (L H : ℕ) : Witness (ceWitnessCfg L H) :=
  { witnessCfg_witness L H with loss := Loss.ce_oneHot le_rfl (fun _ => 0) (0 : Fin 2) }

end TensorEngine.Programs.Transformer
