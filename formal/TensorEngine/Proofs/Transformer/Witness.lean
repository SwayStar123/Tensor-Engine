/- The feature-learning witness of G2 (`Witness`): its losses, and that it satisfies the hypotheses of the width limit
   (`Witness.reg`); a concrete instance (`witnessCfg`) shows the class is nonempty. -/
import TensorEngine.Proofs.Coefficients.ActSups
import TensorEngine.Proofs.Programs.General.X.YLogistic
import TensorEngine.Proofs.Transformer.Cfg

noncomputable section

namespace TensorEngine.Programs.Transformer

variable (c : Cfg)

/-- The witness losses, by ℓ'(y, f) per output coordinate: squared (f − y) and logistic with label y. -/
inductive Loss : Type
  | squared
  | logistic

/-- ℓ'(y, f) of a witness loss. -/
def Loss.deriv : Loss → ℝ → ℝ → ℝ
  | .squared, y, f => f - y
  | .logistic, y, f => GenX.ylogistic y f

/-- The feature-learning witness: orthonormal inputs (so d ≥ S), act gelu or tanh with dact its executed
    VJP at dy = 1, a squared or logistic loss with some nonzero label (so S, O ≥ 1), c₀ ≠ 0, εN > 0, 0 ≤ β₁ < 1,
    0 < β₂ < 1, every epsilon and every base lr (the lr ratios r_g of `Cfg.scaleLr`) positive; L and H arbitrary. -/
structure Witness : Prop where
  tokens : ∀ p q, ∑ a, c.x p a * c.x q a = if p = q then 1 else 0
  act : (c.act = Ops.gelu ∧ ∀ z, c.dact z = Ops.geluVjp 1 z) ∨ (c.act = Ops.tanhAct ∧ ∀ z, c.dact z = Ops.tanhVjp 1 z)
  loss : ∃ (ℓ : Loss) (y : Fin c.S → Fin c.O → ℝ), (∃ p o, y p o ≠ 0) ∧ c.dl = fun p f o => ℓ.deriv (y p o) (f o)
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

/-- ℓ'(y, ·) of a witness loss is Lipschitz. -/
lemma Loss.lip (ℓ : Loss) (y : ℝ) : GenX.Lip (ℓ.deriv y) := by
  cases ℓ
  · exact ⟨1, zero_le_one, fun a b => by simp [Loss.deriv]⟩
  · exact GenX.lip_ylogistic y

/-- The witness satisfies the hypotheses of the width limit (G1). -/
theorem Witness.reg {c : Cfg} (hw : Witness c) : Reg c := by
  obtain ⟨ℓ, y, -, hdl⟩ := hw.loss
  have hact : GenX.Lip c.act ∧ GenX.Lip c.dact ∧ ∃ B, ∀ z, |c.dact z| ≤ B := by
    rcases hw.act with ⟨ha, hd⟩ | ⟨ha, hd⟩
    · obtain ⟨-, hb, hl⟩ := Coefficients.gelu_sups
      rw [ha, funext hd]
      exact ⟨⟨5 / 4, by norm_num, Gelu.gelu_lipschitz⟩, ⟨4 / 5, by norm_num, hl⟩, ⟨5 / 4, hb⟩⟩
    · obtain ⟨hder, hb, hl⟩ := Coefficients.tanh_sups
      rw [ha, funext hd]
      exact ⟨⟨1, zero_le_one, Gelu.abs_sub_le_of_deriv' hder hb⟩, ⟨4 / 5, by norm_num, hl⟩, ⟨1, hb⟩⟩
  refine ⟨fun p => ?_, hact.1, hact.2.1, hact.2.2, hw.εN, hw.β₁.1, hw.β₁.2, hw.β₂.1, hw.β₂.2, hw.eps⟩
  rw [hdl]
  exact lipschitzWith_coord fun o => ℓ.lip (y p o)

/-- A witness: two orthonormal tokens in d = 2, one output, gelu, squared loss with label 1, β = (0.9, 0.99), every
    ε and lr 1, any L and H. -/
def witnessCfg (L H : ℕ) : Cfg where
  L := L
  H := H
  S := 2
  d := 2
  O := 1
  x := fun p a => if p.val = a.val then 1 else 0
  dl := fun _ f o => Loss.deriv .squared 1 (f o)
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
  loss := ⟨.squared, fun _ _ => 1, ⟨(0 : Fin 2), (0 : Fin 1), one_ne_zero⟩, rfl⟩
  c₀ := one_ne_zero
  εN := one_pos
  β₁ := by norm_num [witnessCfg]
  β₂ := by norm_num [witnessCfg]
  eps _ := one_pos
  lr _ := one_pos

end TensorEngine.Programs.Transformer
