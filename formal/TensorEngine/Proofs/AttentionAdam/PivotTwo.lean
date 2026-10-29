/- The step-2 relation `StructRel c 2 p` (which a zero step-2 forward pivot of W_O forces at the limit, `pivot_fo`).

   With (β₁ > 0 or ⟨k_0, k_1⟩ ≠ 0) and k_1 ≠ 0, `StructRel` is `PerpRel` (`newDir`); at β₁ = 0 with k_0 ⊥ k_1 the
   second update is odd in k_1·ξ, so w ⊥ k_1 suffices (`structRel_corner`). -/
import TensorEngine.Proofs.AttentionAdam.NewDir
import TensorEngine.Proofs.AttentionAdam.Relation

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX Ops

variable {S d : ℕ} {c : Cfg S d} {T : ℕ}

variable (T) in
/-- The step-2 W_V event: the one- and two-entry Adam terms. -/
lemma evt_two (hc : Reg c) (m : ℕ → ℝ) (y : ℕ → ℝ) (a : Fin S → ℝ) :
    evt c m 2 y a = ∫ ζ, AdamMlp.adS c.adam (fun _ : Fin 1 => y 0 * cTok c T (kapW c m 0) ζ) * cTok c T a ζ
        ∂(stdPi (K S d T))
      + ∫ ζ, AdamMlp.adS c.adam ![y 0 * cTok c T (kapW c m 0) ζ, y 1 * cTok c T (kapW c m 1) ζ] * cTok c T a ζ
        ∂(stdPi (K S d T)) := by
  obtain ⟨L, hL⟩ := adS_pl hc 1
  have h1 : Plx fun ζ => AdamMlp.adS c.adam (fun _ : Fin 1 => y 0 * cTok c T (kapW c m 0) ζ) :=
    LocPL.comp_pl hL (F := fun _ _ ζ => y 0 * cTok c T (kapW c m 0) ζ) fun _ => (plx_const _).mul (plx_eTok S T _)
  have h2 : Plx fun ζ => AdamMlp.adS c.adam ![y 0 * cTok c T (kapW c m 0) ζ, y 1 * cTok c T (kapW c m 1) ζ] :=
    plx_adS2 hc ((plx_const _).mul (plx_eTok S T _)) ((plx_const _).mul (plx_eTok S T _))
  have ha : Plx (cTok c T a) := plx_eTok S T _
  rw [evt_eq T hc, ← integral_add (integrable_mul_plx h1 ha) (integrable_mul_plx h2 ha)]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ζ => ?_)
  have e1 : (fun r : Fin ((0 : Fin 2) + 1) => y r * cTok c T (kapW c m r) ζ)
      = fun _ : Fin 1 => y 0 * cTok c T (kapW c m 0) ζ := by
    funext r
    simp [Fin.fin_one_eq_zero r]
  have e2 : (fun r : Fin ((1 : Fin 2) + 1) => y r * cTok c T (kapW c m r) ζ)
      = ![y 0 * cTok c T (kapW c m 0) ζ, y 1 * cTok c T (kapW c m 1) ζ] := by
    funext r
    fin_cases r <;> simp
  simp only [Fin.sum_univ_two, add_mul]
  rw [e1, e2]

/-! ### The step-2 relation and the orthogonality relation -/

variable (T) in
/-- The events of a history y_0, y_1 at steps 0 and 1: 0 and the one-entry term. -/
lemma sum_evt_two (hc : Reg c) (m : ℕ → ℝ) (y : ℕ → ℝ) (δ : ℕ → Fin S → ℝ) :
    ∑ t' : Fin 2, evt c m t' y (fun q => ∑ p', δ t' p' * attnW (d := d) m t' p' q)
      = ∫ ζ, AdamMlp.adS c.adam (fun _ : Fin 1 => y 0 * cTok c T (kapW c m 0) ζ)
        * cTok c T (fun q => ∑ p', δ 1 p' * attnW (d := d) m 1 p' q) ζ ∂(stdPi (K S d T)) := by
  rw [Fin.sum_univ_two, Fin.val_zero, Fin.val_one, show evt c m 0 y _ = 0 by simp [evt], zero_add, evt_eq T hc]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ζ => ?_)
  simp only [Fin.sum_univ_one]
  congr 2
  funext r
  simp [Fin.fin_one_eq_zero r]

/-- **Outside the β₁ = 0 corner the step-2 relation is the orthogonality relation**: for 0 ≤ β₁ < 1,
    (β₁ > 0 or ⟨k_0, k_1⟩ ≠ 0) and k_1 ≠ 0 at m, `StructRel c 2 p m` gives `PerpRel c 2 p m` (`newDir`). -/
theorem perpRel_of_structRel_two (hc : Reg c) (hb0 : 0 ≤ c.adam.β₁) (hb1 : c.adam.β₁ < 1) {p : Fin S}
    {m : ℕ → ℝ} (hβk : 0 < c.adam.β₁ ∨ ∑ b, kTok c (kapW c m 0) b * kTok c (kapW c m 1) b ≠ 0)
    (hk1 : kTok c (kapW c m 1) ≠ 0) (h : StructRel c 2 p m) : PerpRel c 2 p m := by
  obtain ⟨γ, hγ0, δ, hγ⟩ := h
  set a : Fin S → ℝ := fun q => attnW (d := d) m 2 p q - ∑ p', γ p' * attnW (d := d) m 2 p' q
  -- the two-entry term does not move with y_1
  have hconst : ∀ y0 y1 y1', ∫ ξ, AdamMlp.adS c.adam ![y0 * eTok S 0 (kTok c (kapW c m 0)) ξ,
      y1 * eTok S 0 (kTok c (kapW c m 1)) ξ] * eTok S 0 (kTok c a) ξ ∂(stdPi (K S d 0))
      = ∫ ξ, AdamMlp.adS c.adam ![y0 * eTok S 0 (kTok c (kapW c m 0)) ξ, y1' * eTok S 0 (kTok c (kapW c m 1)) ξ]
        * eTok S 0 (kTok c a) ξ ∂(stdPi (K S d 0)) := fun y0 y1 y1' => by
    have e := fun σ => hγ fun r => if r = 0 then y0 else σ
    have e1 := e y1
    have e2 := e y1'
    rw [evt_two 0 hc, sum_evt_two 0 hc] at e1 e2
    simp only [↓reduceIte, Nat.one_ne_zero] at e1 e2
    exact add_left_cancel (e1.trans e2.symm)
  refine ⟨γ, hγ0, fun r hr => ?_⟩
  by_contra hne
  have hw : ∑ b, kTok c a b * kTok c (kapW c m 0) b ≠ 0 ∨ ∑ b, kTok c a b * kTok c (kapW c m 1) b ≠ 0 := by
    simp only [a, kTok_sub]
    interval_cases r
    exacts [Or.inl hne, Or.inr hne]
  obtain ⟨y0, y1, y1', hne'⟩ := newDir (T := 0) hc hb0 hb1 hβk hk1 hw
  exact hne' (hconst y0 y1 y1')

/-- Without momentum, Adam's second update is odd in the newest gradient. -/
lemma adS_neg_two {a : AdamMlp.Cfg} (hβ : a.β₁ = 0) (x y : ℝ) : AdamMlp.adS a ![x, -y] = -AdamMlp.adS a ![x, y] := by
  rw [adS_two, adS_two, show adD a x (-y) = adD a x y by simp [adD], hβ]
  ring

/-- **The β₁ = 0 corner**: for β₁ = 0, ⟨k_0, k_1⟩ = 0 and ⟨x_0, k_0⟩ ≠ 0 at m, every w = w_p − Σ_(p'<p) γ_p' w_p'
    ⊥ k_1 gives `StructRel c 2 p m`. Adam's second update is odd in k_1·g, so the step-2 event of w is its one-entry
    term, the step-1 event of (⟨w, k_0⟩/⟨x_0, k_0⟩) x_0, x_0 = w_1,0: A_2p − Σ γ_p' A_2p' is a combination of A_10 and
    the V_0q. -/
theorem structRel_corner [NeZero S] (hc : Reg c) (hβ : c.adam.β₁ = 0) {p : Fin S} {m : ℕ → ℝ}
    (h01 : ∑ b, kTok c (kapW c m 0) b * kTok c (kapW c m 1) b = 0)
    (hk : ∑ b, c.x 0 b * kTok c (kapW c m 0) b ≠ 0) (γ : Fin S → ℝ) (hγ0 : ∀ p', p ≤ p' → γ p' = 0)
    (hw : ∑ b, (kTok c (attnW (d := d) m 2 p) b - ∑ p', γ p' * kTok c (attnW (d := d) m 2 p') b)
      * kTok c (kapW c m 1) b = 0) :
    StructRel c 2 p m := by
  set k0 := kTok c (kapW c m 0)
  set k1 := kTok c (kapW c m 1)
  set a : Fin S → ℝ := fun q => attnW (d := d) m 2 p q - ∑ p', γ p' * attnW (d := d) m 2 p' q
  set w := kTok c a
  have hw1 : ∑ b, w b * k1 b = 0 := by simpa only [w, a, kTok_sub] using hw
  set lam := (∑ b, w b * k0 b) / ∑ b, c.x 0 b * k0 b
  have hk0 : ∑ b, k0 b * k0 b ≠ 0 := fun h => hk (by
    have hz := (sum_mul_self_eq_zero_iff _ _).1 h
    exact sum_eq_zero fun b _ => by rw [hz b (mem_univ b), mul_zero])
  set μ := (∑ b, w b * k0 b) / ∑ b, k0 b * k0 b
  refine ⟨γ, hγ0, fun t' p' => if t' = 1 ∧ p' = 0 then lam else 0, fun y => ?_⟩
  set b1 : Fin S → ℝ := fun q => ∑ p', (if 1 = 1 ∧ p' = 0 then lam else 0) * attnW (d := d) m 1 p' q
  have hb1 : kTok c b1 = fun b => lam * c.x 0 b := by
    have e : b1 = fun q => lam * attnW (d := d) m 1 0 q := funext fun q => by simp [b1]
    rw [e]
    funext b
    simp only [kTok, mul_assoc, ← mul_sum]
    rw [show ∑ q, attnW (d := d) m 1 0 q * c.x q b = kTok c (attnW (d := d) m 1 0) b from rfl,
      kTok_attnW_zero c (Fin.val_zero S)]
  rw [evt_two 0 hc, sum_evt_two 0 hc m y (fun t' p' => if t' = 1 ∧ p' = 0 then lam else 0)]
  -- the one-entry term is the step-1 event of b_1
  have hA := continuous_adS2 hc
  obtain ⟨L, hL⟩ := adS_pl hc 1
  have h1 := integral_proj (S := S) (T := 0) (k := ![k0]) (f := fun v => AdamMlp.adS c.adam (fun _ : Fin 1 => y 0 * v 0))
    (hL.continuous.comp (continuous_pi fun _ => continuous_const.mul (continuous_apply 0))).measurable
    (LocPL.comp_pl hL (F := fun _ _ ζ => y 0 * eTok S 0 k0 ζ) fun _ => (plx_const _).mul (plx_eTok S 0 _)) 1
    (v := kTok c b1) (w := w) fun i => by
      fin_cases i
      simp only [Fin.zero_eta, Fin.isValue, Matrix.cons_val_zero, hb1, one_mul, mul_sub, sum_sub_distrib,
        mul_left_comm _ lam, ← mul_sum]
      rw [show lam * ∑ b, k0 b * c.x 0 b = ∑ b, k0 b * w b from by
        rw [show ∑ b, k0 b * c.x 0 b = ∑ b, c.x 0 b * k0 b from sum_congr rfl fun _ _ => mul_comm _ _,
          div_mul_cancel₀ _ hk]
        exact sum_congr rfl fun _ _ => mul_comm _ _, sub_self]
  -- the two-entry term vanishes: project w onto k_0, then reflect along k_1
  have h2 := integral_proj (S := S) (T := 0) (k := ![k0, k1])
    (f := fun v => AdamMlp.adS c.adam ![y 0 * v 0, y 1 * v 1])
    (hA.comp (continuous_vec2 (continuous_const.mul (continuous_apply 0))
      (continuous_const.mul (continuous_apply 1)))).measurable
    (by simpa using plx_adS2 hc ((plx_const (y 0)).mul (plx_eTok S 0 k0)) ((plx_const (y 1)).mul (plx_eTok S 0 k1)))
    μ (v := k0) (w := w) fun i => by
      fin_cases i
      · show ∑ b, k0 b * (w b - μ * k0 b) = 0
        simp only [mul_sub, sum_sub_distrib, mul_left_comm _ μ, ← mul_sum]
        rw [show μ * ∑ b, k0 b * k0 b = ∑ b, w b * k0 b from div_mul_cancel₀ _ hk0, sub_eq_zero]
        exact sum_congr rfl fun _ _ => mul_comm _ _
      · show ∑ b, k1 b * (w b - μ * k0 b) = 0
        simp only [mul_sub, sum_sub_distrib, mul_left_comm _ μ, ← mul_sum]
        rw [(sum_congr rfl fun _ _ => mul_comm _ _).trans hw1,
          (sum_congr rfl fun _ _ => mul_comm _ _).trans h01, mul_zero, sub_zero]
  set f : (Fin 2 → ℝ) → ℝ := fun v => AdamMlp.adS c.adam ![y 0 * v 0, y 1 * v 1] * v 0
  have hfl := integral_flip (S := S) 0 h01 f
    ((hA.comp (continuous_vec2 (continuous_const.mul (continuous_apply 0))
      (continuous_const.mul (continuous_apply 1)))).mul (continuous_apply 0)).measurable
  have hodd : ∀ ξ, f ![eTok S 0 k0 ξ, -eTok S 0 k1 ξ] = -f ![eTok S 0 k0 ξ, eTok S 0 k1 ξ] := fun ξ => by
    simp only [f, Matrix.cons_val_zero, Matrix.cons_val_one, mul_neg, adS_neg_two hβ, neg_mul]
  simp only [hodd, integral_neg] at hfl
  have h0 : ∫ ξ, f ![eTok S 0 k0 ξ, eTok S 0 k1 ξ] ∂(stdPi (K S d 0)) = 0 := by linarith
  simp only [f, Matrix.cons_val_zero, Matrix.cons_val_one] at h0
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one] at h1 h2
  change _ + _ = ∫ ξ, AdamMlp.adS c.adam (fun _ : Fin 1 => y 0 * eTok S 0 k0 ξ) * eTok S 0 (kTok c b1) ξ
    ∂(stdPi (K S d 0))
  rw [show cTok c 0 a = eTok S 0 w from rfl, show cTok c 0 (kapW c m 0) = eTok S 0 k0 from rfl,
    show cTok c 0 (kapW c m 1) = eTok S 0 k1 from rfl, h1, h2, h0, mul_zero, add_zero, one_mul]

end TensorEngine.Programs.AttentionAdam.Prog
