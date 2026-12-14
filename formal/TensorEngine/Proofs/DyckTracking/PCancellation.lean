/- P484 Lemma 4.3: the cross moment with a first use carries the read-path weight, parameter derivatives included. -/
import TensorEngine.Proofs.DyckTracking.PBackward

open MeasureTheory ProbabilityTheory Real Filter Finset

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable GenX.NonSmooth VardimReal.Forward

local notation "γ" => gaussianReal 0 1

variable {ι C : Type} {M k t : ℕ} {p : ℕ} {U : Usage C M} {ρ : ι → ℝ} {bw : ι → ℕ → ℕ → ℝ}
  {Λ : ∀ k : ℕ, ι → Param p → Measure (Row k)} {Mn : ∀ k : ℕ, ι → Row k → Jet p} {Sd : ℕ → ι → Jet p}

/-- The jet of the Gaussian integration by parts (26): `s² ∫ (G(u,y) - G(u,0)) hn 1 0 s y dy`. -/
def firstJ (G : Row (t+1) → Jet p) (Sj : Jet p) (u : Row t) : Jet p :=
  mulJ Sj (mulJ Sj (kerJ 1 (fun y => G (append u y) - G (append u 0)) 0 Sj))

lemma chan_zero {S l : ℝ} {Sj : Jet p} (h : Std S l Sj) : Chan 0 S l (0 : Jet p) Sj where
  low_pos := h.low_pos
  meanBd _ _ _ := by simp
  stdBd := h.bd
  low := h.low
  regM := JReg.zero
  regS := h.reg
  measM _ := measurable_const
  measS := h.meas

/-- The amplitude factor of `firstJ`. -/
def firstFactor (S l : ℝ) (r p : ℕ) : ℝ := 2^p * (S * (2^p * (S * ((1 + S)^(r + 2*p) * kc r l p 1))))

lemma firstFactor_nonneg {S l : ℝ} (hS : 0 ≤ S) (hl : 0 < l) (r p : ℕ) : 0 ≤ firstFactor S l r p := by
  have := kc_nonneg hl r p 1
  unfold firstFactor
  positivity

lemma ctl_firstFactor {S l : ι → ℝ} (h1 : ∀ i, 1 ≤ ρ i) (hS : Ctl ρ S) (hl : Ctl ρ fun i => (l i)⁻¹) (r p : ℕ) :
    Ctl ρ fun i => firstFactor (S i) (l i) r p :=
  (Ctl.const ρ (2^p)).mul h1 (hS.mul h1 ((Ctl.const ρ (2^p)).mul h1 (hS.mul h1
    ((((Ctl.const ρ 1).add h1 hS).pow h1 (r + 2*p)).mul h1 (ctl_kc h1 hl r p 1)))))

section FirstJ

variable {A S l Wt : ℝ} {r : ℕ} {v : Mask p → ℕ → ℝ} {G : Row (t+1) → Jet p} {Sj : Jet p}

lemma firstJ_amp (hG : POsc A r v G) (hs : Std S l Sj) (hW : ∀ a, v a t ≤ Wt) (u : Row t) (a x) (hx : inside x) :
    |firstJ G Sj u a x| ≤ A * Wt * firstFactor S l r p * (1 + ‖u‖)^(r + 2*p) := by
  have hc := chan_zero hs
  have hS := hs.nonneg
  have hl := hs.low_pos
  have hA := hG.nonneg
  have T := tstCenter hG u (R := ‖u‖) le_rfl
  have K := kerJ_amp T hc 1
  have hsz : 1 + ‖u‖ + 0 + S ≤ (1 + ‖u‖) * (1 + S) ∧ 1 + 0 + S ≤ (1 + ‖u‖) * (1 + S) := by
    have := norm_nonneg u
    constructor <;> nlinarith
  have hC := ampC_row (q := r) (p := p) (l := l) (by positivity) (by positivity) hl hsz.1 hsz.2 1
  have hK : JBd (fun _ => A * Wt * ((1 + ‖u‖)^(r + 2*p) * ((1 + S)^(r + 2*p) * kc r l p 1)))
      (kerJ 1 (fun y => G (append u y) - G (append u 0)) 0 Sj) :=
    fun a x hx => (K a x hx).trans (mul_le_mul (mul_le_mul_of_nonneg_left (hW a) hA) hC
      (ampC_nonneg hl (by positivity) (by positivity) _ _ _) (by have := (hG.weights a t).trans (hW a); positivity))
  have hkc := kc_nonneg hl r p 1
  have hWt : 0 ≤ Wt := (hG.weights (base p) t).trans (hW _)
  have m1 := mulJ_bound (fun _ _ _ => le_rfl) (fun _ _ _ => le_rfl) (fun _ => hS) (fun _ => by positivity)
    hs.bd hK
  have m2 := mulJ_bound (fun _ _ _ => le_rfl) (fun _ _ _ => le_rfl) (fun _ => hS) (fun _ => by positivity)
    hs.bd m1
  refine (m2 a x hx).trans (le_of_eq ?_)
  unfold firstFactor
  ring

lemma firstJ_posc (hG : POsc A r v G) (hs : Std S l Sj) (hW : ∀ a, v a t ≤ Wt) :
    POsc (A * Wt * firstFactor S l r p) (r + 2*p) (fun _ _ => 2) (firstJ G Sj) := by
  have hc := chan_zero hs
  have hWt : 0 ≤ Wt := (hG.weights (base p) t).trans (hW _)
  have hAJ := mul_nonneg (mul_nonneg hG.nonneg hWt) (firstFactor_nonneg hs.nonneg hs.low_pos r p)
  refine ⟨hAJ, fun _ _ => zero_le_two, fun _ _ _ _ => le_rfl, ?_, fun u => ?_,
    fun u a x hx => firstJ_amp hG hs hW u a x hx, fun j hj u v _ a x hx => ?_⟩
  · refine JM.mulJ (fun _ => (hs.meas _).comp measurable_snd)
      (JM.mulJ (fun _ => (hs.meas _).comp measurable_snd) ?_)
    exact kerJ_meas 1 (Ω := Row t) (G := fun u y => G (append u y) - G (append u 0)) (M := fun _ => 0)
      (S := fun _ => Sj) ((hG.meas.comp (φ := fun z : Row t × ℝ => append z.1 z.2) (measurable_snoc t)).sub
        (hG.meas.comp (φ := fun z : Row t × ℝ => append z.1 0) ((measurable_snoc t).comp
          (measurable_fst.prodMk measurable_const)))) (fun _ => measurable_const)
      (fun _ => (hs.meas _).comp measurable_snd)
  · exact JReg.mulJ hs.reg (JReg.mulJ hs.reg (kerJ_reg 1 ((tstCenter hG u (R := ‖u‖) le_rfl).const
      (C := A * Wt) fun a => mul_le_mul_of_nonneg_left (hW a) hG.nonneg) hc))
  · have hu : ‖u‖ ≤ ‖(u, v)‖ := le_max_left _ _
    have hv : ‖v‖ ≤ ‖(u, v)‖ := le_max_right _ _
    have pu : (1 + ‖u‖)^(r + 2*p) ≤ (1 + ‖(u, v)‖)^(r + 2*p) := pow_le_pow_left₀ (by positivity) (by linarith) _
    have pv : (1 + ‖v‖)^(r + 2*p) ≤ (1 + ‖(u, v)‖)^(r + 2*p) := pow_le_pow_left₀ (by positivity) (by linarith) _
    calc |firstJ G Sj u a x - firstJ G Sj v a x| ≤ |firstJ G Sj u a x| + |firstJ G Sj v a x| := abs_sub _ _
      _ ≤ A * Wt * firstFactor S l r p * (1 + ‖(u, v)‖)^(r + 2*p) +
          A * Wt * firstFactor S l r p * (1 + ‖(u, v)‖)^(r + 2*p) :=
        add_le_add ((firstJ_amp hG hs hW u a x hx).trans (mul_le_mul_of_nonneg_left pu hAJ))
          ((firstJ_amp hG hs hW v a x hx).trans (mul_le_mul_of_nonneg_left pv hAJ))
      _ = A * Wt * firstFactor S l r p * 2 * (1 + ‖(u, v)‖)^(r + 2*p) := by ring

/-- Gaussian integration by parts: the zero-mean kernel of `y G(y)` is the kernel jet at Hermite order one. -/
lemma firstJ_value (hG : POsc A r v G) (hs : Std S l Sj) {x : Param p} (hx : inside x) (u : Row t) :
    kernel (fun _ => 0) (Sj (base p) x) (fun z => eg z t * G z (base p) x) u = firstJ G Sj u (base p) x := by
  have hs0 : 0 < Sj (base p) x := hs.low_pos.trans_le (hs.low x hx)
  set s := Sj (base p) x with hsdef
  let g := fun y => G (append u y) (base p) x
  have hgm : Measurable g := (hG.meas (base p)).comp
    (((measurable_snoc t).comp (measurable_const.prodMk measurable_id)).prodMk measurable_const)
  have e1 : kernel (fun _ => 0) s (fun z => eg z t * G z (base p) x) u = ∫ y, (y * g y) * hn 0 0 s y := by
    rw [integral_mul_hn (G := fun y => y * g y) (measurable_id.mul hgm) hs0 0 0]
    simp [kernel, he, eg_snoc_last, g, append]
  have e2 : ∫ y, (y * g y) * hn 0 0 s y = s^2 * ∫ y, g y * hn 1 0 s y := by
    rw [← integral_const_mul]
    refine integral_congr_ae (ae_of_all _ fun y => ?_)
    simp only [hn, he]
    field_simp
    simp
    field_simp
  have e3 : ∫ y, g y * hn 1 0 s y = ∫ y, (g y - g 0) * hn 1 0 s y :=
    integral_mul_hn_sub hgm (C := A) (R := ‖u‖) (e := r) (fun y => growth_append hG.nonneg
      (fun u' => hG.growth u' _ x hx) u y) hG.nonneg (norm_nonneg u) hs0 0 0 (g 0)
  rw [e1, e2, e3]
  unfold firstJ
  rw [mulJ_base, mulJ_base, kerJ_base]
  simp only [Pi.sub_apply, Pi.zero_apply, g]
  ring

end FirstJ

lemma eg_restrRow {n : ℕ} (h : t + 1 ≤ n) (u : Row n) : eg (GenX.restrRow h u) t = eg u t := by
  rw [GenX.eg_fin _ (Nat.lt_succ_self t), GenX.eg_fin _ (Nat.lt_of_succ_le h)]
  rfl

variable (U bw) in
/-- The cancellation bound at a first use `t` for one index: the cross moment is a regular jet in the parameter. -/
def CancelAt (Λ : ∀ k : ℕ, ι → Param p → Measure (Row k)) (k t q : ℕ) (i : ι) (X : ℝ) : Prop :=
  U.partners t = ∅ → ∀ (A : ℝ) (w : ℕ → ℝ) (F : Row k → Jet p), POsc A q (fun _ => w) F →
    ∃ G : Jet p, JReg G ∧ (∀ x, inside x → ∫ u, eg u t * F u (base p) x ∂Λ k i x = G (base p) x) ∧
      ∀ a x, inside x → |G a x| ≤ X * A * wbudget (bw i) k t w

variable (U ρ bw) in
/-- Lemma 4.3, uniformly over first uses and indices. -/
def PCancellation (Λ : ∀ k : ℕ, ι → Param p → Measure (Row k)) (k : ℕ) : Prop :=
  ∀ q : ℕ, ∃ (B : ℝ) (c : ℕ), 0 ≤ B ∧ ∀ t < k, ∀ i, CancelAt U bw Λ k t q i (B * ρ i ^ c)

theorem pcancel_at (h1 : ∀ i, 1 ≤ ρ i) (hs : ∀ j < k, PStep U ρ bw Λ Mn Sd j)
    (hp : ∀ j ≤ k, ∀ i x, inside x → IsProbabilityMeasure (Λ j i x))
    (hΛ0 : ∀ i x, Λ 0 i x = Measure.dirac Fin.elim0) (ht : t < k) (q : ℕ) :
    ∃ (B : ℝ) (c : ℕ), 0 ≤ B ∧ ∀ i, CancelAt U bw Λ k t q i (B * ρ i ^ c) := by
  obtain ⟨d, V, l, S, hV, hS, hl, hz, H⟩ := hs t ht
  obtain ⟨B₁, c₁, r₁, hB₁, hq₁⟩ := pbackward h1 (m := t+1) ht hs hp q
  have hst : ∀ j < t, PStep U ρ bw Λ Mn Sd j := fun j hj => hs j (hj.trans ht)
  have hpt : ∀ j ≤ t, ∀ i x, inside x → IsProbabilityMeasure (Λ j i x) := fun j hj => hp j (hj.trans ht.le)
  have reduce : ∀ (i : ι) (A : ℝ) (w : ℕ → ℝ) (F : Row k → Jet p), POsc A q (fun _ => w) F →
      ∃ (G₁ : Row (t+1) → Jet p) (v : Mask p → ℕ → ℝ), POsc (A * B₁ * ρ i ^ c₁) r₁ v G₁ ∧
        (∀ a, v a t ≤ wbudget (bw i) k t w) ∧ ∀ x, inside x →
          ∫ u, eg u t * F u (base p) x ∂Λ k i x = ∫ u, eg u t * G₁ u (base p) x ∂Λ (t+1) i x := by
    intro i A w F hF
    obtain ⟨G₁, v, hG₁, hv, hpair⟩ := hq₁ i A _ F hF
    refine ⟨G₁, v, hG₁, fun a => hv a t (Nat.lt_succ_self t), fun x hx => ?_⟩
    simpa only [eg_restrRow] using hpair x hx (fun u => eg u t) (measurable_eg _ t) (polyBounded_eg t)
  have cross {i : ι} {A : ℝ} {r : ℕ} {v : Mask p → ℕ → ℝ} {G₁ : Row (t+1) → Jet p} (hG₁ : POsc A r v G₁)
      {x : Param p} (hx : inside x) :
      ∫ u, eg u t * G₁ u (base p) x ∂Λ (t+1) i x =
        ∫ u, kernel (fun v => Mn t i v (base p) x) (Sd t i (base p) x) (fun z => eg z t * G₁ z (base p) x) u
          ∂Λ t i x := by
    have : ∀ i, IsProbabilityMeasure (Λ t i x) := fun i => hpt t le_rfl i x hx
    exact (H.at hx).integral i ((measurable_eg _ t).mul ((hG₁.meas _).comp (measurable_id.prodMk measurable_const)))
      ((polyBounded_eg t).mul ⟨_, _, fun u => hG₁.growth u _ x hx⟩)
  rcases H.branch with hstd | ⟨hm0, hs0⟩
  · obtain ⟨B₂, c₂, r₂, hB₂, hq₂⟩ := pbackward h1 (m := 0) (k := t) (Nat.zero_le t) hst hpt (r₁ + 2*p)
    obtain ⟨C₃, e₃, hC₃, hc₃⟩ := ctl_firstFactor h1 hS hl r₁ p
    refine ⟨B₁ * B₂ * C₃, c₁ + c₂ + e₃, by positivity, fun i hu A w F hF => ?_⟩
    obtain ⟨G₁, v, hG₁, hW, hval⟩ := reduce i A w F hF
    obtain ⟨G₂, v₂, hG₂, -, hpair₂⟩ := hq₂ i _ _ (firstJ G₁ (Sd t i)) (firstJ_posc hG₁ (hstd i) hW)
    have hρ := zero_le_one.trans (h1 i)
    have hWt : 0 ≤ wbudget (bw i) k t w := wbudget_nonneg (steps_nonneg hs i) fun j => hF.weights (base p) j
    refine ⟨G₂ Fin.elim0, hG₂.reg _, fun x hx => ?_, fun a x hx => ?_⟩
    · have hm : (fun v => Mn t i v (base p) x) = fun _ => 0 := funext fun v => hz hu i v _ x
      rw [hval x hx, cross hG₁ hx, hm]
      simp only [firstJ_value hG₁ (hstd i) hx]
      have := hpair₂ x hx (fun _ => 1) measurable_const (PolyBounded.const 1)
      simp only [one_mul] at this
      rw [this, hΛ0 i x, integral_dirac]
    · have hG := hG₂.growth Fin.elim0 a x hx
      have hn : ‖(Fin.elim0 : Row 0)‖ = 0 := by rw [Subsingleton.elim (Fin.elim0 : Row 0) 0, norm_zero]
      rw [hn, add_zero, one_pow, mul_one] at hG
      refine hG.trans ?_
      have hFF := (le_abs_self _).trans (hc₃ i)
      have hff := firstFactor_nonneg (hstd i).nonneg (hstd i).low_pos r₁ p
      have hA := hF.nonneg
      calc A * B₁ * ρ i ^ c₁ * wbudget (bw i) k t w * firstFactor (S i) (l i) r₁ p * B₂ * ρ i ^ c₂
          ≤ A * B₁ * ρ i ^ c₁ * wbudget (bw i) k t w * (C₃ * ρ i ^ e₃) * B₂ * ρ i ^ c₂ := by gcongr
        _ = B₁ * B₂ * C₃ * ρ i ^ (c₁ + c₂ + e₃) * A * wbudget (bw i) k t w := by ring
  · refine ⟨0, 0, le_rfl, fun i hu A w F hF => ⟨fun _ _ => 0, JReg.zero, fun x hx => ?_, fun a x hx => by simp⟩⟩
    obtain ⟨G₁, v, hG₁, hW, hval⟩ := reduce i A w F hF
    rw [hval x hx, cross hG₁ hx]
    simp [kernel, hm0, hs0, append, eg_snoc_last]

theorem pcancellation (h1 : ∀ i, 1 ≤ ρ i) (hs : ∀ j < k, PStep U ρ bw Λ Mn Sd j)
    (hp : ∀ j ≤ k, ∀ i x, inside x → IsProbabilityMeasure (Λ j i x))
    (hΛ0 : ∀ i x, Λ 0 i x = Measure.dirac Fin.elim0) : PCancellation U ρ bw Λ k := fun q =>
  exists_uniform h1 (P := fun t i X => CancelAt U bw Λ k t q i X)
    (fun t i X X' hX hP hu A w F hF => by
      obtain ⟨G, hG, hv, hb⟩ := hP hu A w F hF
      exact ⟨G, hG, hv, fun a x hx => (hb a x hx).trans (mul_le_mul_of_nonneg_right
        (mul_le_mul_of_nonneg_right hX hF.nonneg) (wbudget_nonneg (steps_nonneg hs i) fun j => hF.weights (base p) j))⟩)
    fun t ht => pcancel_at h1 hs hp hΛ0 ht q

end TensorEngine.DyckTracking
