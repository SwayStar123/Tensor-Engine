/- The k = 2 draw as a tuple `(r, G, ξ, w)` (the past, the three uses of the hidden weight) with its exact one-step
   quantities, and its law as a function of two iid row families (`law_k2`). -/
import Mathlib.Basic.Real.Sign
import TensorEngine.Soundness.Resp
import TensorEngine.Soundness.GaussLayer2
import TensorEngine.Soundness.BackpropStep

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (CvP Tight stdPi stdG)

/-! ## T2 / T3 definitions: the k = 2 draw as a tuple, and its exact one-step quantities -/

section Tuple

/-- `(((r, G), ξ), w)`: the entries outside W_h, `G = Z_h û`, `ξ = Z_hᵀ bp₁`, `w = Z_h u'` (û = unit φ(h₀)). -/
abbrev X2 (d n : ℕ) := (((HidRest 2 d n 0 → ℝ) × (Fin n → ℝ)) × (Fin n → ℝ)) × (Fin n → ℝ)

variable {d n : ℕ}

lemma in_not_hid (j : Fin n) (a : Fin d) : ¬ layer (.inl (j, a) : Par 2 d n) = hidL (0 : Fin (2 - 1)) := by
  simp [layer, hidL]

lemma out_not_hid (i : Fin n) : ¬ layer (.inr (.inr i) : Par 2 d n) = hidL (0 : Fin (2 - 1)) := by
  simp [layer, hidL, Fin.ext_iff]

/-- The readout entry Z_out,i of the past. -/
def zOut (r : HidRest 2 d n 0 → ℝ) (i : Fin n) : ℝ := r ⟨.inr (.inr i), out_not_hid i⟩

variable (S : Setup 2 d)

/-- h₀ (a function of the past). -/
def k2h0 (r : HidRest 2 d n 0 → ℝ) : Fin n → ℝ := S.hInit (xstar 2) (hidAsm 0 r 0) 0

/-- The init draw with W_h replaced by `G ûᵀ`: what the init passes read of W_h. -/
def k2z (r : HidRest 2 d n 0 → ℝ) (G : Fin n → ℝ) : Par 2 d n → ℝ := hidAsm 0 r (rk1 (hidU S 0 (xstar 2) r) G)

/-- h₁ = c₁ rms(u) G. -/
def k2h1 (r : HidRest 2 d n 0 → ℝ) (G : Fin n → ℝ) : Fin n → ℝ := S.hInit (xstar 2) (k2z S r G) 1

/-- s = sign ℓ'(f₀). -/
def k2sgn (r : HidRest 2 d n 0 → ℝ) (G : Fin n → ℝ) : ℝ := Real.sign (deriv S.ℓ (S.f0 (xstar 2) (k2z S r G)))

/-- bp₁ = c₂ n⁻¹ Z_out ⊙ φ'(h₁). -/
def k2Y (r : HidRest 2 d n 0 → ℝ) (G : Fin n → ℝ) : Fin n → ℝ := hidY S 0 (xstar 2) r G

/-- φ'(h₀) ⊙ ξ: bp₀ up to the positive factor c₁ n^-1/2. -/
def k2b (r : HidRest 2 d n 0 → ℝ) (ξ : Fin n → ℝ) : Fin n → ℝ := fun j => deriv S.φ (k2h0 S r j) * ξ j

/-- The stepped h₀' = h₀ - s Λ(b / rms b). -/
def k2h0' (r : HidRest 2 d n 0 → ℝ) (G ξ : Fin n → ℝ) : Fin n → ℝ :=
  fun j => k2h0 S r j - k2sgn S r G * S.lamK (k2b S r ξ j / rms (k2b S r ξ))

/-- u' = φ(h₀'), the third input of Z_h (the `U` of `gaussLayerT2`). -/
def k2U (p : ((HidRest 2 d n 0 → ℝ) × (Fin n → ℝ)) × (Fin n → ℝ)) : Fin n → ℝ := S.φ ∘ k2h0' S p.1.1 p.1.2 p.2

/-- F_n(t) = (1/n) Σ_j dn(s t û_j) u'_j (û = u / rms u): ΔW_h u' = -c₁μ F_n(bp₁ / rms bp₁). -/
def k2F (r : HidRest 2 d n 0 → ℝ) (G ξ : Fin n → ℝ) (t : ℝ) : ℝ :=
  (∑ j, S.dnK (k2sgn S r G * t * (hidIn 0 S (xstar 2) r j / rms (hidIn 0 S (xstar 2) r))) *
    S.φ (k2h0' S r G ξ j)) / n

/-- h₁' = c₁ n^-1/2 w - c₁μ F_n(ŷ). -/
def k2h1' (x : X2 d n) : Fin n → ℝ := fun i =>
  S.c (hidL 0, .sigma) * (n : ℝ) ^ xstar 2 (hidL 0, .sigma) * x.2 i -
    S.c (hidL 0, .mu) * k2F S x.1.1.1 x.1.1.2 x.1.2 (k2Y S x.1.1.1 x.1.1.2 i / rms (k2Y S x.1.1.1 x.1.1.2))

/-- The readout coherence as a function of the tuple. -/
def k2coh (x : X2 d n) : ℝ :=
  (∑ i, zOut x.1.1.1 i * (S.φ (k2h1' S x i) - S.φ (k2h1 S x.1.1.1 x.1.1.2 i))) / n

/-- The output change as a function of the tuple: c₂ coh - c₂μ s (1/n) Σ dn(φ(h₁)/r₁) φ(h₁'). -/
def k2out (x : X2 d n) : ℝ :=
  S.c (Fin.last 2, .sigma) * k2coh S x - S.c (Fin.last 2, .mu) * k2sgn S x.1.1.1 x.1.1.2 *
    ((∑ i, S.dnK (S.φ (k2h1 S x.1.1.1 x.1.1.2 i) / rms (S.φ ∘ k2h1 S x.1.1.1 x.1.1.2)) * S.φ (k2h1' S x i)) / n)

/-- Where a normaliser vanishes: u, bp₁, bp₀, ℓ'(f₀) or φ(h₁) is 0. -/
def k2Bad : Set (X2 d n) :=
  {x | rms (hidIn 0 S (xstar 2) x.1.1.1) = 0 ∨ rms (k2Y S x.1.1.1 x.1.1.2) = 0 ∨ rms (k2b S x.1.1.1 x.1.2) = 0 ∨
    deriv S.ℓ (S.f0 (xstar 2) (k2z S x.1.1.1 x.1.1.2)) = 0 ∨ rms (S.φ ∘ k2h1 S x.1.1.1 x.1.1.2) = 0}

/-- The tuple of a draw: the left side of `gaussLayerT2` at u = û, Y = bp₁, U = u'. -/
def k2Map (z : Par 2 d n → ℝ) : X2 d n :=
  let r := (hidSplit 0 z).1
  let W := (hidSplit 0 z).2
  let G : Fin n → ℝ := fun i => ∑ j, W (i, j) * hidU S 0 (xstar 2) r j
  let ξ : Fin n → ℝ := fun j => ∑ i, W (i, j) * k2Y S r G i
  (((r, G), ξ), fun i => ∑ j, W (i, j) * k2U S ((r, G), ξ) j)

/-- The NonDeg bad set: some layer's gradient vanishes. -/
def k2BadZ (n : ℕ) : Set (Par 2 d n → ℝ) := {z | ∃ l, layerRms (S.grad (S.init (xstar 2) z)) l = 0}

end Tuple

/-! ## The tuple's law as a function of two iid row families -/

section Law

/-- j-rows (W_in row j, η_j). -/
abbrev JRows (d n : ℕ) := Fin n → Fin (d + 1) → ℝ

/-- i-rows (G_i, Z_out,i, ζ_i). -/
abbrev IRows (n : ℕ) := Fin n → Fin 3 → ℝ

/-- The row law: j-rows (the past) times i-rows. -/
def rowLaw (d n : ℕ) : Measure (JRows d n × IRows n) := (Limits.weightLaw n (d + 1)).prod (Limits.weightLaw n 3)

instance (d n : ℕ) : IsProbabilityMeasure (rowLaw d n) := by
  unfold rowLaw
  infer_instance

variable {d n : ℕ} (S : Setup 2 d)

/-- The past (W_in, Z_out) read off the rows. -/
def restOf (q : JRows d n × IRows n) : HidRest 2 d n 0 → ℝ := fun e =>
  match e.1 with
  | .inl (j, a) => q.1 j a.castSucc
  | .inr (.inl _) => 0
  | .inr (.inr i) => q.2 i 1

/-- The right side of `gaussLayerT2`, read off the rows (η = last j-coordinate, G, ζ = i-coordinates 0, 2). -/
def k2Of (q : JRows d n × IRows n) : X2 d n :=
  let r := restOf q
  let G : Fin n → ℝ := fun i => q.2 i 0
  let η : Fin n → ℝ := fun j => q.1 j (Fin.last d)
  let ζ : Fin n → ℝ := fun i => q.2 i 2
  let u := hidU S 0 (xstar 2) r
  let ξ := lawVec u G (k2Y S r G) η
  let U' := k2U S ((r, G), ξ)
  let v : Fin n → ℝ := fun j => U' j - (∑ l, u l * U' l) * u j
  (((r, G), ξ), fun i => (∑ l, u l * U' l) * G i + lawVec (unitDir (k2Y S r G)) η v ζ i)

/-- Regrouping the independent Gaussians (((r, G), η), ζ) into rows. -/
def k2Rows (q : (((HidRest 2 d n 0 → ℝ) × (Fin n → ℝ)) × (Fin n → ℝ)) × (Fin n → ℝ)) : JRows d n × IRows n :=
  (fun j => Fin.snoc (α := fun _ => ℝ) (fun a => q.1.1.1 ⟨.inl (j, a), in_not_hid j a⟩) (q.1.2 j),
    fun i => ![q.1.1.2 i, zOut q.1.1.1 i, q.2 i])

/-- Index of the independent entries on the source side: `((rest ⊕ G) ⊕ η) ⊕ ζ`. -/
private abbrev SrcIdx (d n : ℕ) := ((HidRest 2 d n 0 ⊕ Fin n) ⊕ Fin n) ⊕ Fin n

/-- Index of the row entries: j-rows `(j, a)`, `a ≤ d`, then i-rows `(i, c)`, `c < 3`. -/
private abbrev RowIdx (d n : ℕ) := (Fin n × Fin (d + 1)) ⊕ (Fin n × Fin 3)

private def rowTo : RowIdx d n → SrcIdx d n
  | .inl (j, a) => Fin.lastCases (motive := fun _ => SrcIdx d n) (.inl (.inr j))
      (fun a => .inl (.inl (.inl ⟨.inl (j, a), in_not_hid j a⟩))) a
  | .inr (i, c) => ![.inl (.inl (.inr i)), .inl (.inl (.inl ⟨.inr (.inr i), out_not_hid i⟩)), .inr i] c

private def rowFrom : SrcIdx d n → RowIdx d n
  | .inl (.inl (.inl ⟨.inl (j, a), _⟩)) => .inl (j, a.castSucc)
  | .inl (.inl (.inl ⟨.inr (.inl _), h⟩)) => absurd h (by simp [layer, hidL])
  | .inl (.inl (.inl ⟨.inr (.inr i), _⟩)) => .inr (i, 1)
  | .inl (.inl (.inr i)) => .inr (i, 0)
  | .inl (.inr j) => .inl (j, Fin.last d)
  | .inr i => .inr (i, 2)

private def rowEquiv : SrcIdx d n ≃ RowIdx d n where
  toFun := rowFrom
  invFun := rowTo
  left_inv := by
    rintro (((⟨(⟨j, a⟩ | ⟨m, i, l⟩ | i), h⟩ | i) | j) | i)
    · simp [rowFrom, rowTo]
    · exact absurd h (by simp [layer, hidL])
    · simp [rowFrom, rowTo]
    · simp [rowFrom, rowTo]
    · simp [rowFrom, rowTo]
    · simp [rowFrom, rowTo]
  right_inv := by
    rintro (⟨j, a⟩ | ⟨i, c⟩)
    · refine Fin.lastCases ?_ (fun a => ?_) a <;> simp [rowFrom, rowTo]
    · fin_cases c <;> simp [rowFrom, rowTo]

private lemma piCongrLeft_const {ι ι' : Type*} (e : ι ≃ ι') (f : ι → ℝ) (b : ι') :
    MeasurableEquiv.piCongrLeft (fun _ => ℝ) e f b = f (e.symm b) := by
  simp [MeasurableEquiv.coe_piCongrLeft, Equiv.piCongrLeft_apply]

private lemma sumPi_symm_inl {ι ι' : Type*} (f : ι → ℝ) (g : ι' → ℝ) (a : ι) :
    (MeasurableEquiv.sumPiEquivProdPi (fun _ : ι ⊕ ι' => ℝ)).symm (f, g) (.inl a) = f a := rfl

private lemma sumPi_symm_inr {ι ι' : Type*} (f : ι → ℝ) (g : ι' → ℝ) (a : ι') :
    (MeasurableEquiv.sumPiEquivProdPi (fun _ : ι ⊕ ι' => ℝ)).symm (f, g) (.inr a) = g a := rfl

private lemma sumPi_fst {ι ι' : Type*} (f : ι ⊕ ι' → ℝ) (a : ι) :
    (MeasurableEquiv.sumPiEquivProdPi (fun _ : ι ⊕ ι' => ℝ) f).1 a = f (.inl a) := rfl

private lemma sumPi_snd {ι ι' : Type*} (f : ι ⊕ ι' → ℝ) (a : ι') :
    (MeasurableEquiv.sumPiEquivProdPi (fun _ : ι ⊕ ι' => ℝ) f).2 a = f (.inr a) := rfl

private lemma mp_curry (n m : ℕ) : MeasurePreserving (MeasurableEquiv.curry (Fin n) (Fin m) ℝ)
    (Measure.pi fun _ : Fin n × Fin m => gaussianReal 0 1)
    (Measure.pi fun _ : Fin n => Measure.pi fun _ : Fin m => gaussianReal 0 1) := by
  refine ⟨MeasurableEquiv.measurable _, ?_⟩
  simp_rw [← Measure.infinitePi_eq_pi]
  exact Measure.infinitePi_map_curry fun _ _ => gaussianReal 0 1

private lemma mp_sum {ι ι' : Type*} [Fintype ι] [Fintype ι'] :
    MeasurePreserving (MeasurableEquiv.sumPiEquivProdPi (fun _ : ι ⊕ ι' => ℝ))
      (Measure.pi fun _ => gaussianReal 0 1)
      ((Measure.pi fun _ : ι => gaussianReal 0 1).prod (Measure.pi fun _ : ι' => gaussianReal 0 1)) :=
  measurePreserving_sumPiEquivProdPi (X := fun _ => ℝ) fun _ => gaussianReal 0 1

lemma mp_k2Rows (n : ℕ) : MeasurePreserving (k2Rows (d := d) (n := n))
    (((stdG (HidRest 2 d n 0)).prod (stdG (Fin n))).prod (stdG (Fin n)) |>.prod (stdG (Fin n))) (rowLaw d n) := by
  have m3 := (mp_sum (ι := HidRest 2 d n 0) (ι' := Fin n)).symm _
  have m2 := (mp_sum (ι := HidRest 2 d n 0 ⊕ Fin n) (ι' := Fin n)).symm _
  have m1 := (mp_sum (ι := (HidRest 2 d n 0 ⊕ Fin n) ⊕ Fin n) (ι' := Fin n)).symm _
  have hA := m1.comp ((m2.prod (MeasurePreserving.id _)).comp ((m3.prod (MeasurePreserving.id _)).prod
    (MeasurePreserving.id _)))
  have hB := measurePreserving_piCongrLeft (α := fun _ : RowIdx d n => ℝ) (fun _ => gaussianReal 0 1)
    (rowEquiv (d := d) (n := n))
  have hC := (mp_sum (ι := Fin n × Fin (d + 1)) (ι' := Fin n × Fin 3)).comp hB
  have hD := ((mp_curry n (d + 1)).prod (mp_curry n 3)).comp (hC.comp hA)
  convert hD using 1
  · funext q
    obtain ⟨⟨⟨r, G⟩, η⟩, ζ⟩ := q
    refine Prod.ext (funext fun j => funext fun a => ?_) (funext fun i => funext fun c => ?_)
    · refine Fin.lastCases ?_ (fun a => ?_) a <;>
        simp [k2Rows, rowEquiv, rowTo, piCongrLeft_const, sumPi_symm_inl, sumPi_symm_inr, sumPi_fst]
    · fin_cases c <;>
        simp [k2Rows, rowEquiv, rowTo, zOut, piCongrLeft_const, sumPi_symm_inl, sumPi_symm_inr, sumPi_snd]
  · rfl
  · rfl

private lemma measurable_sign : Measurable Real.sign := by
  have : Real.sign = fun x => if x < 0 then -1 else if 0 < x then 1 else 0 := by
    funext x
    rcases lt_trichotomy x 0 with h | h | h
    · simp [h, Real.sign_of_neg h]
    · simp [h]
    · simp [h, not_lt.2 h.le, Real.sign_of_pos h]
  rw [this]
  exact Measurable.ite measurableSet_Iio measurable_const
    (Measurable.ite measurableSet_Ioi measurable_const measurable_const)

private lemma measurable_f0 {k : ℕ} (S : Setup k d) (hφ : Continuous S.φ) (p : Coord k → ℝ) :
    Measurable fun z : Par k d n → ℝ => S.f0 p z := by
  have hθ : Measurable (S.init p : (Par k d n → ℝ) → Par k d n → ℝ) :=
    measurable_pi_iff.2 fun e => by
      simp only [Setup.init]
      fun_prop
  have := fun j => (measurable_pi_apply (Sum.inr (Sum.inr j))).comp hθ
  have := fun j => hφ.measurable.comp ((measurable_pre S hφ (k - 1) j).comp hθ)
  simp only [Setup.f0, Setup.out, Ops.linear_apply, mul_one]
  fun_prop

section Meas

variable {Ω : Type*} [MeasurableSpace Ω] {r : Ω → HidRest 2 d n 0 → ℝ} {G ξ : Ω → Fin n → ℝ}

private lemma measurable_k2h0 (hS : Hyp S) (hr : Measurable r) (j : Fin n) :
    Measurable fun ω => k2h0 S (r ω) j :=
  (measurable_hInit S hS.smooth.continuous (xstar 2) 0 j).comp ((measurable_hidAsm_left 0 0).comp hr)

private lemma measurable_k2z (hS : Hyp S) (hr : Measurable r) (hG : Measurable G) :
    Measurable fun ω => k2z S (r ω) (G ω) :=
  (hidSplit 0).symm.measurable.comp (hr.prodMk (measurable_pi_iff.2 fun ij =>
    ((measurable_pi_apply ij.1).comp hG).mul ((measurable_hidU 0 (xstar 2) hS.smooth.continuous ij.2).comp hr)))

private lemma measurable_k2h1 (hS : Hyp S) (hr : Measurable r) (hG : Measurable G) (i : Fin n) :
    Measurable fun ω => k2h1 S (r ω) (G ω) i :=
  (measurable_hInit S hS.smooth.continuous (xstar 2) 1 i).comp (measurable_k2z S hS hr hG)

private lemma measurable_k2sgn (hS : Hyp S) (hr : Measurable r) (hG : Measurable G) :
    Measurable fun ω => k2sgn S (r ω) (G ω) :=
  measurable_sign.comp ((hS.loss.continuous_deriv le_rfl).measurable.comp
    ((measurable_f0 S hS.smooth.continuous (xstar 2)).comp (measurable_k2z S hS hr hG)))

private lemma measurable_k2Y (hS : Hyp S) (hr : Measurable r) (hG : Measurable G) (i : Fin n) :
    Measurable fun ω => k2Y S (r ω) (G ω) i := by
  have := (measurable_hidY (S := S) 0 (xstar 2) hS i).comp (hr.prodMk hG)
  exact this

private lemma measurable_k2b (hS : Hyp S) (hr : Measurable r) (hξ : Measurable ξ) (j : Fin n) :
    Measurable fun ω => k2b S (r ω) (ξ ω) j :=
  ((hS.smooth.continuous_deriv le_rfl).measurable.comp (measurable_k2h0 S hS hr j)).mul
    ((measurable_pi_apply j).comp hξ)

private lemma measurable_k2h0' (hS : Hyp S) (hr : Measurable r) (hG : Measurable G) (hξ : Measurable ξ)
    (j : Fin n) : Measurable fun ω => k2h0' S (r ω) (G ω) (ξ ω) j := by
  obtain ⟨K, hK⟩ := lamK_lip S hS
  have hb := measurable_k2b S hS hr hξ
  have hrms : Measurable fun ω => rms (k2b S (r ω) (ξ ω)) := measurable_rms hb
  exact (measurable_k2h0 S hS hr j).sub ((measurable_k2sgn S hS hr hG).mul
    (hK.continuous.measurable.comp ((hb j).div hrms)))

lemma measurable_k2U (hS : Hyp S) : Measurable (k2U S (n := n)) := by
  refine measurable_pi_iff.2 fun j => hS.smooth.continuous.measurable.comp ?_
  have := measurable_k2h0' S hS (r := fun p : ((HidRest 2 d n 0 → ℝ) × (Fin n → ℝ)) × (Fin n → ℝ) => p.1.1)
    (G := fun p => p.1.2) (ξ := fun p => p.2)
    (measurable_fst.comp measurable_fst) (measurable_snd.comp measurable_fst) measurable_snd j
  exact this

private lemma measurable_k2F (hS : Hyp S) (hr : Measurable r) (hG : Measurable G) (hξ : Measurable ξ)
    {t : Ω → ℝ} (ht : Measurable t) : Measurable fun ω => k2F S (r ω) (G ω) (ξ ω) (t ω) := by
  obtain ⟨K, hK⟩ := dnK_lip S hS
  have hin : ∀ j, Measurable fun ω => hidIn 0 S (xstar 2) (r ω) j := fun j =>
    measurable_hidIn_apply 0 (xstar 2) hS.smooth.continuous j |>.comp hr
  have hrms : Measurable fun ω => rms (hidIn 0 S (xstar 2) (r ω)) := measurable_rms hin
  unfold k2F
  refine (Finset.measurable_sum _ fun j _ => ?_).div_const _
  exact (hK.continuous.measurable.comp ((((measurable_k2sgn S hS hr hG).mul ht)).mul ((hin j).div hrms))).mul
    (hS.smooth.continuous.measurable.comp (measurable_k2h0' S hS hr hG hξ j))

/-- `k2Map` as a function of the split draw (the left side of `gaussLayerT2`). -/
private def k2Tup (w : (HidRest 2 d n 0 → ℝ) × (Fin n × Fin n → ℝ)) : X2 d n :=
  let G : Fin n → ℝ := fun i => ∑ j, w.2 (i, j) * hidU S 0 (xstar 2) w.1 j
  let ξ : Fin n → ℝ := fun j => ∑ i, w.2 (i, j) * k2Y S w.1 G i
  (((w.1, G), ξ), fun i => ∑ j, w.2 (i, j) * k2U S ((w.1, G), ξ) j)

private lemma k2Map_eq (z : Par 2 d n → ℝ) : k2Map S z = k2Tup S (hidSplit 0 z) := rfl

private lemma measurable_k2Tup (hS : Hyp S) : Measurable (k2Tup S (n := n)) := by
  have hr : Measurable fun w : (HidRest 2 d n 0 → ℝ) × (Fin n × Fin n → ℝ) => w.1 := measurable_fst
  have hW : ∀ i j, Measurable fun w : (HidRest 2 d n 0 → ℝ) × (Fin n × Fin n → ℝ) => w.2 (i, j) :=
    fun i j => (measurable_pi_apply (i, j)).comp measurable_snd
  have hG : Measurable fun w : (HidRest 2 d n 0 → ℝ) × (Fin n × Fin n → ℝ) =>
      fun i => ∑ j, w.2 (i, j) * hidU S 0 (xstar 2) w.1 j :=
    measurable_pi_iff.2 fun i => Finset.measurable_sum _ fun j _ =>
      (hW i j).mul ((measurable_hidU 0 (xstar 2) hS.smooth.continuous j).comp hr)
  have hξ : Measurable fun w : (HidRest 2 d n 0 → ℝ) × (Fin n × Fin n → ℝ) =>
      fun j => ∑ i, w.2 (i, j) * k2Y S w.1 (fun i => ∑ j, w.2 (i, j) * hidU S 0 (xstar 2) w.1 j) i :=
    measurable_pi_iff.2 fun j => Finset.measurable_sum _ fun i _ =>
      (hW i j).mul (measurable_k2Y S hS hr hG i)
  have hU := (measurable_k2U S hS).comp ((hr.prodMk hG).prodMk hξ)
  refine ((hr.prodMk hG).prodMk hξ).prodMk (measurable_pi_iff.2 fun i => Finset.measurable_sum _ fun j _ => ?_)
  exact (hW i j).mul ((measurable_pi_apply j).comp hU)

lemma measurable_k2Map (hS : Hyp S) : Measurable (k2Map S (n := n)) :=
  (measurable_k2Tup S hS).comp (hidSplit 0).measurable

private lemma measurable_restOf : Measurable (restOf (d := d) (n := n)) := by
  refine measurable_pi_iff.2 fun e => ?_
  obtain ⟨e, he⟩ := e
  rcases e with ⟨j, a⟩ | ⟨m, i, l⟩ | i
  · exact (measurable_pi_apply a.castSucc).comp ((measurable_pi_apply j).comp measurable_fst)
  · exact measurable_const
  · exact (measurable_pi_apply 1).comp ((measurable_pi_apply i).comp measurable_snd)

lemma measurable_k2Of (hS : Hyp S) : Measurable (k2Of S (n := n)) := by
  have hr : Measurable fun q : JRows d n × IRows n => restOf q := measurable_restOf
  have hG : Measurable fun q : JRows d n × IRows n => fun i => q.2 i 0 :=
    measurable_pi_iff.2 fun i => (measurable_pi_apply 0).comp ((measurable_pi_apply i).comp measurable_snd)
  have hη : Measurable fun q : JRows d n × IRows n => fun j => q.1 j (Fin.last d) :=
    measurable_pi_iff.2 fun j => (measurable_pi_apply _).comp ((measurable_pi_apply j).comp measurable_fst)
  have hζ : Measurable fun q : JRows d n × IRows n => fun i => q.2 i 2 :=
    measurable_pi_iff.2 fun i => (measurable_pi_apply 2).comp ((measurable_pi_apply i).comp measurable_snd)
  have hu : Measurable fun q : JRows d n × IRows n => hidU S 0 (xstar 2) (restOf q) :=
    measurable_pi_iff.2 fun j => (measurable_hidU 0 (xstar 2) hS.smooth.continuous j).comp hr
  have hY : Measurable fun q : JRows d n × IRows n => k2Y S (restOf q) fun i => q.2 i 0 :=
    measurable_pi_iff.2 fun i => measurable_k2Y S hS hr hG i
  have hξ := measurable_lawVec hu hG hY hη
  have hU := (measurable_k2U S hS).comp ((hr.prodMk hG).prodMk hξ)
  have hv := measurable_perp hu hU
  have hl := measurable_lawVec (measurable_pi_iff.2 fun j => measurable_unitDir (a := fun q : JRows d n × IRows n =>
    k2Y S (restOf q) fun i => q.2 i 0) (fun i => (measurable_pi_apply i).comp hY) j) hη hv hζ
  refine ((hr.prodMk hG).prodMk hξ).prodMk (measurable_pi_iff.2 fun i => ?_)
  have := fun l => (measurable_pi_apply l).comp hu
  have := fun l => (measurable_pi_apply l).comp hU
  have := (measurable_pi_apply i).comp hG
  have := (measurable_pi_apply i).comp hl
  fun_prop

private lemma measurable_k2h1' (hS : Hyp S) (i : Fin n) : Measurable fun x : X2 d n => k2h1' S x i := by
  have hr : Measurable fun x : X2 d n => x.1.1.1 := measurable_fst.comp (measurable_fst.comp measurable_fst)
  have hG : Measurable fun x : X2 d n => x.1.1.2 := measurable_snd.comp (measurable_fst.comp measurable_fst)
  have hξ : Measurable fun x : X2 d n => x.1.2 := measurable_snd.comp measurable_fst
  have hY := measurable_k2Y S hS hr hG
  have ht : Measurable fun x : X2 d n => k2Y S x.1.1.1 x.1.1.2 i / rms (k2Y S x.1.1.1 x.1.1.2) :=
    (hY i).div (measurable_rms hY)
  have hw := (measurable_pi_apply i).comp (measurable_snd : Measurable fun x : X2 d n => x.2)
  have hF := measurable_k2F S hS hr hG hξ ht
  unfold k2h1'
  fun_prop

lemma measurable_k2coh (hS : Hyp S) : Measurable (k2coh S (n := n)) := by
  have hr : Measurable fun x : X2 d n => x.1.1.1 := measurable_fst.comp (measurable_fst.comp measurable_fst)
  have := fun i => (measurable_pi_apply (⟨.inr (.inr i), out_not_hid i⟩ : HidRest 2 d n 0)).comp hr
  have := fun i => measurable_k2h1 S hS hr (measurable_snd.comp (measurable_fst.comp measurable_fst)) i
  have := fun i : Fin n => measurable_k2h1' S hS i
  have := hS.smooth.continuous.measurable
  unfold k2coh zOut
  fun_prop

lemma measurable_k2out (hS : Hyp S) : Measurable (k2out S (n := n)) := by
  obtain ⟨K, hK⟩ := dnK_lip S hS
  have hr : Measurable fun x : X2 d n => x.1.1.1 := measurable_fst.comp (measurable_fst.comp measurable_fst)
  have hG : Measurable fun x : X2 d n => x.1.1.2 := measurable_snd.comp (measurable_fst.comp measurable_fst)
  have h1 := measurable_k2h1 S hS hr hG
  have hφ := hS.smooth.continuous.measurable
  have hr1 : Measurable fun x : X2 d n => rms (S.φ ∘ k2h1 S x.1.1.1 x.1.1.2) :=
    measurable_rms fun i => hφ.comp (h1 i)
  have := measurable_k2coh S hS (n := n)
  have := measurable_k2sgn S hS hr hG
  have : ∀ i : Fin n, Measurable fun x : X2 d n =>
      S.dnK (S.φ (k2h1 S x.1.1.1 x.1.1.2 i) / rms (S.φ ∘ k2h1 S x.1.1.1 x.1.1.2)) := fun i =>
    hK.continuous.measurable.comp ((hφ.comp (h1 i)).div hr1)
  have : ∀ i : Fin n, Measurable fun x : X2 d n => S.φ (k2h1' S x i) := fun i =>
    hφ.comp (measurable_k2h1' S hS i)
  unfold k2out
  fun_prop

lemma measurableSet_k2Bad (hS : Hyp S) : MeasurableSet (k2Bad S (n := n)) := by
  have hr : Measurable fun x : X2 d n => x.1.1.1 := measurable_fst.comp (measurable_fst.comp measurable_fst)
  have hG : Measurable fun x : X2 d n => x.1.1.2 := measurable_snd.comp (measurable_fst.comp measurable_fst)
  have hξ : Measurable fun x : X2 d n => x.1.2 := measurable_snd.comp measurable_fst
  have hφ := hS.smooth.continuous
  have hin := fun j => measurable_hidIn_apply (S := S) 0 (xstar 2) hφ j |>.comp hr
  have h0 : Measurable fun x : X2 d n => deriv S.ℓ (S.f0 (xstar 2) (k2z S x.1.1.1 x.1.1.2)) :=
    (hS.loss.continuous_deriv le_rfl).measurable.comp
      ((measurable_f0 S hφ (xstar 2)).comp (measurable_k2z S hS hr hG))
  have e := fun {f : X2 d n → ℝ} (hf : Measurable f) => measurableSet_eq_fun hf (measurable_const (a := (0 : ℝ)))
  simp only [k2Bad, Set.ofPred_or]
  refine (e (measurable_rms hin)).union ((e (measurable_rms (measurable_k2Y S hS hr hG))).union
    ((e (measurable_rms (measurable_k2b S hS hr hξ))).union ((e h0).union
    (e (measurable_rms fun i => hφ.measurable.comp (measurable_k2h1 S hS hr hG i))))))

end Meas


private lemma restOf_k2Rows (q : (((HidRest 2 d n 0 → ℝ) × (Fin n → ℝ)) × (Fin n → ℝ)) × (Fin n → ℝ)) :
    restOf (k2Rows q) = q.1.1.1 := by
  funext ⟨e, he⟩
  rcases e with ⟨j, a⟩ | ⟨m, i, l⟩ | i
  · simp [restOf, k2Rows]
  · exact absurd he (by simp [layer, hidL])
  · simp [restOf, k2Rows, zOut]

/-- The tuple of a draw has the law of `k2Of` of the rows (`mp_hidSplit`, `gaussLayerT2`, `mp_k2Rows`). -/
theorem law_k2 (hS : Hyp S) (hn : 0 < n) : (law 2 d n).map (k2Map S) = (rowLaw d n).map (k2Of S) := by
  have hφ := hS.smooth.continuous
  have hu : Measurable (hidU S 0 (xstar 2) : (HidRest 2 d n 0 → ℝ) → Fin n → ℝ) :=
    measurable_pi_iff.2 fun j => measurable_hidU 0 (xstar 2) hφ j
  have hY : Measurable fun p : (HidRest 2 d n 0 → ℝ) × (Fin n → ℝ) => k2Y S p.1 p.2 :=
    measurable_pi_iff.2 fun i => measurable_k2Y S hS measurable_fst measurable_snd i
  have hL : (law 2 d n).map (k2Map S) =
      ((stdG (HidRest 2 d n 0)).prod (stdG (Fin n × Fin n))).map (k2Tup S) := by
    rw [show k2Map S = k2Tup S ∘ hidSplit 0 from funext (k2Map_eq S),
      ← Measure.map_map (measurable_k2Tup S hS) (hidSplit 0).measurable, (mp_hidSplit 0 n).map_eq]
  have hT := gaussLayerT2 (stdG (HidRest 2 d n 0)) (hidU S 0 (xstar 2)) hu (fun r => sum_sq_unitDir hn _)
    (fun p => k2Y S p.1 p.2) hY (k2U S) (measurable_k2U S hS)
  rw [hL, ← (mp_k2Rows n).map_eq, Measure.map_map (measurable_k2Of S hS) (mp_k2Rows n).measurable]
  refine hT.trans ?_
  congr 1
  funext q
  have hη : (fun j => (k2Rows q).1 j (Fin.last d)) = q.1.2 := by
    funext j
    simp [k2Rows]
  simp only [Function.comp_apply, k2Of, restOf_k2Rows, hη]
  rfl

end Law

end TensorEngine.Soundness
