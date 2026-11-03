import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep
import TensorEngine.Proofs.Programs.General.X.MCalc
import TensorEngine.Proofs.Programs.General.X.MlpT

/-! Identification of the literal two-step training program at target 1 with the closed law `f2`. -/

open MeasureTheory ProbabilityTheory
open TensorEngine.Programs.GenX
open TensorEngine.Programs (eg sg cls oppClass stdPi cholRec usedLater cholRec_diag cholRec_lt_same map_coord)

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

namespace IdentifyTwo

variable (η : ℝ)

/-! ### The program's inputs and moments -/

/-- The input map of the two-step program. -/
abbrev φ2 : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := tPhi Real.tanh d (fun f => f - 1) η 2

/-- The moment map of the two-step program. -/
abbrev ψ2 : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := tPsi Real.tanh d (fun f => f - 1) η 2

lemma h2F_zero (u m : ℕ → ℝ) : h2F Real.tanh d (fun f => f - 1) η 2 u m 0 = u 4 := by
  rw [h2F]
  simp [fIdx, bsz]

lemma h2F_one (u m : ℕ → ℝ) : h2F Real.tanh d (fun f => f - 1) η 2 u m 1 =
    u 11 - η * (m 9 * ((m 5 - 1) * u 1 * d (u 4))) := by
  rw [h2F]
  simp [fIdx, pIdx, outIdx, bsz, h2F_zero]

lemma h2F_two (u m : ℕ → ℝ) : h2F Real.tanh d (fun f => f - 1) η 2 u m 2 =
    u 18 - η * (m 16 * ((m 5 - 1) * u 1 * d (u 4)) + m 17 * ((m 12 - 1) *
      (u 1 - η * ((m 5 - 1) * Real.tanh (u 4))) * d (h2F Real.tanh d (fun f => f - 1) η 2 u m 1))) := by
  rw [h2F]
  simp [fIdx, pIdx, outIdx, bsz, h2F_zero, Fin.sum_univ_succ]

/-- h1_1 from the G-vars. -/
lemma h1F_one (u m : ℕ → ℝ) : h1F Real.tanh d η 2 u m 1 = u 0 - η * u 8 * d (u 0) := by
  simp [h1F, bIdx, bsz]

lemma h1F_two (u m : ℕ → ℝ) : h1F Real.tanh d η 2 u m 2 =
    h1F Real.tanh d η 2 u m 1 - η * (u 15 - η * (m 13 * Real.tanh (u 0))) * d (h1F Real.tanh d η 2 u m 1) := by
  rw [h1F]
  simp [h1F, bIdx, qIdx, bsz]

lemma vF_zero (u m : ℕ → ℝ) : vF Real.tanh d (fun f => f - 1) η 2 u m 0 = u 1 := by
  simp [vF]

lemma vF_one (u m : ℕ → ℝ) : vF Real.tanh d (fun f => f - 1) η 2 u m 1 =
    u 1 - η * ((m 5 - 1) * Real.tanh (u 4)) := by
  simp [vF, outIdx, bsz, h2F_zero]

lemma vF_two (u m : ℕ → ℝ) : vF Real.tanh d (fun f => f - 1) η 2 u m 2 =
    u 1 - η * ((m 5 - 1) * Real.tanh (u 4) +
      (m 12 - 1) * Real.tanh (h2F Real.tanh d (fun f => f - 1) η 2 u m 1)) := by
  simp [vF, outIdx, bsz, h2F_zero, Fin.sum_univ_succ]

variable {η} {a : ℕ} (m u : Fin a → ℝ)

lemma phi_four (ha : a = 4) : φ2 η a m u = Real.tanh (eg u 0) := by
  subst ha
  simp [tPhi, posOf, stepOf, bsz, h1F]

lemma phi_eight (ha : a = 8) : φ2 η a m u = (eg m 5 - 1) * eg u 1 * d (eg u 4) := by
  subst ha
  simp [tPhi, posOf, stepOf, bsz, d2F, vF_zero, h2F_zero, outIdx]

lemma phi_eleven (ha : a = 11) : φ2 η a m u = Real.tanh (eg u 0 - η * eg u 8 * d (eg u 0)) := by
  subst ha
  simp [tPhi, posOf, stepOf, bsz, h1F_one]

lemma phi_fifteen (ha : a = 15) : φ2 η a m u = (eg m 12 - 1) * (eg u 1 - η * ((eg m 5 - 1) *
    Real.tanh (eg u 4))) * d (eg u 11 - η * (eg m 9 * ((eg m 5 - 1) * eg u 1 * d (eg u 4)))) := by
  subst ha
  simp [tPhi, posOf, stepOf, bsz, d2F, vF_one, h2F_one, outIdx]

lemma phi_eighteen (ha : a = 18) : φ2 η a m u = Real.tanh (eg u 0 - η * eg u 8 * d (eg u 0) -
    η * (eg u 15 - η * (eg m 13 * Real.tanh (eg u 0))) * d (eg u 0 - η * eg u 8 * d (eg u 0))) := by
  subst ha
  simp [tPhi, posOf, stepOf, bsz, h1F_two, h1F_one]

lemma phi_placeholder (h : ¬ isW 2 a) : φ2 η a m u = 1 := by
  unfold isW at h
  simp only [tPhi]
  split_ifs with h1 h2
  · exact absurd ⟨h1.1, Or.inl h1.2⟩ h
  · exact absurd ⟨h2.1, Or.inr h2.2⟩ h
  · rfl

lemma psi_five (ha : a = 5) : ψ2 η a m u = eg u 1 * Real.tanh (eg u 4) := by
  subst ha
  simp [tPsi, posOf, stepOf, bsz, vF_zero, h2F_zero]

lemma psi_nine (ha : a = 9) : ψ2 η a m u = Real.tanh (eg u 0) * Real.tanh (eg u 0 - η * eg u 8 * d (eg u 0)) := by
  subst ha
  simp [tPsi, posOf, stepOf, bsz, h1F_one, h1F]

lemma psi_twelve (ha : a = 12) : ψ2 η a m u = (eg u 1 - η * ((eg m 5 - 1) * Real.tanh (eg u 4))) *
    Real.tanh (eg u 11 - η * (eg m 9 * ((eg m 5 - 1) * eg u 1 * d (eg u 4)))) := by
  subst ha
  simp [tPsi, posOf, stepOf, bsz, vF_one, h2F_one]

lemma psi_thirteen (ha : a = 13) : ψ2 η a m u = ((eg m 5 - 1) * eg u 1 * d (eg u 4)) *
    ((eg m 12 - 1) * (eg u 1 - η * ((eg m 5 - 1) * Real.tanh (eg u 4))) *
      d (eg u 11 - η * (eg m 9 * ((eg m 5 - 1) * eg u 1 * d (eg u 4))))) := by
  subst ha
  simp [tPsi, posOf, stepOf, bsz, d2F, vF_zero, vF_one, h2F_zero, h2F_one, outIdx]

lemma psi_sixteen (ha : a = 16) : ψ2 η a m u = Real.tanh (eg u 0) * Real.tanh (eg u 0 - η * eg u 8 *
    d (eg u 0) - η * (eg u 15 - η * (eg m 13 * Real.tanh (eg u 0))) * d (eg u 0 - η * eg u 8 * d (eg u 0))) := by
  subst ha
  simp [tPsi, posOf, stepOf, bsz, h1F_two, h1F_one, h1F]

lemma psi_seventeen (ha : a = 17) : ψ2 η a m u = Real.tanh (eg u 0 - η * eg u 8 * d (eg u 0)) *
    Real.tanh (eg u 0 - η * eg u 8 * d (eg u 0) - η * (eg u 15 - η * (eg m 13 * Real.tanh (eg u 0))) *
      d (eg u 0 - η * eg u 8 * d (eg u 0))) := by
  subst ha
  simp [tPsi, posOf, stepOf, bsz, h1F_two, h1F_one]

lemma psi_nineteen (ha : a = 19) : ψ2 η a m u =
    (eg u 1 - η * ((eg m 5 - 1) * Real.tanh (eg u 4) + (eg m 12 - 1) *
      Real.tanh (eg u 11 - η * (eg m 9 * ((eg m 5 - 1) * eg u 1 * d (eg u 4)))))) *
    Real.tanh (eg u 18 - η * (eg m 16 * ((eg m 5 - 1) * eg u 1 * d (eg u 4)) + eg m 17 * ((eg m 12 - 1) *
      (eg u 1 - η * ((eg m 5 - 1) * Real.tanh (eg u 4))) *
        d (eg u 11 - η * (eg m 9 * ((eg m 5 - 1) * eg u 1 * d (eg u 4))))))) := by
  subst ha
  simp [tPsi, posOf, stepOf, bsz, vF_two, h2F_two, h2F_one]

/-! ### The limit row map at stage 19 -/

variable (η)

/-- The limit parameters of the two-step program (horizon `tK 2 = 23`). -/
abbrev par (k : ℕ) : ParG k := thetaStarG (tMat 2) (tTr 2) (fun _ => 1) (φ2 η) (ψ2 η) 23 k

/-- The stage-19 G-var row. -/
abbrev rowZ (ζ : Fin 19 → ℝ) : Fin 19 → ℝ := zG (tMat 2) (tTr 2) (fun _ => 1) (φ2 η) 19 (par η 19) ζ

/-- The stage-19 Gram-Schmidt direction of instruction i. -/
abbrev dirZ (ζ : Fin 19 → ℝ) (i : ℕ) : ℝ := sg (stG (tMat 2) (tTr 2) (fun _ => 1) (φ2 η) 19 (par η 19) ζ) 1 i

/-- The limit moment of instruction b. -/
abbrev mom (b : ℕ) : ℝ := pg (par η 19) 4 b b

/-- The limit Cholesky entry L_ks. -/
abbrev chol (k s : ℕ) : ℝ := pg (par η 19) 0 k s

/-- The stage-19 Gram matrix of the inputs. -/
abbrev gram : ℕ → ℕ → ℝ := gramG (tMat 2) (tTr 2) (fun _ => 1) (φ2 η) 19 (par η 19)

/-- The stage-19 input of instruction a. -/
abbrev inp (ζ : Fin 19 → ℝ) (a : ℕ) : ℝ := inpM (fun _ => 1) (φ2 η) (par η 19) 19 a (rowZ η ζ)

lemma jointPL_φ2 : JointPL (φ2 η) := jointPL_tPhi lip_tanh lip_dtanh (lip_sub 1)

lemma jointPL_ψ2 : JointPL (ψ2 η) := jointPL_tPsi lip_tanh lip_dtanh (lip_sub 1)

lemma eg_mom_fin {a : ℕ} {i : ℕ} (hi : i < a) : eg (fun b : Fin a => mom η b) i = mom η i :=
  eg_mom (fun b => mom η b) hi

lemma eg_row_fin {a : ℕ} (h : a ≤ 19) (ζ : Fin 19 → ℝ) {i : ℕ} (hi : i < a) :
    eg (fun c : Fin a => rowZ η ζ (Fin.castLE h c)) i = eg (rowZ η ζ) i :=
  eg_castLE h (rowZ η ζ) hi

lemma inp_eq {a : ℕ} (h : a ≤ 19) (ζ : Fin 19 → ℝ) :
    inp η ζ a = φ2 η a (fun b : Fin a => mom η b) (fun c => rowZ η ζ (Fin.castLE h c)) := by
  simp only [inp, inpM, h, dite_true, one_mul]

/-- A moment as a stage-19 integral. -/
lemma mom_eq {b : ℕ} (hb : b < 19) :
    mom η b = ∫ ζ, ψ2 η b (fun c : Fin b => mom η c) (fun c => rowZ η ζ (Fin.castLE hb.le c)) ∂stdPi 19 := by
  rw [mom, momStar_eq (tMat 2) (tTr 2) (fun _ => 1) (φ2 η) (ψ2 η) hb]
  have hc := (locPL_mom_zGM (tMat 2) (tTr 2) (fun _ => 1) (φ2 η) (jointPL_φ2 η) (jointPL_ψ2 η) (par η b)).continuous_at₀
  rw [← integral_restr hb.le hc]
  congr 1
  funext ζ
  congr 1
  · funext c
    exact pg_thetaStarGM_stage (tMat 2) (tTr 2) (fun _ => 1) (φ2 η) (ψ2 η) hb.le 4 c.isLt c.isLt |>.symm
  · funext c
    exact (zG_stage (tMat 2) (tTr 2) (fun _ => 1) (φ2 η) (ψ2 η) hb.le ζ c).symm

/-! ### Gaussian coordinates -/

section Coordinates

lemma select_preserving {k j : ℕ} (pick : Fin j → Fin k) (hinj : Function.Injective pick) :
    MeasurePreserving (fun e : Fin k → ℝ => fun i => e (pick i)) (stdPi k) (stdPi j) := by
  have hind : iIndepFun (fun i (e : Fin k → ℝ) => e i) (stdPi k) :=
    iIndepFun_pi (X := fun _ (x : ℝ) => x) (fun _ => aemeasurable_id)
  refine ⟨measurable_pi_iff.mpr (fun i => measurable_pi_apply _), ?_⟩
  rw [(iIndepFun_iff_map_fun_eq_pi_map
    (fun i : Fin j => (measurable_pi_apply (pick i)).aemeasurable)).mp (hind.precomp hinj)]
  change Measure.pi (fun i : Fin j => (stdPi k).map (fun e => e (pick i))) = _
  congr 1
  funext i
  exact map_coord (pick i)

lemma law_two : MeasurePreserving (fun e : Fin 2 → ℝ => (e 0, e 1)) (stdPi 2) (γ.prod γ) :=
  measurePreserving_piFinTwo (fun _ : Fin 2 => γ)

lemma law_succ {j : ℕ} {α : Type*} [MeasurableSpace α] {μ : Measure α}
    [SigmaFinite μ] {g : (Fin j → ℝ) → α} (hg : MeasurePreserving g (stdPi j) μ) :
    MeasurePreserving (fun e : Fin (j + 1) → ℝ => (g (Fin.init e), e (Fin.last j))) (stdPi (j + 1)) (μ.prod γ) := by
  have hsplit := (Measure.measurePreserving_swap (μ := γ) (ν := stdPi j)).comp
    (measurePreserving_piFinSuccAbove (fun _ : Fin (j + 1) => γ) (Fin.last j))
  convert (hg.prod (MeasurePreserving.id γ)).comp hsplit using 1
  · funext e
    simp [MeasurableEquiv.piFinSuccAbove_apply]
  · rfl

lemma law_three : MeasurePreserving (fun e : Fin 3 → ℝ => ((e 0, e 1), e 2)) (stdPi 3) rowLaw :=
  law_succ law_two

lemma law_four : MeasurePreserving (fun e : Fin 4 → ℝ => (((e 0, e 1), e 2), e 3)) (stdPi 4) rowLaw4 :=
  law_succ law_three

/-- Integrating a function of selected coordinates. -/
lemma integral_select {k j : ℕ} {α : Type*} [MeasurableSpace α] {μ : Measure α} {g : (Fin j → ℝ) → α}
    (hg : MeasurePreserving g (stdPi j) μ) (pick : Fin j → Fin k) (hinj : Function.Injective pick)
    {f : α → ℝ} (hf : Measurable f) : ∫ ζ, f (g fun i => ζ (pick i)) ∂stdPi k = ∫ w, f w ∂μ := by
  have ht := hg.comp (select_preserving pick hinj)
  rw [← ht.map_eq, integral_map ht.measurable.aemeasurable hf.aestronglyMeasurable]
  rfl

lemma integral_eg_one {k i : ℕ} (hi : i < k) {f : ℝ → ℝ} (hf : Measurable f) :
    ∫ ζ, f (eg ζ i) ∂stdPi k = ∫ x, f x ∂γ := by
  have h := (measurePreserving_eval (fun _ : Fin k => γ) ⟨i, hi⟩)
  rw [← h.map_eq, integral_map h.measurable.aemeasurable hf.aestronglyMeasurable]
  simp only [eg, hi, dite_true]
  rfl

lemma integral_eg_two {k i j : ℕ} (hi : i < k) (hj : j < k) (hij : i ≠ j) {f : ℝ × ℝ → ℝ} (hf : Measurable f) :
    ∫ ζ, f (eg ζ i, eg ζ j) ∂stdPi k = ∫ w, f w ∂(γ.prod γ) := by
  rw [← integral_select law_two ![⟨i, hi⟩, ⟨j, hj⟩] (by
    intro a b h
    fin_cases a <;> fin_cases b <;> simp_all [Fin.ext_iff]) hf]
  simp [eg, hi, hj]

lemma integral_eg_three {k i j l : ℕ} (hi : i < k) (hj : j < k) (hl : l < k) (hij : i ≠ j) (hil : i ≠ l)
    (hjl : j ≠ l) {f : (ℝ × ℝ) × ℝ → ℝ} (hf : Measurable f) :
    ∫ ζ, f ((eg ζ i, eg ζ j), eg ζ l) ∂stdPi k = ∫ w, f w ∂rowLaw := by
  rw [← integral_select law_three ![⟨i, hi⟩, ⟨j, hj⟩, ⟨l, hl⟩] (by
    intro a b h
    fin_cases a <;> fin_cases b <;> simp_all [Fin.ext_iff, eq_comm]) hf]
  simp [eg, hi, hj, hl]

lemma integral_eg_four {k i j l r : ℕ} (hi : i < k) (hj : j < k) (hl : l < k) (hr : r < k) (hij : i ≠ j)
    (hil : i ≠ l) (hir : i ≠ r) (hjl : j ≠ l) (hjr : j ≠ r) (hlr : l ≠ r) {f : ((ℝ × ℝ) × ℝ) × ℝ → ℝ}
    (hf : Measurable f) :
    ∫ ζ, f (((eg ζ i, eg ζ j), eg ζ l), eg ζ r) ∂stdPi k = ∫ w, f w ∂rowLaw4 := by
  rw [← integral_select law_four ![⟨i, hi⟩, ⟨j, hj⟩, ⟨l, hl⟩, ⟨r, hr⟩] (by
    intro a b h
    fin_cases a <;> fin_cases b <;> simp_all [Fin.ext_iff, eq_comm]) hf]
  simp [eg, hi, hj, hl, hr]

lemma gamma_sign {c : ℝ} (hc : c = 1 ∨ c = -1) : MeasurePreserving (fun z : ℝ => c * z) γ γ := by
  rcases hc with rfl | rfl
  · simp only [one_mul]
    exact MeasurePreserving.id γ
  · simpa only [neg_one_mul] using gamma_reflection

/-- The column coordinates ((U, Y), N) of the program are (ξ_i, −ξ_j, c ξ_l) for a sign c. -/
lemma integral_column {k i j l : ℕ} (hi : i < k) (hj : j < k) (hl : l < k) (hij : i ≠ j) (hil : i ≠ l)
    (hjl : j ≠ l) {c : ℝ} (hc : c = 1 ∨ c = -1) {f : (ℝ × ℝ) × ℝ → ℝ} (hf : Measurable f) :
    ∫ ζ, f ((eg ζ i, -eg ζ j), c * eg ζ l) ∂stdPi k = ∫ w, f w ∂columnLaw3 := by
  have hr : MeasurePreserving (fun w : (ℝ × ℝ) × ℝ => ((w.1.1, -w.1.2), c * w.2)) rowLaw rowLaw :=
    ((MeasurePreserving.id γ).prod gamma_reflection).prod (gamma_sign hc)
  rw [integral_eg_three hi hj hl hij hil hjl (f := fun w => f ((w.1.1, -w.1.2), c * w.2))
    (hf.comp hr.measurable), ← integral_map hr.measurable.aemeasurable hf.aestronglyMeasurable, hr.map_eq]

end Coordinates

/-! ### Classes of the instructions -/

lemma cls_placeholder : ∀ k < 19, ¬ isW 2 k → ∀ s < k,
    cls (tMat 2) (tTr 2) s ≠ cls (tMat 2) (tTr 2) k ∧ cls (tMat 2) (tTr 2) s ≠ oppClass (tMat 2) (tTr 2) k := by
  decide

/-! ### The stage-19 calculus -/

lemma row_decomp {k : ℕ} (hk : k < 19) (ζ : Fin 19 → ℝ) :
    eg (rowZ η ζ) k = (∑ s : Fin k, if cls (tMat 2) (tTr 2) s = cls (tMat 2) (tTr 2) k then
        chol η k s * eg ζ s else 0) + chol η k k * eg ζ k +
      ∑ t : Fin k, if cls (tMat 2) (tTr 2) t = oppClass (tMat 2) (tTr 2) k then
        cxU (tMat 2) (tTr 2) (fun _ => 1) (φ2 η) (ψ2 η) 23 19 k t * dirZ η ζ t else 0 := by
  rw [eg_fin _ hk]
  exact zG_decomp (tMat 2) (tTr 2) (fun _ => 1) (φ2 η) (ψ2 η) (jointPL_φ2 η) (by norm_num) hk ζ

lemma dir_rec {s : ℕ} (hs : s < 19) (ζ : Fin 19 → ℝ) :
    dirZ η ζ s = pg (par η 19) 3 s s * (inp η ζ s - ∑ t : Fin s,
      if cls (tMat 2) (tTr 2) t = cls (tMat 2) (tTr 2) s then chol η s t * dirZ η ζ t else 0) :=
  sg_dir_rec (tMat 2) (tTr 2) (fun _ => 1) (φ2 η) hs (par η 19) ζ

lemma lam_eq {s : ℕ} (hs : s < 19) :
    pg (par η 19) 3 s s = if usedLater (tMat 2) 23 s then (chol η s s)⁻¹ else 0 :=
  pg_star_lam (tMat 2) (tTr 2) (fun _ => 1) (φ2 η) (ψ2 η) (jointPL_φ2 η) hs

lemma chol_eq {k s : ℕ} (hk : k < 19) (hs : s ≤ k) :
    chol η k s = cholRec (cls (tMat 2) (tTr 2)) (gram η) k s :=
  pg_star_chol (tMat 2) (tTr 2) (fun _ => 1) (ψ2 η) (jointPL_φ2 η) hk hs

lemma sum_ite_none {k : ℕ} (P : Fin k → Prop) [DecidablePred P] (f : Fin k → ℝ) (h : ∀ s, ¬ P s) :
    (∑ s, if P s then f s else 0) = 0 :=
  Finset.sum_eq_zero fun s _ => ite_eq_right (h s)

lemma sum_ite_one {k i : ℕ} (hi : i < k) (P : Fin k → Prop) [DecidablePred P] (f : ℕ → ℝ)
    (h : ∀ s : Fin k, P s ↔ (s : ℕ) = i) : (∑ s : Fin k, if P s then f s else 0) = f i := by
  rw [Finset.sum_eq_single ⟨i, hi⟩ (fun s _ hs => ite_eq_right fun hp => hs (Fin.ext ((h s).1 hp)))
    (fun hn => absurd (Finset.mem_univ _) hn), ite_eq_left ((h _).2 rfl)]

lemma sum_ite_two {k i j : ℕ} (hi : i < k) (hj : j < k) (hij : i ≠ j) (P : Fin k → Prop) [DecidablePred P]
    (f : ℕ → ℝ) (h : ∀ s : Fin k, P s ↔ (s : ℕ) = i ∨ (s : ℕ) = j) :
    (∑ s : Fin k, if P s then f s else 0) = f i + f j := by
  rw [← Finset.sum_filter]
  have hf : Finset.univ.filter P = {⟨i, hi⟩, ⟨j, hj⟩} := by
    ext s
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, Finset.mem_singleton, h,
      Fin.ext_iff]
  rw [hf, Finset.sum_pair (fun he => hij (congrArg Fin.val he))]

lemma gram_placeholder {k : ℕ} (hk : k < 19) (hw : ¬ isW 2 k) : gram η k k = 1 := by
  change ∫ ζ, inp η ζ k * inp η ζ k ∂stdPi 19 = 1
  simp only [inp_eq η hk.le, phi_placeholder _ _ hw, mul_one, integral_const, probReal_univ, smul_eq_mul]

/-- Every placeholder instruction has its own standard Gaussian coordinate. -/
lemma row_placeholder {k : ℕ} (hk : k < 19) (hw : ¬ isW 2 k) (ζ : Fin 19 → ℝ) : eg (rowZ η ζ) k = eg ζ k := by
  have hc := cls_placeholder k hk hw
  have hpiv : chol η k k = 1 := by
    rw [chol_eq η hk le_rfl, cholRec_diag, sum_ite_none _ _ fun t => (hc t t.isLt).1, sub_zero,
      gram_placeholder η hk hw, Real.sqrt_one]
  rw [row_decomp η hk, sum_ite_none _ _ fun t => (hc t t.isLt).1, sum_ite_none _ _ fun t => (hc t t.isLt).2,
    hpiv]
  ring

/-! ### Instructions 4 and 5: the initial forward use and output -/

lemma inp_four (ζ : Fin 19 → ℝ) : inp η ζ 4 = Real.tanh (eg ζ 0) := by
  rw [inp_eq η (by norm_num), phi_four _ _ rfl]
  simp (disch := norm_num) only [eg_row_fin]
  rw [row_placeholder η (by norm_num) (by decide)]

lemma gram_four : gram η 4 4 = q := by
  change ∫ ζ, inp η ζ 4 * inp η ζ 4 ∂stdPi 19 = q
  simp only [inp_four, ← sq]
  exact integral_eg_one (by norm_num) (continuous_tanh.measurable.pow_const 2)

lemma chol_four : chol η 4 4 = Real.sqrt q := by
  have hc : ∀ t : Fin 4, cls (tMat 2) (tTr 2) t ≠ cls (tMat 2) (tTr 2) 4 := by decide
  rw [chol_eq η (by norm_num) le_rfl, cholRec_diag, sum_ite_none _ _ hc, sub_zero, gram_four]

lemma row_four (ζ : Fin 19 → ℝ) : eg (rowZ η ζ) 4 = H (eg ζ 4) := by
  have hc : ∀ t : Fin 4, cls (tMat 2) (tTr 2) t ≠ cls (tMat 2) (tTr 2) 4 := by decide
  have ho : ∀ t : Fin 4, cls (tMat 2) (tTr 2) t ≠ oppClass (tMat 2) (tTr 2) 4 := by decide
  rw [row_decomp η (by norm_num), sum_ite_none _ _ hc, sum_ite_none _ _ ho, chol_four]
  simp [H]

lemma mom_five : mom η 5 = 0 := by
  rw [mom_eq η (by norm_num)]
  simp only [psi_five _ _ rfl]
  simp (disch := norm_num) only [eg_row_fin]
  simp only [row_four, row_placeholder η (show 1 < 19 by norm_num) (by decide)]
  rw [integral_eg_two (f := fun w => w.1 * Real.tanh (H w.2)) (by norm_num) (by norm_num) (by norm_num)
    (measurable_fst.mul (continuous_tanh.measurable.comp (continuous_H.measurable.comp measurable_snd)))]
  rw [integral_prod_mul (fun x : ℝ => x) (fun z => Real.tanh (H z))]
  simp

end IdentifyTwo

end TensorEngine.LearningRateTransfer.Instance
