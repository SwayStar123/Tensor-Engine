/- NETSOR⊤+ instance: one μP SGD step of an MLP with an n x n hidden matrix W (forward on ξ, backward through Wᵀ,
   forward on ξ̄ with the updated weights), and its nondegeneracy.

   Generic part: the limit pivot of the FIRST use of a class (no earlier use of the same matrix in the same
   direction) is √(gramG u u) = (E x̃_u(Z)²)^(1/2) (`cholRec_first`), nonzero iff the limit input is not a.e. zero
   (`pivot_first_ne_iff`; Gaussian measures charge open sets, `isOpenPosMeasure_stdPi`); the G-var coordinate of the
   first use of a matrix (no earlier use in either direction) is its pivot times its own Gaussian coordinate
   (`zG_first_use`).

   The program (`mlpMat`, `mlpTr`, σ ≡ 1, `mlpPhi`, `mlpPsi`), seven G-vars and four moments:
     g0 = A 1/√n = h1           (first-layer pre-activation on ξ)
     g1 = B 1/√n                (h̄1 = ρ g0 + s g1, the first-layer pre-activation on ξ̄, |ξ|² = 1, ⟨ξ,ξ̄⟩ = ρ)
     g2 = C 1/√n = v            (readout weights)
     g3 = W act(g0)/√n = h2     (hidden layer, forward)
     m4 = ⟨v, act(h2)⟩_n = f    (the output, μP readout 1/n)
     g4 = D 1/√n                (placeholder G-var: a moment of stage b is available to the inputs of stages > b)
     m5 = ⟨δh2, δh2⟩_n,  δh2 = ℓ'(f) v act'(h2)
     g5 = Wᵀ δh2/√n             (backward through Wᵀ; δh1 = g5 act'(g0))
     m6 = ⟨act(h1), act(h̄1')⟩_n, h̄1' = h̄1 − η ρ δh1   (first layer after the step, on ξ̄)
     g6 = W act(h̄1')/√n         (W forward again, on an input that depends on the backward pass)
     m7 = ⟨v', act(h̄2')⟩_n = f', v' = v − η ℓ'(f) act(h2), h̄2' = g6 − η m6 δh2   (the output after the step)
   μP SGD with learning rate η n on every weight (U, W/√n, v/n): U' ξ̄ = h̄1 − η ρ δh1, (W'/√n) x = (W/√n) x
   − η ⟨act(h1), x⟩_n δh2, v' = v − η ℓ'(f) act(h2). That the program is this executed SGD step (gradients as
   derivatives of the executed forward pass) is proved in `MlpNet.lean` (`net_step_eq_program`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.X.MRowCvp
import TensorEngine.Proofs.Programs.General.X.MStein
import TensorEngine.Proofs.Programs.General.X.MlpDefs

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

/-! ### First-of-class pivots -/

section First

/-- The Cholesky pivot of the first use of a class is the square root of its Gram entry. -/
lemma cholRec_first {N : ℕ} (c : ℕ → Fin N) (Γ : ℕ → ℕ → ℝ) {u : ℕ} (h : ∀ t < u, c t ≠ c u) :
    cholRec c Γ u u = Real.sqrt (Γ u u) := by
  rw [cholRec_diag, Finset.sum_eq_zero fun (t : Fin u) _ => if_neg (h t t.isLt), sub_zero]

/-- Gaussian measures charge every nonempty open set. -/
lemma isOpenPosMeasure_stdPi (k : ℕ) : (stdPi k).IsOpenPosMeasure := by
  haveI : (gaussianReal 0 1).IsOpenPosMeasure :=
    ⟨fun U hU hne h0 => (hU.measure_ne_zero volume hne) (gaussianReal_absolutelyContinuous' 0 one_ne_zero h0)⟩
  unfold stdPi
  infer_instance

lemma integrable_sq_of_pl {k : ℕ} {F : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hF : PseudoLipschitz F L p) :
    Integrable (fun ξ => F ξ * F ξ) (stdPi k) := by
  have hsq := hF.sq
  refine integrable_stdPi_of_growth (hF.continuous.mul hF.continuous).aestronglyMeasurable
    (C := |F 0 ^ 2| + abs (2 * (|F 0| + |L|) * |L|)) (r := 2 * p + 1 + 1) fun ξ => ?_
  have := hsq.growth ξ
  simpa [sq] using this

/-- E F(ξ)² > 0 iff F is not a.e. zero (F pseudo-Lipschitz). -/
lemma integral_sq_pos_iff {k : ℕ} {F : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hF : PseudoLipschitz F L p) :
    0 < ∫ ξ, F ξ * F ξ ∂(stdPi k) ↔ 0 < stdPi k (Function.support F) := by
  rw [integral_pos_iff_support_of_nonneg (fun ξ => mul_self_nonneg (F ξ)) (integrable_sq_of_pl hF)]
  have : Function.support (fun ξ => F ξ * F ξ) = Function.support F := by
    ext ξ
    simp [Function.mem_support]
  rw [this]

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- **First-of-class pivot.** For the first use u of its class, the limit pivot is nonzero iff the limit input of u
    is not a.e. zero. -/
theorem pivot_first_ne_iff (hφ : JointPL φ) {K u : ℕ} (hfirst : ∀ t < u, cls mat tr t ≠ cls mat tr u) :
    cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u ≠ 0
      ↔ 0 < stdPi u (Function.support fun ξ => inpM σ φ (thetaStarG mat tr σ φ ψ K u) u u
          (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ)) := by
  rw [cholRec_first _ _ hfirst]
  obtain ⟨L, p, hpl⟩ := (locPL_inp_zGM mat tr σ φ hφ (thetaStarG mat tr σ φ ψ K u) u).pl_at
  have key : 0 < gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) u u
      ↔ 0 < stdPi u (Function.support fun ξ => inpM σ φ (thetaStarG mat tr σ φ ψ K u) u u
          (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ)) := integral_sq_pos_iff hpl
  rw [← key]
  have hnn : 0 ≤ gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) u u :=
    integral_nonneg fun ξ => mul_self_nonneg _
  constructor
  · intro h
    exact lt_of_le_of_ne hnn (fun h0 => h (by rw [← h0, Real.sqrt_zero]))
  · intro h
    exact (Real.sqrt_pos.2 h).ne'

/-- A first-of-class pivot is nonzero as soon as the limit input is nonzero at one point (it is continuous). -/
theorem pivot_first_ne (hφ : JointPL φ) {K u : ℕ} (hfirst : ∀ t < u, cls mat tr t ≠ cls mat tr u)
    (x : Fin u → ℝ) (hx : inpM σ φ (thetaStarG mat tr σ φ ψ K u) u u
      (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) x) ≠ 0) :
    cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u ≠ 0 := by
  rw [cholRec_first _ _ hfirst]
  obtain ⟨L, p, hpl⟩ := (locPL_inp_zGM mat tr σ φ hφ (thetaStarG mat tr σ φ ψ K u) u).pl_at
  have := isOpenPosMeasure_stdPi u
  have hpos := integral_pos_of_integrable_nonneg_nonzero (μ := stdPi u) (x := x)
    (hpl.continuous.mul hpl.continuous) (integrable_sq_of_pl hpl) (fun ξ => mul_self_nonneg _)
    (mul_ne_zero hx hx)
  exact (Real.sqrt_pos.2 hpos).ne'

/-- The limit pivot of a first-of-class use, read from the limit parameters of any later stage. -/
lemma pivotStar_first {K k m : ℕ} (hkm : k < m) (hfirst : ∀ t < k, cls mat tr t ≠ cls mat tr k) :
    pg (thetaStarG mat tr σ φ ψ K m) 0 k k = Real.sqrt (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) k k) := by
  rw [pg_thetaStarGM_stage mat tr σ φ ψ (Nat.succ_le_of_lt hkm) 0 (Nat.lt_succ_self k) (Nat.lt_succ_self k)]
  show pg (growP (thetaStarG mat tr σ φ ψ K k) _) 0 k k = _
  rw [pg_growP_new _ _ 0 (Nat.lt_succ_self k)]
  show cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k = _
  exact cholRec_first _ _ hfirst

/-- The first use of a matrix (no earlier use of it in either direction): its G-var coordinate of the row map is its
    pivot times its own coordinate of the row. -/
lemma zG_first_use {k : ℕ} (hk : ∀ s < k, mat s ≠ mat k) :
    ∀ m (hm : k + 1 ≤ m) (θ : ParG m) (e : Fin m → ℝ),
      zG mat tr σ φ m θ e ⟨k, hm⟩ = pg θ 0 k k * e ⟨k, hm⟩ := by
  intro m hm
  induction m, hm using Nat.le_induction with
  | base =>
      intro θ e
      have hl : (⟨k, Nat.lt_succ_self k⟩ : Fin (k + 1)) = Fin.last k := rfl
      rw [hl]
      show (Fin.snoc (α := fun _ => Fin 2 → ℝ) (stG mat tr σ φ k (restP θ) (Fin.init e))
        ![newG mat tr θ (stG mat tr σ φ k (restP θ) (Fin.init e)) (eg e),
          newD mat tr σ φ θ (stG mat tr σ φ k (restP θ) (Fin.init e))] (Fin.last k)) 0 = _
      rw [Fin.snoc_last]
      show newG mat tr θ (stG mat tr σ φ k (restP θ) (Fin.init e)) (eg e) = _
      have h1 : ∀ s : Fin k, ¬ cls mat tr s = cls mat tr k := fun s hs => hk s s.isLt ((cls_eq_iff mat tr).1 hs).1
      have h2 : ∀ t : Fin k, ¬ cls mat tr t = oppClass mat tr k := fun t ht =>
        hk t t.isLt ((cls_eq_opp_iff mat tr).1 ht).1
      unfold newG aRow
      simp only [h1, h2, if_false, Finset.sum_const_zero, zero_add, add_zero, sub_zero, eg_last]
  | succ m hm ih =>
      intro θ e
      have hc : (⟨k, Nat.lt_of_lt_of_le (Nat.lt_succ_self k) (hm.trans (Nat.le_succ m))⟩ : Fin (m + 1))
          = Fin.castSucc ⟨k, hm⟩ := rfl
      rw [hc]
      have := congrFun (init_zGM mat tr σ φ θ e) ⟨k, hm⟩
      simp only [Fin.init] at this
      rw [this, ih (restP θ) (Fin.init e), pg_restP θ 0 hm hm]
      rfl

/-- The G-var of a first use u whose input is the constant 1 is its own Gaussian coordinate in the limit row map. -/
lemma zG_first_unit {K u : ℕ} (hmat : ∀ s < u, mat s ≠ mat u) (hcls : ∀ t < u, cls mat tr t ≠ cls mat tr u)
    (hin : ∀ m v, σ u * φ u m v = 1) {m : ℕ} (hm : u + 1 ≤ m) (ξ : Fin m → ℝ) :
    zG mat tr σ φ m (thetaStarG mat tr σ φ ψ K m) ξ ⟨u, hm⟩ = ξ ⟨u, hm⟩ := by
  have hg : gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) u u = 1 := by
    unfold gramG inpM
    simp [hin]
  rw [zG_first_use mat tr σ φ hmat m hm, pivotStar_first mat tr σ φ ψ hm hcls, hg, Real.sqrt_one, one_mul]

/-- E[ξ_j F(ξ)] = 0 when F does not depend on ξ_j (F pseudo-Lipschitz): integrate ξ_j out. -/
lemma integral_coord_mul_eq_zero {k : ℕ} (j : Fin k) {F : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hF : PseudoLipschitz F L p) (hind : ∀ ξ x, F (Function.update ξ j x) = F ξ) :
    ∫ ξ, ξ j * F ξ ∂(stdPi k) = 0 := by
  cases k with
  | zero => exact j.elim0
  | succ m =>
      rw [integral_stdPi_insertNth j (integrable_coord_mul_pl j hF)]
      have hin : ∀ y : Fin m → ℝ, ∫ t, (Fin.insertNth (α := fun _ => ℝ) j t y) j
          * F (Fin.insertNth (α := fun _ => ℝ) j t y) ∂(gaussianReal 0 1) = 0 := by
        intro y
        have h1 : ∀ t, (Fin.insertNth (α := fun _ => ℝ) j t y) j * F (Fin.insertNth (α := fun _ => ℝ) j t y)
            = t * F (Fin.insertNth (α := fun _ => ℝ) j 0 y) := by
          intro t
          rw [Fin.insertNth_apply_same, ← Fin.update_insertNth (α := fun _ => ℝ) j 0 t y, hind]
        simp_rw [h1]
        rw [integral_mul_const, integral_id_gaussianReal, zero_mul]
      simp_rw [hin]
      simp

end First

/-! ### Pseudo-Lipschitz functions assembled from coordinates -/

section Plx

/-- f is pseudo-Lipschitz, phrased as a LocPL with a constant parameter (to use the LocPL calculus). -/
def Plx {m : ℕ} (f : (Fin m → ℝ) → ℝ) : Prop := LocPL (Θ := ℝ) (fun _ e => f e) 0


variable {m : ℕ}

lemma Plx.pl {f : (Fin m → ℝ) → ℝ} (h : Plx f) : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz f L p := LocPL.pl_at h

lemma plx_const (c : ℝ) : Plx (m := m) fun _ => c := LocPL.const c

lemma plx_coord (j : Fin m) : Plx fun e : Fin m → ℝ => e j := LocPL.of_pl (pseudoLipschitz_coord j)

lemma Plx.add {f g : (Fin m → ℝ) → ℝ} (hf : Plx f) (hg : Plx g) : Plx fun e => f e + g e := LocPL.add hf hg

lemma Plx.sub {f g : (Fin m → ℝ) → ℝ} (hf : Plx f) (hg : Plx g) : Plx fun e => f e - g e := LocPL.sub hf hg

lemma Plx.mul {f g : (Fin m → ℝ) → ℝ} (hf : Plx f) (hg : Plx g) : Plx fun e => f e * g e := LocPL.mul hf hg

lemma Plx.comp {f : (Fin m → ℝ) → ℝ} (hf : Plx f) {g : ℝ → ℝ} (hg : Lip g) : Plx fun e => g (f e) := by
  obtain ⟨L, hL0, hL⟩ := hg
  have hpl : PseudoLipschitz (fun w : Fin 1 → ℝ => g (w 0)) L 0 := fun w w' => by
    simp only [pow_zero, mul_one]
    have h := norm_le_pi_norm (w - w') 0
    rw [Pi.sub_apply, Real.norm_eq_abs] at h
    exact (hL _ _).trans (mul_le_mul_of_nonneg_left h hL0)
  exact LocPL.comp_pl hpl (F := fun _ _ e => f e) fun _ => hf

lemma plx_eg_left {a : ℕ} (b : ℕ) : Plx fun v : Fin (a + a) → ℝ => eg (fun c : Fin a => v (Fin.castAdd a c)) b := by
  by_cases hb : b < a
  · simp only [eg, dif_pos hb]
    exact plx_coord _
  · simp only [eg, dif_neg hb]
    exact plx_const 0

lemma plx_eg_right {a : ℕ} (b : ℕ) : Plx fun v : Fin (a + a) → ℝ => eg (fun c : Fin a => v (Fin.natAdd a c)) b := by
  by_cases hb : b < a
  · simp only [eg, dif_pos hb]
    exact plx_coord _
  · simp only [eg, dif_neg hb]
    exact plx_const 0

end Plx

/-! ### The program -/

section Mlp

variable (act dact dl : ℝ → ℝ) (ρ s η : ℝ)

variable {act dact dl}

lemma plx_hbar (hd : Lip dact) {a : ℕ} : Plx fun v : Fin (a + a) → ℝ =>
    hbarNew dact ρ s η (eg (fun c : Fin a => v (Fin.natAdd a c)) 0) (eg (fun c : Fin a => v (Fin.natAdd a c)) 1)
      (eg (fun c : Fin a => v (Fin.natAdd a c)) 5) := by
  unfold hbarNew
  exact (((plx_const ρ).mul (plx_eg_right 0)).add ((plx_const s).mul (plx_eg_right 1))).sub
    ((((plx_const η).mul (plx_const ρ)).mul (plx_eg_right 5)).mul ((plx_eg_right 0).comp hd))

lemma jointPL_mlpPhi (ha : Lip act) (hd : Lip dact) (hl : Lip dl) : JointPL (mlpPhi act dact dl ρ s η) := by
  intro a
  apply Plx.pl
  by_cases h3 : a = 3
  · subst h3
    simp only [mlpPhi, if_true]
    exact (plx_eg_right 0).comp ha
  by_cases h5 : a = 5
  · subst h5
    simp only [mlpPhi, if_neg (show (5 : ℕ) ≠ 3 by decide), if_true]
    exact (((plx_eg_left 4).comp hl).mul (plx_eg_right 2)).mul ((plx_eg_right 3).comp hd)
  by_cases h6 : a = 6
  · subst h6
    simp only [mlpPhi, if_neg (show (6 : ℕ) ≠ 3 by decide), if_neg (show (6 : ℕ) ≠ 5 by decide), if_true]
    exact (plx_hbar ρ s η hd).comp ha
  simp only [mlpPhi, if_neg h3, if_neg h5, if_neg h6]
  exact plx_const 1

lemma jointPL_mlpPsi (ha : Lip act) (hd : Lip dact) (hl : Lip dl) : JointPL (mlpPsi act dact dl ρ s η) := by
  intro a
  apply Plx.pl
  by_cases h4 : a = 4
  · subst h4
    simp only [mlpPsi, if_true]
    exact (plx_eg_right 2).mul ((plx_eg_right 3).comp ha)
  by_cases h5 : a = 5
  · subst h5
    simp only [mlpPsi, if_neg (show (5 : ℕ) ≠ 4 by decide), if_true]
    exact ((((plx_eg_left 4).comp hl).mul (plx_eg_right 2)).mul ((plx_eg_right 3).comp hd)).mul
      ((((plx_eg_left 4).comp hl).mul (plx_eg_right 2)).mul ((plx_eg_right 3).comp hd))
  by_cases h6 : a = 6
  · subst h6
    simp only [mlpPsi, if_neg (show (6 : ℕ) ≠ 4 by decide), if_neg (show (6 : ℕ) ≠ 5 by decide), if_true]
    exact ((plx_eg_right 0).comp ha).mul ((plx_hbar ρ s η hd).comp ha)
  by_cases h7 : a = 7
  · subst h7
    simp only [mlpPsi, if_neg (show (7 : ℕ) ≠ 4 by decide), if_neg (show (7 : ℕ) ≠ 5 by decide),
      if_neg (show (7 : ℕ) ≠ 6 by decide), if_true]
    exact ((plx_eg_right 2).sub (((plx_const η).mul ((plx_eg_left 4).comp hl)).mul ((plx_eg_right 3).comp ha))).mul
      (((plx_eg_right 6).sub (((((plx_const η).mul (plx_eg_left 6)).mul ((plx_eg_left 4).comp hl)).mul
        (plx_eg_right 2)).mul ((plx_eg_right 3).comp hd))).comp ha)
  simp only [mlpPsi, if_neg h4, if_neg h5, if_neg h6, if_neg h7]
  exact plx_const 0

/-! ### Nondegeneracy -/

variable (act dact dl)

lemma mlp_first_cls {u : ℕ} (hu : u = 0 ∨ u = 2 ∨ u = 3 ∨ u = 5) : ∀ t < u, cls mlpMat mlpTr t ≠ cls mlpMat mlpTr u := by
  intro t ht
  rcases hu with rfl | rfl | rfl | rfl <;> interval_cases t <;> decide

lemma mlp_first_use {u : ℕ} (hu : u = 0 ∨ u = 2) : ∀ t < u, mlpMat t ≠ mlpMat u := by
  intro t ht
  rcases hu with rfl | rfl <;> interval_cases t <;> decide

/-- Under the limit parameters, the G-var of instruction 0 (resp. 2) is the Gaussian coordinate ξ_0 (resp. ξ_2). -/
lemma zG_mlp_first {K m u : ℕ} (hu : u = 0 ∨ u = 2) (hm : u + 1 ≤ m) (ξ : Fin m → ℝ) :
    zG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) m
      (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η) K m) ξ ⟨u, hm⟩
      = ξ ⟨u, hm⟩ :=
  zG_first_unit _ _ _ _ _ (mlp_first_use hu) (mlp_first_cls (by rcases hu with h | h <;> simp [h]))
    (fun m v => by rcases hu with rfl | rfl <;> simp [mlpPhi]) hm ξ

variable {act dact dl}

/-- The limit output at initialisation vanishes: m*_4 = E[ξ_2 act(L*_33 ξ_3)] = 0 (the readout weights are an
    independent mean-zero Gaussian coordinate). -/
lemma mlp_m4_zero (ha : Lip act) :
    pg (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η) 7 5) 4 4 4 = 0 := by
  rw [momStar_eq _ _ _ _ _ (show 4 < 5 by decide)]
  set θ := thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η) 7 4 with hθ
  set c := pg θ 0 3 3 with hc
  have hz : ∀ ξ : Fin 4 → ℝ, mlpPsi act dact dl ρ s η 4 (fun b : Fin 4 => pg θ 4 b b)
      (zG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) 4 θ ξ) = ξ 2 * act (c * ξ 3) := by
    intro ξ
    simp only [mlpPsi, if_pos rfl, eg, dif_pos (show 2 < 4 by decide), dif_pos (show 3 < 4 by decide)]
    have h2 := zG_mlp_first act dact dl ρ s η (K := 7) (u := 2) (Or.inr rfl) (show 3 ≤ 4 by decide) ξ
    have h3 := zG_first_use mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (k := 3)
      (by intro t ht; interval_cases t <;> decide) 4 (show 4 ≤ 4 by decide) θ ξ
    rw [h2, h3]
    rfl
  simp_rw [hz]
  obtain ⟨L, p, hpl⟩ := (((plx_const c).mul (plx_coord (3 : Fin 4))).comp ha).pl
  refine integral_coord_mul_eq_zero (2 : Fin 4) hpl fun ξ x => ?_
  simp [Function.update_of_ne (show (3 : Fin 4) ≠ 2 by decide)]

theorem mlp_nonDegenerate (ha : Lip act) (hd : Lip dact) (hl : Lip dl) (hact : ∃ x, act x ≠ 0)
    (hdact : ∃ y, dact y ≠ 0) (hdl : dl 0 ≠ 0) :
    NonDegenerateG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η) 7 := by
  have hφ := jointPL_mlpPhi ρ s η ha hd hl
  obtain ⟨x0, hx0⟩ := hact
  -- the pivot of the first forward use of W: E act(ξ_0)² > 0
  have piv3 : cholRec (cls mlpMat mlpTr) (gramG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) 3
      (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η) 7 3)) 3 3 ≠ 0 := by
    refine pivot_first_ne _ _ _ _ _ hφ (mlp_first_cls (by simp)) (fun _ => x0) ?_
    unfold inpM
    rw [dif_pos le_rfl]
    simp only [mlpPhi, if_true, one_mul, eg, dif_pos (show 0 < 3 by decide)]
    have h := zG_mlp_first act dact dl ρ s η (K := 7) (u := 0) (Or.inl rfl) (show 1 ≤ 3 by decide) (fun _ => x0)
    simp only [Fin.castLE_mk] at h ⊢
    rw [h]
    exact hx0
  -- the pivot of the first transposed use of W: E (ℓ'(m4) ξ_2 act'(Z_3))² > 0
  have piv5 : cholRec (cls mlpMat mlpTr) (gramG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) 5
      (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η) 7 5)) 5 5 ≠ 0 := by
    obtain ⟨y, hy⟩ := hdact
    set L3 := pg (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η) 7 5)
      0 3 3 with hL3def
    have hL3 : L3 ≠ 0 := by
      rw [hL3def, pivotStar_first _ _ _ _ _ (show 3 < 5 by decide) (mlp_first_cls (by simp))]
      rwa [cholRec_first _ _ (mlp_first_cls (by simp))] at piv3
    refine pivot_first_ne _ _ _ _ _ hφ (mlp_first_cls (by simp))
      (fun c => if (c : ℕ) = 2 then 1 else if (c : ℕ) = 3 then y / L3 else 0) ?_
    unfold inpM
    rw [dif_pos le_rfl]
    simp only [mlpPhi, if_neg (show (5 : ℕ) ≠ 3 by decide), if_true, one_mul, eg,
      dif_pos (show 2 < 5 by decide), dif_pos (show 3 < 5 by decide), dif_pos (show 4 < 5 by decide)]
    have h2 := zG_mlp_first act dact dl ρ s η (K := 7) (u := 2) (Or.inr rfl) (show 3 ≤ 5 by decide)
      (fun c : Fin 5 => if (c : ℕ) = 2 then 1 else if (c : ℕ) = 3 then y / L3 else 0)
    have h3 := zG_first_use mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (k := 3)
      (by intro t ht; interval_cases t <;> decide) 5 (show 4 ≤ 5 by decide)
      (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η) 7 5)
      (fun c : Fin 5 => if (c : ℕ) = 2 then 1 else if (c : ℕ) = 3 then y / L3 else 0)
    simp only [Fin.castLE_mk] at h2 h3 ⊢
    rw [h2, h3]
    simp only [Fin.val_mk, mlp_m4_zero ρ s η ha, if_true, if_neg (show (3 : ℕ) ≠ 2 by decide), ← hL3def,
      mul_div_cancel₀ y hL3, mul_one]
    exact mul_ne_zero hdl hy
  intro u j huj hj hm
  interval_cases j <;> interval_cases u <;> first | exact piv3 | exact piv5 | (exfalso; revert hm; decide)

/-- **One μP SGD step of an MLP with an n x n hidden matrix, in the limit.** For act, act', ℓ' Lipschitz with
    act ≢ 0, act' ≢ 0 and ℓ'(0) ≠ 0 (tanh, gelu, silu; logistic loss, squared loss with target y ≠ 0; the limit output
    at initialisation is 0, `mlp_m4_zero`), the program is nondegenerate, so every
    pseudo-Lipschitz average of its seven G-vars (e.g. the first-layer feature change on ξ̄,
    h̄1' − h̄1 = −η ρ g5 act'(g0)) and each of its moments (f, ms(δh2), ⟨act(h1), act(h̄1')⟩_n, and the output after
    the step f') converge in probability to their limits. -/
theorem mlp_step_limit (ha : Lip act) (hd : Lip dact) (hl : Lip dl) (hact : ∃ x, act x ≠ 0)
    (hdact : ∃ y, dact y ≠ 0) (hdl : dl 0 ≠ 0) :
    NonDegenerateG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η) 7 ∧
    (∀ (f : (Fin 7 → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε > 0,
      Tendsto (fun n => matsLaw 5 n {Ws | ε ≤ |(∑ i, f (gvarsT mlpMat mlpTr
          (xM (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η)) n 7 Ws i)) / n
        - ∫ ξ, f (zG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) 7
            (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η) 7 7) ξ)
          ∂(stdPi 7)|}) atTop (𝓝 0)) ∧
    (∀ b ≤ 7, ∀ ε > 0, Tendsto (fun n => matsLaw 5 n {Ws | ε ≤ |momF (mlpPsi act dact dl ρ s η)
        (gvarsT mlpMat mlpTr (xM (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η)) n 7 Ws) b
        - ∫ ξ, mlpPsi act dact dl ρ s η b
            (fun c : Fin b => pg (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η)
              (mlpPsi act dact dl ρ s η) 7 b) 4 c c)
            (zG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) b
              (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η) 7 b) ξ)
          ∂(stdPi b)|}) atTop (𝓝 0)) := by
  have hφ := jointPL_mlpPhi ρ s η ha hd hl
  have hψ := jointPL_mlpPsi ρ s η ha hd hl
  have hND := mlp_nonDegenerate ρ s η ha hd hl hact hdact hdl
  exact ⟨hND, netsorGenM_master mlpMat mlpTr (fun _ => 1) hφ hψ 7 hND,
    fun b hb => netsorGenM_moments mlpMat mlpTr (fun _ => 1) hφ hψ 7 hND hb⟩

end Mlp

end TensorEngine.Programs.GenX
