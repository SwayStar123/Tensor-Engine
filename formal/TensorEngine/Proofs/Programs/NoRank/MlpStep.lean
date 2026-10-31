/- One μP SGD step of the MLP at every test degree, with no pivot hypothesis.

   The transposed use 5 of `GenX.mlpMat` has input δh2 = ℓ'(m_4) g_2 act'(g_3), whose limit pivot vanishes when
   ℓ'(m*_4) = 0 while the empirical one does not, and the forward use 6 reads its direction: the program is outside
   `RankStableG`. Factoring ℓ'(m_4) out of use 5 (`NoRank.gvarsT_rewrite`) leaves the program P′ whose use 5 reads
   g_2 act'(g_3), and P′ is in `RankStableOpp`: the only uses followed by an opposite use are 3 and 5, and for each a
   zero limit pivot forces a zero input at every width (act and act' are continuous, so an input vanishing a.e. in
   the limit vanishes identically). `NoRank.master_of_momBdd` then gives every degree for the original program. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.X.MlpNet
import TensorEngine.Proofs.Programs.General.X.MlpStep
import TensorEngine.Proofs.Programs.NoRank.Opp
import TensorEngine.Proofs.Programs.NoRank.Rewrite

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.GenX.NoRankMlp

open Limits (PseudoLipschitz)

/-! ### The first use of a class with a unit input -/

/-- The G-var of a first use u whose input is the constant 1 is its own Gaussian coordinate in the limit row map. -/
lemma zG_first_unit {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {K u : ℕ} (hmat : ∀ s < u, mat s ≠ mat u)
    (hcls : ∀ t < u, cls mat tr t ≠ cls mat tr u) (hin : ∀ m v, σ u * φ u m v = 1) {m : ℕ} (hm : u + 1 ≤ m)
    (ξ : Fin m → ℝ) : zG mat tr σ φ m (thetaStarG mat tr σ φ ψ K m) ξ ⟨u, hm⟩ = ξ ⟨u, hm⟩ := by
  have hg : gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) u u = 1 := by
    unfold gramG inpM
    simp [hin]
  rw [zG_first_use mat tr σ φ hmat m hm, pivotStar_first mat tr σ φ ψ hm hcls, hg, Real.sqrt_one, one_mul]

/-! ### The rewritten program P′ -/

section Rewritten

variable (act dact dl : ℝ → ℝ) (ρ s η : ℝ)

/-- The factored coefficient of use 5: c(m_(<5)) = ℓ'(m_4). -/
def mlpCoef (m : Fin 5 → ℝ) : ℝ := dl (eg m 4)

/-- The factored input of use 5: ω = g_2 act'(g_3). -/
def mlpOmega : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun _ _ v => eg v 2 * dact (eg v 3)

/-- The inputs of P′. -/
abbrev rPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ :=
  NoRank.rewritePhi 5 (mlpCoef dl) (mlpOmega dact) (mlpPhi act dact dl ρ s η)

/-- The moments of P′. -/
abbrev rPsi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ :=
  NoRank.rewritePsi 5 (mlpCoef dl) (mlpPsi act dact dl ρ s η)

/-- The limit parameters of P′ (σ ≡ 1). -/
abbrev rTheta (K u : ℕ) : ParG u :=
  thetaStarG mlpMat mlpTr (fun _ => 1) (rPhi act dact dl ρ s η) (rPsi act dact dl ρ s η) K u

/-- The input map of P′. -/
abbrev rX : InMap := xM (fun _ => 1) (rPhi act dact dl ρ s η) (rPsi act dact dl ρ s η)

/-- The limit pivot of use u of P′. -/
abbrev rPivot (u : ℕ) : ℝ :=
  cholRec (cls mlpMat mlpTr) (gramG mlpMat mlpTr (fun _ => 1) (rPhi act dact dl ρ s η) u
    (rTheta act dact dl ρ s η 7 u)) u u

variable {act dact dl ρ s η}

/-- Scaling use 5 by 1 leaves σ ≡ 1. -/
lemma update_one : Function.update (fun _ : ℕ => (1 : ℝ)) 5 1 = fun _ => 1 := by
  simp

/-- Below the rewritten use, P′ and P have the same inputs. -/
lemma rPhi_lt {k : ℕ} (hk : k < 5) (m v : Fin k → ℝ) :
    rPhi act dact dl ρ s η k m v = mlpPhi act dact dl ρ s η k m v := by
  simp [NoRank.rewritePhi, NoRank.rewritePsi, hk.ne, NoRank.scaleAt_of_le 5 _ hk.le]

lemma rPhi_zero (m v : Fin 0 → ℝ) : rPhi act dact dl ρ s η 0 m v = 1 := by
  rw [rPhi_lt (by norm_num)]
  simp [mlpPhi]

lemma rPhi_two (m v : Fin 2 → ℝ) : rPhi act dact dl ρ s η 2 m v = 1 := by
  rw [rPhi_lt (by norm_num)]
  simp [mlpPhi]

lemma rPhi_three (m v : Fin 3 → ℝ) : rPhi act dact dl ρ s η 3 m v = act (eg v 0) := by
  rw [rPhi_lt (by norm_num)]
  simp [mlpPhi]

lemma rPhi_five (m v : Fin 5 → ℝ) : rPhi act dact dl ρ s η 5 m v = eg v 2 * dact (eg v 3) := by
  simp [NoRank.rewritePhi, mlpOmega]

/-! ### Limit pivots of P′ -/

/-- In P′ the G-vars of uses 0 and 2 (unit input) are their own Gaussian coordinates. -/
lemma zG_rewritten_first {K u : ℕ} (hu : u = 0 ∨ u = 2) {m : ℕ} (hm : u + 1 ≤ m) (ξ : Fin m → ℝ) :
    zG mlpMat mlpTr (fun _ => 1) (rPhi act dact dl ρ s η) m (rTheta act dact dl ρ s η K m) ξ ⟨u, hm⟩ = ξ ⟨u, hm⟩ :=
  zG_first_unit mlpMat mlpTr (fun _ => 1) _ (rPsi act dact dl ρ s η) (mlp_first_use hu)
    (mlp_first_cls (by rcases hu with h | h <;> simp [h]))
    (fun m v => by rcases hu with rfl | rfl <;> simp [rPhi_zero, rPhi_two]) hm ξ

/-- The limit pivot of use 3 is nonzero as soon as act is nonzero somewhere. -/
lemma pivot3_ne (hφ : JointPL (rPhi act dact dl ρ s η)) {x0 : ℝ} (hx0 : act x0 ≠ 0) :
    rPivot act dact dl ρ s η 3 ≠ 0 := by
  refine pivot_first_ne _ _ _ _ _ hφ (mlp_first_cls (by simp)) (fun _ => x0) ?_
  unfold inpM
  simp only [le_refl, ↓reduceDIte, rPhi_three, one_mul, eg, show 0 < 3 by decide]
  have h := zG_rewritten_first (act := act) (dact := dact) (dl := dl) (ρ := ρ) (s := s) (η := η) (K := 7) (u := 0)
    (Or.inl rfl) (show 1 ≤ 3 by decide) (fun _ => x0)
  simp only [Fin.castLE_mk] at h ⊢
  rw [h]
  exact hx0

/-- A zero limit pivot of use 5 makes act' vanish on the range of L*_33 ξ_3, the limit G-var of use 3. -/
lemma dact_zero_of_pivot5 (hφ : JointPL (rPhi act dact dl ρ s η))
    (h0 : rPivot act dact dl ρ s η 5 = 0) (t : ℝ) :
    dact (pg (rTheta act dact dl ρ s η 7 5) 0 3 3 * t) = 0 := by
  by_contra ht
  refine absurd h0 (pivot_first_ne _ _ _ _ _ hφ (mlp_first_cls (by simp))
    (fun c : Fin 5 => if (c : ℕ) = 2 then 1 else if (c : ℕ) = 3 then t else 0) ?_)
  unfold inpM
  simp only [le_refl, ↓reduceDIte, rPhi_five, one_mul, eg, show 2 < 5 by decide, show 3 < 5 by decide]
  have h2 := zG_rewritten_first (act := act) (dact := dact) (dl := dl) (ρ := ρ) (s := s) (η := η) (K := 7) (u := 2)
    (Or.inr rfl) (show 3 ≤ 5 by decide) (fun c : Fin 5 => if (c : ℕ) = 2 then 1 else if (c : ℕ) = 3 then t else 0)
  have h3 := zG_first_use mlpMat mlpTr (fun _ => 1) (rPhi act dact dl ρ s η) (k := 3)
    (by intro t ht; interval_cases t <;> decide) 5 (show 4 ≤ 5 by decide) (rTheta act dact dl ρ s η 7 5)
    (fun c : Fin 5 => if (c : ℕ) = 2 then 1 else if (c : ℕ) = 3 then t else 0)
  simp only [Fin.castLE_mk] at h2 h3 ⊢
  rw [h2, h3]
  simpa using ht

/-- Zero limit pivot of use 3 forces act ≡ 0. -/
lemma act_zero_of_pivot3 (hφ : JointPL (rPhi act dact dl ρ s η))
    (h0 : rPivot act dact dl ρ s η 3 = 0) (x : ℝ) : act x = 0 :=
  by_contra fun hx => pivot3_ne hφ hx h0

/-- The limit G-var coefficient L*_33 of use 3 read at stage 5 is its pivot. -/
lemma pg_three_eq_pivot :
    pg (rTheta act dact dl ρ s η 7 5) 0 3 3 = rPivot act dact dl ρ s η 3 := by
  rw [pivotStar_first _ _ _ _ _ (show 3 < 5 by decide) (mlp_first_cls (by simp))]
  exact (cholRec_first _ _ (mlp_first_cls (by simp))).symm

/-! ### Empirical pivots of P′ -/

section Executed

variable {n : ℕ} (Ws : Idx 5 n → ℝ)

/-- The executed G-vars of P′. -/
abbrev rG (act dact dl : ℝ → ℝ) (ρ s η : ℝ) (k : ℕ) : Fin n → Fin k → ℝ :=
  gvarsT mlpMat mlpTr (rX act dact dl ρ s η) n k Ws

/-- The empirical pivot of a first use is the root of the mean square of its input. -/
lemma empPivot_first {u : ℕ} (hu : u = 3 ∨ u = 5) :
    empPivot mlpMat mlpTr (fun _ => 1) (rPhi act dact dl ρ s η) (rPsi act dact dl ρ s η) n u Ws
      = Real.sqrt (ip (xin (rX act dact dl ρ s η) (rG Ws act dact dl ρ s η u) u)
          (xin (rX act dact dl ρ s η) (rG Ws act dact dl ρ s η u) u)) := by
  unfold empPivot
  rw [cholRec_first _ _ (mlp_first_cls (by tauto))]
  rfl

/-- A first use with a zero executed input has a zero empirical pivot. -/
lemma empPivot_eq_zero {u : ℕ} (hu : u = 3 ∨ u = 5)
    (h : xin (rX act dact dl ρ s η) (rG Ws act dact dl ρ s η u) u = 0) :
    empPivot mlpMat mlpTr (fun _ => 1) (rPhi act dact dl ρ s η) (rPsi act dact dl ρ s η) n u Ws = 0 := by
  rw [empPivot_first Ws hu, h]
  simp [ip]

/-- With act ≡ 0 the input of use 3 vanishes at every width. -/
lemma xin_three_zero (hact : ∀ x, act x = 0) :
    xin (rX act dact dl ρ s η) (rG Ws act dact dl ρ s η 3) 3 = 0 := by
  funext j
  rw [xin_xM _ _ _ _ le_rfl j]
  simp [rPhi_three, hact]

/-- With act ≡ 0 the hidden pre-activation g_3 = W act(g_0)/√n vanishes at every width. -/
lemma gvar_three_zero (hact : ∀ x, act x = 0) (j : Fin n) :
    rG Ws act dact dl ρ s η 5 j ⟨3, by norm_num⟩ = 0 := by
  unfold rG
  rw [gvarsT_col mlpMat mlpTr (rX act dact dl ρ s η) Ws
    (show 3 < 5 by norm_num) j, xin_three_zero Ws hact]
  simp [mlpTr]

/-- With act ≡ 0 and act'(0) = 0, or with act' ≡ 0, the input g_2 act'(g_3) of use 5 vanishes at every width. -/
lemma xin_five_zero (h : (∀ x, act x = 0) ∧ dact 0 = 0 ∨ ∀ y, dact y = 0) :
    xin (rX act dact dl ρ s η) (rG Ws act dact dl ρ s η 5) 5 = 0 := by
  funext j
  rw [xin_xM _ _ _ _ le_rfl j]
  simp only [Pi.zero_apply, one_mul, rPhi_five, eg, show 3 < 5 by decide, ↓reduceDIte, Fin.castLE_mk]
  rcases h with ⟨ha, hd⟩ | hd
  · rw [gvar_three_zero Ws ha j, hd, mul_zero]
  · rw [hd, mul_zero]

end Executed

/-- A zero limit pivot of use 5 forces act ≡ 0 with act'(0) = 0, or act' ≡ 0. -/
lemma zero_input_of_pivot5 (hφ : JointPL (rPhi act dact dl ρ s η))
    (h0 : rPivot act dact dl ρ s η 5 = 0) : (∀ x, act x = 0) ∧ dact 0 = 0 ∨ ∀ y, dact y = 0 := by
  by_cases hact : ∀ x, act x = 0
  · exact Or.inl ⟨hact, by simpa using dact_zero_of_pivot5 hφ h0 0⟩
  · obtain ⟨x0, hx0⟩ := not_forall.1 hact
    have hL3 : pg (rTheta act dact dl ρ s η 7 5) 0 3 3 ≠ 0 := by
      rw [pg_three_eq_pivot]
      exact pivot3_ne hφ hx0
    refine Or.inr fun y => ?_
    have := dact_zero_of_pivot5 hφ h0 (y / pg (rTheta act dact dl ρ s η 7 5) 0 3 3)
    rwa [mul_div_cancel₀ _ hL3] at this

/-- A first use whose executed input vanishes at every width has a zero empirical pivot, surely. -/
lemma tendsto_empPivot_null {u : ℕ} (hu : u = 3 ∨ u = 5)
    (h : ∀ (n : ℕ) (Ws : Idx 5 n → ℝ), xin (rX act dact dl ρ s η) (rG Ws act dact dl ρ s η u) u = 0) :
    Tendsto (fun n => matsLaw 5 n {Ws | empPivot mlpMat mlpTr (fun _ => 1) (rPhi act dact dl ρ s η)
      (rPsi act dact dl ρ s η) n u Ws ≠ 0}) atTop (𝓝 0) := by
  refine tendsto_const_nhds.congr fun n => ?_
  have : {Ws | empPivot mlpMat mlpTr (fun _ => 1) (rPhi act dact dl ρ s η) (rPsi act dact dl ρ s η) n u Ws ≠ 0}
      = ∅ := by
    ext Ws
    simp [empPivot_eq_zero Ws hu (h n Ws)]
  rw [this, measure_empty]

/-- **P′ is in `RankStableOpp`**: uses 3 and 5, the only ones followed by an opposite use of W, are rank stable. -/
theorem rankStableOpp_rewritten (hφ : JointPL (rPhi act dact dl ρ s η)) :
    NoRank.RankStableOpp mlpMat mlpTr (fun _ => 1) (rPhi act dact dl ρ s η) (rPsi act dact dl ρ s η) 7 := by
  intro u j huj hj hm htr h0
  interval_cases j <;> interval_cases u <;>
    first
    | exact tendsto_empPivot_null (Or.inl rfl) fun n Ws => xin_three_zero Ws (act_zero_of_pivot3 hφ h0)
    | exact tendsto_empPivot_null (Or.inr rfl) fun n Ws => xin_five_zero Ws (zero_input_of_pivot5 hφ h0)
    | (exfalso; revert hm htr; decide)

/-! ### The headline -/

/-- Use 5 factors as ℓ'(m_4) times g_2 act'(g_3). -/
lemma factor_five (m v : Fin 5 → ℝ) :
    (fun _ : ℕ => (1 : ℝ)) 5 * mlpPhi act dact dl ρ s η 5 m v = mlpCoef dl m * mlpOmega dact 5 m v := by
  simp only [mlpPhi, mlpCoef, mlpOmega, one_mul, show (5 : ℕ) ≠ 3 by decide, ↓reduceIte]
  ring

lemma pl_mlpCoef (hl : Lip dl) : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (mlpCoef dl) L p :=
  (((plx_coord (4 : Fin 5)).comp hl : Plx fun m : Fin 5 → ℝ => dl (m 4))).pl

lemma pl_mlpOmega (hd : Lip dact) : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun v : Fin (5 + 5) → ℝ =>
    mlpOmega dact 5 (fun b => v (Fin.castAdd 5 b)) (fun d => v (Fin.natAdd 5 d))) L p :=
  ((plx_eg_right 2).mul ((plx_eg_right 3).comp hd)).pl

/-- **One μP SGD step of the MLP at every test degree and every moment** for Lipschitz act, act', ℓ' alone. -/
theorem mlp_step_all_degrees (act dact dl : ℝ → ℝ) (ρ s η : ℝ) (ha : Lip act) (hd : Lip dact) (hl : Lip dl) :
    (∀ p : ℕ, StableDeg.ConvDeg p (fun n Ws => gvarsT mlpMat mlpTr
        (xM (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η)) n 7 Ws)
      (zG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) 7
        (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η) 7 7))) ∧
    ∀ b ≤ 7, CvP (fun n => matsLaw 5 n)
      (fun n Ws => momF (mlpPsi act dact dl ρ s η) (gvarsT mlpMat mlpTr
        (xM (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η)) n 7 Ws) b)
      (momStar mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η) 7 b) := by
  have hφ := jointPL_mlpPhi ρ s η ha hd hl
  have hψ := jointPL_mlpPsi ρ s η ha hd hl
  obtain ⟨L, p, hc⟩ := pl_mlpCoef hl
  have hψ' : JointPL (rPsi act dact dl ρ s η) := NoRank.jointPL_rewritePsi hc hψ
  have hφ' : JointPL (rPhi act dact dl ρ s η) := NoRank.jointPL_rewritePhi hc hφ (pl_mlpOmega hd)
  have hRS : NoRank.RankStableOpp mlpMat mlpTr (Function.update (fun _ : ℕ => (1 : ℝ)) 5 1)
      (rPhi act dact dl ρ s η) (rPsi act dact dl ρ s η) 7 := by
    rw [update_one]
    exact rankStableOpp_rewritten hφ'
  exact NoRank.master_of_momBdd mlpMat mlpTr _ _ _ hφ hψ 7
    (NoRank.momBdd_of_rewrite 5 (mlpCoef dl) (mlpOmega dact) _ _ mlpMat mlpTr factor_five hc hψ'
      (NoRank.momBdd_of_rankStableOpp mlpMat mlpTr _ _ _ hφ' hψ' 7 hRS))

end Rewritten

end TensorEngine.Programs.GenX.NoRankMlp
