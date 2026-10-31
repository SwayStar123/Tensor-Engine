/- The limit pivot under `PhiReg`: E res_k(ξ)² = L*_kk² (the Gram-Schmidt identity `GenX.pivot_sq_eq`, stated for
   joint pseudo-Lipschitz φ) for programs whose φ is regular only in the row, and in the moments only near
   bounded ones (`PhiReg`). The limit objects read φ_a only at the limit moments, so they coincide with those of
   the program that freezes the moments there (`frozenPhi`), which is joint pseudo-Lipschitz. -/
import TensorEngine.Proofs.RatesGeneral.DiagRow
import TensorEngine.Proofs.Programs.General.X.MPivot

open MeasureTheory

noncomputable section

namespace TensorEngine.RatesGen

open TensorEngine.Programs.GenX
open TensorEngine.Programs (cls sg cholRec stdPi)
open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K : ℕ)

/-! ### The program with frozen moments -/

/-- The limit moments m*_b, b < a. -/
def limMom (a : ℕ) : Fin a → ℝ := fun b => pg (thetaStarG mat tr σ φ ψ K K) 4 b b

/-- φ with the moments frozen at the limit moments (0 beyond K). -/
def frozenPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ :=
  fun a _ u => if a ≤ K then φ a (limMom mat tr σ φ ψ K a) u else 0

/-- The moment entries of θ are the limit moments below k. -/
abbrev AtLim (k : ℕ) {m : ℕ} (θ : ParG m) : Prop :=
  ∀ b < k, pg θ 4 b b = pg (thetaStarG mat tr σ φ ψ K K) 4 b b

variable {mat tr σ φ ψ K}

/-- `frozenPhi` is jointly pseudo-Lipschitz when φ is `PhiReg` at the limit moments. -/
lemma frozen_jointPL {cφ : ℕ → QC} {Θ : ℝ} (hΘ0 : 0 ≤ Θ) (hφ : PhiReg φ cφ Θ K)
    (hΘ : ∀ s t q, |thetaStarG mat tr σ φ ψ K K s t q| ≤ Θ) : JointPL (frozenPhi mat tr σ φ ψ K) := by
  intro a
  by_cases ha : a ≤ K
  · have hm : ‖limMom mat tr σ φ ψ K a‖ ≤ Θ := (pi_norm_le_iff_of_nonneg hΘ0).2 fun b => by
      rw [Real.norm_eq_abs]
      exact pg_abs_le hΘ0 hΘ 4 b b
    have hq := hφ a ha _ hm
    refine ⟨(cφ a).L, (cφ a).p, fun v v' => ?_⟩
    have h := hq.2 (limMom mat tr σ φ ψ K a) (limMom mat tr σ φ ψ K a) (fun c => v (Fin.natAdd a c)) (fun c => v' (Fin.natAdd a c)) (by simp) (by simp)
    simp only [sub_self, norm_zero, zero_add] at h
    simp only [frozenPhi, ha, ↓reduceIte]
    refine h.trans ?_
    have hL := hq.L_nonneg
    have n1 : ∀ w : Fin (a + a) → ℝ, ‖fun c => w (Fin.natAdd a c)‖ ≤ ‖w‖ := fun w =>
      (pi_norm_le_iff_of_nonneg (norm_nonneg w)).2 fun c => norm_le_pi_norm w _
    have n2 : ‖(fun c => v (Fin.natAdd a c)) - fun c => v' (Fin.natAdd a c)‖ ≤ ‖v - v'‖ :=
      (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun c => norm_le_pi_norm (v - v') (Fin.natAdd a c)
    gcongr
    · exact n1 v
    · exact n1 v'
  · exact ⟨0, 0, fun v v' => by simp [frozenPhi, ha]⟩

/-! ### Agreement at the limit parameters -/

lemma frozen_inpM {m k a : ℕ} (hk : k ≤ K) {θ : ParG m} (hθ : AtLim mat tr σ φ ψ K k θ) (u : Fin k → ℝ) :
    inpM σ (frozenPhi mat tr σ φ ψ K) θ k a u = inpM σ φ θ k a u := by
  unfold inpM
  by_cases h : a ≤ k
  · simp only [h, h.trans hk, ↓reduceDIte, ↓reduceIte, frozenPhi]
    congr 2
    funext b
    exact (hθ b (lt_of_lt_of_le b.isLt h)).symm
  · simp only [h, ↓reduceDIte]

lemma frozen_stG : ∀ k ≤ K, ∀ θ : ParG k, AtLim mat tr σ φ ψ K k θ →
    ∀ e, stG mat tr σ (frozenPhi mat tr σ φ ψ K) k θ e = stG mat tr σ φ k θ e
  | 0, _, _, _, _ => funext fun i => i.elim0
  | k + 1, hk, θ, hθ, e => by
      have ih := frozen_stG k (by omega) (restP θ) (fun b hb => by rw [pg_restP θ 4 hb hb]; exact hθ b (by omega))
        (Fin.init e)
      have hD : ∀ S : Fin k → Fin 2 → ℝ, newD mat tr σ (frozenPhi mat tr σ φ ψ K) θ S = newD mat tr σ φ θ S :=
        fun S => by
          unfold newD
          rw [frozen_inpM (k := k) (by omega) (fun b hb => hθ b (by omega))]
      simp only [stG]
      rw [ih, hD]

lemma frozen_zG {k : ℕ} (hk : k ≤ K) {θ : ParG k}
    (hθ : AtLim mat tr σ φ ψ K k θ) (e : Fin k → ℝ) :
    zG mat tr σ (frozenPhi mat tr σ φ ψ K) k θ e = zG mat tr σ φ k θ e := by
  funext s
  simp only [zG, frozen_stG k hk θ hθ e]

lemma frozen_gramG {k : ℕ} (hk : k ≤ K) {θ : ParG k}
    (hθ : AtLim mat tr σ φ ψ K k θ) (a b : ℕ) :
    gramG mat tr σ (frozenPhi mat tr σ φ ψ K) k θ a b = gramG mat tr σ φ k θ a b := by
  unfold gramG
  congr 1
  funext ξ
  rw [frozen_zG hk hθ, frozen_inpM hk hθ, frozen_inpM hk hθ]

/-- The limit parameters of the frozen program are those of the program, up to the horizon. -/
lemma frozen_thetaStar : ∀ j ≤ K, thetaStarG mat tr σ (frozenPhi mat tr σ φ ψ K) ψ K j = thetaStarG mat tr σ φ ψ K j
  | 0, _ => rfl
  | j + 1, hj => by
      have ih := frozen_thetaStar j (by omega)
      have hθ : AtLim mat tr σ φ ψ K j (thetaStarG mat tr σ φ ψ K j) :=
        fun b hb => (pg_thetaStarGM_stage mat tr σ φ ψ (K := K) (k := K) (by omega) 4 hb hb).symm
      have hG : gramG mat tr σ (frozenPhi mat tr σ φ ψ K) j (thetaStarG mat tr σ φ ψ K j)
          = gramG mat tr σ φ j (thetaStarG mat tr σ φ ψ K j) :=
        funext fun a => funext fun b => frozen_gramG (by omega) hθ a b
      show growP (thetaStarG mat tr σ (frozenPhi mat tr σ φ ψ K) ψ K j)
          (newRowStar mat tr σ (frozenPhi mat tr σ φ ψ K) ψ K j (thetaStarG mat tr σ (frozenPhi mat tr σ φ ψ K) ψ K j))
        = growP (thetaStarG mat tr σ φ ψ K j) (newRowStar mat tr σ φ ψ K j (thetaStarG mat tr σ φ ψ K j))
      rw [ih]
      congr 1
      funext t q
      simp only [newRowStar, hG, frozen_stG j (by omega) _ hθ, frozen_zG (by omega : j ≤ K) hθ,
        frozen_inpM (by omega : j ≤ K) hθ]

lemma frozen_resStar {k : ℕ} (hk : k ≤ K) (ξ : Fin k → ℝ) :
    resStar mat tr σ (frozenPhi mat tr σ φ ψ K) ψ K k ξ = resStar mat tr σ φ ψ K k ξ := by
  have hθ : AtLim mat tr σ φ ψ K k (thetaStarG mat tr σ φ ψ K k) :=
    fun b hb => (pg_thetaStarGM_stage mat tr σ φ ψ (K := K) (k := K) hk 4 hb hb).symm
  have hG : gramG mat tr σ (frozenPhi mat tr σ φ ψ K) k (thetaStarG mat tr σ φ ψ K k)
      = gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) :=
    funext fun a => funext fun b => frozen_gramG hk hθ a b
  unfold resStar
  rw [frozen_thetaStar k hk, hG, frozen_stG k hk _ hθ, frozen_zG hk hθ, frozen_inpM hk hθ]

/-- **The Gram-Schmidt identity under `PhiReg`**: E res_k(ξ)² = L*_kk², when the limit pivots of the earlier uses
    of k's class are nonzero (`GenX.pivot_sq_eq` for the frozen program). -/
theorem resStar_sq_integral {cφ : ℕ → QC} {Θ : ℝ} {k : ℕ} (hΘ0 : 0 ≤ Θ) (hφ : PhiReg φ cφ Θ K)
    (hΘ : ∀ s t q, |thetaStarG mat tr σ φ ψ K K s t q| ≤ Θ) (hk : k < K)
    (hprev : ∀ s < k, cls mat tr s = cls mat tr k →
      cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) s s ≠ 0) :
    ∫ ξ, resStar mat tr σ φ ψ K k ξ * resStar mat tr σ φ ψ K k ξ ∂(stdPi k)
      = cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k ^ 2 := by
  have hθ : AtLim mat tr σ φ ψ K k (thetaStarG mat tr σ φ ψ K k) :=
    fun b hb => (pg_thetaStarGM_stage mat tr σ φ ψ (K := K) (k := K) hk.le 4 hb hb).symm
  have hG : gramG mat tr σ (frozenPhi mat tr σ φ ψ K) k (thetaStarG mat tr σ φ ψ K k)
      = gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) :=
    funext fun a => funext fun b => frozen_gramG hk.le hθ a b
  have h := pivot_sq_eq mat tr σ ψ (frozen_jointPL hΘ0 hφ hΘ) hk (K := K) (u := k) (by
    rw [frozen_thetaStar k hk.le, hG]
    exact hprev)
  rw [frozen_thetaStar k hk.le, hG] at h
  simpa only [frozen_resStar hk.le] using h

/-! ### The residual at the limit parameters -/

lemma inpM_thetaOff {k a : ℕ} (θ : ParG k) (L : ℕ → ℝ) (u : Fin k → ℝ) :
    inpM σ φ (thetaOff θ L) k a u = inpM σ φ θ k a u := by
  unfold inpM
  by_cases h : a ≤ k
  · simp only [h, ↓reduceDIte]
    congr 2
    funext b
    exact pg_thetaOff_old θ L 4 (lt_of_lt_of_le b.isLt h) (lt_of_lt_of_le b.isLt h)
  · simp only [h, ↓reduceDIte]

/-- At the limit parameters the residual `resK` is the limit residual `resStar`. -/
lemma resK_thetaStar (k : ℕ) :
    resK mat tr σ φ k (thetaOff (thetaStarG mat tr σ φ ψ K k)
      (cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k)) = resStar mat tr σ φ ψ K k := by
  funext ξ
  unfold resK resStar
  rw [restP_thetaOff, inpM_thetaOff]
  congr 1
  refine Finset.sum_congr rfl fun u _ => ?_
  by_cases hc : cls mat tr u = cls mat tr k
  · simp only [hc, ite_true]
    rw [pg_thetaOff_new _ _ u.isLt]
  · simp only [hc, ite_false]

/-- The limit θ*'' (θ*_k with the off-diagonal row L*_kt) is bounded by Θ entrywise. -/
lemma thetaOff_star_bdd {Θ : ℝ} {k : ℕ} (hΘ0 : 0 ≤ Θ) (hΘ : ∀ s t q, |thetaStarG mat tr σ φ ψ K K s t q| ≤ Θ)
    (hk : k < K) :
    ∀ s t q, |thetaOff (thetaStarG mat tr σ φ ψ K k)
      (cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k) s t q| ≤ Θ := by
  have star : ∀ j ≤ K, ∀ (s t : Fin j) (q : Fin 5), |thetaStarG mat tr σ φ ψ K j s t q| ≤ Θ := fun j hj s t q => by
    have h := pg_thetaStarGM_stage mat tr σ φ ψ (K := K) (k := K) hj q s.isLt t.isLt
    have h1 := pg_abs_le hΘ0 hΘ q s t
    rw [h] at h1
    simpa [pg, s.isLt, t.isLt] using h1
  intro s t q
  refine Fin.lastCases ?_ (fun s' => ?_) s
  · refine Fin.lastCases ?_ (fun t' => ?_) t
    · simp [thetaOff, growP_lastM, hΘ0]
    · simp only [thetaOff, growP_lastM, Fin.val_castSucc, t'.isLt, and_true]
      split_ifs with h
      · have := star (k + 1) hk (Fin.last k) (Fin.castSucc t') 0
        simp only [thetaStarG, growP_lastM, newRowStar] at this
        simpa [h] using this
      · simpa using hΘ0
  · refine Fin.lastCases ?_ (fun t' => ?_) t
    · rw [thetaOff, growP_padM]
      simpa using hΘ0
    · rw [thetaOff, growP_oldM]
      exact star k hk.le s' t' q

end TensorEngine.RatesGen
