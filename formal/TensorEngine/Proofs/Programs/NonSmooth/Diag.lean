/- Gradient-independence programs (round 3, NonSmooth): when every class (matrix, direction) is used at most once
   before the horizon, the program has no moments, and every Ż coefficient vanishes (E[ξ_t x̃^k(Z)] = 0 for the
   earlier use t of the other direction of the matrix of k), the limit row map is diagonal: Z_c = ℓ_c ξ_c with
   ℓ_c² = E x̃^c(Z)² (independent centred Gaussians, Yang's GIA). Any nonlinearities (measurability is not even
   needed: the statement is about the limit parameters, defined by integrals). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.X.MlpStep
import TensorEngine.Proofs.Programs.NonSmooth.Defs

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

lemma momStar_zero {K k b : ℕ} (hb : b < k) : pg (thetaStarG mat tr σ φ psi0 K k) 4 b b = 0 := by
  rw [momStar_eq mat tr σ φ psi0 hb]
  simp

/-- **The limit row map of a gradient-independence program is diagonal.** -/
theorem zG_star_diag {K : ℕ} (ℓ : ℕ → ℝ)
    (hcls : ∀ a b, a < K → b < K → cls mat tr a = cls mat tr b → a = b)
    (hℓ : ∀ c < K, 0 ≤ ℓ c ∧ ℓ c ^ 2 = ∫ ξ, (σ c * φ c 0 (diagRow ℓ ξ)) ^ 2 ∂(stdPi c))
    (hgia : ∀ k < K, ∀ t : Fin k, cls mat tr t = oppClass mat tr k →
      ∫ ξ : Fin k → ℝ, ξ t * (σ k * φ k 0 (diagRow ℓ ξ)) ∂(stdPi k) = 0) :
    ∀ k ≤ K, ∀ ξ, zG mat tr σ φ k (thetaStarG mat tr σ φ psi0 K k) ξ = diagRow ℓ ξ := by
  intro k hk
  induction k with
  | zero => intro ξ; funext c; exact c.elim0
  | succ k ih =>
    have hkK : k < K := Nat.lt_of_succ_le hk
    have ih' := ih hkK.le
    set θ := thetaStarG mat tr σ φ psi0 K k with hθ
    -- the input of k at stage k, on the limit row map, is σ_k φ_k(0; ℓ ξ)
    have hinp : ∀ ξ : Fin k → ℝ, inpM σ φ θ k k (zG mat tr σ φ k θ ξ) = σ k * φ k 0 (diagRow ℓ ξ) := by
      intro ξ
      unfold inpM
      rw [dif_pos le_rfl]
      congr 2
      · funext b
        exact momStar_zero mat tr σ φ b.isLt
      · funext c
        rw [ih' ξ]
        rfl
    have hnone : ∀ s < k, cls mat tr s ≠ cls mat tr k := fun s hs h =>
      absurd (hcls s k (hs.trans hkK) hkK h) (Nat.ne_of_lt hs)
    have hpiv : pg (thetaStarG mat tr σ φ psi0 K (k + 1)) 0 k k = ℓ k := by
      show pg (growP θ _) 0 k k = ℓ k
      rw [pg_growP_new _ _ 0 (Nat.lt_succ_self k)]
      show cholRec (cls mat tr) (gramG mat tr σ φ k θ) k k = ℓ k
      rw [cholRec_first (cls mat tr) _ hnone]
      have hg : gramG mat tr σ φ k θ k k = ℓ k ^ 2 := by
        unfold gramG
        simp_rw [hinp]
        rw [(hℓ k hkK).2]
        congr 1
        funext ξ
        ring
      rw [hg, Real.sqrt_sq (hℓ k hkK).1]
    have hzdot : ∀ t : Fin k, cls mat tr t = oppClass mat tr k →
        pg (thetaStarG mat tr σ φ psi0 K (k + 1)) 2 k t = 0 := by
      intro t ht
      show pg (growP θ _) 2 k t = 0
      rw [pg_growP_new _ _ 2 (t.isLt.trans (Nat.lt_succ_self k))]
      show (newRowStar mat tr σ φ psi0 K k θ ⟨t, t.isLt.trans (Nat.lt_succ_self k)⟩ 2) = 0
      simp only [newRowStar, Matrix.cons_val_two, Matrix.cons_val_one, Matrix.head_cons, Matrix.tail_cons]
      rw [if_pos ht]
      have hsum : (∑ u : Fin k, if cls mat tr u = cls mat tr k then
          cholRec (cls mat tr) (gramG mat tr σ φ k θ) k u
            * ∫ ξ, aRow mat tr θ (stG mat tr σ φ k θ ξ) (eg ξ) t * sg (stG mat tr σ φ k θ ξ) 1 u ∂(stdPi k)
          else 0) = 0 :=
        Finset.sum_eq_zero fun u _ => if_neg (hnone u u.isLt)
      rw [hsum, sub_zero]
      have hfun : ∀ ξ : Fin k → ℝ, aRow mat tr θ (stG mat tr σ φ k θ ξ) (eg ξ) t * inpM σ φ θ k k (zG mat tr σ φ k θ ξ)
          = ξ t * (σ k * φ k 0 (diagRow ℓ ξ)) := by
        intro ξ
        rw [aRow_star, hinp, eg_of_lt]
      simp_rw [hfun]
      exact hgia k hkK t ht
    intro ξ
    funext c
    refine Fin.lastCases ?_ (fun c' => ?_) c
    · show stG mat tr σ φ (k + 1) (thetaStarG mat tr σ φ psi0 K (k + 1)) ξ (Fin.last k) 0 = ℓ (Fin.last k) * ξ (Fin.last k)
      simp only [stG, Fin.snoc_last, Matrix.cons_val_zero]
      rw [show restP (thetaStarG mat tr σ φ psi0 K (k + 1)) = θ from restP_growP _ _]
      unfold newG
      rw [Finset.sum_eq_zero fun (s : Fin k) _ => if_neg (hnone s s.isLt),
        Finset.sum_eq_zero fun (t : Fin k) _ => ?_, aRow_star, hpiv, eg_last]
      · simp
      · split_ifs with ht
        · rw [hzdot t ht, zero_mul]
        · rfl
    · have h1 := congrFun (init_zGM mat tr σ φ (thetaStarG mat tr σ φ psi0 K (k + 1)) ξ) c'
      simp only [Fin.init] at h1
      rw [h1, show restP (thetaStarG mat tr σ φ psi0 K (k + 1)) = θ from restP_growP _ _, ih' (Fin.init ξ)]
      rfl

/-- The limit pivots of a gradient-independence program are the ℓ_c. -/
theorem pivot_star_diag {K : ℕ} (ℓ : ℕ → ℝ)
    (hcls : ∀ a b, a < K → b < K → cls mat tr a = cls mat tr b → a = b)
    (hℓ : ∀ c < K, 0 ≤ ℓ c ∧ ℓ c ^ 2 = ∫ ξ, (σ c * φ c 0 (diagRow ℓ ξ)) ^ 2 ∂(stdPi c))
    (hgia : ∀ k < K, ∀ t : Fin k, cls mat tr t = oppClass mat tr k →
      ∫ ξ : Fin k → ℝ, ξ t * (σ k * φ k 0 (diagRow ℓ ξ)) ∂(stdPi k) = 0) {c : ℕ} (hc : c < K) :
    cholRec (cls mat tr) (gramG mat tr σ φ c (thetaStarG mat tr σ φ psi0 K c)) c c = ℓ c := by
  have hz := zG_star_diag mat tr σ φ ℓ hcls hℓ hgia c hc.le
  have hnone : ∀ s < c, cls mat tr s ≠ cls mat tr c := fun s hs h =>
    absurd (hcls s c (hs.trans hc) hc h) (Nat.ne_of_lt hs)
  rw [cholRec_first (cls mat tr) _ hnone]
  have hg : gramG mat tr σ φ c (thetaStarG mat tr σ φ psi0 K c) c c = ℓ c ^ 2 := by
    unfold gramG
    rw [(hℓ c hc).2]
    congr 1
    funext ξ
    unfold inpM
    rw [dif_pos le_rfl]
    have hm : (fun b : Fin c => pg (thetaStarG mat tr σ φ psi0 K c) 4 b b) = 0 := by
      funext b
      exact momStar_zero mat tr σ φ b.isLt
    have hr : (fun i : Fin c => zG mat tr σ φ c (thetaStarG mat tr σ φ psi0 K c) ξ (Fin.castLE le_rfl i))
        = diagRow ℓ ξ := by
      funext i
      rw [hz ξ]
      rfl
    rw [hm, hr]
    ring
  rw [hg, Real.sqrt_sq (hℓ c hc).1]

end TensorEngine.Programs.GenX.NonSmooth
