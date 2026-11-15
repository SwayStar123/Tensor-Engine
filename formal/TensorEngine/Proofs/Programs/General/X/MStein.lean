/- NETSOR⊤+ (and general NETSOR⊤): the Stein form of the Ż coefficients for any number of correlated uses.

   The limit Ż coefficient of instruction k on an earlier use t of the opposite class (slot 2 of the limit
   parameters) is c*_tk = E[ξ_t res_k(ξ)], res_k = x̃^k(Z) − Σ_(u<k, same class) L*_ku dir_u the limit Gram-Schmidt
   residual of the input of k as a function of the standard Gaussian row ξ (`zdotStar_eq_cov`). When every φ is
   differentiable in the row, the row map is differentiable in ξ (`differentiable_stGM`) and Stein's lemma gives
   c*_tk = E[∂res_k/∂ξ_t] (`zdotGM_stein`): a TOTAL derivative in ξ_t, which follows ξ_t through every later G-var
   (all later uses of t's class, via the Cholesky coefficients, and every Ż term). After the triangular change of
   variables Ẑ_j = Σ_t L*_jt ξ_t within t's class, Σ_t c*_tk dir_t = Σ_j E[∂res_k/∂Ẑ_j] x̃^j: Yang's Ż summed over
   the correlated uses (that rewriting is linear algebra, not formalized). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.X.MRowBasic
import TensorEngine.Proofs.Programs.General.X.MRowLoc
import TensorEngine.Proofs.Programs.Stein

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-! ### Differentiability of the row map in the Gaussian row -/

section Diff

lemma differentiable_ite_zero {m : ℕ} (p : Prop) [Decidable p] {f : (Fin m → ℝ) → ℝ} (hf : Differentiable ℝ f) :
    Differentiable ℝ fun e => if p then f e else 0 := by
  by_cases h : p
  · simp only [h, if_true]
    exact hf
  · simp only [h, if_false]
    exact differentiable_const 0

variable {m : ℕ} {k k' : ℕ} (θ : ParG k') {S : (Fin m → ℝ) → Fin k → Fin 2 → ℝ}
  (hS : ∀ s q, Differentiable ℝ fun e => S e s q)
include hS

lemma differentiable_sg (q : Fin 2) (t : ℕ) : Differentiable ℝ fun e => sg (S e) q t := by
  by_cases ht : t < k
  · simp only [sg, dif_pos ht]
    exact hS _ q
  · simp only [sg, dif_neg ht]
    exact differentiable_const 0

variable {ev : (Fin m → ℝ) → ℕ → ℝ} (hev : ∀ s, Differentiable ℝ fun e => ev e s)
include hev

lemma differentiable_aRow (s : ℕ) : Differentiable ℝ fun e => aRow mat tr θ (S e) (ev e) s := by
  unfold aRow
  refine (hev s).sub (Differentiable.fun_sum fun t _ => ?_)
  exact differentiable_ite_zero _ ((differentiable_sg hS 1 t).const_mul _)

lemma differentiable_gamRow (s : ℕ) : Differentiable ℝ fun e => gamRow mat tr θ (S e) (ev e) s := by
  unfold gamRow
  refine (((differentiable_aRow mat tr θ hS hev s).const_mul _).add
    (Differentiable.fun_sum fun t _ => ?_)).const_mul _
  exact differentiable_ite_zero _ ((differentiable_sg hS 1 t).const_mul _)

end Diff

section DiffRow

variable (hφd : ∀ a (v : Fin a → ℝ), Differentiable ℝ (φ a v))
include hφd

lemma differentiable_inpM {m : ℕ} (θ : ParG m) (k a : ℕ) : Differentiable ℝ (inpM σ φ θ k a) := by
  unfold inpM
  by_cases h : a ≤ k
  · simp only [h, ↓reduceDIte]
    exact ((hφd a _).comp (differentiable_pi.2 fun i => differentiable_apply _)).const_mul _
  · simp only [h, ↓reduceDIte]
    exact differentiable_const 0

/-- Every coordinate of the row map is differentiable in the row when every φ is differentiable in the row. -/
theorem differentiable_stGM : ∀ (k : ℕ) (θ : ParG k) (s : Fin k) (q : Fin 2),
    Differentiable ℝ fun e => stG mat tr σ φ k θ e s q
  | 0, _, s, _ => s.elim0
  | k + 1, θ, s, q => by
      have hS : ∀ (s : Fin k) (q : Fin 2), Differentiable ℝ fun e : Fin (k + 1) → ℝ =>
          stG mat tr σ φ k (restP θ) (Fin.init e) s q := fun s q =>
        (differentiable_stGM k (restP θ) s q).comp (differentiable_pi.2 fun _ => differentiable_apply _)
      have hev : ∀ s, Differentiable ℝ fun e : Fin (k + 1) → ℝ => eg e s := fun s => by
        by_cases hs : s < k + 1
        · simp only [eg, dif_pos hs]
          exact differentiable_apply _
        · simp only [eg, dif_neg hs]
          exact differentiable_const 0
      refine Fin.lastCases ?_ (fun s' => ?_) s
      · have hG : Differentiable ℝ fun e : Fin (k + 1) → ℝ =>
            newG mat tr θ (stG mat tr σ φ k (restP θ) (Fin.init e)) (eg e) := by
          unfold newG
          refine ((Differentiable.fun_sum fun s _ => ?_).add
            ((differentiable_aRow mat tr θ hS hev k).const_mul _)).add (Differentiable.fun_sum fun t _ => ?_)
          · exact differentiable_ite_zero _ ((differentiable_gamRow mat tr θ hS hev s).const_mul _)
          · exact differentiable_ite_zero _ ((differentiable_sg hS 1 t).const_mul _)
        have hD : Differentiable ℝ fun e : Fin (k + 1) → ℝ =>
            newD mat tr σ φ θ (stG mat tr σ φ k (restP θ) (Fin.init e)) := by
          unfold newD
          refine (((differentiable_inpM σ φ hφd θ k k).comp (differentiable_pi.2 fun j => hS j 0)).sub
            (Differentiable.fun_sum fun u _ => ?_)).const_mul _
          exact differentiable_ite_zero _ ((differentiable_sg hS 1 u).const_mul _)
        have heq : (fun e => stG mat tr σ φ (k + 1) θ e (Fin.last k) q)
            = fun e => if q = 0 then newG mat tr θ (stG mat tr σ φ k (restP θ) (Fin.init e)) (eg e)
                else newD mat tr σ φ θ (stG mat tr σ φ k (restP θ) (Fin.init e)) := by
          funext e
          simp only [stG, Fin.snoc_last]
          fin_cases q <;> simp
        rw [heq]
        by_cases hq : q = 0
        · simp only [hq, if_true]
          exact hG
        · simp only [hq, if_false]
          exact hD
      · have heq : (fun e => stG mat tr σ φ (k + 1) θ e (Fin.castSucc s') q)
            = fun e => stG mat tr σ φ k (restP θ) (Fin.init e) s' q := by
          funext e
          simp only [stG, Fin.snoc_castSucc]
        rw [heq]
        exact hS s' q

end DiffRow

/-! ### The Ż coefficients -/

/-- The limit parameters have no h* (slot 1). -/
lemma pg_thetaStarG_one {K : ℕ} : ∀ k s t, pg (thetaStarG mat tr σ φ ψ K k) 1 s t = 0
  | 0, s, t => by simp [pg]
  | k + 1, s, t => by
      show pg (growP (thetaStarG mat tr σ φ ψ K k) _) 1 s t = 0
      by_cases hs : s < k
      · by_cases ht : t < k
        · rw [pg_growP_old _ _ 1 hs ht, pg_thetaStarG_one k s t]
        · by_cases htk : t = k
          · subst htk
            exact pg_growP_pad _ _ 1 hs
          · unfold pg
            rw [dif_pos (hs.trans (Nat.lt_succ_self k)), dif_neg (by omega)]
      · by_cases hsk : s = k
        · subst hsk
          by_cases ht : t < s + 1
          · rw [pg_growP_new _ _ 1 ht]
            rfl
          · unfold pg
            rw [dif_pos (Nat.lt_succ_self s), dif_neg ht]
        · unfold pg
          rw [dif_neg (by omega)]

lemma aRow_star {K k m : ℕ} (S : Fin m → Fin 2 → ℝ) (e : ℕ → ℝ) (t : ℕ) :
    aRow mat tr (thetaStarG mat tr σ φ ψ K k) S e t = e t := by
  unfold aRow
  simp [pg_thetaStarG_one]

lemma integrable_coord_mul_pl {k : ℕ} (j : Fin k) {F : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hF : PseudoLipschitz F L p) : Integrable (fun ξ => ξ j * F ξ) (stdPi k) := by
  have h := PseudoLipschitz.mul' (pseudoLipschitz_coord j) hF
  exact integrable_stdPi_of_growth h.continuous.aestronglyMeasurable fun ξ => h.growth ξ

/-- E|∂_v Φ(G ξ)| < ∞ for Φ pseudo-Lipschitz and G linear: the derivative is polynomially bounded. -/
lemma integrable_fderiv_comp_clm {k m : ℕ} {Φ : (Fin m → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hpl : PseudoLipschitz Φ L p)
    (G : (Fin k → ℝ) →L[ℝ] (Fin m → ℝ)) (v : Fin m → ℝ) :
    Integrable (fun ξ => fderiv ℝ Φ (G ξ) v) (stdPi k) := by
  refine integrable_stdPi_of_growth
    ((measurable_fderiv_apply_const ℝ Φ _).comp G.continuous.measurable).aestronglyMeasurable
    (C := |L| * 2 ^ p * max 1 ‖G‖ ^ p * ‖v‖) (r := p) fun ξ => ?_
  have h1 := (fderiv ℝ Φ (G ξ)).le_opNorm v
  have h2 := norm_fderiv_le_of_pl hpl (G ξ)
  have h3 : 1 + ‖G ξ‖ ≤ max 1 ‖G‖ * (1 + ‖ξ‖) := by
    have := G.le_opNorm ξ
    have := le_max_left 1 ‖G‖
    have := le_max_right 1 ‖G‖
    nlinarith [norm_nonneg ξ, norm_nonneg G]
  rw [← Real.norm_eq_abs]
  calc ‖fderiv ℝ Φ (G ξ) v‖ ≤ ‖fderiv ℝ Φ (G ξ)‖ * ‖v‖ := h1
    _ ≤ |L| * 2 ^ p * (1 + ‖G ξ‖) ^ p * ‖v‖ := by gcongr
    _ ≤ |L| * 2 ^ p * (max 1 ‖G‖ * (1 + ‖ξ‖)) ^ p * ‖v‖ := by gcongr
    _ = |L| * 2 ^ p * max 1 ‖G‖ ^ p * ‖v‖ * (1 + ‖ξ‖) ^ p := by rw [mul_pow]; ring

variable {φ} (hφ : JointPL φ)
include hφ

lemma locPL_resStar (K k : ℕ) :
    ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (resStar mat tr σ φ ψ K k) L p := by
  set θs := thetaStarG mat tr σ φ ψ K k
  have h : LocPL (fun (θ : ParG k) ξ => inpM σ φ θ k k (zG mat tr σ φ k θ ξ)
      - ∑ u : Fin k, if cls mat tr u = cls mat tr k then
          cholRec (cls mat tr) (gramG mat tr σ φ k θs) k u * sg (stG mat tr σ φ k θ ξ) 1 u else 0) θs :=
    (locPL_inp_zGM mat tr σ φ hφ θs k).sub (LocPL.finset_sum _ fun u _ =>
      LocPL.ite_const _ ((LocPL.const _).mul (locPL_sg (locPL_stGM mat tr σ φ hφ k θs) 1 u)))
  exact h.pl_at

lemma locPL_sg_star (K k : ℕ) (u : ℕ) :
    ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => sg (stG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ) 1 u) L p :=
  (locPL_sg (locPL_stGM mat tr σ φ hφ k (thetaStarG mat tr σ φ ψ K k)) 1 u).pl_at

/-- **The Ż coefficient is a covariance with the residual**: c*_tk = E[ξ_t res_k(ξ)] (any number of uses). -/
theorem zdotStar_eq_cov {K k t : ℕ} (htk : t < k) (hc : cls mat tr t = oppClass mat tr k) :
    pg (thetaStarG mat tr σ φ ψ K (k + 1)) 2 k t
      = ∫ ξ, ξ ⟨t, htk⟩ * resStar mat tr σ φ ψ K k ξ ∂(stdPi k) := by
  set θs := thetaStarG mat tr σ φ ψ K k with hθs
  show pg (growP θs _) 2 k t = _
  rw [pg_growP_new _ _ 2 (htk.trans (Nat.lt_succ_self k))]
  show (if cls mat tr t = oppClass mat tr k then
      (∫ ξ, aRow mat tr θs (stG mat tr σ φ k θs ξ) (eg ξ) t * inpM σ φ θs k k (zG mat tr σ φ k θs ξ) ∂(stdPi k))
        - ∑ u : Fin k, if cls mat tr u = cls mat tr k then cholRec (cls mat tr) (gramG mat tr σ φ k θs) k u
            * ∫ ξ, aRow mat tr θs (stG mat tr σ φ k θs ξ) (eg ξ) t * sg (stG mat tr σ φ k θs ξ) 1 u ∂(stdPi k)
          else 0
      else 0) = _
  rw [if_pos hc]
  have heg : ∀ ξ : Fin k → ℝ, eg ξ t = ξ ⟨t, htk⟩ := fun ξ => by simp only [eg, dif_pos htk]
  simp only [hθs, aRow_star, heg]
  obtain ⟨La, pa, hA⟩ := (locPL_inp_zGM mat tr σ φ hφ (thetaStarG mat tr σ φ ψ K k) k).pl_at
  have hint_u : ∀ u : Fin k, Integrable (fun ξ => ξ ⟨t, htk⟩
      * sg (stG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ) 1 u) (stdPi k) := fun u => by
    obtain ⟨L, p, h⟩ := locPL_sg_star mat tr σ ψ hφ K k u
    exact integrable_coord_mul_pl ⟨t, htk⟩ h
  unfold resStar
  simp_rw [mul_sub, Finset.mul_sum]
  rw [integral_sub (integrable_coord_mul_pl ⟨t, htk⟩ hA)
    (integrable_finset_sum _ fun u _ => ?_), integral_finset_sum _ fun u _ => ?_]
  · congr 1
    refine Finset.sum_congr rfl fun u _ => ?_
    by_cases hu : cls mat tr u = cls mat tr k
    · simp only [hu, if_true]
      rw [← integral_const_mul]
      congr 1
      funext ξ
      ring
    · simp only [hu, if_false, mul_zero, integral_zero]
  · by_cases hu : cls mat tr u = cls mat tr k
    · simp only [hu, if_true]
      exact ((hint_u u).const_mul (cholRec (cls mat tr) (gramG mat tr σ φ k _) k u)).congr
        (ae_of_all _ fun ξ => by ring)
    · simp only [hu, if_false, mul_zero]
      exact integrable_zero _ _ _
  · by_cases hu : cls mat tr u = cls mat tr k
    · simp only [hu, if_true]
      exact ((hint_u u).const_mul (cholRec (cls mat tr) (gramG mat tr σ φ k _) k u)).congr
        (ae_of_all _ fun ξ => by ring)
    · simp only [hu, if_false, mul_zero]
      exact integrable_zero _ _ _

/-- **Stein form of the Ż coefficients, any number of correlated uses.** If every φ is differentiable in the row,
    c*_tk = E[∂res_k(ξ)/∂ξ_t] (total derivative in ξ_t). -/
theorem zdotGM_stein (hφd : ∀ a (v : Fin a → ℝ), Differentiable ℝ (φ a v)) {K k t : ℕ} (htk : t < k)
    (hc : cls mat tr t = oppClass mat tr k) :
    pg (thetaStarG mat tr σ φ ψ K (k + 1)) 2 k t
      = ∫ ξ, fderiv ℝ (resStar mat tr σ φ ψ K k) ξ (Pi.single ⟨t, htk⟩ 1) ∂(stdPi k) := by
  rw [zdotStar_eq_cov mat tr σ ψ hφ htk hc]
  obtain ⟨L, p, hpl⟩ := locPL_resStar mat tr σ ψ hφ K k
  refine stein_stdPi_pl ⟨t, htk⟩ hpl ?_
  unfold resStar
  refine ((differentiable_inpM σ φ hφd _ k k).comp
    (differentiable_pi.2 fun j => differentiable_stGM mat tr σ φ hφd k _ j 0)).sub
    (Differentiable.fun_sum fun u _ => differentiable_ite_zero _ ?_)
  exact (differentiable_sg (differentiable_stGM mat tr σ φ hφd k _) 1 u).const_mul _

/-- Gradient independence at a use: c*_tk = 0 when the residual of k does not depend on ξ_t (φ differentiable). -/
theorem zdotGM_eq_zero_of_indep (hφd : ∀ a (v : Fin a → ℝ), Differentiable ℝ (φ a v)) {K k t : ℕ} (htk : t < k)
    (hc : cls mat tr t = oppClass mat tr k)
    (hind : ∀ ξ (x : ℝ), resStar mat tr σ φ ψ K k (Function.update ξ ⟨t, htk⟩ x) = resStar mat tr σ φ ψ K k ξ) :
    pg (thetaStarG mat tr σ φ ψ K (k + 1)) 2 k t = 0 := by
  have hdiff : Differentiable ℝ (resStar mat tr σ φ ψ K k) := by
    unfold resStar
    refine ((differentiable_inpM σ φ hφd _ k k).comp
      (differentiable_pi.2 fun j => differentiable_stGM mat tr σ φ hφd k _ j 0)).sub
      (Differentiable.fun_sum fun u _ => differentiable_ite_zero _ ?_)
    exact (differentiable_sg (differentiable_stGM mat tr σ φ hφd k _) 1 u).const_mul _
  have hzero : ∀ ξ, fderiv ℝ (resStar mat tr σ φ ψ K k) ξ (Pi.single ⟨t, htk⟩ 1) = 0 := by
    intro ξ
    have hl : HasDerivAt (fun c : ℝ => ξ + c • (Pi.single ⟨t, htk⟩ (1 : ℝ) : Fin k → ℝ))
        (Pi.single ⟨t, htk⟩ (1 : ℝ) : Fin k → ℝ) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (Pi.single ⟨t, htk⟩ (1 : ℝ) : Fin k → ℝ)).const_add ξ
    have hd := ((hdiff ξ).hasFDerivAt).comp_hasDerivAt_of_eq 0 hl (by simp)
    have hconst : (resStar mat tr σ φ ψ K k ∘ fun c : ℝ => ξ + c • (Pi.single ⟨t, htk⟩ (1 : ℝ) : Fin k → ℝ))
        = fun _ => resStar mat tr σ φ ψ K k ξ := by
      funext c
      have : ξ + c • (Pi.single ⟨t, htk⟩ (1 : ℝ) : Fin k → ℝ) = Function.update ξ ⟨t, htk⟩ (ξ ⟨t, htk⟩ + c) := by
        funext i
        by_cases hi : i = ⟨t, htk⟩
        · subst hi
          simp
        · simp [hi]
      rw [Function.comp_apply, this, hind]
    rw [hconst] at hd
    exact hd.unique (hasDerivAt_const (0 : ℝ) (resStar mat tr σ φ ψ K k ξ))
  rw [zdotGM_stein mat tr σ ψ hφ hφd htk hc]
  simp [hzero]

end TensorEngine.Programs.GenX
