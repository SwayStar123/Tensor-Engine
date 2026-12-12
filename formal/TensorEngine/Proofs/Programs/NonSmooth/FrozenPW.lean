/- The piecewise master theorem for programs whose inputs read the moments, with no pivot hypothesis (round 6).

   The frozen program (every moment in the inputs replaced by its limit, `GenX.phiFrozen`) of a program with piecewise
   nonlinearities is again one (`eFrozen`: the moment variables substituted by constants, `PExpr.subst`), moment-free,
   with the same limit and the same kinks (`kinksOK_eFrozen`), hence rank stable (`rankStableG_pw`): the piecewise
   master theorem holds for it with no pivot hypothesis (`frozen_lln_pw`). The executed program stays close to it when
   its inputs are stable along the frozen arrays (`StabAlong`; `GenX.frozen_close`), which the calculus of
   `Degenerate/FrozenStab.lean` checks, together with the unit step (`stabAlong_heav`: the frozen values have no atom
   at the kink); the regularity the calculus asks for comes from the frozen master theorem (`regAlong_frozen`). Then
   degree-1 test functions and every moment converge (`netsorPW_master_frozen`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Degenerate.Frozen
import TensorEngine.Proofs.Programs.NonSmooth.MlpInitThm
import TensorEngine.Proofs.Programs.NonSmooth.PivPW
import TensorEngine.Proofs.Programs.NonSmooth.Rank
import TensorEngine.Proofs.Programs.NonSmooth.Tent

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Limits (PseudoLipschitz)

/-! ### Substitution -/

namespace PExpr

variable {d d' : ℕ}

/-- Substitute the expression s j for every variable j. -/
def subst : PExpr d → (Fin d → PExpr d') → PExpr d'
  | var j, s => s j
  | comp g args, s => comp g fun i => (args i).subst s
  | step κ, s => step (κ.subst s)

lemma eval_subst (s : Fin d → PExpr d') (x : Fin d' → ℝ) :
    ∀ e : PExpr d, (e.subst s).eval x = e.eval fun j => (s j).eval x
  | var _ => rfl
  | comp g args => by
      simp only [subst, eval]
      congr 1
      funext i
      exact eval_subst s x (args i)
  | step κ => by
      simp only [subst, eval]
      rw [eval_subst s x κ]

lemma wf_subst {s : Fin d → PExpr d'} (hs : ∀ j, (s j).WF) : ∀ e : PExpr d, e.WF → (e.subst s).WF
  | var j, _ => hs j
  | comp _ args, h => ⟨h.1, fun i => wf_subst hs (args i) (h.2 i)⟩
  | step κ, h => wf_subst hs κ h

lemma noKinkAtom_subst {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {u : Ω → Fin d' → ℝ} {s : Fin d → PExpr d'}
    (hs : ∀ j, (s j).NoKinkAtom μ u) :
    ∀ e : PExpr d, e.NoKinkAtom μ (fun ω j => (s j).eval (u ω)) → (e.subst s).NoKinkAtom μ u
  | var j, _ => hs j
  | comp _ args, h => fun i => noKinkAtom_subst hs (args i) (h i)
  | step κ, h => ⟨noKinkAtom_subst hs κ h.1, by simpa only [subst, eval_subst] using h.2⟩

end PExpr

/-- The moment variables of an expression in (moments, row) replaced by the constants m, as an expression of the row. -/
def frzRow {a : ℕ} (m : Fin a → ℝ) : Fin (a + a) → PExpr a :=
  Fin.addCases (fun b => cstE (m b)) (fun c => .var c)

/-- The moment variables replaced by the constants m, as an expression of (moments, row). -/
def frzVar {a : ℕ} (m : Fin a → ℝ) : Fin (a + a) → PExpr (a + a) :=
  Fin.addCases (fun b => cstE (m b)) (fun c => .var (Fin.natAdd a c))

lemma frzRow_eval {a : ℕ} (m u : Fin a → ℝ) : (fun j => (frzRow m j).eval u) = Fin.append m u := by
  funext j
  induction j using Fin.addCases with
  | left b => simp [frzRow, eval_cstE]
  | right c => simp only [frzRow, Fin.addCases_right, Fin.append_right, PExpr.eval]

lemma frzVar_eval {a : ℕ} (m m' u : Fin a → ℝ) : (fun j => (frzVar m j).eval (Fin.append m' u)) = Fin.append m u := by
  funext j
  induction j using Fin.addCases with
  | left b => simp [frzVar, eval_cstE]
  | right c => simp only [frzVar, Fin.addCases_right, Fin.append_right, PExpr.eval]

lemma wf_frzRow {a : ℕ} (m : Fin a → ℝ) (j : Fin (a + a)) : (frzRow m j).WF := by
  induction j using Fin.addCases with
  | left b => simpa [frzRow] using wf_cstE (d := a) (m b)
  | right c => simp only [frzRow, Fin.addCases_right, PExpr.WF]

lemma wf_frzVar {a : ℕ} (m : Fin a → ℝ) (j : Fin (a + a)) : (frzVar m j).WF := by
  induction j using Fin.addCases with
  | left b => simpa [frzVar] using wf_cstE (d := a + a) (m b)
  | right c => simp only [frzVar, Fin.addCases_right, PExpr.WF]

lemma noKink_frzRow {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) {a : ℕ} (u : Ω → Fin a → ℝ) (m : Fin a → ℝ)
    (j : Fin (a + a)) : (frzRow m j).NoKinkAtom μ u := by
  induction j using Fin.addCases with
  | left b => simpa [frzRow] using noKink_cstE μ u (m b)
  | right c => simp only [frzRow, Fin.addCases_right, PExpr.NoKinkAtom]

lemma noKink_frzVar {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) {a : ℕ} (u : Ω → Fin (a + a) → ℝ)
    (m : Fin a → ℝ) (j : Fin (a + a)) : (frzVar m j).NoKinkAtom μ u := by
  induction j using Fin.addCases with
  | left b => simpa [frzVar] using noKink_cstE μ u (m b)
  | right c => simp only [frzVar, Fin.addCases_right, PExpr.NoKinkAtom]

/-! ### The frozen program as a program with piecewise nonlinearities -/

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (eφ eψ : (a : ℕ) → PExpr (a + a)) (K : ℕ)

/-- The frozen nonlinearities as expressions: the moment variables replaced by the limit moments. -/
def eFrozen (a : ℕ) : PExpr (a + a) :=
  if a < K then (eφ a).subst (frzVar fun b : Fin a => momStar mat tr σ (pwFun eφ) (pwFun eψ) K b) else cstE 0

lemma pwFun_eFrozen : pwFun (eFrozen mat tr σ eφ eψ K) = phiFrozen mat tr σ (pwFun eφ) (pwFun eψ) K := by
  funext a m u
  unfold pwFun eFrozen phiFrozen
  split_ifs
  · rw [PExpr.eval_subst, frzVar_eval]
    rfl
  · rfl

variable {mat tr σ eφ eψ K}

lemma pwf_eFrozen (hφ : PWF eφ) : PWF (eFrozen mat tr σ eφ eψ K) := fun a => by
  unfold eFrozen
  split_ifs
  · exact PExpr.wf_subst (wf_frzVar _) _ (hφ a)
  · exact wf_cstE 0

/-- The stage-a limit point: the limit moments, then the limit row. -/
lemma limPt_eq {a : ℕ} (ξ : Fin a → ℝ) :
    limPt mat tr σ eφ eψ K a ξ = Fin.append (fun b : Fin a => momStar mat tr σ (pwFun eφ) (pwFun eψ) K b)
      (zG mat tr σ (pwFun eφ) a (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K a) ξ) := by
  unfold limPt
  congr 1
  funext b
  exact pg_star4_eq mat tr σ (pwFun eφ) (pwFun eψ) b.isLt

lemma limPt_eFrozen {a : ℕ} (ha : a ≤ K) :
    limPt mat tr σ (eFrozen mat tr σ eφ eψ K) eψ K a = limPt mat tr σ eφ eψ K a := by
  unfold limPt
  rw [pwFun_eFrozen, thetaStar_frozen mat tr σ (pwFun eφ) (pwFun eψ) a ha,
    zG_frozen mat tr σ (pwFun eφ) (pwFun eψ) ha _ fun b hb => pg_star4_eq mat tr σ (pwFun eφ) (pwFun eψ) hb]

/-- The frozen program has the kinks of the program, at the same limit points. -/
lemma kinksOK_eFrozen (hKO : KinksOK mat tr σ eφ eψ K) : KinksOK mat tr σ (eFrozen mat tr σ eφ eψ K) eψ K := by
  refine ⟨fun a ha => ?_, fun b hb => ?_⟩
  · rw [limPt_eFrozen ha.le]
    unfold eFrozen
    rw [if_pos ha]
    refine PExpr.noKinkAtom_subst (noKink_frzVar _ _ _) _ ?_
    have hpt : (fun ξ j => (frzVar (fun b : Fin a => momStar mat tr σ (pwFun eφ) (pwFun eψ) K b) j).eval
        (limPt mat tr σ eφ eψ K a ξ)) = limPt mat tr σ eφ eψ K a := by
      funext ξ
      rw [limPt_eq, frzVar_eval]
    rw [hpt]
    exact hKO.1 a ha
  · rw [limPt_eFrozen hb]
    exact hKO.2 b hb

variable (hφ : PWF eφ) (hψ : PWF eψ) (hKO : KinksOK mat tr σ eφ eψ K)
include hφ hψ hKO

/-- **The frozen program obeys the piecewise master theorem at every stage**, with no pivot hypothesis. -/
theorem frozen_lln_pw {k : ℕ} (hk : k ≤ K) (f : PExpr k) (hf : f.WF)
    (hfk : f.NoKinkAtom (stdPi k) (zG mat tr σ (pwFun eφ) k (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k))) :
    CvP (fun n => matsLaw M n) (fun n Ws => (∑ i, f.eval (gvarsT mat tr
        (xM σ (phiFrozen mat tr σ (pwFun eφ) (pwFun eψ) K) (pwFun eψ)) n k Ws i)) / n)
      (∫ ξ, f.eval (zG mat tr σ (pwFun eφ) k (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k) ξ) ∂(stdPi k)) := by
  have hMF : DegMomentFree mat tr σ (pwFun (eFrozen mat tr σ eφ eψ K)) (pwFun eψ) K := by
    refine degMomentFree_of_momentFree mat tr σ _ _ ?_ K
    rw [pwFun_eFrozen]
    exact momentFree_phiFrozen mat tr σ (pwFun eφ) (pwFun eψ) K
  have hRS := rankStableG_pw (pwf_eFrozen hφ) hψ (kinksOK_eFrozen hKO) hMF
  have hZ : zG mat tr σ (pwFun (eFrozen mat tr σ eφ eψ K)) k
      (thetaStarG mat tr σ (pwFun (eFrozen mat tr σ eφ eψ K)) (pwFun eψ) K k)
      = zG mat tr σ (pwFun eφ) k (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k) := by
    rw [pwFun_eFrozen, thetaStar_frozen mat tr σ (pwFun eφ) (pwFun eψ) k hk,
      zG_frozen mat tr σ (pwFun eφ) (pwFun eψ) hk _ fun b hb => pg_star4_eq mat tr σ (pwFun eφ) (pwFun eψ) hb]
  have h := netsorPW_master_stage mat tr σ (pwf_eFrozen hφ) hψ hk (pivotsOK_of_rankStable mat tr σ hRS k)
    (kinksOK_eFrozen hKO) f hf (by rw [hZ]; exact hfk)
  rw [hZ, pwFun_eFrozen] at h
  exact h

/-- **Pseudo-Lipschitz functions of an expression at the limit moments, along the frozen arrays**: their averages
    converge when the expression's kinks have no atom at the stage-k limit point. -/
theorem lln_frozen_expr {k : ℕ} (hk : k ≤ K) (e : PExpr (k + k)) (he : e.WF)
    (hek : e.NoKinkAtom (stdPi k) (limPt mat tr σ eφ eψ K k)) {f : ℝ → ℝ} (hf : Plx fun v : Fin 1 → ℝ => f (v 0)) :
    CvP (fun n => matsLaw M n) (fun n Ws => (∑ i, f (e.eval (Fin.append
        (fun b : Fin k => momStar mat tr σ (pwFun eφ) (pwFun eψ) K b)
        (gvarsT mat tr (xM σ (phiFrozen mat tr σ (pwFun eφ) (pwFun eψ) K) (pwFun eψ)) n k Ws i)))) / n)
      (∫ ξ, f (e.eval (limPt mat tr σ eφ eψ K k ξ)) ∂(stdPi k)) := by
  set m : Fin k → ℝ := fun b => momStar mat tr σ (pwFun eφ) (pwFun eψ) K b
  obtain ⟨L, p, hp⟩ := hf.pl
  set F : PExpr k := .comp (fun v : Fin 1 → ℝ => f (v 0)) ![e.subst (frzRow m)]
  have hFe : ∀ u, F.eval u = f (e.eval (Fin.append m u)) := fun u => by
    simp only [F, PExpr.eval, Matrix.cons_val_fin_one, PExpr.eval_subst, frzRow_eval]
  have hFw : F.WF := ⟨⟨L, p, hp⟩, fun i => by
    fin_cases i
    exact PExpr.wf_subst (wf_frzRow m) e he⟩
  have hpt : (fun ξ j => (frzRow m j).eval (zG mat tr σ (pwFun eφ) k
      (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k) ξ)) = limPt mat tr σ eφ eψ K k := by
    funext ξ
    rw [limPt_eq, frzRow_eval]
  have hFk : F.NoKinkAtom (stdPi k) (zG mat tr σ (pwFun eφ) k (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k)) :=
    fun i => by
      fin_cases i
      exact PExpr.noKinkAtom_subst (noKink_frzRow _ _ m) e (by rw [hpt]; exact hek)
  have h := frozen_lln_pw hφ hψ hKO hk F hFw hFk
  simp only [hFe] at h
  refine CvP.congr_lim ?_ h
  congr 1
  funext ξ
  rw [limPt_eq]

/-- **Regular frozen values**: an expression at the limit moments, along the frozen arrays, has mean squares bounded
    in probability and empirically uniformly integrable values, when its kinks have no atom at the limit point. -/
theorem regAlong_frozen {k : ℕ} (hk : k ≤ K) (e : PExpr (k + k)) (he : e.WF)
    (hek : e.NoKinkAtom (stdPi k) (limPt mat tr σ eφ eψ K k)) :
    RegAlong (fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ (pwFun eφ) (pwFun eψ) K) (pwFun eψ)) n k Ws)
      (fun u => e.eval (Fin.append (fun b : Fin k => momStar mat tr σ (pwFun eφ) (pwFun eψ) K b) u)) := by
  have hpb : PB fun ξ => e.eval (limPt mat tr σ eφ eψ K k ξ) := by
    have h := PB.eval (u := fun j ξ => limPt mat tr σ eφ eψ K k ξ j) (fun j => ?_) e he
    · exact h
    · induction j using Fin.addCases with
      | left b =>
          simp only [limPt, Fin.append_left]
          exact PB.const _
      | right c =>
          simp only [limPt, Fin.append_right]
          exact pb_stG mat tr σ hφ k _ c 0
  refine regAlong_of_lln (Z := zG mat tr σ (pwFun eφ) k (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k))
    ?_ fun f hf => ?_
  · have h := PB.integrable_mul hpb hpb
    refine (h.congr (Eventually.of_forall fun ξ => ?_))
    simp only [sq, limPt_eq]
  · refine CvP.congr_lim ?_ (lln_frozen_expr hφ hψ hKO hk e he hek hf)
    congr 1
    funext ξ
    rw [limPt_eq]

omit hφ hψ hKO in
/-- **The unit step of a stable function is stable** when its frozen values have no atom at the kink: then the tent
    averages of the frozen values, which converge, are small for a small tent. -/
lemma stabAlong_heav {a k j : ℕ} {G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ} {Z : (Fin j → ℝ) → Fin k → ℝ}
    {κ : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} {m0 : Fin a → ℝ} (s : StabAlong G κ m0)
    (hmeas : Measurable fun ξ => κ m0 (Z ξ)) (h0 : stdPi j {ξ | κ m0 (Z ξ) = 0} = 0)
    (hT : ∀ δ : ℝ, 0 < δ → CvP (fun n => matsLaw M n) (fun n Ws => (∑ i, tent δ (κ m0 (G n Ws i))) / n)
      (∫ ξ, tent δ (κ m0 (Z ξ)) ∂(stdPi j))) :
    StabAlong G (fun m u => heav (κ m u)) m0 := fun G' m hd hm ε hε => by
  obtain ⟨δ, hδ, hint⟩ := exists_tent_small (μ := stdPi j) hmeas h0 (ε := ε / 4) (by positivity)
  have hA := hT δ hδ (ε / 4) (by positivity)
  have hB := s G' m hd hm (ε * δ ^ 2 / 2) (by positivity)
  refine Stab.tendsto_measure_zero_of_subset (fun n Ws hW => ?_) hA hB
  by_contra hcon
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hcon hW
  obtain ⟨h1, h2⟩ := hcon
  have hk := ms_heav_le (n := n) hδ (fun i => κ (m n Ws) (G' n Ws i)) (fun i => κ m0 (G n Ws i))
  have h3 : (∑ i, tent δ (κ m0 (G n Ws i))) / n < ε / 4 + ε / 4 := by
    have := (abs_lt.1 h1).2
    linarith
  have h4 : Stab.ms (fun i => κ (m n Ws) (G' n Ws i) - κ m0 (G n Ws i)) / δ ^ 2 < ε / 2 := by
    rw [div_lt_iff₀ (by positivity)]
    linarith
  linarith

omit hψ hKO in
lemma measurable_eval_limPt {k : ℕ} (e : PExpr (k + k)) (he : e.WF) :
    Measurable fun ξ => e.eval (limPt mat tr σ eφ eψ K k ξ) :=
  (PExpr.measurable_eval e he).comp ((continuous_append_right _).measurable.comp
    (measurable_pi_iff.2 fun c => measurable_stG mat tr σ (pwFun eφ) (measurable_pwFun hφ) k _ c 0))

/-- **The unit step of an expression is stable along the frozen arrays** when the function κ it evaluates is, and
    the expression has no atom (itself and at its kinks) at the stage-k limit point. -/
theorem stabAlong_heav_expr {k : ℕ} (hk : k ≤ K) (e : PExpr (k + k)) (he : e.WF)
    (hek : e.NoKinkAtom (stdPi k) (limPt mat tr σ eφ eψ K k))
    (h0 : stdPi k {ξ | e.eval (limPt mat tr σ eφ eψ K k ξ) = 0} = 0)
    {κ : (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (hκ : ∀ m u, κ m u = e.eval (Fin.append m u))
    (s : StabAlong (fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ (pwFun eφ) (pwFun eψ) K) (pwFun eψ)) n k Ws)
      κ (fun b : Fin k => momStar mat tr σ (pwFun eφ) (pwFun eψ) K b)) :
    StabAlong (fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ (pwFun eφ) (pwFun eψ) K) (pwFun eψ)) n k Ws)
      (fun m u => heav (κ m u)) (fun b : Fin k => momStar mat tr σ (pwFun eφ) (pwFun eψ) K b) := by
  have hpt : ∀ ξ, κ (fun b : Fin k => momStar mat tr σ (pwFun eφ) (pwFun eψ) K b)
      (zG mat tr σ (pwFun eφ) k (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k) ξ)
      = e.eval (limPt mat tr σ eφ eψ K k ξ) := fun ξ => by rw [hκ, limPt_eq]
  refine stabAlong_heav (Z := zG mat tr σ (pwFun eφ) k (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k)) s ?_ ?_
    fun δ hδ => ?_
  · simpa only [hpt] using measurable_eval_limPt hφ e he
  · simpa only [hpt] using h0
  · have h := lln_frozen_expr hφ hψ hKO hk e he hek (f := tent δ) ((plx_coord 0).comp (lip_tent hδ))
    simp only [← hκ, ← hpt] at h
    exact h

/-- **The executed program stays close to its frozen program** (piecewise nonlinearities): when the inputs are
    stable and the moments have stable averages along the frozen arrays, every G-var column is close in mean square
    and every moment converges. -/
theorem frozen_close_pw
    (hφS : ∀ k < K, StabAlong (fun n Ws => gvarsT mat tr
        (xM σ (phiFrozen mat tr σ (pwFun eφ) (pwFun eψ) K) (pwFun eψ)) n k Ws) (pwFun eφ k)
      (fun c : Fin k => momStar mat tr σ (pwFun eφ) (pwFun eψ) K c))
    (hψS : ∀ b ≤ K, AvgStabAlong (fun n Ws => gvarsT mat tr
        (xM σ (phiFrozen mat tr σ (pwFun eφ) (pwFun eψ) K) (pwFun eψ)) n b Ws) (pwFun eψ b)
      (fun c : Fin b => momStar mat tr σ (pwFun eφ) (pwFun eψ) K c)) :
    (∀ c : Fin K, Stab.MsToZero (fun n Ws i =>
      gvarsT mat tr (xM σ (phiFrozen mat tr σ (pwFun eφ) (pwFun eψ) K) (pwFun eψ)) n K Ws i c
        - gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n K Ws i c)) ∧
    ∀ b ≤ K, CvP (fun n => matsLaw M n) (fun n Ws => momF (pwFun eψ) (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n K Ws) b)
      (momStar mat tr σ (pwFun eφ) (pwFun eψ) K b) := by
  have hψL : ∀ b ≤ K, CvP (fun n => matsLaw M n) (fun n Ws => (∑ i, pwFun eψ b
      (fun c : Fin b => momStar mat tr σ (pwFun eφ) (pwFun eψ) K c)
      (gvarsT mat tr (xM σ (phiFrozen mat tr σ (pwFun eφ) (pwFun eψ) K) (pwFun eψ)) n b Ws i)) / n)
      (momStar mat tr σ (pwFun eφ) (pwFun eψ) K b) := fun b hb => by
    have h := lln_frozen_expr hφ hψ hKO hb (eψ b) (hψ b) (hKO.2 b hb) (f := fun x => x) (plx_coord 0)
    refine CvP.congr (fun n Ws => rfl) (CvP.congr_lim ?_ h)
    unfold momStar limPt pwFun
    rfl
  exact frozen_close mat tr σ (φ := pwFun eφ) (ψ := pwFun eψ) (K := K) (Stab.opNormBound_holds M) hψL hφS hψS

/-- **Master theorem for NETSOR⊤+ programs with piecewise nonlinearities that read the moments, no pivot
    hypothesis**: when the inputs are stable and the moments have stable averages along the frozen arrays, every
    degree-1 test function of the executed G-vars and every moment converge in probability. -/
theorem netsorPW_master_frozen
    (hφS : ∀ k < K, StabAlong (fun n Ws => gvarsT mat tr
        (xM σ (phiFrozen mat tr σ (pwFun eφ) (pwFun eψ) K) (pwFun eψ)) n k Ws) (pwFun eφ k)
      (fun c : Fin k => momStar mat tr σ (pwFun eφ) (pwFun eψ) K c))
    (hψS : ∀ b ≤ K, AvgStabAlong (fun n Ws => gvarsT mat tr
        (xM σ (phiFrozen mat tr σ (pwFun eφ) (pwFun eψ) K) (pwFun eψ)) n b Ws) (pwFun eψ b)
      (fun c : Fin b => momStar mat tr σ (pwFun eφ) (pwFun eψ) K c)) :
    (∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n K Ws i)) / n
          - ∫ ξ, f (zG mat tr σ (pwFun eφ) K (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K K) ξ) ∂(stdPi K)|})
        atTop (𝓝 0)) ∧
    (∀ b ≤ K, ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF (pwFun eψ) (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n K Ws) b
          - momStar mat tr σ (pwFun eφ) (pwFun eψ) K b|}) atTop (𝓝 0)) := by
  obtain ⟨hcl, hmom⟩ := frozen_close_pw hφ hψ hKO hφS hψS
  refine ⟨fun f L hf ε hε => ?_, fun b hb ε hε => hmom b hb ε hε⟩
  have hpl : ∀ (g : (Fin K → ℝ) → ℝ) (Lg : ℝ) (pg : ℕ), PseudoLipschitz g Lg pg →
      CvP (fun n => matsLaw M n) (fun n Ws => (∑ i, g (gvarsT mat tr
        (xM σ (phiFrozen mat tr σ (pwFun eφ) (pwFun eψ) K) (pwFun eψ)) n K Ws i)) / n)
      (∫ ξ, g (zG mat tr σ (pwFun eφ) K (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K K) ξ) ∂(stdPi K)) :=
    fun g Lg pg hg => frozen_lln_pw hφ hψ hKO le_rfl (.comp g PExpr.var) ⟨⟨Lg, pg, hg⟩, fun _ => trivial⟩
      fun _ => trivial
  exact Stab.avg_limit_transfer
    (fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ (pwFun eφ) (pwFun eψ) K) (pwFun eψ)) n K Ws)
    (fun n Ws => gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n K Ws) hcl _
    (hpl (fun u => ‖u‖ ^ 2) 1 1 Stab.pseudoLipschitz_normSq) hf _ (hpl f L 1 hf) ε hε

/-- **Averages of an expression of the moments and the row**: if F(m; u), evaluated by the expression e, has stable
    averages along the frozen arrays, (1/n) Σ_i F(m; g_i) → E F(m*; Z) in probability, m the empirical moments. -/
theorem netsorPW_avg_frozen
    (hφS : ∀ k < K, StabAlong (fun n Ws => gvarsT mat tr
        (xM σ (phiFrozen mat tr σ (pwFun eφ) (pwFun eψ) K) (pwFun eψ)) n k Ws) (pwFun eφ k)
      (fun c : Fin k => momStar mat tr σ (pwFun eφ) (pwFun eψ) K c))
    (hψS : ∀ b ≤ K, AvgStabAlong (fun n Ws => gvarsT mat tr
        (xM σ (phiFrozen mat tr σ (pwFun eφ) (pwFun eψ) K) (pwFun eψ)) n b Ws) (pwFun eψ b)
      (fun c : Fin b => momStar mat tr σ (pwFun eφ) (pwFun eψ) K c))
    {F : (Fin K → ℝ) → (Fin K → ℝ) → ℝ}
    (hF : AvgStabAlong (fun n Ws => gvarsT mat tr
        (xM σ (phiFrozen mat tr σ (pwFun eφ) (pwFun eψ) K) (pwFun eψ)) n K Ws) F
      (fun c : Fin K => momStar mat tr σ (pwFun eφ) (pwFun eψ) K c))
    (e : PExpr (K + K)) (he : e.WF) (hek : e.NoKinkAtom (stdPi K) (limPt mat tr σ eφ eψ K K))
    (hFe : ∀ m u, F m u = e.eval (Fin.append m u)) :
    CvP (fun n => matsLaw M n) (fun n Ws => (∑ i, F
        (fun c : Fin K => momF (pwFun eψ) (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n K Ws) c)
        (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n K Ws i)) / n)
      (∫ ξ, e.eval (limPt mat tr σ eφ eψ K K ξ) ∂(stdPi K)) := by
  obtain ⟨hcl, hmom⟩ := frozen_close_pw hφ hψ hKO hφS hψS
  have hA := hF (fun n Ws => gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n K Ws)
    (fun n Ws (c : Fin K) => momF (pwFun eψ) (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n K Ws) c) hcl
    fun c => hmom c c.isLt.le
  have hL := lln_frozen_expr hφ hψ hKO le_rfl e he hek (f := fun x => x) (plx_coord 0)
  simp only [← hFe] at hL
  exact CvP.congr_lim (zero_add _) (CvP.congr (fun n Ws => sub_add_cancel _ _) (hA.add hL))

end TensorEngine.Programs.GenX.NonSmooth
