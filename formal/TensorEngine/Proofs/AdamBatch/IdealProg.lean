/- The ideal program of a pair (Fs, Gs) at width n, frozen: its inputs read the limit moments m* (`mStar`) in place of
   its own (`GenX.phiFrozen`), so it is moment-free and obeys the master theorem with no rank hypothesis
   (`GenX.good_frozen_of_jointPL`), with the limit rows of the moment program (`uStar`, `zStar`). Its rows and events
   (`idA`, `idZ`), its inputs in terms of the row functions (`xin_ideal`), and the law of large numbers for vectors of
   ideal row quantities (`ideal_rows_lln`): averages of pseudo-Lipschitz test functions of the rows converge in
   probability to their expectation under the limit rows. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import TensorEngine.Proofs.AdamBatch.Consistent
import TensorEngine.Proofs.Programs.Adam.IdealProg
import TensorEngine.Proofs.Programs.Degenerate.Frozen
import TensorEngine.Proofs.Programs.General.X.MCalc

open MeasureTheory Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX Limits Stab InProb

variable {d : ℕ}

section Prog

variable (c : Cfg d) (T : ℕ) (Fs Gs : OuterFns c.B) {n : ℕ} (Ws : Idx (K c.B d T + 1) n → ℝ)

/-- The frozen inputs: the moments replaced by their limits m*. -/
abbrev idPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ :=
  GenX.phiFrozen (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K c.B d T)

/-- The ideal program's input map. -/
abbrev idX : InMap := xM (fun _ => 1) (idPhi c T Fs Gs) (idealPsi c Fs Gs)

/-- Its G-vars, rows and events (the events read m*). -/
abbrev idG : Fin n → Fin (K c.B d T) → ℝ := GenX.gvarsT (aMat c.B d T) (aTr d) (idX c T Fs Gs) n (K c.B d T) Ws
abbrev idA (i : Fin n) : ℕ → ℝ := eg (idG c T Fs Gs Ws i)
abbrev idZ (i : Fin n) : ℕ → ℝ := idealZ c Fs Gs (idA c T Fs Gs Ws i) (mStar c T Fs Gs)

/-- The frozen moments are the stored limit moments. -/
lemma eg_momStar {k b : ℕ} (hk : k ≤ K c.B d T) (hb : b < k) :
    eg (fun b' : Fin k => GenX.momStar (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs)
      (K c.B d T) b') b = mStar c T Fs Gs b := by
  rw [AdamMlp.eg_fin _ hb]
  exact (GenX.pg_star4_eq _ _ _ _ _ (lt_of_lt_of_le hb hk)).symm

lemma xin_ideal {k : ℕ} (hk : k < K c.B d T) (j : Fin n) :
    GenX.xin (idX c T Fs Gs) (GenX.gvarsT (aMat c.B d T) (aTr d) (idX c T Fs Gs) n k Ws) k j
      = phiRow c k (idA c T Fs Gs Ws j) (idZ c T Fs Gs Ws j) := by
  rw [xin_xM_gvarsT (aMat c.B d T) (aTr d) Ws _ _ _ hk.le j, one_mul]
  unfold idPhi GenX.phiFrozen
  rw [if_pos hk]
  unfold idealPhi
  have hu : ∀ b < k, eg (fun c' => idG c T Fs Gs Ws j (Fin.castLE hk.le c')) b = idA c T Fs Gs Ws j b :=
    fun b hb => AdamMlp.eg_castLE' hk.le _ hb
  have hm := fun b (hb : b < k) => eg_momStar c T Fs Gs hk.le hb
  refine phiRow_congr k _ _ _ _ hu fun e he => ?_
  exact idealZ_congr Fs Gs _ _ _ _ e (fun b hb => hu b (by omega)) (fun b hb => hm b (by omega))

lemma idA_col {k : ℕ} (hk : k < K c.B d T) (i : Fin n) :
    idA c T Fs Gs Ws i k = (if aTr d k then Ops.linearT (1 / Real.sqrt n) (blk Ws (aMat c.B d T k))
        (fun j => phiRow c k (idA c T Fs Gs Ws j) (idZ c T Fs Gs Ws j))
      else Ops.linear (1 / Real.sqrt n) (blk Ws (aMat c.B d T k))
        (fun j => phiRow c k (idA c T Fs Gs Ws j) (idZ c T Fs Gs Ws j))) i := by
  show eg (idG c T Fs Gs Ws i) k = _
  simp only [eg, dif_pos hk]
  show GenX.gvarsT (aMat c.B d T) (aTr d) (idX c T Fs Gs) n (K c.B d T) Ws i ⟨k, hk⟩ = _
  rw [gvarsT_col (aMat c.B d T) (aTr d) (idX c T Fs Gs) Ws hk i]
  have hx : GenX.xin (idX c T Fs Gs) (GenX.gvarsT (aMat c.B d T) (aTr d) (idX c T Fs Gs) n k Ws) k
      = fun j => phiRow c k (idA c T Fs Gs Ws j) (idZ c T Fs Gs Ws j) := funext (xin_ideal c T Fs Gs Ws hk)
  rw [hx]

end Prog

/-! ### The limit outputs -/

section Out

variable {c : Cfg d} {T : ℕ} {Fs Gs : OuterFns c.B}

/-- The stored limit moment of the output instruction is the stated limit output E[v*_t act(h2*_(t,b))] (stage
    invariance of the limit parameters and of the row map, and the marginal of N(0, I_K) on the first coordinates). -/
lemma mStar_oI (hc : Reg c) (hF : OuterPL Fs) (hG : OuterPL Gs) {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) :
    mStar c T Fs Gs (oI c.B d t b) = ∫ ξ, vv c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t
      * c.act (h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t b) ∂(stdPi (K c.B d T)) := by
  have hφ := jointPL_idealPhi hc hF hG
  have hψ := jointPL_idealPsi hc hF hG
  obtain ⟨k, hk⟩ : ∃ k, k = oI c.B d t b := ⟨_, rfl⟩
  have hkK : k < K c.B d T := hk ▸ oI_lt_K ht hb
  set θk := GenX.thetaStarG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K c.B d T) k
  set G : (Fin k → ℝ) → ℝ := fun ζ => idealPsi c Fs Gs k (fun i => GenX.pg θk 4 i i)
    (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) k θk ζ) with hGdef
  have hL : mStar c T Fs Gs (oI c.B d t b) = ∫ ζ, G ζ ∂(stdPi k) := by
    rw [← hk]
    unfold mStar thStar
    exact GenX.momStar_eq (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) hkK
  have hcont : Continuous G := by
    obtain ⟨L, p, hpl⟩ := hψ k
    have hz := GenX.continuous_zGM (aMat c.B d T) (aTr d) (fun _ => 1) hφ θk
    have happ : Continuous fun ζ : Fin k → ℝ =>
        (Fin.append (fun i => GenX.pg θk 4 i i) (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) k θk ζ)
          : Fin (k + k) → ℝ) := by
      refine continuous_pi fun i => ?_
      refine Fin.addCases (fun a => ?_) (fun a => ?_) i
      · simp only [Fin.append_left]
        exact continuous_const
      · simp only [Fin.append_right]
        exact (continuous_apply a).comp hz
    have e : G = (fun v : Fin (k + k) → ℝ => idealPsi c Fs Gs k (fun a => v (Fin.castAdd k a))
        (fun a => v (Fin.natAdd k a))) ∘ fun ζ => (Fin.append (fun i => GenX.pg θk 4 i i)
          (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) k θk ζ) : Fin (k + k) → ℝ) :=
      funext fun ζ => GenX.jointPL_apply (f := idealPsi c Fs Gs) k _ _
    rw [e]
    exact hpl.continuous.comp happ
  have hu : ∀ ξ : Fin (K c.B d T) → ℝ, ∀ i < k, uStar c T Fs Gs ξ i
      = eg (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) k θk
        (fun j => ξ (Fin.castLE hkK.le j))) i := by
    intro ξ i hi
    unfold uStar
    rw [← AdamMlp.eg_castLE' hkK.le _ hi]
    congr 1
    funext j
    exact GenX.zG_stage (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) hkK.le ξ j
  have hm : ∀ i < k, mStar c T Fs Gs i = eg (fun j : Fin k => GenX.pg θk 4 j j) i := by
    intro i hi
    rw [AdamMlp.eg_fin (fun j => GenX.pg θk 4 j j) hi]
    unfold mStar thStar
    exact GenX.pg_thetaStarGM_stage (aMat c.B d T) (aTr d) _ _ _ hkK.le 4 hi hi
  have hpt : ∀ ξ : Fin (K c.B d T) → ℝ, vv c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t
      * c.act (h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t b) = G (fun j => ξ (Fin.castLE hkK.le j)) := by
    intro ξ
    rw [← psiRow_oI c hb t, ← hk]
    refine psiRow_congr k _ _ _ _ (hu ξ) fun e he => ?_
    unfold zStar
    exact idealZ_congr Fs Gs _ _ _ _ e (fun b' hb' => hu ξ b' (by omega)) (fun b' hb' => hm b' (by omega))
  rw [hL, integral_congr_ae (Filter.Eventually.of_forall hpt), integral_stdPi_castLE hkK.le hcont]

end Out

/-! ### The LLN for ideal rows -/

section LLN

/-- q is pseudo-Lipschitz in v whenever the row and the events are. -/
def GenPL (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : Prop :=
  ∀ (m : ℕ) (U Zs : (Fin m → ℝ) → ℕ → ℝ), (∀ b, Plx fun v => U v b) → (∀ e, Plx fun v => Zs v e) →
    Plx fun v => q (U v) (Zs v)

variable {c : Cfg d} (hc : Reg c) (T : ℕ) {Fs Gs : OuterFns c.B} (hF : OuterPL Fs) (hG : OuterPL Gs)
include hc hF hG

/-- **LLN for vectors of ideal row quantities**: for row functionals q_e that are pseudo-Lipschitz through the
    events and pseudo-Lipschitz f, (1/n) Σ_i f(q(row i)) → E f(q(limit row)). No rank hypothesis: the frozen
    program is moment-free. -/
theorem ideal_rows_lln {D : ℕ} (q : Fin D → (ℕ → ℝ) → (ℕ → ℝ) → ℝ) (hq : ∀ e, GenPL (q e))
    (f : (Fin D → ℝ) → ℝ) {Lf : ℝ} {pf : ℕ} (hf : PseudoLipschitz f Lf pf) :
    ToConst (M := K c.B d T + 1) (fun n Ws => (∑ i, f (fun e => q e (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i))) / n)
      (∫ ξ, f (fun e => q e (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)) ∂(stdPi (K c.B d T))) := by
  have hU : ∀ b, Plx fun v : Fin (K c.B d T) → ℝ => eg v b := fun b => by
    by_cases hb : b < K c.B d T
    · simp only [eg, dif_pos hb]
      exact plx_coord _
    · simp only [eg, dif_neg hb]
      exact plx_const 0
  have hH : Plx fun v : Fin (K c.B d T) → ℝ => f fun e => q e (eg v) (idealZ c Fs Gs (eg v) (mStar c T Fs Gs)) :=
    AdamMlp.Plx.comp_vec hf fun e => hq e _ _ _ hU (plx_idealZ hc hF hG hU fun _ => plx_const _)
  obtain ⟨L, p, hpl⟩ := hH.pl
  have h := (GenX.good_frozen_of_jointPL (aMat c.B d T) (aTr d) (fun _ => 1) (jointPL_idealPsi hc hF hG)
    (GenX.jointPL_phiFrozen_of _ _ _ (jointPL_idealPhi hc hF hG)) le_rfl).2 _ L p hpl
  unfold zStar uStar
  exact h

end LLN

end TensorEngine.Programs.AdamBatch
