/- PL statistics of the executed Adam run. The same constant governs an empirical
   average and the expectation at any single coordinate. In particular this gives the
   mixed second moment needed for the two readings of Gen.mul.backward, not GIA. -/
import TensorEngine.Proofs.AdamNet.ProductMoments
import TensorEngine.Proofs.AdamNet.ProductRows
import TensorEngine.Proofs.AdamNet.Piv
import TensorEngine.Ops.Elementwise

open MeasureTheory Filter Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX ProgramsModes
open TensorEngine.Programs.Outer (matM trM sigM ordM ket rowModel)

variable {M : ℕ}

/-- The expectation at one entry is not the empirical average. Both have limit c. -/
structure RowStats (F : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ) (c : ℝ) : Prop where
  integrable : ∀ n i, Integrable (fun W => F n W i) (matsLaw M n)
  entry : ∀ ε > 0, ∀ᶠ n in atTop, ∀ i, |(∫ W, F n W i ∂matsLaw M n) - c| < ε
  empirical : InProb.ToConst (fun n W => (∑ i, F n W i) / n) c
  powers : ∀ q : ℕ, 1 ≤ q → MeanPower (matsLaw M) (fun n W => (∑ i, F n W i) / n) c q

namespace Net

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat] (net : Net Tag Mat Vec)

/-- A row of the executed run, initialized from the program arrays. -/
def trained (T t : ℕ) (e : RE Tag Vec) {n : ℕ} (W : Idx (net.nMat T) n → ℝ) : Fin n → ℝ :=
  net.reW (net.exRun T W t).W (net.exRun T W t).w e

/-- Its limit as a function of the innovations of the interleaved program. -/
def productRow (T t : ℕ) (e : RE Tag Vec) (ξ : Fin (2 * net.K T) → ℝ) : ℝ :=
  net.decode T t e (ket (matM (net.pMat T)) (trM net.pTr) (sigM fun _ => 1) ordM net.productKern
    (2 * net.K T) (2 * net.K T) ξ)

variable {net} {T t : ℕ} (hp : net.Poly) (hwf : net.WF)
include hp hwf

/-- Every PL degree, for any finite selection of steps and rows (including products).
    No rank, independence between rows, or empirical moment assumption. -/
theorem poly_avg_limit {D : ℕ} (sel : Fin D → RE Tag Vec × ℕ)
    (hs : ∀ d, (sel d).1.Poly ∧ (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f L p) :
    RowStats (M := net.nMat T)
      (fun _ W i => f fun d => net.trained T (sel d).2 (sel d).1 W i)
      (∫ ξ, f (fun d => net.productRow T (sel d).2 (sel d).1 ξ) ∂stdPi (2 * net.K T)) := by
  let R := rowModel (matM (net.pMat T)) (trM net.pTr) (sigM fun _ => 1) ordM net.productKern (2 * net.K T)
  let F := fun x => f fun d => net.decode T (sel d).2 (sel d).1 x
  have hF : F ∈ plTests _ := StableDeg.pl_comp_Z
    (Z := fun x d => net.decode T (sel d).2 (sel d).1 x) (fun d => (hp.decode T _ (hs d).1).pl) hf
  have h : R.MeanModes.{0} := Programs.Outer.mean_modes hp.kernPL _ _ _ _
  have he (n : ℕ) (W : Idx (net.nMat T) n → ℝ) (i : Fin n) :
      f (fun d => net.trained T (sel d).2 (sel d).1 W i) = F (R.row n W i) := by
    refine congrArg f (funext fun d => ?_)
    exact (decode_exec T W hwf (hs d).2 _ i).symm
  simp_rw [he]
  obtain ⟨L', p', hF'⟩ := hF
  exact ⟨fun n i => ((h.mean F ⟨L', p', hF'⟩).1 n i).1, (h.mean F ⟨L', p', hF'⟩).2,
    (Programs.Outer.master_xO hp.kernPL (2 * net.K T)).2.2.2 F L' p' hF',
    h.averages F ⟨L', p', hF'⟩⟩

omit hwf in
lemma Poly.productRow (T t : ℕ) {e : RE Tag Vec} (he : e.Poly) : Plx (net.productRow T t e) := by
  have hg := (Programs.Outer.master_xO (mat := matM (net.pMat T)) (tr := trM net.pTr)
    (σ := sigM fun _ => 1) hp.kernPL (2 * net.K T)).2.2
  obtain ⟨_, _, hd⟩ := (hp.decode T t he).pl
  obtain ⟨_, _, h⟩ := StableDeg.pl_comp_Z hg.1 hd
  exact LocPL.of_pl h

/-- The expected energy of a product VJP entry, and the empirical energy, converge
    to the same finite mixed moment. Strict positivity is exactly joint support. -/
theorem mul_backward_limit (ht : t ≤ T) {dy gate : RE Tag Vec} (hd : dy.Poly) (hb : gate.Poly) :
    let V := fun ξ => Ops.mulElem (net.productRow T t dy ξ) (net.productRow T t gate ξ)
    let c := ∫ ξ, V ξ ^ 2 ∂stdPi (2 * net.K T)
    Integrable (fun ξ => V ξ ^ 2) (stdPi (2 * net.K T)) ∧
    RowStats (M := net.nMat T)
      (fun _ W i => Ops.mulElem (net.trained T t dy W i) (net.trained T t gate W i) ^ 2) c ∧
    (0 < c ↔ ∃ ξ, net.productRow T t dy ξ ≠ 0 ∧ net.productRow T t gate ξ ≠ 0) := by
  intro V c
  have hv : Plx V := (hp.productRow T t hd).mul (hp.productRow T t hb)
  obtain ⟨L, p, hl⟩ := hv.pl
  refine ⟨by simpa only [sq] using integrable_sq_of_pl hl, ?_, ?_⟩
  · have hs := poly_avg_limit hp hwf (T := T) (D := 1) (fun _ => (dy.prod gate, t))
      (fun _ => ⟨hd.prod hb, ht⟩) (f := fun x => x 0 ^ 2) (Programs.pseudoLipschitz_coord _).sq
    simpa only [trained, reW, ev, productRow, decode, reR, RE.eval_prod, Ops.mulElem, V, c] using hs
  · constructor
    · contrapose!
      intro h
      have hz : V = fun _ => 0 := by
        funext ξ
        exact mul_eq_zero.mpr (or_iff_not_imp_left.mpr (h ξ))
      simp [c, hz]
    · rintro ⟨ξ, hdξ, hbξ⟩
      exact integral_plx_pos (LocPL.of_pl hl.sq) (fun _ => sq_nonneg _) (ξ₀ := ξ)
        (pow_ne_zero _ (mul_ne_zero hdξ hbξ))

end Net

end TensorEngine.Programs.AdamNet
