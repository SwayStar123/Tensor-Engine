/- Apply the all-degree master theorem to the scheduled, decayed run,
   and transport the generated product readings to stored coordinates. -/
import TensorEngine.Proofs.AdamNet.GaugePoly
import TensorEngine.Proofs.AdamNet.GaugeTransport
import TensorEngine.Proofs.AdamNet.ProductLimit
import TensorEngine.Proofs.RuleCheck.Exp
import TensorEngine.Rules.Backward

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Net

open GenX ProgramsModes
open TensorEngine.Programs.Outer (matM trM sigM ordM ket rowModel)

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat]
  (net : Net Tag Mat Vec) (s : Schedule Mat Vec)

def limitW (T t : ℕ) (e : RE Tag Vec) (ξ : Fin (2 * net.K T) → ℝ) :=
  net.decodeW s T t e (ket (matM (net.pMat T)) (trM net.pTr) (sigM fun _ => 1) ordM
    (net.kernelW s) (2 * net.K T) (2 * net.K T) ξ)

variable {net} {T t : ℕ} (hp : net.Poly) (hwf : net.WF)

include hp

lemma Poly.limitW (T t : ℕ) {e : RE Tag Vec} (he : e.Poly) : Plx (net.limitW s T t e) := by
  have hg := (Programs.Outer.master_xO (mat := matM (net.pMat T)) (tr := trM net.pTr)
    (σ := sigM fun _ => 1) (hp.kernelW s) (2 * net.K T)).2.2
  obtain ⟨_, _, hd⟩ := (hp.decodeW s T t he).pl
  obtain ⟨_, _, h⟩ := StableDeg.pl_comp_Z hg.1 hd
  exact LocPL.of_pl h

include hwf

/-- All PL degrees on any finite selection from the executed AdamW trajectory.
    Includes entry expectations and all positive integer mean powers of averages. -/
theorem avg_limitW {D : ℕ} (sel : Fin D → RE Tag Vec × ℕ)
    (hs : ∀ d, (sel d).1.Poly ∧ (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f L p) :
    RowStats (M := net.nMat T)
      (fun _ W i => f fun d => net.trainedW s T W (sel d).2 (sel d).1 i)
      (∫ ξ, f (fun d => net.limitW s T (sel d).2 (sel d).1 ξ) ∂stdPi (2 * net.K T)) := by
  let R := rowModel (matM (net.pMat T)) (trM net.pTr) (sigM fun _ => 1) ordM (net.kernelW s) (2 * net.K T)
  let F := fun x => f fun d => net.decodeW s T (sel d).2 (sel d).1 x
  have hF : F ∈ plTests _ := StableDeg.pl_comp_Z
    (Z := fun x d => net.decodeW s T (sel d).2 (sel d).1 x) (fun d => (hp.decodeW s T _ (hs d).1).pl) hf
  have h : R.MeanModes.{0} := Programs.Outer.mean_modes (hp.kernelW s) _ _ _ _
  have he (n : ℕ) (W : Idx (net.nMat T) n → ℝ) (i : Fin n) :
      f (fun d => net.trainedW s T W (sel d).2 (sel d).1 i) = F (R.row n W i) :=
    congrArg f (funext fun d => (decodeW_exec hwf s (hs d).2 W _ i).symm)
  simp_rw [he]
  obtain ⟨L', p', hF'⟩ := hF
  exact ⟨fun n i => ((h.mean F ⟨L', p', hF'⟩).1 n i).1, (h.mean F ⟨L', p', hF'⟩).2,
    (Programs.Outer.master_xO (hp.kernelW s) (2 * net.K T)).2.2.2 F L' p' hF',
    h.averages F ⟨L', p', hF'⟩⟩

/-- A trained, not initialization-only, product. Joint support characterizes
    strict positivity; in its absence there is still a finite upper limit. -/
theorem mul_backward_limitW (ht : t ≤ T) {dy gate : RE Tag Vec} (hd : dy.Poly) (hb : gate.Poly) :
    let V := fun ξ => Ops.mulElem (net.limitW s T t dy ξ) (net.limitW s T t gate ξ)
    let c := ∫ ξ, V ξ ^ 2 ∂stdPi (2 * net.K T)
    Integrable (fun ξ => V ξ ^ 2) (stdPi (2 * net.K T)) ∧
    RowStats (M := net.nMat T) (fun _ W i => Ops.mulElem
      (net.trainedW s T W t dy i) (net.trainedW s T W t gate i) ^ 2) c ∧
    (0 < c ↔ ∃ ξ, net.limitW s T t dy ξ ≠ 0 ∧ net.limitW s T t gate ξ ≠ 0) := by
  intro V c
  have hv : Plx V := (hp.limitW s T t hd).mul (hp.limitW s T t hb)
  obtain ⟨L, p, hl⟩ := hv.pl
  refine ⟨by simpa only [sq] using integrable_sq_of_pl hl, ?_, ?_⟩
  · have hs := avg_limitW s hp hwf (T := T) (D := 1) (fun _ => (dy.prod gate, t))
      (fun _ => ⟨hd.prod hb, ht⟩) (f := fun x => x 0 ^ 2) (Programs.pseudoLipschitz_coord _).sq
    simpa only [trainedW, reW, ev, limitW, decodeW, readW, RE.eval_prod, Ops.mulElem, V, c] using hs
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

open TensorEngine.Rules Exp

/-- Normalize by the exponent m returned by the backward program. The
    operands themselves are read from the stored-parameter trajectory. -/
def RawEnergy (net : Net Tag Mat Vec) (s : Schedule Mat Vec) (P : Gauge Mat Vec)
    (A : Finset String) (ray : String → ℝ)
    (T t : ℕ) (dy gate : RE Tag Vec) (g b m : Exp) : Prop :=
  let energy (n : ℕ) (W : Idx (net.nMat T) n → ℝ) (i : Fin n) :=
    let R := net.rawRow P s (net.W0 T W) (net.g0 T W) t
    (Ops.mulElem (R dy ((n : ℝ) ^ val A ray g) i) (R gate ((n : ℝ) ^ val A ray b) i) /
      (n : ℝ) ^ val A ray m) ^ 2
  let c := ∫ ξ, Ops.mulElem (net.limitW s T t dy ξ) (net.limitW s T t gate ξ) ^ 2 ∂stdPi (2 * net.K T)
  RowStats energy c ∧ (0 < c ↔ ∃ ξ, net.limitW s T t dy ξ ≠ 0 ∧ net.limitW s T t gate ξ ≠ 0)

variable {P : Gauge Mat Vec} (hf : P.Fits) (A : Finset String) (ray : String → ℝ) (ht : t ≤ T)
include hf ht

private lemma raw_energy {dy gate : RE Tag Vec} (hd : dy.Poly) (hb : gate.Poly) {g b m : Exp}
    (hm : val A ray m = val A ray g + val A ray b) :
    net.RawEnergy s P A ray T t dy gate g b m := by
  dsimp only [RawEnergy]
  have he (n : ℕ) (W : Idx (net.nMat T) n → ℝ) (i : Fin n) :
      Ops.mulElem
        (net.rawRow P s (net.W0 T W) (net.g0 T W) t dy ((n : ℝ) ^ val A ray g) i)
        (net.rawRow P s (net.W0 T W) (net.g0 T W) t gate ((n : ℝ) ^ val A ray b) i) /
        (n : ℝ) ^ val A ray m =
      Ops.mulElem (net.trainedW s T W t dy i) (net.trainedW s T W t gate i) := by
    have hn : (0 : ℝ) < n := Nat.cast_pos.mpr (Fin.pos i)
    rw [gauge_row _ _ _ _ _ (Fin.pos i) hf, gauge_row _ _ _ _ _ (Fin.pos i) hf,
      hm, Real.rpow_add hn]
    unfold Ops.mulElem trainedW executedW
    field_simp
  simp_rw [he]
  exact (mul_backward_limitW s hp hwf ht hd hb).2

/-- Both returned readings, with the decay, lr schedule, multipliers and
    stored epsilon tracked through every update. No change to checker credit. -/
theorem raw_mul_backward_rule {dy u v : RE Tag Vec} (hd : dy.Poly) (hu : u.Poly) (hv : v.Poly)
    (op : OpInfo) (hk : op.kind = "mul") (g x y : Exp) (p : Option ParamScales)
    (factor : Option Exp) (a : Assumptions) (effects : Effects) :
    ∃ mx my, (ruleBackward op [x,y] g p factor a).run effects = .ok ([some mx, some my], effects) ∧
      net.RawEnergy s P A ray T t dy v g y mx ∧ net.RawEnergy s P A ray T t dy u g x my := by
  refine ⟨(Exp.one.add g).add y, (Exp.one.add g).add x, ?_,
    raw_energy s hp hwf hf A ray ht hd hv (by simp),
    raw_energy s hp hwf hf A ray ht hd hu (by simp)⟩
  simp [ruleBackward, hk, Claims.MUL_BACKWARD]
  rfl

end TensorEngine.Programs.AdamNet.Net
