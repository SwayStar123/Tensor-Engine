import TensorEngine.Proofs.Programs.Degenerate.FrozenStab
import TensorEngine.Proofs.Programs.Univ.Layered.Tail
import TensorEngine.Proofs.TopKLimit.MoeFrozenGaussianClt.Frozen
import TensorEngine.Proofs.TopKLimit.MoeFrozenGaussianClt.Perturb

/-! Restore scalar feedback by differentiating with the original matrix draw fixed. -/
noncomputable section
open MeasureTheory Filter Topology
namespace TensorEngine.TopKLimit.FrozenClt
open Programs

namespace Restoration

def Responds (p : Tape) (D : Mat p.K) : Prop :=
  ∀ h : Param p, RootTight p h → CvP p.law (fun n W => Real.sqrt n *
    ‖p.atParam n W (p.star + h n W) - p.fixed n W - mv D (h n W)‖) 0

/-- Nonnegative errors have only an upper tail. -/
private lemma cvp_zero_iff_toZeroAbove {p : Tape} {X : ∀ n, p.Draw n → ℝ}
    (hX : ∀ n W, 0 ≤ X n W) : CvP p.law X 0 ↔ GenX.ToZeroAbove X p.law := by
  simp only [CvP, GenX.ToZeroAbove, sub_zero,
    show ∀ n W, |X n W| = X n W from fun n W => abs_of_nonneg (hX n W)]

/-- Replace the empirical Jacobian by its probability limit. -/
lemma replace_jac {p : Tape} {D : Mat p.K} (hD : JacLimit p D)
    {h : Param p} (hh : RootTight p h)
    (he : CvP p.law (fun n W => Real.sqrt n *
      ‖p.atParam n W (p.star + h n W) - p.fixed n W - mv (jac p n W) (h n W)‖) 0) :
    CvP p.law (fun n W => Real.sqrt n *
      ‖p.atParam n W (p.star + h n W) - p.fixed n W - mv D (h n W)‖) 0 := by
  let J := jac p
  let Δ := fun n W => ∑ j, ∑ a, |J n W j a - D j a|
  have hΔ (n : ℕ) (W : p.Draw n) : 0 ≤ Δ n W := by
    dsimp [Δ]
    positivity
  have hentry (j a : Fin p.K) : CvP p.law (fun n W => |J n W j a - D j a|) 0 := by
    have hja : CvP p.law (fun n W => J n W j a) (D j a) := hD.2 j a
    simpa only [sub_self, abs_zero] using
      hja.comp (fun z => |z - D j a|) (continuous_abs.comp (continuous_id.sub continuous_const)).continuousAt
  have hsum : CvP p.law Δ 0 := by
    simpa only [Finset.sum_const_zero] using
      CvP.finset_sum Finset.univ (fun j _ => CvP.finset_sum Finset.univ (fun a _ => hentry j a))
  have hz := (cvp_zero_iff_toZeroAbove hΔ).mp hsum
  let E := fun n W => p.atParam n W (p.star + h n W) - p.fixed n W
  let err := fun (n : ℕ) W => Real.sqrt n * ‖E n W - mv (J n W) (h n W)‖
  have hnonneg (n : ℕ) (W : p.Draw n) : 0 ≤ err n W :=
    mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _)
  have herr := (cvp_zero_iff_toZeroAbove hnonneg).mp he
  have htotal := GenX.toZeroAbove_add herr (GenX.toZeroAbove_mul_bdd hz hΔ hh)
  change CvP p.law (fun n W => Real.sqrt n * ‖E n W - mv D (h n W)‖) 0
  refine (cvp_zero_iff_toZeroAbove (fun _ _ =>
    mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _))).mpr ?_
  intro ε hε
  refine Stab.tendsto_measure_zero_of_subset' (fun n W hW => ?_) (htotal ε hε)
  have hle : ‖E n W - mv D (h n W)‖ ≤ ‖E n W - mv (J n W) (h n W)‖ + Δ n W * ‖h n W‖ := by
    calc
      _ ≤ ‖E n W - mv (J n W) (h n W)‖ + ‖mv (J n W) (h n W) - mv D (h n W)‖ := by
        simpa only [dist_eq_norm] using dist_triangle (E n W) (mv (J n W) (h n W)) (mv D (h n W))
      _ ≤ _ := by
        apply add_le_add_right
        exact (congrArg norm (mv_sub_left (J n W) D (h n W))).le.trans
          (norm_mv_le (fun j a => J n W j a - D j a) (h n W))
  have hW' : ε ≤ Real.sqrt n * ‖E n W - mv D (h n W)‖ := hW
  apply hW'.trans
  calc
    _ ≤ Real.sqrt n * (‖E n W - mv (J n W) (h n W)‖ + Δ n W * ‖h n W‖) :=
      mul_le_mul_of_nonneg_left hle (Real.sqrt_nonneg _)
    _ = _ := by
      dsimp [err]
      ring

def Causal (p : Tape) : Prop :=
  (∀ n W j (s t : Vec p.K), (∀ a < j, s a = t a) → p.atParam n W s j = p.atParam n W t j) ∧
  (∀ n W, p.live n W = p.atParam n W (p.live n W))

private lemma moment_at_stage (p : Tape) (n : ℕ) (W : p.Draw n) (X : GenX.InMap)
    (ψ : Slot) {k l b : ℕ} (hkl : k ≤ l) (hb : b ≤ k) :
    GenX.momF ψ (GenX.gvarsT p.mat p.tr X n l W) b =
      GenX.momF ψ (GenX.gvarsT p.mat p.tr X n k W) b := by
  rw [← GenX.momF_restrict ψ _ hkl b hb, GenX.gvarsT_restrictD]

/-- Queries that agree on the reference prefixes produce the same execution. -/
private lemma prefix_eq_of_queries (p : Tape) (n : ℕ) (W : p.Draw n)
    (X Y : GenX.InMap) (l : ℕ)
    (h : ∀ k < l, GenX.xin X (GenX.gvarsT p.mat p.tr Y n k W) k =
      GenX.xin Y (GenX.gvarsT p.mat p.tr Y n k W) k) :
    GenX.gvarsT p.mat p.tr X n l W = GenX.gvarsT p.mat p.tr Y n l W := by
  induction l with
  | zero => rfl
  | succ k ih =>
    have hk := ih (fun a ha => h a (ha.trans (Nat.lt_succ_self k)))
    simp only [GenX.gvarsT, hk, h k (Nat.lt_succ_self k)]

/-- A live readout depends only on the earlier moment feedback. -/
lemma causal (p : Tape) : Causal p := by
  let X (s : Vec p.K) : GenX.InMap := GenX.xM (fun _ => 1) (p.clamp p.φ s) (p.clamp p.ψ s)
  let Y : GenX.InMap := GenX.xM (fun _ => 1) p.φ p.ψ
  constructor
  · intro n W j s t hst
    have hc (k : ℕ) (hk : k ≤ j.val) (f : Slot) (u v z : Vec k) :
        p.clamp f s k u z = p.clamp f t k v z := by
      unfold Tape.clamp
      congr 1
      funext a
      have ha := a.isLt.trans_le hk
      rw [dite_eq_left (ha.trans j.isLt), dite_eq_left (ha.trans j.isLt)]
      exact hst _ ha
    have hprefix := prefix_eq_of_queries p n W (X s) (X t) j fun k hk => by
      funext i
      dsimp only [X]
      rw [GenX.xin_xM _ _ _ _ le_rfl, GenX.xin_xM _ _ _ _ le_rfl]
      simp only [one_mul]
      exact hc k hk.le p.φ _ _ _
    change GenX.momF (p.clamp p.ψ s) (GenX.gvarsT p.mat p.tr (X s) n p.K W) j =
      GenX.momF (p.clamp p.ψ t) (GenX.gvarsT p.mat p.tr (X t) n p.K W) j
    rw [moment_at_stage p n W (X s) _ j.isLt.le le_rfl,
      moment_at_stage p n W (X t) _ j.isLt.le le_rfl, hprefix,
      GenX.momF_eq, GenX.momF_eq, dite_eq_left le_rfl, dite_eq_left le_rfl]
    congr 1
    exact Finset.sum_congr rfl fun i _ => hc j le_rfl p.ψ _ _ _
  · intro n W
    let s := p.live n W
    have hm (k : ℕ) (hk : k ≤ p.K) :
        (fun a : Fin k => GenX.momF p.ψ (GenX.gvarsT p.mat p.tr Y n k W) a) =
          fun a => if ha : a.val < p.K then s ⟨a.val, ha⟩ else 0 := by
      funext a
      rw [dite_eq_left (a.isLt.trans_le hk)]
      exact (moment_at_stage p n W Y p.ψ hk a.isLt.le).symm
    have hp := prefix_eq_of_queries p n W (X s) Y p.K fun k hk => by
      funext i
      dsimp only [X, Y]
      rw [GenX.xin_xM _ _ _ _ le_rfl, GenX.xin_xM _ _ _ _ le_rfl]
      simp only [Tape.clamp, one_mul]
      rw [hm k hk.le]
    funext j
    change GenX.momF p.ψ (GenX.gvarsT p.mat p.tr Y n p.K W) j =
      GenX.momF (p.clamp p.ψ s) (GenX.gvarsT p.mat p.tr (X s) n p.K W) j
    rw [hp, moment_at_stage p n W Y p.ψ j.isLt.le le_rfl,
      moment_at_stage p n W Y (p.clamp p.ψ s) j.isLt.le le_rfl,
      GenX.momF_eq, GenX.momF_eq, dite_eq_left le_rfl, dite_eq_left le_rfl]
    simp only [Tape.clamp, hm j j.isLt.le]

local instance (p : Tape) (n : ℕ) : IsProbabilityMeasure (p.law n) := by
  unfold Tape.law
  infer_instance

/-- View the Gaussian test limit on the standard Gaussian sample space. -/
private lemma inLawTo_gaussLaw_iff {p : Tape} {v : Param p} {R : Fin p.K → Fin p.K → ℝ} :
    InLawTo p.law v (gaussLaw R) ↔
      TendstoInDistribution v atTop (mv R) p.law (stdG (Fin p.K)) := by
  have hm := (continuous_mv R).measurable.aemeasurable (μ := stdG (Fin p.K))
  have hlim : (stdG (Fin p.K)).map (mv R) = gaussLaw R := rfl
  rw [inLawTo_iff_tendstoInDistribution]
  constructor
  · intro h
    exact ⟨h.forall_aemeasurable, hm, by simpa only [Measure.map_id, hlim] using h.tendsto⟩
  · intro h
    exact CLT.tendstoInDistribution_id_of_map_eq h hlim

private lemma rootTight_of_coordinates {p : Tape} {h : Param p}
    (hh : ∀ a, Tight p.law (fun n W => Real.sqrt n * |h n W a|)) : RootTight p h := by
  have hs := Tight.sum Finset.univ (fun a _ => hh a)
  refine Tight.mono (Eventually.of_forall fun n W => ?_) hs
  rw [← Real.norm_of_nonneg (Real.sqrt_nonneg n), ← norm_smul]
  refine (pi_norm_le_iff_of_nonneg (Finset.sum_nonneg fun a _ => by positivity)).2 fun a => ?_
  simpa only [Pi.smul_apply, norm_smul, Real.norm_eq_abs,
    abs_of_nonneg (Real.sqrt_nonneg n)] using
    (Finset.single_le_sum (f := fun b => Real.sqrt n * |h n W b|)
      (fun b _ => by positivity) (Finset.mem_univ a))

/-- Bootstrap root-n tightness along the causal readouts. -/
lemma live_tight {p : Tape} {R D : Mat p.K} (hc : Causal p) (hr : Responds p D)
    (hf : InLawTo p.law (p.fine p.fixed) (gaussLaw R)) :
    RootTight p (fun n W => p.live n W - p.star) := by
  let u : Param p := fun n W => p.live n W - p.star
  have hfixed := tight_of_tendstoInDistribution (inLawTo_gaussLaw_iff.mp hf) continuous_norm
  suffices hu : ∀ j, Tight p.law (fun n W => Real.sqrt n * |u n W j|) by
    exact rootTight_of_coordinates hu
  intro j
  induction j using WellFoundedLT.induction with
  | _ j ih =>
    let h : Param p := fun n W a => if a < j then u n W a else 0
    have hh : RootTight p h := rootTight_of_coordinates fun a => by
      by_cases ha : a < j
      · simpa only [h, ite_eq_left ha] using ih a ha
      · simpa only [h, ite_eq_right ha, abs_zero, mul_zero] using
          (tight_const (μ := p.law) 0)
    let e : Param p := fun n W =>
      p.atParam n W (p.star + h n W) - p.fixed n W - mv D (h n W)
    have hprob : CvP p.law (fun n W => Real.sqrt n * ‖e n W‖) 0 := hr h hh
    have herr := Univ.cvp_tight hprob
    let C : ℝ := ∑ a, |D j a|
    have hC : 0 ≤ C := Finset.sum_nonneg fun _ _ => abs_nonneg _
    refine Tight.mono (Eventually.of_forall fun n W => ?_) ((hfixed.add (hh.const_mul hC)).add herr)
    have hread : p.atParam n W (p.star + h n W) j = p.live n W j := by
      rw [hc.1 n W j _ (p.live n W), ← hc.2 n W]
      intro a ha
      simp only [Pi.add_apply, h, ite_eq_left ha, u, Pi.sub_apply]
      ring
    have hlinear : |mv D (h n W) j| ≤ C * ‖h n W‖ := by
      unfold mv C
      rw [Finset.sum_mul]
      refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun a _ => ?_)
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (norm_le_pi_norm (h n W) a) (abs_nonneg _)
    have hcoord : u n W j =
        (p.fixed n W j - p.star j) + mv D (h n W) j + e n W j := by
      simp only [e, Pi.sub_apply, hread, u]
      ring
    calc
      Real.sqrt n * |u n W j| ≤
          Real.sqrt n * (|p.fixed n W j - p.star j| + |mv D (h n W) j| + |e n W j|) := by
        rw [hcoord]
        exact mul_le_mul_of_nonneg_left
          ((abs_add_le _ _).trans (add_le_add_left (abs_add_le _ _) _)) (Real.sqrt_nonneg _)
      _ ≤ ‖p.fine p.fixed n W‖ + C * (Real.sqrt n * ‖h n W‖) + Real.sqrt n * ‖e n W‖ := by
        rw [mul_add, mul_add, mul_left_comm C]
        refine add_le_add (add_le_add ?_ (mul_le_mul_of_nonneg_left hlinear (Real.sqrt_nonneg _)))
          (mul_le_mul_of_nonneg_left (norm_le_pi_norm (e n W) j) (Real.sqrt_nonneg _))
        simpa only [Real.norm_eq_abs, Tape.fine, abs_mul, abs_of_nonneg (Real.sqrt_nonneg n)] using
          norm_le_pi_norm (p.fine p.fixed n W) j

/-- The inverse of 1-D for a strictly lower triangular D (empty matrix allowed). -/
def resolve {k : ℕ} (D : Mat k) : Mat k := ∑ j : Fin k, D ^ (j : ℕ)

/-- Each multiplication by a strict lower triangle shifts the possible support down one row. -/
private lemma resolve_mul_one_sub {k : ℕ} (D : Mat k)
    (hD : ∀ i j, i ≤ j → D i j = 0) : resolve D * (1 - D) = 1 := by
  have hpow (m : ℕ) (i j : Fin k) (hij : i.val < j.val + m) : (D ^ m) i j = 0 := by
    induction m generalizing i j with
    | zero =>
      have hne : i ≠ j := by
        rintro rfl
        simp at hij
      rw [pow_zero, Matrix.one_apply_ne hne]
    | succ m ih =>
      rw [pow_succ, Matrix.mul_apply]
      apply Finset.sum_eq_zero
      intro a _
      by_cases ha : i.val < a.val + m
      · rw [ih i a ha, zero_mul]
      · have haj : a ≤ j := by
          change a.val ≤ j.val
          omega
        rw [hD a j haj, mul_zero]
  have hnil : D ^ k = 0 := by
    ext i j
    exact hpow k i j (by omega)
  rw [resolve, Fin.sum_univ_eq_sum_range (fun m => D ^ m), geom_sum_mul_neg, hnil, sub_zero]

/-- Solve the triangular feedback equation up to negligible error. -/
lemma feedback_error {p : Tape} {D : Mat p.K} (hD : JacLimit p D) (hc : Causal p)
    (hr : Responds p D) (ht : RootTight p (fun n W => p.live n W - p.star)) :
    CvP p.law (fun n W =>
      ‖p.fine p.live n W - mv (resolve D) (p.fine p.fixed n W)‖) 0 := by
  let X := p.fine p.fixed
  let Y := p.fine p.live
  let e : Param p := fun n W => Y n W - X n W - mv D (Y n W)
  have he (n : ℕ) (W : p.Draw n) :
      e n W = Real.sqrt n • (p.live n W - p.fixed n W - mv D (p.live n W - p.star)) := by
    change Real.sqrt n • (p.live n W - p.star) - Real.sqrt n • (p.fixed n W - p.star) -
      D.mulVec (Real.sqrt n • (p.live n W - p.star)) =
      Real.sqrt n • (p.live n W - p.fixed n W - D.mulVec (p.live n W - p.star))
    rw [Matrix.mulVec_smul, ← smul_sub, ← smul_sub, sub_sub_sub_cancel_right]
  have hprob : CvP p.law (fun n W => ‖e n W‖) 0 := by
    have h := hr (fun n W => p.live n W - p.star) ht
    have hshift (n : ℕ) (W : p.Draw n) :
        p.star + (p.live n W - p.star) = p.live n W := by abel
    simpa only [hshift, ← hc.2, he, norm_smul,
      Real.norm_of_nonneg (Real.sqrt_nonneg _)] using h
  have hid (n : ℕ) (W : p.Draw n) :
      mv (resolve D) (e n W) = Y n W - mv (resolve D) (X n W) := by
    change (resolve D).mulVec (Y n W - X n W - D.mulVec (Y n W)) =
      Y n W - (resolve D).mulVec (X n W)
    have hsplit : Y n W - X n W - D.mulVec (Y n W) = (1 - D).mulVec (Y n W) - X n W := by
      rw [Matrix.sub_mulVec, Matrix.one_mulVec]
      abel
    rw [hsplit, Matrix.mulVec_sub, Matrix.mulVec_mulVec, resolve_mul_one_sub D hD.1,
      Matrix.one_mulVec]
  have hnonneg (n : ℕ) (W : p.Draw n) : 0 ≤ ‖e n W‖ := norm_nonneg _
  apply (cvp_zero_iff_toZeroAbove (fun _ _ => norm_nonneg _)).mpr
  refine GenX.toZeroAbove_of_le ((cvp_zero_iff_toZeroAbove hnonneg).mp hprob) hnonneg
    (∑ i, ∑ j, |resolve D i j|) (fun n W => ?_)
  change ‖Y n W - mv (resolve D) (X n W)‖ ≤ _
  rw [← hid n W]
  exact norm_mv_le (resolve D) (e n W)

private lemma measurable_regular {f : Slot} (hf : Regular f) (k : ℕ) :
    Measurable (Function.uncurry (f k)) := by
  exact (continuous_iff_continuousAt.2 fun x => (slot_diff hf k x).continuousAt).measurable

/-- Measurable slots give measurable readouts after executing the whole tape. -/
private lemma measurable_readouts (p : Tape) {φ ψ : Slot}
    (hφ : ∀ k, Measurable (Function.uncurry (φ k)))
    (hψ : ∀ k, Measurable (Function.uncurry (ψ k))) (n : ℕ) :
    Measurable (fun (W : p.Draw n) (j : Fin p.K) =>
      GenX.momF ψ (GenX.gvarsT p.mat p.tr (GenX.xM (fun _ => 1) φ ψ) n p.K W) j) := by
  refine measurable_pi_iff.2 fun j => (GenX.measurable_momF_of_meas hψ j).comp ?_
  exact GenX.measurable_gvarsTM p.mat p.tr _ (GenX.meas_xM_of_meas _ hφ hψ) p.K

private lemma measurable_fine {p : Tape} {v : Param p} {n : ℕ} (hv : Measurable (v n)) :
    Measurable (p.fine v n) :=
  measurable_pi_iff.2 fun j =>
    (((measurable_pi_apply j).comp hv).sub_const (p.star j)).const_mul (Real.sqrt n)

/-- Transfer the clamped Gaussian law through the feedback transform. -/
lemma feedback_law {p : Tape} {R L : Mat p.K}
    (hf : InLawTo p.law (p.fine p.fixed) (gaussLaw R))
    (he : CvP p.law (fun n W => ‖p.fine p.live n W - mv L (p.fine p.fixed n W)‖) 0) :
    InLawTo p.law (p.fine p.live) (gaussLaw (L * R)) := by
  have hmLive (n : ℕ) : Measurable (p.fine p.live n) :=
    measurable_fine (measurable_readouts p (measurable_regular p.regφ) (measurable_regular p.regψ) n)
  have hs := CLT.Empirical.converges_of_norm_error
    ((inLawTo_gaussLaw_iff.mp hf).continuous_comp (continuous_mv L)) hmLive he
  have hlim : mv L ∘ mv R = mv (L * R) :=
    funext fun ξ => Matrix.mulVec_mulVec ξ L R
  apply inLawTo_gaussLaw_iff.mpr
  rw [← hlim]
  exact hs

end Restoration
open Restoration

/-- Restore moment feedback on the original draw. -/
theorem live_clt (p : Tape) : ∃ R, InLawTo p.law (p.fine p.live) (gaussLaw R) := by
  obtain ⟨R, hf⟩ := fixed_clt p
  obtain ⟨d, hd⟩ := encode_tangent p
  obtain ⟨Z, hg⟩ := dual_good d
  obtain ⟨D, hD⟩ := tangent_lln hd hg
  have hm := tangent_max hd hg
  have hr : Responds p D := by
    intro h hh
    have hc : ∀ j, ColumnRate p h (ansCol p j) := by
      intro j
      induction j using WellFoundedLT.induction with
      | _ j ih => exact matrix_rate j (input_rate hm hh (weighted_taylor p.regφ) j ih)
    exact replace_jac hD hh (average_error hm hh (weighted_taylor p.regψ) hc)
  have hc := causal p
  exact ⟨_, feedback_law hf (feedback_error hD hc hr (live_tight hc hr hf))⟩

end TensorEngine.TopKLimit.FrozenClt
