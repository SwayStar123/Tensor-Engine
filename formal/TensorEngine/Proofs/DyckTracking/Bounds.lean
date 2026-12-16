/- Pivot and relative Stein bounds from the cancellation estimate on the preceding prefix, polynomial in the size. -/
import TensorEngine.Proofs.DyckTracking.PCancellation
import TensorEngine.Proofs.DyckTracking.Regression

open MeasureTheory ProbabilityTheory Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k t : ℕ}
  (U : Usage C M L) (N : ι → PosProfile C) (ρ : ι → ℝ)

abbrev lawsAt (k : ℕ) : ι → Measure (Row k) := fun i => lawAt U (N i) k

/-- The population as a family with no parameters: laws, mean jets and std jets. -/
abbrev popLaws (k : ℕ) : ι → Param 0 → Measure (Row k) := fun i _ => lawAt U (N i) k

def popMean (k : ℕ) : ι → Row k → Jet 0 := fun i u _ _ => meanAt U (N i) k u

def popStd (k : ℕ) : ι → Jet 0 := fun i _ _ => √(pivot U (N i) k)

/-- The population transition weights, one family per profile. -/
abbrev popW : ι → ℕ → ℕ → ℝ := fun i => transfer U (N i)

/-- The gate is null at all profiles or at none, and its second moment is controlled. -/
def PivotBounds (k : ℕ) : Prop :=
  ((∀ i, pivot U (N i) k = 0) ∨ ∀ i, 0 < pivot U (N i) k) ∧ Ctl ρ fun i => pivot U (N i) k

/-- Relative, not merely absolute, control of the coefficient at a return. -/
def SteinBound (k t : ℕ) : Prop :=
  ∃ (B : ℝ) (c : ℕ), 0 ≤ B ∧ ∀ i, |stein U (N i) k t| ≤ B * ρ i ^ c * U.refocusSum (N i) k t

/-- The gate is null at all profiles or at none, whenever the laws are regular. -/
def Branched (k : ℕ) : Prop :=
  RegularLaws ρ (lawsAt U N k) → (∀ i, pivot U (N i) k = 0) ∨ ∀ i, 0 < pivot U (N i) k

variable {U N ρ} (h : Admissible U K) (hk : k < K)
include h hk

omit [Fintype C] [Nonempty C] in
/-- The squared frozen gate is a polynomially bounded Borel test, with amplitude polynomial in the scalars. -/
lemma gate_sq : ∃ (A : ℝ) (d e : ℕ), 0 ≤ A ∧ ∀ θ : Row L, Measurable (fun u => gate U k u θ ^ 2) ∧
    ∀ u, |gate U k u θ ^ 2| ≤ (A * (2 + ‖θ‖) ^ e) ^ 2 * (1 + ‖u‖) ^ (d * 2) := by
  obtain ⟨A,d,e,hA,hg⟩ := h.gate_bound hk
  refine ⟨A,d,e,hA,fun θ => ⟨(h.gate_meas hk θ).pow_const _, fun u => ?_⟩⟩
  rw [abs_pow, pow_mul, ← mul_pow]
  exact pow_le_pow_left₀ (abs_nonneg _) (hg θ u) _

omit h hk in
/-- Constants polynomial in the scalars are controlled by the size. -/
lemma ctl_amp (h1 : ∀ i, 1 ≤ ρ i) {V : ι → ℝ} (hV : Ctl ρ V) (A : ℝ) (e : ℕ) :
    Ctl ρ fun i => A * (2 + V i) ^ e :=
  (Ctl.const ρ A).mul h1 (((Ctl.const ρ 2).add h1 hV).pow h1 e)

omit [Fintype C] [Nonempty C] in
/-- Gates vanishing at the same rows for every profile's scalars make the gate null at all profiles or at none. -/
lemma branched_of_zero_iff
    (hz : ∀ i j u, gate U k u (thetaStar U (N i) k) = 0 ↔ gate U k u (thetaStar U (N j) k) = 0) :
    Branched U N ρ k := by
  intro hu
  obtain ⟨A,d,e,hA,hs⟩ := gate_sq h hk
  have he (i) : pivot U (N i) k = ∫ u, gate U k u (thetaStar U (N i) k) ^ 2 ∂lawsAt U N k i :=
    h.simple.pivot_eq (N i) hk
  have hn (i u) : 0 ≤ gate U k u (thetaStar U (N i) k) ^ 2 := sq_nonneg _
  have hI (i) : Integrable (fun u => gate U k u (thetaStar U (N i) k) ^ 2) (lawsAt U N k i) :=
    (hu.poly i).integrable (hs _).1.aestronglyMeasurable ⟨_,_,(hs _).2⟩
  have hz' (i j) (hi : pivot U (N i) k = 0) : pivot U (N j) k = 0 := by
    rw [he i] at hi
    rw [he j, integral_eq_zero_iff_of_nonneg (hn j) (hI j)]
    filter_upwards [(hu.equiv j i).ae_le ((integral_eq_zero_iff_of_nonneg (hn i) (hI i)).mp hi)] with u hu'
    simp [(hz i j u).mp (pow_eq_zero_iff two_ne_zero |>.mp hu')]
  by_cases h0 : ∃ i, pivot U (N i) k = 0
  · obtain ⟨i, hi⟩ := h0
    exact .inl fun j => hz' i j hi
  · push Not at h0
    exact .inr fun i => lt_of_le_of_ne (by rw [he i]; exact integral_nonneg (hn i)) (h0 i).symm

omit [Fintype C] [Nonempty C] in
/-- Equal population scalars across the family make the gate null at all profiles or at none. -/
lemma branched_of_theta (hθ : ∀ i j, thetaStar U (N i) k = thetaStar U (N j) k) : Branched U N ρ k :=
  branched_of_zero_iff h hk fun i j u => by rw [hθ i j]

omit [Fintype C] [Nonempty C] in
/-- Without scalars every gate is branched. -/
lemma branched_of_subsingleton [Subsingleton (Row L)] : Branched U N ρ k :=
  branched_of_theta h hk fun _ _ => Subsingleton.elim _ _

omit [Fintype C] [Nonempty C] in
lemma pivot_bounds (h1 : ∀ i, 1 ≤ ρ i) (hθ : Ctl ρ fun i => ‖thetaStar U (N i) k‖)
    (hu : RegularLaws ρ (lawsAt U N k)) (hbr : Branched U N ρ k) : PivotBounds U N ρ k := by
  obtain ⟨A,d,e,hA,hs⟩ := gate_sq h hk
  have he (i) : pivot U (N i) k = ∫ u, gate U k u (thetaStar U (N i) k) ^ 2 ∂lawsAt U N k i :=
    h.simple.pivot_eq (N i) hk
  have hn (i u) : 0 ≤ gate U k u (thetaStar U (N i) k) ^ 2 := sq_nonneg _
  have hI (i) : Integrable (fun u => gate U k u (thetaStar U (N i) k) ^ 2) (lawsAt U N k i) :=
    (hu.poly i).integrable (hs _).1.aestronglyMeasurable ⟨_,_,(hs _).2⟩
  refine ⟨hbr hu, ((ctl_amp h1 hθ A e).pow h1 2).mul h1 (hu.moments (d*2)) |>.mono fun i => ?_⟩
  have hM : 0 ≤ ∫ u, (1 + ‖u‖) ^ (d*2) ∂lawsAt U N k i := integral_nonneg fun u => by positivity
  rw [abs_of_nonneg (by rw [he]; exact integral_nonneg (hn i)), abs_of_nonneg (by positivity), he,
    ← integral_const_mul]
  exact integral_mono_of_nonneg (ae_of_all _ (hn i)) (((hu.poly i) (d*2)).const_mul _)
    (ae_of_all _ fun u => (le_abs_self _).trans ((hs _).2 u))

variable (ht : U.Opp t k)
include ht

omit h hk [Fintype C] [Nonempty C] [DecidableEq C] in
lemma budget_close (n : PosProfile C) :
  U.edgeRatio k n * budget U n k t (touched U k) = U.refocusSum n k t := by
  rw [Usage.refocusSum, ← refocusing_path_sum U ht, budget, wbudget, pathW_transfer]
  apply congrArg (U.edgeRatio k n * ·)
  have hs : U.reads k ⊆ range k := fun j hj => mem_range.mpr (U.causal _ _ hj).1
  rw [← sum_subset hs]
  · exact sum_congr rfl fun j hj => by simp [touched, hj]
  · exact fun j _ hj => by simp [touched, hj]

include ht in
lemma relative_bound (h1 : ∀ i, 1 ≤ ρ i) (hθ : Ctl ρ fun i => ‖thetaStar U (N i) k‖)
    (hu : PCancellation U ρ (popW U N) (popLaws U N) k)
    (hπ : ∀ i, 0 < pivot U (N i) t → 1 ≤ ρ i * pivot U (N i) t) : SteinBound U N ρ k t := by
  obtain ⟨A,p,e,hA,-,hg⟩ := h.gate_osc hk
  obtain ⟨B,c,hB,hb⟩ := hu p
  obtain ⟨B',c',hB',hb'⟩ := ctl_amp h1 hθ A e
  refine ⟨B * B', c+c'+1, by positivity, fun i => ?_⟩
  have H := h.regression (N i) hk ht
  have hm := refocus_nonneg U (N i) k t
  have hr : 0 ≤ ρ i := zero_le_one.trans (h1 i)
  rcases le_or_gt (pivot U (N i) t) 0 with hz | hz
  · rw [H.1 hz, abs_zero]
    exact mul_nonneg (by positivity) hm
  have he := budget_close ht (N i)
  have hγ : 0 ≤ U.edgeRatio k (N i) := sqrt_nonneg _
  have hAi : A * (2 + ‖thetaStar U (N i) k‖) ^ e ≤ B' * ρ i ^ c' := (le_abs_self _).trans (hb' i)
  have hg' := hg (thetaStar U (N i) k)
  generalize A * (2 + ‖thetaStar U (N i) k‖) ^ e = Ai at hg' hAi
  have hc : |∫ u, eg u t * gate U k u (thetaStar U (N i) k) ∂lawAt U (N i) k| ≤
      B * ρ i ^ c * Ai * budget U (N i) k t (touched U k) := by
    obtain ⟨G, -, hv, hbd⟩ := hb t ht.1 i (partner_first U h.simple hk ht) Ai (touched U k)
      (fun u _ _ => gate U k u (thetaStar U (N i) k)) (hg'.toPOsc (w := fun _ => touched U k) fun _ => rfl)
    exact (congrArg abs (hv 0 inside_zero)).trans_le (hbd _ 0 inside_zero)
  have hAn := hg'.nonneg
  calc |stein U (N i) k t| ≤ |stein U (N i) k t| * (ρ i * pivot U (N i) t) :=
        le_mul_of_one_le_right (abs_nonneg _) (hπ i hz)
    _ = ρ i * |pivot U (N i) t * stein U (N i) k t| := by
        rw [abs_mul, abs_of_pos hz]
        ring
    _ = ρ i * (U.edgeRatio k (N i) * |∫ u, eg u t * gate U k u (thetaStar U (N i) k) ∂lawAt U (N i) k|) := by
        rw [H.2 hz, abs_mul, abs_of_nonneg hγ]
    _ ≤ ρ i * (U.edgeRatio k (N i) * (B * ρ i ^ c * Ai * budget U (N i) k t (touched U k))) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hc hγ) hr
    _ = B * Ai * ρ i ^ (c+1) * U.refocusSum (N i) k t := by
        rw [← he]
        ring
    _ ≤ B * (B' * ρ i ^ c') * ρ i ^ (c+1) * U.refocusSum (N i) k t := by gcongr
    _ = B * B' * ρ i ^ (c+c'+1) * U.refocusSum (N i) k t := by ring

lemma zero_stein (n : PosProfile C) (hz : pivot U n k = 0) : stein U n k t = 0 := by
  obtain ⟨h0,h1⟩ := h.regression n hk ht
  rcases le_or_gt (pivot U n t) 0 with hp | hp
  · exact h0 hp
  have he := gate_ae_zero_of h.simple h.borel (h.growth n) hk hz
  apply mul_left_cancel₀ hp.ne'
  rw [h1 hp, mul_zero, integral_congr_ae (g := fun _ => 0) (he.mono fun u hu => by simp [show gate U k u (thetaStar U n k) = 0 from hu])]
  simp

omit h hk ht [Fintype C] [Nonempty C] [DecidableEq C] in
lemma transfer_single (n : PosProfile C) (ht : U.partners k = {t}) (j) :
    transfer U n k j = U.refocusSum n k t * touched U t j := by
  simp [transfer, transferWith, ht, touched]

omit h hk ht [Fintype C] [Nonempty C] [DecidableEq C] in
lemma osc_restrict {A : ℝ} {d : ℕ} {g : Row t → ℝ} (htk : t ≤ k) (hg : Osc A d (touched U t) g) :
    Osc A d (touched U t) (fun u : Row k => g (GenX.restrRow htk u)) := by
  have hn := norm_restrRow_le htk
  refine ⟨hg.meas.comp (GenX.measurable_restrRow _), hg.nonneg,hg.weights,fun u => ?_,fun j _ u v huv => ?_⟩
  · exact (hg.growth _).trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl (hn _)) _) hg.nonneg)
  by_cases hj : j < t
  · refine (hg.osc j hj _ _ (fun i hi => huv (Fin.castLE htk i) hi)).trans ?_
    rw [Prod.norm_def, Prod.norm_def]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (add_le_add le_rfl (max_le_max (hn u) (hn v))) _) (mul_nonneg hg.nonneg (hg.weights _))
  · have he : GenX.restrRow htk u = GenX.restrRow htk v := funext fun i =>
      huv (Fin.castLE htk i) (show i.val ≠ j by omega)
    rw [he, sub_self, abs_zero]
    exact mul_nonneg (mul_nonneg hg.nonneg (hg.weights _)) (by positivity)

lemma return_osc (h1 : ∀ i, 1 ≤ ρ i) (hθ : Ctl ρ fun i => ‖thetaStar U (N i) k‖)
    (hr : ∀ i, U.refocusSum (N i) k t ≤ ρ i) (hD : SteinBound U N ρ k t) :
    ∃ (d : ℕ) (V : ι → ℝ), 1 ≤ d ∧ Ctl ρ V ∧ ∀ i, Osc (V i) d (transfer U (N i) k) (meanAt U (N i) k) := by
  obtain ⟨A,d,e,ha,hd,hg⟩ := h.gate_osc (ht.1.trans hk)
  obtain ⟨B,c,hB,hb⟩ := hD
  have hρ i : 0 ≤ ρ i := zero_le_one.trans (h1 i)
  have hθt : Ctl ρ fun i => ‖thetaStar U (N i) t‖ := hθ.mono fun i => by
    rw [abs_of_nonneg (norm_nonneg _), abs_of_nonneg (norm_nonneg _)]
    exact norm_thetaStar_le U (N i) ht.1.le
  refine ⟨d, fun i => B * (A * (2 + ‖thetaStar U (N i) t‖) ^ e) * ρ i ^ (c+1), hd,
    ((Ctl.const ρ B).mul h1 (ctl_amp h1 hθt A e)).mul h1 ((Ctl.size ρ hρ).pow h1 (c+1)), fun i => ?_⟩
  beta_reduce
  have hg' := osc_restrict ht.1.le (hg (thetaStar U (N i) t))
  have hgt := hg (thetaStar U (N i) t)
  generalize A * (2 + ‖thetaStar U (N i) t‖) ^ e = Ai at hg' hgt ⊢
  have ha := hgt.nonneg
  have he := h.return_mean (N i) hk ht
  have hm := refocus_nonneg U (N i) k t
  have hs := transfer_single (N i) (partner_unique U h.simple hk ht)
  have hρ' := hρ i
  have hc : B * ρ i ^ c * U.refocusSum (N i) k t ≤ B * ρ i ^ (c+1) := by
    calc B * ρ i ^ c * U.refocusSum (N i) k t ≤ B * ρ i ^ c * ρ i :=
          mul_le_mul_of_nonneg_left (hr i) (by positivity)
      _ = B * ρ i ^ (c+1) := by ring
  refine ⟨?_,by positivity,fun j => ?_,fun u => ?_,fun j hj u v huv => ?_⟩
  · simp_rw [funext he]
    exact measurable_const.mul hg'.meas
  · rw [hs]
    exact mul_nonneg hm (hgt.weights _)
  · rw [he, abs_mul]
    calc |stein U (N i) k t| * |gate U t (GenX.restrRow ht.1.le u) (thetaStar U (N i) t)|
        ≤ (B * ρ i ^ c * U.refocusSum (N i) k t) * (Ai * (1 + ‖u‖) ^ d) :=
          mul_le_mul (hb i) (hg'.growth u) (abs_nonneg _) (by positivity)
      _ ≤ (B * ρ i ^ (c+1)) * (Ai * (1 + ‖u‖) ^ d) := mul_le_mul_of_nonneg_right hc (by positivity)
      _ = B * Ai * ρ i ^ (c+1) * (1 + ‖u‖) ^ d := by ring
  · rw [he, he, ← mul_sub, abs_mul, hs]
    have hw := hgt.weights j
    have key : 0 ≤ B * ρ i ^ c * U.refocusSum (N i) k t * (Ai * touched U t j * (1 + ‖(u,v)‖)^d) * (ρ i - 1) :=
      mul_nonneg (by positivity) (sub_nonneg.mpr (h1 i))
    refine (mul_le_mul (hb i) (hg'.osc j hj u v huv) (abs_nonneg _)
      (by positivity)).trans ?_
    beta_reduce
    have e : B * Ai * ρ i ^ (c+1) * (U.refocusSum (N i) k t * touched U t j) * (1 + ‖(u,v)‖)^d -
        B * ρ i ^ c * U.refocusSum (N i) k t * (Ai * touched U t j * (1 + ‖(u,v)‖)^d) =
        B * ρ i ^ c * U.refocusSum (N i) k t * (Ai * touched U t j * (1 + ‖(u,v)‖)^d) * (ρ i - 1) := by
      ring
    linarith

end TensorEngine.DyckTracking
