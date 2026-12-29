/- Compare the two source derivatives without passing through a segment of
   covariance factors. Each term keeps the full price of a syntactic path. -/
import TensorEngine.Proofs.DyckTracking.CovTail
import TensorEngine.Proofs.DyckTracking.PathVary

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.DyckTracking.AllRoots

open BorelFeedback BorelFeedback.VarDim Programs PathJet

variable {C ι : Type} {M k L : ℕ} {U : Usage C M 0} {W V : ι → Row k ≃L[ℝ] Row k}
  {A E : ℝ} {δ : ι → ℝ} {B : Table L} {d : Row k} {R : Row k →L[ℝ] Row k}
  {g : ℕ → Row k → ℝ}

private lemma diff_response (hw : Envelope W A) (hv : Envelope V A)
    (hc : Compatible U B d R g) (hr : Reads U g) (hg : Regular R g) (hp : polynomial R g)
    (i : ι) (D : ℝ) (p : Knobs L) :
    response [] (mean U B d R g (fun x => (density (V i) x - density (W i) x) / D)) p =
      (response [] (mean U B d R g (density (V i))) p -
        response [] (mean U B d R g (density (W i))) p) / D := by
  let f := mean U B d R g
  have he (q : Knobs L) : f (fun x => (density (V i) x - density (W i) x) / D) q =
      (f (density (V i)) q - f (density (W i)) q) / D := by
    unfold f mean
    rw [← integral_sub (mean_integrable hv.rapid hc hr hp hg i q) (mean_integrable hw.rapid hc hr hp hg i q),
      ← integral_div]
    exact integral_congr_ae (ae_of_all _ fun z => by
      beta_reduce
      ring)
  have hf (T : ι → Row k ≃L[ℝ] Row k) (h : Envelope T A) :
      HasDerivAt (fun t : ℝ => f (density (T i)) (p + t • source))
        (response [] (f (density (T i))) p) 0 :=
    hasJets_mean h.rapid hc hr hp hg i [] source p
  change deriv (fun t : ℝ => f _ (p + t • source)) 0 = _
  simp_rw [he]
  exact (((hf V hv).fun_sub (hf W hw)).div_const D).deriv

/-- Both perturbations have size δ. Only the link increments are charged
against label weights; covariance changes need no path-dependent hypothesis. -/
theorem CovClose.labelled_change (h : CovClose W V δ) (hw : Envelope W A) (hv : Envelope V A)
    (hd : ∀ i, 0 < δ i) (hc : Compatible U B d R g) (hr : Reads U g) (hg : Regular R g)
    (hp : polynomial R g) (hE : 0 ≤ E) :
    ∃ c : ℝ, 0 ≤ c ∧ ∀ i w, (∀ l, 0 ≤ w l) → (∀ l, w l ≤ 1) →
      ∀ p q : Knobs L, |p.1| ≤ E → q.1 = p.1 → (∀ l, |p.2 l| ≤ E * w l) →
      (∀ l, |q.2 l| ≤ E * w l) → (∀ l, |q.2 l - p.2 l| ≤ E * δ i * w l) →
      ∀ T : ℝ, 0 ≤ T → (∀ ls, Path U B d k ls → price w ls ≤ T) →
      |response [] (mean U B d R g (density (V i))) q -
        response [] (mean U B d R g (density (W i))) p| ≤ c * δ i * T := by
  obtain ⟨c, hc', hh⟩ := labelled_bound (h.rapid hw hv hd) hc hr hg hp hE
  obtain ⟨b, hb, hb'⟩ := labelled_variation hv.rapid hc hr hg hp hE
  refine ⟨b*E+c, by positivity, fun i w h0 h1 p q hs he hl hl' hΔ T ht hpath => ?_⟩
  have hm := hh i w h0 h1 p hs hl T ht hpath
  rw [diff_response hw hv hc hr hg hp i, abs_div, abs_of_pos (hd i), div_le_iff₀ (hd i)] at hm
  refine (abs_sub_le _ (response [] (mean U B d R g (density (V i))) p) _).trans ?_
  exact (add_le_add (hb' i w h0 h1 p q hs he hl hl' _ (mul_nonneg hE (hd i).le) hΔ T ht hpath)
    hm).trans_eq (by ring)

end TensorEngine.DyckTracking.AllRoots
