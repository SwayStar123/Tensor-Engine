/- The targets' averages: the layer-m average of a polynomially Lipschitz g(h, h', η) (`cvP_layAvg`) and the readout's
   output change (`cvP_kOut`), from the layer parameters' convergence (`cvP_layer`). -/
import TensorEngine.Soundness.LlnK
import TensorEngine.Soundness.SignsKStep

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (CvP)

section LlnTarget

variable {k d : ℕ} (S : Setup k d)

/-- Locally Lipschitz with polynomial weight. -/
def PolyLip3 (g : ℝ → ℝ → ℝ → ℝ) : Prop :=
  ∃ C : ℝ, 0 ≤ C ∧ ∃ q : ℕ, ∀ x y z x' y' z', |g x y z - g x' y' z'| ≤
    C * (1 + |x| + |y| + |z| + |x'| + |y'| + |z'|) ^ q * (|x - x'| + |y - y'| + |z - z'|)

variable {n : ℕ} in
/-- Layer m's average of g(h, h', η). -/
def layAvg (Q : RowsK k d n) (σ : ℝ) (m : ℕ) (g : ℝ → ℝ → ℝ → ℝ) : ℝ :=
  (∑ j, g (kH S Q m j) (kH' S Q σ m j) (rEta Q m j)) / n

private lemma polyLip4_of_three {g : ℝ → ℝ → ℝ → ℝ} (hg : PolyLip3 g) : PolyLip4 fun _ x y z => g x y z := by
  obtain ⟨C, hC, q, h⟩ := hg
  refine ⟨C * 3 ^ q * 3, q, fun u u' => ?_⟩
  have hu : ∀ i, |u i| ≤ ‖u‖ := fun i => by simpa using norm_le_pi_norm u i
  have hu' : ∀ i, |u' i| ≤ ‖u'‖ := fun i => by simpa using norm_le_pi_norm u' i
  have hd : ∀ i, |u i - u' i| ≤ ‖u - u'‖ := fun i => by simpa using norm_le_pi_norm (u - u') i
  have h1 : 1 + |u 1| + |u 2| + |u 3| + |u' 1| + |u' 2| + |u' 3| ≤ 3 * (1 + ‖u‖ + ‖u'‖) := by
    linarith [hu 1, hu 2, hu 3, hu' 1, hu' 2, hu' 3, norm_nonneg u, norm_nonneg u']
  have h2 : |u 1 - u' 1| + |u 2 - u' 2| + |u 3 - u' 3| ≤ 3 * ‖u - u'‖ := by
    linarith [hd 1, hd 2, hd 3]
  calc _ ≤ C * (1 + |u 1| + |u 2| + |u 3| + |u' 1| + |u' 2| + |u' 3|) ^ q *
        (|u 1 - u' 1| + |u 2 - u' 2| + |u 3 - u' 3|) := h _ _ _ _ _ _
    _ ≤ C * (3 * (1 + ‖u‖ + ‖u'‖)) ^ q * (3 * ‖u - u'‖) := by gcongr
    _ = _ := by
        rw [mul_pow]
        ring

lemma cvP_layAvg (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) {m : ℕ} (hm : m < k) {g : ℝ → ℝ → ℝ → ℝ}
    (hg : PolyLip3 g) :
    CvP (rowsLaw k d) (fun _ Q => layAvg S Q σ m g) (layInt S σ m (thL S σ m) (FL S σ m) g) :=
  cvP_layAvg4 hS hσ hm (cvP_layer S hS hσ hm) (polyLip4_of_three hg) (P := fun _ _ => 0) (CvP.const 0)

lemma cvP_kOut (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) :
    CvP (rowsLaw k d) (fun n (Q : RowsK k d n) =>
      S.c (Fin.last k, .sigma) * layAvg S Q σ (k - 1) (fun h h' z => z * (S.φ h' - S.φ h)) -
      S.c (Fin.last k, .mu) * σ * ((∑ j, S.dnK (S.φ (kH S Q (k - 1) j) / kSu S Q (k - 1)) *
        S.φ (kH' S Q σ (k - 1) j)) / n))
      (S.c (Fin.last k, .sigma) * cohL S σ - S.c (Fin.last k, .mu) * σ * outTL S σ) := by
  have hk := hS.depth
  have hm : k - 1 < k := by omega
  have hL : LayerCv S σ (k - 1) := cvP_layer S hS hσ hm
  have h1 := cvP_layAvg4 hS hσ hm hL (g := fun _ h h' z => z * (S.φ h' - S.φ h))
    ((PLf.coord 3).mul ((pl_phi2 hS).sub (pl_phi1 hS))) (P := fun _ _ => 0) (CvP.const 0)
  have h2 := cvP_layAvg4 hS hσ hm hL (pl_gD hS 1) (P := fun _ Q => 1 / kSu S Q (k - 1)) (cvP_invSu hS hm)
  have h3 := ((CvP.const (S.c (Fin.last k, .sigma))).mul h1).sub
    (((CvP.const (S.c (Fin.last k, .mu))).mul (CvP.const σ)).mul h2)
  refine CvP.congr_lim ?_ (CvP.congr (fun n Q => ?_) h3)
  · have e2 : (fun (h h' _ : ℝ) => S.dnK (S.φ h / suL S (k - 1)) * S.φ h') =
        fun h h' η => S.dnK (1 * S.φ h * (1 / suL S (k - 1))) * S.φ h' := by
      funext h h' η
      rw [show 1 * S.φ h * (1 / suL S (k - 1)) = S.φ h / suL S (k - 1) by ring]
    simp only [cohL, outTL, e2]
  · have hs : ∑ j, S.dnK (1 * S.φ (kH S Q (k - 1) j) * (1 / kSu S Q (k - 1))) * S.φ (kH' S Q σ (k - 1) j) =
        ∑ j, S.dnK (S.φ (kH S Q (k - 1) j) / kSu S Q (k - 1)) * S.φ (kH' S Q σ (k - 1) j) :=
      Finset.sum_congr rfl fun j _ => by
        rw [show 1 * S.φ (kH S Q (k - 1) j) * (1 / kSu S Q (k - 1)) =
          S.φ (kH S Q (k - 1) j) / kSu S Q (k - 1) by ring]
    simp only [layAvg, hs]

end LlnTarget

end TensorEngine.Soundness
