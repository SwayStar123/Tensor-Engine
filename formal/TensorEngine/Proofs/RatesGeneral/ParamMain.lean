/- **The empirical parameters converge with explicit tail constants** (`thetaHat_cvr`): induction over the
   instructions with `param_step`, the pivot of use k (`pivot_cvr_last`, from the parameters θ̂'' = old parameters
   plus the off-diagonal row, whose tail constants come from the Cholesky entries). -/
import TensorEngine.Proofs.RatesGeneral.Diag
import TensorEngine.Proofs.RatesGeneral.ParamStep

open MeasureTheory

noncomputable section

namespace TensorEngine.RatesGen

open TensorEngine.Programs.GenX
open TensorEngine.Programs (cls oppClass usedLater cholRec cholRec_lt_ne initCol)

/-- `rDiag` grows with the width m. -/
lemma rDiag_mono_left {m m' : ℕ} (c : QC) {R0 : RC} (lam : ℝ) (hm : m ≤ m') (hA : 0 ≤ R0.A) :
    (rDiag m c R0 lam).Le (rDiag m' c R0 lam) := by
  have h1 := gm_mono_left (2 * c.p) hm
  have h2 := gm_mono_left (4 * c.g) hm
  have h3 := gm_mono_left (4 * c.p) hm
  unfold rDiag
  refine ⟨?_, ?_⟩
  · dsimp only
    gcongr
  · dsimp only
    gcongr

section Main

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
  {K : ℕ} {cφ cψ : ℕ → QC} {lam Θ : ℝ} {cm : ℕ}
  (hφ : PhiReg φ cφ Θ K) (hlam : 0 < lam)
  (hpiv : ∀ u < K, PivotOK lam (cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u)
    (usedLater mat K u))
  (hΘ0 : 0 ≤ Θ) (hΘ : ∀ s t q, |thetaStarG mat tr σ φ ψ K K s t q| ≤ Θ)
  (hcont : GramCont mat tr σ φ ψ K K)
  (hcm : ∀ k < K, ((Finset.range K).filter fun u => cls mat tr u = cls mat tr k).card ≤ cm)
  (hrk : ∀ k < K, rk (cls mat tr) k + 1 ≤ cm) {k : ℕ} (hk : k < K)
  (ih : CvR (fun n => Limits.weightLaw n k)
    (fun _ E => ‖thetaHatG mat tr σ φ ψ K k E - thetaStarG mat tr σ φ ψ K k‖) 0 (rPar σ cφ cψ lam Θ cm k))

include hφ hlam hpiv hΘ0 hΘ hcont hcm hrk hk ih

/-- ‖θ̂'' − θ*''‖ (the old parameters and the off-diagonal row of Cholesky entries): the old norm and the entries
    of the row. -/
lemma off_row_cvr :
    CvR (fun n => Limits.weightLaw n k)
      (fun _ E => ‖thetaOff (thetaHatG mat tr σ φ ψ K k E) (cholRec (cls mat tr)
          (empGramM σ φ (thetaHatG mat tr σ φ ψ K k E)
            (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i))) k)
        - thetaOff (thetaStarG mat tr σ φ ψ K k)
            (cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k)‖) 0
      (rUnion (rPar σ cφ cψ lam Θ cm k) (rScale (min k cm)
        (rChol (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) lam Θ (min (k + 1) cm)))) := by
  classical
  have hR := rPar_nonneg σ cφ cψ lam Θ cm k
  have hL := rChol_nonneg (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) lam Θ (min (k + 1) cm)
  let x : Fin 5 → RC := ![rChol (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) lam Θ (min (k + 1) cm),
    ⟨0, 0⟩, ⟨0, 0⟩, ⟨0, 0⟩, ⟨0, 0⟩]
  have hx : ∀ q, (x q).Nn := by
    intro q
    rcases fin5_cases q with rfl | rfl | rfl | rfl | rfl
    · exact hL
    all_goals exact ⟨le_rfl, le_rfl⟩
  let P : Fin 5 → Fin (k + 1) → Prop := fun q t => q = 0 ∧ (t : ℕ) < k ∧ cls mat tr t = cls mat tr k
  have hcard : (Finset.univ.filter (P 0)).card ≤ min k cm := by
    refine le_min ?_ ?_
    · refine le_trans (Finset.card_le_card_of_injOn (fun t : Fin (k + 1) => (t : ℕ)) ?_ ?_) (Finset.card_range k).le
      · intro t ht
        simp only [Finset.coe_filter, Finset.mem_univ, true_and, Set.mem_setOf_eq, P] at ht
        simp [ht.1]
      · intro a _ b _ hab
        exact Fin.ext hab
    · refine le_trans (Finset.card_le_card_of_injOn (fun t : Fin (k + 1) => (t : ℕ)) ?_ ?_) (hcm k hk)
      · intro t ht
        simp only [Finset.coe_filter, Finset.mem_univ, true_and, Set.mem_setOf_eq, P] at ht
        simp only [Finset.coe_filter, Finset.mem_range, Set.mem_setOf_eq]
        exact ⟨lt_trans ht.1 hk, ht.2⟩
      · intro a _ b _ hab
        exact Fin.ext hab
  have hempty : ∀ q : Fin 5, q ≠ 0 → ∀ b : ℕ, (Finset.univ.filter (P q)).card ≤ b := fun q hq b => by
    rw [Finset.filter_false_of_mem (fun t _ h => hq h.1)]
    simp
  have h := CvR.union_norm (μ := fun n => Limits.weightLaw n k) (θ := fun n E => thetaHatG mat tr σ φ ψ K k E)
    (θ₀ := thetaStarG mat tr σ φ ψ K k)
    (r := fun n E => fun (t : Fin (k + 1)) (q : Fin 5) => if q = 0 ∧ (t : ℕ) < k then
      cholRec (cls mat tr) (gamN mat tr σ φ ψ K k E) k t else 0)
    (r₀ := fun (t : Fin (k + 1)) (q : Fin 5) => if q = 0 ∧ (t : ℕ) < k then
      cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k t else 0)
    (x := x) (m := min k cm) P hR hx ih ?_ ?_ hcard (hempty 1 (by decide) _) (hempty 2 (by decide) _)
    (hempty 3 (by decide) _) (hempty 4 (by decide) _)
  · refine h.mono ?_ ?_
    · simp [rUnion, rScale, x]
    · simp [rUnion, rScale, x]
  · intro q t hP
    obtain ⟨rfl, ht, -⟩ := hP
    simp only [true_and, ht, if_true]
    exact chol_lt hφ hlam hpiv hΘ0 hΘ hcont hcm hrk hk ih ht
  · intro q t hP n E
    by_cases hq : q = 0 ∧ (t : ℕ) < k
    · have hne : cls mat tr t ≠ cls mat tr k := fun h => hP ⟨hq.1, hq.2, h⟩
      simp only [if_pos hq]
      rw [cholRec_lt_ne _ _ hq.2 hne, cholRec_lt_ne _ _ hq.2 hne]
    · simp only [if_neg hq]

/-- The empirical pivot of use k (limit 0 or ≥ lam) has the tail constants `rDiag`. -/
lemma diag_slot :
    CvR (fun n => Limits.weightLaw n (k + 1)) (fun _ E => cholRec (cls mat tr) (gamK mat tr σ φ ψ K k E) k k)
      (cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k)
      (rDiag (k + 1) (qRes σ cφ Θ cm k (qSt σ cφ Θ cm k))
        (rUnion (rPar σ cφ cψ lam Θ cm k) (rScale (min k cm)
          (rChol (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) lam Θ (min (k + 1) cm)))) lam) := by
  have hR := rPar_nonneg σ cφ cψ lam Θ cm k
  have hL := rChol_nonneg (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) lam Θ (min (k + 1) cm)
  have hR0 : (rUnion (rPar σ cφ cψ lam Θ cm k) (rScale (min k cm)
      (rChol (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) lam Θ (min (k + 1) cm)))).Nn :=
    ⟨add_nonneg hR.1 (rScale_nonneg _ hL).1, add_nonneg hR.2 (rScale_nonneg _ hL).2⟩
  have hprev : ∀ s < k, cls mat tr s = cls mat tr k →
      cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) s s ≠ 0 := fun s hs hc =>
    (hlam.trans_le (pivot_ge hcont hpiv hk s hs hc)).ne'
  have h := pivot_cvr_last hlam hφ hΘ hcm hk hprev (hpiv k hk).2 hR0
    (off_row_cvr hφ hlam hpiv hΘ0 hΘ hcont hcm hrk hk ih)
  have hm := rDiag_mono_left (qRes σ cφ Θ cm k (qSt σ cφ Θ cm k)) lam (Nat.le_succ k) hR0.1
  exact (cvr_init h).mono hm.1 hm.2

end Main

/-- **The empirical parameters converge with tail constants `rPar`.** For every k ≤ K, ‖θ̂_k − θ*_k‖ (sup norm of
    `GenX.thetaHatG` against `GenX.thetaStarG`, every entry including the moments) has tail constants `rPar k`:
    `param_step` per instruction, with `pivot_cvr_last` for the diagonal pivot. -/
theorem thetaHat_cvr {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {K : ℕ} {cφ cψ : ℕ → QC} {lam Θ : ℝ}
    (hφ : PhiReg φ cφ Θ K) (hψ : PhiReg ψ cψ Θ K) (hlam : 0 < lam)
    (hpiv : ∀ u < K, PivotOK lam (cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u)
      (usedLater mat K u))
    (hΘ : ∀ s t q, |thetaStarG mat tr σ φ ψ K K s t q| ≤ Θ) :
    ∀ k ≤ K, CvR (fun n => Limits.weightLaw n k)
      (fun _ E => ‖thetaHatG mat tr σ φ ψ K k E - thetaStarG mat tr σ φ ψ K k‖) 0
      (rPar σ cφ cψ lam Θ (cMax (cls mat tr) K) k)
  | 0, _ => by
    refine (CvR.const (μ := fun n => Limits.weightLaw n 0) 0).congr (fun n E => ?_)
    show (0 : ℝ) = _
    rw [Subsingleton.elim (thetaHatG mat tr σ φ ψ K 0 E - thetaStarG mat tr σ φ ψ K 0) 0, norm_zero]
  | k + 1, hk => by
    have hkK : k < K := Nat.lt_of_succ_le hk
    have hK0 : 0 < K := by omega
    have hΘ0 : 0 ≤ Θ := (abs_nonneg _).trans (hΘ ⟨0, hK0⟩ ⟨0, hK0⟩ 0)
    have ih := thetaHat_cvr hφ hψ hlam hpiv hΘ k hkK.le
    have hcont := gramCont_of_phiReg mat tr σ φ ψ hφ hΘ0 hΘ
    have hcm : ∀ k < K, ((Finset.range K).filter fun u => cls mat tr u = cls mat tr k).card
        ≤ cMax (cls mat tr) K := fun k hk => card_le_cMax mat tr hk
    have hrk : ∀ k < K, rk (cls mat tr) k + 1 ≤ cMax (cls mat tr) K := fun k hk => rk_succ_le_cMax _ hk
    exact param_step hφ hψ hlam hpiv hΘ0 hΘ hcont hcm hrk hkK ih
      (diag_slot hφ hlam hpiv hΘ0 hΘ hcont hcm hrk hkK ih)

end TensorEngine.RatesGen
