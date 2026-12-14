/- A test independent of the parameter, read through the fitted chain: its empirical average of one class is its
   population average up to the summed local errors and the parameter distance of the sample to the cube centre. -/
import TensorEngine.Proofs.DyckTracking.FitCube
import TensorEngine.Proofs.DyckTracking.FitTest

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k p : ℕ} {R : ℝ} {U : Usage C M}

namespace FitData

variable (D : FitData U p)

/-- The chain laws of the fitted chain are probability measures at every parameter of the cube. -/
lemma isProbability (h : Admissible U K) (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ n, 1 ≤ D.ρ n)
    (hρ : ∀ n, size U K n ≤ D.ρ n) (hB : ∀ j, 0 ≤ D.B j) (H : Population U id D.ρ K) {k : ℕ} (hk : k ≤ K)
    (n : PosProfile C) {x : Param p} (hx : inside x) : IsProbabilityMeasure (chainLaw D.Mn D.Sd k n x) :=
  isProbability_chainLaw n k fun j hj => ((D.psteps h htt h1 hρ hB H K le_rfl j (hj.trans_le hk)).bounds n hx).1

/-- A test free of the parameter and reading class `a`, through the fitted chain at a sample matching the cube. -/
theorem const_test_close (h : Admissible U K) (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ n, 1 ≤ D.ρ n)
    (hρ : ∀ n, size U K n ≤ D.ρ n) (hB : ∀ j, 0 ≤ D.B j) (H : Population U id D.ρ K) (hk : k ≤ K) (q : ℕ) (a : C)
    (κ0 : Fin p) :
    ∃ (B B₁ : ℝ) (c c₁ : ℕ) (r : ℕ → ℕ), 0 ≤ B ∧ 0 ≤ B₁ ∧ ∀ (n : PosProfile C) (A : ℝ) (w : ℕ → ℝ) (f : Row k → ℝ),
      Osc A q w f → (∀ j < k, U.skeleton.outputClass j ≠ a → w j = 0) →
      ∃ (G : ∀ j, Row j → Jet p) (v : ℕ → Mask p → ℕ → ℝ),
        (∀ j ≤ k, POsc (A * B₁ * D.ρ n ^ c₁) (r j) (v j) (G j)) ∧
        (∀ j ≤ k, ∀ a' y, inside y → Reads U a fun u => G j u a' y) ∧
        ∀ (x : Sample U K R k), x.i.val = n → ∀ (thr ε : ℕ → ℝ) (z : Param p) (d : ℝ), inside z →
          (∀ j, |z j - 1 / 2| ≤ d) → Matches D.tt D.Mn D.Sd z x → LocalGood a D.tt G thr ε x →
          (∀ j, 0 ≤ thr j + ε j) →
          |emp x a f - pop x.i f| ≤ ∑ j ∈ range k, (thr j + ε j) + p * (A * B * D.ρ n ^ c) * d := by
  have hs := D.psteps h htt h1 hρ hB H K le_rfl
  obtain ⟨B, B₁, c, c₁, r, hB0, hB1, T⟩ := test_close (R := R) (Λ := chainLaw D.Mn D.Sd) (bw := fitWeights U id profFloor)
    h hk htt h1 (fun j hj => hs j (hj.trans_le hk))
    (fun j hj n x hx => D.isProbability h htt h1 hρ hB H (hj.trans hk) n hx) (fun n x => by
      rw [chainLaw, Subsingleton.elim (0 : Row 0) Fin.elim0])
    (fun n k' j hj => floorSpan_class U hj) q a
  refine ⟨B, B₁, c, c₁, r, hB0, hB1, fun n A w f hf hw => ?_⟩
  have hF := (hf.affine κ0 1 0)
  have e : A * (|(1 : ℝ)| + |(0 : ℝ)|) = A := by simp
  rw [e] at hF
  obtain ⟨G, v, -, hG, hR, T'⟩ := T n A (fun _ => w) _ hF (fun _ j hj hc => hw j hj hc)
  refine ⟨G, v, hG, hR, fun x hx thr ε z d hz hd hm hg hη => ?_⟩
  have hc := chain_centre D h htt hk (fun j hj => H.steps j (hj.trans_le hk)) n
  have := T' x hx thr ε z (fun _ => 1 / 2) d hz (fun _ => ⟨by norm_num, by norm_num⟩) hm hd hg hη
  simp only [affJ_base, zero_mul, add_zero, mul_one] at this
  rw [hc] at this
  subst hx
  exact this

end FitData

end TensorEngine.DyckTracking
