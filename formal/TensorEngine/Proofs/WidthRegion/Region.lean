import TensorEngine.Proofs.WidthRegion.ProgramMiss

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.WidthRegion

variable {a b : ℕ → ℕ}

/-- Every fixed polynomial test tracks at every polynomial rate on the program. -/
def TwoUseFast (a b : ℕ → ℕ) (ha : ∀ j, 0 < a j) (hb : ∀ j, 0 < b j) : Prop :=
  ∀ h f v : ℝ → ℝ, PolyBdd h → PolyBdd f → PolyBdd v → ∀ ε : ℝ, 0 < ε →
    FastRate (fun j => min (a j) (b j)) (fun j => programMiss h (widthProfile ha hb j) 0 f ε) ∧
    FastRate (fun j => min (a j) (b j)) (fun j => programMiss h (widthProfile ha hb j) 1 v ε)

/-- Every fixed polynomial test tracks in probability on the program. -/
def TwoUseProb (a b : ℕ → ℕ) (ha : ∀ j, 0 < a j) (hb : ∀ j, 0 < b j) : Prop :=
  ∀ h f v : ℝ → ℝ, PolyBdd h → PolyBdd f → PolyBdd v → ∀ ε : ℝ, 0 < ε →
    Tendsto (fun j => programMiss h (widthProfile ha hb j) 0 f ε) atTop (𝓝 0) ∧
    Tendsto (fun j => programMiss h (widthProfile ha hb j) 1 v ε) atTop (𝓝 0)

lemma polyBdd_hSign : PolyBdd hSign :=
  ⟨measurable_hSign, 1, 0, fun t => by
    unfold hSign
    split_ifs <;> simp⟩

lemma polyBdd_pow (k : ℕ) : PolyBdd (fun x : ℝ => x ^ k) :=
  ⟨by fun_prop, 1, k, fun t => by simp [abs_pow]⟩

lemma polyBdd_zero : PolyBdd (fun _ : ℝ => (0 : ℝ)) := ⟨measurable_const, 0, 0, fun t => by simp⟩

/-- The width region on the program: polynomial-rate tracking, tracking in probability and
log(1 + γ) = o(log ν) coincide. -/
theorem width_region (ha : ∀ j, 0 < a j) (hb : ∀ j, 0 < b j)
    (hν : Tendsto (fun j => min (a j) (b j)) atTop atTop) :
    List.TFAE [TwoUseFast a b ha hb, TwoUseProb a b ha hb,
      Tendsto (fun j => regionRatio (a j) (b j)) atTop (𝓝 0)] := by
  tfae_have 1 → 2 := fun hf h f v hh hfm hv ε hε =>
    ⟨tendsto_of_fastRate hν (hf h f v hh hfm hv ε hε).1, tendsto_of_fastRate hν (hf h f v hh hfm hv ε hε).2⟩
  tfae_have 2 → 3 := fun hp =>
    width_necessity ha hb hν fun n => by
      have := (hp hSign _ _ polyBdd_hSign polyBdd_zero (polyBdd_pow (n + 2)) 1 one_pos).2
      exact this.congr fun j => programMiss_one (widthProfile ha hb j) measurable_hSign (polyBdd_pow (n + 2)).1 1
  tfae_have 3 → 1 := fun hr h f v hh hfm hv ε hε => by
    refine ⟨?_, ?_⟩
    · have := classA_fast ha hb hfm hε
      rwa [show (fun j => programMiss h (widthProfile ha hb j) 0 f ε) = fun j => missA (a j) (b j) f ε from
        funext fun j => programMiss_zero (widthProfile ha hb j) hh.1 hfm.1 ε]
    · have := classB_fast ha hb hν hr hh hv hε
      rwa [show (fun j => programMiss h (widthProfile ha hb j) 1 v ε) = fun j => missB (a j) (b j) h v ε from
        funext fun j => programMiss_one (widthProfile ha hb j) hh.1 hv.1 ε]
  tfae_finish

end TensorEngine.WidthRegion
