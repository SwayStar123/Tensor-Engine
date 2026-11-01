/- The frozen program: every moment in the inputs replaced by its limit value m*_b (`phiFrozen`, `psiFrozen`). The frozen
   program is moment-free (`momentFree_phiFrozen`) and has the SAME limit as the original (`thetaStar_frozen`,
   `zG_frozen`: the limit parameters coincide, since the limit row map reads the moments from the limit parameters,
   which are m*); a program pseudo-Lipschitz in the row at the limit moments freezes to a jointly pseudo-Lipschitz one
   (`jointPL_phiFrozen_of_pl`). Its master theorem is `Frozen.lean` (in probability) and `ProgramsAS/FrozenI.lean`
   (bad events in a rate ideal). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Degenerate.Defs
import TensorEngine.Proofs.Programs.Degenerate.FrozenDefs
import TensorEngine.Proofs.Programs.General.X.Congr
import TensorEngine.Proofs.Programs.General.X.MCalc

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- The frozen nonlinearities (horizon K): the moments replaced by their limit values. -/
def phiFrozen (K : ℕ) : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun a _ u =>
  if a < K then φ a (fun c : Fin a => momStar mat tr σ φ ψ K c) u else 0

lemma momentFree_phiFrozen (K : ℕ) : MomentFree (phiFrozen mat tr σ φ ψ K) := fun _ _ _ _ => rfl

lemma pg_star4_eq {K k b : ℕ} (hb : b < k) :
    pg (thetaStarG mat tr σ φ ψ K k) 4 b b = momStar mat tr σ φ ψ K b :=
  momStar_eq mat tr σ φ ψ hb

/-- The limit moment m*_b as an expectation over the horizon-K limit row map (stage invariance; the marginal of
    N(0, I_K) on the first b coordinates), when its integrand is measurable along the stage-b row map. -/
lemma momStar_full {φ ψ} {K b : ℕ} (hb : b < K)
    (hg : Measurable fun u : Fin b → ℝ => ψ b (fun c : Fin b => momStar mat tr σ φ ψ K c)
      (zG mat tr σ φ b (thetaStarG mat tr σ φ ψ K b) u)) :
    momStar mat tr σ φ ψ K b = ∫ ξ, ψ b (fun c : Fin b => momStar mat tr σ φ ψ K c)
      (fun c : Fin b => zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ (Fin.castLE hb.le c)) ∂(stdPi K) := by
  set g : (Fin b → ℝ) → ℝ := fun u => ψ b (fun c : Fin b => momStar mat tr σ φ ψ K c)
    (zG mat tr σ φ b (thetaStarG mat tr σ φ ψ K b) u)
  have key : ∫ ξ, g (fun i => ξ (Fin.castLE hb.le i)) ∂(stdPi K) = ∫ u, g u ∂(stdPi b) := by
    conv_rhs => rw [← stdPi_map_castLE K b hb.le]
    rw [integral_map (measurable_restrict_castLE hb.le).aemeasurable hg.aestronglyMeasurable]
  have hm : (fun c : Fin b => pg (thetaStarG mat tr σ φ ψ K b) 4 c c) = fun c : Fin b => momStar mat tr σ φ ψ K c :=
    funext fun c => pg_star4_eq mat tr σ φ ψ c.isLt
  simp only [zG_stage mat tr σ φ ψ hb.le]
  refine Eq.trans ?_ key.symm
  show ∫ ξ, ψ b (fun c : Fin b => pg (thetaStarG mat tr σ φ ψ K b) 4 c c) _ ∂(stdPi b) = _
  rw [hm]

/-- The moment integrand of a jointly pseudo-Lipschitz program is measurable along a row map. -/
lemma measurable_psi_zG {φ ψ} (hφ : JointPL φ) (hψ : JointPL ψ) {b : ℕ} (m : Fin b → ℝ) (θ : ParG b) :
    Measurable fun u : Fin b → ℝ => ψ b m (zG mat tr σ φ b θ u) := by
  obtain ⟨L, p, hpl⟩ := hψ b
  have happ : Continuous fun u : Fin b → ℝ => (Fin.append m (zG mat tr σ φ b θ u) : Fin (b + b) → ℝ) := by
    refine continuous_pi fun i => ?_
    refine Fin.addCases (fun a => ?_) (fun a => ?_) i
    · simp only [Fin.append_left]
      exact continuous_const
    · simp only [Fin.append_right]
      exact (continuous_apply a).comp (continuous_zGM mat tr σ hφ θ)
  exact ((hpl.continuous.comp happ).congr fun u => (jointPL_apply (f := ψ) b _ _).symm).measurable

/-! ### The frozen program has the same limit -/

section SameLimit

variable {K : ℕ}

lemma inpM_frozen {m k' a : ℕ} (θ θ' : ParG m) (ha : a < K)
    (h4 : ∀ b < a, pg θ 4 b b = momStar mat tr σ φ ψ K b) (u : Fin k' → ℝ) :
    inpM σ (phiFrozen mat tr σ φ ψ K) θ' k' a u = inpM σ φ θ k' a u := by
  unfold inpM phiFrozen
  split_ifs with h1
  · congr 2
    funext b
    exact (h4 b b.isLt).symm
  · rfl

lemma stG_frozen : ∀ (k : ℕ), k ≤ K → ∀ (θ : ParG k), (∀ b < k, pg θ 4 b b = momStar mat tr σ φ ψ K b) →
    ∀ e, stG mat tr σ (phiFrozen mat tr σ φ ψ K) k θ e = stG mat tr σ φ k θ e
  | 0, _, _, _, _ => funext fun c => c.elim0
  | k + 1, hk, θ, h4, e => by
      have h4' : ∀ b < k, pg (restP θ) 4 b b = momStar mat tr σ φ ψ K b := fun b hb => by
        rw [pg_restP θ 4 hb hb]
        exact h4 b (hb.trans (Nat.lt_succ_self k))
      show Fin.snoc (α := fun _ => Fin 2 → ℝ) (stG mat tr σ (phiFrozen mat tr σ φ ψ K) k (restP θ) (Fin.init e)) _
        = Fin.snoc (α := fun _ => Fin 2 → ℝ) (stG mat tr σ φ k (restP θ) (Fin.init e)) _
      rw [stG_frozen k (Nat.le_of_succ_le hk) (restP θ) h4' (Fin.init e)]
      congr 2
      unfold newD
      rw [inpM_frozen mat tr σ φ ψ θ θ (Nat.lt_of_succ_le hk) (fun b hb => h4 b (hb.trans (Nat.lt_succ_self k)))]

lemma zG_frozen {k : ℕ} (hk : k ≤ K) (θ : ParG k) (h4 : ∀ b < k, pg θ 4 b b = momStar mat tr σ φ ψ K b) :
    zG mat tr σ (phiFrozen mat tr σ φ ψ K) k θ = zG mat tr σ φ k θ := by
  funext e c
  unfold zG
  rw [stG_frozen mat tr σ φ ψ k hk θ h4 e]

lemma gramG_frozen {k : ℕ} (hk : k < K) (θ : ParG k) (h4 : ∀ b < k, pg θ 4 b b = momStar mat tr σ φ ψ K b) :
    gramG mat tr σ (phiFrozen mat tr σ φ ψ K) k θ = gramG mat tr σ φ k θ := by
  funext a b
  unfold gramG
  rw [zG_frozen mat tr σ φ ψ hk.le θ h4]
  have hin : ∀ c u, inpM σ (phiFrozen mat tr σ φ ψ K) θ k c u = inpM σ φ θ k c u := fun c u => by
    by_cases hc : c ≤ k
    · exact inpM_frozen mat tr σ φ ψ θ θ (lt_of_le_of_lt hc hk) (fun b hb => h4 b (lt_of_lt_of_le hb hc)) u
    · unfold inpM
      rw [dif_neg hc, dif_neg hc]
  simp only [hin]

theorem thetaStar_frozen : ∀ k, k ≤ K →
    thetaStarG mat tr σ (phiFrozen mat tr σ φ ψ K) ψ K k = thetaStarG mat tr σ φ ψ K k
  | 0, _ => rfl
  | k + 1, hk => by
      have hkK : k < K := Nat.lt_of_succ_le hk
      have ih := thetaStar_frozen k hkK.le
      set θ := thetaStarG mat tr σ φ ψ K k with hθ
      have h4 : ∀ b < k, pg θ 4 b b = momStar mat tr σ φ ψ K b := fun b hb => pg_star4_eq mat tr σ φ ψ hb
      show growP (thetaStarG mat tr σ (phiFrozen mat tr σ φ ψ K) ψ K k)
          (newRowStar mat tr σ (phiFrozen mat tr σ φ ψ K) ψ K k
            (thetaStarG mat tr σ (phiFrozen mat tr σ φ ψ K) ψ K k))
        = growP θ (newRowStar mat tr σ φ ψ K k θ)
      rw [ih]
      congr 1
      funext t q
      have hz := zG_frozen mat tr σ φ ψ hkK.le θ h4
      have hs := stG_frozen mat tr σ φ ψ k hkK.le θ h4
      have hg := gramG_frozen mat tr σ φ ψ hkK θ h4
      have hi : ∀ u, inpM σ (phiFrozen mat tr σ φ ψ K) θ k k u = inpM σ φ θ k k u := fun u =>
        inpM_frozen mat tr σ φ ψ θ θ hkK h4 u
      fin_cases q <;> simp [newRowStar, hz, hs, hg, hi]

end SameLimit

/-! ### Freezing the moment maps -/

section FrozenPsi

variable {K : ℕ}

/-- The frozen moment maps (horizon K): ψ_b at the limit moments. -/
def psiFrozen (K : ℕ) : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun b _ u =>
  if b ≤ K then ψ b (fun c : Fin b => momStar mat tr σ φ ψ K c) u else 0

lemma thetaStar_psiFrozen {k : ℕ} (hk : k ≤ K) :
    thetaStarG mat tr σ φ (psiFrozen mat tr σ φ ψ K) K k = thetaStarG mat tr σ φ ψ K k :=
  thetaStarG_congr_at mat tr σ K k fun a ha u => ⟨rfl, by
    have hm : (fun b : Fin a => pg (thetaStarG mat tr σ φ ψ K a) 4 b b) = fun b : Fin a => momStar mat tr σ φ ψ K b :=
      funext fun b => pg_star4_eq mat tr σ φ ψ b.isLt
    rw [hm]
    simp only [psiFrozen, if_pos (ha.trans_le hk).le]⟩

lemma momStar_psiFrozen {b : ℕ} (hb : b ≤ K) :
    momStar mat tr σ φ (psiFrozen mat tr σ φ ψ K) K b = momStar mat tr σ φ ψ K b := by
  have hm : (fun c : Fin b => pg (thetaStarG mat tr σ φ ψ K b) 4 c c) = fun c : Fin b => momStar mat tr σ φ ψ K c :=
    funext fun c => pg_star4_eq mat tr σ φ ψ c.isLt
  unfold momStar
  rw [thetaStar_psiFrozen mat tr σ φ ψ hb, hm]
  simp only [psiFrozen, if_pos hb]

lemma phiFrozen_psiFrozen : phiFrozen mat tr σ φ (psiFrozen mat tr σ φ ψ K) K = phiFrozen mat tr σ φ ψ K := by
  funext a m u
  unfold phiFrozen
  split_ifs with ha
  · simp only [momStar_psiFrozen mat tr σ φ ψ (Nat.lt_trans (Fin.isLt _) ha).le]
  · rfl

end FrozenPsi

variable {φ ψ}

/-! ### Jointly pseudo-Lipschitz frozen programs -/

/-- A map pseudo-Lipschitz in the row where it is not 0, and independent of the moments, is jointly
    pseudo-Lipschitz. -/
lemma jointPL_of_pl {P : ℕ → Prop} [DecidablePred P] {g : (k : ℕ) → (Fin k → ℝ) → ℝ}
    (h : ∀ a, P a → ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (g a) L p) :
    JointPL fun a (_ : Fin a → ℝ) u => if P a then g a u else 0 := by
  intro a
  by_cases ha : P a
  · obtain ⟨L, p, h⟩ := h a ha
    have : Plx fun v : Fin (a + a) → ℝ => g a (fun c => v (Fin.natAdd a c)) :=
      LocPL.comp_pl h (F := fun c _ v => v (Fin.natAdd a c)) fun c => plx_coord _
    obtain ⟨L', p', h'⟩ := this.pl
    exact ⟨L', p', fun u v => by simpa only [jointPL_apply, if_pos ha] using h' u v⟩
  · exact ⟨0, 0, fun u v => by simp [ha]⟩

/-- A program pseudo-Lipschitz in the row at the limit moments freezes to a jointly pseudo-Lipschitz program. -/
lemma jointPL_phiFrozen_of_pl {K : ℕ}
    (h : ∀ a < K, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ a (fun c : Fin a => momStar mat tr σ φ ψ K c)) L p) :
    JointPL (phiFrozen mat tr σ φ ψ K) :=
  jointPL_of_pl (P := (· < K)) h

lemma jointPL_phiFrozen {K : ℕ} (hφS : ∀ k < K, MsStab (φ k) (fun c : Fin k => momStar mat tr σ φ ψ K c)) :
    JointPL (phiFrozen mat tr σ φ ψ K) :=
  jointPL_phiFrozen_of_pl mat tr σ fun a ha => (hφS a ha).1

/-- A jointly pseudo-Lipschitz φ is pseudo-Lipschitz in the row at fixed moments. -/
lemma JointPL.pl_moments (hφ : JointPL φ) (a : ℕ) (m : Fin a → ℝ) : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ a m) L p := by
  obtain ⟨L, p, h⟩ := hφ a
  have hF : ∀ j : Fin (a + a), LocPL (fun (_ : ℝ) (u : Fin a → ℝ) => (Fin.append m u : Fin (a + a) → ℝ) j) 0 := by
    intro j
    refine Fin.addCases (fun b => ?_) (fun c => ?_) j
    · simp only [Fin.append_left]
      exact LocPL.const _
    · simp only [Fin.append_right]
      exact plx_coord _
  obtain ⟨L', p', h'⟩ := (LocPL.comp_pl h hF).pl_at
  exact ⟨L', p', fun u v => by simpa only [Fin.append_left, Fin.append_right] using h' u v⟩

/-- A jointly pseudo-Lipschitz φ freezes to a jointly pseudo-Lipschitz program. -/
lemma jointPL_phiFrozen_of {K : ℕ} (hφ : JointPL φ) : JointPL (phiFrozen mat tr σ φ ψ K) :=
  jointPL_phiFrozen_of_pl mat tr σ fun a _ => hφ.pl_moments a _
end TensorEngine.Programs.GenX
