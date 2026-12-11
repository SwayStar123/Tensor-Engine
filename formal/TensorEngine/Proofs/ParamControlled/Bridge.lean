import TensorEngine.Proofs.ParamControlled.Defs
import TensorEngine.Proofs.Programs.Degenerate.Bridge
import TensorEngine.Proofs.Programs.Degenerate.FrozenLimit
import TensorEngine.Proofs.Programs.Measurable.IdentifyRow
import TensorEngine.Proofs.Programs.Measurable.TestClass

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

variable {M : ℕ} (p : Spec M)

/-- Frozen nonlinearity in the four-slot syntax. -/
def Spec.frozen (a : ℕ) (u : Fin a → ℝ) : ℝ :=
  phiFrozen p.mat p.tr p.σ p.φ p.ψ p.K a 0 u

/-- Four-slot star row of the frozen program. -/
abbrev Spec.frozenRow (k : ℕ) :=
  Programs.zG p.mat p.tr p.σ p.frozen k (Programs.thetaStarG p.mat p.tr p.σ p.frozen p.K k)

/-- Adjoining an arbitrary moment slot does not change the first four slots of moment-free inputs. -/
lemma rel_thetaStarG_gen {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}
    (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K k : ℕ) :
    RelP (Programs.thetaStarG p.mat p.tr p.σ φ K k)
      (thetaStarG p.mat p.tr p.σ (phiMF φ) ψ K k) := by
  sorry

lemma phiMF_frozen : phiMF p.frozen = phiFrozen p.mat p.tr p.σ p.φ p.ψ p.K := by
  funext a m u
  rfl

/-- P447b Lemma 3.3a(1): both the parameter bridge and the pointwise row bridge. -/
theorem frozen_star_bridge {k : ℕ} (hk : k ≤ p.K) :
    RelP (Programs.thetaStarG p.mat p.tr p.σ p.frozen p.K k) (p.star k) ∧
    p.frozenRow k = p.row k := by
  have hr := rel_thetaStarG_gen p (φ := p.frozen) p.ψ p.K k
  have hz := fun e => zG_rel (mat := p.mat) (tr := p.tr) (σ := p.σ) (φ := p.frozen) hr e
  rw [phiMF_frozen p, thetaStar_frozen p.mat p.tr p.σ p.φ p.ψ (K := p.K) k hk] at hr hz
  exact ⟨hr, funext fun e => (hz e).trans
    (congrFun (zG_frozen p.mat p.tr p.σ p.φ p.ψ hk (p.star k)
      (fun b hb => pg_star4_eq p.mat p.tr p.σ p.φ p.ψ hb)) e)⟩

/-- The last-coordinate calculation uses Gram identification and equality of adjoints in the opposite span. -/
lemma frozen_last_eq_zRow {T : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : Programs.Measurable.TestClass p.mat p.tr p.σ p.frozen 1 T) (hφ : ∀ a, Measurable (p.frozen a))
    (hφT : ∀ a, T a (p.frozen a)) {k : ℕ} (hk : k < p.K)
    (ih : p.frozenRow k =ᵐ[stdPi k] Programs.Measurable.zRow p.mat p.tr p.σ p.frozen 1 k) :
    (fun e => p.frozenRow (k + 1) e (Fin.last k)) =ᵐ[stdPi (k+1)]
      fun e => Programs.Measurable.zRow p.mat p.tr p.σ p.frozen 1 (k + 1) e (Fin.last k) := by
  sorry

/-- Assemble the previous rows via stdPi_map_init and ae_of_ae_map. -/
lemma frozen_snoc_ae {k : ℕ} (hk : k < p.K)
    (h : p.frozenRow k =ᵐ[stdPi k] Programs.Measurable.zRow p.mat p.tr p.σ p.frozen 1 k)
    (hl : (fun e => p.frozenRow (k+1) e (Fin.last k)) =ᵐ[stdPi (k+1)]
      fun e => Programs.Measurable.zRow p.mat p.tr p.σ p.frozen 1 (k+1) e (Fin.last k)) :
    p.frozenRow (k+1) =ᵐ[stdPi (k+1)] Programs.Measurable.zRow p.mat p.tr p.σ p.frozen 1 (k+1) := by
  sorry

/-- P447b Lemma 3.3a(2), equality of the Gaussian row maps almost everywhere. -/
theorem zG_eq_zRow_ae {T : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : Programs.Measurable.TestClass p.mat p.tr p.σ p.frozen 1 T) (hφ : ∀ a, Measurable (p.frozen a))
    (hφT : ∀ a, T a (p.frozen a)) : ∀ k ≤ p.K,
    p.frozenRow k =ᵐ[stdPi k] Programs.Measurable.zRow p.mat p.tr p.σ p.frozen 1 k := by
  intro k hk
  induction k with
  | zero => exact Filter.Eventually.of_forall fun _ => funext fun i => i.elim0
  | succ k ih =>
    have h := ih (Nat.le_of_succ_le hk)
    exact frozen_snoc_ae p hk h (frozen_last_eq_zRow p hT hφ hφT hk h)

/-- Borel frozen nonlinearities give a measurable four-slot row map. -/
lemma measurable_frozenRow (hφ : ∀ a, Measurable (p.frozen a)) (k : ℕ) :
    Measurable (p.frozenRow k) := by
  sorry

/-- P447b Lemma 3.3a(2), law identification for a frozen program admitting a TestClass. -/
theorem limLaw_frozen_eq_map_zG {T : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : Programs.Measurable.TestClass p.mat p.tr p.σ p.frozen 1 T) (hφ : ∀ a, Measurable (p.frozen a))
    (hφT : ∀ a, T a (p.frozen a)) {k : ℕ} (hk : k ≤ p.K) :
    Programs.Measurable.limLaw p.mat p.tr p.σ p.frozen 1 k = (stdPi k).map (p.row k) := by
  rw [Programs.Measurable.limLaw_eq_map_zRow (mat := p.mat) (tr := p.tr) (σ := p.σ) (φ := p.frozen) (θ := 1) hφ,
    ← (frozen_star_bridge p hk).2]
  exact Measure.map_congr (zG_eq_zRow_ae p hT hφ hφT k hk).symm

#print axioms frozen_star_bridge
#print axioms zG_eq_zRow_ae
#print axioms limLaw_frozen_eq_map_zG

end TensorEngine.Programs.GenX.ParamControlled
