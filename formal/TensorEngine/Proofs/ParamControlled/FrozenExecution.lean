-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.Mixed
import TensorEngine.Proofs.ParamControlled.Bridge
import TensorEngine.Proofs.Programs.Measurable.Master
import TensorEngine.Proofs.Programs.Degenerate.FrozenLimit
import TensorEngine.Proofs.Programs.NoRank.Zdot

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NoRank

variable {M : ℕ} (p : Spec M)

/-- Frozen execution uses the same weights and the moment-free frozen inputs. -/
abbrev Spec.frozenRows (a n : ℕ) (W : Idx M n → ℝ) :=
  gvarsT p.mat p.tr (xM p.σ (phiFrozen p.mat p.tr p.σ p.φ p.ψ p.K) p.ψ) n a W

lemma frozen_readout (hA : ClassALoc p) {k : ℕ} (hk : k ≤ p.K) :
    FrozenReadout (matsLaw M) (p.frozenRows k) (p.row k) := by
  have hPB (a : ℕ) : NonSmooth.PB (p.frozen a) := by
    by_cases ha : a < p.K
    · have ha' := hA.input a ha
      obtain ⟨δ, hδ, C, q, hC, hb⟩ := ha'.growth
      have hφ : Measurable (fun u => p.φ a (fun b => p.mstar b) u) :=
        ha'.measurable.comp (measurable_const.prodMk measurable_id)
      have heq : p.frozen a = fun u => p.φ a (fun b => p.mstar b) u := by
        funext u
        exact ite_eq_left ha
      rw [heq]
      exact ⟨hφ, C, q, hC, fun u => hb _ u (by simpa only [sub_self, norm_zero] using hδ.le)⟩
    · have heq : p.frozen a = fun _ => 0 := by
        funext u
        exact ite_eq_right ha
      rw [heq]
      exact NonSmooth.PB.const 0
  have hφm (a : ℕ) := (hPB a).1
  have hpoly {s : ℕ} {g : (Fin s → ℝ) → ℝ} (hg : NonSmooth.PB g) :
      Programs.Measurable.PolyBounded g := by
    obtain ⟨_, C, q, _, hb⟩ := hg
    exact ⟨C, q, hb⟩
  have hφ (a : ℕ) := hpoly (hPB a)
  have hc := Programs.Measurable.polyClass (mat := p.mat) (tr := p.tr) (σ := p.σ) (θ := 1) hφm hφ
  have hμ := limLaw_frozen_eq_map_zG p hc hφm hφ hk
  have hz := zG_eq_zRow_ae p hc hφm hφ k hk
  rw [(frozen_star_bridge p hk).2] at hz
  have hzm : AEMeasurable (p.row k) (stdPi k) :=
    (Programs.Measurable.measurable_zRow (mat := p.mat) (tr := p.tr) (σ := p.σ)
      (θ := 1) hφm k).aemeasurable.congr hz.symm
  intro f hf ε hε
  have h := Programs.Measurable.netsor_measurable_master_rate (mat := p.mat) (tr := p.tr)
    (σ := p.σ) hφm hφ hf.1 (hpoly hf) hε
  have hrows (n : ℕ) : Programs.gvarsT p.mat p.tr p.σ p.frozen n k = p.frozenRows k n :=
    Programs.gvarsT_eq_genX p.mat p.tr p.σ p.frozen n k
  rw [hμ, integral_map hzm hf.1.aestronglyMeasurable] at h
  simpa only [ProbRate, hrows] using rateIdeal_invSqRate.null h.invSqRate

/-- An opposite class supplies directions only when its pivots and input growth are controlled. -/
def OppCondition (S : Set ℕ) : Prop :=
  ∀ c < p.K, c ∈ S → ∀ t < c, cls p.mat p.tr t = oppClass p.mat p.tr c →
    (p.pivotStar t ≠ 0 ∨ ProbRate (fun n => matsLaw M n {W | p.pivot n t W ≠ 0})) ∧
    PureGrowth (p.φ t) (fun b => p.mstar b) S

/-- Induction invariant: comparisons to the frozen execution and selected tight moments. -/
def MixedStage (S : Set ℕ) (a : ℕ) : Prop :=
  (∀ b ≤ a, CvI ProbRate (matsLaw M) (p.moment a b) (p.mstar b)) ∧
  RowsClose (matsLaw M) (p.rows a) (p.frozenRows a) ∧ MaskedMomBdd (matsLaw M) S (p.rows a)

end TensorEngine.Programs.GenX.ParamControlled
