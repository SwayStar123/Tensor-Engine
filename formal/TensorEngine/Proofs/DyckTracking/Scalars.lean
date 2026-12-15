/- Empirical scalars of a Dyck stage sample against the population scalars of its profile. -/
import TensorEngine.Proofs.DyckTracking.High

open MeasureTheory ProbabilityTheory Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ} {R : WithTop ℝ} {U : Usage C M L}

/-- The empirical scalars of the sample's rows. -/
def thetaHat (x : Sample U K R k) : Row L := U.skeleton.scalarsWith x.i.val (fun _ => none) (rows x)

lemma thetaHat_zero {U : Usage C M 0} (x : Sample U K R k) : thetaHat x = 0 := Subsingleton.elim _ _

lemma thetaStar_zero {U : Usage C M 0} (n : PosProfile C) (k : ℕ) : thetaStar U n k = 0 := Subsingleton.elim _ _

/-- The error of an empirical scalar against its population value. -/
def θerr (x : Sample U K R k) (ℓ : Fin L) : ℝ := |thetaHat x ℓ - thetaStar U x.i.val k ℓ|

/-- The executed scalars of a sample are within `ε` of the population scalars. -/
def ThetaRecord (ε : ℝ) (x : Sample U K R k) : Prop := ∀ ℓ, U.skeleton.time ℓ ≤ k → θerr x ℓ ≤ ε

/-- A moment scalar is the population average of its function at the earlier scalars. -/
lemma thetaStar_moment (i : Region U K R) {ℓ : Fin L} {ψ} (hs : U.skeleton.scalar ℓ = .moment ψ)
    (hℓ : U.skeleton.time ℓ = k) :
    thetaStar U i.val k ℓ = pop i fun u =>
      ψ (GenX.restrRow hℓ.le (U.skeleton.mask (U.skeleton.momentClass ℓ) u), prior ℓ (thetaStar U i.val k)) := by
  have h := windowPopulation_instruction (moving U i.val) ℓ hℓ
  simp only [hs] at h
  exact h

/-- A population map scalar is its function at the earlier population scalars. -/
lemma thetaStar_map (n : PosProfile C) {ℓ : Fin L} {Φ} (hs : U.skeleton.scalar ℓ = .map Φ)
    (hℓ : U.skeleton.time ℓ = k) : thetaStar U n k ℓ = Φ (prior ℓ (thetaStar U n k)) := by
  have h := windowPopulation_instruction (moving U n) ℓ hℓ
  simp only [hs] at h
  exact h

/-- A moment scalar is the empirical average of its function at the earlier scalars. -/
lemma thetaHat_moment (x : Sample U K R k) {ℓ : Fin L} {ψ} (hs : U.skeleton.scalar ℓ = .moment ψ)
    (hℓ : U.skeleton.time ℓ ≤ k) :
    thetaHat x ℓ = emp x (U.skeleton.momentClass ℓ) fun u =>
      ψ (GenX.restrRow hℓ (U.skeleton.mask (U.skeleton.momentClass ℓ) u), prior ℓ (thetaHat x)) := by
  have h := sampleFold_instruction (P := U.skeleton.toProgram) (fun j => x.i.val.val (U.skeleton.momentClass j))
    (fun j => U.skeleton.mask (U.skeleton.momentClass j)) (fun _ => none) (rows x) ℓ hℓ
  simp only [hs] at h
  exact h

/-- An empirical map scalar is its function at the earlier empirical scalars. -/
lemma thetaHat_map (x : Sample U K R k) {ℓ : Fin L} {Φ} (hs : U.skeleton.scalar ℓ = .map Φ)
    (hℓ : U.skeleton.time ℓ ≤ k) : thetaHat x ℓ = Φ (prior ℓ (thetaHat x)) := by
  have h := sampleFold_instruction (P := U.skeleton.toProgram) (fun j => x.i.val.val (U.skeleton.momentClass j))
    (fun j => U.skeleton.mask (U.skeleton.momentClass j)) (fun _ => none) (rows x) ℓ hℓ
  simp only [hs] at h
  exact h

/-- Executed scalars are never overwritten by extending the sample. -/
lemma thetaHat_prev (x : Sample U K R (k+1)) {ℓ : Fin L} (hℓ : U.skeleton.time ℓ ≤ k) :
    thetaHat x ℓ = thetaHat x.prev ℓ := by
  have hrows (j) : rows x.prev j = Fin.init (rows x j) :=
    (congrFun (family_resampled_init (P := U.skeleton) (v := .input) (WindowFamily.fixed (L := L) ⊤)
      x.i.val x.e) j).symm
  suffices H : ∀ m (j : Fin L), j.val = m → U.skeleton.time j ≤ k → thetaHat x j = thetaHat x.prev j from
    H _ ℓ rfl hℓ
  intro m
  induction m using Nat.strong_induction_on with | _ m ih =>
  intro j hj hjk
  have hprior : prior j (thetaHat x) = prior j (thetaHat x.prev) := by
    funext i
    exact ih i.val (hj ▸ i.isLt) (Fin.castLT i (i.isLt.trans j.isLt)) rfl
      ((U.skeleton.ordered (Fin.le_def.mpr i.isLt.le)).trans hjk)
  cases hs : U.skeleton.scalar j with
  | map Φ => rw [thetaHat_map x hs (hjk.trans k.le_succ), thetaHat_map x.prev hs hjk, hprior]
  | moment ψ =>
    rw [thetaHat_moment x hs (hjk.trans k.le_succ), thetaHat_moment x.prev hs hjk, hprior]
    refine winAvg_congr _ fun j' _ => congrArg ψ (Prod.ext ?_ rfl)
    rw [hrows j']
    funext i
    simp [VarDim.Program.mask, GenX.restrRow, Fin.init]

lemma ThetaRecord.mono {ε ε' : ℝ} {x : Sample U K R k} (h : ThetaRecord ε x) (he : ε ≤ ε') : ThetaRecord ε' x :=
  fun ℓ hℓ => (h ℓ hℓ).trans he

/-- The scalar record of a sample gives that of its prefix. -/
lemma ThetaRecord.prev {ε : ℝ} {x : Sample U K R (k+1)} (h : ThetaRecord ε x) : ThetaRecord ε x.prev := fun ℓ hℓ => by
  have e : thetaStar U x.i.val (k + 1) ℓ = thetaStar U x.i.val k ℓ :=
    windowPopulation_slot_preserved (moving U x.i.val) k.le_succ ℓ hℓ
  have := h ℓ (hℓ.trans k.le_succ)
  rwa [θerr, thetaHat_prev x hℓ, e] at this

end TensorEngine.DyckTracking
