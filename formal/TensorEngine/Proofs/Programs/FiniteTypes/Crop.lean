/- Exact finite-shape crop identities. Both orientations reuse the same square matrix;
   the original source dimension supplies the normalization, including after transposing. -/
import TensorEngine.Proofs.Blocks.Law

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.FiniteTypes

/-- Extension of a vector by zero along an injective coordinate map. -/
def pad {d N : ℕ} (e : Fin d ↪ Fin N) (x : Fin d → ℝ) (i : Fin N) : ℝ :=
  ∑ j, if e j = i then x j else 0

lemma pad_apply {d N : ℕ} (e : Fin d ↪ Fin N) (x : Fin d → ℝ) (j : Fin d) :
    pad e x (e j) = x j := by simp [pad, e.injective.eq_iff]

lemma sum_mul_pad {d N : ℕ} (e : Fin d ↪ Fin N) (x : Fin d → ℝ) (a : Fin N → ℝ) :
    (∑ i, a i * pad e x i) = ∑ j, a (e j) * x j := by
  unfold pad
  simp_rw [mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro j _
  simp [mul_ite]

lemma linear_pad {N p m : ℕ} (hN : 0 < N) (eo : Fin p ↪ Fin N) (ei : Fin m ↪ Fin N)
    (W : Fin N → Fin N → ℝ) (x : Fin m → ℝ) (c : ℝ) (i : Fin p) :
    Ops.linear (1 / Real.sqrt N) W (fun j => (Real.sqrt N * c) * pad ei x j) (eo i) =
      Ops.linear c (fun r s => W (eo r) (ei s)) x i := by
  rw [Ops.linear_apply, Ops.linear_apply]
  have he : (∑ j, W (eo i) j * ((Real.sqrt N * c) * pad ei x j)) =
      (Real.sqrt N * c) * ∑ j, W (eo i) j * pad ei x j := by
    rw [mul_sum]
    exact sum_congr rfl fun j _ => by ring
  rw [he, sum_mul_pad]
  have hn : Real.sqrt (N : ℝ) ≠ 0 := (Real.sqrt_pos.2 (Nat.cast_pos.2 hN)).ne'
  field_simp

lemma linearT_pad {N p m : ℕ} (hN : 0 < N) (eo : Fin p ↪ Fin N) (ei : Fin m ↪ Fin N)
    (W : Fin N → Fin N → ℝ) (x : Fin m → ℝ) (c : ℝ) (i : Fin p) :
    Ops.linearT (1 / Real.sqrt N) W (fun j => (Real.sqrt N * c) * pad ei x j) (eo i) =
      Ops.linear c (fun r s => W (ei s) (eo r)) x i := by
  rw [Ops.linearT_apply, Ops.linear_apply]
  have he : (∑ j, ((Real.sqrt N * c) * pad ei x j) * W j (eo i)) =
      (Real.sqrt N * c) * ∑ j, W j (eo i) * pad ei x j := by
    rw [mul_sum]
    exact sum_congr rfl fun j _ => by ring
  rw [he, sum_mul_pad]
  have hn : Real.sqrt (N : ℝ) ≠ 0 := (Real.sqrt_pos.2 (Nat.cast_pos.2 hN)).ne'
  field_simp

/-- The forward crop is the actual rectangular linear operation, with no rational-shape constraint. -/
theorem linear_crop {N p m : ℕ} (hN : 0 < N) (eo : Fin p ↪ Fin N) (ei : Fin m ↪ Fin N)
    (W : Fin N → Fin N → ℝ) (x : Fin m → ℝ) (σ : ℝ) (i : Fin p) :
    Ops.linear (1 / Real.sqrt N) W
        (fun j => (σ * Real.sqrt N / Real.sqrt m) * pad ei x j) (eo i) =
      Ops.linear (σ / Real.sqrt m) (fun r c => W (eo r) (ei c)) x i := by
  have he : Real.sqrt (N : ℝ) * (σ / Real.sqrt m) = σ * Real.sqrt N / Real.sqrt m := by ring
  simpa only [he] using linear_pad hN eo ei W x (σ / Real.sqrt m) i

/-- The transpose crop uses the same original source denominator `sqrt m`, not `sqrt p`. -/
theorem linearT_crop {N p m : ℕ} (hN : 0 < N) (eo : Fin p ↪ Fin N) (ei : Fin m ↪ Fin N)
    (W : Fin N → Fin N → ℝ) (y : Fin p → ℝ) (σ : ℝ) (j : Fin m) :
    Ops.linearT (1 / Real.sqrt N) W
        (fun i => (σ * Real.sqrt N / Real.sqrt m) * pad eo y i) (ei j) =
      Ops.linearT (σ / Real.sqrt m) (fun r c => W (eo r) (ei c)) y j := by
  have he : Real.sqrt (N : ℝ) * (σ / Real.sqrt m) = σ * Real.sqrt N / Real.sqrt m := by ring
  have h := linearT_pad hN ei eo W y (σ / Real.sqrt m) j
  rw [he] at h
  exact h.trans (by simp only [Ops.linear_apply, Ops.linearT_apply, mul_comm])

variable {C : Type*} {M N : ℕ} (dim : C → ℕ) (source target : Fin M → C)

/-- Entries of a genuinely rectangular matrix family, with arbitrary finite class dimensions. -/
abbrev CropIdx := Σ w : Fin M, Fin (dim (target w)) × Fin (dim (source w))

/-- Embed each rectangular matrix entry in its square matrix's source and target coordinate sets. -/
def cropIndex (e : ∀ c, Fin (dim c) ↪ Fin N) : CropIdx dim source target → Idx M N :=
  fun q => (q.1, e (target q.1) q.2.1, e (source q.1) q.2.2)

lemma cropIndex_injective (e : ∀ c, Fin (dim c) ↪ Fin N) :
    Function.Injective (cropIndex dim source target e) := by
  rintro ⟨w, p, q⟩ ⟨w', p', q'⟩ h
  have hw : w = w' := congrArg Prod.fst h
  subst w'
  have hpair := congrArg Prod.snd h
  have hp := (e (target w)).injective (congrArg Prod.fst hpair)
  have hq := (e (source w)).injective (congrArg Prod.snd hpair)
  change p = p' at hp
  change q = q' at hq
  subst p'
  subst q'
  rfl

/-- The cropped weights have exactly the iid rectangular weight law; reused entries stay shared. -/
theorem crop_weights_law (e : ∀ c, Fin (dim c) ↪ Fin N) :
    (matsLaw M N).map (fun W q => W (cropIndex dim source target e q)) =
      Measure.pi (fun _ : CropIdx dim source target => gaussianReal 0 1) :=
  Blocks.pi_map_comp_inj _ (cropIndex_injective dim source target e)

/- `rectRun_eq_crop` (in RectExec.lean) extends these
   identities to a generic ragged-history rectangular execution, by induction. Connecting
   that square adapter to the source-gated scalar CDC `FiniteTypes.inputMap` still requires
   the history and class-normalized-moment identities. The independent next finite-algebra
   step is `rowInv_succ_types`, documented in Inputs.lean; no typed master limit is claimed. -/

#print axioms linear_crop
#print axioms linearT_crop
#print axioms crop_weights_law

end TensorEngine.Programs.FiniteTypes
