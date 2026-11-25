import TensorEngine.Proofs.Programs.Initial.Law
import TensorEngine.Proofs.Programs.K4
import TensorEngine.Proofs.Programs.Stability.Tail
import TensorEngine.Proofs.VardimReal.Propagate

open MeasureTheory ProbabilityTheory
open scoped Matrix MatrixOrder

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable {C : Type} [DecidableEq C] {S : Spec C} {D T : ℕ}

/-- The first D slots reserve one fresh square forward matrix per input coordinate across all CDCs. -/
structure ClassSeeds (S : Spec C) (D T : ℕ) where
  prefix_le : D ≤ T
  dim : C → ℕ
  slot : (Σ c, Fin (dim c)) ≃ Fin D
  source_eq : ∀ s : Fin D, S.source (S.mat s) = (slot.symm s).1
  target_eq : ∀ s : Fin D, S.target (S.mat s) = (slot.symm s).1
  forward : ∀ s : Fin D, S.tr s = false
  distinct : Function.Injective (fun s : Fin D => S.mat s)
  reserved : ∀ (k : Fin T), D ≤ k.val → ∀ s : Fin D, S.mat k ≠ S.mat s
  mean : (c : C) → Fin (dim c) → ℝ
  cov : (c : C) → Matrix (Fin (dim c)) (Fin (dim c)) ℝ
  psd : ∀ c, (cov c).PosSemidef

namespace ClassSeeds

variable (E : ClassSeeds S D T)

/-- The classwise affine read in the user's padded G-var coordinates. -/
def decode {k : ℕ} (c : C) (u : Fin k → ℝ) : Fin k → ℝ := fun i =>
  if hi : i.val < D then
    let s := E.slot.symm ⟨i, hi⟩
    if s.1 = c then E.mean s.1 s.2 + ∑ l, CFC.sqrt (E.cov s.1) s.2 l * eg u (E.slot ⟨s.1, l⟩) else 0
  else u i

/-- Input slots precede the first computed scalar and the first program MatMul. -/
def body (_E : ClassSeeds S D T) : Spec C := { S with
  σ := fun k => if k < D then 1 else S.σ k
  φ := fun k m u => if k < D then 1 else S.φ k m u
  ψ := fun k m u => if k < D then 0 else S.ψ k m u }

/-- The constant-input evaluator decodes the input block at every actual Nonlin⁺ and Moment read. -/
def encoded : Spec C := { E.body with
  φ := fun k m u => if k < D then 1 else S.φ k m (E.decode (S.inputClass k) u)
  ψ := fun k m u => if k < D then 0 else S.ψ k m (E.decode (S.momentClass k) u) }

abbrev Rows (N : C → ℕ) := (c : C) → Fin (N c) → Fin (E.dim c) → ℝ

/-- All entries of every weight available to a program MatMul. -/
abbrev Weight (N : C → ℕ) := {i : WIdx S N // ∀ s : Fin D, i.1 ≠ S.mat s}

abbrev Sample (N : C → ℕ) := E.Rows N × (Weight (S := S) (D := D) N → ℝ)

variable [Fintype C]

def sampleLaw (N : C → ℕ) : Measure (E.Sample N) :=
  (Measure.pi fun c => Measure.pi fun _ : Fin (N c) => IV.ivRow (E.mean c) (E.cov c)).prod
    (Measure.pi fun _ => gaussianReal 0 1)

def rawRows (N : C → ℕ) (W : WIdx S N → ℝ) : E.Rows N :=
  fun c j i => execute E.encoded N W D (E.slot ⟨c, i⟩) j

def sample (N : C → ℕ) (W : WIdx S N → ℝ) : E.Sample N :=
  (fun c j => E.mean c + CFC.sqrt (E.cov c) *ᵥ E.rawRows N W c j, fun z => W z.val)

private theorem seed_block_law {I : Type} [Fintype I] {J : I → Type} [∀ i, Fintype (J i)]
    {Y : I → Type} [∀ i, MeasurableSpace (Y i)] (ν : (i : I) → Measure (Y i))
    [∀ i, SigmaFinite (ν i)] (g : (i : I) → (J i → ℝ) → Y i)
    (hg : ∀ i, MeasurePreserving (g i) (stdG (J i)) (ν i)) :
    MeasurePreserving (fun x : (Σ i, J i) → ℝ => fun i => g i (fun j => x ⟨i, j⟩))
      (stdG (Σ i, J i)) (Measure.pi ν) := by
  -- Currying partitions a single Gaussian product into independent, possibly different-sized blocks.
  have hc : MeasurePreserving (MeasurableEquiv.piCurry (fun (i : I) (_ : J i) => ℝ))
      (stdG (Σ i, J i)) (Measure.pi fun i => stdG (J i)) := by
    refine ⟨MeasurableEquiv.measurable _, ?_⟩
    simpa only [stdG, Measure.infinitePi_eq_pi] using
      Measure.infinitePi_map_piCurry (fun (i : I) (_ : J i) => gaussianReal 0 1)
  exact (measurePreserving_pi _ _ hg).comp hc

private theorem seed_sum_law (n : ℕ) (hn : 0 < n) :
    MeasurePreserving (fun x : Fin n → ℝ => (∑ l, x l) * (1 / Real.sqrt n))
      (stdG (Fin n)) (gaussianReal 0 1) := by
  -- Each of the n independent entries contributes variance 1/n.
  have hv : (∑ _ : Fin n, (1 / Real.sqrt (n : ℝ)) ^ 2) = 1 := by
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      div_pow, one_pow, Real.sq_sqrt (Nat.cast_nonneg n)]
    exact mul_one_div_cancel (Nat.cast_ne_zero.mpr hn.ne')
  refine ⟨by fun_prop, ?_⟩
  have hm := Stab.map_sum_gaussian (fun _ : Fin n => 1 / Real.sqrt (n : ℝ))
  rw [hv, Real.toNNReal_one] at hm
  -- Distribute the common scale under the sum in the finite Gaussian product.
  simpa only [stdG, Finset.sum_mul] using hm

/-- The orthonormal seed row sums and all untouched entries have their full product law. -/
theorem fresh_class_seed_law (N : C → ℕ) (hN : ∀ c, 0 < N c) :
    MeasurePreserving (fun W : WIdx S N → ℝ =>
      (E.rawRows N W, fun z : Weight (S := S) (D := D) N => W z.val)) (law S N)
      ((Measure.pi fun c => Measure.pi fun _ : Fin (N c) => stdPi (E.dim c)).prod
        (Measure.pi fun _ => gaussianReal 0 1)) := by
  classical
  let label (c : C) (i : Fin (E.dim c)) := S.mat (E.slot ⟨c, i⟩)
  let width (c : C) (i : Fin (E.dim c)) := N (S.source (label c i))
  have ht (c : C) (i : Fin (E.dim c)) : S.target (label c i) = c := by
    simpa only [label, Equiv.symm_apply_apply] using E.target_eq (E.slot ⟨c, i⟩)
  let row (c : C) (j : Fin (N c)) (i : Fin (E.dim c)) : Fin (N (S.target (label c i))) :=
    ⟨j.val, by simpa only [ht] using j.isLt⟩
  -- Index each used entry by its class, row, input slot and original fan-in coordinate.
  let Block (c : C) := Σ i : Fin (E.dim c), Fin (width c i)
  let Entries := Σ c : C, Σ _ : Fin (N c), Block c
  let Rest := Weight (S := S) (D := D) N
  let entry : Entries ⊕ Rest → WIdx S N := Sum.elim
    (fun ⟨c, j, i, l⟩ => ⟨label c i, row c j i, l⟩) Subtype.val
  have hinj : Function.Injective entry := by
    rintro (⟨c, j, i, l⟩ | z) (⟨c', j', i', l'⟩ | z') he
    · -- The matrix label recovers the input slot, hence its class and local index.
      have hs : (⟨c, i⟩ : Σ d, Fin (E.dim d)) = ⟨c', i'⟩ :=
        E.slot.injective (E.distinct (congrArg (fun w : WIdx S N => w.1) he))
      obtain rfl : c = c' := congrArg Sigma.fst hs
      obtain rfl : i = i' := eq_of_heq (Sigma.mk.inj_iff.mp hs).2
      obtain rfl : j = j' := Fin.ext (congrArg (fun w : WIdx S N => w.2.1.val) he)
      obtain rfl : l = l' := Fin.ext (congrArg (fun w : WIdx S N => w.2.2.val) he)
      rfl
    · exact (z'.property (E.slot ⟨c, i⟩) (congrArg (fun w : WIdx S N => w.1) he).symm).elim
    · exact (z.property (E.slot ⟨c', i'⟩) (congrArg (fun w : WIdx S N => w.1) he)).elim
    · exact congrArg Sum.inr (Subtype.ext he)
  have hentries : MeasurePreserving (fun W : WIdx S N → ℝ => fun x => W (entry x))
      (law S N) (stdG (Entries ⊕ Rest)) :=
    ⟨measurable_pi_iff.2 fun x => measurable_pi_apply (entry x), stdG_map_comp hinj⟩
  -- Normalize each row separately, then assemble the product over local slots, rows and CDCs.
  let scaled (c : C) (i : Fin (E.dim c)) (x : Fin (width c i) → ℝ) :=
    (∑ l, x l) * (1 / Real.sqrt (width c i))
  let readRow (c : C) (x : Block c → ℝ) (i : Fin (E.dim c)) := scaled c i (fun l => x ⟨i, l⟩)
  let readClass (c : C) (x : (Σ _ : Fin (N c), Block c) → ℝ) (j : Fin (N c)) :=
    readRow c (fun p => x ⟨j, p⟩)
  let gather (x : Entries → ℝ) : E.Rows N := fun c => readClass c (fun p => x ⟨c, p⟩)
  have hrows : MeasurePreserving gather (stdG Entries)
      (Measure.pi fun c => Measure.pi fun _ : Fin (N c) => stdPi (E.dim c)) := by
    apply seed_block_law (J := fun c => Σ _ : Fin (N c), Block c)
      (fun c => Measure.pi fun _ : Fin (N c) => stdPi (E.dim c)) readClass
    intro c
    apply seed_block_law (J := fun _ : Fin (N c) => Block c)
      (fun _ => stdPi (E.dim c)) (fun _ => readRow c)
    intro j
    exact seed_block_law (J := fun i => Fin (width c i)) (fun _ => gaussianReal 0 1)
      (scaled c) (fun i => seed_sum_law _ (hN (S.source (label c i))))
  -- At its original instruction each seed multiplies a vector of ones in the forward orientation.
  have hraw (W : WIdx S N → ℝ) :
      E.rawRows N W = gather (fun p => W (entry (.inl p))) := by
    funext c j i
    let s : Fin D := E.slot ⟨c, i⟩
    let U : WIdx E.encoded N → ℝ := W
    let G := execute E.encoded N U s.val
    change execute E.encoded N U D s j =
      (∑ l : Fin (width c i), W ⟨label c i, row c j i, l⟩) * (1 / Real.sqrt (width c i))
    have hx (l : ℕ) : input E.encoded N G l = 1 := by
      simp only [input, encoded, body, if_pos s.isLt, mul_one]
    have htr : E.encoded.tr s.val = false := E.forward s
    have hj : j.val < N (E.encoded.target (E.encoded.mat s.val)) := (row c j i).isLt
    calc
      -- Evaluate the vector identity at the requested row coordinate.
      execute E.encoded N U D s j = next E.encoded N U G j :=
        congrFun (execute_at E.encoded N U s) j.val
      _ = (∑ l, matrix E.encoded U (E.encoded.mat s.val) ⟨j.val, hj⟩ l) *
          factor E.encoded N (E.encoded.mat s.val) := by
        simp only [next, htr, Bool.false_eq_true, if_false, eg, dif_pos hj, Ops.linear_apply, hx, mul_one]
      _ = _ := rfl
  simp_rw [hraw]
  -- Split the independent entries before applying the row sums to the seed block.
  have hsplit := measurePreserving_sumPiEquivProdPi (X := fun _ : Entries ⊕ Rest => ℝ)
    (fun _ => gaussianReal 0 1)
  -- Expose the finite Gaussian products for the SFinite instances in MeasurePreserving.prod.
  unfold stdG at hentries hrows
  have hprod := hrows.prod (MeasurePreserving.id (Measure.pi fun _ : Rest => gaussianReal 0 1))
  exact hprod.comp (hsplit.comp hentries)

end ClassSeeds

/-- TP2 [F:511–517] joint sampling of all Gaussian inputs and all program weights, including singular inputs. -/
theorem gaussian_class_inputs [Fintype C] (E : ClassSeeds S D T) (N : C → ℕ) (hN : ∀ c, 0 < N c) :
    MeasurePreserving (E.sample N) (law S N) (E.sampleLaw N) := by
  have hrow (c : C) : MeasurePreserving (fun u => E.mean c + CFC.sqrt (E.cov c) *ᵥ u)
      (stdPi (E.dim c)) (IV.ivRow (E.mean c) (E.cov c)) :=
    ⟨IV.measurable_mulVec_add _ _, (IV.ivRow_eq _ _).symm⟩
  letI : ∀ c : C, IsProbabilityMeasure (IV.ivRow (E.mean c) (E.cov c)) := fun c => by
    unfold IV.ivRow
    infer_instance
  have hrows : MeasurePreserving (fun u : E.Rows N => fun c j => E.mean c + CFC.sqrt (E.cov c) *ᵥ u c j)
      (Measure.pi fun c => Measure.pi fun _ : Fin (N c) => stdPi (E.dim c))
      (Measure.pi fun c => Measure.pi fun _ : Fin (N c) => IV.ivRow (E.mean c) (E.cov c)) :=
    measurePreserving_pi _ _ (fun c : C => measurePreserving_pi _ _ (fun _ : Fin (N c) => hrow c))
  exact (hrows.prod (MeasurePreserving.id _)).comp (E.fresh_class_seed_law N hN)

end TensorEngine.VardimReal
