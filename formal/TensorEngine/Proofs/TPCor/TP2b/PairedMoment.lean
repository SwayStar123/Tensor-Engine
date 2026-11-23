import TensorEngine.Proofs.ProgramsAS.Complete
import TensorEngine.Proofs.Programs.Rate.Stab
import TensorEngine.Proofs.RatesPair.Layer
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import TensorEngine.Proofs.ProgramsAS.ExecStable
import TensorEngine.Proofs.TPCor.TP2b.InitialMoment
import TensorEngine.Proofs.TPCor.TP2b.Network

open MeasureTheory Filter Topology Matrix
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.TPCor.TP2b

open Programs Programs.NoRank.Initial

/-- Fixed-width columns of the embedding matrices, body vectors and final readout. -/
abbrev RowKey (d e v : ℕ) := (Fin e × Fin d) ⊕ (Fin v ⊕ Unit)

def rowParameter {d e v M n : ℕ} (w : Parameters d e v M n → ℝ) (i : Fin n) : RowKey d e v → ℝ
  | .inl (a,j) => w (.inl (a,i,j))
  | .inr (.inl a) => w (.inr (.inr (.inl (a,i))))
  | .inr (.inr _) => w (.inr (.inr (.inr i)))

/-- A two-copy moment reads named raw parameter blocks from each of the two networks. -/
structure PairedMoment (d e v M : ℕ) where
  seeds : ℕ
  horizon : ℕ
  prog : Program (M + M) seeds 0
  loading : Fin seeds → Bool → RowKey d e v → ℝ
  inputs : ∀ k < horizon, Joint (prog.input k)
  moments : ∀ k ≤ horizon, Joint (prog.ψ k)
  read : Readout 0 seeds horizon
  regular : read.Regular

variable {d e v M n : ℕ} (E : PairedMoment d e v M)
local notation "I" => Parameters d e v M

def PairedMoment.draw (u w : I n → ℝ) : Draw (M + M) E.seeds n :=
  let rows := fun (i : Fin n) (a : Fin E.seeds) =>
    ∑ j, (E.loading a false j * rowParameter u i j + E.loading a true j * rowParameter w i j)
  let weights := fun j : Idx (M + M) n =>
    Fin.addCases (fun m => u (.inr (.inl (m,j.2)))) (fun m => w (.inr (.inl (m,j.2)))) j.1
  (rows, weights)

def PairedMoment.eval (u w : I n → ℝ) : ℝ := E.prog.eval E.read 0 (E.draw u w)

def PairedMoment.diagonalProgram : Program M E.seeds 0 where
  mat k := (E.prog.mat k).map (Fin.addCases (motive := fun _ => Fin M) id id)
  tr := E.prog.tr
  σ := E.prog.σ
  φ := E.prog.φ
  ψ := E.prog.ψ

def PairedMoment.diagonalDraw (w : I n → ℝ) : Draw M E.seeds n :=
  ((E.draw w w).1, fun j => w (.inr (.inl j)))

def PairedMoment.diagonalLoading : Matrix (Fin E.seeds) (RowKey d e v) ℝ :=
  fun a j => E.loading a false j + E.loading a true j

/-- A row coordinate names a single physical parameter slot. -/
private def rowSlot (i : Fin n) : RowKey d e v → I n
  | .inl (a, j) => .inl (a, i, j)
  | .inr (.inl a) => .inr (.inr (.inl (a, i)))
  | .inr (.inr _) => .inr (.inr (.inr i))

/-- The row coordinate lookup agrees with the physical slot. -/
private lemma rowParameter_eq (w : I n → ℝ) (i : Fin n) (j : RowKey d e v) :
    rowParameter w i j = w (rowSlot i j) := by
  rcases j with ⟨a, j⟩ | a | a <;> rfl

/-- Tying the blocks preserves the effective row kernel at each instruction. -/
private lemma diagonal_input (k : ℕ) : E.diagonalProgram.input k = E.prog.input k := by
  unfold Program.input PairedMoment.diagonalProgram
  cases h : E.prog.mat k <;> simp [h]

/-- The two matrix labels of a tied draw select the same physical block. -/
private lemma diagonal_weight (w : I n → ℝ) (m : Fin (M + M)) (ij : Fin n × Fin n) :
    (E.draw w w).2 (m, ij) =
      (E.diagonalDraw w).2 (Fin.addCases (motive := fun _ => Fin M) id id m, ij) := by
  refine Fin.addCases (motive := fun m => (E.draw w w).2 (m, ij) =
    (E.diagonalDraw w).2 (Fin.addCases (motive := fun _ => Fin M) id id m, ij)) ?_ ?_ m
  · intro a
    simp [PairedMoment.draw, PairedMoment.diagonalDraw]
  · intro a
    simp only [PairedMoment.draw, PairedMoment.diagonalDraw, Fin.addCases_right]
    rfl

/-- The tied program agrees with the diagonal run at every prefix. -/
private lemma diagonal_rows (w : I n → ℝ) (k : ℕ) :
    E.diagonalProgram.rows k 0 (E.diagonalDraw w) = E.prog.rows k 0 (E.draw w w) := by
  have hi : fixed E.diagonalProgram.input (0 : Fin 0 → ℝ) = fixed E.prog.input 0 :=
    congrArg (fun f : (j : ℕ) → Kernel 0 E.seeds j => fixed f 0) (funext (diagonal_input E))
  have hblock (j : ℕ) :
      blk (zeroExtend (E.diagonalDraw w).2) (E.diagonalProgram.matIndex j) =
        blk (zeroExtend (E.draw w w).2) (E.prog.matIndex j) := by
    funext i l
    cases h : E.prog.mat j with
    | none => simp [Program.matIndex, PairedMoment.diagonalProgram, h, blk, zeroExtend]
    | some m =>
      simp only [Program.matIndex, PairedMoment.diagonalProgram, h, Option.map_some, blk,
        zeroExtend, Fin.snoc_castSucc]
      exact (diagonal_weight E w m (i, l)).symm
  induction k with
  | zero => rfl
  | succ k ih =>
    change IV.gvarsV _ _ _ _ _ n _ (k + 1) _ = IV.gvarsV _ _ _ _ _ n _ (k + 1) _
    simp only [IV.gvarsV]
    simp only [Program.rows] at ih
    rw [ih, hi, hblock]
    rfl

/-- The initial rows are a rectangular Gaussian image independent of the physical matrices. -/
private lemma diagonal_sampling :
    GaussianDraws (fun n => stdG (I n)) 0 (E.diagonalLoading * E.diagonalLoading.transpose)
      (fun n w => E.diagonalDraw (n := n) w) := by
  classical
  let S := E.diagonalLoading * E.diagonalLoading.transpose
  have hS : S.PosSemidef := by
    have he : E.diagonalLoading.conjTranspose = E.diagonalLoading.transpose := by
      ext j a
      simp
    change (E.diagonalLoading * E.diagonalLoading.transpose).PosSemidef
    rw [← he]
    exact Matrix.posSemidef_self_mul_conjTranspose E.diagonalLoading
  let J := Fintype.card (RowKey d e v)
  let key : Fin J ≃ RowKey d e v := (Fintype.equivFin (RowKey d e v)).symm
  let B : Matrix (Fin E.seeds) (Fin J) ℝ := fun a j => E.diagonalLoading a (key j)
  have hB : B * B.transpose = S := by
    ext a b
    exact key.sum_comp (fun j => E.diagonalLoading a j * E.diagonalLoading b j)
  have hrow : MeasurePreserving (fun ξ : Fin J → ℝ => B *ᵥ ξ) (stdPi J) (IV.ivRow 0 S) := by
    refine ⟨(Continuous.matrix_mulVec continuous_const continuous_id).measurable, ?_⟩
    rw [IV.ivRow_eq]
    simp only [zero_add]
    change (stdG (Fin J)).map B.mulVecLin =
      (stdG (Fin E.seeds)).map (CFC.sqrt S).mulVecLin
    apply RatesPair.map_eq_of_gram
    intro a b
    simp only [RatesPair.coefOf_mulVecLin]
    rw [RatesPair.rt_gram hS a b]
    simpa only [Matrix.mul_apply, Matrix.transpose_apply] using
      congrFun (congrFun hB a) b
  have hdraw (n : ℕ) : MeasurePreserving (fun w : I n → ℝ => E.diagonalDraw w)
      (stdG (I n)) (IV.ivLaw M n 0 S) := by
    let entry : ((Fin n × Fin J) ⊕ Idx M n) → I n :=
      Sum.elim (fun p => rowSlot p.1 (key p.2)) (fun j => .inr (.inl j))
    have hinj : Function.Injective entry := by
      have hinjRow : Function.Injective (fun p : Fin n × RowKey d e v => (rowSlot p.1 p.2 : I n)) := by
        rintro ⟨i, ⟨a, j⟩ | a | ⟨⟩⟩ ⟨l, ⟨b, k⟩ | b | ⟨⟩⟩ h <;>
          simpa [rowSlot, and_comm, and_left_comm, and_assoc] using h
      rintro (⟨i, j⟩ | a) (⟨l, k⟩ | b) h
      · have eq : (i, key j) = (l, key k) := hinjRow h
        obtain ⟨rfl, hk⟩ := Prod.mk.inj eq
        rw [key.injective hk]
      · rcases hj : key j with ⟨c, s⟩ | c | c <;> simp [entry, rowSlot, hj] at h
      · rcases hk : key k with ⟨c, s⟩ | c | c <;> simp [entry, rowSlot, hk] at h
      · simpa [entry] using h
    have hreindex : MeasurePreserving (fun w : I n → ℝ => fun j => w (entry j))
        (stdG (I n)) (stdG ((Fin n × Fin J) ⊕ Idx M n)) :=
      ⟨measurable_pi_iff.2 (fun j => measurable_pi_apply (entry j)), stdG_map_comp hinj⟩
    have hsplit : MeasurePreserving (IV.splitE (M := M) (d := J) (n := n))
        (stdG ((Fin n × Fin J) ⊕ Idx M n)) ((Measure.pi fun _ : Fin n => stdPi J).prod (matsLaw M n)) :=
      ⟨IV.measurable_splitE, IV.map_splitE⟩
    letI : IsProbabilityMeasure (IV.ivRow (0 : Fin E.seeds → ℝ) S) := by
      unfold IV.ivRow
      infer_instance
    have hrows := measurePreserving_pi _ _ (fun _ : Fin n => hrow)
    have h := (hrows.prod (MeasurePreserving.id (matsLaw M n))).comp (hsplit.comp hreindex)
    convert h using 1
    funext w
    apply Prod.ext
    · funext i a
      change (∑ j, (E.loading a false j * rowParameter w i j +
          E.loading a true j * rowParameter w i j)) =
        ∑ j, B a j * w (rowSlot i (key j))
      refine Eq.trans ?_ (key.sum_comp (fun j => E.diagonalLoading a j * w (rowSlot i j))).symm
      apply Finset.sum_congr rfl
      intro j _
      rw [rowParameter_eq]
      exact (add_mul _ _ _).symm
    · rfl
    · rfl
  exact ⟨hS, fun n => (hdraw n).measurable, fun n => (hdraw n).map_eq⟩

/-- One physical draw preserves every diagonal read, including the powers used by the reference event. -/
theorem diagonal_encoding :
    GaussianDraws (fun n => stdG (I n)) 0 (E.diagonalLoading * E.diagonalLoading.transpose)
      (fun n w => E.diagonalDraw (n := n) w) ∧
    (∀ j < E.horizon, Joint (E.diagonalProgram.input j)) ∧
    ∀ n (w : I n → ℝ) (o : Readout 0 E.seeds E.horizon),
      E.diagonalProgram.eval o 0 (E.diagonalDraw w) = E.prog.eval o 0 (E.draw w w) := by
  refine ⟨diagonal_sampling E, fun j hj => ?_, fun n w o => ?_⟩
  · rw [diagonal_input]
    exact E.inputs j hj
  · have hm (b : ℕ) : E.diagonalProgram.momentAt E.horizon 0 (E.diagonalDraw w) b =
        E.prog.momentAt E.horizon 0 (E.draw w w) b := by
      change IV.momV (fixed E.prog.ψ 0) (E.draw w w).1
        (E.diagonalProgram.rows E.horizon 0 (E.diagonalDraw w)) b = _
      rw [diagonal_rows]
    cases o <;> simp only [Program.eval, hm, diagonal_rows] <;> rfl

def sqDist {ι : Type*} [Fintype ι] (u w : ι → ℝ) : ℝ := ∑ i, (u i - w i) ^ 2

def PairedMoment.reference (w : I n → ℝ) (R : ℝ) : Prop :=
  let q := E.draw w w
  (∀ m : Fin M, Stab.OpNormLe (fun i j => w (.inr (.inl (m,i,j))) / Real.sqrt n) 8) ∧
    (∀ i, ‖q.1 i‖ ≤ R ∧ ‖E.prog.rows E.horizon 0 q i‖ ≤ R) ∧
    ∀ t : Fin (E.horizon + 1), |E.prog.momentAt E.horizon 0 q t| ≤ R

/-- The norm of a left block is bounded by the norm of the concatenation. -/
private lemma norm_append_left_le {a b : ℕ} (u : Fin a → ℝ) (w : Fin b → ℝ) :
    ‖u‖ ≤ ‖Fin.append u w‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => ?_
  simpa only [Fin.append_left] using norm_le_pi_norm (Fin.append u w) (Fin.castAdd b i)

/-- The norm of a right block is bounded by the norm of the concatenation. -/
private lemma norm_append_right_le {a b : ℕ} (u : Fin a → ℝ) (w : Fin b → ℝ) :
    ‖w‖ ≤ ‖Fin.append u w‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => ?_
  simpa only [Fin.append_right] using norm_le_pi_norm (Fin.append u w) (Fin.natAdd a i)

theorem reference_event (δ : ℝ) (hδ : 0 < δ)
    {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω)
    (u : ∀ n, Ω → I n → ℝ) (hu : ∀ n, MeasurePreserving (u n) ν (stdG (I n))) :
    ∀ᵐ ω ∂ν, ∀ᶠ n in atTop, E.reference (u n ω) ((n : ℝ) ^ δ) := by
  letI : IsProbabilityMeasure ν := ⟨by
    calc
      ν Set.univ = (ν.map (u 0)) Set.univ := by
        rw [Measure.map_apply (hu 0).measurable MeasurableSet.univ, Set.preimage_univ]
      _ = 1 := by rw [(hu 0).map_eq, measure_univ]⟩
  obtain ⟨hdiag, hinput, heval⟩ := diagonal_encoding E
  let Q (n : ℕ) (ω : Ω) := E.diagonalDraw (u n ω)
  have hQ : GaussianDraws (fun _ => ν) 0 (E.diagonalLoading * E.diagonalLoading.transpose) Q := by
    refine ⟨hdiag.covariance, fun n => (hdiag.measurable n).comp (hu n).measurable, fun n => ?_⟩
    change ν.map (E.diagonalDraw ∘ u n) = _
    rw [← Measure.map_map (hdiag.measurable n) (hu n).measurable, (hu n).map_eq]
    exact hdiag.law n
  let W (n : ℕ) (ω : Ω) (j : Idx M n) := u n ω (.inr (.inl j))
  have hW (n : ℕ) : MeasurePreserving (W n) ν (matsLaw M n) := by
    let f (x : I n → ℝ) (j : Idx M n) := x (.inr (.inl j))
    have hf : MeasurePreserving f (stdG (I n)) (matsLaw M n) := by
      refine ⟨measurable_pi_iff.2 fun j => measurable_pi_apply _, ?_⟩
      rw [← stdG_idx]
      exact stdG_map_comp (g := fun j : Idx M n => (.inr (.inl j) : I n))
        (fun _ _ h => Sum.inl.inj (Sum.inr.inj h))
    exact hf.comp (hu n)
  have hop (m : Fin M) : ∀ᵐ ω ∂ν, ∀ᶠ n in atTop,
      Stab.OpNormLe (fun i j => W n ω (m, i, j) / Real.sqrt n) 8 := by
    have hb := ProgramsAS.ae_eventually_of_summable (μ := matsLaw M)
      (A := fun n => {w | ¬ Stab.OpNormLe (fun i j => blk w m i j / Real.sqrt n) 8})
      (Rate.opNorm_I Rate.rateIdeal_summableRate m) ν W (fun n => (hW n).measurable)
      (fun n => (hW n).map_eq)
    filter_upwards [hb] with ω hω
    filter_upwards [hω] with n hn
    by_contra hh
    exact hn hh
  obtain ⟨D, hlarge⟩ := exists_nat_gt (1 / (4 * δ))
  have hD : 1 ≤ D := by
    have hpos : (0 : ℝ) < (D : ℝ) := (by positivity : (0 : ℝ) < 1 / (4 * δ)).trans hlarge
    have hnat : 0 < D := by exact_mod_cast hpos
    omega
  have hexp : 1 / (4 * D : ℝ) ≤ δ := by
    apply (div_le_iff₀ (by positivity : (0 : ℝ) < 4 * D)).2
    have hd := (div_lt_iff₀ (by positivity : (0 : ℝ) < 4 * δ)).1 hlarge
    nlinarith only [hd]
  let power : Readout 0 E.seeds E.horizon :=
    .test fun m x => (1 + ‖Fin.append m x‖) ^ (8 * D)
  have hp : power.Regular := by
    change Joint (fun (m : Fin (0 + (E.horizon + 1)) → ℝ) (x : Fin (E.seeds + E.horizon) → ℝ) =>
      (1 + ‖Fin.append m x‖) ^ (8 * D))
    have hdeg : 8 * D - 1 + 1 = 8 * D := by omega
    refine ⟨((8 * D - 1 : ℕ) : ℝ) + 1, 8 * D - 1, ?_⟩
    have hs : (NoRank.stacked fun (m : Fin (0 + (E.horizon + 1)) → ℝ)
        (x : Fin (E.seeds + E.horizon) → ℝ) => (1 + ‖Fin.append m x‖) ^ (8 * D)) =
        fun u => (1 + ‖u‖) ^ (8 * D) := by
      funext u
      simp only [NoRank.stacked, Fin.append_castAdd_natAdd]
    rw [hs]
    simpa only [hdeg] using
      (Limits.pseudoLipschitz_one_add_norm_pow
        (k := (0 + (E.horizon + 1)) + (E.seeds + E.horizon)) (8 * D - 1))
  let c := E.diagonalProgram.limit 0 (E.diagonalLoading * E.diagonalLoading.transpose) power 0
  have hlim : ∀ᵐ ω ∂ν, Tendsto (fun n => E.prog.eval power 0 (E.draw (u n ω) (u n ω))) atTop (𝓝 c) := by
    have h := master_initial_ae E.diagonalProgram 0 (E.diagonalLoading * E.diagonalLoading.transpose)
      hinput (fun k hk => Or.inl (E.moments k hk)) ν Q hQ (fun _ _ => 0) 0
      (ae_of_all _ fun _ => tendsto_const_nhds) power hp
    simpa only [Q, c, heval] using h
  filter_upwards [hlim, ae_all_iff.2 hop] with ω hω hmat
  filter_upwards [hω.eventually (gt_mem_nhds (lt_add_of_pos_right c one_pos)), Filter.eventually_all.2 hmat,
    eventually_ge_atTop (Nat.ceil (c + 1)), eventually_ge_atTop 1] with n havg hmat hn' hn
  let q := E.draw (u n ω) (u n ω)
  let m := Fin.append (0 : Fin 0 → ℝ)
    (fun t : Fin (E.horizon + 1) => E.prog.momentAt E.horizon 0 q t)
  let x (i : Fin n) := Fin.append (q.1 i) (E.prog.rows E.horizon 0 q i)
  let z (i : Fin n) := Fin.append m (x i)
  have hpow : (∑ i, ‖z i‖ ^ (8 * D)) / n ≤ n := by
    have hb : c + 1 ≤ (n : ℝ) := (Nat.le_ceil _).trans (by exact_mod_cast hn')
    have ha : (∑ i, (1 + ‖z i‖) ^ (8 * D)) / n < c + 1 := havg
    have hsum : (∑ i, ‖z i‖ ^ (8 * D)) ≤ ∑ i, (1 + ‖z i‖) ^ (8 * D) :=
      Finset.sum_le_sum fun i _ =>
        pow_le_pow_left₀ (norm_nonneg _) (le_add_of_nonneg_left zero_le_one) _
    exact (div_le_div_of_nonneg_right hsum (Nat.cast_nonneg n)).trans (ha.le.trans hb)
  have hz (i : Fin n) : ‖z i‖ ≤ (n : ℝ) ^ δ :=
    (ProgramsAS.rows_le_of_rowMom hD hn hpow i).trans
      (Real.rpow_le_rpow_of_exponent_le (by exact_mod_cast hn) hexp)
  refine ⟨hmat, fun i => ?_, fun t => ?_⟩
  · have hx := (norm_append_right_le m (x i)).trans (hz i)
    exact ⟨(norm_append_left_le _ _).trans hx, (norm_append_right_le _ _).trans hx⟩
  · let i : Fin n := ⟨0, by omega⟩
    have ht : |E.prog.momentAt E.horizon 0 q t| ≤ ‖m‖ := by
      simpa only [m, Fin.append_right, Real.norm_eq_abs] using norm_le_pi_norm m (Fin.natAdd 0 t)
    exact ht.trans ((norm_append_left_le m (x i)).trans (hz i))

section Perturbation

open ProgramsAS

/-- A subarray of distinct physical slots uses at most the full perturbation budget. -/
private lemma selected_distance {ι κ : Type*} [Fintype ι] [Fintype κ] {p u : ι → ℝ} {R : ℝ}
    (hR : 0 ≤ R) (h : sqDist p u ≤ R ^ 2) (f : κ → ι) (hf : Function.Injective f) :
    Real.sqrt (∑ j, (p (f j) - u (f j)) ^ 2) ≤ R := by
  classical
  let g (j : ι) := (p j - u j) ^ 2
  have hsum : (∑ j, g (f j)) ≤ ∑ j, g j := calc
    _ = ∑ j ∈ Finset.univ.image f, g j :=
      (Finset.sum_image (fun _ _ _ _ hij => hf hij)).symm
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (fun j _ _ => sq_nonneg _)
  exact (Real.sqrt_le_sqrt (hsum.trans h)).trans_eq (Real.sqrt_sq hR)

/-- The triangle inequality extends to a finite sum of width-vectors. -/
private lemma l2_finset_sum_le {ι : Type*} (s : Finset ι) (f : ι → Fin n → ℝ) :
    l2 (∑ j ∈ s, f j) ≤ ∑ j ∈ s, l2 (f j) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [l2]
  | insert j s hj ih =>
    simp only [Finset.sum_insert hj]
    exact (l2_add_le _ _).trans (add_le_add_right ih _)

/-- The fixed loading maps carry both raw perturbations to a width-independent seed budget. -/
private lemma paired_seed_distance :
    ∃ C : ℝ, 1 ≤ C ∧ ∀ n (u p q : I n → ℝ) R, 0 ≤ R →
      sqDist p u ≤ R ^ 2 → sqDist q u ≤ R ^ 2 →
      l2 (fun i => ‖(E.draw p q).1 i - (E.draw u u).1 i‖) ≤ C * R := by
  let load (a : Fin E.seeds) (j : RowKey d e v) :=
    |E.loading a false j| + |E.loading a true j|
  have hC : 1 ≤ 1 + ∑ a, ∑ j, load a j := by
    exact le_add_of_nonneg_right (Finset.sum_nonneg fun a _ =>
      Finset.sum_nonneg fun j _ => add_nonneg (abs_nonneg _) (abs_nonneg _))
  refine ⟨1 + ∑ a, ∑ j, load a j, hC, ?_⟩
  intro n u p q R hR hp hq
  have hrow (w : I n → ℝ) (hw : sqDist w u ≤ R ^ 2) (j : RowKey d e v) :
      l2 (fun i => rowParameter w i j - rowParameter u i j) ≤ R := by
    simp only [l2, rowParameter_eq]
    apply selected_distance hR hw (fun i => rowSlot i j)
    rcases j with ⟨a, b⟩ | a | a <;> intro i l h <;> simpa [rowSlot] using h
  let F (a : Fin E.seeds) (j : RowKey d e v) (i : Fin n) :=
    E.loading a false j * (rowParameter p i j - rowParameter u i j) +
      E.loading a true j * (rowParameter q i j - rowParameter u i j)
  let δ (a : Fin E.seeds) (i : Fin n) := (E.draw p q).1 i a - (E.draw u u).1 i a
  have hδ (a : Fin E.seeds) : δ a = ∑ j, F a j := by
    funext i
    simp only [δ, F, PairedMoment.draw, Finset.sum_apply, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  have hF (a : Fin E.seeds) (j : RowKey d e v) : l2 (F a j) ≤ load a j * R := by
    calc
      _ ≤ l2 (fun i => E.loading a false j * (rowParameter p i j - rowParameter u i j)) +
          l2 (fun i => E.loading a true j * (rowParameter q i j - rowParameter u i j)) := l2_add_le _ _
      _ ≤ |E.loading a false j| * R + |E.loading a true j| * R := by
        rw [l2_const_mul, l2_const_mul]
        exact add_le_add (mul_le_mul_of_nonneg_left (hrow p hp j) (abs_nonneg _))
          (mul_le_mul_of_nonneg_left (hrow q hq j) (abs_nonneg _))
      _ = _ := (add_mul _ _ _).symm
  calc
    _ ≤ l2 (∑ a, fun i => |δ a i|) := by
      apply l2_mono
      intro i
      rw [abs_of_nonneg (norm_nonneg _), Finset.sum_apply]
      apply (pi_norm_le_iff_of_nonneg (Finset.sum_nonneg fun a _ => abs_nonneg (δ a i))).2
      intro a
      exact Finset.single_le_sum (fun b _ => abs_nonneg (δ b i)) (Finset.mem_univ a)
    _ ≤ ∑ a, l2 (fun i => |δ a i|) := l2_finset_sum_le _ _
    _ ≤ ∑ a, ∑ j, load a j * R := by
      refine Finset.sum_le_sum fun a _ => ?_
      rw [l2_abs, hδ]
      exact (l2_finset_sum_le _ _).trans (Finset.sum_le_sum fun j _ => hF a j)
    _ ≤ _ := by
      simp only [← Finset.sum_mul]
      rw [add_mul, one_mul]
      exact le_add_of_nonneg_left hR

/-- Each selected matrix belongs to exactly one of the two perturbed copies. -/
private lemma paired_matrix_distance (k : ℕ) (u p q : I n → ℝ) {R : ℝ}
    (hR : 0 ≤ R) (hRn : R ≤ Real.sqrt n) (href : E.reference u R)
    (hp : sqDist p u ≤ R ^ 2) (hq : sqDist q u ≤ R ^ 2) (x x' : Fin n → ℝ) :
    l2 (opB (E.prog.tr k) (blk (zeroExtend (E.draw p q).2) (E.prog.matIndex k)) x' -
        opB (E.prog.tr k) (blk (zeroExtend (E.draw u u).2) (E.prog.matIndex k)) x) ≤
      9 * l2 (x' - x) + R / Real.sqrt n * l2 x := by
  let W (w : I n → ℝ) (j : Idx M n) := w (.inr (.inl j))
  have hcopy (w : I n → ℝ) (hw : sqDist w u ≤ R ^ 2) (m : Fin M) :=
    l2_opB_sub_le (E.prog.tr k) (V := W w) (W := W u) m (href.1 m)
      (selected_distance hR hw (fun j : Idx M n => (.inr (.inl j) : I n))
        (fun _ _ h => Sum.inl.inj (Sum.inr.inj h))) hRn x x'
  cases hm : E.prog.mat k with
  | none =>
    have hz (w v : I n → ℝ) (y : Fin n → ℝ) :
        opB (E.prog.tr k) (blk (zeroExtend (E.draw w v).2) (E.prog.matIndex k)) y = 0 := by
      funext i
      cases ht : E.prog.tr k <;>
        simp [opB, ht, Program.matIndex, hm, zeroExtend, blk, Ops.linear_apply, Ops.linearT_apply]
    rw [hz, hz, sub_self]
    simpa only [show l2 (0 : Fin n → ℝ) = 0 by simp [l2]] using
      add_nonneg (mul_nonneg (by norm_num : (0 : ℝ) ≤ 9) (l2_nonneg (x' - x)))
        (mul_nonneg (div_nonneg hR (Real.sqrt_nonneg _)) (l2_nonneg x))
  | some m =>
    revert hm
    refine Fin.addCases (motive := fun m => E.prog.mat k = some m →
      l2 (opB (E.prog.tr k) (blk (zeroExtend (E.draw p q).2) (E.prog.matIndex k)) x' -
          opB (E.prog.tr k) (blk (zeroExtend (E.draw u u).2) (E.prog.matIndex k)) x) ≤
        9 * l2 (x' - x) + R / Real.sqrt n * l2 x) ?_ ?_ m
    · intro a ha
      have hl (w v : I n → ℝ) : blk (zeroExtend (E.draw w v).2) (Fin.castAdd M a).castSucc =
          blk (W w) a := by
        funext i l
        simp [zeroExtend, blk, PairedMoment.draw, W]
      have hmi : E.prog.matIndex k = (Fin.castAdd M a).castSucc := by simp [Program.matIndex, ha]
      rw [hmi, hl, hl]
      exact hcopy p hp a
    · intro a ha
      have hr (w v : I n → ℝ) : blk (zeroExtend (E.draw w v).2) (Fin.natAdd M a).castSucc =
          blk (W v) a := by
        funext i l
        simp only [zeroExtend, blk, PairedMoment.draw, W, Fin.snoc_castSucc, Fin.addCases_right]
      have hmi : E.prog.matIndex k = (Fin.natAdd M a).castSucc := by simp [Program.matIndex, ha]
      rw [hmi, hr, hr]
      exact hcopy q hq a

/-- Extending execution preserves each earlier row register. -/
private lemma paired_rows_prefix (q : Draw (M + M) E.seeds n) {k K : ℕ} (hk : k ≤ K)
    (i : Fin n) (j : Fin k) :
    E.prog.rows K 0 q i (Fin.castLE hk j) = E.prog.rows k 0 q i j := by
  induction K with
  | zero =>
    have h : k = 0 := by omega
    subst k
    exact Fin.elim0 j
  | succ K ih =>
    by_cases h : k ≤ K
    · have hj : Fin.castLE hk j = (Fin.castLE h j).castSucc := Fin.ext rfl
      rw [hj]
      change Fin.snoc (α := fun _ => ℝ) (E.prog.rows K 0 q i) _ (Fin.castLE h j).castSucc = _
      rw [Fin.snoc_castSucc]
      exact ih h
    · obtain rfl : k = K + 1 := by omega
      rfl

/-- A Moment is determined by the row prefix at its own instruction. -/
private lemma paired_moment_prefix (q : Draw (M + M) E.seeds n) {k K b : ℕ} (hk : k ≤ K) (hb : b ≤ k) :
    E.prog.momentAt K 0 q b = E.prog.momentAt k 0 q b := by
  revert hb
  induction b using Nat.strong_induction_on with
  | _ b ih =>
    intro hb
    change IV.momV (fixed E.prog.ψ 0) q.1 (E.prog.rows K 0 q) b =
      IV.momV (fixed E.prog.ψ 0) q.1 (E.prog.rows k 0 q) b
    rw [IV.momV_eq (ψ := fixed E.prog.ψ 0) q.1 (E.prog.rows K 0 q) b, dif_pos (hb.trans hk),
      IV.momV_eq (ψ := fixed E.prog.ψ 0) q.1 (E.prog.rows k 0 q) b, dif_pos hb]
    refine congrArg (fun x : ℝ => x / n) (Finset.sum_congr rfl fun i _ => ?_)
    have hs : (fun t : Fin b => IV.momV (fixed E.prog.ψ 0) q.1 (E.prog.rows K 0 q) t) =
        fun t : Fin b => IV.momV (fixed E.prog.ψ 0) q.1 (E.prog.rows k 0 q) t :=
      funext fun t => ih t t.isLt (t.isLt.le.trans hb)
    have hr : (fun j : Fin b => E.prog.rows K 0 q i (Fin.castLE (hb.trans hk) j)) =
        fun j : Fin b => E.prog.rows k 0 q i (Fin.castLE hb j) :=
      funext fun j => paired_rows_prefix E q hk i (Fin.castLE hb j)
    rw [hs, hr]

/-- A joint kernel has polynomial bounds for its reference values and its two-run error. -/
private lemma joint_execution_bound {a b : ℕ} {f : (Fin a → ℝ) → (Fin b → ℝ) → ℝ}
    (hf : Joint f) :
    ∃ (C : ℝ) (D : ℕ), 0 ≤ C ∧ 1 ≤ D ∧
      ∀ n {R A : ℝ} {m m' : Fin a → ℝ} {G G' : Fin n → Fin b → ℝ},
        1 ≤ R → R ≤ A → ‖m‖ ≤ R → (∀ i, ‖G i‖ ≤ R) →
        l2 (fun i => ‖G' i - G i‖) + Real.sqrt n * ‖m' - m‖ ≤ A →
        l2 (fun i => f m' (G' i) - f m (G i)) ≤ C * A ^ D ∧
          l2 (fun i => f m (G i)) ≤ Real.sqrt n * (C * A ^ D) := by
  obtain ⟨L, p, hf⟩ := hf
  let C₁ : ℝ := |L| * 7 ^ p
  let C₂ : ℝ := (|NoRank.stacked f 0| + |L|) * 3 ^ (p + 1)
  have h₁ : 0 ≤ C₁ := by
    dsimp [C₁]
    positivity
  have h₂ : 0 ≤ C₂ := by
    dsimp [C₂]
    positivity
  refine ⟨C₁ + C₂, p + 1, add_nonneg h₁ h₂, by omega, ?_⟩
  intro n R A m m' G G' hR hRA hm hG hE
  have hA : 0 ≤ A := zero_le_one.trans (hR.trans hRA)
  constructor
  · have h := l2_joint_le (S := 7 * A) (abs_nonneg L) (NoRank.jointPL_bound hf) hm hG
      (show 1 + 4 * R + 2 * (l2 (fun i => ‖G' i - G i‖) + Real.sqrt n * ‖m' - m‖) ≤ 7 * A by linarith)
    calc
      _ ≤ |L| * (7 * A) ^ p * A := h.trans (mul_le_mul_of_nonneg_left hE (by positivity))
      _ = C₁ * A ^ (p + 1) := by
        simp only [C₁, mul_pow, pow_succ]
        ring
      _ ≤ _ := mul_le_mul_of_nonneg_right (le_add_of_nonneg_right h₂) (pow_nonneg hA _)
  · apply l2_le_of_abs_le
    intro i
    have hg := hf.growth (Fin.append m (G i))
    simp only [NoRank.stacked, Fin.append_left, Fin.append_right] at hg
    have hsize : 1 + ‖Fin.append m (G i)‖ ≤ 3 * A := by
      linarith [Programs.norm_append_le m (G i), hG i]
    calc
      _ ≤ (|NoRank.stacked f 0| + |L|) * (1 + ‖Fin.append m (G i)‖) ^ (p + 1) := hg
      _ ≤ (|NoRank.stacked f 0| + |L|) * (3 * A) ^ (p + 1) :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hsize _) (by positivity)
      _ = C₂ * A ^ (p + 1) := by
        rw [mul_pow]
        ring
      _ ≤ _ := mul_le_mul_of_nonneg_right (le_add_of_nonneg_left h₁) (pow_nonneg hA _)

theorem paired_perturbation :
    ∃ (A : ℝ) (D : ℕ), ∀ n (u p q : I n → ℝ) (R : ℝ), 1 ≤ R → R ≤ Real.sqrt n →
      E.reference u R → sqDist p u ≤ R ^ 2 → sqDist q u ≤ R ^ 2 →
      |E.eval p q - E.eval u u| ≤ A * R ^ D / Real.sqrt n := by
  let Good (n : ℕ) (u p q : I n → ℝ) (R : ℝ) :=
    1 ≤ R ∧ R ≤ Real.sqrt n ∧ E.reference u R ∧ sqDist p u ≤ R ^ 2 ∧ sqDist q u ≤ R ^ 2
  let hist (k : ℕ) {n : ℕ} (V : Draw (M + M) E.seeds n) :=
    fun t : Fin k => E.prog.momentAt k 0 V t
  let rows (k : ℕ) {n : ℕ} (V : Draw (M + M) E.seeds n) (i : Fin n) :=
    Fin.append (V.1 i) (E.prog.rows k 0 V i)
  let err (k : ℕ) {n : ℕ} (V W : Draw (M + M) E.seeds n) :=
    l2 (fun i => ‖V.1 i - W.1 i‖) + l2 (fun i => ‖E.prog.rows k 0 V i - E.prog.rows k 0 W i‖) +
      Real.sqrt n * ‖hist k V - hist k W‖
  let coef {l : ℕ} (s : Fin l → ℝ) := Fin.append (0 : Fin 0 → ℝ) s
  have coef_norm {l : ℕ} (s : Fin l → ℝ) : ‖coef s‖ ≤ ‖s‖ := by
    simpa only [coef, norm_zero, max_eq_right (norm_nonneg s)] using
      Programs.Univ.norm_append_le (0 : Fin 0 → ℝ) s
  have args_error (k : ℕ) {n l : ℕ} (V W : Draw (M + M) E.seeds n) (s t : Fin l → ℝ) :
      l2 (fun i => ‖rows k V i - rows k W i‖) + Real.sqrt n * ‖coef s - coef t‖ ≤
        l2 (fun i => ‖V.1 i - W.1 i‖) + l2 (fun i => ‖E.prog.rows k 0 V i - E.prog.rows k 0 W i‖) +
          Real.sqrt n * ‖s - t‖ := by
    have hm : coef s - coef t = coef (s - t) := by
      simp only [coef, NoRank.append_sub, sub_self]
    rw [hm]
    apply add_le_add _ (mul_le_mul_of_nonneg_left (coef_norm _) (Real.sqrt_nonneg _))
    refine (l2_mono fun i => ?_).trans (l2_add_le _ _)
    rw [abs_of_nonneg (norm_nonneg _)]
    change ‖Fin.append (V.1 i) (E.prog.rows k 0 V i) -
      Fin.append (W.1 i) (E.prog.rows k 0 W i)‖ ≤
        ‖V.1 i - W.1 i‖ + ‖E.prog.rows k 0 V i - E.prog.rows k 0 W i‖
    rw [NoRank.append_sub]
    exact Programs.norm_append_le _ _
  have ref_rows (k : ℕ) (hk : k ≤ E.horizon) {n : ℕ} {u : I n → ℝ} {R : ℝ}
      (href : E.reference u R) (i : Fin n) : ‖rows k (E.draw u u) i‖ ≤ R := by
    refine (Programs.Univ.norm_append_le _ _).trans (max_le (href.2.1 i).1 ?_)
    have he : E.prog.rows k 0 (E.draw u u) i =
        fun j => E.prog.rows E.horizon 0 (E.draw u u) i (Fin.castLE hk j) :=
      funext fun j => (paired_rows_prefix E (E.draw u u) hk i j).symm
    rw [he]
    exact (Programs.norm_comp_castLE_le hk _).trans (href.2.1 i).2
  have ref_hist (k : ℕ) (hk : k ≤ E.horizon) {n : ℕ} {u : I n → ℝ} {R : ℝ}
      (hR : 0 ≤ R) (href : E.reference u R) : ‖coef (hist k (E.draw u u))‖ ≤ R := by
    refine (coef_norm _).trans ((pi_norm_le_iff_of_nonneg hR).2 fun t => ?_)
    change ‖E.prog.momentAt k 0 (E.draw u u) t‖ ≤ R
    rw [← paired_moment_prefix E (E.draw u u) hk t.isLt.le, Real.norm_eq_abs]
    exact href.2.2 (Fin.castLE (Nat.le_succ_of_le hk) t)
  have hist_succ (k : ℕ) {n : ℕ} (V : Draw (M + M) E.seeds n) :
      hist (k + 1) V = Fin.snoc (hist k V) (E.prog.momentAt k 0 V k) := by
    funext t
    refine Fin.lastCases ?_ (fun j => ?_) t
    · simpa only [hist, Fin.snoc_last, Fin.val_last] using
        paired_moment_prefix E V (Nat.le_succ k) (le_refl k)
    · simpa only [hist, Fin.snoc_castSucc, Fin.val_castSucc] using
        paired_moment_prefix E V (Nat.le_succ k) j.isLt.le
  have moment_read (k : ℕ) {n : ℕ} (V : Draw (M + M) E.seeds n) :
      E.prog.momentAt k 0 V k = (∑ i, E.prog.ψ k (coef (hist k V)) (rows k V i)) / n := by
    change IV.momV (fixed E.prog.ψ 0) V.1 (E.prog.rows k 0 V) k = _
    rw [IV.momV_eq (ψ := fixed E.prog.ψ 0) V.1 (E.prog.rows k 0 V) k, dif_pos (le_refl k)] <;> rfl
  have moment_error (k : ℕ) {n : ℕ} (V W : Draw (M + M) E.seeds n) :
      Real.sqrt n * |E.prog.momentAt k 0 V k - E.prog.momentAt k 0 W k| ≤
        l2 (fun i => E.prog.ψ k (coef (hist k V)) (rows k V i) -
          E.prog.ψ k (coef (hist k W)) (rows k W i)) := by
    rw [moment_read k V, moment_read k W, ← sub_div, ← Finset.sum_sub_distrib]
    exact sqrt_mul_abs_avg_le _
  obtain ⟨C₀, hC₀, hseed⟩ := paired_seed_distance E
  -- P68 R1: preserve all earlier rows and charge each Moment in units of √n.
  have prefix_bound (k : ℕ) (hk : k ≤ E.horizon) :
      ∃ (C : ℝ) (D : ℕ), 1 ≤ C ∧ 1 ≤ D ∧ ∀ n (u p q : I n → ℝ) R, Good n u p q R →
        err k (E.draw p q) (E.draw u u) ≤ C * R ^ D := by
    induction k with
    | zero =>
      refine ⟨C₀, 1, hC₀, le_rfl, fun n u p q R h => ?_⟩
      have hr (i : Fin n) : E.prog.rows 0 0 (E.draw p q) i - E.prog.rows 0 0 (E.draw u u) i = 0 :=
        Subsingleton.elim _ _
      have hm : hist 0 (E.draw p q) - hist 0 (E.draw u u) = 0 := Subsingleton.elim _ _
      have h0 (x : Fin 0 → ℝ) : ‖x‖ = 0 := by simp [Subsingleton.elim x 0]
      simpa [err, hr, hm, l2, h0] using hseed n u p q R (zero_le_one.trans h.1) h.2.2.2.1 h.2.2.2.2
    | succ k ih =>
      have hk' : k ≤ E.horizon := (Nat.le_succ k).trans hk
      obtain ⟨C, D, hC, hD, hprefix⟩ := ih hk'
      obtain ⟨Cφ, Dφ, hCφ, hDφ, hφ⟩ :=
        joint_execution_bound (E.inputs k (Nat.lt_of_succ_le hk))
      obtain ⟨Cψ, Dψ, hCψ, hDψ, hψ⟩ := joint_execution_bound (E.moments k hk')
      let L := Dφ + Dψ + 1
      let cX := |E.prog.σ k| * Cφ
      have hcX : 0 ≤ cX := mul_nonneg (abs_nonneg _) hCφ
      refine ⟨(1 + 10 * cX + Cψ) * C ^ L, D * L, ?_, ?_, ?_⟩
      · exact one_le_mul_of_one_le_of_one_le (by linarith) (one_le_pow₀ hC)
      · have hL : L ≠ 0 := by
          dsimp [L]
          omega
        exact Nat.one_le_iff_ne_zero.2 (Nat.mul_ne_zero (by omega) hL)
      intro n u p q R h
      obtain ⟨hR, hRn, href, hp, hq⟩ := h
      let W := E.draw u u
      let V := E.draw p q
      let B := C * R ^ D
      have hR0 : 0 ≤ R := zero_le_one.trans hR
      have hsqrt : 0 < Real.sqrt n := zero_lt_one.trans_le (hR.trans hRn)
      have hbase : R ≤ R ^ D := le_self_pow₀ hR (by omega)
      have hRB : R ≤ B := hbase.trans
        (le_mul_of_one_le_left (pow_nonneg hR0 _) hC)
      have hB : 1 ≤ B := hR.trans hRB
      have he : err k V W ≤ B := hprefix n u p q R ⟨hR, hRn, href, hp, hq⟩
      have hargs := (args_error k V W (hist k V) (hist k W)).trans he
      have hφ' := hφ n hR hRB (ref_hist k hk' hR0 href) (ref_rows k hk' href) hargs
      have hψ' := hψ n hR hRB (ref_hist k hk' hR0 href) (ref_rows k hk' href) hargs
      let input (Q : Draw (M + M) E.seeds n) (i : Fin n) :=
        E.prog.σ k * E.prog.input k (coef (hist k Q)) (rows k Q i)
      have hx : l2 (input V - input W) ≤ cX * B ^ Dφ := by
        have e : input V - input W = fun i => E.prog.σ k *
            (E.prog.input k (coef (hist k V)) (rows k V i) -
              E.prog.input k (coef (hist k W)) (rows k W i)) := by
          funext i
          simp only [Pi.sub_apply, input]
          ring
        rw [e, l2_const_mul]
        calc
          _ ≤ |E.prog.σ k| * (Cφ * B ^ Dφ) := mul_le_mul_of_nonneg_left hφ'.1 (abs_nonneg _)
          _ = _ := by
            dsimp [cX]
            ring
      have hxref : l2 (input W) ≤ Real.sqrt n * (cX * B ^ Dφ) := by
        change l2 (fun i => E.prog.σ k * _) ≤ _
        rw [l2_const_mul]
        calc
          _ ≤ |E.prog.σ k| * (Real.sqrt n * (Cφ * B ^ Dφ)) :=
            mul_le_mul_of_nonneg_left hφ'.2 (abs_nonneg _)
          _ = _ := by
            dsimp [cX]
            ring
      let next (Q : Draw (M + M) E.seeds n) :=
        opB (E.prog.tr k) (blk (zeroExtend Q.2) (E.prog.matIndex k)) (input Q)
      have hg : l2 (next V - next W) ≤ 9 * (cX * B ^ Dφ) + R * (cX * B ^ Dφ) := calc
        _ ≤ 9 * l2 (input V - input W) + R / Real.sqrt n * l2 (input W) :=
          paired_matrix_distance E k u p q hR0 hRn href hp hq (input W) (input V)
        _ ≤ 9 * (cX * B ^ Dφ) + R / Real.sqrt n * (Real.sqrt n * (cX * B ^ Dφ)) :=
          add_le_add (mul_le_mul_of_nonneg_left hx (by norm_num))
            (mul_le_mul_of_nonneg_left hxref (div_nonneg hR0 hsqrt.le))
        _ = _ := by field_simp [hsqrt.ne'] <;> ring
      have hrow :
          l2 (fun i => ‖E.prog.rows (k + 1) 0 V i - E.prog.rows (k + 1) 0 W i‖) ≤
            l2 (fun i => ‖E.prog.rows k 0 V i - E.prog.rows k 0 W i‖) + l2 (next V - next W) := by
        rw [← l2_abs (next V - next W)]
        refine (l2_mono fun i => ?_).trans (l2_add_le _ _)
        rw [abs_of_nonneg (norm_nonneg _)]
        exact norm_snoc_sub_le _ _ _ _
      have hm : Real.sqrt n * |E.prog.momentAt k 0 V k - E.prog.momentAt k 0 W k| ≤ Cψ * B ^ Dψ :=
        (moment_error k V W).trans hψ'.1
      have hhist : Real.sqrt n * ‖hist (k + 1) V - hist (k + 1) W‖ ≤
          Real.sqrt n * ‖hist k V - hist k W‖ + Cψ * B ^ Dψ := by
        rw [hist_succ k V, hist_succ k W]
        calc
          _ ≤ Real.sqrt n * (‖hist k V - hist k W‖ +
              |E.prog.momentAt k 0 V k - E.prog.momentAt k 0 W k|) :=
            mul_le_mul_of_nonneg_left (norm_snoc_sub_le _ _ _ _) hsqrt.le
          _ ≤ _ := by
            rw [mul_add]
            exact add_le_add_right hm _
      have hφL : Dφ + 1 ≤ L := by
        dsimp [L]
        omega
      have hψL : Dψ ≤ L := by
        dsimp [L]
        omega
      have hBpow : B ≤ B ^ L := le_self_pow₀ hB (by omega)
      have hφpow : cX * B ^ Dφ ≤ cX * B ^ L :=
        mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hB (by omega)) hcX
      have hRφ : R * (cX * B ^ Dφ) ≤ cX * B ^ L := calc
        _ ≤ B * (cX * B ^ Dφ) :=
          mul_le_mul_of_nonneg_right hRB (mul_nonneg hcX (pow_nonneg (zero_le_one.trans hB) _))
        _ = cX * B ^ (Dφ + 1) := by
          rw [pow_succ]
          ring
        _ ≤ _ := mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hB hφL) hcX
      have hψpow : Cψ * B ^ Dψ ≤ Cψ * B ^ L :=
        mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hB hψL) hCψ
      calc
        err (k + 1) V W ≤ err k V W + l2 (next V - next W) + Cψ * B ^ Dψ := by
          dsimp only [err]
          nlinarith only [hrow, hhist]
        _ ≤ B + (9 * (cX * B ^ Dφ) + R * (cX * B ^ Dφ)) + Cψ * B ^ Dψ :=
          add_le_add (add_le_add he hg) le_rfl
        _ ≤ B ^ L + (9 * (cX * B ^ L) + cX * B ^ L) + Cψ * B ^ L :=
          add_le_add (add_le_add hBpow (add_le_add (mul_le_mul_of_nonneg_left hφpow (by norm_num)) hRφ)) hψpow
        _ = (1 + 10 * cX + Cψ) * B ^ L := by ring
        _ = _ := by
          dsimp only [B]
          rw [mul_pow, ← pow_mul]
          ring
  let K := E.horizon
  obtain ⟨C, D, hC, hD, hpre⟩ := prefix_bound K le_rfl
  obtain ⟨Cψ, Dψ, hCψ, hDψ, hψ⟩ := joint_execution_bound (E.moments K le_rfl)
  let full {n : ℕ} (V : Draw (M + M) E.seeds n) :=
    fun t : Fin (K + 1) => E.prog.momentAt K 0 V t
  have full_snoc {n : ℕ} (V : Draw (M + M) E.seeds n) :
      full V = Fin.snoc (hist K V) (E.prog.momentAt K 0 V K) :=
    (Fin.snoc_init_self (q := full V)).symm
  let A₀ := (1 + Cψ) * C ^ Dψ
  let D₀ := D * Dψ
  have hf (n : ℕ) (u p q : I n → ℝ) (R : ℝ) (h : Good n u p q R) :
      let V := E.draw p q
      let W := E.draw u u
      R ≤ A₀ * R ^ D₀ ∧ Real.sqrt n * ‖full V - full W‖ ≤ A₀ * R ^ D₀ ∧
        l2 (fun i => ‖rows K V i - rows K W i‖) + Real.sqrt n * ‖coef (full V) - coef (full W)‖ ≤
          A₀ * R ^ D₀ := by
    obtain ⟨hR, hRn, href, hp, hq⟩ := h
    let V := E.draw p q
    let W := E.draw u u
    let B := C * R ^ D
    have hR0 : 0 ≤ R := zero_le_one.trans hR
    have hbase : R ≤ R ^ D := le_self_pow₀ hR (by omega)
    have hRB : R ≤ B := hbase.trans
      (le_mul_of_one_le_left (pow_nonneg hR0 _) hC)
    have hB : 1 ≤ B := hR.trans hRB
    have he : err K V W ≤ B := hpre n u p q R ⟨hR, hRn, href, hp, hq⟩
    have hψ' := hψ n hR hRB (ref_hist K le_rfl hR0 href) (ref_rows K le_rfl href)
      ((args_error K V W (hist K V) (hist K W)).trans he)
    have hm := (moment_error K V W).trans hψ'.1
    have hd : Real.sqrt n * ‖full V - full W‖ ≤
        Real.sqrt n * ‖hist K V - hist K W‖ + Cψ * B ^ Dψ := by
      rw [full_snoc V, full_snoc W]
      calc
        _ ≤ Real.sqrt n * (‖hist K V - hist K W‖ +
            |E.prog.momentAt K 0 V K - E.prog.momentAt K 0 W K|) :=
          mul_le_mul_of_nonneg_left (norm_snoc_sub_le _ _ _ _) (Real.sqrt_nonneg _)
        _ ≤ _ := by
          rw [mul_add]
          exact add_le_add_right hm _
    have hBd : B ≤ B ^ Dψ := le_self_pow₀ hB (by omega)
    have hfactor : (1 + Cψ) * B ^ Dψ = A₀ * R ^ D₀ := by
      dsimp only [B, A₀, D₀]
      rw [mul_pow, ← pow_mul]
      ring
    have he' : l2 (fun i => ‖V.1 i - W.1 i‖) +
        l2 (fun i => ‖E.prog.rows K 0 V i - E.prog.rows K 0 W i‖) +
        Real.sqrt n * ‖full V - full W‖ ≤ A₀ * R ^ D₀ := by
      rw [← hfactor]
      dsimp only [err] at he
      nlinarith only [he, hd, hBd]
    refine ⟨?_, ?_, (args_error K V W (full V) (full W)).trans he'⟩
    · rw [← hfactor]
      exact hRB.trans (hBd.trans (le_mul_of_one_le_left
        (pow_nonneg (zero_le_one.trans hB) _) (by linarith)))
    · exact (le_add_of_nonneg_left (add_nonneg (l2_nonneg _) (l2_nonneg _))).trans he'
  cases hr : E.read with
  | moment b =>
    refine ⟨A₀, D₀, fun n u p q R hR hRn href hp hq => ?_⟩
    have hs : 0 < Real.sqrt n := zero_lt_one.trans_le (hR.trans hRn)
    have hd := (hf n u p q R ⟨hR, hRn, href, hp, hq⟩).2.1
    simp only [PairedMoment.eval, hr, Program.eval]
    apply (le_div_iff₀ hs).2
    rw [mul_comm]
    refine (mul_le_mul_of_nonneg_left ?_ hs.le).trans hd
    simpa only [full, Pi.sub_apply, Real.norm_eq_abs] using
      norm_le_pi_norm (full (E.draw p q) - full (E.draw u u)) b
  | test f =>
    have hreg : Joint f := by simpa only [hr, Readout.Regular] using E.regular
    obtain ⟨Cf, Df, _, _, htest⟩ := joint_execution_bound hreg
    refine ⟨Cf * A₀ ^ Df, D₀ * Df, fun n u p q R hR hRn href hp hq => ?_⟩
    let W := E.draw u u
    have hfull : ‖coef (full W)‖ ≤ R := (coef_norm _).trans ((pi_norm_le_iff_of_nonneg
      (zero_le_one.trans hR)).2 fun t => by
        simpa only [full, Real.norm_eq_abs] using href.2.2 t)
    have hb := hf n u p q R ⟨hR, hRn, href, hp, hq⟩
    have hdiff := htest n hR hb.1 hfull (ref_rows K le_rfl href) hb.2.2
    simp only [PairedMoment.eval, hr, Program.eval]
    rw [← sub_div, ← Finset.sum_sub_distrib]
    refine (abs_avg_le hdiff.1).trans_eq ?_
    rw [mul_pow, ← pow_mul]
    ring

end Perturbation

/-- Two perturbed executions can be compared to one tied reference draw by P68 (9), (12)-(18), R1. -/
theorem paired_moment_stable {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω)
    (u : ∀ n, Ω → I n → ℝ) (hu : ∀ n, MeasurePreserving (u n) ν (stdG (I n))) :
    ∀ᵐ ω ∂ν, ∀ R ε : ℝ, 0 < ε → ∀ᶠ n in atTop, ∀ p q : I n → ℝ,
      sqDist p (u n ω) ≤ R → sqDist q (u n ω) ≤ R →
      |E.eval p q - E.eval (u n ω) (u n ω)| < ε := by
  obtain ⟨A, D, hpert⟩ := paired_perturbation E
  let δ : ℝ := 1 / (4 * ((D : ℝ) + 1))
  have hD : 0 ≤ (D : ℝ) := Nat.cast_nonneg D
  have hden : 0 < (4 : ℝ) * ((D : ℝ) + 1) := by positivity
  have hδ : 0 < δ := div_pos zero_lt_one hden
  have hδHalf : δ ≤ 1 / 2 := (div_le_iff₀ hden).2 (by linarith)
  have hδD : δ * (D : ℝ) < 1 / 2 := calc
    δ * (D : ℝ) = (D : ℝ) / (4 * ((D : ℝ) + 1)) := by
      dsimp only [δ]
      ring
    _ < 1 / 2 := (div_lt_iff₀ hden).2 (by linarith)
  have hgrow : Tendsto (fun n : ℕ => (n : ℝ) ^ δ) atTop atTop :=
    (tendsto_rpow_atTop hδ).comp tendsto_natCast_atTop_atTop
  have hdecay : Tendsto (fun n : ℕ => A * (n : ℝ) ^ (δ * (D : ℝ) - 1 / 2)) atTop (𝓝 0) := by
    simpa only [neg_sub, mul_zero, Function.comp_def] using
      ((tendsto_rpow_neg_atTop (sub_pos.mpr hδD)).comp tendsto_natCast_atTop_atTop).const_mul A
  filter_upwards [reference_event E δ hδ ν u hu] with ω href
  intro R ε hε
  filter_upwards [href, hgrow.eventually_ge_atTop R, eventually_ge_atTop (1 : ℕ),
    hdecay.eventually (gt_mem_nhds hε)] with n hrefn hR hn hsmall
  intro p q hp hq
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hnpos : (0 : ℝ) < n := zero_lt_one.trans_le hn'
  have hpow : 1 ≤ (n : ℝ) ^ δ := calc
    1 = (n : ℝ) ^ (0 : ℝ) := (Real.rpow_zero _).symm
    _ ≤ (n : ℝ) ^ δ := Real.rpow_le_rpow_of_exponent_le hn' hδ.le
  have hsqrt : (n : ℝ) ^ δ ≤ Real.sqrt n := by
    rw [Real.sqrt_eq_rpow]
    exact Real.rpow_le_rpow_of_exponent_le hn' hδHalf
  have hR' : R ≤ ((n : ℝ) ^ δ) ^ 2 := calc
    R ≤ (n : ℝ) ^ δ := hR
    _ = (n : ℝ) ^ δ * 1 := (mul_one _).symm
    _ ≤ ((n : ℝ) ^ δ) ^ 2 := by
      rw [pow_two]
      exact mul_le_mul_of_nonneg_left hpow (zero_le_one.trans hpow)
  calc
    |E.eval p q - E.eval (u n ω) (u n ω)| ≤ A * ((n : ℝ) ^ δ) ^ D / Real.sqrt n :=
      hpert n (u n ω) p q ((n : ℝ) ^ δ) hpow hsqrt hrefn (hp.trans hR') (hq.trans hR')
    _ = A * (n : ℝ) ^ (δ * (D : ℝ) - 1 / 2) := by
      rw [mul_div_assoc, ← Real.rpow_mul_natCast hnpos.le, Real.sqrt_eq_rpow, ← Real.rpow_sub hnpos]
    _ < ε := hsmall

variable {s K : ℕ} (N : Network d s e v M K)

def mixedNTK (u w : I n → ℝ) (x y : Input s d) : ℝ :=
  ∑ j, direction N u x j * direction N w y j

/-- A reverse pass stores one scaled column signal and two row factors per use of a square parameter. -/
structure GradientTape (d e v M : ℕ) where
  seeds : ℕ
  horizon : ℕ
  prog : Program M seeds 0
  loading : Fin seeds → RowKey d e v → ℝ
  inputs : ∀ k < horizon, Joint (prog.input k)
  moments : ∀ k ≤ horizon, Joint (prog.ψ k)
  uses : ℕ
  owner : Fin uses → Fin M
  left : Fin uses → Test 0 seeds horizon
  right : Fin uses → Test 0 seeds horizon
  column : RowKey d e v → Test 0 seeds horizon
  leftPL : ∀ j, Joint (left j)
  rightPL : ∀ j, Joint (right j)
  columnPL : ∀ j, Joint (column j)

def GradientTape.signal (A : GradientTape d e v M) (f : Test 0 A.seeds A.horizon)
    (w : I n → ℝ) (i : Fin n) : ℝ :=
  let q : Draw M A.seeds n := (fun l a => ∑ j, A.loading a j * rowParameter w l j,
    fun j => w (.inr (.inl j)))
  f (Fin.append (0 : Fin 0 → ℝ) fun t : Fin (A.horizon + 1) => A.prog.momentAt A.horizon 0 q t)
    (Fin.append (q.1 i) (A.prog.rows A.horizon 0 q i))

def GradientTape.entry (A : GradientTape d e v M) (w : I n → ℝ) : I n → ℝ
  | .inl (a,i,j) => A.signal (A.column (.inl (a,j))) w i / Real.sqrt n
  | .inr (.inl (m,i,j)) => (∑ t, if A.owner t = m then
      A.signal (A.left t) w i * A.signal (A.right t) w j else 0) / n
  | .inr (.inr (.inl (a,i))) => A.signal (A.column (.inr (.inl a))) w i / Real.sqrt n
  | .inr (.inr (.inr i)) => A.signal (A.column (.inr (.inr ()))) w i / Real.sqrt n

/-- A shared Moment adjoint is broadcast back to rows, while row adjoints are summed into shared scalars [T:1576-1585]. -/
theorem gate_pullback {p q n : ℕ} (f g : (Fin p → ℝ) → (Fin q → ℝ) → ℝ)
    (hf : RegularGate f) (hg : RegularGate g) (r : Fin n → ℝ) (c : ℝ)
    (m dm : Fin p → ℝ) (z dz : Fin n → Fin q → ℝ) :
    let objective := fun a : (Fin p → ℝ) × (Fin n → Fin q → ℝ) =>
      (∑ i, (r i * f a.1 (a.2 i) + c * g a.1 (a.2 i))) / Real.sqrt n
    fderiv ℝ objective (m,z) (dm,dz) =
      (∑ i, (r i * fderiv ℝ (NoRank.stacked f) (Fin.append m (z i)) (Fin.append dm (dz i)) +
        c * fderiv ℝ (NoRank.stacked g) (Fin.append m (z i)) (Fin.append dm (dz i)))) / Real.sqrt n := by
  dsimp only
  let X := (Fin p → ℝ) × (Fin n → Fin q → ℝ)
  let pack (i : Fin n) : X →L[ℝ] (Fin (p + q) → ℝ) :=
    ContinuousLinearMap.pi (Fin.append
      (fun j : Fin p => (ContinuousLinearMap.proj (R := ℝ) j).comp
        (ContinuousLinearMap.fst ℝ (Fin p → ℝ) (Fin n → Fin q → ℝ)))
      (fun j : Fin q => (ContinuousLinearMap.proj (R := ℝ) j).comp
        ((ContinuousLinearMap.proj (R := ℝ) i).comp
          (ContinuousLinearMap.snd ℝ (Fin p → ℝ) (Fin n → Fin q → ℝ)))))
  have hpack (i : Fin n) (a : X) : pack i a = Fin.append a.1 (a.2 i) := by
    funext j
    refine Fin.addCases (motive := fun j => pack i a j = Fin.append a.1 (a.2 i) j) ?_ ?_ j
    · intro j
      simp only [pack, ContinuousLinearMap.pi_apply, Fin.append_left] <;> rfl
    · intro j
      simp only [pack, ContinuousLinearMap.pi_apply, Fin.append_right] <;> rfl
  have hgate (k : (Fin p → ℝ) → (Fin q → ℝ) → ℝ) (hk : RegularGate k) (i : Fin n) :
      HasFDerivAt (fun a : X => k a.1 (a.2 i))
        ((fderiv ℝ (NoRank.stacked k) (Fin.append m (z i))).comp (pack i)) (m,z) := by
    have h := (hk.1 (pack i (m,z))).hasFDerivAt.comp (m,z) (pack i).hasFDerivAt
    simpa only [Function.comp_def, hpack, NoRank.stacked, Fin.append_left, Fin.append_right] using h
  have hsum := HasFDerivAt.fun_sum (u := Finset.univ) fun i _ =>
    ((hgate f hf i).const_mul (r i)).add ((hgate g hg i).const_mul c)
  have h := hsum.mul_const ((Real.sqrt n)⁻¹)
  simpa only [ContinuousLinearMap.sum_apply, ContinuousLinearMap.add_apply,
    ContinuousLinearMap.smul_apply, ContinuousLinearMap.comp_apply, smul_eq_mul, hpack,
    Pi.add_apply, div_eq_mul_inv, mul_comm] using congrArg (fun D : X →L[ℝ] ℝ => D (dm,dz)) h.fderiv

/-- The matrix pullback swaps its two factors for a transposed use and includes the factored-weight multiplier [T:1360,1530-1561]. -/
theorem matrix_pullback {n : ℕ} (tr : Bool) (σ : ℝ) (y x dx : Fin n → ℝ)
    (W dW : Fin n → Fin n → ℝ) :
    let run := fun (A : Fin n → Fin n → ℝ) (v : Fin n → ℝ) =>
      if tr then Ops.linearT (σ / Real.sqrt n) A v else Ops.linear (σ / Real.sqrt n) A v
    fderiv ℝ (fun p : (Fin n → Fin n → ℝ) × (Fin n → ℝ) => CLT.readout (run p.1 p.2) y)
      (W,x) (dW,dx) = CLT.readout (run dW x) y + CLT.readout (run W dx) y := by
  intro run
  let X := (Fin n → Fin n → ℝ) × (Fin n → ℝ)
  let scale : ℝ := σ / Real.sqrt n
  let coord (i j : Fin n) : X →L[ℝ] ℝ :=
    (ContinuousLinearMap.proj (R := ℝ) j).comp
      ((ContinuousLinearMap.proj (R := ℝ) i).comp
        (ContinuousLinearMap.fst ℝ (Fin n → Fin n → ℝ) (Fin n → ℝ)))
  let entry (i j : Fin n) : X →L[ℝ] ℝ := if tr then coord j i else coord i j
  let value (j : Fin n) : X →L[ℝ] ℝ :=
    (ContinuousLinearMap.proj (R := ℝ) j).comp
      (ContinuousLinearMap.snd ℝ (Fin n → Fin n → ℝ) (Fin n → ℝ))
  have hentry (i j : Fin n) (a : X) : entry i j a = if tr then a.1 j i else a.1 i j := by
    cases tr <;> rfl
  have hvalue (j : Fin n) (a : X) : value j a = a.2 j := rfl
  have hrun (A : Fin n → Fin n → ℝ) (v : Fin n → ℝ) (i : Fin n) :
      run A v i = (∑ j, (if tr then A j i else A i j) * v j) * scale := by
    cases tr
    · exact Ops.linear_apply _ A v i
    · change Ops.linearT scale A v i = (∑ j, A j i * v j) * scale
      simp only [Ops.linearT_apply, mul_comm]
  have hread (A : Fin n → Fin n → ℝ) (v : Fin n → ℝ) :
      CLT.readout (run A v) y =
        (∑ i, y i * ((∑ j, entry i j (A,v) * value j (A,v)) * scale)) / Real.sqrt n := by
    simp only [CLT.readout, hrun, hentry, hvalue]
  have hterm (i j : Fin n) : HasFDerivAt (fun a : X => entry i j a * value j a)
      (entry i j (W,x) • value j + value j (W,x) • entry i j) (W,x) :=
    (entry i j).hasFDerivAt.mul (value j).hasFDerivAt
  have hrow (i : Fin n) := HasFDerivAt.fun_sum (u := Finset.univ) fun j _ => hterm i j
  have hsum := HasFDerivAt.fun_sum (u := Finset.univ) fun i _ =>
    ((hrow i).mul_const scale).const_mul (y i)
  have h := hsum.mul_const ((Real.sqrt n)⁻¹)
  have hobjective : (fun a : X => CLT.readout (run a.1 a.2) y) =
      fun a => (∑ i, y i * ((∑ j, entry i j a * value j a) * scale)) * (Real.sqrt n)⁻¹ := by
    funext a
    rcases a with ⟨A, v⟩
    simpa only [div_eq_mul_inv] using hread A v
  rw [hobjective, h.fderiv, hread dW x, hread W dx]
  simp only [ContinuousLinearMap.sum_apply, ContinuousLinearMap.add_apply,
    ContinuousLinearMap.smul_apply, smul_eq_mul, hentry, hvalue, Finset.sum_add_distrib,
    add_mul, mul_add, div_eq_mul_inv, mul_comm, add_comm]

/-- Chain rule at the physical parameter slots, prior to contracting the gradients [T:1360,1517-1585]. -/
theorem executed_reverse_tape (hN : N.Regular) (x : Input s d) :
    ∃ A : GradientTape d e v M, ∀ n (w : I n → ℝ) j, A.entry w j = direction N w x j := by
  sorry

/-- Restrict a stacked gate to selected scalar and row coordinates. -/
private def tapeProject {a b c l : ℕ} (scalars : Fin a → Fin c) (rows : Fin b → Fin l)
    (f : (Fin a → ℝ) → (Fin b → ℝ) → ℝ) (m : Fin c → ℝ) (z : Fin l → ℝ) : ℝ :=
  f (m ∘ scalars) (z ∘ rows)

/-- Register relabeling preserves joint pseudo-Lipschitz bounds. -/
private theorem tapeProject_joint {a b c l : ℕ} (scalars : Fin a → Fin c) (rows : Fin b → Fin l)
    {f : (Fin a → ℝ) → (Fin b → ℝ) → ℝ} (hf : Joint f) :
    Joint (tapeProject scalars rows f) := by
  obtain ⟨L, p, hpl⟩ := hf
  let idx : Fin (a + b) → Fin (c + l) :=
    Fin.append (Fin.castAdd l ∘ scalars) (Fin.natAdd c ∘ rows)
  have hc : GenX.Plx (fun z => NoRank.stacked f (fun j => z (idx j))) :=
    LocPL.comp_pl hpl (Θ := ℝ) (θ₀ := 0) (F := fun j _ z => z (idx j))
      fun j => GenX.plx_coord (idx j)
  have hfun : NoRank.stacked (tapeProject scalars rows f) =
      fun z => NoRank.stacked f (fun j => z (idx j)) := by
    funext z
    simp only [NoRank.stacked, tapeProject, idx, Function.comp_def, Fin.append_left,
      Fin.append_right]
  show ∃ L p, Limits.PseudoLipschitz (NoRank.stacked (tapeProject scalars rows f)) L p
  rw [hfun]
  exact hc.pl

/-- Shift Moment slots while preserving the empty external-parameter block. -/
private def tapeMomentMap {k l : ℕ} (off : ℕ) (h : k + off ≤ l) : Fin (0 + k) → Fin (0 + l) :=
  Fin.append Fin.elim0 fun j => Fin.natAdd 0 ⟨(j : ℕ) + off, by
    have := j.isLt
    omega⟩

/-- Keep the selected seed columns and shift the executed matrix outputs. -/
private def tapeRowMap {S T k l : ℕ} (seed : Fin S → Fin T) (off : ℕ) (h : k + off ≤ l) :
    Fin (S + k) → Fin (T + l) :=
  Fin.append (Fin.castAdd l ∘ seed) fun j => Fin.natAdd T ⟨(j : ℕ) + off, by
    have := j.isLt
    omega⟩

/-- Relabeling a shifted kernel index along an equality of instruction indices is harmless. -/
private theorem tapeProject_index_cast {S T : ℕ} (seed : Fin S → Fin T) (off : ℕ) {j k : ℕ}
    (hj : j = k) (h1 : j + off ≤ k + off) (f : (n : ℕ) → Kernel 0 S n) :
    tapeProject (tapeMomentMap off h1) (tapeRowMap seed off h1) (f j) =
      tapeProject (tapeMomentMap off le_rfl) (tapeRowMap seed off le_rfl) (f k) := by
  subst hj
  rfl

/-- Later instructions leave prior matrix outputs unchanged. -/
private theorem tape_rows_prefix {X S n a b : ℕ} (P : Program X S 0) (p : Draw X S n)
    (h : a ≤ b) (i : Fin n) (j : Fin a) :
    P.rows b 0 p i (Fin.castLE h j) = P.rows a 0 p i j := by
  induction b, h using Nat.le_induction with
  | base => rfl
  | succ k hk ih =>
    change Fin.snoc (α := fun _ => ℝ) (P.rows k 0 p i) _ (Fin.castSucc (Fin.castLE hk j)) = _
    rw [Fin.snoc_castSucc]
    exact ih

/-- At an executed slot the Moment is the empirical average of its row kernel. -/
private theorem tape_moment_avg {X S n k j : ℕ} (P : Program X S 0) (p : Draw X S n) (h : j ≤ k) :
    P.momentAt k 0 p j =
      (∑ i, P.ψ j (Fin.append 0 fun t : Fin j => P.momentAt k 0 p t)
        (Fin.append (p.1 i) fun t : Fin j => P.rows k 0 p i (Fin.castLE h t))) / n :=
  (IV.momV_eq (ψ := fixed P.ψ 0) p.1 (P.rows k 0 p) j).trans (dif_pos h)

/-- A Moment has the same value in every prefix that contains it. -/
private theorem tape_moment_prefix {X S n a b : ℕ} (P : Program X S 0) (p : Draw X S n)
    (h : a ≤ b) : ∀ j ≤ a, P.momentAt b 0 p j = P.momentAt a 0 p j := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    intro hj
    have hm : (fun t : Fin j => P.momentAt b 0 p t) = fun t : Fin j => P.momentAt a 0 p t :=
      funext fun t => ih t t.isLt (t.isLt.le.trans hj)
    rw [tape_moment_avg P p (hj.trans h), tape_moment_avg P p hj]
    apply congrArg (fun x : ℝ => x / n)
    refine Finset.sum_congr rfl fun i _ => ?_
    have hr : (fun t : Fin j => P.rows b 0 p i (Fin.castLE (hj.trans h) t)) =
        fun t : Fin j => P.rows a 0 p i (Fin.castLE hj t) :=
      funext fun t => tape_rows_prefix P p h i (Fin.castLE hj t)
    rw [hm, hr]

/-- A relocated tape reads the original Moment and row arguments at each copied slot. -/
private theorem tape_copy {X Y S T n : ℕ} (P : Program X S 0) (Q : Program Y T 0)
    (p : Draw X S n) (q : Draw Y T n) (seed : Fin S → Fin T) (owner : Fin X → Fin Y) (off H : ℕ)
    (hs : ∀ i a, q.1 i (seed a) = p.1 i a)
    (hw : ∀ m i j, q.2 (owner m,i,j) = p.2 (m,i,j))
    (hmat : ∀ k < H, Q.mat (k + off) = (P.mat k).map owner)
    (htr : ∀ k < H, Q.tr (k + off) = P.tr k)
    (hσ : ∀ k < H, Q.σ (k + off) = P.σ k)
    (hφ : ∀ k < H, Q.input (k + off) =
      tapeProject (tapeMomentMap off le_rfl) (tapeRowMap seed off le_rfl) (P.input k))
    (hψ : ∀ k ≤ H, Q.ψ (k + off) =
      tapeProject (tapeMomentMap off le_rfl) (tapeRowMap seed off le_rfl) (P.ψ k)) :
    (∀ j ≤ H, Q.momentAt (j + off) 0 q (j + off) = P.momentAt j 0 p j) ∧
      ∀ j < H, ∀ i, Q.rows (j + off + 1) 0 q i (Fin.last (j + off)) =
        P.rows (j + 1) 0 p i (Fin.last j) := by
  have h : ∀ k ≤ H, (Q.momentAt (k + off) 0 q (k + off) = P.momentAt k 0 p k) ∧
      (k < H → ∀ i, Q.rows (k + off + 1) 0 q i (Fin.last (k + off)) =
        P.rows (k + 1) 0 p i (Fin.last k)) := by
    intro k
    induction k using Nat.strong_induction_on with
    | _ k ih =>
      intro hk
      have hm : (Fin.append (0 : Fin 0 → ℝ) (fun t : Fin (k + off) => Q.momentAt (k + off) 0 q t) ∘
          tapeMomentMap off le_rfl) = Fin.append 0 (fun t : Fin k => P.momentAt k 0 p t) := by
        funext t
        induction t using Fin.addCases with
        | left t => exact Fin.elim0 t
        | right t =>
          simp only [Function.comp_apply, tapeMomentMap, Fin.append_right]
          calc
            _ = Q.momentAt ((t : ℕ) + off) 0 q ((t : ℕ) + off) :=
              tape_moment_prefix Q q (by
                have := t.isLt
                omega) _ le_rfl
            _ = P.momentAt t 0 p t := (ih t t.isLt (t.isLt.le.trans hk)).1
            _ = _ := (tape_moment_prefix P p t.isLt.le t le_rfl).symm
      have hr (i : Fin n) : (Fin.append (q.1 i) (Q.rows (k + off) 0 q i) ∘
          tapeRowMap seed off le_rfl) = Fin.append (p.1 i) (P.rows k 0 p i) := by
        funext t
        induction t using Fin.addCases with
        | left t =>
          simpa only [Function.comp_apply, tapeRowMap, Fin.append_left] using hs i t
        | right t =>
          simp only [Function.comp_apply, tapeRowMap, Fin.append_right]
          calc
            _ = Q.rows ((t : ℕ) + off + 1) 0 q i (Fin.last ((t : ℕ) + off)) :=
              tape_rows_prefix Q q (by
                have := t.isLt
                omega) i _
            _ = P.rows (t + 1) 0 p i (Fin.last t) :=
              (ih t t.isLt (t.isLt.le.trans hk)).2 (t.isLt.trans_le hk) i
            _ = _ := (tape_rows_prefix P p (Nat.succ_le_of_lt t.isLt) i (Fin.last t)).symm
      constructor
      · rw [tape_moment_avg Q q (le_rfl : k + off ≤ k + off), tape_moment_avg P p (le_rfl : k ≤ k)]
        apply congrArg (fun a : ℝ => a / n)
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [hψ k hk, tapeProject, hm]
        exact congrArg (P.ψ k (Fin.append 0 fun t : Fin k => P.momentAt k 0 p t)) (hr i)
      · intro hk' i
        cases hp : P.mat k with
        | none =>
          have hq : Q.mat (k + off) = none := by
            rw [hmat k hk', hp]
            rfl
          rw [Q.rows_none hq, P.rows_none hp]
        | some m =>
          have hx : IV.inpV Q.σ (fixed Q.input 0) (fixed Q.ψ 0) q.1 (Q.rows (k + off) 0 q) =
              IV.inpV P.σ (fixed P.input 0) (fixed P.ψ 0) p.1 (P.rows k 0 p) := by
            funext l
            change Q.σ (k + off) * Q.input (k + off) _ _ = P.σ k * P.input k _ _
            rw [hσ k hk', hφ k hk', tapeProject, hm, hr l]
          have hq : Q.mat (k + off) = some (owner m) := by
            rw [hmat k hk', hp]
            rfl
          have hb : blk (zeroExtend q.2) (Q.matIndex (k + off)) = blk (zeroExtend p.2) (P.matIndex k) := by
            funext a b
            simpa only [blk, Program.matIndex, hq, hp, zeroExtend, Fin.snoc_castSucc] using hw m a b
          simp only [Program.rows, IV.gvarsV, Fin.snoc_last, htr k hk', hb, hx]
  exact ⟨fun j hj => (h j hj).1, fun j hj => (h j hj.le).2 hj⟩

/-- At any later stage the relocated terminal test reads the same values. -/
private theorem tape_copy_read {X Y S T n k H : ℕ} (P : Program X S 0) (Q : Program Y T 0)
    (p : Draw X S n) (q : Draw Y T n) (seed : Fin S → Fin T) (off : ℕ) (h : H + 1 + off ≤ k)
    (hs : ∀ i a, q.1 i (seed a) = p.1 i a)
    (hm : ∀ j ≤ H, Q.momentAt (j + off) 0 q (j + off) = P.momentAt j 0 p j)
    (hr : ∀ j < H, ∀ i, Q.rows (j + off + 1) 0 q i (Fin.last (j + off)) =
      P.rows (j + 1) 0 p i (Fin.last j))
    (f : Test 0 S H) (i : Fin n) :
    tapeProject (tapeMomentMap off h) (tapeRowMap seed off (by omega)) f
        (Fin.append 0 fun t : Fin k => Q.momentAt k 0 q t)
        (Fin.append (q.1 i) (Q.rows k 0 q i)) =
      f (Fin.append 0 fun t : Fin (H + 1) => P.momentAt H 0 p t)
        (Fin.append (p.1 i) (P.rows H 0 p i)) := by
  unfold tapeProject
  apply congrArg₂ f
  · funext t
    induction t using Fin.addCases with
    | left t => exact Fin.elim0 t
    | right t =>
      simp only [Function.comp_apply, tapeMomentMap, Fin.append_right]
      have ht : (t : ℕ) ≤ H := Nat.le_of_lt_succ t.isLt
      exact (tape_moment_prefix Q q (by omega : (t : ℕ) + off ≤ k) _ le_rfl).trans
        ((hm t ht).trans (tape_moment_prefix P p ht _ le_rfl).symm)
  · funext t
    induction t using Fin.addCases with
    | left t =>
      simpa only [Function.comp_apply, tapeRowMap, Fin.append_left] using hs i t
    | right t =>
      simp only [Function.comp_apply, tapeRowMap, Fin.append_right]
      have ht : (t : ℕ) + 1 ≤ H := Nat.succ_le_of_lt t.isLt
      exact (tape_rows_prefix Q q (by omega : (t : ℕ) + off + 1 ≤ k) i (Fin.last ((t : ℕ) + off))).trans
        ((hr t t.isLt i).trans (tape_rows_prefix P p ht i (Fin.last t)).symm)

/-- Finite sums of gates can use a common pseudo-Lipschitz degree. -/
private theorem tape_joint_sum {a b : ℕ} {α : Type*} [Fintype α]
    (f : α → (Fin a → ℝ) → (Fin b → ℝ) → ℝ) (hf : ∀ i, Joint (f i)) :
    Joint (fun m z => ∑ i, f i m z) := by
  classical
  have h (s : Finset α) : GenX.Plx (fun z => ∑ i ∈ s, NoRank.stacked (f i) z) := by
    induction s using Finset.induction_on with
    | empty =>
      simpa only [Finset.sum_empty] using (GenX.plx_const (m := a + b) 0)
    | @insert j s hj ih =>
      obtain ⟨_, _, hp⟩ := hf j
      simp only [Finset.sum_insert hj]
      exact GenX.Plx.add (LocPL.of_pl hp) ih
  exact (h Finset.univ).pl

/-- Products of row or Moment gates remain jointly pseudo-Lipschitz. -/
private theorem tape_joint_mul {a b : ℕ} {f g : (Fin a → ℝ) → (Fin b → ℝ) → ℝ}
    (hf : Joint f) (hg : Joint g) : Joint (fun m z => f m z * g m z) := by
  obtain ⟨_, _, hp⟩ := hf
  obtain ⟨_, _, hq⟩ := hg
  exact (GenX.Plx.mul (LocPL.of_pl hp) (LocPL.of_pl hq)).pl

/-- The normalized empirical pairing of two columns. -/
private def tapeAvg {n : ℕ} (f g : Fin n → ℝ) : ℝ := (∑ i, f i * g i) / n

/-- Square-root normalization on each gradient gives an ordinary Moment. -/
private theorem tape_column_gram {n : ℕ} (f g : Fin n → ℝ) :
    (∑ i, (f i / Real.sqrt n) * (g i / Real.sqrt n)) = tapeAvg f g := by
  calc
    _ = ∑ i, (f i * g i) / n := by
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [div_mul_div_comm, ← pow_two, Real.sq_sqrt (Nat.cast_nonneg n)]
    _ = _ := by simp only [tapeAvg, div_eq_mul_inv, Finset.sum_mul]

/-- Contracting two sums of outer products factors over their two axes. -/
private theorem tape_outer_gram {n : ℕ} {α β : Type*} [Fintype α] [Fintype β]
    (f g : α → Fin n → ℝ) (p q : β → Fin n → ℝ) :
    (∑ i, ∑ j, ((∑ a, f a i * g a j) / n) * ((∑ b, p b i * q b j) / n)) =
      ∑ a, ∑ b, tapeAvg (f a) (p b) * tapeAvg (g a) (q b) := by
  let term (i j : Fin n) (a : α) (b : β) := ((f a i * g a j) / n) * ((p b i * q b j) / n)
  calc
    _ = ∑ i, ∑ j, ∑ a, ∑ b, term i j a b := by
      simp only [term, div_eq_mul_inv, Finset.sum_mul]
      simp only [Finset.mul_sum]
    _ = ∑ i, ∑ a, ∑ j, ∑ b, term i j a b :=
      Finset.sum_congr rfl fun _ _ => Finset.sum_comm
    _ = ∑ a, ∑ i, ∑ j, ∑ b, term i j a b := Finset.sum_comm
    _ = ∑ a, ∑ i, ∑ b, ∑ j, term i j a b :=
      Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => Finset.sum_comm
    _ = ∑ a, ∑ b, ∑ i, ∑ j, term i j a b :=
      Finset.sum_congr rfl fun _ _ => Finset.sum_comm
    _ = _ := by
      simp only [term, tapeAvg, div_eq_mul_inv, Finset.sum_mul]
      simp only [Finset.mul_sum]
      refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      ring

/-- The physical matrix sum keeps every pair of uses of the same owner. -/
private theorem tape_gram (A B : GradientTape d e v M) (u w : I n → ℝ) :
    (∑ j, A.entry u j * B.entry w j) =
      (∑ a, ∑ b, if A.owner a = B.owner b then
        tapeAvg (A.signal (A.left a) u) (B.signal (B.left b) w) *
          tapeAvg (A.signal (A.right a) u) (B.signal (B.right b) w) else 0) +
      ∑ j, tapeAvg (A.signal (A.column j) u) (B.signal (B.column j) w) := by
  classical
  let la (a : Fin A.uses) := A.signal (A.left a) u
  let ra (a : Fin A.uses) := A.signal (A.right a) u
  let lb (b : Fin B.uses) := B.signal (B.left b) w
  let rb (b : Fin B.uses) := B.signal (B.right b) w
  let L (m : Fin M) (a : Fin A.uses) (i : Fin n) := if A.owner a = m then la a i else 0
  let R (m : Fin M) (b : Fin B.uses) (i : Fin n) := if B.owner b = m then lb b i else 0
  have hmat :
      (∑ m, ∑ i, ∑ j, A.entry u (.inr (.inl (m,i,j))) * B.entry w (.inr (.inl (m,i,j)))) =
        ∑ a, ∑ b, if A.owner a = B.owner b then tapeAvg (la a) (lb b) * tapeAvg (ra a) (rb b) else 0 := by
    calc
      _ = ∑ m, ∑ a, ∑ b, tapeAvg (L m a) (R m b) * tapeAvg (ra a) (rb b) := by
        refine Finset.sum_congr rfl fun m _ => ?_
        have ha (a : Fin A.uses) (i j : Fin n) :
            (if A.owner a = m then la a i * ra a j else 0) = L m a i * ra a j := by
          by_cases h : A.owner a = m <;> simp [L, h]
        have hb (b : Fin B.uses) (i j : Fin n) :
            (if B.owner b = m then lb b i * rb b j else 0) = R m b i * rb b j := by
          by_cases h : B.owner b = m <;> simp [R, h]
        change (∑ i, ∑ j, ((∑ a, if A.owner a = m then la a i * ra a j else 0) / n) *
          ((∑ b, if B.owner b = m then lb b i * rb b j else 0) / n)) = _
        simpa only [ha, hb] using (tape_outer_gram (L m) ra (R m) rb)
      _ = ∑ a, ∑ m, ∑ b, tapeAvg (L m a) (R m b) * tapeAvg (ra a) (rb b) := Finset.sum_comm
      _ = ∑ a, ∑ b, ∑ m, tapeAvg (L m a) (R m b) * tapeAvg (ra a) (rb b) :=
        Finset.sum_congr rfl fun _ _ => Finset.sum_comm
      _ = _ := by
        refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
        let x := if A.owner a = B.owner b then tapeAvg (la a) (lb b) * tapeAvg (ra a) (rb b) else 0
        have eq (m : Fin M) :
            tapeAvg (L m a) (R m b) * tapeAvg (ra a) (rb b) =
              if m = A.owner a then x else 0 := by
          by_cases h : m = A.owner a
          · subst m
            by_cases h' : A.owner a = B.owner b
            · simp [x, L, R, h']
            · simp [x, L, R, tapeAvg, h', Ne.symm h']
          · simp [L, tapeAvg, h, Ne.symm h]
        change (∑ m, _) = x
        simp only [eq, Finset.sum_ite_eq, Finset.sum_ite_eq', Finset.mem_univ, if_true]
  have hemb :
      (∑ a : Fin e, ∑ i : Fin n, ∑ j : Fin d,
        A.entry u (.inl (a,i,j)) * B.entry w (.inl (a,i,j))) =
        ∑ a : Fin e, ∑ j : Fin d, tapeAvg (A.signal (A.column (.inl (a,j))) u)
          (B.signal (B.column (.inl (a,j))) w) := by
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun j _ => tape_column_gram _ _
  simp only [Fintype.sum_sum_type, Fintype.sum_prod_type] at ⊢
  rw [hmat, hemb]
  have hunit (f : Unit → ℝ) : (∑ j, f j) = f () := by
    have h : (Finset.univ : Finset Unit) = {()} := by
      ext j
      cases j
      simp
    rw [h, Finset.sum_singleton]
  simp only [GradientTape.entry, hunit]
  simp_rw [tape_column_gram]
  ring

/-- Two fixed tapes can share a program prefix and take one Moment for each required row pairing. -/
theorem pair_gradient_tapes (A B : GradientTape d e v M) :
    ∃ E : PairedMoment d e v M, ∀ n (u w : I n → ℝ), E.eval u w = ∑ j, A.entry u j * B.entry w j := by
  classical
  let S := A.seeds + B.seeds
  let off := A.horizon + 1
  let base := off + B.horizon + 1
  let Key := ({ab : Fin A.uses × Fin B.uses // A.owner ab.1 = B.owner ab.2} × Bool) ⊕ RowKey d e v
  let C := Fintype.card Key
  let code : Key ≃ Fin C := Fintype.equivFin Key
  let H := base + C
  let sa : Fin A.seeds → Fin S := Fin.castAdd B.seeds
  let sb : Fin B.seeds → Fin S := Fin.natAdd A.seeds
  let ma : Fin M → Fin (M + M) := Fin.castAdd M
  let mb : Fin M → Fin (M + M) := Fin.natAdd M
  let sources : Key → Test 0 A.seeds A.horizon × Test 0 B.seeds B.horizon
    | .inl (ab, false) => (A.left ab.1.1, B.left ab.1.2)
    | .inl (ab, true) => (A.right ab.1.1, B.right ab.1.2)
    | .inr j => (A.column j, B.column j)
  have hsrc (j : Key) : Joint (sources j).1 ∧ Joint (sources j).2 := by
    cases j with
    | inl ab =>
      obtain ⟨ab, t⟩ := ab
      cases t
      · exact ⟨A.leftPL _, B.leftPL _⟩
      · exact ⟨A.rightPL _, B.rightPL _⟩
    | inr j => exact ⟨A.columnPL j, B.columnPL j⟩
  let liftA (k : ℕ) (hk : base ≤ k) (f : Test 0 A.seeds A.horizon) : Kernel 0 S k :=
    tapeProject (tapeMomentMap 0 (by
      dsimp [base, off] at hk
      omega))
      (tapeRowMap sa 0 (by
        dsimp [base, off] at hk
        omega)) f
  let liftB (k : ℕ) (hk : base ≤ k) (f : Test 0 B.seeds B.horizon) : Kernel 0 S k :=
    tapeProject (tapeMomentMap off (by
      dsimp [base] at hk
      omega))
      (tapeRowMap sb off (by
        dsimp [base] at hk
        omega)) f
  let pair (k : ℕ) (hk : base ≤ k) (j : Key) : Kernel 0 S k :=
    fun m z => liftA k hk (sources j).1 m z * liftB k hk (sources j).2 m z
  let Q : Program (M + M) S 0 := {
    mat k := if k < off then
      if k < A.horizon then (A.prog.mat k).map ma else none
      else if k - off < B.horizon then (B.prog.mat (k - off)).map mb else none
    tr k := if k < off then A.prog.tr k else B.prog.tr (k - off)
    σ k := if k < off then A.prog.σ k else B.prog.σ (k - off)
    φ k := if hk : k < off then
      tapeProject (tapeMomentMap 0 (by omega)) (tapeRowMap sa 0 (by omega)) (A.prog.input k)
      else tapeProject (tapeMomentMap off (by omega)) (tapeRowMap sb off (by omega)) (B.prog.input (k - off))
    ψ k := if hk : k < off then
      tapeProject (tapeMomentMap 0 (by omega)) (tapeRowMap sa 0 (by omega)) (A.prog.ψ k)
      else if hl : k < base then
        tapeProject (tapeMomentMap off (by omega)) (tapeRowMap sb off (by omega)) (B.prog.ψ (k - off))
      else if hh : k < H then pair k (by omega) (code.symm ⟨k - base, by
        dsimp [H] at hh
        omega⟩)
      else fun _ _ => 0 }
  have haφ (k : ℕ) (hk : k < A.horizon) :
      Q.input k = tapeProject (tapeMomentMap 0 le_rfl) (tapeRowMap sa 0 le_rfl) (A.prog.input k) := by
    have ho : k < off := Nat.lt_succ_of_lt hk
    cases hm : A.prog.mat k
    · simp only [Q, Program.input, if_pos ho, if_pos hk, dif_pos ho, hm,
        Option.map_none, tapeProject]
      rfl
    · simp only [Q, Program.input, if_pos ho, if_pos hk, dif_pos ho, hm,
        Option.map_some, tapeProject]
  have hbφ (k : ℕ) (hk : k < B.horizon) :
      Q.input (k + off) = tapeProject (tapeMomentMap off le_rfl) (tapeRowMap sb off le_rfl) (B.prog.input k) := by
    have ho : ¬k + off < off := by omega
    have hsub : k + off - off = k := by omega
    cases hm : B.prog.mat k
    · simp only [Q, Program.input, if_neg ho, hsub, if_pos hk, dif_neg ho, hm,
        Option.map_none, tapeProject]
      rfl
    · simp only [Q, Program.input, if_neg ho, hsub, if_pos hk, dif_neg ho, hm,
        Option.map_some, tapeProject]
      exact tapeProject_index_cast sb off hsub _ B.prog.φ
  have inputs (k : ℕ) (_ : k < H) : Joint (Q.input k) := by
    by_cases ho : k < off
    · by_cases hk : k < A.horizon
      · rw [haφ k hk]
        exact tapeProject_joint _ _ (A.inputs k hk)
      · simp only [Program.input, Q, if_pos ho, if_neg hk]
        exact (GenX.plx_const 0).pl
    · by_cases hk : k - off < B.horizon
      · have eq : k - off + off = k := by omega
        rw [← eq, hbφ _ hk]
        exact tapeProject_joint _ _ (B.inputs _ hk)
      · simp only [Program.input, Q, if_neg ho, if_neg hk]
        exact (GenX.plx_const 0).pl
  have moments (k : ℕ) (_ : k ≤ H) : Joint (Q.ψ k) := by
    by_cases ho : k < off
    · simp only [Q, dif_pos ho]
      exact tapeProject_joint _ _ (A.moments k (Nat.le_of_lt_succ ho))
    · by_cases hb : k < base
      · simp only [Q, dif_neg ho, dif_pos hb]
        exact tapeProject_joint _ _ (B.moments (k - off) (by
          dsimp [base] at hb
          omega))
      · by_cases hh : k < H
        · simp only [Q, dif_neg ho, dif_neg hb, dif_pos hh]
          apply tape_joint_mul
          · exact tapeProject_joint _ _ (hsrc _).1
          · exact tapeProject_joint _ _ (hsrc _).2
        · simp only [Q, dif_neg ho, dif_neg hb, dif_neg hh]
          exact (GenX.plx_const 0).pl
  let slot (j : Key) := base + (code j).val
  have hslot (j : Key) : slot j < H := Nat.add_lt_add_left (code j).isLt base
  let reg (j : Key) : Fin (0 + (H + 1)) := Fin.natAdd 0 ⟨slot j, Nat.lt_succ_of_lt (hslot j)⟩
  let score (m : Fin (0 + (H + 1)) → ℝ) (_ : Fin (S + H) → ℝ) :=
    (∑ a, ∑ b, if h : A.owner a = B.owner b then
      m (reg (.inl (⟨(a,b),h⟩,false))) * m (reg (.inl (⟨(a,b),h⟩,true))) else 0) +
      ∑ j, m (reg (.inr j))
  have hcoord (j : Key) : Joint (fun (m : Fin (0 + (H + 1)) → ℝ) (_ : Fin (S + H) → ℝ) => m (reg j)) :=
    (GenX.plx_coord (Fin.castAdd (S + H) (reg j))).pl
  have hscore : Joint score := by
    have hm : Joint (fun (m : Fin (0 + (H + 1)) → ℝ) (_ : Fin (S + H) → ℝ) =>
        ∑ a, ∑ b, if h : A.owner a = B.owner b then
          m (reg (.inl (⟨(a,b),h⟩,false))) * m (reg (.inl (⟨(a,b),h⟩,true))) else 0) := by
      apply tape_joint_sum
      intro a
      apply tape_joint_sum
      intro b
      by_cases h : A.owner a = B.owner b
      · simp only [dif_pos h]
        exact tape_joint_mul (hcoord _) (hcoord _)
      · simp only [dif_neg h]
        exact (GenX.plx_const 0).pl
    have hc := tape_joint_sum _ (fun j : RowKey d e v => hcoord (.inr j))
    obtain ⟨_, _, hp⟩ := hm
    obtain ⟨_, _, hq⟩ := hc
    exact (GenX.Plx.add (LocPL.of_pl hp) (LocPL.of_pl hq)).pl
  let load : Fin S → Bool → RowKey d e v → ℝ :=
    Fin.append (fun a b j => if b then 0 else A.loading a j)
      (fun a b j => if b then B.loading a j else 0)
  let E : PairedMoment d e v M := ⟨S, H, Q, load, inputs, moments, .test score, hscore⟩
  refine ⟨E, ?_⟩
  intro n u w
  by_cases hn : n = 0
  · subst n
    simp [PairedMoment.eval, E, Program.eval, Fintype.sum_sum_type, Fintype.sum_prod_type]
  let draw (T : GradientTape d e v M) (p : I n → ℝ) : Draw M T.seeds n :=
    (fun i a => ∑ j, T.loading a j * rowParameter p i j, fun j => p (.inr (.inl j)))
  let q := E.draw u w
  have hsa (i : Fin n) (a : Fin A.seeds) : q.1 i (sa a) = (draw A u).1 i a := by
    simp [q, E, PairedMoment.draw, sa, load, draw]
  have hsb (i : Fin n) (b : Fin B.seeds) : q.1 i (sb b) = (draw B w).1 i b := by
    simp [q, E, PairedMoment.draw, sb, load, draw]
  have hma (m : Fin M) (i j : Fin n) : q.2 (ma m,i,j) = (draw A u).2 (m,i,j) := by
    simp [q, E, PairedMoment.draw, ma, draw]
  have hmb (m : Fin M) (i j : Fin n) : q.2 (mb m,i,j) = (draw B w).2 (m,i,j) := by
    simp only [q, E, PairedMoment.draw, mb, draw, Fin.addCases_right]
  have hA := tape_copy A.prog Q (draw A u) q sa ma 0 A.horizon hsa hma
    (fun k hk => by
      simp only [Q, if_pos (show k + 0 < off by omega), if_pos (show k + 0 < A.horizon by omega)]
      rfl)
    (fun k hk => by
      simp only [Q, if_pos (show k + 0 < off by omega)]
      rfl)
    (fun k hk => by
      simp only [Q, if_pos (show k + 0 < off by omega)]
      rfl)
    haφ (fun k hk => by
      simp only [Q, dif_pos (show k + 0 < off by omega)]
      rfl)
  have hB := tape_copy B.prog Q (draw B w) q sb mb off B.horizon hsb hmb
    (fun k hk => by simp only [Q, if_neg (by omega : ¬k + off < off),
      show k + off - off = k by omega, if_pos hk])
    (fun k _ => by simp only [Q, if_neg (by omega : ¬k + off < off), show k + off - off = k by omega])
    (fun k _ => by simp only [Q, if_neg (by omega : ¬k + off < off), show k + off - off = k by omega])
    hbφ (fun k hk => by
      simp only [Q, dif_neg (by omega : ¬k + off < off),
        dif_pos (show k + off < base from by
          dsimp [base]
          omega)]
      exact tapeProject_index_cast sb off (by omega) _ B.prog.ψ)
  have hp (j : Key) : Q.momentAt H 0 q (slot j) =
      tapeAvg (A.signal (sources j).1 u) (B.signal (sources j).2 w) := by
    have hb : base ≤ slot j := by
      dsimp [slot]
      omega
    have ho : ¬slot j < off := by
      dsimp [base] at hb
      omega
    have hc : (⟨slot j - base, by
      have := (code j).isLt
      dsimp [slot]
      omega⟩ : Fin C) = code j :=
      Fin.ext (by
        dsimp [slot]
        omega)
    have heq : Q.ψ (slot j) = pair (slot j) hb j := by
      simp only [Q, dif_neg ho, dif_neg (Nat.not_lt.mpr hb), dif_pos (hslot j), hc, Equiv.symm_apply_apply]
    rw [tape_moment_prefix Q q (hslot j).le (slot j) le_rfl, tape_moment_avg Q q (le_rfl : slot j ≤ slot j), heq]
    unfold tapeAvg
    apply congrArg (fun a : ℝ => a / n)
    refine Finset.sum_congr rfl fun i _ => ?_
    have ha : A.horizon + 1 ≤ slot j := by
      dsimp [base, off] at hb
      omega
    have hb' : B.horizon + 1 + off ≤ slot j := by
      dsimp [base] at hb
      omega
    apply congrArg₂ (· * ·)
    · exact tape_copy_read A.prog Q (draw A u) q sa 0 ha hsa hA.1 hA.2 (sources j).1 i
    · exact tape_copy_read B.prog Q (draw B w) q sb off hb' hsb hB.1 hB.2 (sources j).2 i
  let m := Fin.append (0 : Fin 0 → ℝ) fun t : Fin (H + 1) => Q.momentAt H 0 q t
  have hm (j : Key) : m (reg j) = tapeAvg (A.signal (sources j).1 u) (B.signal (sources j).2 w) := by
    simpa only [m, reg, Fin.append_right] using hp j
  have hval (i : Fin n) : score m (Fin.append (q.1 i) (Q.rows H 0 q i)) =
      ∑ j, A.entry u j * B.entry w j := by
    rw [tape_gram]
    dsimp only [score]
    apply congrArg₂ (· + ·)
    · refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
      by_cases h : A.owner a = B.owner b
      · simp only [dif_pos h, if_pos h, hm, sources]
      · simp only [dif_neg h, if_neg h]
    · exact Finset.sum_congr rfl fun j _ => hm (.inr j)
  change (∑ i : Fin n, score m (Fin.append (q.1 i) (Q.rows H 0 q i))) / n = _
  simp only [hval, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  exact mul_div_cancel_left₀ _ (Nat.cast_ne_zero.mpr hn)

/-- Reverse-mode tape for the full mixed Jacobian Gram, including transposed uses and Moment adjoints [T:1360,1517-1585]. -/
theorem mixed_ntk_encoding (hN : N.Regular) (x y : Input s d) :
    ∃ E : PairedMoment d e v M, ∀ n (u w : I n → ℝ), E.eval u w = mixedNTK N u w x y := by
  obtain ⟨A, hA⟩ := executed_reverse_tape N hN x
  obtain ⟨B, hB⟩ := executed_reverse_tape N hN y
  obtain ⟨E, hE⟩ := pair_gradient_tapes A B
  exact ⟨E, fun n u w => by simpa only [mixedNTK, hA n u, hB n w] using hE n u w⟩

end TensorEngine.TPCor.TP2b
