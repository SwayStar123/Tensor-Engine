import TensorEngine.Proofs.Programs.ClipMom.Seed
import TensorEngine.Proofs.Programs.General.Special
import TensorEngine.Proofs.Programs.Measurable.RegressionForm
import TensorEngine.Proofs.StableDegree.Moments.GVar
import TensorEngine.Proofs.TransposeBounds.Chronology
import TensorEngine.Proofs.VardimReal.Plus

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs

variable {C : Type} [Fintype C]

def outerWidth (n : C → ℕ) : ℕ := univ.sup n

def rowIndex (n : C → ℕ) (c : C) (i : Fin (n c)) : Fin (outerWidth n) :=
  Fin.castLE (Finset.le_sup (Finset.mem_univ c)) i

abbrev Seeds (n : C → ℕ) (T : ℕ) := Fin (outerWidth n) → Fin T → ℝ

variable (S : Spec C)

/-- Moment-free with Borel inputs before the horizon T. -/
structure MeasProgram (T : ℕ) : Prop where
  momentFree : ∀ k < T, ∀ μ μ' u, S.φ k μ u = S.φ k μ' u
  measurable : ∀ k < T, Measurable fun u : Fin k → ℝ => S.σ k * S.φ k 0 u

theorem _root_.TensorEngine.VardimReal.PLProgram.toMeas {S : Spec C} {T : ℕ} {L : ℝ} {p : ℕ}
    (P : PLProgram S T L p) : MeasProgram S T :=
  ⟨P.momentFree, fun k hk => (P.pl k hk).continuous.measurable⟩

/-- Moment feedback with inputs and moment maps jointly Borel in (moments, row) before the horizon T. -/
structure MeasFbProgram (T : ℕ) : Prop where
  input : ∀ k < T, Measurable fun x : (Fin k → ℝ) × (Fin k → ℝ) => S.σ k * S.φ k x.1 x.2
  moment : ∀ b < T, Measurable fun x : (Fin b → ℝ) × (Fin b → ℝ) => S.ψ b x.1 x.2

omit [Fintype C] in
theorem _root_.TensorEngine.VardimReal.FeedbackPLProgram.toMeasFb {S : Spec C} {T : ℕ} {L : ℝ} {p : ℕ}
    (P : FeedbackPLProgram S T L p) : MeasFbProgram S T :=
  ⟨fun _ hk => (P.continuous_input hk).measurable, fun _ hb => (P.continuous_moment hb).measurable⟩

/-- Extract the actual rectangular arrays from independent square Gaussian matrices. -/
def cropWeights (n : C → ℕ) (W : Idx S.M (outerWidth n) → ℝ) : WIdx S n → ℝ :=
  crop S (N := fun _ => outerWidth n) (fun c => Finset.le_sup (mem_univ c)) (fun a => W (a.1, a.2))

theorem cropWeights_law (n : C → ℕ) :
    (matsLaw S.M (outerWidth n)).map (cropWeights S n) = law S n := by
  let N : C → ℕ := fun _ => outerWidth n
  -- At constant width, only the packaging of the matrix indices changes.
  let e : Idx S.M (outerWidth n) ≃ WIdx S N := (Equiv.sigmaEquivProd _ _).symm
  have he : (MeasurableEquiv.piCongrLeft (fun _ : WIdx S N => ℝ) e :
      (Idx S.M (outerWidth n) → ℝ) → WIdx S N → ℝ) = fun W a => W (a.1, a.2) := by
    funext W a
    obtain ⟨w, ij⟩ := a
    exact MeasurableEquiv.piCongrLeft_apply_apply (β := fun _ : WIdx S N => ℝ) e W (w, ij)
  have hreindex := measurePreserving_piCongrLeft
    (fun _ : WIdx S N => ProbabilityTheory.gaussianReal 0 1) e
  rw [he] at hreindex
  -- Restrict each relabelled square block to its target and source widths.
  have hN : ∀ c, n c ≤ N c := fun c => Finset.le_sup (mem_univ c)
  exact ((crop_measurePreserving S (n := n) (N := N) hN).comp hreindex).map_eq

variable [DecidableEq C]

/-- Discard the auxiliary coordinates before exposing any history to the rectangular program. -/
def cropHistory (n : C → ℕ) {k : ℕ} (G : Seeds n k) (t : Fin k) (i : ℕ) : ℝ :=
  if hi : i < n (S.outputClass t) then G (rowIndex n _ ⟨i, hi⟩) t else 0

/-- The ordinary forward input on an unmasked square row, extended by zero after the horizon. -/
def rowGate (T k : ℕ) (u : Fin k → ℝ) : ℝ :=
  if k < T then S.rowInput u k else 0

omit [Fintype C] in
/-- A moment-free gate ignores the frozen moments. -/
theorem rowGate_freeze {T : ℕ} (hmf : ∀ k < T, ∀ μ μ' u, S.φ k μ u = S.φ k μ' u) (α : ℕ → ℝ) :
    rowGate (S.freeze α) T = rowGate S T := by
  funext k u
  unfold rowGate Spec.rowInput
  split_ifs with hk
  · exact congrArg (S.σ k * ·) (hmf k hk _ 0 _)
  · rfl

omit [Fintype C] in
theorem rowGate_freeze_apply (T : ℕ) (α : ℕ → ℝ) (k : ℕ) (u : Fin k → ℝ) :
    rowGate (S.freeze α) T k u = if k < T then S.σ k * S.φ k (fun t : Fin k => α t) (fun t : Fin k =>
      if h : t.val < k then (if S.outputClass t = S.inputClass k then u ⟨t, h⟩ else 0) else 0) else 0 := rfl

omit [Fintype C] in
/-- Gate k reads the frozen moments below k only. -/
theorem rowGate_freeze_congr (T : ℕ) {α β : ℕ → ℝ} {k : ℕ} (h : ∀ t < k, α t = β t) :
    rowGate (S.freeze α) T k = rowGate (S.freeze β) T k := by
  have hμ : (fun t : Fin k => α t) = fun t : Fin k => β t := funext fun t => h t t.isLt
  funext u
  rw [rowGate_freeze_apply, rowGate_freeze_apply, hμ]

omit [Fintype C] in
/-- A moment reads row i of an executed vector only where the vector has row i. -/
theorem moments_congr_rows (n : C → ℕ) {a : ℕ} {H H' : Fin a → ℕ → ℝ}
    (h : ∀ (t : Fin a) (i : ℕ), i < n (S.outputClass t) → H t i = H' t i) (b : ℕ) :
    moments S n H b = moments S n H' b := by
  induction b using Nat.strong_induction_on with
  | _ b ih =>
    by_cases hb : b ≤ a
    · rw [moments, moments, dite_eq_left hb, dite_eq_left hb]
      have hm : (fun t : Fin b => moments S n H t) = fun t : Fin b => moments S n H' t := funext fun t => ih t t.isLt
      have hh : ∀ i : Fin (n (S.momentClass b)), history S (S.momentClass b) (fun t => H (Fin.castLE hb t)) i =
          history S (S.momentClass b) (fun t => H' (Fin.castLE hb t)) i := fun i => funext fun t => by
        unfold history
        split_ifs with ht
        · exact h _ i (by simpa only [Fin.coe_castLE, ← ht] using i.isLt)
        · rfl
      simp only [hm, hh]
    · rw [moments, moments, dite_eq_right hb, dite_eq_right hb]

/-- The rows of a square array in natural coordinates, zero beyond its height. -/
abbrev natRows {q k : ℕ} (G : Fin q → Fin k → ℝ) : Fin k → ℕ → ℝ := fun t => eg fun j => G j t

/-- On the rows that exist at profile n, the square array's natural rows are its crop. -/
theorem moments_natRows (n : C → ℕ) {k : ℕ} (G : Seeds n k) (b : ℕ) :
    moments S n (natRows G) b = moments S n (cropHistory S n G) b :=
  moments_congr_rows S n (fun t i hi => by
    simp only [natRows, eg, cropHistory, dif_pos hi]
    rw [dif_pos (show i < outerWidth n from hi.trans_le (le_sup (mem_univ _)))]
    rfl) b

/-- The padded query: √q/√n_s times the row input on the rows of its class (s the source of its matrix), so the
    square product (1/√q) W x̃ is the fan-in-normalized product in either orientation. Its moment reads are computed
    from the square array's natural rows, which are the rectangular history at q = max n (`moments_natRows`). -/
def paddedInput (T : ℕ) (n : C → ℕ) : GenX.InMap :=
  fun {q} k G i => if i.val < n (S.inputClass k) then
    (Real.sqrt q / Real.sqrt (n (S.source (S.mat k)))) *
      rowGate (S.freeze fun b => moments S n (natRows G) b) T k (G i) else 0

omit [Fintype C] in
/-- A moment-free program's padded query ignores its moment reads. -/
theorem paddedInput_momentFree {T : ℕ} (hmf : ∀ k < T, ∀ μ μ' u, S.φ k μ u = S.φ k μ' u) (n : C → ℕ) {q k : ℕ}
    (G : Fin q → Fin k → ℝ) (i : Fin q) :
    paddedInput S T n k G i = if i.val < n (S.inputClass k) then
      (Real.sqrt q / Real.sqrt (n (S.source (S.mat k)))) * rowGate S T k (G i) else 0 := by
  simp only [paddedInput, rowGate_freeze S hmf]

private theorem xin_paddedInput {T k : ℕ} (hk : k < T) (n : C → ℕ) (G : Seeds n k) (j : Fin (outerWidth n)) :
    GenX.xin (paddedInput S T n) G k j =
      if j.val < n (S.inputClass k) then
        scale (n (S.source (S.mat k))) (outerWidth n) * input S n (cropHistory S n G) j else 0 := by
  simp only [GenX.xin, dite_eq_left le_rfl, Fin.castLE_refl, paddedInput]
  by_cases hj : j.val < n (S.inputClass k)
  · simp only [if_pos hj, rowGate_freeze_apply, if_pos hk, scale, Real.sqrt_div (Nat.cast_nonneg _),
      input, moments_natRows]
    apply congrArg (fun u => (Real.sqrt (outerWidth n) / Real.sqrt (n (S.source (S.mat k)))) *
      (S.σ k * S.φ k (fun b : Fin k => moments S n (cropHistory S n G) b) u))
    funext t
    rw [dif_pos t.isLt]
    -- A matching history column contains row j because its width is the input width.
    by_cases hc : S.outputClass t = S.inputClass k
    · have ht : j.val < n (S.outputClass t) := by simpa only [hc] using hj
      -- Re-embedding the cropped row preserves its index, and the prefix preserves t.
      simp only [history, if_pos hc, cropHistory, dif_pos ht, rowIndex, Fin.eta]
      exact congrArg (fun r => G r t) (Fin.ext rfl)
    · simp only [history, if_neg hc]
  · simp only [if_neg hj]

private theorem crop_linear {T k : ℕ} (hk : k < T) (htr : S.tr k = false) (n : C → ℕ) (hn : ∀ c, 0 < n c)
    (W : Idx S.M (outerWidth n) → ℝ) (G : Seeds n k) (i : Fin (n (S.target (S.mat k)))) :
    Ops.linear (1 / Real.sqrt (outerWidth n)) (blk W (S.mat k))
        (GenX.xin (paddedInput S T n) G k) (rowIndex n (S.target (S.mat k)) i) =
      Ops.linear (factor S n (S.mat k)) (matrix S (cropWeights S n W) (S.mat k))
        (fun j => input S n (cropHistory S n G) j) i := by
  let c := S.source (S.mat k)
  let q := outerWidth n
  let a := blk W (S.mat k) (rowIndex n (S.target (S.mat k)) i)
  let x := input S n (cropHistory S n G)
  have hc : S.inputClass k = c := by simp [Spec.inputClass, htr, c]
  have hle : n c ≤ q := Finset.le_sup (mem_univ c)
  have hscale : scale (n c) q * (1 / Real.sqrt q) = factor S n (S.mat k) :=
    (factor_ratio (small := n c) ((hn c).trans_le hle)).symm
  -- Only the source columns survive, and their weights are the entries of the cropped matrix.
  simp only [Ops.linear_apply, xin_paddedInput S hk n G, hc, mul_ite, mul_zero]
  change (∑ j : Fin q, if j.val < n c then a j * (scale (n c) q * x j) else 0) *
      (1 / Real.sqrt q) = (∑ j : Fin (n c), a (Fin.castLE hle j) * x j) * factor S n (S.mat k)
  rw [sum_pad hle (fun j => a j * (scale (n c) q * x j))]
  -- Pull the common multiplier out of the sum and cancel the square normalization.
  calc
    _ = (scale (n c) q * ∑ j : Fin (n c), a (Fin.castLE hle j) * x j) * (1 / Real.sqrt q) := by
      rw [Finset.mul_sum]
      apply congrArg (fun z : ℝ => z * (1 / Real.sqrt q))
      exact Finset.sum_congr rfl fun j _ => mul_left_comm _ _ _
    _ = _ := by
      rw [← hscale]
      ring

/-- The transposed use: the target rows of the square transpose product are the rectangular one. -/
private theorem crop_linearT {T k : ℕ} (hk : k < T) (htr : S.tr k = true) (n : C → ℕ) (hn : ∀ c, 0 < n c)
    (W : Idx S.M (outerWidth n) → ℝ) (G : Seeds n k) (i : Fin (n (S.source (S.mat k)))) :
    Ops.linearT (1 / Real.sqrt (outerWidth n)) (blk W (S.mat k))
        (GenX.xin (paddedInput S T n) G k) (rowIndex n (S.source (S.mat k)) i) =
      Ops.linearT (factor S n (S.mat k)) (matrix S (cropWeights S n W) (S.mat k))
        (fun j => input S n (cropHistory S n G) j) i := by
  let c := S.target (S.mat k)
  let q := outerWidth n
  let σ := scale (n (S.source (S.mat k))) q
  let a := fun j => blk W (S.mat k) j (rowIndex n (S.source (S.mat k)) i)
  let x := input S n (cropHistory S n G)
  have hc : S.inputClass k = c := by simp [Spec.inputClass, htr, c]
  have hle : n c ≤ q := Finset.le_sup (mem_univ c)
  have hscale : σ * (1 / Real.sqrt q) = factor S n (S.mat k) :=
    (factor_ratio ((hn (S.source (S.mat k))).trans_le (Finset.le_sup (mem_univ _)))).symm
  simp only [Ops.linearT_apply, xin_paddedInput S hk n G, hc, ite_mul, zero_mul]
  change (∑ j : Fin q, if j.val < n c then σ * x j * a j else 0) * (1 / Real.sqrt q)
    = (∑ j : Fin (n c), x j * a (Fin.castLE hle j)) * factor S n (S.mat k)
  rw [sum_pad hle, ← hscale, Finset.sum_mul, Finset.sum_mul]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [Fin.coe_castLE]
  ring

/-- Cropping the square padded program with the transposes tr of S below T executes S. -/
theorem crop_execution {T k : ℕ} {tr : ℕ → Bool}
    (htr : ∀ k < T, tr k = S.tr k) (hk : k ≤ T) (n : C → ℕ) (hn : ∀ c, 0 < n c)
    (W : Idx S.M (outerWidth n) → ℝ) :
    cropHistory S n (GenX.gvarsT S.mat tr (paddedInput S T n) (outerWidth n) k W) =
      execute S n (cropWeights S n W) k := by
  induction k with
  | zero => exact funext fun t => t.elim0
  | succ k ih =>
    have hlt : k < T := hk
    let G := GenX.gvarsT S.mat tr (paddedInput S T n) (outerWidth n) k W
    have hG : cropHistory S n G = execute S n (cropWeights S n W) k := ih (Nat.le_of_succ_le hk)
    funext t
    refine Fin.lastCases ?_ (fun s => ?_) t
    · rw [execute, Fin.snoc_last, ← hG]
      let x := GenX.xin (paddedInput S T n) G k
      let y := if S.tr k then Ops.linearT (1 / Real.sqrt (outerWidth n)) (blk W (S.mat k)) x
        else Ops.linear (1 / Real.sqrt (outerWidth n)) (blk W (S.mat k)) x
      -- Both histories extend the new output vector by zero on natural coordinates.
      calc
        _ = eg (fun i : Fin (n (S.outputClass k)) => y (rowIndex n (S.outputClass k) i)) := by
          funext i
          by_cases hi : i < n (S.outputClass k)
          · simp only [cropHistory, Fin.val_last, eg, dif_pos hi, GenX.gvarsT, Fin.snoc_last, htr k hlt, y, x, G]
          · simp only [cropHistory, Fin.val_last, eg, dif_neg hi]
        _ = _ := by
          unfold next
          cases h : S.tr k
          · have hout : S.outputClass k = S.target (S.mat k) := by simp [Spec.outputClass, h]
            simp only [y, h, Bool.false_eq_true, ite_false]
            rw [hout]
            exact congrArg eg (funext fun i => crop_linear S hlt h n hn W G i)
          · have hout : S.outputClass k = S.source (S.mat k) := by simp [Spec.outputClass, h]
            simp only [y, h, ite_true]
            rw [hout]
            exact congrArg eg (funext fun i => crop_linearT S hlt h n hn W G i)
    · rw [execute, Fin.snoc_castSucc]
      refine Eq.trans ?_ (congrFun hG s)
      funext i
      by_cases hi : i < n (S.outputClass s)
      · simp only [cropHistory, Fin.val_castSucc, dif_pos hi, GenX.gvarsT, Fin.snoc_castSucc, G]
      · simp only [cropHistory, Fin.val_castSucc, dif_neg hi]

#print axioms crop_execution

/-- The first k innovation columns of a single experiment at horizon T. -/
def prefixRows {T : ℕ} (k : ℕ) {n : C → ℕ} (E : Seeds n T) : Seeds n k :=
  fun i t => eg (E i) t

/-- The resampled rows of the square padded program with transposes tr. -/
def resampled (tr : ℕ → Bool) (n : C → ℕ) (T k : ℕ) (E : Seeds n T) : Seeds n k :=
  GenX.resGen S.mat tr (paddedInput S T n) k (prefixRows (n := n) k E)

theorem measurable_rowGate {T : ℕ} (P : MeasProgram S T) (a : ℕ) : Measurable (rowGate S T a) := by
  unfold rowGate Spec.rowInput
  by_cases ha : a < T
  · simp only [if_pos ha]
    refine (P.measurable a ha).comp (measurable_pi_iff.2 fun t => ?_)
    split_ifs
    exacts [measurable_pi_apply _, measurable_const, measurable_const]
  · simp only [if_neg ha]
    exact measurable_const

omit [Fintype C] in
/-- The padded query is Borel once each gate, at the moments of the array, is Borel in the array. -/
theorem measurable_paddedInput_of {T : ℕ} (n : C → ℕ) (h : ∀ q a (i : Fin q),
    Measurable fun x : Fin q → Fin a → ℝ => rowGate (S.freeze fun b => moments S n (natRows x) b) T a (x i)) :
    GenX.Meas (paddedInput S T n) := fun q a => measurable_pi_iff.2 fun i => by
  simp only [paddedInput]
  split_ifs
  · exact (h q a i).const_mul _
  · exact measurable_const

variable {S} in
theorem MeasProgram.measurable_paddedInput {T : ℕ} (P : MeasProgram S T) (n : C → ℕ) :
    GenX.Meas (paddedInput S T n) :=
  measurable_paddedInput_of S n fun _ a i => by
    simp only [rowGate_freeze S P.momentFree]
    exact (measurable_rowGate S P a).comp (measurable_pi_apply i)

omit [Fintype C] in
variable {S} in
/-- Moments of a measurable family of histories are measurable. -/
theorem MeasFbProgram.measurable_moments {T : ℕ} (P : MeasFbProgram S T) (n : C → ℕ) {Ω : Type*}
    [MeasurableSpace Ω] {a : ℕ} {H : Ω → Fin a → ℕ → ℝ} (hH : ∀ t i, Measurable fun ω => H ω t i) :
    ∀ b < T, Measurable fun ω => moments S n (H ω) b := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
    intro hbT
    by_cases hb : b ≤ a
    · have he : (fun ω => moments S n (H ω) b) = fun ω => (∑ i : Fin (n (S.momentClass b)),
          S.ψ b (fun t : Fin b => moments S n (H ω) t)
            (history S (S.momentClass b) (fun t => H ω (Fin.castLE hb t)) i)) / n (S.momentClass b) :=
        funext fun ω => by rw [moments, dif_pos hb]
      have hh (i : ℕ) (t : Fin b) :
          Measurable fun ω => history S (S.momentClass b) (fun t => H ω (Fin.castLE hb t)) i t := by
        unfold history
        split_ifs
        exacts [hH _ _, measurable_const]
      rw [he]
      exact (Finset.measurable_sum univ fun (i : Fin (n (S.momentClass b))) _ => (P.moment b hbT).comp
        ((measurable_pi_iff.2 fun t : Fin b => ih t t.isLt (t.isLt.trans hbT)).prodMk
          (measurable_pi_iff.2 (hh i)))).div_const _
    · have he : (fun ω => moments S n (H ω) b) = fun _ => 0 := funext fun ω => by rw [moments, dif_neg hb]
      rw [he]
      exact measurable_const

variable {S} in
theorem MeasFbProgram.measurable_paddedInput {T : ℕ} (P : MeasFbProgram S T) (n : C → ℕ) :
    GenX.Meas (paddedInput S T n) :=
  measurable_paddedInput_of S n fun q a i => by
    simp only [rowGate_freeze_apply]
    split_ifs with ha
    · -- The gate reads the moments of the whole array and the masked row i.
      have hrows (t : Fin a) (j : ℕ) : Measurable fun x : Fin q → Fin a → ℝ => natRows x t j := by
        unfold natRows eg
        split_ifs
        exacts [(measurable_pi_apply t).comp (measurable_pi_apply _), measurable_const]
      have hrow (t : Fin a) : Measurable fun x : Fin q → Fin a → ℝ =>
          if h : t.val < a then (if S.outputClass t = S.inputClass a then x i ⟨t, h⟩ else 0) else 0 := by
        split_ifs
        exacts [(measurable_pi_apply _).comp (measurable_pi_apply i), measurable_const, measurable_const]
      exact (P.input a ha).comp ((measurable_pi_iff.2 fun t : Fin a =>
        P.measurable_moments n (H := natRows) hrows t (t.isLt.trans ha)).prodMk (measurable_pi_iff.2 hrow))
    · exact measurable_const

omit [DecidableEq C] in
theorem measurable_cropHistory (n : C → ℕ) {k : ℕ} : Measurable (cropHistory S n (k := k)) := by
  refine measurable_pi_iff.2 fun t => measurable_pi_iff.2 fun i => ?_
  by_cases hi : i < n (S.outputClass t)
  · simp only [cropHistory, dif_pos hi]
    exact (measurable_pi_apply t).comp (measurable_pi_apply (rowIndex n (S.outputClass t) ⟨i, hi⟩))
  · simp only [cropHistory, dif_neg hi]
    exact measurable_const

/-- The rectangular arrays padded by zero to square ones. -/
def padWeights (n : C → ℕ) (W : WIdx S n → ℝ) : Idx S.M (outerWidth n) → ℝ := fun e =>
  if h : e.2.1.val < n (S.target e.1) ∧ e.2.2.val < n (S.source e.1) then W ⟨e.1, ⟨_, h.1⟩, ⟨_, h.2⟩⟩ else 0

omit [DecidableEq C] in
theorem cropWeights_padWeights (n : C → ℕ) (W : WIdx S n → ℝ) : cropWeights S n (padWeights S n W) = W := by
  funext x
  exact dif_pos ⟨x.2.1.isLt, x.2.2.isLt⟩

/-- The execution is Borel whenever the padded queries are: it is a crop of the square execution. -/
theorem measurable_execute {T : ℕ} {n : C → ℕ} (hX : GenX.Meas (paddedInput S T n)) (hn : ∀ c, 0 < n c) {k : ℕ}
    (hk : k ≤ T) : Measurable fun W : WIdx S n → ℝ => execute S n W k := by
  have hpad : Measurable (padWeights S n) := measurable_pi_iff.2 fun e => by
    unfold padWeights
    split_ifs
    exacts [measurable_pi_apply _, measurable_const]
  have h : (fun W => execute S n W k) =
      cropHistory S n ∘ GenX.gvarsT S.mat S.tr (paddedInput S T n) (outerWidth n) k ∘ padWeights S n := funext fun W => by
    simp only [Function.comp, crop_execution S (tr := S.tr) (fun _ _ => rfl) hk n hn, cropWeights_padWeights]
  rw [h]
  exact (measurable_cropHistory S n).comp ((ClipMom.measurable_gvarsT (mat := S.mat) (tr := S.tr) hX k).comp hpad)

/-- P72 Lemma 6, (21), with the transposes tr of S below T, including singular empirical histories. -/
theorem resampled_law {T k : ℕ} {n : C → ℕ} (hX : GenX.Meas (paddedInput S T n)) {tr : ℕ → Bool}
    (htr : ∀ k < T, tr k = S.tr k) (hk : k ≤ T) (hn : ∀ c, 0 < n c) :
    (law S n).map (fun W => execute S n W k) = (Limits.weightLaw (outerWidth n) T).map
      (fun E => cropHistory S n (resampled S tr n T k E)) := by
  let q := outerWidth n
  let X : GenX.InMap := paddedInput S T n
  let g := GenX.gvarsT S.mat tr X q k
  let r := GenX.resGen S.mat tr X (n := q) k
  have hg : Measurable g := ClipMom.measurable_gvarsT (mat := S.mat) (tr := tr) hX k
  have hr : Measurable r := GenX.measurable_resGen S.mat tr X hX k
  have hw : Measurable (cropWeights S n) := measurable_pi_iff.2 fun _ => measurable_pi_apply _
  have hexec : Measurable (fun W => execute S n W k) := measurable_execute S hX hn hk
  have hc : Measurable (cropHistory S n (k := k)) := measurable_cropHistory S n
  -- Every requested innovation column lies inside the horizon, so eg reads that column.
  have hprefix : prefixRows (T := T) (n := n) k = StableDeg.firstCols (n := q) hk := by
    funext E i t
    exact eg_of_lt (E i) (Fin.castLE hk t)
  change (law S n).map (fun W => execute S n W k) =
    (Limits.weightLaw q T).map ((cropHistory S n ∘ r) ∘ prefixRows (n := n) k)
  calc
    _ = (matsLaw S.M q).map ((fun W => execute S n W k) ∘ cropWeights S n) := by
      rw [← cropWeights_law S n, Measure.map_map hexec hw]
    -- Cropping commutes with executing the forward prefix on each square seed.
    _ = ((matsLaw S.M q).map g).map (cropHistory S n) := by
      rw [Measure.map_map hc hg]
      exact congrArg (fun f => (matsLaw S.M q).map f)
        (funext fun W => (crop_execution S htr hk n hn W).symm)
    -- Apply exact square resampling before discarding the padded history coordinates.
    _ = ((Limits.weightLaw q k).map r).map (cropHistory S n) :=
      congrArg (Measure.map (cropHistory S n (k := k)))
        (GenX.resampleGen_law S.mat tr X hX (n := q) k)
    _ = (Limits.weightLaw q k).map (cropHistory S n ∘ r) := Measure.map_map hc hr
    -- The first k columns of the horizon-T array have exactly the width-q, length-k law.
    _ = _ := by
      rw [hprefix, ← Measure.map_map (hc.comp hr) (StableDeg.measurable_firstCols hk),
        StableDeg.weightLaw_map_firstCols]

def sampleGram (n : C → ℕ) (T k : ℕ) (E : Seeds n T) : ℕ → ℕ → ℝ :=
  GenX.empGram (paddedInput S T n) (resampled S (fun _ => false) n T k E)

def sampleFactor (n : C → ℕ) (T k : ℕ) (E : Seeds n T) (a b : Fin k) : ℝ :=
  cholRec S.mat (sampleGram S n T k E) a b

/-- P72 (22) in orthogonal innovation coordinates, before cropping the output class. -/
theorem resampled_row (n : C → ℕ) {T k : ℕ} (hk : k ≤ T) (E : Seeds n T)
    (i : Fin (outerWidth n)) :
    resampled S (fun _ => false) n T k E i = mv (sampleFactor S n T k E) (prefixRows (n := n) k E i) := by
  classical
  let X : GenX.InMap := paddedInput S T n
  let U := prefixRows (n := n) k E
  let A := GenX.ansS S.mat (fun _ => false) X k U
  let G := GenX.Fprog S.mat (fun _ => false) X k A
  let Γ := GenX.empGram X G
  funext a
  let summand (s : ℕ) := cholRec S.mat Γ a s * eg (E i) s
  -- With no opposite uses, the projected answer is the innovation at every nonzero pivot.
  have hans (s : ℕ) (hs : s < k) : GenX.colOf A s =
      if gsNrm (cls S.mat (fun _ => false)) (GenX.xin X G) s = 0 then 0 else GenX.colOf U s := by
    simpa only [TransposeBounds.qd_eq_zero_iff, GenX.projOut, not_opp_false, if_false,
      sum_const_zero, sub_zero] using (TransposeBounds.ansS_col S.mat (fun _ => false) X hs U)
  have hterm (s : ℕ) (hs : s < k) : cholRec S.mat Γ a s * GenX.colOf A s i = summand s := by
    change cholRec S.mat Γ a s * GenX.colOf A s i = cholRec S.mat Γ a s * eg (E i) s
    by_cases h0 : gsNrm (cls S.mat (fun _ => false)) (GenX.xin X G) s = 0
    · -- A zero pivot kills this coefficient in every row of the factor.
      have hz : cholRec S.mat Γ a s = 0 := (cholRec_false S.mat Γ a s).symm.trans
        (Programs.Measurable.gsL_of_nrm_zero _ _ h0 a)
      simp only [hz, zero_mul]
    · rw [hans s hs, if_neg h0]
      simp only [GenX.colOf, dif_pos hs, U, prefixRows, eg, dif_pos (hs.trans_le hk)]
  -- Read the column expansion from the current Gram, where all opposite-class terms vanish.
  have hrow := congrFun (Programs.Measurable.colOf_Fprog S.mat (fun _ => false) X k A
    (GenX.colOf A) (fun _ _ => rfl) a a.isLt) i
  change GenX.colOf G a i = (∑ s ∈ range (a.val + 1),
    cholRec (cls S.mat (fun _ => false)) Γ a s •
      GenX.gam S.mat (fun _ => false) X G (GenX.colOf A) s) i at hrow
  simp only [GenX.gam, not_opp_false, if_false, sum_const_zero, add_zero, cholRec_false,
    Finset.sum_apply, Pi.smul_apply, smul_eq_mul] at hrow
  change G i a = ∑ s : Fin k, summand s
  calc
    G i a = GenX.colOf G a i := by simp only [GenX.colOf, dif_pos a.isLt]
    _ = ∑ s ∈ range (a.val + 1), cholRec S.mat Γ a s * GenX.colOf A s i := hrow
    _ = ∑ s ∈ range (a.val + 1), summand s := sum_congr rfl fun s hs =>
      hterm s ((mem_range.1 hs).trans_le (Nat.succ_le_of_lt a.isLt))
    _ = ∑ s ∈ range k, summand s := by
      -- Extending the sum to the full prefix adds only entries above the diagonal.
      apply sum_subset (range_subset_range.2 (Nat.succ_le_of_lt a.isLt))
      intro s _ hs
      have has : a.val + 1 ≤ s := le_of_not_gt fun h => hs (mem_range.2 h)
      simp only [summand, cholRec_gt S.mat Γ (Nat.lt_of_succ_le has), zero_mul]
    _ = ∑ s : Fin k, summand s := Finset.sum_range summand

/-- Cholesky coordinates for the ratio-free reference Gaussian. -/
abbrev refFactor (T k : ℕ) := limStage S.mat (fun _ => 1) (rowGate S T) k

abbrev refGram (T k : ℕ) := limGram (fun _ => 1) (rowGate S T) (refFactor S T k)

def classTest {k : ℕ} (c : C) (ψ : (Fin k → ℝ) → ℝ) (u : Fin k → ℝ) : ℝ :=
  ψ (fun t => if S.outputClass t = c then u t else 0)

def referenceMean {T : ℕ} (c : C) (ψ : (Fin T → ℝ) → ℝ) : ℝ :=
  ∫ ξ, classTest S c ψ (mv (refFactor S T T) ξ) ∂stdPi T

end TensorEngine.VardimReal.Forward
