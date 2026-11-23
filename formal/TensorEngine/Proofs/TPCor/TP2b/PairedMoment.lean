import TensorEngine.Proofs.ProgramsAS.ExecStable
import TensorEngine.Proofs.TPCor.TP2b.InitialMoment
import TensorEngine.Proofs.TPCor.TP2b.Network

open MeasureTheory Filter Topology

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

/-- One physical draw preserves every diagonal read, including the powers used by the reference event. -/
theorem diagonal_encoding :
    GaussianDraws (fun n => stdG (I n)) 0 (E.diagonalLoading * E.diagonalLoading.transpose)
      (fun n w => E.diagonalDraw (n := n) w) ∧
    (∀ j < E.horizon, Joint (E.diagonalProgram.input j)) ∧
    ∀ n (w : I n → ℝ) (o : Readout 0 E.seeds E.horizon),
      E.diagonalProgram.eval o 0 (E.diagonalDraw w) = E.prog.eval o 0 (E.draw w w) := by
  sorry

def sqDist {ι : Type*} [Fintype ι] (u w : ι → ℝ) : ℝ := ∑ i, (u i - w i) ^ 2

def PairedMoment.reference (w : I n → ℝ) (R : ℝ) : Prop :=
  let q := E.draw w w
  (∀ m : Fin M, Stab.OpNormLe (fun i j => w (.inr (.inl (m,i,j))) / Real.sqrt n) 8) ∧
    (∀ i, ‖q.1 i‖ ≤ R ∧ ‖E.prog.rows E.horizon 0 q i‖ ≤ R) ∧
    ∀ t : Fin (E.horizon + 1), |E.prog.momentAt E.horizon 0 q t| ≤ R

theorem reference_event (δ : ℝ) (hδ : 0 < δ)
    {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω)
    (u : ∀ n, Ω → I n → ℝ) (hu : ∀ n, MeasurePreserving (u n) ν (stdG (I n))) :
    ∀ᵐ ω ∂ν, ∀ᶠ n in atTop, E.reference (u n ω) ((n : ℝ) ^ δ) := by
  sorry

theorem paired_perturbation :
    ∃ (A : ℝ) (D : ℕ), ∀ n (u p q : I n → ℝ) (R : ℝ), 1 ≤ R → R ≤ Real.sqrt n →
      E.reference u R → sqDist p u ≤ R ^ 2 → sqDist q u ≤ R ^ 2 →
      |E.eval p q - E.eval u u| ≤ A * R ^ D / Real.sqrt n := by
  sorry

/-- Two perturbed executions can be compared to one tied reference draw by P68 (9), (12)-(18), R1. -/
theorem paired_moment_stable {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω)
    (u : ∀ n, Ω → I n → ℝ) (hu : ∀ n, MeasurePreserving (u n) ν (stdG (I n))) :
    ∀ᵐ ω ∂ν, ∀ R ε : ℝ, 0 < ε → ∀ᶠ n in atTop, ∀ p q : I n → ℝ,
      sqDist p (u n ω) ≤ R → sqDist q (u n ω) ≤ R →
      |E.eval p q - E.eval (u n ω) (u n ω)| < ε := by
  sorry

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
  sorry

/-- The matrix pullback swaps its two factors for a transposed use and includes the factored-weight multiplier [T:1360,1530-1561]. -/
theorem matrix_pullback {n : ℕ} (tr : Bool) (σ : ℝ) (y x dx : Fin n → ℝ)
    (W dW : Fin n → Fin n → ℝ) :
    let run := fun (A : Fin n → Fin n → ℝ) (v : Fin n → ℝ) =>
      if tr then Ops.linearT (σ / Real.sqrt n) A v else Ops.linear (σ / Real.sqrt n) A v
    fderiv ℝ (fun p : (Fin n → Fin n → ℝ) × (Fin n → ℝ) => CLT.readout (run p.1 p.2) y)
      (W,x) (dW,dx) = CLT.readout (run dW x) y + CLT.readout (run W dx) y := by
  sorry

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
  simpa only [Joint, NoRank.stacked, tapeProject, idx, Function.comp_apply,
    Fin.append_left, Fin.append_right] using hc.pl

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
        rw [hψ k hk, tapeProject, hm, hr i]
      · intro hk' i
        cases hp : P.mat k with
        | none =>
          have hq : Q.mat (k + off) = none := by rw [hmat k hk', hp]
          rw [Q.rows_none hq, P.rows_none hp]
        | some m =>
          have hx : IV.inpV Q.σ (fixed Q.input 0) (fixed Q.ψ 0) q.1 (Q.rows (k + off) 0 q) =
              IV.inpV P.σ (fixed P.input 0) (fixed P.ψ 0) p.1 (P.rows k 0 p) := by
            funext l
            change Q.σ (k + off) * Q.input (k + off) _ _ = P.σ k * P.input k _ _
            rw [hσ k hk', hφ k hk', tapeProject, hm, hr l]
          have hq : Q.mat (k + off) = some (owner m) := by rw [hmat k hk', hp]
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
    cases hm : A.prog.mat k <;>
      simp only [Q, Program.input, if_pos ho, if_pos hk, dif_pos ho, hm,
        Option.map_none, Option.map_some, tapeProject]
  have hbφ (k : ℕ) (hk : k < B.horizon) :
      Q.input (k + off) = tapeProject (tapeMomentMap off le_rfl) (tapeRowMap sb off le_rfl) (B.prog.input k) := by
    have ho : ¬k + off < off := by omega
    have hsub : k + off - off = k := by omega
    cases hm : B.prog.mat k <;>
      simp only [Q, Program.input, if_neg ho, hsub, if_pos hk, dif_neg ho, hm,
        Option.map_none, Option.map_some, tapeProject]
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
    simp [q, E, PairedMoment.draw, mb, draw]
  have hA := tape_copy A.prog Q (draw A u) q sa ma 0 A.horizon hsa hma
    (fun k hk => by simp only [Q, if_pos (Nat.lt_succ_of_lt hk : k < off), if_pos hk])
    (fun k hk => by simp only [Q, if_pos (Nat.lt_succ_of_lt hk : k < off)])
    (fun k hk => by simp only [Q, if_pos (Nat.lt_succ_of_lt hk : k < off)])
    haφ (fun k hk => by simp only [Q, dif_pos (Nat.lt_succ_of_le hk : k < off)])
  have hB := tape_copy B.prog Q (draw B w) q sb mb off B.horizon hsb hmb
    (fun k hk => by simp only [Q, if_neg (by omega : ¬k + off < off),
      show k + off - off = k by omega, if_pos hk])
    (fun k _ => by simp only [Q, if_neg (by omega : ¬k + off < off), show k + off - off = k by omega])
    (fun k _ => by simp only [Q, if_neg (by omega : ¬k + off < off), show k + off - off = k by omega])
    hbφ (fun k hk => by simp only [Q, dif_neg (by omega : ¬k + off < off),
      dif_pos (show k + off < base from by
        dsimp [base]
        omega),
      show k + off - off = k by omega])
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
