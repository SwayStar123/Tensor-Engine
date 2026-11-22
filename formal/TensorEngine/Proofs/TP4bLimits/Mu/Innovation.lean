import TensorEngine.Proofs.TP4bLimits.Mu.EpsilonZero
import TensorEngine.Proofs.Programs.General.X.LawG

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Mu

open OuterAS
open Limits (PseudoLipschitz)

variable {M V B D T : ℕ}

/-- Outer's matrix encoding without the PL certificate, for discontinuous update functions. -/
structure OuterTrace (N : ℕ) where
  mat : ℕ → Fin N
  tr : ℕ → Bool
  scale : ℕ → ℝ
  order : ℕ → ℕ
  kernel : Outer.Kern order

structure RawEncoding (es : Fin D → Row M V 0) extends OuterTrace ((M+1)+V) where
  length : ℕ
  slot : Fin D → Fin (length+length)
  exactRows : ∀ {n} (W : Idx ((M+1)+V) n → ℝ) (x : PrimitiveDraw M V n), Completes W x →
    ∀ i j, Outer.exRows mat tr scale order kernel length n W i (slot j) =
      (es j).eval (initial Fin.elim0 x) i

/-- Flattening finitely many Borel row expressions requires no regularity certificate. -/
theorem raw_encoding (es : Fin D → Row M V 0) :
    ∃ C : RawEncoding es, (∀ j, (es j).kernels (fun f => Measurable f)) →
      Outer.KernMeas C.order C.kernel := by
  sorry

namespace OuterTrace

variable {N K : ℕ}

private def inner (x y : Row 0 K 0) := (x.times y).avg

structure Use (K : ℕ) where
  reg : Row 0 K 0
  result : Row 0 K 0
  direction : Row 0 K 0
  answer : Row 0 K 0
  column : Row 0 K 0
  normSq : Row 0 K 0

/-- Gram–Schmidt resampling with a floor on retained squared pivots and exact omission of dependent uses. -/
def replayStep (P : OuterTrace N) (δ : ℝ) (keep : Fin K → Bool) {k : ℕ} (hk : k < K)
    (hs : Fin k → Use K) : Use K :=
  let b : Fin K := ⟨k, hk⟩
  let data := Fin.append (fun j => (hs j).result) (fun j => (hs j).reg)
  let h : Row 0 K 0 := .outer (r := P.order b) (fun z => P.kernel b (z 0) (fun l => z l.succ)) data
  let u := Row.point (k := 1) (fun z => P.scale b * z 0) (fun _ => h)
  let same := fun j : Fin k => P.mat j = P.mat b ∧ P.tr j = P.tr b
  let opposite := fun j : Fin k => P.mat j = P.mat b ∧ P.tr j ≠ P.tr b
  let residual := u.plusScaled (-1) (Row.sum fun j =>
    if same j then (inner u (hs j).direction).times (hs j).direction else .const 0)
  let sq := inner residual residual
  let q := if keep b then Row.point (fun z => z 0 / Real.sqrt (max δ (z 1))) ![residual, sq] else .const 0
  let e : Row 0 K 0 := .vector b
  let a := if keep b then e.plusScaled (-1) (Row.sum fun j =>
    if opposite j then (inner e (hs j).direction).times (hs j).direction else .const 0) else .const 0
  let col := a.plusScaled 1 (Row.sum fun j =>
    if opposite j then (inner (hs j).answer q).times (hs j).direction else .const 0)
  let z := ((inner u q).times col).plusScaled 1 (Row.sum fun j =>
    if same j then (inner u (hs j).direction).times (hs j).column else .const 0)
  ⟨h, z, q, a, col, sq⟩

/-- Instruction k consumes a fresh Gaussian innovation, including when its matrix label was reused. -/
def replay (P : OuterTrace N) (δ : ℝ) (keep : Fin K → Bool) :
    (k : ℕ) → k ≤ K → Fin k → Use K
  | 0, _ => Fin.elim0
  | k+1, hk =>
    let hs := replay P δ keep k (Nat.le_trans (Nat.le_succ k) hk)
    Fin.snoc (α := fun _ => Use K) hs (P.replayStep δ keep hk hs)

def reads (P : OuterTrace N) (δ : ℝ) (keep : Fin K → Bool) : Fin (K+K) → Row 0 K 0 :=
  let hs := P.replay δ keep K le_rfl
  Fin.append (fun j => (hs j).result) (fun j => (hs j).reg)

/-- Live pivots are separated only in the population; deleted directions have an exact finite dependence. -/
def RegularReplay (P : OuterTrace N) (δ : ℝ) (keep : Fin K → Bool) : Prop :=
  0 < δ ∧ (∀ j, GoodAt (stdPi K) (P.reads δ keep j)) ∧
  ∀ j, let g := (P.replay δ keep K le_rfl j).normSq
       GoodAt (stdPi K) g ∧
       (keep j = true → δ < ∫ x, population (stdPi K) g x ∂stdPi K) ∧
       (keep j = false → ∀ {n} (x : Fin n → Seed K),
         (∀ l : Fin K, l < j → keep l = true → ∀ i, δ <
           ((P.replay δ keep K le_rfl l).normSq).eval (initial Fin.elim0 (x, fun e => Fin.elim0 e.1)) i) →
         ∀ i : Fin n,
         g.eval (initial Fin.elim0 (x, fun e => Fin.elim0 e.1)) i = 0)

/-- On the live-pivot event the guarded replay equals exact Gaussian resampling [TP4b:1097-1130]. -/
theorem replay_exact (P : OuterTrace N) (δ : ℝ) (keep : Fin K → Bool)
    {n : ℕ} (x : Fin n → Seed K)
    (hpivots : ∀ j (i : Fin n),
      let sq := ((P.replay δ keep K le_rfl j).normSq).eval
        (initial Fin.elim0 (x, fun e => Fin.elim0 e.1)) i
      if keep j then 0 < sq ∧ δ ≤ sq else sq = 0) :
    ∀ i j, ((P.reads δ keep j).eval (initial Fin.elim0 (x, fun e => Fin.elim0 e.1)) i) =
      Outer.row P.order P.kernel
        (GenX.resGen P.mat P.tr (Outer.xO P.order P.kernel P.scale) K x) K le_rfl i j := by
  sorry

/-- On any sequence of good seed arrays the unclipped resampler eventually uses the prescribed pivots. -/
theorem replay_quadrature (P : OuterTrace N) (δ : ℝ) (keep : Fin K → Bool) (hr : P.RegularReplay δ keep)
    (x : (n : ℕ) → Fin n → Seed K) (hx : ∀ (g : Seed K → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz g L p →
      Tendsto (fun n => (∑ i, g (x n i)) / n) atTop (𝓝 (∫ z, g z ∂stdPi K)))
    (f : (Fin (K+K) → ℝ) → ℝ) (L : ℝ) (p : ℕ) (hf : PseudoLipschitz f L p) :
    Tendsto (fun n => (∑ i, f (Outer.row P.order P.kernel
      (GenX.resGen P.mat P.tr (Outer.xO P.order P.kernel P.scale) K (x n)) K le_rfl i)) / n) atTop
      (𝓝 (∫ z, f (fun j => population (stdPi K) (P.reads δ keep j) z) ∂stdPi K)) := by
  sorry

/-- Fixed-tolerance failures of replay quadrature are summable for independent Gaussian widths. -/
theorem replay_complete (P : OuterTrace N) (δ : ℝ) (keep : Fin K → Bool) (hr : P.RegularReplay δ keep)
    (f : (Fin (K+K) → ℝ) → ℝ) (L : ℝ) (p : ℕ) (hf : PseudoLipschitz f L p)
    (hm : ∀ k : Fin K, Measurable (fun z : Slots k (P.order k) => P.kernel k z.1 z.2)) :
    Rate.CvI Rate.SummableRate (fun n => matsLaw N n) (fun n W =>
      (∑ i, f (Outer.exRows P.mat P.tr P.scale P.order P.kernel K n W i)) / n)
      (∫ x, f (fun j => population (stdPi K) (P.reads δ keep j) x) ∂stdPi K) := by
  sorry

end OuterTrace

/-- Gaussian completion pulls a complete readout estimate back to the primitive matrix/vector law. -/
theorem raw_complete {es : Fin D → Row M V 0} (C : RawEncoding es) (f : (Fin D → ℝ) → ℝ) (a : ℝ)
    (h : Rate.CvI Rate.SummableRate (fun n => matsLaw ((M+1)+V) n) (fun n W =>
      (∑ i, f (fun j => Outer.exRows C.mat C.tr C.scale C.order C.kernel C.length n W i (C.slot j))) / n) a) :
    Rate.CvI Rate.SummableRate (fun n => primitiveLaw M V n)
      (fun n x => (∑ i, f (fun j => (es j).eval (initial Fin.elim0 x) i)) / n) a := by
  sorry

/-- All-T ε-free μ-limit with null discontinuity sets and stable retained pivots [TP4b:1324-1358,1419-1425]. -/
theorem nondegenerate_history_mu_limit (u : Routine M V 0 B) (o : Outputs M V 0 B)
    (ho : ∀ b, (o b).kernels SmoothKernel) (q : Selection M V 0 T D)
    (C : RawEncoding (selected u o q)) (δ : ℝ) (keep : Fin C.length → Bool)
    (hr : C.toOuterTrace.RegularReplay δ keep)
    (hm : ∀ k : Fin C.length, Measurable (fun z : Slots k (C.order k) => C.kernel k z.1 z.2))
    (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ) (hf : PseudoLipschitz f L p) :
    Rate.CvI Rate.SummableRate (fun n => primitiveLaw M V n)
      (fun _ x => empirical u o q f Fin.elim0 x)
      (∫ x, f (fun j => population (stdPi C.length) (C.toOuterTrace.reads δ keep (C.slot j)) x)
        ∂stdPi C.length) := by
  have h := C.toOuterTrace.replay_complete δ keep hr (fun z => f (fun j => z (C.slot j)))
    |L| p (selection_pl C.slot hf) hm
  simpa only [empirical_selected u o ho] using raw_complete C f _ h

end TensorEngine.Programs.Mu
