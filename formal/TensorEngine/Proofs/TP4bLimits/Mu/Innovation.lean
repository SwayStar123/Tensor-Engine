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

/-- A register only reads kernels at its own line and earlier ones. -/
private theorem reg_congr_prefix {r : ℕ → ℕ} {ψ ψ' : Outer.Kern r}
    (hψ : ∀ b < K, ψ b = ψ' b) {n a : ℕ} (G : Fin n → Fin a → ℝ) :
    ∀ b < K, Outer.reg r ψ G b = Outer.reg r ψ' G b := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
    intro hb
    by_cases hba : b ≤ a
    · have hrow (i : Fin n) : Outer.row r ψ G b hba i = Outer.row r ψ' G b hba i := by
        unfold Outer.row
        congr 1
        funext c
        exact congrFun (ih c c.isLt (c.isLt.trans hb)) i
      funext i
      rw [Outer.reg_of_le r ψ G hba, Outer.reg_of_le r ψ' G hba]
      simp only [hψ b hb, hrow]
    · simp only [Outer.reg_eq, dif_neg hba]

/-- Fixed-tolerance failures of replay quadrature are summable for independent Gaussian widths. -/
theorem replay_complete (P : OuterTrace N) (δ : ℝ) (keep : Fin K → Bool) (hr : P.RegularReplay δ keep)
    (f : (Fin (K+K) → ℝ) → ℝ) (L : ℝ) (p : ℕ) (hf : PseudoLipschitz f L p)
    (hm : ∀ k : Fin K, Measurable (fun z : Slots k (P.order k) => P.kernel k z.1 z.2)) :
    Rate.CvI Rate.SummableRate (fun n => matsLaw N n) (fun n W =>
      (∑ i, f (Outer.exRows P.mat P.tr P.scale P.order P.kernel K n W i)) / n)
      (∫ x, f (fun j => population (stdPi K) (P.reads δ keep j) x) ∂stdPi K) := by
  let Q : OuterTrace N := { P with kernel := fun b => if b < K then P.kernel b else fun _ _ => 0 }
  have hker (b : ℕ) (hb : b < K) : Q.kernel b = P.kernel b := by
    exact if_pos hb
  have hmQ : Outer.KernMeas Q.order Q.kernel := by
    intro b
    by_cases hb : b < K
    · rw [hker b hb]
      exact hm ⟨b, hb⟩
    · simpa only [Q, if_neg hb] using
        (measurable_const : Measurable (fun _ : Slots b (P.order b) => (0 : ℝ)))
  have hreplay (k : ℕ) (hk : k ≤ K) : Q.replay δ keep k hk = P.replay δ keep k hk := by
    induction k with
    | zero => rfl
    | succ k ih =>
      simp only [replay, ih, replayStep, hker k hk]
  have hreads : Q.reads δ keep = P.reads δ keep := by
    unfold reads
    rw [hreplay K le_rfl]
  have hrQ : Q.RegularReplay δ keep := by
    simpa only [RegularReplay, hreads, hreplay K le_rfl] using hr
  let X := Outer.xO Q.order Q.kernel Q.scale
  have hX : GenX.Meas X := Outer.meas_xO Q.scale hmQ
  let a : ℝ := ∫ x, f (fun j => population (stdPi K) (P.reads δ keep j) x) ∂stdPi K
  let observe (n : ℕ) (G : Fin n → Seed K) : ℝ :=
    (∑ i, f (Outer.row Q.order Q.kernel G K le_rfl i)) / n
  have hrow (n : ℕ) (i : Fin n) :
      Measurable (fun G : Fin n → Seed K => Outer.row Q.order Q.kernel G K le_rfl i) := by
    refine measurable_pi_iff.2 fun j => Fin.addCases (fun b => ?_) (fun b => ?_) j
    · simp only [Outer.row, Fin.append_left]
      exact (measurable_pi_apply _).comp (measurable_pi_apply i)
    · simp only [Outer.row, Fin.append_right]
      exact (measurable_pi_apply i).comp (Outer.measurable_reg hmQ b)
  have hobs (n : ℕ) : Measurable (observe n) :=
    (Finset.measurable_sum _ fun i _ => hf.continuous.measurable.comp (hrow n i)).div_const _
  have hres (n : ℕ) : Measurable (GenX.resGen Q.mat Q.tr X (n := n) K) :=
    GenX.measurable_resGen Q.mat Q.tr X hX K
  have hg (n : ℕ) : Measurable (GenX.gvarsT Q.mat Q.tr X n K) := by
    have he : GenX.gvarsT Q.mat Q.tr X n K =
        GenX.Fprog Q.mat Q.tr X K ∘ GenX.ansR Q.mat Q.tr X K :=
      funext fun W => (GenX.gvarsT_eq_Fprog Q.mat Q.tr X W K).1
    rw [he]
    exact (GenX.measurable_Fprog Q.mat Q.tr X hX K).comp
      (GenX.measurable_ansR Q.mat Q.tr X hX K)
  let F (n : ℕ) (E : Fin n → Seed K) : ℝ := observe n (GenX.resGen Q.mat Q.tr X K E)
  have hc := seed_transfer_complete F a (fun n => (hobs n).comp (hres n)) (fun x hx => by
    have hpath := Q.replay_quadrature δ keep hrQ x hx f L p hf
    rw [hreads] at hpath
    exact hpath)
  have hpad : Rate.CvI Rate.SummableRate (fun n => matsLaw N n)
      (fun n W => observe n (GenX.gvarsT Q.mat Q.tr X n K W)) a := by
    intro ε hε
    refine Rate.rateIdeal_summableRate.mono (fun n => le_of_eq ?_) (hc ε hε)
    let A : Set (Fin n → Seed K) := {G | ε ≤ |observe n G - a|}
    have hA : MeasurableSet A := measurableSet_le measurable_const ((hobs n).sub_const a).abs
    change matsLaw N n (GenX.gvarsT Q.mat Q.tr X n K ⁻¹' A) =
      Limits.weightLaw n K (GenX.resGen Q.mat Q.tr X K ⁻¹' A)
    rw [← Measure.map_apply (hg n) hA, GenX.resampleGen_law Q.mat Q.tr X hX K,
      Measure.map_apply (hres n) hA]
  refine Rate.CvI.congr (fun n W => ?_) hpad
  have hG := StableDeg.gvarsT_congr_X Q.mat Q.tr X
    (Outer.xO P.order P.kernel P.scale) n W K (fun b hb G i => by
      change Q.scale b * Outer.reg Q.order Q.kernel G b i =
        P.scale b * Outer.reg P.order P.kernel G b i
      rw [reg_congr_prefix hker G b hb])
  change (∑ i, f (Outer.row Q.order Q.kernel (GenX.gvarsT Q.mat Q.tr X n K W) K le_rfl i)) / n =
    (∑ i, f (Outer.exRows P.mat P.tr P.scale P.order P.kernel K n W i)) / n
  unfold Outer.exRows
  rw [hG]
  refine congrArg (fun s : ℝ => s / (n : ℝ)) (Finset.sum_congr rfl fun i _ => congrArg f ?_)
  unfold Outer.row
  congr 1
  funext b
  exact congrFun (reg_congr_prefix hker _ b b.isLt) i

end OuterTrace

/-- Gaussian completion pulls a complete readout estimate back to the primitive matrix/vector law. -/
theorem raw_complete {es : Fin D → Row M V 0} (C : RawEncoding es) (f : (Fin D → ℝ) → ℝ) (a : ℝ)
    (h : Rate.CvI Rate.SummableRate (fun n => matsLaw ((M+1)+V) n) (fun n W =>
      (∑ i, f (fun j => Outer.exRows C.mat C.tr C.scale C.order C.kernel C.length n W i (C.slot j))) / n) a) :
    Rate.CvI Rate.SummableRate (fun n => primitiveLaw M V n)
      (fun n x => (∑ i, f (fun j => (es j).eval (initial Fin.elim0 x) i)) / n) a := by
  choose lift hlift hcomp using fun n => gaussian_completion M V n
  let F (n : ℕ) (x : PrimitiveDraw M V n) : ℝ :=
    (∑ i, f (fun j => (es j).eval (initial Fin.elim0 x) i)) / n
  have hp := Rate.CvI.transport Rate.rateIdeal_summableRate
    (fun n => (hlift n).measurable) (fun n => (hlift n).map_eq) h
  have havg (n : ℕ) (z : PrimitiveDraw M V n × (Idx (V + 1) n → ℝ)) :
      (∑ i, f (fun j => Outer.exRows C.mat C.tr C.scale C.order C.kernel C.length n (lift n z) i
        (C.slot j))) / n = F n z.1 := by
    refine congrArg (fun s : ℝ => s / (n : ℝ)) (Finset.sum_congr rfl fun i _ => congrArg f ?_)
    funext j
    exact C.exactRows (lift n z) z.1 (hcomp n z.1 z.2) i j
  intro ε hε
  have ht := (Rate.CvI.congr havg hp) ε hε
  change Rate.SummableRate (fun n => ((primitiveLaw M V n).prod (matsLaw (V + 1) n))
    (Prod.fst ⁻¹' {x | ε ≤ |F n x - a|})) at ht
  simpa only [← Set.prod_univ, Measure.prod_prod, measure_univ, mul_one] using ht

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
