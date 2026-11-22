import Mathlib.Algebra.FreeAlgebra
import Mathlib.Data.List.Chain
import Mathlib.Data.List.FinRange
import Mathlib.Probability.Independence.Integration
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Programs.Initial.Defs
import TensorEngine.Proofs.Programs.Measurable.Master
import TensorEngine.Proofs.Programs.Rate.Fourth
import TensorEngine.OpsReal
import TensorEngine.Proofs.Programs.Rate.Ideal
import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.TPCor.RMT.GaussianWords

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.TPCor.RMT

/-- Each polynomial uses one Gaussian and its transpose, or finitely many external generators [F:10–27]. -/
inductive Block (M D : ℕ) where
  | weight (w : Fin M) (p : FreeAlgebra ℝ Bool)
  | external (p : FreeAlgebra ℝ (Fin D))

def Block.color {M D : ℕ} : Block M D → Option (Fin M)
  | .weight w _ => some w
  | .external _ => none

def Block.eval {M D n : ℕ} (W : Fin M → Square n) (B : Fin D → Square n) :
    Block M D → Square n
  | .weight w p => (FreeAlgebra.lift ℝ (fun t : Bool => if t then (W w).conjTranspose else W w)) p
  | .external p => (FreeAlgebra.lift ℝ B) p

def center {n : ℕ} (A : Square n) : Square n := A - normalizedTrace A • (1 : Square n)

/-- The first listed factor acts first, as in [F:25]. -/
def centeredTrace {n : ℕ} (factors : List (Square n)) : ℝ :=
  normalizedTrace ((factors.map center).reverse.prod)

/-- Integrating independent matrix factors preserves the order of their product. -/
private lemma probe_prod_entries {n t : ℕ} (F : Fin t → (Fin n → ℝ) → Square n)
    (E : Fin t → Square n)
    (hi : ∀ a i j, Integrable (fun x => F a x i j) (Programs.stdPi n))
    (he : ∀ a i j, (∫ x, F a x i j ∂(Programs.stdPi n)) = E a i j) (i j : Fin n) :
    let μ := Measure.pi fun _ : Fin t => Programs.stdPi n
    let entry := fun u : Fin t → Fin n → ℝ => (List.ofFn fun a => F a (u a)).reverse.prod i j
    Integrable entry μ ∧ (∫ u, entry u ∂μ) = (List.ofFn E).reverse.prod i j := by
  classical
  induction t generalizing i j with
  | zero => simp [integrable_const]
  | succ t ih =>
    let ν := Programs.stdPi n
    let μ := Measure.pi fun _ : Fin t => ν
    let e := MeasurableEquiv.piFinSuccAbove (fun _ : Fin (t + 1) => Fin n → ℝ) 0
    have hp : MeasurePreserving e (Measure.pi fun _ => ν) (ν.prod μ) :=
      measurePreserving_piFinSuccAbove (fun _ => ν) 0
    let head := fun k (x : Fin n → ℝ) => F 0 x k j
    let tail := fun k (u : Fin t → Fin n → ℝ) =>
      (List.ofFn fun a : Fin t => F a.succ (u a)).reverse.prod i k
    have ht := fun k => ih (fun a x => F a.succ x) (fun a => E a.succ)
      (fun a => hi a.succ) (fun a => he a.succ) i k
    let term := fun k (z : (Fin n → ℝ) × (Fin t → Fin n → ℝ)) => head k z.1 * tail k z.2
    have hterm (k : Fin n) : Integrable (fun u => term k (e u)) (Measure.pi fun _ => ν) :=
      (hp.integrable_comp_emb e.measurableEmbedding).2 ((hi 0 k j).mul_prod (ht k).1)
    have expand (u : Fin (t + 1) → Fin n → ℝ) :
        (List.ofFn fun a => F a (u a)).reverse.prod i j = ∑ k, term k (e u) := by
      have split_u : e u = (u 0, fun a : Fin t => u a.succ) := rfl
      simp only [List.ofFn_succ, List.reverse_cons, List.prod_append, List.prod_singleton,
        Matrix.mul_apply, term, head, tail, split_u]
      exact Finset.sum_congr rfl fun k _ => mul_comm _ _
    dsimp only
    simp_rw [expand]
    refine ⟨integrable_finsetSum _ fun k _ => hterm k, ?_⟩
    rw [integral_finsetSum _ fun k _ => hterm k]
    simp only [List.ofFn_succ (f := E), List.reverse_cons, List.prod_append, List.prod_singleton,
      Matrix.mul_apply]
    apply Finset.sum_congr rfl
    intro k _
    rw [hp.integral_comp' (term k)]
    change (∫ z, head k z.1 * tail k z.2 ∂ν.prod μ) = _
    rw [integral_prod_mul]
    exact (congrArg₂ (· * ·) (he 0 k j) (ht k).2).trans (mul_comm _ _)

/-- A fresh quadratic probe is integrable entrywise even for a nonsymmetric factor. -/
private lemma probe_integrable {n : ℕ} (A : Square n) :
    Integrable (fun x : Fin n → ℝ => (∑ i, x i * A.mulVec x i) / n) (Programs.stdPi n) := by
  apply Integrable.div_const
  apply integrable_finsetSum
  intro i _
  simp only [Matrix.mulVec, dotProduct, Finset.mul_sum]
  apply integrable_finsetSum
  intro j _
  have h : Integrable (fun x : Fin n → ℝ => x i * x j) (Programs.stdPi n) :=
    (Programs.memLp_coord i).integrable_mul (Programs.memLp_coord j)
  simpa only [mul_left_comm] using h.const_mul (A i j)

/-- Applying factors successively puts the last one on the left. -/
private lemma fold_mulVec {n : ℕ} {ι : Type*} (F : ι → Square n) (l : List ι) (v : Fin n → ℝ) :
    l.foldl (fun z a => (F a).mulVec z) v = (l.map F).reverse.prod.mulVec v := by
  induction l generalizing v with
  | nil => simp
  | cons a l ih => simp [ih, Matrix.mulVec_mulVec]

/-- Fresh independent probes implement the Moment centering at each program step [FP:210–225, eq:MixedMomentConverges]. -/
theorem centered_trace_probes {n t : ℕ} (A : Fin t → Square n) :
    centeredTrace (List.ofFn A) =
      ∫ u : Fin t → Fin n → ℝ, ∫ v : Fin n → ℝ,
        let out := (List.finRange t).foldl (fun z j =>
          let a := (∑ i, u j i * ((A j).mulVec (u j)) i) / n
          fun i => ((A j).mulVec z) i - a * z i) v
        (∑ i, v i * out i) / n ∂(Programs.stdPi n) ∂(Measure.pi fun _ => Programs.stdPi n) := by
  classical
  let q := fun (a : Fin t) (x : Fin n → ℝ) => (∑ i, x i * (A a).mulVec x i) / n
  let F := fun a x => A a - q a x • (1 : Square n)
  have hi (a : Fin t) (i j : Fin n) : Integrable (fun x => F a x i j) (Programs.stdPi n) :=
    (integrable_const (A a i j)).sub ((probe_integrable (A a)).mul_const ((1 : Square n) i j))
  have he (a : Fin t) (i j : Fin n) : (∫ x, F a x i j ∂(Programs.stdPi n)) = center (A a) i j := by
    change (∫ x, A a i j - q a x * (1 : Square n) i j ∂_) = _
    rw [integral_sub (integrable_const _) ((probe_integrable (A a)).mul_const _),
      integral_const, integral_mul_const]
    simp [q, gaussian_probe_trace, center]
  let Q := fun u : Fin t → Fin n → ℝ => (List.ofFn fun a => F a (u a)).reverse.prod
  have out (u : Fin t → Fin n → ℝ) (v : Fin n → ℝ) :
      (List.finRange t).foldl (fun z a i => (A a).mulVec z i - q a (u a) * z i) v =
        (Q u).mulVec v := by
    have step : (fun (z : Fin n → ℝ) (a : Fin t) i => (A a).mulVec z i - q a (u a) * z i) =
        (fun z a => (F a (u a)).mulVec z) := by
      funext z a i
      simp [F, Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec]
    rw [step]
    simpa only [Q, ← List.ofFn_id, List.map_ofFn, Function.comp_def, id_eq] using
      fold_mulVec (fun a => F a (u a)) (List.finRange t) v
  change _ = ∫ u : Fin t → Fin n → ℝ, ∫ v : Fin n → ℝ, (∑ i, v i * ((List.finRange t).foldl
    (fun z a b => (A a).mulVec z b - q a (u a) * z b) v) i) / n
    ∂(Programs.stdPi n) ∂(Measure.pi fun _ => Programs.stdPi n)
  simp_rw [out, gaussian_probe_trace]
  change _ = ∫ u, normalizedTrace (Q u) ∂(Measure.pi fun _ => Programs.stdPi n)
  have hentry := fun i => probe_prod_entries F (fun a => center (A a)) hi he i i
  unfold centeredTrace normalizedTrace
  simp only [Matrix.trace, Matrix.diag_apply, List.map_ofFn, Function.comp_def]
  rw [integral_div, integral_finsetSum _ fun i _ => (hentry i).1]
  exact congrArg (fun s : ℝ => s / n) (Finset.sum_congr rfl fun i _ => (hentry i).2.symm)

variable {Ω : Type*} [MeasurableSpace Ω] {M D : ℕ} {P : Measure Ω} [IsProbabilityMeasure P]

/-- The fixed-length alternating trace test of [F:20–25] for a family of coloured factors. -/
def CenteredWordsVanish {β ι : Type*} (P : Measure Ω) (color : β → ι)
    (A : (n : ℕ) → Ω → β → Square (n + 1)) (k : ℕ) : Prop :=
  ∀ v : List β, v.length = k → v.IsChain (fun a b => color a ≠ color b) →
    ASLimit P (fun n ω => centeredTrace (v.map (A n ω))) 0

def AsymptoticallyFree (P : Measure Ω) (W : (n : ℕ) → Ω → Fin M → Square (n + 1))
    (B : (n : ℕ) → Ω → Fin D → Square (n + 1)) : Prop :=
  ∀ k, 0 < k → CenteredWordsVanish P (Block.color (M := M) (D := D))
    (fun n ω => Block.eval (W n ω) (B n ω)) k

def Letter.color {M D : ℕ} : Letter M D → Option (Fin M)
  | .weight w _ => some w
  | .external _ => none

/-- Expand the product of centered monomials using the planar trace for each scalar coefficient. -/
def centeredPlanar {n : ℕ} (B : Fin D → Square n) (prefixWord : List (Letter M D)) :
    List (List (Letter M D)) → ℝ
  | [] => planarTrace prefixWord B
  | w :: ws => centeredPlanar B (prefixWord ++ w) ws - planarTrace w B * centeredPlanar B prefixWord ws

/-- Unclosed Gaussian occurrences retain the external product on the enclosing face. -/
private abbrev Frames (M n : ℕ) := List (Fin M × Bool × Square n)

/-- A continuation evaluates the current face together with its enclosing faces. -/
private abbrev Payoff (M n : ℕ) := Square n → Frames M n → ℝ

/-- The matrix saved at an opening is resumed when its opposite orientation closes. -/
private def matchWeight (w : Fin M) (t : Bool) : Letter M D → ℝ
  | .weight w' t' => if w = w' ∧ t ≠ t' then 1 else 0
  | .external _ => 0

/-- Only a diagram with every Gaussian occurrence paired contributes to the final trace. -/
private def vacuum {n : ℕ} : Payoff M n
  | A, [] => normalizedTrace A
  | _, _ :: _ => 0

/-- A Gaussian occurrence either opens a face or closes the most recently opened face. -/
private def scan {n : ℕ} (B : Fin D → Square n) :
    List (Letter M D) → Payoff M n → Payoff M n
  | [], f, A, s => f A s
  | .external d :: v, f, A, s => scan B v f (A * B d) s
  | .weight w t :: v, f, A, s =>
    scan B v f 1 ((w, t, A) :: s) + match s with
      | [] => 0
      | (b, u, C) :: r => matchWeight (D := D) b u (.weight w t) * normalizedTrace A * scan B v f C r

/-- Split a word at the letter which closes a designated face. -/
private def cuts (v : List (Letter M D)) (inside : List (Letter M D) → ℝ)
    (outside : Letter M D → List (Letter M D) → ℝ) : ℝ :=
  ∑ j : Fin v.length, inside (v.take j.val) * outside (v.get j) (v.drop (j.val + 1))

/-- The marked closing letter is either the head or a letter in the tail. -/
private lemma cuts_cons (a : Letter M D) (v : List (Letter M D))
    (f : List (Letter M D) → ℝ) (g : Letter M D → List (Letter M D) → ℝ) :
    cuts (a :: v) f g = f [] * g a v + cuts v (fun l => f (a :: l)) g := by
  unfold cuts
  exact (Fin.sum_univ_succ (n := v.length) _).trans rfl

/-- Before the designated opening closes, the path above it is a complete vacuum diagram. -/
private lemma scan_first_close {n : ℕ} (B : Fin D → Square n) (v : List (Letter M D))
    (A : Square n) (above : Frames M n) (b : Fin M) (u : Bool) (C : Square n) (s : Frames M n) :
    scan B v vacuum A (above ++ (b, u, C) :: s) =
      cuts v (fun l => scan B l vacuum A above)
        (fun a r => matchWeight b u a * scan B r vacuum C s) := by
  induction v generalizing A above with
  | nil => cases above <;> simp [scan, vacuum, cuts]
  | cons a v ih =>
    rw [cuts_cons]
    cases a with
    | external d =>
      simpa only [scan, matchWeight, zero_mul, mul_zero, zero_add] using ih (A * B d) above
    | weight w t =>
      cases above with
      | nil =>
        simp only [List.nil_append, scan, vacuum, add_zero]
        have push := ih 1 [(w, t, A)]
        simp only [List.cons_append, List.nil_append] at push
        rw [push]
        ring
      | cons h above =>
        obtain ⟨w', t', X⟩ := h
        simp only [List.cons_append, scan, vacuum, zero_mul, zero_add]
        have push := ih 1 ((w, t, A) :: (w', t', X) :: above)
        simp only [List.cons_append] at push
        rw [push, ih X above]
        simp only [cuts, add_mul, Finset.sum_add_distrib, mul_assoc, Finset.mul_sum]

/-- Sufficient recursion fuel gives the vacuum value of the face walk. -/
private lemma planar_eq_scan {n : ℕ} (B : Fin D → Square n) (k : ℕ)
    (v : List (Letter M D)) (hk : v.length ≤ k) (A : Square n) :
    planar B k A v = scan B v vacuum A [] := by
  induction k generalizing v A with
  | zero =>
    have hv : v = [] := List.length_eq_zero_iff.mp (by omega)
    subst v
    rfl
  | succ k ih =>
    cases v with
    | nil => rfl
    | cons a v =>
      have hv : v.length ≤ k := by simpa using hk
      cases a with
      | external d => exact ih v hv _
      | weight w t =>
        simp only [planar, scan, add_zero]
        have close := scan_first_close B v 1 [] w t A []
        simp only [List.nil_append] at close
        rw [close]
        unfold cuts
        apply Finset.sum_congr rfl
        intro j _
        rw [ih (v.take j.val) (by simp <;> omega) 1,
          ih (v.drop (j.val + 1)) (by simp <;> omega) A]
        let x := scan B (v.take j.val) vacuum 1 []
        let y := scan B (v.drop (j.val + 1)) vacuum A []
        cases h : v.get j with
        | external d =>
          change (if false = true then x * y else 0) = x * (0 * y)
          simp
        | weight b u =>
          change (if decide (w = b ∧ t ≠ u) = true then x * y else 0) =
            x * (matchWeight (D := D) w t (.weight b u) * y)
          by_cases hm : w = b ∧ t ≠ u <;> simp [matchWeight, hm]

/-- Scanning adjoining intervals composes their actions on the terminal value. -/
private lemma scan_append {n : ℕ} (B : Fin D → Square n) (l r : List (Letter M D)) (f : Payoff M n) :
    scan B (l ++ r) f = scan B l (scan B r f) := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    funext A s
    rcases s with _ | ⟨⟨b, t, C⟩, s⟩ <;> cases a <;> simp [scan, ih]

/-- A fixed interval acts linearly on the terminal value. -/
private lemma scan_sub {n : ℕ} (B : Fin D → Square n) (l : List (Letter M D))
    (f g : Payoff M n) (c : ℝ) (A : Square n) (s : Frames M n) :
    scan B l (fun X r => f X r - c * g X r) A s =
      scan B l f A s - c * scan B l g A s := by
  induction l generalizing A s with
  | nil => rfl
  | cons a l ih =>
    rcases s with _ | ⟨⟨b, t, C⟩, s⟩ <;> cases a <;> simp [scan, ih] <;> ring

/-- Inclusion–exclusion on marked monomial intervals acts on the terminal payoff. -/
private def centeredScan {n : ℕ} (B : Fin D → Square n) :
    List (List (Letter M D)) → Payoff M n
  | [] => vacuum
  | w :: ws => fun A s => scan B w (centeredScan B ws) A s - planarTrace w B * centeredScan B ws A s

/-- Retaining or omitting a marked interval gives the two terms of planar centering. -/
private lemma centeredPlanar_eq_scan {n : ℕ} (B : Fin D → Square n) (pre : List (Letter M D))
    (ws : List (List (Letter M D))) :
    centeredPlanar B pre ws = scan B pre (centeredScan B ws) 1 [] := by
  induction ws generalizing pre with
  | nil => exact planar_eq_scan B _ pre le_rfl 1
  | cons w ws ih => simp only [centeredPlanar, ih, scan_append, centeredScan, scan_sub]

/-- Each face matrix occurs linearly in the value of a complete diagram. -/
private lemma planar_face_sub {n : ℕ} (B : Fin D → Square n) (k : ℕ) (v : List (Letter M D))
    (A X : Square n) (c : ℝ) :
    planar B k (A - c • X) v = planar B k A v - c * planar B k X v := by
  induction k generalizing A X v with
  | zero =>
    cases v <;> simp [planar, normalizedTrace, Matrix.trace_sub, Matrix.trace_smul, smul_eq_mul] <;> ring
  | succ k ih =>
    cases v with
    | nil => simp [planar, normalizedTrace, Matrix.trace_sub, Matrix.trace_smul, smul_eq_mul] <;> ring
    | cons a v =>
      cases a with
      | external d => simpa [planar, sub_mul, smul_mul_assoc] using ih v (A * B d) (X * B d)
      | weight w t =>
        simp only [planar, ih, Finset.mul_sum, ← Finset.sum_sub_distrib]
        apply Finset.sum_congr rfl
        intro j _
        split_ifs <;> ring

/-- The first closure isolates the initial face even above a nonempty stack. -/
private lemma scan_face_sub {n : ℕ} (B : Fin D → Square n) (v : List (Letter M D))
    (A X : Square n) (c : ℝ) (s : Frames M n) :
    scan B v vacuum (A - c • X) s = scan B v vacuum A s - c * scan B v vacuum X s := by
  have empty (l : List (Letter M D)) (U : Square n) := (planar_eq_scan B l.length l le_rfl U).symm
  cases s with
  | nil => simp only [empty, planar_face_sub]
  | cons h s =>
    obtain ⟨b, t, C⟩ := h
    have close (Y : Square n) := scan_first_close B v Y [] b t C s
    simp only [List.nil_append] at close
    simp only [close, cuts, empty,
      planar_face_sub, Finset.mul_sum, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro j _
    ring

/-- Interval centering preserves linearity in the initial face matrix. -/
private lemma centeredScan_face_sub {n : ℕ} (B : Fin D → Square n) (ws : List (List (Letter M D)))
    (pre : List (Letter M D)) (A X : Square n) (c : ℝ) (s : Frames M n) :
    scan B pre (centeredScan B ws) (A - c • X) s =
      scan B pre (centeredScan B ws) A s - c * scan B pre (centeredScan B ws) X s := by
  induction ws generalizing pre with
  | nil => exact scan_face_sub B pre A X c s
  | cons w ws ih =>
    simp only [centeredScan, scan_sub, ← scan_append, ih]
    ring

/-- At a change of colour the old stack cannot supply the first Gaussian closure. -/
private def ready {n : ℕ} : Option (Fin M) → Square n → Frames M n → Prop
  | none, A, _ => A = 1
  | some _, _, [] => True
  | some w, A, (b, _, _) :: _ => b ≠ w ∨ normalizedTrace A = 0

/-- An external block leaves a traceless face; an open Gaussian block leaves its own colour on top. -/
private def kills {n : ℕ} (f : Payoff M n) : Option (Fin M) → Prop
  | none => ∀ A s, normalizedTrace A = 0 → f A s = 0
  | some w => ∀ t A s, f 1 ((w, t, A) :: s) = 0

/-- Neither a traceless face nor an unmatched pair contributes at termination. -/
private lemma vacuum_kills {n : ℕ} (c : Option (Fin M)) : kills (vacuum (n := n)) c := by
  cases c with
  | none =>
    intro A s h
    cases s <;> simp [vacuum, h]
  | some w =>
    intro t A s
    rfl

/-- Each surviving state is an admissible starting state for the next colour. -/
private lemma kills_of_ready {n : ℕ} {c d : Option (Fin M)} {f : Payoff M n} (h : c ≠ d)
    (hf : ∀ A s, ready d A s → f A s = 0) : kills f c := by
  cases c with
  | none =>
    cases d with
    | none => exact (h rfl).elim
    | some w =>
      intro A s hA
      apply hf
      rcases s with _ | ⟨⟨b, t, C⟩, s⟩ <;> simp [ready, hA]
  | some w =>
    intro t A s
    apply hf
    cases d <;> simp_all [ready]

/-- Reopen a list of same-colour faces above an arbitrary boundary state. -/
private def opened {n : ℕ} (w : Fin M) (A : Square n) (s : Frames M n) :
    List Bool → Square n × Frames M n
  | [] => (A, s)
  | t :: ts =>
    let z := opened w A s ts
    (1, (w, t, z.1) :: z.2)

/-- A single Gaussian colour closes internally with precisely its vacuum coefficient. -/
private lemma scan_one_weight {n : ℕ} (hn : 0 < n) (B : Fin D → Square n) (w : Fin M)
    (l : List (Letter M D)) (hl : ∀ a ∈ l, a.color = some w) (f : Payoff M n)
    (hf : kills f (some w)) (A : Square n) (s : Frames M n) (hs : ready (some w) A s) :
    scan B l f A s = planarTrace l B * f A s := by
  have hI : normalizedTrace (1 : Square n) = 1 := by simp [normalizedTrace, hn.ne']
  have aux (v : List (Letter M D)) (hv : ∀ a ∈ v, a.color = some w) (ts : List Bool) :
      scan B v f (opened w A s ts).1 (opened w A s ts).2 =
        scan B v vacuum (opened w (1 : Square n) [] ts).1 (opened w 1 [] ts).2 * f A s := by
    induction v generalizing ts with
    | nil =>
      cases ts with
      | nil => simp [scan, opened, vacuum, hI]
      | cons t ts => simpa [opened, scan, vacuum] using hf t (opened w A s ts).1 (opened w A s ts).2
    | cons a v ih =>
      have ha := hv a (by simp)
      have hrest := fun x (hx : x ∈ v) => hv x (List.mem_cons_of_mem _ hx)
      cases a with
      | external d => simp [Letter.color] at ha
      | weight b t =>
        obtain rfl : b = w := Option.some.inj ha
        have push := ih hrest (t :: ts)
        cases ts with
        | nil =>
          cases s with
          | nil => simpa [opened, scan] using push
          | cons z s =>
            obtain ⟨b, u, C⟩ := z
            rcases hs with hbw | hA
            · simpa [opened, scan, matchWeight, hbw] using push
            · simpa [opened, scan, hA] using push
        | cons u ts =>
          have pop := ih hrest ts
          simp only [opened, scan] at push ⊢
          rw [push, pop]
          ring
  simpa only [opened, planarTrace, planar_eq_scan B l.length l le_rfl] using aux l hl []

/-- Consecutive external letters multiply on the current face in their word order. -/
private lemma scan_externals {n : ℕ} (B : Fin D → Square n) (l : List (Letter M D))
    (hl : ∀ a ∈ l, a.color = none) (f : Payoff M n) (A : Square n) (s : Frames M n) :
    scan B l f A s = f (A * (l.map (Letter.eval (fun _ => 0) B)).prod) s := by
  induction l generalizing A with
  | nil => simp [scan]
  | cons a l ih =>
    have ha := hl a (by simp)
    cases a with
    | weight w t => simp [Letter.color] at ha
    | external d =>
      simpa [scan, Letter.eval, mul_assoc] using ih (fun x hx => hl x (List.mem_cons_of_mem _ hx)) (A * B d)

/-- Subtracting the vacuum term removes every way of closing the block internally. -/
private lemma centeredScan_block {n : ℕ} (hn : 0 < n) (B : Fin D → Square n)
    (c : Option (Fin M)) (w : List (Letter M D)) (ws : List (List (Letter M D)))
    (hw : ∀ a ∈ w, a.color = c) (A : Square n) (s : Frames M n)
    (hs : ready c A s) (hf : kills (centeredScan B ws) c) :
    centeredScan B (w :: ws) A s = 0 := by
  cases c with
  | some b =>
    exact sub_eq_zero.mpr (scan_one_weight hn B b w hw _ hf A s hs)
  | none =>
    change A = 1 at hs
    subst A
    let T := (w.map (Letter.eval (fun _ => (0 : Square n)) B)).prod
    have hwT : planarTrace w B = normalizedTrace T := by
      simp [planarTrace, planar_eq_scan B w.length w le_rfl, scan_externals B w hw, vacuum, T]
    have ht : normalizedTrace (T - normalizedTrace T • 1) = 0 := by
      have hpos : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
      simp [normalizedTrace, Matrix.trace_sub, Matrix.trace_smul, smul_eq_mul, hpos, div_mul_cancel₀]
    simp only [centeredScan, scan_externals B w hw, one_mul, hwT]
    exact (centeredScan_face_sub B ws [] T 1 (normalizedTrace T) s).symm.trans (hf _ s ht)

/-- Work backwards from the terminal trace across the changes of colour. -/
private lemma centeredScan_ready {n : ℕ} (hn : 0 < n) (B : Fin D → Square n)
    (p : Option (Fin M) × List (Letter M D)) (v : List (Option (Fin M) × List (Letter M D)))
    (hc : (p :: v).IsChain (fun a b => a.1 ≠ b.1))
    (hl : ∀ q ∈ p :: v, ∀ a ∈ q.2, a.color = q.1) (A : Square n) (s : Frames M n)
    (hs : ready p.1 A s) :
    centeredScan B ((p :: v).map Prod.snd) A s = 0 := by
  induction v generalizing p A s with
  | nil => exact centeredScan_block hn B p.1 p.2 [] (hl p (by simp)) A s hs (vacuum_kills _)
  | cons q v ih =>
    apply centeredScan_block hn B p.1 p.2 ((q :: v).map Prod.snd) (hl p (by simp)) A s hs
    exact kills_of_ready (List.isChain_cons_cons.mp hc).1 (fun X r h =>
      ih q (List.isChain_cons_cons.mp hc).2 (fun b hb => hl b (List.mem_cons_of_mem _ hb)) X r h)

theorem alternating_planar_zero {n : ℕ} (hn : 0 < n) (B : Fin D → Square n)
    (v : List (Option (Fin M) × List (Letter M D))) (hv : v ≠ [])
    (hc : v.IsChain (fun a b => a.1 ≠ b.1))
    (hl : ∀ pair ∈ v, ∀ a ∈ pair.2, a.color = pair.1) :
    centeredPlanar B [] (v.map Prod.snd) = 0 := by
  cases v with
  | nil => exact (hv rfl).elim
  | cons p v =>
    rw [centeredPlanar_eq_scan]
    exact centeredScan_ready hn B p v hc hl 1 [] (by cases p.1 <;> simp [ready])

/-- Testing on coordinate vectors bounds the normalized trace uniformly in the width. -/
private lemma abs_trace_of_opBound {n : ℕ} (A : Square (n + 1)) {S : ℝ}
    (hA : Programs.Stab.OpNormLe A S) : |normalizedTrace A| ≤ |S| := by
  classical
  have hd (i : Fin (n + 1)) : |A i i| ≤ |S| := by
    have hx := hA (Pi.single i 1)
    change ∑ k, A.mulVec (Pi.single i 1) k ^ 2 ≤ _ at hx
    simp [Matrix.mulVec_single_one, Pi.single_apply, ite_pow] at hx
    exact sq_le_sq.mp ((Finset.single_le_sum (fun k _ => sq_nonneg (A k i))
      (Finset.mem_univ i)).trans hx)
  rw [normalizedTrace, abs_div, abs_of_nonneg (Nat.cast_nonneg (α := ℝ) (n + 1))]
  apply (div_le_iff₀ (by positivity)).2
  calc
    |A.trace| ≤ ∑ i, |A i i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i : Fin (n + 1), |S| := Finset.sum_le_sum fun i _ => hd i
    _ = _ := by simp [mul_comm]

/-- Compose the two squared Euclidean norm estimates. -/
private lemma opBound_prod {n : ℕ} (A B : Square n) {S R : ℝ}
    (ha : Programs.Stab.OpNormLe A S) (hb : Programs.Stab.OpNormLe B R) :
    Programs.Stab.OpNormLe (A * B) (S * R) := by
  intro x
  change ∑ i, (A * B).mulVec x i ^ 2 ≤ _
  rw [← Matrix.mulVec_mulVec, mul_pow, mul_assoc]
  exact (ha (B.mulVec x)).trans (mul_le_mul_of_nonneg_left (hb x) (sq_nonneg S))

/-- A newly opened face starts with operator bound one. -/
private lemma opBound_identity (n : ℕ) : Programs.Stab.OpNormLe (1 : Square n) 1 := by
  intro x
  change ∑ i, (1 : Square n).mulVec x i ^ 2 ≤ _
  simp

/-- Each cut gives a finite width-independent bound, even if the face traces oscillate. -/
private lemma planar_envelope (k : ℕ) (v : List (Letter M D)) (R S : ℝ) :
    ∃ C : ℝ, ∀ (n : ℕ) (B : Fin D → Square (n + 1)) (A : Square (n + 1)),
      (∀ d, Programs.Stab.OpNormLe (B d) R) → Programs.Stab.OpNormLe A S →
      |planar B k A v| ≤ C := by
  induction k generalizing v S with
  | zero =>
    cases v with
    | nil => exact ⟨|S|, fun _ _ A _ hA => abs_trace_of_opBound A hA⟩
    | cons => exact ⟨0, fun _ _ _ _ _ => by simp [planar]⟩
  | succ k ih =>
    cases v with
    | nil => exact ⟨|S|, fun _ _ A _ hA => abs_trace_of_opBound A hA⟩
    | cons a v =>
      cases a with
      | external d =>
        obtain ⟨C, hC⟩ := ih v (S * R)
        exact ⟨C, fun n B A hB hA => hC n B _ hB (opBound_prod A (B d) hA (hB d))⟩
      | weight w t =>
        choose I hI using fun j : Fin v.length => ih (v.take j.val) 1
        choose O hO using fun j : Fin v.length => ih (v.drop (j.val + 1)) S
        refine ⟨∑ j, |I j| * |O j|, fun n B A hB hA => ?_⟩
        rw [planar]
        refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
        split
        · rw [abs_mul]
          exact mul_le_mul ((hI j n B 1 hB (opBound_identity _)).trans (le_abs_self _))
            ((hO j n B A hB hA).trans (le_abs_self _)) (abs_nonneg _) (abs_nonneg _)
        · simp only [abs_zero]
          positivity

/-- Centering needs a uniform bound on the moving comparison values and a pathwise vanishing error. -/
private def Tracks (P : Measure Ω) (x y : ℕ → Ω → ℝ) : Prop :=
  (∃ C : ℝ, ∀ n ω, |y n ω| ≤ C) ∧ ASLimit P (fun n ω => x n ω - y n ω) 0

/-- Subtracting the centering term only multiplies vanishing errors by bounded planar traces. -/
private lemma track_center {a b c x y z : ℕ → Ω → ℝ}
    (ha : Tracks P a x) (hb : Tracks P b y) (hc : Tracks P c z) :
    Tracks P (fun n ω => a n ω - b n ω * c n ω) (fun n ω => x n ω - y n ω * z n ω) := by
  obtain ⟨⟨A, hA⟩, ea⟩ := ha
  obtain ⟨⟨B, hB⟩, eb⟩ := hb
  obtain ⟨⟨C, hC⟩, ec⟩ := hc
  constructor
  · refine ⟨A + |B| * |C|, fun n ω => ?_⟩
    refine (abs_sub _ _).trans (add_le_add (hA n ω) ?_)
    rw [abs_mul]
    exact mul_le_mul ((hB n ω).trans (le_abs_self _)) ((hC n ω).trans (le_abs_self _))
      (abs_nonneg _) (abs_nonneg _)
  · filter_upwards [ea, eb, ec] with ω h₁ h₂ h₃
    have u := bdd_le_mul_tendsto_zero' B (.of_forall (fun n => hB n ω)) h₃
    have v := bdd_le_mul_tendsto_zero' C (.of_forall (fun n => hC n ω)) h₂
    have h := h₁.sub ((h₂.mul h₃).add (u.add v))
    simp only [mul_zero, add_zero, sub_zero] at h
    apply h.congr
    intro n
    ring

/-- Evaluate a monomial before taking its trace. -/
private def wordMatrix {n : ℕ} (W : Fin M → Square n) (B : Fin D → Square n)
    (w : List (Letter M D)) := (w.map (Letter.eval W B)).prod

/-- Trace the finite matrix product with an uncentered prefix and marked intervals. -/
private def markedTrace {n : ℕ} (W : Fin M → Square n) (B : Fin D → Square n)
    (pre : List (Letter M D)) (ws : List (List (Letter M D))) : ℝ :=
  normalizedTrace (wordMatrix W B pre * (ws.map (fun w => center (wordMatrix W B w))).prod)

/-- Expand the first empirical centering scalar while keeping the prefix on the left. -/
private lemma markedTrace_cons {n : ℕ} (W : Fin M → Square n) (B : Fin D → Square n)
    (pre w : List (Letter M D)) (ws : List (List (Letter M D))) :
    markedTrace W B pre (w :: ws) = markedTrace W B (pre ++ w) ws -
      wordTrace w W B * markedTrace W B pre ws := by
  simp [markedTrace, wordTrace, wordMatrix, center, normalizedTrace, sub_mul, mul_sub,
    smul_mul_assoc, mul_smul_comm, Matrix.trace_sub, Matrix.trace_smul, mul_assoc]
  <;> ring

/-- Ordinary word comparison extends to the whole inclusion–exclusion expansion. -/
private lemma markedTrace_tracks {W : (n : ℕ) → Ω → Fin M → Square (n + 1)}
    {B : (n : ℕ) → Ω → Fin D → Square (n + 1)} (h : PlanarAS P W B)
    (R : ℝ) (hB : ∀ n ω d, Programs.Stab.OpNormLe (B n ω d) R)
    (pre : List (Letter M D)) (ws : List (List (Letter M D))) :
    Tracks P (fun n ω => markedTrace (W n ω) (B n ω) pre ws)
      (fun n ω => centeredPlanar (B n ω) pre ws) := by
  have raw (w : List (Letter M D)) :
      Tracks P (fun n ω => wordTrace w (W n ω) (B n ω)) (fun n ω => planarTrace w (B n ω)) := by
    obtain ⟨C, hC⟩ := planar_envelope w.length w R 1
    exact ⟨⟨C, fun n ω => hC n _ 1 (hB n ω) (opBound_identity _)⟩, h w⟩
  induction ws generalizing pre with
  | nil => simpa [markedTrace, wordMatrix, centeredPlanar, wordTrace] using raw pre
  | cons w ws ih =>
    simpa only [centeredPlanar, markedTrace_cons] using track_center (ih (pre ++ w)) (raw w) (ih pre)

/-- In a linear test it suffices to evaluate words in the free generators. -/
private lemma freeAlgebra_words {ι : Type*} (Q : FreeAlgebra ℝ ι → Prop)
    (ha : ∀ x y, Q x → Q y → Q (x + y)) (hs : ∀ (r : ℝ) x, Q x → Q (r • x))
    (hw : ∀ l : List ι, Q ((l.map (FreeAlgebra.ι ℝ)).prod)) (p : FreeAlgebra ℝ ι) : Q p := by
  have expand (a : FreeAlgebra ℝ ι) (x y : FreeAlgebra ℝ ι)
      (h : ∀ l : List ι, Q (x * (l.map (FreeAlgebra.ι ℝ)).prod * y)) : Q (x * a * y) := by
    induction a generalizing x y with
    | grade0 r =>
      simpa [Algebra.algebraMap_eq_smul_one, mul_smul_comm, smul_mul_assoc] using
        hs r (x * y) (by simpa using h [])
    | grade1 i => simpa using h [i]
    | add a b ia ib => simpa [mul_add, add_mul] using ha _ _ (ia x y h) (ib x y h)
    | mul a b ia ib =>
      have inside (u : List ι) : Q (x * (u.map (FreeAlgebra.ι ℝ)).prod * (b * y)) := by
        simpa only [mul_assoc] using ib (x * (u.map (FreeAlgebra.ι ℝ)).prod) y
          (fun v => by simpa [mul_assoc] using h (u ++ v))
      simpa only [mul_assoc] using ia x (b * y) inside
  simpa using expand p 1 1 (fun l => by simpa using hw l)

/-- Scaling each generator contributes one factor per letter, including at scale zero. -/
private lemma lift_scaled_word {ι : Type*} {n : ℕ} (g : ι → Square n) (r : ℝ) (l : List ι) :
    (FreeAlgebra.lift ℝ (fun i => r • g i)) ((l.map (FreeAlgebra.ι ℝ)).prod) =
      r ^ l.length • (l.map g).prod := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.prod_cons, map_mul, FreeAlgebra.lift_ι_apply, ih,
      smul_mul_assoc, mul_smul_comm, smul_smul, List.length_cons, pow_succ]

/-- Fixed polynomial coefficients act pointwise on the whole sequence of draws. -/
private abbrev MatrixFamily (Ω : Type*) := (n : ℕ) → Ω → Square (n + 1)

/-- Extend a linear matrix test from one-colour words to a scaled polynomial block. -/
private lemma block_words (W : (n : ℕ) → Ω → Fin M → Square (n + 1))
    (B : (n : ℕ) → Ω → Fin D → Square (n + 1)) (σ : Fin M → ℝ) (b : Block M D)
    (Q : MatrixFamily Ω → Prop) (ha : ∀ x y, Q x → Q y → Q (x + y))
    (hs : ∀ (r : ℝ) x, Q x → Q (r • x))
    (hw : ∀ w : List (Letter M D), (∀ a ∈ w, a.color = b.color) →
      Q (fun n ω => wordMatrix (W n ω) (B n ω) w)) :
    Q (fun n ω => Block.eval (fun i => σ i • W n ω i) (B n ω) b) := by
  have liftCase {ι : Type} (tag : ι → Letter M D) (hc : ∀ i, (tag i).color = b.color)
      (r : ℝ) (p : FreeAlgebra ℝ ι) :
      Q (fun n ω => (FreeAlgebra.lift ℝ (fun i => r • Letter.eval (W n ω) (B n ω) (tag i))) p) := by
    refine freeAlgebra_words (fun z => Q (fun n ω =>
      (FreeAlgebra.lift ℝ (fun i => r • Letter.eval (W n ω) (B n ω) (tag i))) z)) ?_ ?_ ?_ p
    · intro x y hx hy
      simp only [map_add]
      exact ha _ _ hx hy
    · intro c x hx
      simp only [map_smul]
      exact hs c _ hx
    · intro l
      have hm := hw (l.map tag) (by
        intro a ha
        obtain ⟨i, _, rfl⟩ := List.mem_map.mp ha
        exact hc i)
      have hm' := hs (r ^ l.length) _ hm
      simp only [wordMatrix, List.map_map, Function.comp_def] at hm'
      simp only [lift_scaled_word]
      exact hm'
  cases b with
  | external p =>
    simpa [Block.eval, Letter.eval] using liftCase Letter.external (fun _ => rfl) 1 p
  | weight w p =>
    simpa [Block.eval, Letter.eval, Matrix.conjTranspose_smul, smul_ite] using
      liftCase (Letter.weight w) (fun _ => rfl) (σ w) p

/-- Fixing the other factors gives a real-linear functional of the remaining block. -/
private def centeredSlot {n : ℕ} (U V : Square n) : Square n →ₗ[ℝ] ℝ where
  toFun A := normalizedTrace (U * (center A * V))
  map_add' A B := by
    have hc : center (A + B) = center A + center B := by
      simp only [center, normalizedTrace, Matrix.trace_add, add_div, add_smul]
      abel
    simp [hc, add_mul, mul_add, normalizedTrace, add_div]
  map_smul' r A := by
    have hc : center (r • A) = r • center A := by
      simp [center, normalizedTrace, smul_sub, smul_smul, smul_eq_mul, mul_div_assoc]
    simp [hc, smul_mul_assoc, mul_smul_comm, normalizedTrace, smul_eq_mul, mul_div_assoc]

/-- Each weight's fixed initialization scale can be substituted into its two polynomial generators. -/
theorem free_of_planar {W : (n : ℕ) → Ω → Fin M → Square (n + 1)}
    {B : (n : ℕ) → Ω → Fin D → Square (n + 1)} (h : PlanarAS P W B)
    (R : ℝ) (hB : ∀ n ω d, Programs.Stab.OpNormLe (B n ω d) R) (σ : Fin M → ℝ) :
    AsymptoticallyFree P (fun n ω w => σ w • W n ω w) B := by
  let eval := fun n ω => Block.eval (fun i => σ i • W n ω i) (B n ω)
  let product := fun (l : List (Block M D)) n ω => (l.map (fun b => center (eval n ω b))).prod
  let words := fun (v : List (Option (Fin M) × List (Letter M D))) n ω =>
    (v.map (fun p => center (wordMatrix (W n ω) (B n ω) p.2))).prod
  have reduce (l : List (Block M D)) (U : MatrixFamily Ω)
      (hm : ∀ v : List (Option (Fin M) × List (Letter M D)),
        v.map Prod.fst = l.map Block.color → (∀ p ∈ v, ∀ a ∈ p.2, a.color = p.1) →
        ASLimit P (fun n ω => normalizedTrace (U n ω * words v n ω)) 0) :
      ASLimit P (fun n ω => normalizedTrace (U n ω * product l n ω)) 0 := by
    induction l generalizing U with
    | nil => simpa [words, product] using hm [] rfl (by simp)
    | cons b l ih =>
      let L := fun n ω => centeredSlot (U n ω) (product l n ω)
      change ASLimit P (fun n ω => L n ω (eval n ω b)) 0
      refine block_words W B σ b (fun X => ASLimit P (fun n ω => L n ω (X n ω)) 0) ?_ ?_ ?_
      · intro X Y hx hy
        filter_upwards [hx, hy] with ω hX hY
        simpa only [Pi.add_apply, map_add, add_zero] using hX.add hY
      · intro r X hx
        filter_upwards [hx] with ω hX
        simpa only [Pi.smul_apply, map_smul, smul_eq_mul, mul_zero] using hX.const_mul r
      · intro w hw
        let U' := fun n ω => U n ω * center (wordMatrix (W n ω) (B n ω) w)
        have htail := ih U' (by
          intro v hcol hv
          have hs := hm ((b.color, w) :: v) (by simpa using hcol)
            (by
              intro q hq
              rcases List.mem_cons.mp hq with rfl | hq
              · exact hw
              · exact hv q hq)
          simpa only [words, U', List.map_cons, List.prod_cons, mul_assoc] using hs)
        simp only [U', mul_assoc] at htail
        exact htail
  intro k hk l hlen hc
  have revChain : (l.reverse.map Block.color).IsChain (· ≠ ·) := by
    rw [List.isChain_map, List.isChain_reverse]
    exact hc.imp (fun _ _ h => Ne.symm h)
  have result := reduce l.reverse (fun _ _ => 1) (by
    intro v hcol hv
    have hne : v ≠ [] := by
      intro he
      have hlen' := congrArg List.length hcol
      simp [he, hlen] at hlen'
      omega
    have hvChain : v.IsChain (fun a b => a.1 ≠ b.1) := by
      have hh : (v.map Prod.fst).IsChain (· ≠ ·) := by rwa [hcol]
      simpa only [List.isChain_map] using hh
    have hz := fun n ω => alternating_planar_zero (Nat.succ_pos n) (B n ω) v hne hvChain hv
    have hh := (markedTrace_tracks h R hB [] (v.map Prod.snd)).2
    simpa only [hz, sub_zero, markedTrace, wordMatrix, List.map_nil, List.prod_nil, one_mul,
      List.map_map, Function.comp_def, words] using hh)
  simpa [centeredTrace, product, eval, List.map_map, Function.comp_def] using result

/-- The deterministic-matrix specialization uses one external algebra and the centering of [F:10–27]. -/
theorem gaussian_deterministic_free (X : SquareDraw P M) (B : (n : ℕ) → Fin D → Square (n + 1))
    (R : ℝ) (hB : ∀ n d, Programs.Stab.OpNormLe (B n d) R) (σ : Fin M → ℝ) :
    AsymptoticallyFree P (fun n ω w => σ w • X.weight n ω w) (fun n _ => B n) :=
  free_of_planar (deterministic_planarAS X B R hB) R (fun n _ d => hB n d) σ

theorem diagonal_opNormLe {n : ℕ} (a : Fin n → ℝ) (R : ℝ) (h : ∀ i, |a i| ≤ R) :
    Programs.Stab.OpNormLe (Matrix.diagonal a) R := by
  intro v
  change (∑ i, ((Matrix.diagonal a).mulVec v i) ^ 2) ≤ R ^ 2 * ∑ i, v i ^ 2
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i _
  rw [Matrix.mulVec_diagonal, mul_pow]
  have hs : a i ^ 2 ≤ R ^ 2 := by
    calc
      a i ^ 2 = |a i| ^ 2 := (sq_abs _).symm
      _ ≤ R ^ 2 := pow_le_pow_left₀ (abs_nonneg _) (h i) 2
  exact mul_le_mul_of_nonneg_right hs (sq_nonneg (v i))

/-- All bounded diagonal images share one colour in TP3 [F:37–47, thm:FreeIndependencePrinciple]. -/
theorem gaussian_diagonal_free (X : SquareDraw P M) (b : (n : ℕ) → Ω → Fin D → Fin (n + 1) → ℝ)
    (R : ℝ) (hb : ∀ n ω d i, |b n ω d i| ≤ R) (σ : Fin M → ℝ) :
    AsymptoticallyFree P (fun n ω w => σ w • X.weight n ω w)
      (fun n ω d => Matrix.diagonal (b n ω d)) := by
  exact free_of_planar (diagonal_planarAS X b R hb) R
    (fun n ω d => diagonal_opNormLe _ R (hb n ω d)) σ

/-- The square NETSOR⊤ free independence principle [F:37–47, thm:FreeIndependencePrinciple]. -/
theorem netsor_asymptotically_free {I : ℕ} (X : SquareDraw P M)
    (V : (n : ℕ) → Ω → Fin (n + 1) → Fin I → ℝ)
    (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : Fin M → ℝ)
    (φ : (k : ℕ) → (Fin (I + k) → ℝ) → ℝ) (K : ℕ)
    (ψ : Fin D → (Fin (I + K) → ℝ) → ℝ) (R : ℝ) (hb : ∀ d u, |ψ d u| ≤ R) :
    AsymptoticallyFree P (fun n ω w => σ w • X.weight n ω w) (fun n ω d =>
      let rows := Programs.IV.gvarsV mat tr (fun k => σ (mat k)) (fun k _ => φ k)
        (fun _ _ _ => 0) (n + 1) (V n ω) K (X.raw n ω)
      Matrix.diagonal fun i => ψ d (Fin.append (V n ω i) (rows i))) :=
  gaussian_diagonal_free X _ R (fun n ω d i => hb d _) σ

def signGate (x : ℝ) : ℝ := if 0 ≤ x then 1 else -1

/-- Four inputs 2eⱼ to the same linear first layer give the four NETSOR input vectors [N:60–63]. -/
def signInput {n : ℕ} (G : Fin n → Fin 4 → ℝ) (w : Fin 4) : Fin n → ℝ :=
  Limits.pre 4 n 1 id (Pi.single w 2) 0 ((), G)

theorem sign_input_joint_law (n : ℕ) :
    MeasurePreserving (fun (G : Fin n → Fin 4 → ℝ) i w => signInput G w i)
      (Limits.weightLaw n 4) (Measure.pi fun _ : Fin n => Programs.stdPi 4) := by
  have h : (fun (G : Fin n → Fin 4 → ℝ) i w => signInput G w i) = id := by
    funext G i w
    change Ops.dot 4 (G i) (Pi.single w 2) * (1 / Real.sqrt (4 : ℝ)) = G i w
    have hd : Ops.dot 4 (G i) (Pi.single w 2) = G i w * 2 := by
      rw [Ops.dot_eq]
      exact dotProduct_single (G i) 2 w
    have hs : Real.sqrt (4 : ℝ) = 2 := by
      rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 2)]
    rw [hd, hs]
    ring
  rw [h]
  exact MeasurePreserving.id (Limits.weightLaw n 4)

/-- The sign gate is a Borel two-valued function. -/
private theorem measurable_signGate : Measurable signGate := by
  unfold signGate
  exact Measurable.ite (measurableSet_le measurable_const measurable_id)
    measurable_const measurable_const

/-- Every sign value has unit magnitude. -/
private theorem signGate_cases (x : ℝ) : signGate x = 1 ∨ signGate x = -1 := by
  unfold signGate
  split <;> simp

/-- Gaussian reflection pairs the two signs off the null set at zero. -/
private theorem integral_signGate_gaussian :
    ∫ x, signGate x ∂gaussianReal 0 1 = 0 := by
  have hzero : gaussianReal 0 1 ({0} : Set ℝ) = 0 :=
    gaussianReal_absolutelyContinuous 0 one_ne_zero Real.volume_singleton
  have hodd : (fun x : ℝ => signGate (-x)) =ᵐ[gaussianReal 0 1] fun x => -signGate x := by
    filter_upwards [measure_eq_zero_iff_ae_notMem.1 hzero] with x hx
    have hx' : x ≠ 0 := fun h => hx (Set.mem_singleton_iff.2 h)
    rcases lt_or_gt_of_ne hx' with h | h
    · simp only [signGate, if_neg h.not_ge, if_pos (show 0 ≤ -x by linarith), neg_neg]
    · simp only [signGate, if_pos h.le, if_neg (show ¬ 0 ≤ -x by linarith)]
  have h := integral_map (μ := gaussianReal 0 1) (φ := fun x : ℝ => -x) (f := signGate)
    measurable_neg.aemeasurable measurable_signGate.aestronglyMeasurable
  rw [gaussianReal_map_neg, neg_zero, integral_congr_ae hodd, integral_neg] at h
  linarith

/-- The fourth-moment rate makes each empirical sign mean vanish under any width coupling. -/
private theorem sign_input_mean_as
    (G : (n : ℕ) → Ω → Fin (n + 1) → Fin 4 → ℝ)
    (hG : ∀ n, MeasurePreserving (G n) P (Limits.weightLaw (n + 1) 4)) (w : Fin 4) :
    ASLimit P (fun n ω => (∑ i, signGate (signInput (G n ω) w i)) / ((n + 1 : ℕ) : ℝ)) 0 := by
  let ψ : (Fin 4 → ℝ) → ℝ := fun u => signGate (u w)
  have hψ : Measurable ψ := measurable_signGate.comp (measurable_pi_apply w)
  have hLp : MemLp ψ 4 (Programs.stdPi 4) :=
    MemLp.of_bound hψ.aestronglyMeasurable 1 (Eventually.of_forall fun u => by
      rcases signGate_cases (u w) with h | h <;> simp [ψ, h])
  have hmean : ∫ u, ψ u ∂Programs.stdPi 4 = 0 := by
    have heval : MeasurePreserving (fun u : Fin 4 → ℝ => u w)
        (Programs.stdPi 4) (gaussianReal 0 1) := measurePreserving_eval _ w
    have h := integral_map (μ := Programs.stdPi 4) (φ := fun u : Fin 4 → ℝ => u w)
      (f := signGate) heval.measurable.aemeasurable measurable_signGate.aestronglyMeasurable
    rw [heval.map_eq, integral_signGate_gaussian] at h
    exact h.symm
  let rows (n : ℕ) (ω : Ω) (i : Fin (n + 1)) (j : Fin 4) := signInput (G n ω) j i
  have hrows (n : ℕ) : MeasurePreserving (rows n) P
      (Measure.pi fun _ : Fin (n + 1) => Programs.stdPi 4) :=
    (sign_input_joint_law (n + 1)).comp (hG n)
  refine ProgramsAS.ae_tendsto_of_summable
    (X := fun n (u : Fin (n + 1) → Fin 4 → ℝ) =>
      (∑ i, ψ (u i)) / ((n + 1 : ℕ) : ℝ)) (c := 0)
    (fun ε hε => ?_) P rows (fun n => (hrows n).measurable) (fun n => (hrows n).map_eq)
  obtain ⟨C, hC, hbound⟩ := Rate.lln_pi_fourth_le (Programs.stdPi 4) hLp hε
  refine Rate.rateIdeal_summableRate.ofReal_inv_sq (fun _ => prob_le_one) (C := C) ?_
  intro n hn
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  calc
    _ ≤ ENNReal.ofReal (C / (((n + 1 : ℕ) : ℝ) ^ 2)) := by
      simpa only [hmean] using hbound (n + 1) (Nat.succ_pos n)
    _ ≤ ENNReal.ofReal (C / (n : ℝ) ^ 2) := by
      apply ENNReal.ofReal_le_ofReal
      refine div_le_div_of_nonneg_left hC (by positivity) (pow_le_pow_left₀ hn'.le ?_ 2)
      exact_mod_cast Nat.le_succ n

/-- The alternating centered trace is the row average of four scalar factors. -/
private theorem centered_sign_word {n : ℕ} (a b : Fin n → ℝ) :
    centeredTrace [Matrix.diagonal b, Matrix.diagonal a, Matrix.diagonal b, Matrix.diagonal a] =
      let x := (∑ i, a i) / (n : ℝ)
      let y := (∑ i, b i) / (n : ℝ)
      (∑ i, (a i - x) * ((b i - y) * ((a i - x) * (b i - y)))) / (n : ℝ) := by
  have hcenter (v : Fin n → ℝ) :
      center (Matrix.diagonal v) = Matrix.diagonal (fun i => v i - (∑ j, v j) / (n : ℝ)) := by
    simp only [center, normalizedTrace, Matrix.trace_diagonal]
    rw [← Matrix.diagonal_one', ← Matrix.diagonal_smul, ← Matrix.diagonal_sub]
    simp only [Pi.sub_apply, Pi.smul_def, Pi.one_apply, smul_eq_mul, mul_one]
  change normalizedTrace (center (Matrix.diagonal a) * (center (Matrix.diagonal b) *
    (center (Matrix.diagonal a) * (center (Matrix.diagonal b) * 1)))) = _
  simp only [mul_one, hcenter, Matrix.diagonal_mul_diagonal, normalizedTrace,
    Matrix.trace_diagonal]

/-- Two sign diagonals with vanishing empirical means have alternating centered trace tending to one. -/
private theorem centered_sign_word_tendsto (a b : (n : ℕ) → Fin (n + 1) → ℝ)
    (ha : ∀ n i, a n i = 1 ∨ a n i = -1) (hb : ∀ n i, b n i = 1 ∨ b n i = -1)
    (hx : Tendsto (fun n => (∑ i, a n i) / ((n + 1 : ℕ) : ℝ)) atTop (𝓝 0))
    (hy : Tendsto (fun n => (∑ i, b n i) / ((n + 1 : ℕ) : ℝ)) atTop (𝓝 0)) :
    Tendsto (fun n => centeredTrace
      [Matrix.diagonal (b n), Matrix.diagonal (a n), Matrix.diagonal (b n), Matrix.diagonal (a n)])
      atTop (𝓝 1) := by
  let x (n : ℕ) := (∑ i, a n i) / ((n + 1 : ℕ) : ℝ)
  let y (n : ℕ) := (∑ i, b n i) / ((n + 1 : ℕ) : ℝ)
  let f (s t : ℝ) (n : ℕ) := (s - x n) * ((t - y n) * ((s - x n) * (t - y n)))
  apply Metric.tendsto_nhds.2
  intro ε hε
  have hclose (s t : ℝ) (hst : s * (t * (s * t)) = 1) :
      ∀ᶠ n in atTop, dist (f s t n) 1 < ε / 2 := by
    have hs : Tendsto (fun n => s - x n) atTop (𝓝 s) := by
      have hc : Tendsto (fun _ : ℕ => s) atTop (𝓝 s) := tendsto_const_nhds
      simpa only [sub_zero] using hc.sub hx
    have ht : Tendsto (fun n => t - y n) atTop (𝓝 t) := by
      have hc : Tendsto (fun _ : ℕ => t) atTop (𝓝 t) := tendsto_const_nhds
      simpa only [sub_zero] using hc.sub hy
    have hf : Tendsto (f s t) atTop (𝓝 1) := by
      simpa only [f, hst] using hs.mul (ht.mul (hs.mul ht))
    exact Metric.tendsto_nhds.1 hf (ε / 2) (by linarith)
  filter_upwards [hclose 1 1 (by norm_num), hclose 1 (-1) (by norm_num),
    hclose (-1) 1 (by norm_num), hclose (-1) (-1) (by norm_num)] with n hpp hpn hnp hnn
  have hi (i : Fin (n + 1)) : |f (a n i) (b n i) n - 1| < ε / 2 := by
    rw [← Real.dist_eq]
    rcases ha n i with h | h <;> rcases hb n i with h' | h' <;> rw [h, h']
    · exact hpp
    · exact hpn
    · exact hnp
    · exact hnn
  have hn : (0 : ℝ) < ((n + 1 : ℕ) : ℝ) := by positivity
  have hlo : 1 - ε / 2 ≤ (∑ i, f (a n i) (b n i) n) / ((n + 1 : ℕ) : ℝ) := by
    apply (le_div_iff₀ hn).2
    have h := Finset.sum_le_sum (s := Finset.univ) fun i _ =>
      (show 1 - ε / 2 ≤ f (a n i) (b n i) n by linarith [(abs_lt.mp (hi i)).1])
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at h
    linarith
  have hhi : (∑ i, f (a n i) (b n i) n) / ((n + 1 : ℕ) : ℝ) ≤ 1 + ε / 2 := by
    apply (div_le_iff₀ hn).2
    have h := Finset.sum_le_sum (s := Finset.univ) fun i _ =>
      (show f (a n i) (b n i) n ≤ 1 + ε / 2 by linarith [(abs_lt.mp (hi i)).2])
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at h
    linarith
  rw [centered_sign_word, Real.dist_eq, abs_lt]
  change -ε < (∑ i, f (a n i) (b n i) n) / ((n + 1 : ℕ) : ℝ) - 1 ∧
    (∑ i, f (a n i) (b n i) n) / ((n + 1 : ℕ) : ℝ) - 1 < ε
  constructor <;> linarith

/- [J:67–69, cor:NNFreeIndependence]
Furthermore, for any mutually independent partition $\mathcal{X}_{1},\ldots,\mathcal{X}_{k}$ of $\{Z^{x}:x\in\pi\}$, the random diagonal matrix collections
$\mathcal D(\{x: Z^{x}\in\mathcal{X}_{1}\}),\ldots,\mathcal D(\{x:Z^{x}\in\mathcal{X}_{k}\})$
are asymptotically free.
The program consists of the four first-layer vectors in [N:63], with singleton partition and no Nonlin.
Their entire row array has the product law above. Sign is a bounded image [F:44]. The projection
polynomials use colours 1,0,1,0 from right to left. Both the family and word have size four [F:11–25]. -/
theorem independent_sign_diagonals_counterexample
    (G : (n : ℕ) → Ω → Fin (n + 1) → Fin 4 → ℝ)
    (hG : ∀ n, MeasurePreserving (G n) P (Limits.weightLaw (n + 1) 4)) :
    let A := fun n ω (w : Fin 4) => Matrix.diagonal fun i => signGate (signInput (G n ω) w i)
    let word : List (Fin 4) := [1, 0, 1, 0]
    ASLimit P (fun n ω => centeredTrace (word.map (A n ω))) 1 ∧
      ¬ CenteredWordsVanish P id A 4 := by
  intro A word
  have htrace : ASLimit P (fun n ω => centeredTrace (word.map (A n ω))) 1 := by
    unfold ASLimit
    filter_upwards [sign_input_mean_as G hG 0, sign_input_mean_as G hG 1] with ω h₀ h₁
    exact centered_sign_word_tendsto
      (fun n i => signGate (signInput (G n ω) 0 i))
      (fun n i => signGate (signInput (G n ω) 1 i))
      (fun n i => signGate_cases _) (fun n i => signGate_cases _) h₀ h₁
  refine ⟨htrace, ?_⟩
  intro hfree
  have hchain : ([1, 0, 1, 0] : List (Fin 4)).IsChain (fun a b => a ≠ b) := by decide
  have hzero : ASLimit P (fun n ω => centeredTrace (word.map (A n ω))) 0 :=
    hfree word rfl hchain
  unfold ASLimit at htrace hzero
  obtain ⟨ω, h₁, h₀⟩ := (htrace.and hzero).exists
  exact one_ne_zero (tendsto_nhds_unique h₁ h₀)

/-- Products of diagonal matrices reduce to coordinatewise products under the trace. -/
private theorem normalizedTrace_diagonal_prod {n : ℕ} (a : Fin D → Fin n → ℝ) (v : List (Fin D)) :
    normalizedTrace ((v.map fun d => Matrix.diagonal (a d)).prod) =
      (∑ i, (v.map fun d => a d i).prod) / n := by
  have hd : (v.map fun d => Matrix.diagonal (a d)).prod =
      Matrix.diagonal (fun i => (v.map fun d => a d i).prod) := by
    induction v with
    | nil => exact Matrix.diagonal_one.symm
    | cons d v ih =>
      simp only [List.map_cons, List.prod_cons, ih, Matrix.diagonal_mul_diagonal]
  rw [normalizedTrace, hd, Matrix.trace_diagonal]

/-- The true joint diagonal law is the ordinary joint row law [N:186–200, J:67–69 corrected]. -/
theorem diagonal_joint_moments (X : SquareDraw P M)
    (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (K : ℕ)
    (hφm : ∀ k, Measurable (φ k)) (hφ : ∀ k, Programs.Measurable.PolyBounded (φ k))
    (ψ : Fin D → (Fin K → ℝ) → ℝ) (hψ : ∀ d, Measurable (ψ d))
    (hψb : ∀ d, Programs.Measurable.PolyBounded (ψ d)) (v : List (Fin D)) :
    let μ := Programs.Measurable.limLaw mat tr σ φ K
    let T := fun n ω => normalizedTrace ((v.map fun d => Matrix.diagonal fun i =>
      ψ d (Programs.gvarsT mat tr σ φ (n + 1) K (X.raw n ω) i)).prod)
    ASLimit P T (∫ u, (v.map fun d => ψ d u).prod ∂μ) ∧
      (ProbabilityTheory.iIndepFun ψ μ →
        ASLimit P T (∏ d, ∫ u, (ψ d u) ^ v.count d ∂μ)) := by
  dsimp only
  simp only [normalizedTrace_diagonal_prod]
  let μ := Programs.Measurable.limLaw mat tr σ φ K
  let f : (Fin K → ℝ) → ℝ := fun u => (v.map fun d => ψ d u).prod
  have htest (w : List (Fin D)) : Measurable (fun u => (w.map fun d => ψ d u).prod) ∧
      Programs.Measurable.PolyBounded (fun u => (w.map fun d => ψ d u).prod) := by
    induction w with
    | nil => exact ⟨measurable_const, Programs.Measurable.PolyBounded.const 1⟩
    | cons d w ih =>
      simp only [List.map_cons, List.prod_cons]
      exact ⟨(hψ d).mul ih.1, (hψb d).mul ih.2⟩
  have hfm : Measurable f := (htest v).1
  have hfb : Programs.Measurable.PolyBounded f := (htest v).2
  let avg (n : ℕ) (G : Programs.Idx M n → ℝ) : ℝ :=
    (∑ i, f (Programs.gvarsT mat tr σ φ n K G i)) / n
  let c : ℝ := ∫ u, f u ∂μ
  have hlim : ASLimit P (fun n ω => avg (n + 1) (X.raw n ω)) c := by
    refine ProgramsAS.ae_tendsto_of_summable (μ := fun n => Programs.matsLaw M (n + 1))
      (X := fun n => avg (n + 1)) (c := c) ?_ P X.raw
      (fun n => (X.law n).measurable) (fun n => (X.law n).map_eq)
    intro ε hε
    let bad (n : ℕ) := Programs.matsLaw M n {G | ε ≤ |avg n G - c|}
    change (∑' n, bad (n + 1)) ≠ ∞
    have hrate : Rate.InvSqRate bad :=
      Programs.Measurable.netsor_measurable_master_rate (mat := mat) (tr := tr) (σ := σ)
        hφm hφ hfm hfb hε
    exact ne_top_of_le_ne_top (Rate.invSq_summable (fun _ => prob_le_one) hrate)
      (ENNReal.tsum_comp_le_tsum_of_injective Nat.succ_injective bad)
  refine ⟨hlim, ?_⟩
  intro hi
  have hprod : f = fun u => ∏ d, (ψ d u) ^ v.count d := by
    funext u
    calc
      (v.map fun d => ψ d u).prod = ∏ d ∈ v.toFinset, (ψ d u) ^ v.count d :=
        Finset.prod_list_map_count v (fun d => ψ d u)
      _ = ∏ d, (ψ d u) ^ v.count d := by
        refine Finset.prod_subset (Finset.subset_univ _) ?_
        intro d _ hd
        rw [List.mem_toFinset] at hd
        rw [List.count_eq_zero_of_not_mem hd, pow_zero]
  have hfactor : c = ∏ d, ∫ u, (ψ d u) ^ v.count d ∂μ := by
    change (∫ u, f u ∂μ) = _
    rw [hprod]
    exact hi.integral_fun_prod_comp (f := fun d (x : ℝ) => x ^ v.count d)
      (fun d => (hψ d).aemeasurable)
      (fun d => (measurable_id.pow_const (v.count d)).aestronglyMeasurable)
  rw [hfactor] at hlim
  exact hlim

end TensorEngine.TPCor.RMT
