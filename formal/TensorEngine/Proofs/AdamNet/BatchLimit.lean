/- The fixed finite horizon and the examples are outside the Gaussian
   expectation. No iid assumption on examples and no interchange with a
   growing number of steps. -/
import TensorEngine.Proofs.AdamNet.BatchExec
import TensorEngine.Proofs.AdamNet.GaugeOwn

noncomputable section

namespace TensorEngine.Programs.AdamNet.Batch

open MeasureTheory GenX InProb
open TensorEngine.Programs.Outer (matM trM sigM ordM ket row)

variable {T t n : ℕ} {Tag Mat Vec : Type} [Fintype Tag] [Fintype Mat] [Fintype Vec]
  (B : Batch T Tag Mat Vec) (s : Schedule Mat Vec)

abbrev Draw (n : ℕ) := Idx (B.union.nMat T) n → ℝ

def executedW (Z : B.Draw n) := B.runW s (B.union.W0 T Z) (fun v => B.union.g0 T Z (.inl v))

def trainedW (Z : B.Draw n) (t : ℕ) :=
  (B.panel (index T t)).reW (B.executedW s Z t).W (B.executedW s Z t).w

def limitW (t : ℕ) (e : RE Tag Vec) :=
  B.union.limitW (clocks s T) T t (copy (index T t) e)

theorem trained_eq (ht : t ≤ T) (Z : B.Draw n) (e : RE Tag Vec) :
    B.trainedW s Z t e = B.union.trainedW (clocks s T) T Z t (copy (index T t) e) := by
  unfold trainedW executedW Net.trainedW Net.executedW
  rw [← B.run_eq s _ _ ht, B.read_copy]
  rfl

/-- At every width and every draw the actual interleaved GenX rows
    decode to the current panel at weights trained on the earlier ones. -/
theorem decodeW_exec (ht : t ≤ T) (Z : B.Draw n) (e : RE Tag Vec) (i : Fin n) :
    let N := B.union
    let c := clocks s T
    N.decodeW c T t (copy (index T t) e) (row ordM (N.kernelW c)
      (N.gvarsW c T Z) (2 * N.K T) le_rfl i) = B.trainedW s Z t e i := by
  rw [B.trained_eq s ht]
  exact Net.decodeW_exec B.union_wf _ ht _ _ _

theorem avg_limitW {D : ℕ} (sel : Fin D → RE Tag Vec × ℕ)
    (hs : ∀ d, (sel d).1.Poly ∧ (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f L p) :
    RowStats (M := B.union.nMat T)
      (fun _ W i => f fun d => B.trainedW s W (sel d).2 (sel d).1 i)
      (∫ ξ, f (fun d => B.limitW s (sel d).2 (sel d).1 ξ) ∂stdPi (2 * B.union.K T)) := by
  have he {m} (d : Fin D) (Z : B.Draw m) := B.trained_eq s (hs d).2 Z (sel d).1
  simp_rw [he]
  exact Net.avg_limitW (clocks s T) B.union_poly B.union_wf
    (fun d => (copy (index T (sel d).2) (sel d).1, (sel d).2))
    (fun d => ⟨copy_poly _ (hs d).1, (hs d).2⟩) hf

theorem mom_limitW (ht : t ≤ T) {a : Tag} {e f : RE Tag Vec}
    (ha : (B.panel (index T t)).ins a = .mom e f) :
    CvP (matsLaw (B.union.nMat T)) (fun _ Z =>
      (B.panel (index T t)).momW (B.executedW s Z t).W (B.executedW s Z t).w a)
      (∫ ξ, B.limitW s t e ξ * B.limitW s t f ξ ∂stdPi (2 * B.union.K T)) := by
  let d := index T t
  have h : B.union.ins (d,a) = .mom (copy d e) (copy d f) := congrArg (line d) ha
  have he {m} (Z : B.Draw m) :
      (B.panel (index T t)).momW (B.executedW s Z t).W (B.executedW s Z t).w a =
      B.union.momW (B.union.executedW (clocks s T) T Z t).W
        (B.union.executedW (clocks s T) T Z t).w (d,a) := by
    unfold executedW
    rw [← B.run_eq s _ _ ht, (B.pass_copy _ d a).2]
    rfl
  simp_rw [he]
  exact Net.mom_limitW _ B.union_wf B.union_poly ht h

/-- Entire change in a matrix, including retention, on its NEW batch input. -/
theorem own_limitW (ht : t+1 ≤ T) {a : Tag} {k : Mat} {e : RE Tag Vec}
    (ha : (B.panel (index T (t+1))).ins a = .fwd k e) :
    let d := index T (t+1)
    let N := B.union
    let c := clocks s T
    let K := 2 * N.K T
    let Z := ket (matM (N.pMat T)) (trM N.pTr) (sigM fun _ => 1) ordM (N.kernelW c) K K
    CvP (matsLaw (N.nMat T)) (fun n W => Stab.ms (Ops.linear (1 / Real.sqrt n)
      (fun i j => (B.executedW s W (t+1)).W k i j - (B.executedW s W t).W k i j)
      (B.trainedW s W (t+1) e)))
      (∫ ξ, (∫ ζ, N.ownPair c k (d,a) (copy d e) t (Net.tape K (Z ξ)) (Net.tape K (Z ζ))
        ∂stdPi K) ^ 2 ∂stdPi K) := by
  let d := index T (t+1)
  have h : B.union.ins (d,a) = .fwd k (copy d e) := congrArg (line d) ha
  dsimp only
  simp_rw [B.trained_eq s ht, executedW, ← B.run_eq s _ _ ht,
    ← B.run_eq s _ _ (Nat.le_of_succ_le ht)]
  exact Net.own_limitW _ B.union_wf B.union_poly ht h

/-- Vector own effects likewise use the next panel's inputs. -/
theorem vown_avgW (ht : t+1 ≤ T) {D : ℕ} (vs : Fin D → Vec) {rs : Fin D → RE Tag Vec}
    (hrs : ∀ d, (rs d).Poly) {f : (Fin 1 → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f L p) :
    RowStats (M := B.union.nMat T) (fun _ W i => f fun _ =>
      ∑ d, ((B.executedW s W (t+1)).w (vs d) i - (B.executedW s W t).w (vs d) i) *
        B.trainedW s W (t+1) (rs d) i)
      (∫ ξ, f (fun _ => ∑ d, (B.limitW s (t+1) (.vpar (vs d)) ξ -
        B.limitW s t (.vpar (vs d)) ξ) * B.limitW s (t+1) (rs d) ξ)
          ∂stdPi (2 * B.union.K T)) := by
  simp_rw [B.trained_eq s ht, executedW, ← B.run_eq s _ _ ht,
    ← B.run_eq s _ _ (Nat.le_of_succ_le ht)]
  exact Net.vown_avgW (clocks s T) B.union_wf B.union_poly ht (fun d => .inl (vs d))
    (rs := fun d => copy (index T (t+1)) (rs d)) (fun d => copy_poly _ (hrs d)) hf

theorem mul_backward_limitW (ht : t ≤ T) {dy gate : RE Tag Vec} (hd : dy.Poly) (hb : gate.Poly) :
    let V := fun ξ => Ops.mulElem (B.limitW s t dy ξ) (B.limitW s t gate ξ)
    let c := ∫ ξ, V ξ ^ 2 ∂stdPi (2 * B.union.K T)
    Integrable (fun ξ => V ξ ^ 2) (stdPi (2 * B.union.K T)) ∧
    RowStats (M := B.union.nMat T) (fun _ W i => Ops.mulElem
      (B.trainedW s W t dy i) (B.trainedW s W t gate i) ^ 2) c ∧
    (0 < c ↔ ∃ ξ, B.limitW s t dy ξ ≠ 0 ∧ B.limitW s t gate ξ ≠ 0) := by
  simp_rw [B.trained_eq s ht]
  exact Net.mul_backward_limitW _ B.union_poly B.union_wf ht (copy_poly _ hd) (copy_poly _ hb)

open TensorEngine.Rules Exp

variable (P : Gauge Mat Vec)

def rawRow (Z : B.Draw n) (t : ℕ) (e : RE Tag Vec) (u : ℝ) (i : Fin n) :=
  let S := B.rawRun s (B.union.W0 T Z) (fun v => B.union.g0 T Z (.inl v)) P t
  u * (B.panel (index T t)).reW (P.W S) (P.w S) e i

def RawEnergy (A : Finset String) (ray : String → ℝ) (t : ℕ) (dy gate : RE Tag Vec) (g b m : Exp) : Prop :=
  let energy (n : ℕ) (Z : B.Draw n) (i : Fin n) :=
    let R := B.rawRow s P Z t
    (Ops.mulElem (R dy ((n : ℝ) ^ val A ray g) i) (R gate ((n : ℝ) ^ val A ray b) i) /
      (n : ℝ) ^ val A ray m) ^ 2
  let c := ∫ ξ, Ops.mulElem (B.limitW s t dy ξ) (B.limitW s t gate ξ) ^ 2 ∂stdPi (2 * B.union.K T)
  RowStats energy c ∧ (0 < c ↔ ∃ ξ, B.limitW s t dy ξ ≠ 0 ∧ B.limitW s t gate ξ ≠ 0)

variable (hf : P.Fits) (ht : t ≤ T)
include hf ht

theorem rawRow_eq (Z : B.Draw n) (e : RE Tag Vec) (u : ℝ) (i : Fin n) :
    B.rawRow s P Z t e u i = B.union.rawRow (units P T) (clocks s T)
      (B.union.W0 T Z) (B.union.g0 T Z) t (copy (index T t) e) u i := by
  dsimp only [rawRow]
  rw [B.gauge_transport _ _ _ _ (Fin.pos i) hf, (P.views (Fin.pos i) hf _).1,
    (P.views (Fin.pos i) hf _).2, Net.gauge_row _ _ _ _ _ (Fin.pos i) (units_fit P hf)]
  exact congrArg (u * ·) (congrFun (B.trained_eq s ht Z e) i)

theorem raw_mul_backward_rule (A : Finset String) (ray : String → ℝ)
    {dy u v : RE Tag Vec} (hd : dy.Poly) (hu : u.Poly) (hv : v.Poly)
    (op : OpInfo) (hk : op.kind = "mul") (g x y : Exp) (p : Option ParamScales)
    (factor : Option Exp) (a : Assumptions) (effects : Effects) :
    ∃ mx my, (ruleBackward op [x,y] g p factor a).run effects = .ok ([some mx, some my], effects) ∧
      B.RawEnergy s P A ray t dy v g y mx ∧ B.RawEnergy s P A ray t dy u g x my := by
  dsimp only [RawEnergy]
  simp_rw [B.rawRow_eq s P hf ht]
  exact Net.raw_mul_backward_rule _ B.union_poly B.union_wf (units_fit P hf) A ray ht
    (copy_poly _ hd) (copy_poly _ hu) (copy_poly _ hv) op hk g x y p factor a effects

end TensorEngine.Programs.AdamNet.Batch
