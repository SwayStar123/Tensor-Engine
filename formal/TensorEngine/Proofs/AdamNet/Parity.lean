/- Sign-flip parity of an AdamNet program: a measure-preserving sign flip of some initial matrices and free vector
   inits, under which every instruction of the frozen ideal program is even, odd or zero, kills the limits of the odd
   moments.

   The argument runs on the frozen ideal program at finite width (`idA`, `idZ`: moments read as their limits m*, use
   events as the limit outer functions `Ostar` of the own factors), whose moment averages converge to m*
   (`toConst_avgI`). The executed program is not flip-symmetric when a nonlinear σ reads an odd moment (ℓ'(f) with f
   odd); the frozen one is, since σ reads constants. A sign class s (`PRel`): the flipped value is s times the value,
   and zero when s = 0. Classes propagate through the row expressions (`RE.HasPar`, checked on the instruction table:
   σ of moments keeps the class of its argument, or vanishes when the moments of non-even class do; g keeps classes
   as `GPar` says); a matrix use has the flip sign of its matrix times its input's class, plus an event that is zero
   (zero own factors: Adam maps a zero gradient history to 0, `Ostar_zero`) or even (even own factors). By induction
   over steps and ranks (`claim_all`), every moment of non-even class has limit 0 (`mStar_odd`): the frozen average
   is odd under a measure-preserving map, so its limit is 0 (`cvp_zero_of_odd`). Corollaries for the executed
   network: those moments → 0 (`mom_limit_odd`), and a use with zero own factors has a cumulative own update
   (W_t − W_0) e_t/√n of mean square → 0 (`own_ms_zero`). -/
import TensorEngine.Proofs.AdamNet.Limit
import TensorEngine.Proofs.AttentionLimit.Init
import TensorEngine.Proofs.Programs.Adam.AdamMap
import TensorEngine.Proofs.Programs.Adam.Traj

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX InProb

/-! ### Sign classes -/

/-- The flipped value x' is s times the value x, and x = 0 when s = 0 (s = 1 even, s = −1 odd, s = 0 zero). -/
def PRel (s : SignType) (x x' : ℝ) : Prop := x' = s * x ∧ (s = 0 → x = 0)

/-- The class s refines to s': zero has every class. -/
def Refines (s s' : SignType) : Prop := s = 0 ∨ s = s'

/-- g maps values of class q to values of class s. -/
def GPar (g : ℝ → ℝ) (q s : SignType) : Prop := ∀ x x', PRel q x x' → PRel s (g x) (g x')

namespace PRel

variable {s s' : SignType} {x x' y y' : ℝ}

lemma zero (s : SignType) : PRel s 0 0 := ⟨by simp, fun _ => rfl⟩

lemma even (x : ℝ) : PRel 1 x x := ⟨by simp, fun h => absurd h (by decide)⟩

lemma eq_zero (h : PRel 0 x x') : x = 0 ∧ x' = 0 := by
  have hx := h.2 rfl
  refine ⟨hx, ?_⟩
  rw [h.1, hx]
  simp

lemma mono (h : PRel s x x') (hs : Refines s s') : PRel s' x x' := by
  rcases hs with rfl | rfl
  · obtain ⟨rfl, rfl⟩ := h.eq_zero
    exact zero s'
  · exact h

lemma mul (h : PRel s x x') (h' : PRel s' y y') : PRel (s * s') (x * y) (x' * y') := by
  refine ⟨by rw [h.1, h'.1, SignType.coe_mul]; ring, fun hs => ?_⟩
  rcases mul_eq_zero.1 hs with h0 | h0
  · rw [h.2 h0, zero_mul]
  · rw [h'.2 h0, mul_zero]

lemma const_mul (h : PRel s x x') (c : ℝ) : PRel s (c * x) (c * x') :=
  ⟨by rw [h.1]; ring, fun hs => by rw [h.2 hs, mul_zero]⟩

lemma sub (h : PRel s x x') (h' : PRel s y y') : PRel s (x - y) (x' - y') :=
  ⟨by rw [h.1, h'.1]; ring, fun hs => by rw [h.2 hs, h'.2 hs, sub_zero]⟩

lemma sum {ι : Type*} (S : Finset ι) {f f' : ι → ℝ} (h : ∀ i, PRel s (f i) (f' i)) :
    PRel s (∑ i ∈ S, f i) (∑ i ∈ S, f' i) :=
  ⟨by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => (h i).1,
    fun hs => Finset.sum_eq_zero fun i _ => (h i).2 hs⟩

lemma div (h : PRel s x x') (c : ℝ) : PRel s (x / c) (x' / c) :=
  ⟨by rw [h.1]; ring, fun hs => by rw [h.2 hs, zero_div]⟩

/-- A non-even class flips the sign. -/
lemma neg_of_ne_one (h : PRel s x x') (hs : s ≠ 1) : x' = -x := by
  rcases SignType.trichotomy s with rfl | rfl | rfl
  · rw [h.1]
    simp
  · obtain ⟨rfl, rfl⟩ := h.eq_zero
    simp
  · exact absurd rfl hs

/-- Adam's accumulated update keeps the class of the gradient history (it is odd and maps 0 to 0). -/
lemma accUpd (c : AdamMlp.Cfg) {t : ℕ} {g g' : ℕ → ℝ} (h : ∀ r < t, PRel s (g r) (g' r)) :
    PRel s (accUpd c t g) (accUpd c t g') := by
  rcases SignType.trichotomy s with rfl | rfl | rfl
  · have e : AdamNet.accUpd c t g' = -AdamNet.accUpd c t g := by
      rw [accUpd_congr c (g' := fun r => -g r) fun r hr => by rw [(h r hr).1]; simp]
      unfold AdamNet.accUpd
      rw [← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun s _ => AdamMlp.adS_neg c _
    exact ⟨by rw [e]; simp, fun h0 => absurd h0 (by decide)⟩
  · have h0 : ∀ g'' : ℕ → ℝ, (∀ r < t, g'' r = 0) → AdamNet.accUpd c t g'' = 0 := fun g'' hg => by
      rw [accUpd_congr c (g' := fun _ => 0) hg]
      exact Finset.sum_eq_zero fun s _ => AdamMlp.adS_zero_hist c _
    rw [h0 g fun r hr => (h r hr).eq_zero.1, h0 g' fun r hr => (h r hr).eq_zero.2]
    exact zero 0
  · rw [accUpd_congr c (g := g') (g' := g) fun r hr => by rw [(h r hr).1]; simp]
    exact even _

end PRel

lemma GPar.one (g : ℝ → ℝ) : GPar g 1 1 := fun x x' h => by
  rw [h.1, SignType.coe_one, one_mul]
  exact PRel.even _

/-- An odd g keeps every class. -/
lemma GPar.odd {g : ℝ → ℝ} (hg : ∀ x, g (-x) = -g x) (q : SignType) : GPar g q q := fun x x' h => by
  have h0 : g 0 = 0 := by linarith [hg 0, show g (-0) = g 0 by rw [neg_zero]]
  rcases SignType.trichotomy q with rfl | rfl | rfl
  · rw [h.1, SignType.coe_neg_one, neg_one_mul, hg]
    exact ⟨by simp, fun h' => absurd h' (by decide)⟩
  · obtain ⟨rfl, rfl⟩ := h.eq_zero
    rw [h0]
    exact PRel.zero 0
  · rw [h.1, SignType.coe_one, one_mul]
    exact PRel.even _

/-! ### Classes of row expressions -/

variable {Tag Mat Vec : Type}

/-- e has class s when every row of tag b has class ρ b, every vector parameter v class ρv v, and every moment of a
    tag of non-even class is 0. -/
def RE.HasPar (ρ : Tag → SignType) (ρv : Vec → SignType) : RE Tag Vec → SignType → Prop
  | .row a, s => Refines (ρ a) s
  | .vpar v, s => Refines (ρv v) s
  | .cst c, s => c = 0 ∨ s = 1
  | .sum es, s => ∀ i, (es i).HasPar ρ ρv s
  | .scl σ ms e, s => e.HasPar ρ ρv s ∨ ∀ u, (∀ j, ρ (ms j) ≠ 1 → u j = 0) → σ u = 0
  | .lip g e, s => ∃ q, e.HasPar ρ ρv q ∧ GPar g q s
  | .bmul g e e', s => ∃ q q' r, e.HasPar ρ ρv q ∧ e'.HasPar ρ ρv q' ∧ GPar g q r ∧ Refines (r * q') s
  | .vmul v e, s => ∃ q, e.HasPar ρ ρv q ∧ Refines (ρv v * q) s

section Eval

variable {ρ : Tag → SignType} {ρv : Vec → SignType} {P : Tag → Prop} {u u' m : Tag → ℝ} {w w' : Vec → ℝ}

/-- **A row expression of class s has a value of class s**, given the classes of the rows it reads, of the vector
    parameters and the vanishing of the non-even moments. -/
lemma RE.eval_par (hu : ∀ b, P b → PRel (ρ b) (u b) (u' b)) (hm : ∀ b, P b → ρ b ≠ 1 → m b = 0)
    (hw : ∀ v, PRel (ρv v) (w v) (w' v)) :
    ∀ (e : RE Tag Vec) {s : SignType}, e.Reads P → e.HasPar ρ ρv s → PRel s (e.eval u m w) (e.eval u' m w')
  | .row a, _, hr, hs => (hu a hr).mono hs
  | .vpar v, _, _, hs => (hw v).mono hs
  | .cst c, s, _, hs => by
      rcases hs with rfl | rfl
      · exact PRel.zero s
      · exact PRel.even c
  | .sum es, _, hr, hs => PRel.sum _ fun i => RE.eval_par hu hm hw (es i) (hr i) (hs i)
  | .scl σ ms e, s, hr, hs => by
      rcases hs with hs | hs
      · exact (RE.eval_par hu hm hw e hr.2 hs).const_mul _
      · have h0 : σ (fun j => m (ms j)) = 0 := hs _ fun j hj => hm (ms j) (hr.1 j) hj
        simp only [RE.eval, h0, zero_mul]
        exact PRel.zero s
  | .lip g e, _, hr, ⟨q, hq, hg⟩ => hg _ _ (RE.eval_par hu hm hw e hr hq)
  | .bmul g e e', _, hr, ⟨q, q', r, hq, hq', hg, hs⟩ =>
      ((hg _ _ (RE.eval_par hu hm hw e hr.1 hq)).mul (RE.eval_par hu hm hw e' hr.2 hq')).mono hs
  | .vmul v e, _, hr, ⟨q, hq, hs⟩ => ((hw v).mul (RE.eval_par hu hm hw e hr hq)).mono hs

end Eval

variable [Fintype Tag] {net : Net Tag Mat Vec}

namespace Net

section Rows

variable (hwf : net.WF) {ρ : Tag → SignType} {ρv : Vec → SignType} {fb fb' m : Tag → ℝ} {w w' : Vec → ℝ} {r : ℕ}
  (hfb : ∀ b, net.N.rk b < r → PRel (ρ b) (fb b) (fb' b))
  (hrow : ∀ b e, net.N.rk b < r → net.ins b = .row e → e.HasPar ρ ρv (ρ b))
  (hm : ∀ b, net.N.rk b < r → ρ b ≠ 1 → m b = 0) (hw : ∀ v, PRel (ρv v) (w v) (w' v))
include hwf hfb hrow hm hw

/-- The rows below rank r have their classes. -/
lemma rowVal_par : ∀ a, net.N.rk a < r → PRel (ρ a) (net.rowVal fb m w a) (net.rowVal fb' m w' a) := by
  intro a
  induction h : net.N.rk a using Nat.strong_induction_on generalizing a with
  | _ k ih =>
  intro ha
  rw [rowVal, rowVal]
  have hR := hwf a
  split
  · next e he =>
      rw [he] at hR
      refine RE.eval_par (P := fun b => net.N.rk b < net.N.rk a) (fun b hb => ?_)
        (fun b hb => hm b (by omega)) hw e hR (hrow a e (by omega) he)
      simp only [hb, ↓reduceDIte]
      exact ih _ (h ▸ hb) b rfl (by omega)
  · exact PRel.zero _
  · exact hfb a (h ▸ ha)
  · exact hfb a (h ▸ ha)

/-- A row expression reading the ranks below r has its class. -/
lemma ev_par {e : RE Tag Vec} (he : e.Reads fun b => net.N.rk b < r) {s : SignType} (hs : e.HasPar ρ ρv s) :
    PRel s (net.ev fb m w e) (net.ev fb' m w' e) :=
  RE.eval_par (fun b hb => rowVal_par hwf hfb hrow hm hw b hb) hm hw e he hs

end Rows

end Net

end TensorEngine.Programs.AdamNet
