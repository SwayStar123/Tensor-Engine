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

/-! ### The flip of the program arrays -/

/-- The sign of a flip flag. -/
def flipSign (b : Bool) : SignType := if b then -1 else 1

lemma PRel.flipSign (b : Bool) (x : ℝ) : PRel (AdamNet.flipSign b) x (AdamNet.flipSign b * x) :=
  ⟨rfl, fun h => absurd h (by cases b <;> decide)⟩

section Flip

variable {M n : ℕ} (F : Fin M → Bool)

/-- The arrays with the blocks w where F w negated. -/
def flipArr (Ws : Idx M n → ℝ) : Idx M n → ℝ := fun c => if F c.1 then -Ws c else Ws c

lemma flipArr_flipArr (Ws : Idx M n → ℝ) : flipArr F (flipArr F Ws) = Ws := by
  funext c
  unfold flipArr
  split_ifs <;> simp

lemma measurable_flipArr : Measurable (flipArr (n := n) F) := by
  refine measurable_pi_iff.2 fun c => ?_
  unfold flipArr
  split_ifs
  · exact (measurable_pi_apply c).neg
  · exact measurable_pi_apply c

/-- The flip as a measurable equivalence. -/
def flipArrE (M n : ℕ) (F : Fin M → Bool) : (Idx M n → ℝ) ≃ᵐ (Idx M n → ℝ) where
  toFun := flipArr F
  invFun := flipArr F
  left_inv := flipArr_flipArr F
  right_inv := flipArr_flipArr F
  measurable_toFun := measurable_flipArr F
  measurable_invFun := measurable_flipArr F

/-- The iid Gaussian law of the arrays is invariant under the flip. -/
lemma flipArrE_mp : MeasurePreserving (flipArrE M n F) (matsLaw M n) (matsLaw M n) := by
  have hneg : MeasurePreserving (fun x : ℝ => -x) (ProbabilityTheory.gaussianReal 0 1)
      (ProbabilityTheory.gaussianReal 0 1) := by
    refine ⟨measurable_neg, ?_⟩
    rw [ProbabilityTheory.gaussianReal_map_neg]
    simp
  have h := measurePreserving_pi (fun _ : Idx M n => ProbabilityTheory.gaussianReal 0 1)
    (fun _ : Idx M n => ProbabilityTheory.gaussianReal 0 1) (f := fun c (x : ℝ) => if F c.1 then -x else x)
    fun c => by
      by_cases hc : F c.1
      · simpa [hc] using hneg
      · simpa [hc] using MeasurePreserving.id (ProbabilityTheory.gaussianReal 0 1)
  exact h

lemma blk_flipArr (Ws : Idx M n → ℝ) (w : Fin M) (i j : Fin n) :
    blk (flipArr F Ws) w i j = flipSign (F w) * blk Ws w i j := by
  unfold blk flipArr flipSign
  cases F w <;> simp

/-- A limit in probability of variables that are odd under the flip is 0. -/
lemma toConst_odd {X : RV M} {c : ℝ} (hX : ToConst X c) (hodd : ∀ n Ws, X n (flipArr F Ws) = -X n Ws) : c = 0 :=
  AttnNet.cvp_zero_of_odd (μ := fun n => matsLaw M n) (fun ε hε => hX ε hε) (fun n => flipArrE M n F)
    (fun n => flipArrE_mp F) hodd

variable {F} {q : SignType} {Ws : Idx M n → ℝ} {x x' : Fin n → ℝ}

/-- A matrix use of a flipped block on an input of class q has class flipSign · q. -/
lemma PRel.linear (w : Fin M) (hx : ∀ j, PRel q (x j) (x' j)) (k : ℝ) (i : Fin n) :
    PRel (flipSign (F w) * q) (Ops.linear k (blk Ws w) x i) (Ops.linear k (blk (flipArr F Ws) w) x' i) := by
  simp only [Ops.linear_apply, blk_flipArr]
  refine (PRel.sum _ fun j => (PRel.flipSign (F w) (blk Ws w i j)).mul (hx j)).const_mul k |>.mono (Or.inr rfl)
    |> fun h => ?_
  simpa only [mul_comm _ k] using h

lemma PRel.linearT (w : Fin M) (hx : ∀ j, PRel q (x j) (x' j)) (k : ℝ) (i : Fin n) :
    PRel (flipSign (F w) * q) (Ops.linearT k (blk Ws w) x i) (Ops.linearT k (blk (flipArr F Ws) w) x' i) := by
  simp only [Ops.linearT_apply, blk_flipArr]
  have h := (PRel.sum Finset.univ fun j => (PRel.flipSign (F w) (blk Ws w j i)).mul (hx j)).const_mul k
  simpa only [mul_comm _ k, mul_comm (x' _), mul_comm (x _)] using h

end Flip

variable [Fintype Vec] [Fintype Mat]

namespace Net

/-! ### The flipped blocks of a network's arrays -/

section Blocks

variable (net) (T : ℕ) (fm : Mat → Bool) (fv : Vec → Bool)

/-- The flipped blocks: the initial matrices k with fm k and the free inits of the vector parameters v with fv v. -/
def flipBlk (w : Fin (net.nMat T)) : Bool :=
  decide (∃ k, net.matIdx T k = w ∧ fm k = true) || decide (∃ v, net.freshIdx T (net.vslot v) = w ∧ fv v = true)

/-- The flipped arrays. -/
abbrev flipWs {n : ℕ} (Ws : Idx (net.nMat T) n → ℝ) : Idx (net.nMat T) n → ℝ := flipArr (net.flipBlk T fm fv) Ws

variable {net T fm fv}

lemma matIdx_inj {k k' : Mat} (h : net.matIdx T k = net.matIdx T k') : k = k' :=
  (Fintype.equivFin Mat).injective (Fin.ext (congrArg Fin.val h))

lemma freshIdx_vslot {v : Vec} : (net.freshIdx T (net.vslot v) : ℕ) = Fintype.card Mat + net.vslot v := by
  simp only [freshIdx, min_eq_left (vslot_lt_K (net := net) T v).le]

lemma freshIdx_inj {v v' : Vec} (h : net.freshIdx T (net.vslot v) = net.freshIdx T (net.vslot v')) : v = v' := by
  have h1 := congrArg Fin.val h
  rw [freshIdx_vslot, freshIdx_vslot] at h1
  exact (Fintype.equivFin Vec).injective (Fin.ext (by unfold vslot at h1; omega))

lemma matIdx_ne_fresh (k : Mat) (v : Vec) : net.matIdx T k ≠ net.freshIdx T (net.vslot v) := by
  intro h
  have h1 := congrArg Fin.val h
  have := (Fintype.equivFin Mat k).isLt
  rw [freshIdx_vslot] at h1
  simp only [matIdx] at h1
  omega

lemma flipBlk_mat (k : Mat) : net.flipBlk T fm fv (net.matIdx T k) = fm k := by
  unfold flipBlk
  cases hk : fm k
  · simp only [Bool.or_eq_false_iff, decide_eq_false_iff_not, not_exists, not_and]
    exact ⟨fun k' h => by rw [matIdx_inj h, hk]; simp, fun v h => absurd h.symm (matIdx_ne_fresh k v)⟩
  · simp only [Bool.or_eq_true, decide_eq_true_eq]
    exact Or.inl ⟨k, rfl, hk⟩

lemma flipBlk_vec (v : Vec) : net.flipBlk T fm fv (net.freshIdx T (net.vslot v)) = fv v := by
  unfold flipBlk
  cases hv : fv v
  · simp only [Bool.or_eq_false_iff, decide_eq_false_iff_not, not_exists, not_and]
    exact ⟨fun k h => absurd h (matIdx_ne_fresh k v), fun v' h => by rw [freshIdx_inj h, hv]; simp⟩
  · simp only [Bool.or_eq_true, decide_eq_true_eq]
    exact Or.inr ⟨v, rfl, hv⟩

end Blocks

/-! ### The frozen ideal program at a slot -/

section Ideal

variable {T : ℕ} {Of : net.OuterFns} {n : ℕ} (Ws : Idx (net.nMat T) n → ℝ)

/-- G-var k of the frozen ideal program: the op of its matrix on its input. -/
lemma idA_col (hwf : net.WF) {k : ℕ} (hk : k < net.K T) (i : Fin n) :
    net.idA T Of Ws i k = (if net.pTr k then
        Ops.linearT (1 / Real.sqrt n) (blk Ws (net.pMat T k)) (fun j => net.phiR (net.idA T Of Ws j) (net.idZ T Of Ws j) k)
      else Ops.linear (1 / Real.sqrt n) (blk Ws (net.pMat T k)) (fun j => net.phiR (net.idA T Of Ws j) (net.idZ T Of Ws j) k))
      i := by
  show eg (net.idG T Of Ws i) k = _
  simp only [eg, hk, ↓reduceDIte]
  rw [GenX.gvarsT_col (net.pMat T) net.pTr (net.idX T Of) Ws hk i, funext (xin_ideal Ws hwf hk)]

omit [Fintype Mat] in
/-- The ideal event of a use: the outer function of its own factors. -/
lemma idZ_use {a : Tag} {k : Mat} {e : RE Tag Vec} {tr : Bool}
    (h : net.ins a = .fwd k e ∧ tr = false ∨ net.ins a = .bwd k e ∧ tr = true) (t : ℕ) (u m : ℕ → ℝ) :
    net.idealZ Of u m (net.slot a t) = Of a k t (net.ownRow k tr e t u (net.idealZ Of u m)) := by
  rw [idealZ_eq]
  unfold evIdeal
  rcases h with ⟨hi, rfl⟩ | ⟨hi, rfl⟩ <;> simp only [lab_slot, hi]

omit [Fintype Mat] in
/-- The ideal moments are the stored limit moments. -/
lemma momR_idealZ (u m : ℕ → ℝ) (t : ℕ) : net.momR (net.idealZ Of u m) t = net.momR m t := by
  funext b
  unfold momR
  split
  · next e e' h => exact idealZ_mom h t u m
  · rfl

omit [Fintype Mat] in
/-- An own factor of a use: factor p of matrix k at step r < t (left for forward, right for transposed uses). -/
lemma ownRow_apply (k : Mat) (tr : Bool) (e : RE Tag Vec) (t : ℕ) (u z : ℕ → ℝ) (c : Fin (t * net.oP k)) :
    net.ownRow k tr e t u z c = net.reR u z (finProdFinEquiv.symm c).1
      (if tr then (net.mgrad k).r (finProdFinEquiv.symm c).2 else (net.mgrad k).l (finProdFinEquiv.symm c).2) := by
  simp only [ownRow, oRow, Fin.append_left]
  cases tr <;> rfl

/-- Adam maps a zero gradient history to 0: the limit outer function of a use vanishes at zero own factors. -/
lemma Ostar_zero (hwf : net.WF) {a : Tag} {k : Mat} {e : RE Tag Vec} {tr : Bool}
    (h : net.ins a = .fwd k e ∧ tr = false ∨ net.ins a = .bwd k e ∧ tr = true) (t : ℕ) :
    net.Ostar T a k t 0 = 0 := by
  rw [consistent_star T hwf a k e tr h t 0, Form, Outer.outerLim]
  have h0 : ∀ y, net.oQ k t (pad (0 : Fin (t * net.oP k) → ℝ)) y = 0 := fun y => by
    simp [oQ, pad, accUpd, AdamMlp.adS_zero_hist]
  simp only [h0, integral_zero]

end Ideal

lemma step_le {T t : ℕ} {a : Tag} (h : net.slot a t < net.K T) : t ≤ T := by
  have h2 : t * Fintype.card Tag < (T + 1) * Fintype.card Tag := by
    unfold slot K at h
    omega
  exact Nat.lt_succ_iff.1 (lt_of_mul_lt_mul_right h2)

/-! ### Sign classes of the instruction table -/

section Table

variable (net) (T : ℕ) (fm : Mat → Bool) (fv : Vec → Bool) (ρ : ℕ → Tag → SignType) (ρv : ℕ → Vec → SignType)

/-- The own factors of matrix k's uses (left for forward, right for transposed) have class s at every step r < t. -/
def OwnPar (k : Mat) (tr : Bool) (t : ℕ) (s : SignType) : Prop :=
  ∀ r < t, ∀ p, (if tr then (net.mgrad k).r p else (net.mgrad k).l p).HasPar (ρ r) (ρv r) s

/-- A use of matrix k on e at step t has class s: its input has a class q with flipSign(fm k) q refining to s, and its
    event is zero (zero own factors) or even (even own factors, s = 1). -/
def UsePar (k : Mat) (tr : Bool) (e : RE Tag Vec) (t : ℕ) (s : SignType) : Prop :=
  ∃ q, e.HasPar (ρ t) (ρv t) q ∧ Refines (flipSign (fm k) * q) s ∧
    (net.OwnPar ρ ρv k tr t 0 ∨ net.OwnPar ρ ρv k tr t 1 ∧ s = 1)

/-- Instruction a at step t has class ρ t a: a row by its expression, a moment by its factors (or it is a moment
    of class 0 with limit 0, a known fact). -/
def InsPar (t : ℕ) (a : Tag) : Prop :=
  match net.ins a with
  | .fwd k e => net.UsePar fm ρ ρv k false e t (ρ t a)
  | .bwd k e => net.UsePar fm ρ ρv k true e t (ρ t a)
  | .row e => e.HasPar (ρ t) (ρv t) (ρ t a)
  | .mom e e' => (∃ q q', e.HasPar (ρ t) (ρv t) q ∧ e'.HasPar (ρ t) (ρv t) q' ∧ Refines (q * q') (ρ t a)) ∨
      ρ t a = 0 ∧ net.mStar T (net.Ostar T) (net.slot a t) = 0

/-- The class of a vector parameter's init: its flip sign (free init), even or zero (constant init). -/
def initSign (v : Vec) : SignType :=
  match net.vinit v with
  | none => flipSign (fv v)
  | some c => if c = 0 then 0 else 1

/-- Vector parameter v at step t has class ρv t v: its init and every gradient term of the earlier steps do. -/
def VecPar (t : ℕ) (v : Vec) : Prop :=
  Refines (net.initSign fv v) (ρv t v) ∧ ∀ r < t, ∀ p, ∃ q q', ((net.vgrad v).l p).HasPar (ρ r) (ρv r) q ∧
    ((net.vgrad v).r p).HasPar (ρ r) (ρv r) q' ∧ Refines (q * q') (ρv t v)

/-- **A sign-flip symmetry of the frozen program below slot J**: the flags fm (matrices), fv (free vector inits) and
    the classes ρ (instructions), ρv (vector parameters) by step, respected by every instruction below J. -/
structure Parity (J : ℕ) : Prop where
  le_K : J ≤ net.K T
  ins : ∀ a t, net.slot a t < J → net.InsPar T fm ρ ρv t a
  vec : ∀ a t v, net.slot a t < J → net.VecPar fv ρ ρv t v

/-- The claim at instruction b and step t: its use output on the frozen rows has class ρ t b under the flip, and if
    ρ t b ≠ 1 its limit moment is 0. -/
def Claim (t : ℕ) (b : Tag) : Prop :=
  (∀ n (Ws : Idx (net.nMat T) n → ℝ) i, PRel (ρ t b)
    (net.fbR (net.idA T (net.Ostar T) Ws i) (net.idZ T (net.Ostar T) Ws i) t b)
    (net.fbR (net.idA T (net.Ostar T) (net.flipWs T fm fv Ws) i) (net.idZ T (net.Ostar T) (net.flipWs T fm fv Ws) i)
      t b)) ∧
  (ρ t b ≠ 1 → net.momR (net.mStar T (net.Ostar T)) t b = 0)

/-- The claim at vector parameter v and step t: it has class ρv t v on the frozen rows. -/
def VClaim (t : ℕ) (v : Vec) : Prop :=
  ∀ n (Ws : Idx (net.nMat T) n → ℝ) i, PRel (ρv t v)
    (net.vparR (net.idA T (net.Ostar T) Ws i) (net.idZ T (net.Ostar T) Ws i) v t)
    (net.vparR (net.idA T (net.Ostar T) (net.flipWs T fm fv Ws) i) (net.idZ T (net.Ostar T) (net.flipWs T fm fv Ws) i)
      v t)

end Table

end Net

end TensorEngine.Programs.AdamNet
