import TensorEngine.Proofs.TP4bLimits.Mu.EpsilonZero
import TensorEngine.Proofs.Programs.General.X.LawG
import TensorEngine.Proofs.Programs.Measurable.GSRegress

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

/-- Replace a line while preserving the earlier instruction data. -/
private def pushTrace {N k r : ℕ} (P : OuterTrace N) (m : Fin N) (t : Bool) (s : ℝ)
    (f : (Fin (k+k) → ℝ) → (Fin r → Fin (k+k) → ℝ) → ℝ) : OuterTrace N where
  mat b := if b = k then m else P.mat b
  tr b := if b = k then t else P.tr b
  scale b := if b = k then s else P.scale b
  order b := if b = k then r else P.order b
  kernel b :=
    if hb : b = k then by
      subst b
      simpa only [↓reduceIte] using f
    else by
      simpa only [if_neg hb] using P.kernel b

/-- The replaced line has the new order. -/
private theorem pushTrace_order_self {N k r : ℕ} (P : OuterTrace N) (m : Fin N) (t : Bool) (s : ℝ)
    (f : (Fin (k+k) → ℝ) → (Fin r → Fin (k+k) → ℝ) → ℝ) : (pushTrace P m t s f).order k = r :=
  if_pos rfl

/-- The replaced line carries the new kernel, up to the order cast. -/
private theorem pushTrace_kernel_self {N k r : ℕ} (P : OuterTrace N) (m : Fin N) (t : Bool) (s : ℝ)
    (f : (Fin (k+k) → ℝ) → (Fin r → Fin (k+k) → ℝ) → ℝ) : (pushTrace P m t s f).kernel k ≍ f := by
  simp only [pushTrace]
  exact cast_heq _ _

/-- Other lines keep their order. -/
private theorem pushTrace_order_ne {N k r b : ℕ} (P : OuterTrace N) (m : Fin N) (t : Bool) (s : ℝ)
    (f : (Fin (k+k) → ℝ) → (Fin r → Fin (k+k) → ℝ) → ℝ) (hb : b ≠ k) :
    (pushTrace P m t s f).order b = P.order b :=
  if_neg hb

/-- Other lines keep their kernel, up to the order cast. -/
private theorem pushTrace_kernel_ne {N k r b : ℕ} (P : OuterTrace N) (m : Fin N) (t : Bool) (s : ℝ)
    (f : (Fin (k+k) → ℝ) → (Fin r → Fin (k+k) → ℝ) → ℝ) (hb : b ≠ k) :
    (pushTrace P m t s f).kernel b ≍ P.kernel b := by
  simp only [pushTrace, dif_neg hb]
  exact cast_heq _ _

/-- A register average depends on its kernel only up to a cast of the order. -/
private theorem avg_kernel_heq {n b o o' : ℕ} (ho : o = o')
    {K : (Fin (b+b) → ℝ) → (Fin o → Fin (b+b) → ℝ) → ℝ}
    {K' : (Fin (b+b) → ℝ) → (Fin o' → Fin (b+b) → ℝ) → ℝ} (hK : K ≍ K')
    (R : Fin n → Fin (b+b) → ℝ) (i : Fin n) :
    (∑ β : Fin o → Fin n, K (R i) (fun l => R (β l))) / (n : ℝ) ^ o =
      (∑ β : Fin o' → Fin n, K' (R i) (fun l => R (β l))) / (n : ℝ) ^ o' := by
  subst ho
  cases hK
  rfl

/-- Kernel measurability is invariant under a cast of the order. -/
private theorem measurable_kernel_heq {b o o' : ℕ} (ho : o = o')
    {K : (Fin (b+b) → ℝ) → (Fin o → Fin (b+b) → ℝ) → ℝ}
    {K' : (Fin (b+b) → ℝ) → (Fin o' → Fin (b+b) → ℝ) → ℝ} (hK : K ≍ K') :
    Measurable (fun p : (Fin (b+b) → ℝ) × (Fin o → Fin (b+b) → ℝ) => K p.1 p.2) ↔
      Measurable (fun p : (Fin (b+b) → ℝ) × (Fin o' → Fin (b+b) → ℝ) => K' p.1 p.2) := by
  subst ho
  cases hK
  rfl

/-- Changing an instruction preserves the registers computed before it. -/
private theorem reg_before_push {N k r n a : ℕ} (P : OuterTrace N) (m : Fin N) (t : Bool) (s : ℝ)
    (f : (Fin (k+k) → ℝ) → (Fin r → Fin (k+k) → ℝ) → ℝ)
    (G : Fin n → Fin a → ℝ) :
    ∀ b < k, b ≤ a →
      Outer.reg (pushTrace P m t s f).order (pushTrace P m t s f).kernel G b =
        Outer.reg P.order P.kernel G b := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
    intro hb ha
    have hrow (i : Fin n) :
        Outer.row (pushTrace P m t s f).order (pushTrace P m t s f).kernel G b ha i =
          Outer.row P.order P.kernel G b ha i := by
      unfold Outer.row
      congr 1
      funext j
      rw [ih j j.isLt (j.isLt.trans hb) (j.isLt.le.trans ha)]
    funext i
    rw [Outer.reg_of_le _ _ G ha, Outer.reg_of_le _ _ G ha]
    simp only [hrow]
    exact avg_kernel_heq (pushTrace_order_ne P m t s f (Nat.ne_of_lt hb))
      (pushTrace_kernel_ne P m t s f (Nat.ne_of_lt hb)) _ i

/-- Changing a line preserves the executed G-vars of its prefix. -/
private theorem gvars_before_push {N k r n : ℕ} (P : OuterTrace N) (m : Fin N) (t : Bool) (s : ℝ)
    (f : (Fin (k+k) → ℝ) → (Fin r → Fin (k+k) → ℝ) → ℝ) (W : Idx N n → ℝ) :
    ∀ a ≤ k, GenX.gvarsT (pushTrace P m t s f).mat (pushTrace P m t s f).tr
      (Outer.xO (pushTrace P m t s f).order (pushTrace P m t s f).kernel (pushTrace P m t s f).scale)
      n a W = GenX.gvarsT P.mat P.tr (Outer.xO P.order P.kernel P.scale) n a W := by
  intro a
  induction a with
  | zero => exact fun _ => rfl
  | succ a ih =>
    intro ha
    have hlt : a < k := ha
    simp only [GenX.gvarsT, ih hlt.le]
    rw [Outer.xin_xO _ _ (a := a) le_rfl, Outer.xin_xO _ _ (a := a) le_rfl,
      reg_before_push P m t s f _ a hlt le_rfl]
    simp only [pushTrace, if_neg (Nat.ne_of_lt hlt)]

/-- Reindex the requested observations of a trace. -/
private def raw_select {d e : ℕ} {es : Fin d → Row M V 0} (C : RawEncoding es)
    (fs : Fin e → Row M V 0) (sel : Fin e → Fin d) (he : ∀ j, es (sel j) = fs j) : RawEncoding fs where
  toOuterTrace := C.toOuterTrace
  length := C.length
  slot j := C.slot (sel j)
  exactRows W x hx i j := by rw [C.exactRows W x hx i (sel j), he j]

/-- Appending one instruction preserves all observations of the compiled prefix. -/
private theorem raw_snoc {d r : ℕ} {es : Fin d → Row M V 0} (C : RawEncoding es) (e : Row M V 0)
    (m : Fin ((M+1)+V)) (t : Bool) (s : ℝ) (readG : Bool)
    (f : (Fin (r+1) → Fin d → ℝ) → ℝ)
    (hm : e.kernels (fun g => Measurable g) → Measurable f)
    (he : ∀ {n} (W : Idx ((M+1)+V) n → ℝ) (x : PrimitiveDraw M V n), Completes W x → ∀ i,
      let h := (Row.outer f es).eval (initial Fin.elim0 x)
      (if readG then (if t then Ops.linearT (1 / Real.sqrt n) (blk W m) (fun j => s * h j)
        else Ops.linear (1 / Real.sqrt n) (blk W m) (fun j => s * h j)) i else h i) =
          e.eval (initial Fin.elim0 x) i) :
    ∃ A : RawEncoding (Fin.snoc (α := fun _ => Row M V 0) es e),
      Outer.KernMeas C.order C.kernel → e.kernels (fun g => Measurable g) →
        Outer.KernMeas A.order A.kernel := by
  let k := C.length
  let ker (a : Fin (k+k) → ℝ) (b : Fin r → Fin (k+k) → ℝ) :=
    f (Fin.cases (fun j => a (C.slot j)) (fun l j => b l (C.slot j)))
  let P := pushTrace C.toOuterTrace m t s ker
  let lift : Fin (k+k) → Fin ((k+1)+(k+1)) :=
    Fin.addCases (fun j => Fin.castAdd (k+1) j.castSucc) (fun j => Fin.natAdd (k+1) j.castSucc)
  let out : Fin ((k+1)+(k+1)) :=
    if readG then Fin.castAdd (k+1) (Fin.last k) else Fin.natAdd (k+1) (Fin.last k)
  refine ⟨{ toOuterTrace := P
            length := k+1
            slot := Fin.snoc (α := fun _ => Fin ((k+1)+(k+1))) (fun j => lift (C.slot j)) out
            exactRows := ?_ }, ?_⟩
  · intro n W x hx i j
    let G := GenX.gvarsT P.mat P.tr (Outer.xO P.order P.kernel P.scale) n k W
    let R := Outer.row P.order P.kernel G k le_rfl
    let h := Outer.reg P.order P.kernel G k
    let v := if t then Ops.linearT (1 / Real.sqrt n) (blk W m) (fun j => s * h j)
      else Ops.linear (1 / Real.sqrt n) (blk W m) (fun j => s * h j)
    have hG : G = GenX.gvarsT C.mat C.tr (Outer.xO C.order C.kernel C.scale) n k W :=
      gvars_before_push C.toOuterTrace m t s ker W k le_rfl
    have hR (i' : Fin n) : R i' = Outer.exRows C.mat C.tr C.scale C.order C.kernel k n W i' := by
      change Outer.row P.order P.kernel G k le_rfl i' = _
      rw [hG]
      unfold Outer.exRows Outer.exG Outer.row
      congr 1
      funext l
      rw [reg_before_push C.toOuterTrace m t s ker _ l l.isLt l.isLt.le]
    have hregister : h = (Row.outer f es).eval (initial Fin.elim0 x) := by
      funext i'
      change Outer.reg P.order P.kernel G k i' = _
      rw [Outer.reg_of_le _ _ G le_rfl, Row.eval]
      change (∑ b : Fin (P.order k) → Fin n, P.kernel k (R i') (fun l => R (b l))) /
        (n : ℝ) ^ P.order k = _
      refine (avg_kernel_heq (pushTrace_order_self C.toOuterTrace m t s ker)
        (pushTrace_kernel_self C.toOuterTrace m t s ker) R i').trans ?_
      apply congrArg (fun v : ℝ => v / (n : ℝ)^r)
      refine Finset.sum_congr rfl fun b _ => ?_
      unfold ker
      apply congrArg f
      funext a j
      refine Fin.cases ?_ (fun l => ?_) a
      · simp only [Fin.cases_zero, hR]
        exact C.exactRows W x hx i' j
      · simp only [Fin.cases_succ, hR]
        exact C.exactRows W x hx (b l) j
    have hnext : GenX.gvarsT P.mat P.tr (Outer.xO P.order P.kernel P.scale) n (k+1) W =
        fun j => Fin.snoc (α := fun _ => ℝ) (G j) (v j) := by
      simp only [GenX.gvarsT]
      rw [Outer.xin_xO _ _ (a := k) le_rfl]
      have hmat : P.mat k = m := if_pos rfl
      have htr : P.tr k = t := if_pos rfl
      have hsc : P.scale k = s := if_pos rfl
      rw [hmat, htr, hsc]
    have hrow :
        Outer.exRows P.mat P.tr P.scale P.order P.kernel (k+1) n W i =
          Outer.row P.order P.kernel (fun j => Fin.snoc (α := fun _ => ℝ) (G j) (v j)) (k+1) le_rfl i := by
      unfold Outer.exRows Outer.exG
      rw [hnext]
    have hold (l : Fin (k+k)) :
        Outer.row P.order P.kernel (fun j => Fin.snoc (α := fun _ => ℝ) (G j) (v j)) (k+1) le_rfl i
          (lift l) = R i l := by
      refine Fin.addCases (fun a => ?_) (fun a => ?_) l
      · simp only [lift, Fin.addCases_left, Outer.row, Fin.append_left, Fin.snoc_castSucc, R]
        exact Fin.snoc_castSucc (α := fun _ => ℝ) (p := G i) (x := v i) (i := Fin.castLE (le_refl k) a)
      · simpa only [lift, Fin.addCases_right, Outer.row, Fin.append_right, R, Fin.coe_castSucc] using
          congrFun (Outer.reg_snoc (r := P.order) (ψ := P.kernel) G v a a.isLt.le) i
    refine Fin.lastCases ?_ (fun l => ?_) j
    · rw [Fin.snoc_last, hrow]
      have hg := he W x hx i
      cases readG <;>
        simpa only [out, Bool.false_eq_true, if_false, if_true, Outer.row,
          Fin.append_left, Fin.append_right, Fin.snoc_last,
          Fin.val_last, Fin.castLE_refl, Outer.reg_snoc (r := P.order) (ψ := P.kernel) G _ k le_rfl, hregister, v, h] using hg
    · rw [Fin.snoc_castSucc, Fin.snoc_castSucc, hrow, hold, hR]
      exact C.exactRows W x hx i l
  · intro hC hf b
    by_cases hb : b = k
    · subst b
      refine (measurable_kernel_heq (pushTrace_order_self C.toOuterTrace m t s ker)
        (pushTrace_kernel_self C.toOuterTrace m t s ker)).2 ?_
      refine (hm hf).comp (measurable_pi_iff.2 fun a => measurable_pi_iff.2 fun j => ?_)
      rcases Fin.eq_zero_or_eq_succ a with rfl | ⟨l, rfl⟩
      · simpa only [Fin.cases_zero, Function.comp_def] using (measurable_pi_apply (C.slot j)).comp measurable_fst
      · simpa only [Fin.cases_succ, Function.comp_def] using
          (measurable_pi_apply (C.slot j)).comp ((measurable_pi_apply l).comp measurable_snd)
    · exact (measurable_kernel_heq (pushTrace_order_ne C.toOuterTrace m t s ker hb)
        (pushTrace_kernel_ne C.toOuterTrace m t s ker hb)).2 (hC b)


/-- Compile a finite family in order, retaining the original observations. -/
private theorem raw_family {d k : ℕ} {es : Fin d → Row M V 0} (fs : Fin k → Row M V 0)
    (build : ∀ j {a : ℕ} {prev : Fin a → Row M V 0} (A : RawEncoding prev),
      ∃ B : RawEncoding (Fin.snoc (α := fun _ => Row M V 0) prev (fs j)),
        Outer.KernMeas A.order A.kernel → (fs j).kernels (fun g => Measurable g) →
          Outer.KernMeas B.order B.kernel)
    (C : RawEncoding es) :
    ∃ A : RawEncoding (Fin.append es fs),
      Outer.KernMeas C.order C.kernel → (∀ j, (fs j).kernels (fun g => Measurable g)) →
        Outer.KernMeas A.order A.kernel := by
  induction k with
  | zero =>
    refine ⟨raw_select C _ (Fin.addCases id Fin.elim0) ?_, fun h _ => h⟩
    intro j
    refine Fin.addCases (fun l => ?_) (fun i => Fin.elim0 i) j
    simp only [Fin.addCases_left, Fin.append_left, id_eq]
  | succ k ih =>
    obtain ⟨A, hA⟩ := ih (fun j => fs j.castSucc) (fun j => build j.castSucc)
    obtain ⟨B, hB⟩ := build (Fin.last k) A
    have hshape : Fin.snoc (α := fun _ => Row M V 0) (Fin.append es (fun j => fs j.castSucc))
        (fs (Fin.last k)) = Fin.append es fs := by
      funext j
      refine Fin.lastCases ?_ (fun j => ?_) j
      · have hl : Fin.last (d+k) = Fin.natAdd d (Fin.last k) := rfl
        rw [Fin.snoc_last, hl, Fin.append_right]
      · rw [Fin.snoc_castSucc]
        refine Fin.addCases (fun l => ?_) (fun l => ?_) j
        · have hl : (Fin.castAdd k l).castSucc = Fin.castAdd (k+1) l := rfl
          rw [Fin.append_left, hl, Fin.append_left]
        · have hl : (Fin.natAdd d l).castSucc = Fin.natAdd d l.castSucc := rfl
          rw [Fin.append_right, hl, Fin.append_right]
    refine ⟨raw_select B _ id (congrFun hshape), fun hC hf => ?_⟩
    exact hB (hA hC (fun j => hf j.castSucc)) (hf (Fin.last k))

/-- Drop the auxiliary argument slots from the selected observations. -/
private def raw_drop {d k : ℕ} {es : Fin d → Row M V 0} {fs : Fin k → Row M V 0} {e : Row M V 0}
    (C : RawEncoding (Fin.snoc (α := fun _ => Row M V 0) (Fin.append es fs) e)) :
    RawEncoding (Fin.snoc (α := fun _ => Row M V 0) es e) :=
  raw_select C _ (Fin.lastCases (Fin.last (d+k)) (fun j => (Fin.castAdd k j).castSucc)) (by
    intro j
    refine Fin.lastCases ?_ (fun l => ?_) j
    · simp only [Fin.lastCases_last, Fin.snoc_last]
    · simp only [Fin.lastCases_castSucc, Fin.snoc_castSucc, Fin.append_left])

/-- Compile a row into a trace that can be extended by more observations. -/
private theorem raw_row (e : Row M V 0) :
    ∀ {d : ℕ} {es : Fin d → Row M V 0} (C : RawEncoding es),
    ∃ A : RawEncoding (Fin.snoc (α := fun _ => Row M V 0) es e),
      Outer.KernMeas C.order C.kernel → e.kernels (fun g => Measurable g) →
        Outer.KernMeas A.order A.kernel := by
  induction e with
  | vector v =>
    intro d es C
    refine raw_snoc C (.vector v) (Fin.natAdd (M+1) v) false 1 true
      (r := 0) (fun _ => 1) (fun _ => measurable_const) ?_
    intro n W x hx i
    have hone (j : Fin n) : (Row.outer (r := 0) (fun _ => (1 : ℝ)) es).eval (initial Fin.elim0 x) j = 1 := by
      rw [Row.eval, Fintype.sum_unique, pow_zero, div_one]
    simp only [Bool.false_eq_true, if_false, if_true, hone, one_mul]
    simpa only [Row.eval, initial, IV.xiOf] using
      congrFun (congrFun hx.vectors i) v
  | scalar j => exact Fin.elim0 j
  | mul m t e ih =>
    intro d es C
    obtain ⟨A, hA⟩ := raw_family (fun _ : Fin 1 => e) (fun _ => ih) C
    let arg := Fin.natAdd d (0 : Fin 1)
    let f (z : Fin (0+1) → Fin (d+1) → ℝ) := z 0 arg
    have hf : Measurable f := (measurable_pi_apply arg).comp (measurable_pi_apply 0)
    have he : ∀ {n} (W : Idx ((M+1)+V) n → ℝ) (x : PrimitiveDraw M V n), Completes W x → ∀ i,
        let h := (Row.outer f (Fin.append es (fun _ : Fin 1 => e))).eval (initial Fin.elim0 x)
        (if true then (if t then Ops.linearT (1 / Real.sqrt n) (blk W (Fin.castAdd V m.castSucc)) (fun j => 1 * h j)
          else Ops.linear (1 / Real.sqrt n) (blk W (Fin.castAdd V m.castSucc)) (fun j => 1 * h j)) i else h i) =
            (Row.mul m t e).eval (initial Fin.elim0 x) i := by
      intro n W x hx i
      let w := initial Fin.elim0 x
      have hreg (j : Fin n) : (Row.outer f (Fin.append es (fun _ : Fin 1 => e))).eval w j = e.eval w j := by
        simp only [Row.eval, Fintype.sum_unique, pow_zero, div_one]
        simp only [f, arg, Fin.cases_zero, Fin.append_right]
      have hw (a b : Fin n) : blk W (Fin.castAdd V m.castSucc) a b = x.2 (m, a, b) :=
        hx.matrices (m, a, b)
      change (if t then Ops.linearT (1 / Real.sqrt n) (blk W (Fin.castAdd V m.castSucc))
          (fun j => 1 * (Row.outer f (Fin.append es (fun _ : Fin 1 => e))).eval w j)
        else Ops.linear (1 / Real.sqrt n) (blk W (Fin.castAdd V m.castSucc))
          (fun j => 1 * (Row.outer f (Fin.append es (fun _ : Fin 1 => e))).eval w j)) i =
        (Row.mul m t e).eval w i
      cases t <;> simp only [Bool.false_eq_true, if_false, if_true, hreg, one_mul] <;>
        simp only [Row.eval, Bool.false_eq_true, if_false, if_true,
          Ops.linear_apply, Ops.linearT_apply, w, initial, hw, mul_one] <;>
        rw [Finset.sum_mul] <;>
        exact Finset.sum_congr rfl (fun _ _ => by ring)
    obtain ⟨B, hB⟩ := raw_snoc A (.mul m t e) (Fin.castAdd V m.castSucc) t 1 true f (fun _ => hf) he
    exact ⟨raw_drop B, fun hC h => hB (hA hC (fun _ => h)) h⟩
  | @outer r k f es ih =>
    intro d prev C
    obtain ⟨A, hA⟩ := raw_family es ih C
    let g (z : Fin (r+1) → Fin (d+k) → ℝ) := f (fun a j => z a (Fin.natAdd d j))
    have hg : (Row.outer f es).kernels (fun h => Measurable h) → Measurable g := by
      intro hm
      exact hm.1.comp (measurable_pi_iff.2 fun a => measurable_pi_iff.2 fun j =>
        (measurable_pi_apply (Fin.natAdd d j)).comp (measurable_pi_apply a))
    obtain ⟨B, hB⟩ := raw_snoc A (.outer f es) (Fin.castAdd V (Fin.last M)) false 0 false g hg (by
      intro n W x hx i
      simp only [Bool.false_eq_true, if_false, Row.eval, g, Fin.append_right])
    exact ⟨raw_drop B, fun hC h => hB (hA hC h.2) h⟩


/-- Flattening finitely many Borel row expressions requires no regularity certificate. -/
theorem raw_encoding (es : Fin D → Row M V 0) :
    ∃ C : RawEncoding es, (∀ j, (es j).kernels (fun f => Measurable f)) →
      Outer.KernMeas C.order C.kernel := by
  let empty : RawEncoding (Fin.elim0 : Fin 0 → Row M V 0) :=
    { mat := fun _ => Fin.castAdd V (Fin.last M)
      tr := fun _ => false
      scale := fun _ => 0
      order := fun _ => 0
      kernel := fun _ _ _ => 0
      length := 0
      slot := Fin.elim0
      exactRows := fun _ _ _ _ j => Fin.elim0 j }
  obtain ⟨C, hC⟩ := raw_family es (fun j => raw_row (es j)) empty
  refine ⟨raw_select C es (Fin.natAdd 0) (fun j => Fin.append_right _ _ j), fun h => ?_⟩
  exact hC (fun _ => measurable_const) h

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

/-- A replay entry is determined by the prefix before that instruction. -/
private theorem replay_used (P : OuterTrace N) (δ : ℝ) (keep : Fin K → Bool) :
    ∀ {k} (hk : k ≤ K) (j : Fin k),
    P.replay δ keep k hk j =
      P.replayStep δ keep (j.isLt.trans_le hk) (P.replay δ keep j.val (j.isLt.le.trans hk)) := by
  intro k
  induction k with
  | zero => exact fun _ j => Fin.elim0 j
  | succ k ih =>
    intro hk j
    refine Fin.lastCases ?_ (fun s => ?_) j
    · rw [replay, Fin.snoc_last]
      rfl
    · rw [replay, Fin.snoc_castSucc]
      exact ih (Nat.le_trans (Nat.le_succ k) hk) s


/-- Point expressions have a single empty inner tuple. -/
private theorem eval_point {n k : ℕ} (w : Weights 0 K 0 n) (f : (Fin k → ℝ) → ℝ)
    (es : Fin k → Row 0 K 0) (i : Fin n) :
    (Row.point f es).eval w i = f (fun j => (es j).eval w i) := by
  simp only [Row.point, Row.eval, Fin.cases_zero, Fintype.sum_unique, pow_zero, div_one]

/-- The broadcast product computes the empirical inner product at every row. -/
private theorem eval_inner {n : ℕ} (w : Weights 0 K 0 n) (a b : Row 0 K 0) (i : Fin n) :
    (inner a b).eval w i = ip (a.eval w) (b.eval w) := by
  unfold inner Row.avg
  rw [Row.eval, pow_one, ip]
  apply congrArg (fun v : ℝ => v / n)
  refine Fintype.sum_equiv (Equiv.funUnique (Fin 1) (Fin n)) _ _ fun β => ?_
  change (a.times b).eval w (β 0) = _
  rw [Row.times, eval_point] <;> rfl


/-- The sum node adds the evaluations of its children. -/
private theorem eval_sum {n k : ℕ} (w : Weights 0 K 0 n) (es : Fin k → Row 0 K 0) (i : Fin n) :
    (Row.sum es).eval w i = ∑ j, (es j).eval w i :=
  eval_point w _ es i

/-- The product node multiplies the evaluations of its children. -/
private theorem eval_times {n : ℕ} (w : Weights 0 K 0 n) (a b : Row 0 K 0) (i : Fin n) :
    (a.times b).eval w i = a.eval w i * b.eval w i := by
  rw [Row.times, eval_point] <;> rfl

/-- The affine node combines the evaluations of its children. -/
private theorem eval_plusScaled {n : ℕ} (w : Weights 0 K 0 n) (a b : Row 0 K 0) (η : ℝ) (i : Fin n) :
    (a.plusScaled η b).eval w i = a.eval w i + η * b.eval w i := by
  rw [Row.plusScaled, eval_point] <;> rfl

/-- Constant expressions ignore the width array. -/
private theorem eval_const {n : ℕ} (w : Weights 0 K 0 n) (a : ℝ) (i : Fin n) :
    (Row.const a).eval w i = a := eval_point w _ _ i

/-- Scaling both directions converts a Euclidean projection term to an empirical one. -/
private theorem dot_scaled_dirs {n : ℕ} (v d q : Fin n → ℝ) :
    dot v ((Real.sqrt n)⁻¹ • d) • ((Real.sqrt n)⁻¹ • q) = ip v d • q := by
  rw [GenX.dot_comm v, GenX.dot_smul_left, GenX.dot_comm d v, smul_smul]
  have hs : (Real.sqrt (n : ℝ))⁻¹ * (Real.sqrt (n : ℝ))⁻¹ = (n : ℝ)⁻¹ := by
    rw [← mul_inv, Real.mul_self_sqrt (Nat.cast_nonneg n)]
  rw [ip, dot, div_eq_mul_inv]
  congr 1
  calc (Real.sqrt (n : ℝ))⁻¹ * (∑ i, v i * d i) * (Real.sqrt (n : ℝ))⁻¹
      = (∑ i, v i * d i) * ((Real.sqrt (n : ℝ))⁻¹ * (Real.sqrt (n : ℝ))⁻¹) := by ring
    _ = _ := by rw [hs]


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
  by_cases hn : n = 0
  · subst n
    exact fun i => Fin.elim0 i
  let i₀ : Fin n := ⟨0, Nat.pos_of_ne_zero hn⟩
  let w : Weights 0 K 0 n := initial Fin.elim0 (x, fun e => Fin.elim0 e.1)
  let c := cls P.mat P.tr
  let X : GenX.InMap := Outer.xO P.order P.kernel P.scale
  let E (k : ℕ) (hk : k ≤ K) := fun (i : Fin n) (j : Fin k) => x i (Fin.castLE hk j)
  let A (k : ℕ) (hk : k ≤ K) := GenX.ansS P.mat P.tr X k (E k hk)
  let G (k : ℕ) (hk : k ≤ K) := GenX.Fprog P.mat P.tr X k (A k hk)
  have hm : ∀ k (hk : k ≤ K) (j : Fin k),
      let s := P.replay δ keep k hk j
      s.reg.eval w = Outer.reg P.order P.kernel (G k hk) j ∧
      s.result.eval w = (fun i => G k hk i j) ∧
      s.direction.eval w = gsDir c (GenX.xin X (G k hk)) j ∧
      s.answer.eval w = GenX.colOf (A k hk) j ∧
      s.column.eval w = GenX.gam P.mat P.tr X (G k hk) (GenX.colOf (A k hk)) j := by
    intro k
    induction k with
    | zero => exact fun _ j => Fin.elim0 j
    | succ k ih =>
      intro hk j
      let hk' : k ≤ K := Nat.le_trans (Nat.le_succ k) hk
      let hs := P.replay δ keep k hk'
      let b : Fin K := ⟨k, hk⟩
      let s := P.replayStep δ keep hk hs
      let g := G k hk'
      let a := A k hk'
      let u := GenX.xin X g
      let d := gsDir c u
      let e : Fin n → ℝ := fun i => x i b
      let aNew := GenX.ansStepS P.mat P.tr X g e
      let all := GenX.colOf (A (k+1) hk)
      let z := GenX.newCoord P.mat P.tr X g all
      have hprev (l : Fin k) := ih hk' l
      have hA : A (k+1) hk = fun i => Fin.snoc (α := fun _ => ℝ) (a i) (aNew i) := by
        have he : (fun i => Fin.init (E (k+1) hk i)) = E k hk' := rfl
        change GenX.ansS P.mat P.tr X (k+1) (E (k+1) hk) = _
        rw [GenX.ansS]
        beta_reduce
        rw [he]
        rfl
      have hG : G (k+1) hk = fun i => Fin.snoc (α := fun _ => ℝ) (g i) (z i) := by
        change GenX.Fprog P.mat P.tr X (k+1) (A (k+1) hk) = _
        rw [GenX.Fprog]
        beta_reduce
        have ha : (fun i => Fin.init (A (k+1) hk i)) = a := by
          funext i
          rw [hA, Fin.init_snoc]
        rw [ha]
      have hOld (l : ℕ) (hl : l < k) : all l = GenX.colOf a l := by
        funext i
        change GenX.colOf (A (k+1) hk) l i = _
        rw [GenX.colOf, dif_pos (hl.trans (Nat.lt_succ_self k)), hA]
        change Fin.snoc (α := fun _ => ℝ) (a i) (aNew i) (Fin.castSucc ⟨l, hl⟩) =
          GenX.colOf a l i
        rw [Fin.snoc_castSucc, GenX.colOf, dif_pos hl]
      have hLast : all k = aNew := by
        funext i
        change GenX.colOf (A (k+1) hk) k i = _
        rw [GenX.colOf, dif_pos (Nat.lt_succ_self k), hA] <;> exact Fin.snoc_last _ _
      have hdir (l : ℕ) (hl : l ≤ k) : gsDir c (GenX.xin X (G (k+1) hk)) l = d l := by
        rw [hG]
        exact (gs_congr c _ l (fun t ht => GenX.xin_snoc X g z (ht.trans hl))).1
      have hqd (l : ℕ) (hl : l ≤ k) : GenX.qd c X (G (k+1) hk) l = GenX.qd c X g l := by
        rw [hG]
        exact GenX.qd_snoc c X g z hl
      have hgam (l : ℕ) (hl : l ≤ k) :
          GenX.gam P.mat P.tr X (G (k+1) hk) all l = GenX.gam P.mat P.tr X g all l := by
        simp only [GenX.gam, hqd l hl]
        congr 1
        refine Finset.sum_congr rfl fun t _ => ?_
        simp only [c] at hqd ⊢
        rw [hqd t (t.isLt.le.trans hl), hqd l hl]
      have hgamOld (l : ℕ) (hl : l < k) :
          GenX.gam P.mat P.tr X g all l = GenX.gam P.mat P.tr X g (GenX.colOf a) l := by
        simp only [GenX.gam, hOld l hl]
        congr 1
        exact Finset.sum_congr rfl fun t _ => by rw [hOld t (t.isLt.trans hl)]
      have hrow (i : Fin n) :
          (fun l => ((Fin.append (fun j => (hs j).result) (fun j => (hs j).reg)) l).eval w i) =
            Outer.row P.order P.kernel g k le_rfl i := by
        funext l
        refine Fin.addCases (fun t => ?_) (fun t => ?_) l
        · simp only [Outer.row, Fin.append_left]
          exact congrFun (hprev t).2.1 i
        · simp only [Outer.row, Fin.append_right]
          exact congrFun (hprev t).1 i
      have hreg (i : Fin n) : s.reg.eval w i = Outer.reg P.order P.kernel g k i := by
        rw [Outer.reg_of_le _ _ g le_rfl]
        simp only [s, replayStep, Row.eval, Fin.cases_zero, Fin.cases_succ, hrow]
      let uRow := Row.point (k := 1) (fun f => P.scale b * f 0) (fun _ => s.reg)
      have hu (i : Fin n) : uRow.eval w i = u k i := by
        simp only [uRow, eval_point, hreg]
        exact (congrFun (Outer.xin_xO P.scale g (a := k) le_rfl) i).symm
      let same := fun l : Fin k => P.mat l = P.mat b ∧ P.tr l = P.tr b
      let opp := fun l : Fin k => P.mat l = P.mat b ∧ P.tr l ≠ P.tr b
      have hsame (l : Fin k) : c l = c k ↔ same l := GenX.cls_eq_iff P.mat P.tr
      have hopp (l : Fin k) : c l = oppClass P.mat P.tr k ↔ opp l := GenX.cls_eq_opp_iff P.mat P.tr
      have hd (l : Fin k) : (hs l).direction.eval w = d l := (hprev l).2.2.1
      have ha (l : Fin k) : (hs l).answer.eval w = all l :=
        (hprev l).2.2.2.1.trans (hOld l l.isLt).symm
      have hcol (l : Fin k) : (hs l).column.eval w = GenX.gam P.mat P.tr X g all l :=
        (hprev l).2.2.2.2.trans (hgamOld l l.isLt).symm
      let R := uRow.plusScaled (-1) (Row.sum fun l =>
        if same l then (inner uRow (hs l).direction).times (hs l).direction else Row.const 0)
      have hR : R.eval w = gsRes c u k := by
        funext i
        simp only [R, eval_plusScaled, eval_sum, hu, gsRes, Finset.sum_range]
        simp only [Pi.sub_apply, Finset.sum_apply]
        have hsum : (∑ l : Fin k,
            (if same l then (inner uRow (hs l).direction).times (hs l).direction else Row.const 0).eval w i) =
            ∑ l : Fin k, (gsCoef c u k l • d l) i := by
          refine Finset.sum_congr rfl fun l _ => ?_
          by_cases hl : same l
          · rw [if_pos hl, eval_times, eval_inner, gsCoef_of_lt c u l.isLt ((hsame l).2 hl), hd]
            rw [show uRow.eval w = u k from funext hu] <;> rfl
          · rw [if_neg hl, eval_const, gsCoef_of_ne c u (fun hl' => hl ((hsame l).1 hl')), zero_smul] <;> rfl
        rw [hsum]
        ring
      have hsq (i : Fin n) : s.normSq.eval w i = ip (gsRes c u k) (gsRes c u k) := by
        change (inner R R).eval w i = _
        rw [eval_inner, hR]
      have hp := hpivots b i₀
      have hstep : P.replay δ keep K le_rfl b = s := replay_used P δ keep le_rfl b
      dsimp only at hp
      rw [hstep, hsq] at hp
      have hgate : keep b = true ↔ gsNrm c u k ≠ 0 := by
        by_cases hb : keep b = true
        · rw [if_pos hb] at hp
          exact ⟨fun _ => ne_of_gt (Real.sqrt_pos.2 hp.1), fun _ => hb⟩
        · rw [if_neg hb] at hp
          have hzero : gsNrm c u k = 0 := by rw [gsNrm, hp, Real.sqrt_zero]
          exact ⟨fun h => (hb h).elim, fun h => (h hzero).elim⟩
      have hQ : s.direction.eval w = d k := by
        funext i
        change (if keep b then Row.point (fun v => v 0 / Real.sqrt (max δ (v 1))) ![R, s.normSq]
          else Row.const 0).eval w i = d k i
        by_cases hb : keep b = true
        · rw [if_pos hb] at hp
          rw [if_pos hb, eval_point]
          change R.eval w i / Real.sqrt (max δ (s.normSq.eval w i)) = d k i
          rw [hsq, max_eq_right hp.2, hR, show d k = gsDir c u k from rfl, gsDir_eq]
          simp only [gsNrm, Pi.smul_apply, smul_eq_mul, div_eq_inv_mul]
        · have hz : gsNrm c u k = 0 := not_not.mp (mt hgate.mpr hb)
          rw [if_neg hb, eval_const, show d k = gsDir c u k from rfl, gsDir_of_nrm_zero c u hz] <;> rfl
      have hanswer : s.answer.eval w = aNew := by
        funext i
        change (if keep b then (Row.vector b).plusScaled (-1) (Row.sum fun l =>
          if opp l then (inner (.vector b) (hs l).direction).times (hs l).direction else Row.const 0)
          else Row.const 0).eval w i = aNew i
        change _ = GenX.ansStepS P.mat P.tr X g e i
        rw [GenX.ansStepS]
        by_cases hb : keep b = true
        · rw [if_pos hb, if_neg (hgate.mp hb), eval_plusScaled, eval_sum, GenX.projOut]
          simp only [Pi.sub_apply, Finset.sum_apply]
          have hsum : (∑ l : Fin k, (if opp l then
              (inner (.vector b) (hs l).direction).times (hs l).direction else Row.const 0).eval w i) =
              ∑ l : Fin k, (if c l = oppClass P.mat P.tr k then
                dot (GenX.qd c X g l) e • GenX.qd c X g l else 0) i := by
            refine Finset.sum_congr rfl fun l _ => ?_
            by_cases hl : opp l
            · rw [if_pos hl, if_pos ((hopp l).2 hl), eval_times, eval_inner, hd, GenX.dot_comm]
              exact (congrFun (dot_scaled_dirs e (d l) (d l)) i).symm
            · rw [if_neg hl, if_neg (fun h => hl ((hopp l).1 h)), eval_const] <;> rfl
          rw [hsum]
          change e i + (-1) * _ = e i - _
          ring
        · have hz : gsNrm c u k = 0 := not_not.mp (mt hgate.mpr hb)
          rw [if_neg hb, if_pos hz, eval_const] <;> rfl
      have hcolumn : s.column.eval w = GenX.gam P.mat P.tr X g all k := by
        funext i
        change (s.answer.plusScaled 1 (Row.sum fun l => if opp l then
          (inner (hs l).answer s.direction).times (hs l).direction else Row.const 0)).eval w i = _
        rw [eval_plusScaled, eval_sum, hanswer, GenX.gam]
        simp only [one_mul, Pi.add_apply, Finset.sum_apply, hLast]
        congr 1
        refine Finset.sum_congr rfl fun l _ => ?_
        by_cases hl : opp l
        · rw [if_pos hl, if_pos ((hopp l).2 hl), eval_times, eval_inner, ha, hQ, hd]
          exact (congrFun (dot_scaled_dirs (all l) (d k) (d l)) i).symm
        · rw [if_neg hl, if_neg (fun h => hl ((hopp l).1 h)), eval_const] <;> rfl
      have hresult : s.result.eval w = z := by
        funext i
        change (((inner uRow s.direction).times s.column).plusScaled 1 (Row.sum fun l =>
          if same l then (inner uRow (hs l).direction).times (hs l).column else Row.const 0)).eval w i = _
        rw [eval_plusScaled, eval_times, eval_inner, eval_sum, hQ, hcolumn,
          show uRow.eval w = u k from funext hu]
        change _ = GenX.newCoord P.mat P.tr X g all i
        rw [GenX.newCoord, Fin.sum_univ_castSucc]
        simp only [Fin.coe_castSucc, Fin.val_last, Pi.add_apply, Pi.smul_apply, smul_eq_mul,
          Finset.sum_apply, one_mul]
        rw [add_comm]
        congr 1
        · refine Finset.sum_congr rfl fun l _ => ?_
          rw [show cholRec (cls P.mat P.tr) (GenX.empGram X g) k l =
            cholRec c (fun a b => ip (u a) (u b)) k l from rfl, ← (gs_chol c u k).1 l l.isLt]
          by_cases hl : same l
          · rw [if_pos hl, eval_times, eval_inner, hd, hcol, gsCoef_of_lt c u l.isLt ((hsame l).2 hl)]
            rw [show uRow.eval w = u k from funext hu]
          · rw [if_neg hl, eval_const, gsCoef_of_ne c u (fun h => hl ((hsame l).1 h)), zero_mul]
        · have hdiag : ip (u k) (d k) = cholRec c (GenX.empGram X g) k k := by
            by_cases hz : gsNrm c u k = 0
            · rw [show d k = gsDir c u k from rfl, gsDir_of_nrm_zero c u hz, ip_zero_right]
              exact hz.symm.trans (gs_chol c u k).2
            · exact TensorEngine.Programs.Measurable.ip_eq_gsL c u rfl hz
          rw [hdiag]
      refine Fin.lastCases ?_ (fun l => ?_) j
      · rw [replay, Fin.snoc_last]
        exact ⟨(funext hreg).trans (by rw [hG, Fin.val_last, Outer.reg_snoc (r := P.order) (ψ := P.kernel) g z k le_rfl]),
          hresult.trans (by simp only [hG, Fin.snoc_last]),
          hQ.trans (hdir k le_rfl).symm, hanswer.trans hLast.symm,
          hcolumn.trans (hgam k le_rfl).symm⟩
      · rw [replay, Fin.snoc_castSucc]
        exact ⟨(hprev l).1.trans (by rw [hG, Fin.coe_castSucc, Outer.reg_snoc (r := P.order) (ψ := P.kernel) g z l l.isLt.le]),
          (hprev l).2.1.trans (by simp only [hG, Fin.snoc_castSucc]; rfl),
          (hd l).trans (hdir l l.isLt.le).symm, ha l,
          (hcol l).trans (hgam l l.isLt.le).symm⟩
  have hG : G K le_rfl = GenX.resGen P.mat P.tr X K x := by
    have he : E K le_rfl = x := rfl
    change GenX.Fprog P.mat P.tr X K (GenX.ansS P.mat P.tr X K (E K le_rfl)) = _
    rw [he, GenX.resGen]
  intro i j
  rw [← hG]
  refine Fin.addCases (fun l => ?_) (fun l => ?_) j
  · simp only [reads, Outer.row, Fin.append_left]
    exact congrFun (hm K le_rfl l).2.1 i
  · simp only [reads, Outer.row, Fin.append_right]
    exact congrFun (hm K le_rfl l).1 i

/-- On any sequence of good seed arrays the unclipped resampler eventually uses the prescribed pivots. -/
theorem replay_quadrature (P : OuterTrace N) (δ : ℝ) (keep : Fin K → Bool) (hr : P.RegularReplay δ keep)
    (x : (n : ℕ) → Fin n → Seed K) (hx : ∀ (g : Seed K → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz g L p →
      Tendsto (fun n => (∑ i, g (x n i)) / n) atTop (𝓝 (∫ z, g z ∂stdPi K)))
    (f : (Fin (K+K) → ℝ) → ℝ) (L : ℝ) (p : ℕ) (hf : PseudoLipschitz f L p) :
    Tendsto (fun n => (∑ i, f (Outer.row P.order P.kernel
      (GenX.resGen P.mat P.tr (Outer.xO P.order P.kernel P.scale) K (x n)) K le_rfl i)) / n) atTop
      (𝓝 (∫ z, f (fun j => population (stdPi K) (P.reads δ keep j) z) ∂stdPi K)) := by
  let pivot (j : Fin K) := (P.replay δ keep K le_rfl j).normSq
  have hlive : ∀ᶠ n in atTop, ∀ j : Fin K, keep j = true → ∀ i : Fin n,
      δ < (pivot j).eval (initial Fin.elim0 (x n, fun e => Fin.elim0 e.1)) i := by
    refine Filter.eventually_all.2 fun j => ?_
    by_cases hj : keep j = true
    · have h := good_quadrature x hx (fun _ : Fin 1 => pivot j) (fun _ => (hr.2.2 j).1)
        (fun z => z 0) 1 0 (pseudoLipschitz_coord 0)
      have hmargin : δ < ∫ z, population (stdPi K) (pivot j) z ∂stdPi K :=
        (hr.2.2 j).2.1 hj
      filter_upwards [h.eventually (Ioi_mem_nhds hmargin)] with n hn _ i
      let w : Weights 0 K 0 n := initial Fin.elim0 (x n, fun e => Fin.elim0 e.1)
      have hconstant : ∀ i' : Fin n, (pivot j).eval w i' = (pivot j).eval w i := by
        have hh : P.replay δ keep K le_rfl j =
            P.replayStep δ keep j.isLt (P.replay δ keep j.val j.isLt.le) :=
          replay_used P δ keep le_rfl j
        dsimp only [pivot]
        rw [hh]
        simp only [replayStep, eval_inner, implies_true]
      change δ < (∑ i', (pivot j).eval w i') / (n : ℝ) at hn
      simp only [hconstant, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hn
      have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Fin.pos i).ne'
      rwa [mul_div_cancel_left₀ _ hn0] at hn
    · exact Filter.Eventually.of_forall (fun _ h => (hj h).elim)
  have h := good_quadrature x hx (P.reads δ keep) hr.2.1 f L p hf
  apply h.congr'
  filter_upwards [hlive] with n hn
  have hpivots : ∀ j (i : Fin n),
      if keep j then
        0 < (pivot j).eval (initial Fin.elim0 (x n, fun e => Fin.elim0 e.1)) i ∧
        δ ≤ (pivot j).eval (initial Fin.elim0 (x n, fun e => Fin.elim0 e.1)) i
      else (pivot j).eval (initial Fin.elim0 (x n, fun e => Fin.elim0 e.1)) i = 0 := by
    intro j i
    cases hj : keep j with
    | false =>
      simpa only [hj, Bool.false_eq_true, if_false] using
        (hr.2.2 j).2.2 hj (x n) (fun l _ hl => hn l hl) i
    | true =>
      simpa only [hj, if_true] using
        And.intro (hr.1.trans (hn j hj i)) (hn j hj i).le
  simp only [replay_exact P δ keep (x n) hpivots]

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
      rfl
  have hreads : Q.reads δ keep = P.reads δ keep := by
    unfold reads
    rw [hreplay K le_rfl]
  have hrQ : Q.RegularReplay δ keep := by
    simpa only [RegularReplay, hreads, hreplay K le_rfl] using hr
  let X : GenX.InMap := Outer.xO Q.order Q.kernel Q.scale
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
