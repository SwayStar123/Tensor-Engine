/- The two actions on TermEval values: translating the input, or translating
   with stops frozen at the original evaluation (the VJP convention). -/
import TensorEngine.Core.ShiftCharacter
import TensorEngine.Proofs.Core.Range

namespace TensorEngine.Core.Term

open Finset TensorEngine.Ops

lemma Span.Mem.constant {x : ℝ} {a : Span} (h : a.Mem x) {q : ℚ} (e : a.constant = some q) : x = q := by
  rcases a with ⟨_ | ⟨l,s⟩, _ | ⟨u,t⟩⟩ <;> simp [Span.constant] at e
  obtain ⟨hl, rfl⟩ := e
  simp [Span.Mem, Bound.Holds, hl] at h ⊢
  linarith

namespace Character

def Law (d : ℝ) (a : Character) (x y : ℝ) : Prop :=
  match a with
  | .unknown => True
  | .offset q => y = x + q * d
  | .factor q => y = x * Real.exp (q * d)

variable {a b : Character} {d x y u v : ℝ} {r s : Span}

@[simp] lemma fixed_iff : Law d fixed x u ↔ u = x := by simp [fixed, Law]

lemma unary_sound (f : Fn) (ha : Law d a x u) (hx : r.Mem x) :
    Law d (unary f a r.lo.pos) (f.apply [x]) (f.apply [u]) := by
  unfold unary
  split <;> try trivial
  · simp only [Law, Fn.apply, Rat.cast_neg] at ha ⊢
    rw [ha]
    ring
  · simp only [Law, Fn.apply, exp_real] at ha ⊢
    rw [ha, Real.exp_add]
  · split
    · next p =>
      simp only [Law, Fn.apply, Num.log] at ha ⊢
      rw [ha, Real.log_mul (hx.1.pos p).ne' (Real.exp_pos _).ne', Real.log_exp]
    · trivial

lemma product_sound (ha : Law d a x u) (hb : Law d b y v) (hx : r.Mem x) (hy : s.Mem y) :
    Law d (product a b r.constant s.constant) (x*y) (u*v) := by
  unfold product
  split <;> try trivial
  · split
    · next h =>
      subst h
      simp only [Law, Rat.cast_zero, zero_mul, add_zero] at ha hb ⊢
      rw [ha,hb]
      ring
    · trivial
  · split
    · next h =>
      subst h
      simp only [Law, Rat.cast_zero, zero_mul, add_zero] at ha hb ⊢
      rw [ha,hb]
      ring
    · trivial
  · split
    · next h =>
      subst h
      cases e : s.constant with
      | none => trivial
      | some k =>
        simp only [Law, Option.elim, Rat.cast_zero, zero_mul, add_zero, Rat.cast_mul] at ha hb ⊢
        rw [ha,hb,hy.constant e]
        ring
    split
    · next h =>
      subst h
      cases e : r.constant with
      | none => trivial
      | some k =>
        simp only [Law, Option.elim, Rat.cast_zero, zero_mul, add_zero, Rat.cast_mul] at ha hb ⊢
        rw [ha,hb,hx.constant e]
        ring
    · trivial

lemma quotient_sound (ha : Law d a x u) (hb : Law d b y v) (hy : s.Mem y) :
    Law d (quotient a b s.constant) (x/y) (u/v) := by
  unfold quotient
  split <;> try trivial
  · split
    · next h =>
      subst h
      simp only [Law] at ha hb
      rw [fixed_iff, ha, hb, mul_div_mul_right _ _ (Real.exp_pos _).ne']
    · trivial
  · split
    · next h =>
      subst h
      simp only [Law, Rat.cast_zero, zero_mul, add_zero] at ha hb ⊢
      rw [ha,hb]
      ring
    · trivial
  · split
    · next h =>
      subst h
      cases e : s.constant with
      | none => trivial
      | some k =>
        by_cases hk : k = 0
        · simp [Option.elim,hk,Law]
        simp only [Law, Option.elim, hk, ↓reduceIte, Rat.cast_zero, zero_mul, add_zero, Rat.cast_div] at ha hb ⊢
        rw [ha,hb,hy.constant e]
        ring
    · trivial

lemma Law.limit (h : Law d a x u) : Law d a.limit x u := by
  cases a <;> try exact h
  simp only [Character.limit]
  split <;> trivial

lemma binary_sound (f : Fn) (ha : Law d a x u) (hb : Law d b y v) (hx : r.Mem x) (hy : s.Mem y) :
    Law d (binary f a b r.constant s.constant) (f.apply [x,y]) (f.apply [u,v]) := by
  unfold binary
  split <;> try trivial
  · simp only [Law, Fn.apply, Rat.cast_add] at ha hb ⊢
    rw [ha,hb]
    ring
  · simp only [Law, Fn.apply, Rat.cast_sub] at ha hb ⊢
    rw [ha,hb]
    ring
  · split
    · next h =>
      subst h
      simp only [Law, Fn.apply] at ha hb ⊢
      rw [ha, hb, add_mul]
    · trivial
  · exact product_sound ha hb hx hy
  · exact quotient_sound ha hb hy

end Character

namespace Valued

open Character

variable {t : Valued} {e : Env ℝ}

lemma boxSum_ge {f : Tensor ℝ} (hf : ∀ c, Inside e c → 0 < f c) (ls : List Nat)
    {c : Coord} (hc : Inside e c) : f c ≤ boxSum e.ext ls f c := by
  induction ls generalizing c with
  | nil => exact le_rfl
  | cons l ls ih =>
    rw [boxSum_cons]
    have h : c.set l (c l) = c := by
      funext i
      by_cases hi : i = l <;> simp [Coord.set_apply, hi]
    refine (ih hc).trans ?_
    conv_lhs => rw [← h]
    apply single_le_sum (f := fun k => boxSum e.ext ls f (c.set l k)) _ (mem_range.mpr (hc l))
    intro k hk
    have hc' : Inside e (c.set l k) := by
      intro i
      by_cases hi : i = l
      · simpa [hi] using mem_range.mp hk
      · simpa [Coord.set_ne c k hi] using hc i
    exact (hf _ hc').le.trans (ih hc')

theorem simplex_sound (ht : t.evaluable) (sz : t.Sized e) {n : Nat} (hn : n < t.term.nodes.size)
    {ls : List Nat} (ok : t.simplex t.ranges n = some ls) {c : Coord} (hc : Inside e c) :
    0 < t.v e n c ∧ t.v e n c ≤ 1 ∧ boxSum e.ext ls (t.v e n) c = 1 := by
  unfold simplex at ok
  split at ok <;> try contradiction
  next _ name a b hd =>
    split at ok <;> try contradiction
    next hf =>
      split at ok <;> try contradiction
      next _ over u _ hb =>
        split at ok <;> try contradiction
        next hw =>
          simp at ok
          obtain ⟨⟨h,_,pos⟩,rfl⟩ := ok
          subst u
          have ops := (t.evaluable_node ht hn).2.1
          simp [hd,Node.operands] at ops
          have hp : ∀ d, Inside e d → 0 < t.v e a d := fun d h =>
            (range_sound ht sz (ops.1.trans hn) h).1.pos (by simpa [rangeAt] using pos)
          have hu := boxSum_ge hp over hc
          have p := (hp c hc).trans_le hu
          have eq : t.v e n = fun d => t.v e a d / boxSum e.ext over (t.v e a) d := by
            rw [t.v_fix ht e hn]
            simp only [step,hd,hf,List.map,Fn.apply]
            rw [t.v_fix ht e (ops.2.trans hn)]
            simp [step,hb,hw]
          rw [eq]
          refine ⟨div_pos (hp _ hc) p, (div_le_one p).2 hu, ?_⟩
          rw [boxSum_congr e.ext over c (g := fun d => t.v e a d / boxSum e.ext over (t.v e a) c) ?_,
            boxSum_div, div_self p.ne']
          intro d h _
          rw [boxSum_reads e.ext over (t.v_reads ht e (ops.1.trans hn)) d c (fun l hl => h l hl.2)]

end Valued

open Character

noncomputable def Row.dir (r : Row) (b : Tensor ℝ) : Dir :=
  ⟨fun i xs => if i = r.port then b (Coord.put (fun _ => 0) r.labels xs) else 0, fun _ _ => 0⟩

namespace Valued

variable {t : Valued} {e : Env ℝ} {r : Row} {b : Tensor ℝ}

structure Source (t : Valued) (r : Row) : Prop where
  input : ∃ n < t.term.nodes.size, t.nd n = .input r.port r.labels
  nodup : r.axes.Nodup
  sub : ∀ l ∈ r.axes, l ∈ r.labels

lemma Source.labels_nodup (hr : t.Source r) (ht : t.evaluable) : r.labels.Nodup := by
  obtain ⟨_,hn,h⟩ := hr.input
  simpa [labelsOf, h, Node.labels] using (t.evaluable_node ht hn).2.2

lemma Source.agree (hr : t.Source r) (ht : t.evaluable) (hb : Reads b (· ∈ r.rest)) (c : Coord) :
    (r.dir b).input r.port (r.labels.map c) = b c := by
  simp only [Row.dir, ↓reduceIte]
  exact hb _ _ fun l hl => Coord.put_map _ _ (hr.labels_nodup ht) (List.mem_filter.mp hl).1

lemma char_fix (ht : t.evaluable) (r : Row) (hold : Bool) {n : Nat} (hn : n < t.term.nodes.size) :
    t.charAt r hold n = t.action r hold t.rangeAt (t.charAt r hold) n := by
  refine build_eq _ (t.action r hold t.rangeAt) _ (fun m hm f g h => ?_) hn
  have ops := (t.evaluable_node ht hm).2.1
  unfold action
  cases hd : t.nd m <;> simp only [hd, Node.operands] at ops ⊢ <;> try rfl
  case stop ls a => rw [h a (ops a (by simp))]
  case red ls over a b => rw [h a (ops a (by simp))]
  case co ls name args =>
    have eq := fun i hi => h i (ops i hi)
    rw [all_congr' (l := args) (g := fun i => decide (g i = Character.fixed))
      (fun i hi => by rw [eq i hi])]
    split
    · rfl
    split <;> simp_all

lemma boxMax_translate (sz : t.Sized e) {ls : List Nat} {f g : Tensor ℝ} {c : Coord} {k : ℝ}
    (h : ∀ d, InBox e.ext ls c d → g d = f d + k) :
    boxMax e.ext ls g c = boxMax e.ext ls f c + k := by
  obtain ⟨d,hd,eq⟩ := boxMax_attained e.ext ls f c (fun l _ => sz.pos l)
  rw [eq, ← h d hd]
  apply boxMax_eq _ _ _ hd
  intro u hu
  rw [h u hu,h d hd, ← eq]
  exact add_le_add_left (le_boxMax _ _ _ hu) _

noncomputable def reduceValue (e : Env ℝ) (ls : List Nat) (f : Tensor ℝ) (c : Coord) : How → ℝ
  | .max => boxMax e.ext ls f c
  | .sum => boxSum e.ext ls f c
  | .mean => boxSum e.ext ls f c / count e.ext ls

lemma reduce_sound (sz : t.Sized e) (hb : Reads b (· ∈ r.rest)) (s : ℝ) (ls : List Nat)
    {f g : Tensor ℝ} {a : Character} (h : ∀ d, Inside e d → Law (s*b d) a (f d) (g d))
    {c : Coord} (hc : Inside e c) (w : How) :
    Law (s*b c) (if a = Character.fixed then Character.fixed else
      if ls.any r.rest.contains then .unknown else Character.reduce w a)
      (reduceValue e ls f c w) (reduceValue e ls g c w) := by
  split
  · next ha =>
    subst a
    have eq : ∀ d, InBox e.ext ls c d → g d = f d :=
      fun d hd => fixed_iff.mp (h d (hc.inBox hd))
    have sum := boxSum_congr e.ext ls (f := g) (g := f) c (fun d h k => eq d ⟨h,k⟩)
    rw [fixed_iff]
    cases w <;> simp only [reduceValue,sum]
    simpa using boxMax_translate sz (ls := ls) (c := c) (k := 0)
      (f := f) (g := g) (fun d hd => by simp [eq d hd])
  split
  · trivial
  next hls =>
    simp at hls
    have hm (d) (hd : InBox e.ext ls c d) : Law (s*b c) a (f d) (g d) := by
      have beq := hb d c (fun l hl => hd.1 l (fun p => hls l p hl))
      rw [← beq]
      exact h d (hc.inBox hd)
    cases w <;> cases a <;> try trivial
    case sum.factor q =>
      change boxSum e.ext ls g c = boxSum e.ext ls f c * _
      rw [boxSum_mul_right e.ext ls (Reads.const _ (fun _ => False)) (fun _ _ => id)]
      exact boxSum_congr _ _ _ fun d i j => hm d ⟨i,j⟩
    case mean.offset q _ =>
      have eq := boxSum_congr e.ext ls (f := g) (g := fun u => f u + q * (s*b c)) c
        (fun d i j => hm d ⟨i,j⟩)
      simp only [reduceValue,reduce,Law,eq,boxSum_add,boxSum_const,add_div]
      rw [mul_div_cancel_right₀ _ (by exact_mod_cast (sz.count_pos ls).ne' : (count e.ext ls : ℝ) ≠ 0)]
    case max.offset q => exact boxMax_translate sz hm


noncomputable def under (t : Valued) (e x : Env ℝ) (hold : Bool) :=
  if hold then t.held e x else t.v x

lemma under_fix (ht : t.evaluable) (e x : Env ℝ) (hold : Bool) {n : Nat} (hn : n < t.term.nodes.size) :
    t.under e x hold n =
      if hold then t.stepHeld e x (t.under e x hold) n else t.step x (t.under e x hold) n := by
  cases hold
  · exact t.v_fix ht x hn
  · exact t.held_fix ht e x hn

lemma under_step (ht : t.evaluable) (e x : Env ℝ) (hold : Bool) {n : Nat} (hn : n < t.term.nodes.size)
    (h : ∀ ls a, t.nd n ≠ .stop ls a) :
    t.under e x hold n = t.step x (t.under e x hold) n := by
  rw [under_fix ht e x hold hn]
  split
  · unfold stepHeld
    split
    · next he => exact (h _ _ he).elim
    · rfl
  · rfl

/-- All in-box entries, any translation (different on each row). With hold=true
    the law concerns the actual function differentiated by TermEval. -/
theorem shift_sound (ht : t.evaluable) (sz : t.Sized e) (hr : t.Source r)
    (hb : Reads b (· ∈ r.rest)) (s : ℝ) (hold : Bool) {n : Nat} (hn : n < t.term.nodes.size) :
    ∀ c, Inside e c → Law (s*b c) (t.charAt r hold n) (t.v e n c)
      (t.under e (e.shift (r.dir b) s) hold n c) := by
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro c hc
    obtain ⟨hok,ops,-⟩ := t.evaluable_node ht hn
    have H := fun i hi => ih i (ops i hi) ((ops i hi).trans hn)
    have R := fun i hi => range_sound ht sz ((ops i hi).trans hn) hc
    rw [char_fix ht r hold hn, t.v_fix ht e hn]
    by_cases stop : ∃ ls a, t.nd n = .stop ls a
    · obtain ⟨ls,a,ha⟩ := stop
      rw [under_fix ht _ _ hold hn]
      cases hold <;> simp only [action,stepHeld,step,ha,↓reduceIte,Bool.false_eq_true,fixed_iff]
      exact H a (by simp [ha,Node.operands]) c hc
    push Not at stop
    rw [under_step ht _ _ hold hn stop]
    unfold action step
    cases hd : t.nd n <;> simp only [hd, Node.operands] at H R ⊢
    all_goals try trivial
    case input j ls =>
      split
      · next hj =>
        subst j
        obtain ⟨k,hk,h⟩ := hr.input
        have eq := t.evaluable_inputsOnce ht _ hn _ hk _ _ _ hd h
        rw [← eq, hd] at h
        cases h
        simp [Law, Env.shift, hr.agree ht hb]
      · next hj => simp [Env.shift, Row.dir,hj]
    case stop => exact (stop _ _ hd).elim
    case pred => exact fixed_iff.mpr rfl
    case draw => exact fixed_iff.mpr rfl
    case leaf =>
      cases t.val n <;> simp [Env.shift,Row.dir]
    case co ls name args =>
      obtain ⟨f,hf,-⟩ := t.co_ok hok hd
      rw [hf]
      split
      · next all =>
        rw [fixed_iff]
        apply congrArg f.apply
        apply List.map_congr_left
        intro a ha
        have u := H a ha c hc
        rw [of_decide_eq_true (List.all_eq_true.mp all a ha),fixed_iff] at u
        exact u
      · rcases args with _ | ⟨a, _ | ⟨j, _ | ⟨_,_⟩⟩⟩
        · trivial
        · exact Character.unary_sound f (H a (by simp) c hc) (R a (by simp))
        · apply Character.Law.limit
          exact Character.binary_sound f (H a (by simp) c hc) (H j (by simp) c hc)
            (R a (by simp)) (R j (by simp))
        · trivial
    case red ls over a flag =>
      obtain ⟨w, hw,-⟩ := t.red_ok hok hd
      rw [hw]
      have h := reduce_sound sz hb s over (H a (by simp)) hc w
      cases w <;> simpa only [reduceValue, Ops.ofNat_real, Env.shift_ext] using h


/-- Cut a translated operand out of a stop-free context. The offset may depend on all inputs,
    and may be live, held at its original value, or composed of both. Along every input direction
    the translated program has the same values and the unshifted context's reverse sweep. -/
theorem rewrite_row (ht : t.evaluable) (sz : t.Sized e) (hr : t.Source r)
    (inv : t.charAt r false t.term.root = Character.fixed) (free : t.StopFree)
    (hs : t.Smooth e) {dy : Tensor ℝ} (hdy : Reads dy (· ∈ t.labelsOf t.term.root))
    (d : Dir) (offset : ℝ → Tensor ℝ) (row : ∀ s, Reads (offset s) (· ∈ r.rest)) :
    let translated := fun s => t.eval ((e.shift d s).shift (r.dir (offset s)) 1)
    (∀ s c, Inside e c → translated s c = t.eval (e.shift d s) c) ∧
    HasDerivAt (fun s => pair e.ext (t.labelsOf t.term.root) dy (translated s)) (t.vjp e dy d) 0 := by
  intro translated
  have eq : ∀ s c, Inside e c → translated s c = t.eval (e.shift d s) c := by
    intro s c hc
    have size : t.Sized (e.shift d s) := ⟨sz.pos, sz.exact⟩
    have h := shift_sound ht size hr (row s) 1 false (t.evaluable_root ht) c hc
    rw [inv, Character.fixed_iff] at h
    exact h
  refine ⟨eq, ?_⟩
  have same : (fun s => pair e.ext (t.labelsOf t.term.root) dy (translated s)) =
      fun s => pair e.ext (t.labelsOf t.term.root) dy (t.eval (e.shift d s)) := by
    funext s
    apply boxSum_congr
    intro c h1 h2
    have inside : Inside e (fun _ => 0) := sz.pos
    exact congrArg (dy c * ·) (eq s c (inside.inBox ⟨h1,h2⟩))
  rw [same]
  exact t.vjp_hasDerivAt_eval ht free e hs hdy d

noncomputable def peak (e : Env ℝ) (r : Row) : Tensor ℝ :=
  boxMax e.ext r.axes (fun d => e.input r.port (r.labels.map d))

/-- Subtracting the original input's row max preserves the output and bounds
    exponentiation of that input, not of arbitrary downstream expressions. -/
theorem recenter (ht : t.evaluable) (sz : t.Sized e) (hr : t.Source r)
    (inv : t.charAt r false t.term.root = Character.fixed) {c : Coord} (hc : Inside e c) :
    let x := e.shift (r.dir (peak e r)) (-1)
    t.eval x c = t.eval e c ∧
    x.input r.port (r.labels.map c) = e.input r.port (r.labels.map c) - peak e r c ∧
    Real.exp (x.input r.port (r.labels.map c)) ≤ 1 := by
  have hb : Reads (peak e r) (· ∈ r.rest) :=
    (boxMax_reads e.ext r.axes (Reads.ofMap r.labels (e.input r.port))).mono
      (fun l h => by simpa [Row.rest] using h)
  have he := shift_sound ht sz hr hb (-1) false (t.evaluable_root ht) c hc
  rw [inv, Character.fixed_iff] at he
  refine ⟨he, ?_⟩
  have h : e.input r.port (r.labels.map c) ≤ peak e r c :=
    le_boxMax e.ext r.axes (fun d => e.input r.port (r.labels.map d)) ⟨fun _ _ => rfl, fun l _ => hc l⟩
  simp [Env.shift, hr.agree ht hb, sub_eq_add_neg, Real.exp_le_one_iff, h]

lemma row_pair (ht : t.evaluable) (hr : t.Source r) {c : Coord} (hc : Inside e c)
    (g : Tensor ℝ) (hg : Reads g (· ∈ r.labels)) :
    pair e.ext r.labels g (fun d => if r.rest.map d = r.rest.map c then 1 else 0) =
      boxSum e.ext r.axes g c := by
  have perm : (r.rest ++ r.axes).Perm r.labels :=
    List.perm_append_comm.trans (perm_split hr.nodup (hr.labels_nodup ht) hr.sub)
  have free : ∀ l ∈ r.axes, l ∉ r.rest := fun l hl => by simp [Row.rest,hl]
  let b := fun d => if r.rest.map d = r.rest.map c then (1 : ℝ) else 0
  have hb : Reads b (· ∈ r.rest) := Reads.ofMap _ (fun xs => if xs = r.rest.map c then 1 else 0)
  unfold pair
  rw [← boxSum_perm e.ext perm,boxSum_append]
  have hnd := List.nodup_append.mp (perm.nodup_iff.mpr (hr.labels_nodup ht))
  refine Eq.trans ?_ (boxSum_indicator e.ext hnd.1 (c' := c) (fun l _ => hc l) _ (fun _ => 0))
  apply boxSum_congr
  intro d _ _
  rw [← boxSum_mul_right e.ext r.axes hb free g d]
  unfold b
  split
  · next eq =>
    rw [mul_one]
    exact boxSum_reads _ _ hg _ _ (by
      intro l hl
      have hl' : l ∈ r.rest := by simpa [Row.rest] using hl
      exact List.map_inj_left.mp eq l hl')
  · exact mul_zero _

/-- Only invariance with the stops held licenses a centred backward. -/
theorem vjp_zero (ht : t.evaluable) (sz : t.Sized e) (hr : t.Source r)
    (inv : t.charAt r true t.term.root = Character.fixed)
    (hs : t.Smooth e) {dy : Tensor ℝ} (hdy : Reads dy (· ∈ t.labelsOf t.term.root))
    {c : Coord} (hc : Inside e c) :
    boxSum e.ext r.axes (fun d => t.vjpInput e dy r.port (r.labels.map d)) c = 0 := by
  let b := fun d => if r.rest.map d = r.rest.map c then (1 : ℝ) else 0
  have hb : Reads b (· ∈ r.rest) := Reads.ofMap _ (fun xs => if xs = r.rest.map c then 1 else 0)
  have const : (fun s => pair e.ext (t.labelsOf t.term.root) dy (t.evalHeld e (e.shift (r.dir b) s))) =
      fun _ => pair e.ext (t.labelsOf t.term.root) dy (t.eval e) := by
    funext s
    apply boxSum_congr
    intro d h1 h2
    have inside : Inside e (fun _ => 0) := sz.pos
    have h := shift_sound ht sz hr hb s true (t.evaluable_root ht) d (inside.inBox ⟨h1,h2⟩)
    rw [inv, Character.fixed_iff] at h
    exact congrArg (dy d * ·) h
  have deriv := t.vjp_hasDerivAt ht e hs hdy (r.dir b)
  rw [const] at deriv
  have zero := deriv.unique (hasDerivAt_const _ _)
  obtain ⟨n,hn,h⟩ := hr.input
  rw [sum_eq_single n] at zero
  · simp only [gradPair,h,hr.agree ht hb] at zero
    exact (row_pair ht hr hc _ (Reads.ofMap r.labels (t.vjpInput e dy r.port))).symm.trans zero
  · intro m hm hne
    unfold gradPair
    split
    · next j ls hm' =>
      have hji : j ≠ r.port := fun hj =>
        hne (t.evaluable_inputsOnce ht m (mem_range.mp hm) n hn _ _ _ (hj ▸ hm') h)
      simp [Row.dir, hji, pair_zero_right]
    · split <;> simp [Row.dir, pair_zero_right]
    · rfl
  · simp [hn]

end Valued
end TensorEngine.Core.Term
