/- Each normal form denotes a value and a tangent. TermEval's sweep invariant transposes
   tangent equality, without assuming differentiability or excluding zero divisors. -/
import TensorEngine.Core.Canonical
import TensorEngine.Proofs.Core.TermEval

namespace TensorEngine.Core.Term.Canonical
open TensorEngine.Ops
noncomputable section

abbrev Jet := Tensor ℝ × Tensor ℝ

def single (f : Fn) (x : Jet) : Jet :=
  (fun c => f.apply [x.1 c], fun c => f.partial 0 [x.1 c] * x.2 c)

def double (f : Fn) (x y : Jet) : Jet :=
  (fun c => f.apply [x.1 c, y.1 c], fun c =>
    f.partial 0 [x.1 c, y.1 c] * x.2 c + f.partial 1 [x.1 c, y.1 c] * y.2 c)

def opFn : Op → Fn
  | .plus => .add
  | .times => .mul
  | .lo => .min
  | .hi => .max

def literal (q : ℚ) : Jet := (fun _ => q, fun _ => 0)

def recip (x : Jet) : Jet := double .div (literal 1) x

variable (e : Env ℝ) (d : Dir)

def reduce (ls : List Nat) (x : Jet) : How → Jet
  | .sum => (boxSum e.ext ls x.1, boxSum e.ext ls x.2)
  | .mean =>
    let k : ℝ := Scalar.ofNat (Valued.count e.ext ls)
    (fun c => boxSum e.ext ls x.1 c / k, fun c => boxSum e.ext ls x.2 c / k)
  | .max =>
    let w := winners e.ext ls x.1
    (boxMax e.ext ls x.1, fun c => boxSum e.ext ls (fun p => x.2 p * w p) c / boxSum e.ext ls w c)

def denote : Form → Jet
  | .input i ls => (fun c => e.input i (ls.map c), fun c => d.input i (ls.map c))
  | .param n ls => (fun c => e.leaf n (ls.map c), fun c => d.leaf n (ls.map c))
  | .lit q => literal q
  | .unary u a _ => match u with
    | .root => single .sqrt (denote a)
    | .root0 => single .sqrt0 (denote a)
    | .clamp q => single (.clamp q) (denote a)
    | .inv => recip (denote a)
    | .reduce h ls => reduce e ls (denote a) h
  | .binary op a b _ => double (opFn op) (denote a) (denote b)

lemma comm_ok (op : Op) (a b : Form) :
    denote e d (comm op a b) = double (opFn op) (denote e d a) (denote e d b) := by
  unfold comm
  split
  · rfl
  · cases op <;> simp [ordered, denote, double, opFn, Fn.apply, Fn.partial, add_comm, mul_comm, max_comm, min_comm]

lemma scale_ok (a : Form) (q : ℚ) :
    denote e d (scale a q) = double .mul (denote e d a) (literal q) := by
  unfold scale
  split
  · subst q
    simp [double, Fn.apply, Fn.partial, literal]
  split <;> simp [ordered, denote, double, opFn, Fn.apply, Fn.partial, literal, mul_assoc, mul_comm]

lemma times_ok (a b : Form) :
    denote e d (times a b) = double .mul (denote e d a) (denote e d b) := by
  fun_induction times a b with
  | case1 q b => simp [scale_ok, denote, double, Fn.apply, Fn.partial, mul_comm, literal]
  | case2 a q => exact scale_ok _ _ _ _
  | case3 x p k b _ ih =>
    rw [scale_ok, ih]
    ext c <;> simp [denote, double, opFn, Fn.apply, Fn.partial, literal] <;> ring
  | case4 a y p k _ _ ih =>
    rw [scale_ok, ih]
    ext c <;> simp [denote, double, opFn, Fn.apply, Fn.partial, literal] <;> ring
  | case5 => exact comm_ok _ _ .times _ _

lemma boxSum_mul (ext : Nat → Nat) (ls : List Nat) (f : Tensor ℝ) (q : ℝ) (c : Coord) :
    boxSum ext ls (fun c' => f c' * q) c = boxSum ext ls f c * q := by
  simpa [div_inv_eq_mul] using boxSum_div ext ls f q⁻¹ c

lemma mul_boxSum (ext : Nat → Nat) (ls : List Nat) (f : Tensor ℝ) (q : ℝ) (c : Coord) :
    boxSum ext ls (fun c' => q * f c') c = q * boxSum ext ls f c := by
  simpa [mul_comm] using boxSum_mul ext ls f q c

lemma reduced_ok (h : How) (ls : List Nat) (a : Form) :
    denote e d (reduced h ls a) = reduce e ls (denote e d a) h := by
  unfold reduced
  split
  · rw [scale_ok]
    ext c <;> simp [denote, unary, reduce, double, opFn, Fn.apply, Fn.partial, literal, boxSum_mul, mul_boxSum]
  · rw [scale_ok]
    ext c <;> simp [denote, unary, reduce, double, opFn, Fn.apply, Fn.partial, literal, boxSum_mul, mul_boxSum] <;>
      ring
  · rfl

lemma inverse_ok (a : Form) : denote e d (inverse a) = recip (denote e d a) := by
  unfold inverse
  split
  · simp [denote, recip, double, Fn.apply, Fn.partial, literal]
  · rfl

lemma root_inv (x : Jet) : recip (single .sqrt x) = single .rsqrt x := by
  simp [recip, double, single, Fn.apply, Fn.partial, literal, ofNat_real]
  funext c
  rcases le_or_gt (x.1 c) 0 with h|h
  · simp [Real.sqrt_eq_zero_of_nonpos h]
  · conv_rhs => rw [← Real.sq_sqrt h.le]
    rw [Real.sqrt_sq (Real.sqrt_nonneg _)]
    simp only [div_eq_mul_inv, mul_inv_rev]
    ring

lemma one_ok {f : Fn} {a z : Form} (h : one a f = some z) :
    denote e d z = single f (denote e d a) := by
  cases f <;> simp [one] at h <;> subst z
  all_goals first
    | rfl
    | exact root_inv _
    | simp [scale_ok, times_ok, literal, double, single, Fn.apply, Fn.partial, ofNat_real, two_mul, add_mul]

lemma plus_ok (a b : Form) :
    denote e d (plus a b) = double .add (denote e d a) (denote e d b) := by
  unfold plus
  split_ifs with h k
  · subst a
    simp [denote, double, Fn.apply, Fn.partial, literal]
  · subst b
    simp [denote, double, Fn.apply, Fn.partial, literal]
  · exact comm_ok _ _ .plus _ _

lemma two_ok {f : Fn} {a b z : Form} (h : two a b f = some z) :
    denote e d z = double f (denote e d a) (denote e d b) := by
  cases f <;> simp [two] at h <;> subst z
  all_goals simp [plus_ok, comm_ok, opFn, times_ok, scale_ok, inverse_ok, recip, literal, double, Fn.apply, Fn.partial,
    sub_eq_add_neg]
  constructor <;> funext c <;> simp only [div_eq_mul_inv]
  ring

lemma canonical_fix (t : Valued) (ht : t.evaluable) {n : Nat} (hn : n < t.term.nodes.size) :
    canonical t n = step t (canonical t) n := by
  refine build_eq none (step t) _ (fun m hm f g h => ?_) hn
  have hops := (t.evaluable_node ht hm).2.1
  unfold step
  split <;> simp_all [Node.operands]

lemma literal_real (q : ℚ) : (ofRat q : ℝ) = q := by
  simp only [ofRat, ofNat_real, Rat.cast_def, Nat.cast_natAbs, Int.cast_abs]
  split <;> rename_i h
  · rw [abs_of_neg (by exact_mod_cast h)]
    ring
  · rw [abs_of_nonneg (by exact_mod_cast not_lt.1 h)]

lemma canonical_ok (t : Valued) (ht : t.evaluable) {n : Nat} (hn : n < t.term.nodes.size)
    {z : Form} (hz : canonical t n = some z) :
    denote e d z = (t.v e n, t.tangent e d n) := by
  induction n using Nat.strong_induction_on generalizing z with
  | h n ih =>
    rw [canonical_fix t ht hn] at hz
    rw [t.v_fix ht e hn, t.tangent_fix ht e d hn]
    have hops := (t.evaluable_node ht hn).2.1
    unfold step at hz
    unfold Valued.step Valued.tstep
    split at hz <;> rename_i he <;> simp only [he, Node.operands] at hops ⊢
    · cases hz
      rfl
    · split at hz <;> rename_i hv <;> simp [hv] at hz ⊢
      · subst z
        simp [denote, literal, literal_real]
      · subst z
        rfl
    · simp [Option.bind_eq_some_iff] at hz
      obtain ⟨x, hx, f, hf, h⟩ := hz
      rw [one_ok e d h, ih _ (hops _ (by simp)) (lt_trans (hops _ (by simp)) hn) hx]
      simp [hf, single, List.zipIdx]
    · simp [Option.bind_eq_some_iff] at hz
      obtain ⟨x, hx, y, hy, f, hf, h⟩ := hz
      have ha := hops _ (List.mem_cons_self ..)
      have hb := hops _ (List.mem_cons_of_mem _ (List.mem_cons_self ..))
      rw [two_ok e d h, ih _ ha (lt_trans ha hn) hx, ih _ hb (lt_trans hb hn) hy]
      simp [hf, double, List.zipIdx]
    · simp [Option.bind_eq_some_iff] at hz
      obtain ⟨x, hx, y, hy, rfl⟩ := hz
      have ha := hops _ (List.mem_cons_self ..)
      have hb := hops _ (List.mem_cons_of_mem _ (List.mem_cons_self ..))
      simp [reduced_ok, times_ok, ih _ ha (lt_trans ha hn) hx, ih _ hb (lt_trans hb hn) hy,
        reduce, leaveOut, prodList, double, Fn.apply, Fn.partial, mul_comm]
    · split at hz <;> rename_i hv <;> simp [hv] at hz ⊢
      obtain ⟨x, hx, rfl⟩ := hz
      have ha := hops _ (List.mem_cons_self ..)
      simp only [reduced_ok, ih _ ha (lt_trans ha hn) hx]
      rename_i how
      cases how <;> rfl
    · contradiction

theorem equivalent_sound {a b : Valued} (h : equivalent a b = true)
    (ha : a.evaluable) (hb : b.evaluable) (env : Env ℝ) :
    a.eval env = b.eval env ∧ ∀ dy, Reads dy (· ∈ a.labelsOf a.term.root) →
      a.vjp env dy = b.vjp env dy := by
  simp only [equivalent, Bool.and_eq_true, beq_iff_eq, compareForms, ShareCommon.shareCommon'] at h
  obtain ⟨hl, h⟩ := h
  split at h
  · rename_i x y hpair
    obtain ⟨hx, hy⟩ := Prod.mk.inj hpair
    have he : x = y := @of_decide_eq_true _ (same x y) h
    subst y
    have H (d : Dir) := Prod.mk.inj ((canonical_ok env d a ha (a.evaluable_root ha) hx).symm.trans
      (canonical_ok env d b hb (b.evaluable_root hb) hy))
    refine ⟨(H (Dir.single 0 [])).1, fun dy hd => ?_⟩
    funext d
    rw [a.vjp_eq ha env hd, b.vjp_eq hb env (hl ▸ hd), hl, (H d).2]
  · contradiction

end
end TensorEngine.Core.Term.Canonical
