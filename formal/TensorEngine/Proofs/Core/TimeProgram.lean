/- Real semantics of the executable schedule instructions. No limit theorem or response law is inferred
   from the exponent algebra: these are precisely the inputs to the two matching rows. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import TensorEngine.Core.TimeProgram
import TensorEngine.Proofs.Core.Replay
import TensorEngine.Proofs.Core.TimeUnits

namespace TensorEngine.Core.Time.Program

open TensorEngine.Rules TensorEngine.Rules.Exp Forms

/-- K = D / B, the inverse of the program's horizon. -/
def K := steps [("tokens", 1)] [("batch", 1)]

private theorem K_eq : K = Exp.neg H := by
  apply eq_of_canon (e := K) (g := Exp.neg H) (canon_build _ _) (canon_build _ _)
  intro k
  change K.get k = (Exp.neg (Exp.neg K)).get k
  rw [get_neg, get_neg, neg_neg]

/-- Both rows for a joint match, only the drift row when no covariance is imposed. -/
def Meets (m : Exp) (cov : Option Exp) (d x : Exp) : Prop :=
  ∀ (A : Finset String) (w : String → ℝ) (N : ℝ), 0 < N →
    let scale := fun e => N ^ val A w e
    scale K * scale x * scale m = scale d ∧ ∀ c ∈ cov, scale K * scale x ^ 2 * scale c = scale d ^ 2

theorem get_plus (x y : Exp) (a : String) : (x + y).get a = x.get a + y.get a := get_add x y a
theorem get_minus (x y : Exp) (a : String) : (x - y).get a = x.get a - y.get a := get_sub x y a

private theorem row_eq (m : Exp) (cov : Option Exp) (d x : Exp) (hx : Canon x) :
    Meets m cov d x ↔ x = horizon_response H m d [] ∧ ∀ c ∈ cov, fixed_matching m c = H := by
  constructor
  · intro h
    have coord (a : String) := h {a} (fun _ => 1) 2 (by norm_num)
    have inj {y z : ℝ} : (2:ℝ) ^ y = 2 ^ z ↔ y = z := (Real.rpow_right_inj (x := 2) (by norm_num) (by norm_num))
    have drift (a : String) : -H.get a + x.get a + m.get a = d.get a := by
      have hh := (coord a).1
      rw [← Real.rpow_add (by norm_num), ← Real.rpow_add (by norm_num), inj] at hh
      simp [K_eq, val] at hh
      exact_mod_cast hh
    constructor
    · apply eq_of_canon (g := horizon_response H m d []) hx (canon_build _ _)
      intro a
      simp only [horizon_response, get_plus, get_minus, get_nil]
      linarith [drift a]
    · intro c hc
      apply eq_of_canon (e := fixed_matching m c) (g := H) (canon_build _ _) (canon_build _ _)
      intro a
      have hh := (coord a).2 c hc
      simp only [sq, ← Real.rpow_add (by norm_num : (0:ℝ) < 2), inj, K_eq, val, Finset.sum_singleton,
        mul_one, get_neg] at hh
      have diff : -H.get a + (x.get a + x.get a) + c.get a = d.get a + d.get a := by exact_mod_cast hh
      simp only [fixed_matching, get_minus, get_smul]
      linarith [drift a]
  · rintro ⟨rfl, h⟩ A w N hN
    have a (x y : Exp) : val A w (x + y) = val A w x + val A w y := val_add _ _ _ _
    have s (x y : Exp) : val A w (x - y) = val A w x - val A w y := val_sub _ _ _ _
    have z : val A w [] = 0 := val_one _ _
    simp only [horizon_response, K_eq, val_neg, a, s, z, sq, ← Real.rpow_add hN]
    constructor
    · congr 1
      ring
    · intro c hc
      have h' := congrArg (val A w) (h c hc)
      norm_num [fixed_matching, s] at h'
      apply congrArg (fun t : ℝ => N ^ t)
      linarith

/-- The unique baseline lr is the one returned by the solver. A row refusal excludes every canonical lr. -/
theorem rows_iff (m : Exp) (cov : Option Exp) (d x : Exp) (hx : Canon x) :
    Meets m cov d x ↔ rows m cov d = .ok x := by
  rw [row_eq _ _ _ _ hx]
  have ok : cov.all (fixed_matching m · == H) = true ↔ ∀ c ∈ cov, fixed_matching m c = H := by
    simp [Option.all_eq_true]
  unfold rows
  split
  · rename_i h
    rw [and_iff_left (ok.mp h), Except.ok.injEq, eq_comm]
  · rename_i h
    exact iff_of_false (fun h' => h (ok.mpr h'.2)) (by simp)

def LeastOnRays (E : Exp) (xs : List Exp) (x : Exp) : Prop :=
  x ∈ xs ∧ ∀ y ∈ xs, ∀ (A : Finset String) (w : String → ℝ), "batch" ∈ A → "tokens" ∈ A →
    OnDomain A E w → val A w x ≤ val A w y

/-- The co-scaled eps is a damped scale least on every ray of the schedule's domain; refused, none is where the
    exposure moves neither batch nor tokens (on `OnDomain`; on the raw domain the refusal can be conservative). -/
theorem eps_least (E : Exp) (xs : List Exp) :
    match least E xs with
    | .ok x => LeastOnRays E xs x
    | .error e => e = .damping xs ∧ (Free E → ¬∃ x, LeastOnRays E xs x) := by
  unfold least
  cases h : xs.find? (fun x => xs.all (ownLe E x ·)) with
  | some x =>
    refine ⟨List.mem_of_find?_eq_some h, fun y hy A w hb ht hw => ?_⟩
    have all := List.find?_some h
    exact ownLe_val (List.all_eq_true.mp all y hy) hb ht hw
  | none =>
    refine ⟨rfl, fun hE ⟨x, hx, hr⟩ => ?_⟩
    exact List.find?_eq_none.mp h x hx (List.all_eq_true.mpr fun y hy => ownLe_exact hE (hr y hy))

theorem class_is_pattern (m : Memory) (c : Clocks) :
    valid m c = true ↔
      (m = .fixed ∧ c.first = .zero ∧ c.second = .zero) ∨
      (m = .hybrid ∧ c.first = .zero ∧ c.second ≠ .zero) ∨
      (m = .slow ∧ c.first ≠ .zero ∧ c.second ≠ .zero) := by
  cases m <;> simp [valid, fixedClocks, show (Memory.fixed != .slow) = true by decide,
    show (Memory.hybrid != .slow) = true by decide]

/-- Row descriptions, with each earlier row excluded. -/
def Applies (i : Input) (v : Option Exp) (p : Rat) (l : Limit) : Prop :=
  let fast := (∃ x, v = some x ∧ x ≠ H) ∧ ¬(p = 1 ∧ i.clocks.first = .zero)
  match l with
  | .fixed => i.fixed
  | .declared => ¬i.fixed ∧ i.declared
  | .fast => ¬i.fixed ∧ ¬i.declared ∧ fast
  | .slow => ¬i.fixed ∧ ¬i.declared ∧ ¬fast ∧ i.clocks.first ≠ .zero
  | .hybrid => ¬i.fixed ∧ ¬i.declared ∧ ¬fast ∧ i.clocks.first = .zero

theorem applies (i : Input) (v : Option Exp) (p : Rat) (l : Limit) :
    Applies i v p l ↔ limit i v p = l := by
  have fast : (v.any (· != H) && !(p == 1 && i.clocks.first == .zero)) = true ↔
      (∃ x, v = some x ∧ x ≠ H) ∧ ¬(p = 1 ∧ i.clocks.first = .zero) := by
    cases v <;> simp [imp_iff_not_or]
  unfold limit
  simp only [fast, bne_iff_ne]
  split_ifs <;> cases l <;> simp_all [Applies]

end TensorEngine.Core.Time.Program
