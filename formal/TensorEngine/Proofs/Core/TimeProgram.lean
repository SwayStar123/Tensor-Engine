/- Real semantics of the executable schedule instructions. No limit theorem or response law is inferred
   from the exponent algebra: these are precisely the inputs to the two matching rows. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.Linarith
import TensorEngine.Core.TimeProgram
import TensorEngine.Proofs.Core.Replay

namespace TensorEngine.Core.Time.Program

open TensorEngine.Rules TensorEngine.Rules.Exp Forms

/-- K = D / B, the inverse of the program's horizon. -/
def K := steps [("tokens", 1)] [("batch", 1)]

private theorem K_eq : K = Exp.neg H := by
  apply eq_of_canon (e := K) (g := Exp.neg H) (canon_build _ _) (canon_build _ _)
  intro k
  change (Exp.sub [("tokens", 1)] [("batch", 1)]).get k = _
  rw [get_sub, get_neg, H, get_sub, neg_sub]

/-- Both rows for a joint match, only the drift row when no covariance is imposed. -/
def Meets (m : Exp) (cov : Option Exp) (d x : Exp) : Prop :=
  ∀ (A : Finset String) (w : String → ℝ) (N : ℝ), 0 < N →
    let scale := fun e => N ^ val A w e
    scale K * scale x * scale m = scale d ∧ ∀ c ∈ cov, scale K * scale x ^ 2 * scale c = scale d ^ 2

private theorem get_plus (x y : Exp) (a : String) : (x + y).get a = x.get a + y.get a := get_add x y a
private theorem get_minus (x y : Exp) (a : String) : (x - y).get a = x.get a - y.get a := get_sub x y a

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

theorem rows_feasible (m : Exp) (cov : Option Exp) (d : Exp) :
    (∃ x, Canon x ∧ Meets m cov d x) ↔ ∀ c ∈ cov, fixed_matching m c = H := by
  constructor
  · rintro ⟨x, hx, hr⟩
    exact ((row_eq m cov d x hx).mp hr).2
  · intro h
    have hc : Canon (horizon_response H m d []) := canon_build _ _
    exact ⟨_, hc, (row_eq m cov d _ hc).mpr ⟨rfl, h⟩⟩

/-- The matching test cancels the filter and readout at the weak force. For a linear readout the covariance
    itself is independent of the squared-weight ratio. -/
theorem readout_matching (mean b k v u : Exp) (q : Rat) :
    let f := filtered_noise b v + k
    ∀ a, (fixed_matching (fixed_mean_response mean k f u) (fixed_integrated_covariance u v)).get a =
      (fixed_matching mean (Exp.smul 2 b)).get a ∧
    (fixed_integrated_covariance (read f b (1, q)) v).get a = (Exp.smul 2 (Exp.smul (1 + q) b + k)).get a := by
  intro f a
  simp only [fixed_matching, fixed_mean_response, fixed_integrated_covariance, read, transform_response,
    f, filtered_noise, get_smul, get_plus, get_minus]
  constructor <;> ring

/-- The asserted shift acts on the baseline, without changing its other powers. -/
theorem duration_shift (m d shift : Exp) (A : Finset String) (w : String → ℝ) :
    val A w (horizon_response H m d shift) = val A w (horizon_response H m d []) + val A w shift := by
  change val A w (Exp.add (H - m + d) shift) = val A w (Exp.add (H - m + d) one) + val A w shift
  rw [val_add, val_add, val_one, add_zero]

/-- Every duration shift cancels out of the product lr · wd. -/
theorem decay_rows (d t m shift : Exp) (A : Finset String) (w : String → ℝ) (N : ℝ) (hN : 0 < N) :
    let lr := horizon_response H m d shift
    N ^ val A w lr * N ^ val A w (decay d t lr) = N ^ val A w H * (N ^ val A w d / N ^ val A w t) := by
  intro lr
  rw [← Real.rpow_sub hN, ← Real.rpow_add hN, ← Real.rpow_add hN]
  apply congrArg (fun t : ℝ => N ^ t)
  have s (x y : Exp) : val A w (x - y) = val A w x - val A w y := val_sub _ _ _ _
  have a (x y : Exp) : val A w (x + y) = val A w x + val A w y := val_add _ _ _ _
  simp only [decay, decay_displacement, s, a]
  ring

def LeastOnRays (xs : List Exp) (x : Exp) : Prop :=
  x ∈ xs ∧ ∀ y ∈ xs, ∀ (A : Finset String) (w : String → ℝ), (∀ a, 0 ≤ w a) → val A w x ≤ val A w y

/-- The co-scaled eps is a damped scale least on every ray, or no damped scale is. -/
theorem eps_least (xs : List Exp) :
    match least xs with
    | .ok x => LeastOnRays xs x
    | .error e => e = .damping xs ∧ ¬∃ x, LeastOnRays xs x := by
  unfold least
  cases h : xs.find? (fun x => xs.all (x.le ·)) with
  | some x =>
    refine ⟨List.mem_of_find?_eq_some h, ?_⟩
    intro y hy A w hw
    have all := List.find?_some h
    exact val_mono A w hw ((le_true_iff x y).mp (List.all_eq_true.mp all y hy))
  | none =>
    refine ⟨rfl, ?_⟩
    rintro ⟨x, hx, hr⟩
    have no := List.find?_eq_none.mp h x hx
    apply no
    apply List.all_eq_true.mpr
    intro y hy
    apply (le_true_iff x y).mpr
    intro a
    have hv := hr y hy {a} (fun _ => 1) (fun _ => zero_le_one)
    simpa [val] using hv

theorem class_is_pattern (m : Memory) (c : Clocks) :
    valid m c = true ↔
      (m = .fixed ∧ c.first = .zero ∧ c.second = .zero) ∨
      (m = .hybrid ∧ c.first = .zero ∧ c.second ≠ .zero) ∨
      (m = .slow ∧ c.first ≠ .zero ∧ c.second ≠ .zero) := by
  cases m <;> simp [valid, show (Memory.fixed != .slow) = true by decide,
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

private theorem applies (i : Input) (v : Option Exp) (p : Rat) (l : Limit) :
    Applies i v p l ↔ limit i v p = l := by
  have fast : (v.any (· != H) && !(p == 1 && i.clocks.first == .zero)) = true ↔
      (∃ x, v = some x ∧ x ≠ H) ∧ ¬(p = 1 ∧ i.clocks.first = .zero) := by
    cases v <;> simp [imp_iff_not_or]
  unfold limit
  simp only [fast, bne_iff_ne]
  split_ifs <;> cases l <;> simp_all [Applies]

/-- The selected row is the unique applicable one. Every actual lr on a gated row has a positive gate answer. -/
theorem limit_total (i : Input) :
    (∀ v p, ∃! l, Applies i v p l) ∧
    ((schedule i).lr.isOk → ∃ r, prepare i = .ok r ∧ Applies i r.v r.g.1 (r.limitOf i) ∧
      (gated i (r.limitOf i) → (r.check i).1 = .derived ∨ (r.check i).1 = .declared)) := by
  constructor
  · intro v p
    exact ⟨limit i v p, (applies ..).mpr rfl, fun _ h => ((applies ..).mp h).symm⟩
  · intro h
    cases hp : prepare i with
    | error e =>
      obtain ⟨_, _, _⟩ := e
      simp [schedule, hp, refuse, output, Except.isOk, Except.toBool] at h
    | ok r =>
      refine ⟨r, rfl, (applies ..).mpr rfl, ?_⟩
      intro hg
      cases he : r.check i with
      | mk answer ps =>
        cases answer <;> simp
        simp [schedule, hp, issue, hg, he, refuse, output, Except.isOk, Except.toBool] at h

end TensorEngine.Core.Time.Program
