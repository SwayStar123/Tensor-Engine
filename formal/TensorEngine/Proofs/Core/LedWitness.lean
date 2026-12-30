/- A one-op witness at the row-model boundary of ScaleAt.realizes. Supply the replay
   of y = α x at a unit graph input: α has exponent −1, while the LP allows F[y] = 0.
   The claims here concern these concrete rows, not their generation by the parser. -/
import TensorEngine.Proofs.Core.LedScale

namespace TensorEngine.Core.Cert

open TensorEngine.Solver

private def leaf : GOp :=
  { ins := ["x"], encs := ["dense"], out := "y", stream := none, param := none, factor := some none,
    budget := [], unit := false, mapped := false, split := false, zero := false, prog := none, draw := false,
    unknown := false, psum := false, odd := [], carry := [], blocks := [], regroup := [], sums := [], joint := [],
    addends := false, joins := false, overlap := {}, loss := false, sends := [false], csum := false, osum := false,
    live := false, ignored := false, cut := [], fields := [("kind", "scale"), ("oname", "y"), ("insizes", "1")] }

private def demo : Cert :=
  { graph := [], ops := [leaf], vars := #[("alpha", "y"), ("F", "y")], axis := "width",
    lp := ⟨[], [], 0, [], [-1, 0], [], [], [], []⟩, whys := [],
    calls := #[⟨0, "forward", [("channel", "shared"), ("xs", "1")]⟩],
    assume := [("aa", "aligned")], stated := ["multiplier scale bounds"], decided := [], decidedOps := [] }

private def alpha : Row := ⟨[(0, 1)], 0⟩
private def rs : List Replay :=
  [.ok { op := 0, channel := "forward", terms := [([("$0", 1)], [("$0", 1)])], effects := {}, claims := ["gain_forward"],
         used := ["gain_forward"], frag := true, attained := true, premises := [], upperOn := .ok [], regimes := [], over := [] }]

private def ex : List (String × Exact) := [("y", .ok (some ([[("$0", 1)]], ["multiplier scale bounds"])))]

private theorem xs : "1".splitOn ";" = ["1"] := by
  simp only [String.splitOn]
  split
  · rfl
  rw [String.splitOnAux]
  simp only [show String.Pos.Raw.atEnd "1" 0 = false from by decide,
    show (String.Pos.Raw.get "1" 0 == String.Pos.Raw.get ";" 0) = false from by decide,
    show String.Pos.Raw.unoffsetBy (0 : String.Pos.Raw) 0 = 0 from by decide, Bool.false_eq_true, ite_false,
    show String.Pos.Raw.next "1" 0 = ⟨1⟩ from by decide]
  rw [String.splitOnAux]
  simp [show String.Pos.Raw.atEnd "1" ⟨1⟩ = true from by decide]
  rfl

private theorem calls : recipeCalls demo "F" 0 "forward" = [0] := by
  have h : Rules.Protocol.parseList "1" = .ok [[]] := by
    unfold Rules.Protocol.parseList
    rw [xs]
    rfl
  change List.filter _ [0] = [0]
  have hc : recipeCall demo "F" 0 "forward" 0 = true := by
    have hxs : Rules.Protocol.list [("channel", "shared"), ("xs", "1")] "xs" = .ok [[]] := h
    simp only [recipeCall, show demo.calls[0]? = some ⟨0, "forward", [("channel", "shared"), ("xs", "1")]⟩ from rfl, hxs]
    rfl
  simp [hc]

private theorem leaf_terms (b : Bool) : forwardTerms demo rs 0 leaf b = .ok [(alpha, alpha)] := by
  unfold forwardTerms
  rw [calls]
  cases b <;> rfl

private theorem exact_val : formsValue demo [[("$0", 1)]] = some (-1) := by
  change some (residual alpha demo.lp.at) = _
  simp [residual, alpha, Solver.eval, demo, Certificate.at]

private theorem at_leaf {j : ℕ} {g : GOp} (h : demo.ops[j]? = some g) : j = 0 ∧ g = leaf := by
  cases j <;> simp [demo] at h ⊢
  exact h.symm

private def power (t : String) : ℚ := if t = "y" then -1 else 0

private theorem peak (f : ℕ → ℚ) (hf : f 0 = -1) : valueAt f (alpha, alpha) = -1 := by
  simp [valueAt, residual, alpha, Solver.eval, hf]

private theorem realize : RowLaws demo rs ex "y" power := by
  have v := peak (rowPoint demo power) rfl
  constructor
  · intro j g b ts _ hg ht
    obtain ⟨rfl, rfl⟩ := at_leaf hg
    rw [leaf_terms] at ht
    cases ht
    exact ⟨_, List.mem_singleton_self _, v.ge⟩
  · intro j g ts _ hg ht p hp
    obtain ⟨rfl, rfl⟩ := at_leaf hg
    rw [leaf_terms] at ht
    cases ht
    rw [List.mem_singleton.mp hp]
    exact v.le
  · intro t fs ps q _ hx hv
    simp only [ex, List.lookup_cons, List.lookup_nil] at hx
    split at hx
    · next h =>
      cases hx
      rw [exact_val] at hv
      cases hv
      rw [beq_iff_eq.mp h]
      exact le_rfl
    · cases hx
  · intro j g v _ hg ha
    obtain ⟨rfl, rfl⟩ := at_leaf hg
    cases ha

private theorem scaled : (scales demo rs ex).lookup "y" = some (.ok (-1)) := by
  have ht (b : Bool) : termsValue demo rs [] [] 0 leaf b = .ok (-1) := by
    unfold termsValue
    rw [leaf_terms]
    have hv := peak (scalePoint demo []) rfl
    have hm := peak (upperPoint demo [] []) rfl
    simp [termsPeak, bind, Except.bind, hv, hm, show knownTerm demo [] (alpha, alpha) = true from rfl,
      show monotone demo [] [] (alpha, alpha) = true from rfl]
    rfl
  change some (scaleOf demo rs ex [] [] 0 leaf) = _
  unfold scaleOf exactScale formScale
  rw [show ex.lookup leaf.out = some (.ok (some ([[("$0", 1)]], ["multiplier scale bounds"]))) from rfl]
  simp [exact_val, ht, bind, Option.bind, Except.toOption, guard]
  rfl

/-- All local row laws hold with a successful scale strictly below the LP coordinate. -/
theorem rowLaws_witness :
    ∃ c rs ex x T i, RowLaws c rs ex x T ∧ c.vars[i]? = some ("F", x) ∧
      (scales c rs ex).lookup x = some (.ok (T x)) ∧ T x < c.lp.at i :=
  ⟨demo, rs, ex, "y", power, 1, realize, rfl, scaled, show (-1 : ℚ) < 0 by norm_num⟩

end TensorEngine.Core.Cert
