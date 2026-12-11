import TensorEngine.Proofs.VardimRate.BetaStar.Model
import TensorEngine.Proofs.VardimRate.TransposeExponent

open Finset

namespace TensorEngine.VardimReal.BetaStar

/-- The causal graph with natural slot indices and heterogeneous degree labels. -/
structure Graph where
  reads : ℕ → Finset ℕ
  reverse : ℕ → Finset ℕ
  degree : ℕ → ℕ

/-- Per-slot hat supports, row degrees, and remainder degrees. -/
structure Budget where
  hs : Finset ℕ := ∅
  gs : Finset ℕ := ∅
  h : ℕ := 0
  g : ℕ := 0
  rh : ℕ := 0
  rg : ℕ := 0

namespace Graph

/-- Equations (4.1)–(4.5), using only earlier entries in the prefix. -/
def budgets (G : Graph) : ℕ → List Budget
  | 0 => []
  | t + 1 =>
    let pref := G.budgets t
    let atSlot (s : ℕ) : Budget := pref[s]?.getD { hs := ∅ }
    let rd := (G.reads t).filter (· < t)
    let rev := (G.reverse t).filter (· < t)
    let hs := rd.biUnion (fun s => (atSlot s).gs)
    let active := rev ∩ hs
    pref ++ [{
      hs := hs
      gs := insert t (active.biUnion (fun r => (atSlot r).hs))
      h := (G.degree t + 1) * rd.sup (fun s => (atSlot s).g)
      g := max 1 (active.sup (fun r => (atSlot r).h))
      rh := (G.degree t + 1) * rd.sup (fun s => (atSlot s).rg)
      rg := if rev = ∅ then 1 else max 1 (max (active.sup (fun r => (atSlot r).rh))
        ((rd.filter fun s => ((G.reverse s).filter (· < s)).Nonempty).sup (fun s => (atSlot s).rg)))
    }]

/-- Budget for one slot. -/
def budget (G : Graph) (t : ℕ) : Budget := (G.budgets (t + 1)).getLastD { hs := ∅ }

/-- Active opposite-orientation reads of formal hat coordinates. -/
def active (G : Graph) (t : ℕ) : Finset ℕ :=
  ((G.reverse t).filter (· < t)) ∩ (G.budget t).hs

/-- Monotone degrees at transposes. -/
def monotoneAtTransposes (G : Graph) (D : ℕ) : Bool :=
  (List.range D).all fun t => decide (G.reverse t = ∅) ||
    (List.range t).all fun k => decide (k ∉ G.reads t) || decide (G.reverse k = ∅) || decide ((G.budget k).g ≤ (G.budget t).g)

/-- An exact rational representation of (4.4), capped at one and skipping empty reads. -/
def rate (G : Graph) (D : ℕ) (tests : List (ℕ × Finset ℕ)) (remainder : Bool) : ℚ :=
  let d := fun t => if remainder then (G.budget t).rg else (G.budget t).g
  let hs := (List.range D).map fun t => if remainder then (G.budget t).rh else (G.budget t).h
  let obs := tests.map fun (q, r) => (q + 1) * r.sup d
  (obs.foldl (fun a m => if m = 0 then a else min a (2 / (m : ℚ)))
    (hs.foldl (fun a m => if m = 0 then a else min a (1 / (m : ℚ))) 1))

/-- The prefix array implements the support and degree recursions. -/
theorem budget_equations (G : Graph) (t : ℕ) :
    let rd := (G.reads t).filter (· < t)
    let rev := (G.reverse t).filter (· < t)
    let b := G.budget t
    b.hs = rd.biUnion (fun s => (G.budget s).gs) ∧
    b.gs = insert t ((G.active t).biUnion (fun r => (G.budget r).hs)) ∧
    b.h = (G.degree t + 1) * rd.sup (fun s => (G.budget s).g) ∧
    b.g = max 1 ((G.active t).sup (fun r => (G.budget r).h)) ∧
    b.rh = (G.degree t + 1) * rd.sup (fun s => (G.budget s).rg) ∧
    b.rg = (if rev = ∅ then 1 else max 1 (max ((G.active t).sup (fun r => (G.budget r).rh))
      ((rd.filter fun s => ((G.reverse s).filter (· < s)).Nonempty).sup (fun s => (G.budget s).rg)))) := by
  sorry

/-- The exact rational minimum is equivalent to its componentwise checks. -/
theorem rate_correct (G : Graph) (D : ℕ) (tests : List (ℕ × Finset ℕ)) (b : Bool) (a : ℚ) :
    a ≤ G.rate D tests b ↔
      a ≤ 1 ∧
      (∀ t < D, let h := if b then (G.budget t).rh else (G.budget t).h
                0 < h → a ≤ 1 / (h : ℚ)) ∧
      (∀ (q : ℕ) (r : Finset ℕ), (q, r) ∈ tests →
        let m := (q + 1) * r.sup (fun t => if b then (G.budget t).rg else (G.budget t).g)
        0 < m → a ≤ 2 / (m : ℚ)) := by
  sorry

/-- Under MDT the two degree calculations agree. -/
theorem monotone_budget (G : Graph) (D : ℕ)
    (hc : ∀ t < D, ∀ s ∈ G.reads t ∪ G.reverse t, s < t) (hm : G.monotoneAtTransposes D = true) :
    ∀ t < D, (G.budget t).g = (G.budget t).rg ∧ (G.budget t).h = (G.budget t).rh := by
  sorry

end Graph

/-- Uniform class caps, counting slots in the compact MatMul order (zero based). -/
theorem degree_ceiling (G : Graph) (p : ℕ) (hp : ∀ t, G.degree t ≤ p) (t : ℕ) :
    (G.budget t).g ≤ (p + 1) ^ (t / 2) ∧ (G.budget t).h ≤ (p + 1) ^ ((t + 1) / 2) := by
  sorry

/-- The degree arithmetic used for the normalized H error and the cross term (2.8)–(2.10). -/
theorem remainder_degree_slack (p D t s : ℕ) (hs : s < t) (ht : t < D) :
    (p + 1) * (p + 1) ^ (s / 2) ≤ (p + 1) ^ ((t + 1) / 2) ∧
    1 + p * (p + 1) ^ (s / 2) ≤ (p + 1) ^ ((t + 1) / 2) := by
  sorry

end TensorEngine.VardimReal.BetaStar
