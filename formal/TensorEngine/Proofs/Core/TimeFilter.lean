/- Soundness of `Core/TimeFilter.lean`: on clocks g_i = c_i B^b K^s every order and sign `report` answers holds of the
   filter's executed weights, summed over a run of K steps, uniformly over the batch. With base gaps it holds at them;
   without, at every base gap in (0, 1). -/
import TensorEngine.Core.TimeFilter
import TensorEngine.Proofs.Core.TimeOrder

namespace TensorEngine.Core.Time

/-- p at real gaps. -/
noncomputable def Poly.eval (p : Poly) (g : ℝ × ℝ) : ℝ := (p.map fun m => (m.2 : ℝ) * g.1 ^ m.1.1 * g.2 ^ m.1.2).sum

noncomputable def Gaps.eval (f : Gaps) (g : ℝ × ℝ) : ℝ := f.num.eval g / f.den.eval g

/-- The gaps at batch B and K steps from base gaps `c`. -/
noncomputable def Clocks.gaps (k : Clocks) (c : ℝ × ℝ) (B K : ℝ) : ℝ × ℝ :=
  (c.1 * k.first.val B K, c.2 * k.second.val B K)

/-- The base gaps a reading speaks of: the given ones, else any in (0, 1). -/
def Clocks.Base (k : Clocks) (c : ℝ × ℝ) : Prop :=
  match k.base with
  | some g => c = ((g.1 : ℝ), (g.2 : ℝ)) ∧ 0 < c.1 ∧ 0 < c.2
  | none => 0 < c.1 ∧ c.1 < 1 ∧ 0 < c.2 ∧ c.2 < 1

/-- The weight of the gradient `n` steps back. -/
noncomputable def Filter.weight (f : Filter) (g : ℝ × ℝ) (n : ℕ) : ℝ :=
  match f.heads[n]? with
  | some h => h.eval g
  | none => (f.tails.map fun t => t.1.eval g * t.2.eval g ^ n).sum

/-- The filter's weight sum, or its squares', over a run of `n` steps. -/
noncomputable def Filter.run (f : Filter) (g : ℝ × ℝ) (p n : ℕ) : ℝ := ∑ i ∈ Finset.range n, f.weight g i ^ p

theorem Poly.signOnBox_pos {p : Poly} (h : p.signOnBox = .pos) {g : ℝ × ℝ} (h1 : 0 < g.1 ∧ g.1 < 1)
    (h2 : 0 < g.2 ∧ g.2 < 1) : 0 < p.eval g := sorry

theorem Poly.signOnBox_neg {p : Poly} (h : p.signOnBox = .neg) {g : ℝ × ℝ} (h1 : 0 < g.1 ∧ g.1 < 1)
    (h2 : 0 < g.2 ∧ g.2 < 1) : p.eval g < 0 := sorry

theorem Clocks.polyLead_reads {k : Clocks} {c : ℝ × ℝ} (hc : k.Base c) {p : Poly} {l : Lead}
    (h : k.polyLead p = .ok (some l)) : Reads (fun B K => p.eval (k.gaps c B K)) l := sorry

theorem Clocks.polyLead_zero {k : Clocks} {c : ℝ × ℝ} (hc : k.Base c) {p : Poly} (h : k.polyLead p = .ok none) :
    ∀ B > 0, ∀ K > 0, p.eval (k.gaps c B K) = 0 := sorry

theorem Clocks.lead_reads {k : Clocks} {c : ℝ × ℝ} (hc : k.Base c) {f : Gaps} {l : Lead}
    (h : k.lead f = .ok (some l)) : Reads (fun B K => f.eval (k.gaps c B K)) l := sorry

/-- A run of K steps: `P` at every batch B ≥ 1 and every step count from some K₀ on. -/
def LateRun (P : ℝ → ℕ → Prop) : Prop := ∃ K₀ : ℕ, ∀ B ≥ 1, ∀ K ≥ K₀, P B K

/-- `Reads` along whole step counts. -/
def ReadsRun (f : ℝ → ℕ → ℝ) (l : Lead) : Prop := ∃ F : ℝ → ℝ → ℝ, Reads F l ∧ LateRun fun B K => f B K = F B K

namespace Filter

variable {k : Clocks} {c : ℝ × ℝ} {f : Filter} {r : Report}

theorem report_total (hf : f.heads ≠ []) (hc : k.Base c) (h : report k f = .ok r) {l : Lead} (hl : r.total = .ok l) :
    ReadsRun (fun B K => f.run (k.gaps c B K) 1 K) l := sorry

theorem report_ratio (hf : f.heads ≠ []) (hc : k.Base c) (h : report k f = .ok r) {o : Order} (ho : r.ratio = .ok o) :
    ReadsRun (fun B K => f.run (k.gaps c B K) 2 K / f.run (k.gaps c B K) 1 K ^ 2) ⟨o, .pos⟩ := sorry

theorem report_nonneg (hf : f.heads ≠ []) (hc : k.Base c) (h : report k f = .ok r) (hn : r.nonneg = some true) :
    Late fun B K => ∀ n, 0 ≤ f.weight (k.gaps c B K) n := sorry

/-- Tails whose coefficient is not zero: each flagged moving has its gap vanish as the steps grow, each flagged not has
    it bounded below. -/
theorem report_moves (hf : f.heads ≠ []) (hc : k.Base c) (h : report k f = .ok r) :
    List.Forall₂ (fun t m => (m = some true → ∀ ε : ℝ, ε > 0 → Late fun B K => |1 - t.2.eval (k.gaps c B K)| ≤ ε) ∧
        (m = some false → ∃ a : ℝ, a > 0 ∧ Late fun B K => a ≤ 1 - t.2.eval (k.gaps c B K)))
      (f.tails.filter fun t => k.lead t.1 matches .ok (some _)) r.moves := sorry

end Filter

end TensorEngine.Core.Time
