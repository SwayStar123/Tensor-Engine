/- Non-vacuity of the orthogonal-sum obligations (`Kinds/AddMore.lean`, `Kinds/Lerp.lean`) on the width ray: their
   inputs the all-ones tensor (`onesCert`) and `W_h1`'s fresh Gaussian output (`hidden`, a Gaussian mixture of
   source `W_h1`, `linOut`), draws the coordinates of a source's block (`rowDraw`), so the independence and centring
   the obligations rest on are exercised, each certificate two-sided where claimed. -/
import TensorEngine.AbsInt.Kinds.Lerp
import TensorEngine.AbsInt.StepWitness
import TensorEngine.AbsInt.Witness

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory ProbabilityTheory

/-- `W_h1` on the all-ones input certifies `linOut`. -/
theorem linOut_certify : witnessNode.certify [onesCert] = some linOut := by
  have h1 : witnessNode.rule.rule [Exp.one] = some Exp.one := by decide +kernel
  have hs1 : witnessNode.stated = [] := by decide
  simp only [Node.certify, List.map_cons, List.map_nil, onesCert, h1, hs1, Option.map_some]
  norm_num [Cert.of, Node.fresh, Node.deps, FOp.deps, FOp.fresh, FOp.src, drawOf, drawTable, List.lookup, Cert.m4e,
    Mlp2.linear, GOp.toFOp, List.eraseDups_cons, List.eraseDups_nil, witnessNode, Pre.linearκ, Pre.linearLaw,
    witnessConsts, linOut]

/-- `W_h1`'s output lies within `linOut`: two-sided `[1, 2]`, a Gaussian mixture, a function of `W_h1`
    (`linear_init_kindSound`). -/
theorem linOut_conc (asm : String → Prop) : ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries wdim hidden linOut :=
  linear_init_kindSound witnessConsts true wA (fun _ => 1) (fun _ => zero_le_one) asm witnessSrc witnessNode
    gaussianEntries ⟨[wdim], [fun _ _ _ => 1]⟩ wdim rfl (freshGaussianLinear_witness asm).1 [onesCert] linOut
    (.cons (onesCert_conc asm _) .nil) rfl linOut_certify

/-- A witness draw: `N ω (row N, j)`, iid N(0, N²) entries. -/
def rowDraw (row : ℝ → ℕ) : ℝ → (ℕ × ℕ → ℝ) → ℕ → ℝ := fun N ω j => N * ω (row N, j)

theorem rowDraw_entry (row : ℝ → ℕ) (N : ℝ) (j : ℕ) :
    MemLp (fun ω => rowDraw row N ω j) 2 gaussianEntries ∧ ∫ ω, rowDraw row N ω j ∂gaussianEntries = 0 ∧
      ∫ ω, rowDraw row N ω j ^ 2 ∂gaussianEntries = N ^ 2 := by
  obtain ⟨h1, -, h3⟩ := gaussian_scaled_row (n := 1) (fun _ => (row N, j)) (fun a b _ => Subsingleton.elim a b) N
  refine ⟨h1 0, ?_, h3 0⟩
  simp only [rowDraw]
  rw [integral_const_mul, (coord_hasLaw (row N, j)).integral_eq, integral_id_gaussianReal, mul_zero]

/-- A draw of row `row N` in source `p`'s block is a mean-zero draw of `p`. -/
theorem rowDraw_meanZero {p : String} {row : ℝ → ℕ} (h : ∀ N : ℝ, 1 ≤ N → ∀ j, (row N, j) ∈ witnessBlocks p N) :
    MeanZeroDraw witnessSrc gaussianEntries p wdim (rowDraw row) := fun N hN =>
  ⟨measurable_vec fun l => (measurable_coordSigma (h N hN l)).const_mul _,
    fun j _ => ⟨(rowDraw_entry row N j).1, (rowDraw_entry row N j).2.1⟩⟩

/-- The row `⌈N⌉` lies in `W_h2`'s block. -/
theorem ceil_row_w2 (N : ℝ) (hN : 1 ≤ N) (j : ℕ) : (⌈N⌉₊, j) ∈ witnessBlocks "W_h2" N := by
  have := ceil_ne_zero hN
  simp only [witnessBlocks, String.reduceEq, ↓reduceIte, Set.mem_ofPred_eq]
  omega

/-- A draw's expected mean square: `N²` on `⌈N⌉` entries. -/
theorem rowDraw_ems (row : ℝ → ℕ) {N : ℝ} (hN : 1 ≤ N) :
    ∫ ω, ms ⌈N⌉₊ (rowDraw row N ω) ∂gaussianEntries = N ^ (2 * val wA (fun _ => 1) (Mlp2.width 1)) := by
  have hB := (ms_integral (μ := gaussianEntries) (d := ⌈N⌉₊) (v := rowDraw row N)
    fun j _ => (rowDraw_entry row N j).1.integrable_sq).2
  simp only [fun j => (rowDraw_entry row N j).2.2, Finset.sum_const, Finset.card_range, nsmul_eq_mul] at hB
  rw [hB, mul_div_cancel_left₀ _ (Nat.cast_ne_zero.mpr (ceil_ne_zero hN)), val_wwidth, ← Real.rpow_natCast]
  norm_num

theorem le_one_self : Exp.le Exp.one Exp.one = true := by decide
theorem le_width_one : Exp.le Exp.one (Mlp2.width 1) = true := by decide
theorem not_le_width_one : Exp.le (Mlp2.width 1) Exp.one = false := by decide
theorem le_width_self : Exp.le (Mlp2.width 1) (Mlp2.width 1) = true := by decide

/-! ### `add` -/

/-- The witness node: `add` of tensors 0 and 1 with the orthogonal constants. -/
noncomputable def addOrthWitness : Node WΩ :=
  { op := ⟨{ kind := "add" }, [0, 1], none, {}⟩
    exec := addExec
    κ := addOrthκ wA (fun _ => 1)
    law := addLaw }

/-- **`Pre.addOrthogonal` is satisfiable with the orthogonal branch firing**: ones plus `W_h1`'s Gaussian output
    (disjoint sources, a centred mixture) hold two-sided `(1; 2, 3)`: hi = hi_a + hi_b (`addκ` gives 6). -/
theorem add_orth_witness (asm : String → Prop) :
    let ins : Inputs WΩ := ⟨[wdim, wdim], [fun _ _ _ => 1, hidden]⟩
    Pre.addOrthogonal wA (fun _ => 1) asm witnessSrc addOrthWitness gaussianEntries ins wdim ∧
      List.Forall₂ (fun t c => ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries t.1 t.2 c)
        (ins.dims.zip ins.vals) [onesCert, linOut] ∧
      ∃ c, addOrthWitness.certify [onesCert, linOut] = some c ∧ c.hi = 3 ∧ c.lo = some 2 := by
  intro ins
  refine ⟨⟨_, _, rfl, rfl, rfl, rfl, rfl, rfl, witnessSrc_sources, inferInstance⟩,
    .cons (onesCert_conc asm _) (.cons (linOut_conc asm) .nil), ?_⟩
  obtain ⟨m, hrule⟩ := Option.isSome_iff_exists.mp
    (show (addOrthWitness.rule.rule [Exp.one, Exp.one]).isSome = true by decide +kernel)
  have hf : addOrthWitness.fresh [onesCert, linOut] = true := by decide
  have hmap : [onesCert, linOut].map (·.exp) = [Exp.one, Exp.one] := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte]; rw [hmap, hrule]; rfl, ?_⟩
  simp [Cert.of, addOrthWitness, addOrthκ, Cert.orth, termsκ, termsLo, termsDom, Cert.term, le_one_self, onesCert,
    linOut]
  norm_num

/-! ### `offset` -/

/-- The witness node: `offset` of tensor 0 by the table of ones. -/
noncomputable def offsetWitness : Node WΩ :=
  { op := ⟨{ kind := "offset" }, [0], none, {}⟩
    exec := offsetExec fun _ _ => 1
    κ := offsetκ wA (fun _ => 1) 1 1 1
    law := fun _ => {} }

/-- **`Pre.offsetCentered` is satisfiable with the centred branch firing**: `W_h1`'s Gaussian output (a centred
    mixture) offset by ones holds two-sided `(1; 2, 3)`: hi = hi_x + cHi, lo = lo_x + cLo. -/
theorem offset_witness (asm : String → Prop) :
    let ins : Inputs WΩ := ⟨[wdim], [hidden]⟩
    Pre.offsetCentered (fun _ _ => 1) 1 1 1 wA (fun _ => 1) asm witnessSrc offsetWitness gaussianEntries ins wdim ∧
      List.Forall₂ (fun t c => ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries t.1 t.2 c)
        (ins.dims.zip ins.vals) [linOut] ∧
      ∃ c, offsetWitness.certify [linOut] = some c ∧ c.hi = 3 ∧ c.lo = some 2 := by
  intro ins
  refine ⟨⟨_, rfl, rfl, rfl, rfl, rfl, rfl, inferInstance, one_pos, fun N hN _ => by
    rw [ms_const (ceil_ne_zero hN)]
    norm_num⟩, .cons (linOut_conc asm) .nil, ?_⟩
  obtain ⟨m, hrule⟩ := Option.isSome_iff_exists.mp
    (show (offsetWitness.rule.rule [Exp.one]).isSome = true by decide)
  have hf : offsetWitness.fresh [linOut] = true := by decide
  have hmap : [linOut].map (·.exp) = [Exp.one] := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte]; rw [hmap, hrule]; rfl, ?_⟩
  simp [Cert.of, offsetWitness, offsetκ, termsκ, termsLo, termsDom, Cert.term, tableCert, le_one_self, linOut]
  norm_num

/-! ### `bias` -/

/-- The witness node: `bias` of tensor 0 by row 0 of `W_h1`'s block, the parameter `W_h1` of random part width¹. -/
noncomputable def biasWitness : Node WΩ :=
  { op := ⟨{ kind := "bias", paramName := some "W_h1" }, [0], some ⟨some (Mlp2.width 1), none, none⟩, {}⟩
    exec := biasExec (rowDraw fun _ => 0)
    κ := biasκ ⟨1, 1, 1⟩ (Mlp2.width 1)
    law := fun _ => {} }

/-- **`Pre.biasRandom` is satisfiable with a nonzero exponent**: ones plus iid N(0, N²) draws of the node's own
    source hold two-sided `(width¹; 1, 2)`, the draw's term dominant. -/
theorem bias_witness (asm : String → Prop) :
    let ins : Inputs WΩ := ⟨[wdim], [fun _ _ _ => 1]⟩
    Pre.biasRandom ⟨1, 1, 1⟩ wA (fun _ => 1) asm witnessSrc biasWitness gaussianEntries ins wdim ∧
      List.Forall₂ (fun t c => ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries t.1 t.2 c)
        (ins.dims.zip ins.vals) [onesCert] ∧
      ∃ c, biasWitness.certify [onesCert] = some c ∧ c.hi = 2 ∧ c.lo = some 1 := by
  intro ins
  refine ⟨⟨_, _, _, _, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, witnessSrc_sources, inferInstance, one_pos,
    rowDraw_meanZero fun N hN j => by simp [witnessBlocks]; linarith, fun N hN _ => ?_⟩,
    .cons (onesCert_conc asm witnessSrc) .nil, ?_⟩
  · rw [rowDraw_ems _ hN, one_mul]
    exact ⟨le_rfl, le_rfl⟩
  obtain ⟨m, hrule⟩ := Option.isSome_iff_exists.mp
    (show (biasWitness.rule.rule [Exp.one]).isSome = true by decide)
  have hf : biasWitness.fresh [onesCert] = true := by decide
  have hmap : [onesCert].map (·.exp) = [Exp.one] := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte]; rw [hmap, hrule]; rfl, ?_⟩
  simp [Cert.of, biasWitness, biasκ, termsκ, termsLo, termsDom, Cert.term, onesCert, le_width_one,
    not_le_width_one, le_width_self]
  norm_num

/-! ### `lerp` -/

theorem le_one_width_add : Exp.le Exp.one (Exp.add (Mlp2.width 1) Exp.one) = true := by decide +kernel
theorem not_le_width_add_one : Exp.le (Exp.add (Mlp2.width 1) Exp.one) Exp.one = false := by decide +kernel

/-- The witness node: `lerp` of tensors 0 and 1 by row `⌈N⌉` of `W_h2`'s block, the parameter `W_h2` of random part
    width¹. -/
noncomputable def lerpWitness : Node WΩ :=
  { op := ⟨{ kind := "lerp", paramName := some "W_h2" }, [0, 1], some ⟨some (Mlp2.width 1), none, none⟩, {}⟩
    exec := lerpExec (rowDraw fun N => ⌈N⌉₊)
    κ := lerpκ ⟨1, 1, 1⟩ (Mlp2.width 1)
    law := fun _ => {} }

/-- **`Pre.lerpOrthogonal` is satisfiable with the orthogonal branch firing and a nonzero exponent**: ones lerped
    towards `W_h1`'s Gaussian output (disjoint sources, a centred mixture) by iid N(0, N²) weights of the node's own
    source `W_h2` hold two-sided `(width¹; 2, 4)`: E ms = 1 + N² (1 + E ms(h)), both weighted terms dominant. -/
theorem lerp_witness (asm : String → Prop) :
    let ins : Inputs WΩ := ⟨[wdim, wdim], [fun _ _ _ => 1, hidden]⟩
    Pre.lerpOrthogonal ⟨1, 1, 1⟩ wA (fun _ => 1) asm witnessSrc lerpWitness gaussianEntries ins wdim ∧
      List.Forall₂ (fun t c => ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries t.1 t.2 c)
        (ins.dims.zip ins.vals) [onesCert, linOut] ∧
      ∃ c, lerpWitness.certify [onesCert, linOut] = some c ∧ c.hi = 4 ∧ c.lo = some 2 := by
  intro ins
  refine ⟨⟨_, _, _, _, _, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, witnessSrc_sources, inferInstance, one_pos,
    rowDraw_meanZero fun N hN j => ceil_row_w2 N hN j, fun N hN _ => ⟨Nat.ceil_pos.mpr (by linarith), fun j _ => ?_⟩⟩,
    .cons (onesCert_conc asm witnessSrc) (.cons (linOut_conc asm) .nil), ?_⟩
  · rw [(rowDraw_entry _ N j).2.2, val_wwidth, one_mul, ← Real.rpow_natCast]
    norm_num
  obtain ⟨m, hrule⟩ := Option.isSome_iff_exists.mp
    (show (lerpWitness.rule.rule [Exp.one, Exp.one]).isSome = true by decide)
  have hf : lerpWitness.fresh [onesCert, linOut] = true := by decide
  have hmap : [onesCert, linOut].map (·.exp) = [Exp.one, Exp.one] := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte]; rw [hmap, hrule]; rfl, ?_⟩
  have hself := (le_true_iff (Exp.add (Mlp2.width 1) Exp.one) _).mpr fun _ => le_rfl
  simp [Cert.of, lerpWitness, lerpκ, lerpTerms, Cert.orth, termsκ, termsLo, termsDom, Cert.term, onesCert, linOut,
    le_one_width_add, not_le_width_add_one, hself]
  norm_num

/-- The witness node: `lerp` of tensors 0 and 1 by the deterministic weight `N` (declared scale width¹). -/
noncomputable def lerpDetWitness : Node WΩ :=
  { op := ⟨{ kind := "lerp", paramName := some "W_h2" }, [0, 1], some ⟨some (Mlp2.width 1), none, none⟩, {}⟩
    exec := lerpExec fun N _ _ => N
    κ := lerpUpκ 1 1
    law := fun _ => {} }

/-- **`Pre.lerpDeterministic` is satisfiable with a nonzero exponent**: ones lerped towards `W_h1`'s Gaussian output
    by the weight `N` (w² = N²) hold `(width¹; 12)`, upper only: 3 (hi_a + hi_b + hi_a). -/
theorem lerpDet_witness (asm : String → Prop) :
    let ins : Inputs WΩ := ⟨[wdim, wdim], [fun _ _ _ => 1, hidden]⟩
    Pre.lerpDeterministic (fun N _ => N) 1 1 wA (fun _ => 1) asm witnessSrc lerpDetWitness gaussianEntries ins wdim ∧
      List.Forall₂ (fun t c => ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries t.1 t.2 c)
        (ins.dims.zip ins.vals) [onesCert, linOut] ∧
      ∃ c, lerpDetWitness.certify [onesCert, linOut] = some c ∧ c.exp = Mlp2.width 1 ∧ c.hi = 12 := by
  intro ins
  refine ⟨⟨_, _, _, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl, inferInstance, zero_le_one, fun N hN _ j _ => ?_⟩,
    .cons (onesCert_conc asm witnessSrc) (.cons (linOut_conc asm) .nil), ?_⟩
  · rw [val_wwidth, one_mul, ← Real.rpow_natCast]
    norm_num
  have hrule : lerpDetWitness.rule.rule [Exp.one, Exp.one] = some (Mlp2.width 1) := by decide +kernel
  have hf : lerpDetWitness.fresh [onesCert, linOut] = true := by decide
  have hmap : [onesCert, linOut].map (·.exp) = [Exp.one, Exp.one] := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte]; rw [hmap, hrule]; rfl, rfl, ?_⟩
  simp [Cert.of, lerpDetWitness, lerpUpκ, onesCert, linOut]
  norm_num

end TensorEngine.AbsInt
