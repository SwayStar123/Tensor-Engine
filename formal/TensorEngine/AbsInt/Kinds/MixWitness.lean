/- Non-vacuity of the mixing reads' init obligations (`Kinds/Mix.lean`, `Kinds/Sinkhorn.lean`) on the Gaussian
   witness space: pool, depth_read and attend over growing outputs with random weights (softmaxes of Gaussian logits
   or of the inputs themselves) on Gaussian values of exponent width¹, and sinkhorn over a growing batch of Gaussian
   logits, each certificate computed. -/
import TensorEngine.AbsInt.GaussInputs
import TensorEngine.AbsInt.Kinds.Softmax
import TensorEngine.AbsInt.Pre.Mix
import TensorEngine.AbsInt.Pre.Sinkhorn

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory Pre

/-- Pairs `2i, 2i + 1` over `i < n` cover `[0, 2n)`. -/
theorem sum_pairs (n : ℕ) (f : ℕ → ℝ) : ∑ i : Fin n, ∑ k : Fin 2, f (2 * i + k) = ∑ j ∈ Finset.range (2 * n), f j := by
  rw [Fin.sum_univ_eq_sum_range (fun i => ∑ k : Fin 2, f (2 * i + k))]
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, ih, show 2 * (n + 1) = 2 * n + 1 + 1 by ring, Finset.sum_range_succ,
      Finset.sum_range_succ, Fin.sum_univ_two]
    simp [add_assoc]

/-- Slots reading entries `2i, 2i + 1` of `x` over `i < n` load it twice its mean square over `2n` entries. -/
theorem pairs_load {n : ℕ} (hn : 0 < n) (x : ℕ → ℝ) :
    (∑ i : Fin n, ∑ k : Fin 2, x (2 * i + k) ^ 2) / n = 2 * ms (2 * n) x := by
  rw [sum_pairs n fun j => x j ^ 2, ms]
  have : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  push_cast
  field_simp

theorem two_ceil_pos {N : ℝ} (hN : 1 ≤ N) : 0 < 2 * ⌈N⌉₊ := Nat.mul_pos two_pos (wdim_pos hN)

/-- Pool's witness weights: output `i < ⌈N⌉`'s row softmax of the logits `2i, 2i + 1` (input 1). -/
noncomputable def poolWt : ℝ → WΩ → List (ℕ → ℝ) → ℕ → ℕ → ℝ := fun N _ xs i k =>
  if h : i < ⌈N⌉₊ ∧ k < 2 then Ops.softmaxRow (n := 2) (fun k' => xs.getD 1 0 (2 * i + k')) ⟨k, h.2⟩ else 0

/-- The pool witness node: `⌈N⌉` outputs, output `i` a window of 2 slots on values `2i, 2i + 1`, weights `poolWt`. -/
noncomputable def poolWitness : Node WΩ :=
  { op := ⟨{ kind := "pool", block := some Exp.one }, [0, 1], none, {}⟩
    exec := convexExec wdim (fun _ => 2) (fun _ i k => some (0, 2 * i + k)) poolWt
    κ := convexκ fun a => if a = 0 then 2 else 0 }

/-- **`Pre.poolFixed` is satisfiable with a nonzero exponent**: values iid N(0, N²) (width¹) pooled in windows of 2 by
    the softmax of independent Gaussian logits, within their certificates, and the run computes `(width¹; hi = 2)`. -/
theorem pool_witness (asm : String → Prop) :
    let ins : Inputs WΩ := ⟨[fun N => 2 * ⌈N⌉₊, fun N => 2 * ⌈N⌉₊], [gaussRow 0 fun N => N, gaussRow 1 fun _ => 1]⟩
    let cs : List Cert := [gaussRowCert (Mlp2.width 1), gaussRowCert one]
    Pre.poolFixed (fun a => if a = 0 then 2 else 0) wA (fun _ => 1) asm witnessSrc poolWitness gaussianEntries ins
        wdim ∧
      List.Forall₂ (fun t c => ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries t.1 t.2 c)
        (ins.dims.zip ins.vals) cs ∧
      ∃ c, poolWitness.certify cs = some c ∧ c.exp = Mlp2.width 1 ∧ c.hi = 2 := by
  intro ins cs
  refine ⟨⟨⟨fun _ => 2, fun _ i k => some (0, 2 * i + k), poolWt, ⟨rfl, rfl, fun a => by positivity, rfl, rfl, rfl,
    fun N hN => ⟨?_, fun xs => ?_⟩,
    ⟨fun l hl => by simp [poolWitness, FOp.src, drawOf, drawTable] at hl, fun N m hN hin _ i k => ?_⟩⟩,
    fun N _ ω i hi => ?_⟩, fun a ha => by simp [ha], rfl, Exp.one, rfl, by simp⟩,
    .cons (gaussRow_conc asm 0 (fun N _ => width_sq N) fun _ hN => two_ceil_pos hN)
      (.cons (gaussRow_conc asm 1 (fun N _ => by simp) fun _ hN => two_ceil_pos hN) .nil), ?_⟩
  pick_goal 4
  · refine ⟨fun k hk => ?_, ?_⟩
    · simp only [poolWt, hi, hk, and_self, dite_true]
      exact (Ops.softmaxRow_prob (by norm_num) _).1 _
    · simp only [poolWt, hi, Fin.is_lt, and_self, dite_true, Fin.eta]
      exact (Ops.softmaxRow_prob (by norm_num) _).2.le
  · intro i hi k hk a j h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h)
    refine ⟨by simp [ins], ?_⟩
    simp only [ins, List.getD_cons_zero]
    have : i < ⌈N⌉₊ := hi
    have : k < 2 := hk
    omega
  · simp only [slotVal, ins, List.length_cons, List.length_nil, Finset.sum_range_succ, Finset.sum_range_zero,
      List.getD_cons_zero, List.getD_cons_succ, ↓reduceIte, one_ne_zero, zero_mul, zero_add, add_zero]
    exact (pairs_load (wdim_pos hN) _).le
  · by_cases h : i < ⌈N⌉₊ ∧ k < 2
    · simp only [poolWt, h, and_self, dite_true, ins, List.map_cons, List.map_nil, List.getD_cons_succ,
        List.getD_cons_zero]
      have h1 := hin 1 (by simp [ins])
      simp only [ins, List.getD_cons_succ, List.getD_cons_zero] at h1
      exact measurable_softmaxRow (measurable_pi_iff.mpr fun k' =>
        (measurable_pi_apply (⟨2 * i + k', by omega⟩ : Fin (2 * ⌈N⌉₊))).comp h1) _
    · simp only [poolWt, h, dite_false]
      exact @measurable_const _ _ _ m _
  have hrule : poolWitness.rule.rule [Mlp2.width 1, Exp.one] = some (Mlp2.width 1) := by decide +kernel
  have hf : poolWitness.fresh cs = true := rfl
  have hmap : cs.map (·.exp) = [Mlp2.width 1, Exp.one] := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte]; rw [hmap, hrule]; rfl, rfl, ?_⟩
  simp [Cert.of, poolWitness, convexκ, cs, gaussRowCert]

/-- Depth read's witness weights: output `i < ⌈N⌉`'s softmax of entry `i` of its two inputs. -/
noncomputable def depthReadWt : ℝ → WΩ → List (ℕ → ℝ) → ℕ → ℕ → ℝ := fun N _ xs i k =>
  if h : i < ⌈N⌉₊ ∧ k < 2 then Ops.softmaxRow (n := 2) (fun k' => xs.getD k' 0 i) ⟨k, h.2⟩ else 0

/-- The depth read witness node: `⌈N⌉` outputs, output `i` reading entry `i` of the stack (one source) and of the
    partial with weights `depthReadWt`; no pseudo-query scale (`p = some ⟨none, none, none⟩`: the coherent branch). -/
noncomputable def depthReadWitness : Node WΩ :=
  { op := ⟨{ kind := "depth_read", stackDepth := some Exp.one, inputSizes := [Mlp2.width 1, Mlp2.width 1] },
      [0, 1], some ⟨none, none, none⟩, {}⟩
    exec := convexExec wdim (fun _ => 2) (fun _ i k => some (k, i)) depthReadWt
    κ := convexκ fun a => if a < 2 then 1 else 0 }

/-- **`Pre.depthReadFixed` is satisfiable with a nonzero exponent**: stack and partial iid N(0, N²) (width¹,
    independent), read by the softmax of their own entries, within their certificates, and the run computes
    `(width¹; hi = 2)`. -/
theorem depthRead_witness (asm : String → Prop) :
    let ins : Inputs WΩ := ⟨[wdim, wdim], [gaussRow 0 fun N => N, gaussRow 1 fun N => N]⟩
    let cs : List Cert := [gaussRowCert (Mlp2.width 1), gaussRowCert (Mlp2.width 1)]
    Pre.depthReadFixed (fun a => if a < 2 then 1 else 0) wA (fun _ => 1) asm witnessSrc depthReadWitness
        gaussianEntries ins wdim ∧
      List.Forall₂ (fun t c => ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries t.1 t.2 c)
        (ins.dims.zip ins.vals) cs ∧
      ∃ c, depthReadWitness.certify cs = some c ∧ c.exp = Mlp2.width 1 ∧ c.hi = 2 := by
  intro ins cs
  refine ⟨⟨⟨fun _ => 2, fun _ i k => some (k, i), depthReadWt, ⟨rfl, rfl,
    fun a => by dsimp only; split_ifs <;> norm_num, rfl, rfl, rfl, fun N hN => ⟨?_, fun xs => ?_⟩,
    ⟨fun l hl => by simp [depthReadWitness, FOp.src, drawOf, drawTable] at hl, fun N m hN hin _ i k => ?_⟩⟩,
    fun N _ ω i hi => ⟨fun k hk => ?_, ?_⟩⟩, rfl, le_rfl, Exp.one, rfl, by simp⟩,
    .cons (gaussRow_conc asm 0 (fun N _ => width_sq N) fun _ hN => wdim_pos hN)
      (.cons (gaussRow_conc asm 1 (fun N _ => width_sq N) fun _ hN => wdim_pos hN) .nil), ?_⟩
  pick_goal 5
  pick_goal 5
  · simp only [depthReadWt, hi, hk, and_self, dite_true]
    exact (Ops.softmaxRow_prob (by norm_num) _).1 _
  · simp only [depthReadWt, hi, Fin.is_lt, and_self, dite_true, Fin.eta]
    exact (Ops.softmaxRow_prob (by norm_num) _).2.le
  · intro i hi k hk a j h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h)
    exact ⟨by simpa [ins] using hk, by interval_cases k <;> simpa [ins] using hi⟩
  · have h0 := pairs_load (n := 1) one_pos (fun _ => 0)
    simp only [slotVal, Fin.sum_univ_two, Finset.sum_add_distrib, add_div, Fin.val_zero, Fin.val_one, ms, ins,
      List.length_cons, List.length_nil, Finset.sum_range_succ, Finset.sum_range_zero, List.getD_cons_zero,
      List.getD_cons_succ, Fin.sum_univ_eq_sum_range (fun i => xs.getD 0 0 i ^ 2),
      Fin.sum_univ_eq_sum_range (fun i => xs.getD 1 0 i ^ 2)]
    norm_num
  · by_cases h : i < ⌈N⌉₊ ∧ k < 2
    · simp only [depthReadWt, h, and_self, dite_true]
      refine measurable_softmaxRow (measurable_pi_iff.mpr fun k' => ?_) _
      fin_cases k'
      · simpa [ins] using measurable_pi_iff.mp (hin 0 (by simp [ins])) ⟨i, by simpa [ins] using h.1⟩
      · simpa [ins] using measurable_pi_iff.mp (hin 1 (by simp [ins])) ⟨i, by simpa [ins] using h.1⟩
    · simp only [depthReadWt, h, dite_false]
      exact @measurable_const _ _ _ m _
  have hrule : depthReadWitness.rule.rule [Mlp2.width 1, Mlp2.width 1] = some (Mlp2.width 1) := by
    decide +kernel
  have hf : depthReadWitness.fresh cs = true := rfl
  have hmap : cs.map (·.exp) = [Mlp2.width 1, Mlp2.width 1] := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte]; rw [hmap, hrule]; rfl, rfl, ?_⟩
  simp [Cert.of, depthReadWitness, convexκ, cs, gaussRowCert, Finset.sum_range_succ]
  norm_num

/-- `⌈N⌉` rows of 2 keys, row-major: entry `k` of row `ρ` at `k + 2ρ`. -/
noncomputable def rowIx (N : ℝ) : Fin ⌈N⌉₊ × Fin 2 ≃ Fin (⌈N⌉₊ * 2) := finProdFinEquiv

/-- The witness rows' layout. -/
noncomputable def rowLayout : RowLayout := ixLayout wdim (fun _ => 2) (fun N => ⌈N⌉₊ * 2) rowIx

/-- The softmax witness node: `⌈N⌉` unmasked rows of 2 keys (keys of scale `N^0`), `cK = CK = 2`. -/
noncomputable def softmaxWitness : Node WΩ :=
  { op := ⟨{ kind := "softmax", keys := some Exp.one }, [0], none, {}⟩
    exec := softmaxExec wdim (fun _ => 2) (fun N => ⌈N⌉₊ * 2) rowIx fun _ _ => none
    κ := softmaxκ 2 2
    law := fun _ => { m4 := some (1 / 2), rows := some rowLayout } }

/-- The softmax witness's certificate: exponent 0, two-sided `(1/2, 1/4)`, entry fourth moment 1/2, the rows
    `rowLayout`, under the kind's stated spread attention, a function of the `input` draw. -/
noncomputable def probsCert : Cert :=
  ⟨Exp.one, 1 / 2, some (1 / 4), 1, ["spread attention"], { m4 := some (1 / 2), rows := some rowLayout },
    some ["input"]⟩

/-- **`Pre.softmaxFixed` is satisfiable, two-sided, on a growing batch**: `⌈N⌉` rows of 2 iid N(0, 1) logits within
    their certificate, and the run computes `probsCert` (hi = 1/2, lo = 1/4, the rows' layout). -/
theorem softmax_witness (asm : String → Prop) :
    Pre.softmaxFixed 2 2 wA (fun _ => 1) asm witnessSrc softmaxWitness gaussianEntries
        ⟨[fun N => ⌈N⌉₊ * 2], [gaussRow 1 fun _ => 1]⟩ (fun N => ⌈N⌉₊ * 2) ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries (fun N => ⌈N⌉₊ * 2) (gaussRow 1 fun _ => 1)
        (gaussRowCert one) ∧
      softmaxWitness.certify [gaussRowCert one] = some probsCert := by
  refine ⟨⟨gaussRow 1 fun _ => 1, wdim, fun _ => 2, rowIx, fun _ _ => none, Exp.one, rfl, rfl, rfl, rfl, by simp,
    by norm_num,
    fun N hN => ⟨wdim_pos hN, by norm_num, by norm_num⟩, inferInstance, rfl, rfl, rfl⟩,
    gaussRow_conc asm 1 (fun N _ => by simp) fun _ hN => Nat.mul_pos (wdim_pos hN) (by norm_num), ?_⟩
  have hrule : softmaxWitness.rule.rule [Exp.one] = some Exp.one := by decide +kernel
  have hf : softmaxWitness.fresh [gaussRowCert one] = true := rfl
  rw [Node.certify]
  simp only [hf, ↓reduceIte]
  rw [show [gaussRowCert one].map (·.exp) = [Exp.one] from rfl, hrule]
  norm_num [Cert.of, softmaxWitness, softmaxκ, probsCert, gaussRowCert, Node.stated, statedOf, statedTable,
    Node.deps, FOp.deps, FOp.src, drawOf, drawTable, List.lookup, List.eraseDups_cons, List.eraseDups_nil]

/-- The witness probabilities: the softmax witness's output on the logits `gaussRow 1 1`. -/
noncomputable def attnProbs (N : ℝ) (ω : WΩ) : ℕ → ℝ := softmaxWitness.exec N ω [gaussRow 1 (fun _ => 1) N ω]

/-- The attend witness node: `⌈N⌉` outputs, output `i` over 2 keys, key `k` reading value `2i + k` with probability
    entry `2i + k` (row `i` of `rowLayout`). -/
noncomputable def attendWitness : Node WΩ :=
  { op := ⟨{ kind := "attend", keys := some Exp.one }, [0, 1], none, {}⟩
    exec := convexExec wdim (fun _ => 2) (fun _ i k => some (1, 2 * i + k)) fun _ _ xs i k => xs.getD 0 0 (2 * i + k)
    κ := convexκ fun a => if a = 1 then 2 else 0
    missingFact := rowsMissing wdim (fun _ => 2) fun _ i k => 2 * i + k }

/-- **`Pre.attendFixed` is satisfiable with a nonzero exponent** (`CK = Cw = 2`): the softmax witness's rows of
    Gaussian logits (`attnProbs`, within the certificate its run computes) over values iid N(0, N²) (width¹, an
    independent row), the rows tied to attend's reads (no fact missing), and the run computes `(width¹; hi = 2)`. -/
theorem attend_witness (asm : String → Prop) :
    let ins : Inputs WΩ := ⟨[fun N => ⌈N⌉₊ * 2, fun N => 2 * ⌈N⌉₊], [attnProbs, gaussRow 0 fun N => N]⟩
    let cs : List Cert := [probsCert, gaussRowCert (Mlp2.width 1)]
    Pre.attendFixed 2 2 wA (fun _ => 1) asm witnessSrc attendWitness gaussianEntries ins wdim ∧
      List.Forall₂ (fun t c => ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries t.1 t.2 c)
        (ins.dims.zip ins.vals) cs ∧ attendWitness.missingFact cs = none ∧
      ∃ c, attendWitness.certify cs = some c ∧ c.exp = Mlp2.width 1 ∧ c.hi = 2 := by
  intro ins cs
  obtain ⟨hpre, hconc, hcert⟩ := softmax_witness asm
  have hprobs : ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries (fun N => ⌈N⌉₊ * 2) attnProbs probsCert :=
    softmax_kindSound 2 2 wA (fun _ => 1) (fun _ => zero_le_one) asm witnessSrc softmaxWitness gaussianEntries _ _ rfl
      hpre _ _ (.cons hconc .nil) rfl hcert
  have htie : RowsTie wdim (fun _ => 2) (fun _ i k => 2 * i + k) cs := ⟨probsCert, rowLayout, rfl, rfl,
    fun N _ => ⟨rfl, fun i hi => ⟨i, hi, fun k hk => by
      have hk1 : k ≤ 1 := Nat.lt_succ_iff.mp hk
      simp [rowLayout, ixLayout, rowIx, finProdFinEquiv, show i < ⌈N⌉₊ from hi, hk1]
      ring⟩⟩⟩
  refine ⟨⟨fun _ => 2, fun _ i k => some (1, 2 * i + k), fun _ i k => 2 * i + k, ⟨rfl, rfl,
    fun a => by dsimp only; split_ifs <;> norm_num, rfl, rfl, rfl, fun N hN => ⟨?_, fun xs => ?_⟩,
    ⟨fun l hl => by simp [attendWitness, FOp.src, drawOf, drawTable] at hl, fun N m _ hin _ i k => ?_⟩⟩, rfl,
    inferInstance, rfl, Exp.one, rfl, by simp, fun N hN => ⟨wdim_pos hN, by norm_num, fun x => ?_⟩⟩,
    .cons hprobs (.cons (gaussRow_conc asm 0 (fun N _ => width_sq N) fun _ hN => two_ceil_pos hN) .nil),
    by simp [attendWitness, rowsMissing, htie], ?_⟩
  · intro i hi k hk a j h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h)
    have : i < ⌈N⌉₊ := hi
    have : k < 2 := hk
    exact ⟨by simp [ins], by simp only [ins, List.getD_cons_succ, List.getD_cons_zero]; omega⟩
  · simp only [slotVal, ins, List.length_cons, List.length_nil, Finset.sum_range_succ, Finset.sum_range_zero,
      List.getD_cons_zero, List.getD_cons_succ, ↓reduceIte, zero_ne_one, zero_mul, zero_add]
    exact (pairs_load (wdim_pos hN) _).le
  · by_cases h : 2 * i + k < ⌈N⌉₊ * 2
    · simpa [ins] using measurable_pi_iff.mp (hin 0 (by simp [ins])) ⟨2 * i + k, h⟩
    · simp only [ins, List.map_cons, List.map_nil, List.getD_cons_zero, attnProbs, softmaxWitness, softmaxExec, h,
        dite_false]
      exact @measurable_const _ _ _ m _
  · simp only [ins, List.getD_cons_zero]
    rw [show ⌈N⌉₊ * 2 = 2 * ⌈N⌉₊ from Nat.mul_comm _ _]
    exact (pairs_load (wdim_pos hN) _).le
  have hrule : attendWitness.rule.rule [Exp.one, Mlp2.width 1] = some (Mlp2.width 1) := by decide +kernel
  have hf : attendWitness.fresh cs = true := rfl
  have hmap : cs.map (·.exp) = [Exp.one, Mlp2.width 1] := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte]; rw [hmap, hrule]; rfl, rfl, ?_⟩
  simp [Cert.of, attendWitness, convexκ, cs, gaussRowCert, probsCert]

/-- `⌈N⌉` matrices 2 × 2 laid out row-major. -/
noncomputable def sinkIx (N : ℝ) : Fin ⌈N⌉₊ × Fin 2 × Fin 2 ≃ Fin (⌈N⌉₊ * (2 * 2)) :=
  (Equiv.prodCongr (Equiv.refl _) finProdFinEquiv).trans finProdFinEquiv

/-- The sinkhorn witness node: `⌈N⌉` matrices 2 × 2 at the shipped defaults (`iters = 20`, `eps = 10⁻⁶`). -/
noncomputable def sinkhornWitness : Node WΩ :=
  { op := ⟨{ kind := "sinkhorn", rows := some Exp.one }, [0], none, {}⟩
    exec := sinkhornExec 2 20 (1 / 1000000) (fun N => ⌈N⌉₊ * (2 * 2)) wdim sinkIx
    κ := sinkhornκ 2 (1 / 1000000)
    law := fun _ => { m4 := some 1 } }

/-- **`Pre.sinkhornFixed` is satisfiable at the shipped `eps` with the lower constant firing, on a growing batch**:
    `⌈N⌉` matrices of iid N(0, 1) logits within their certificate, and the certificate the run computes is two-sided,
    `(hi, lo) = (1, 1/16)` (exponent `−rows`, of value 0 under the precondition; the rule fails on logits of exponent
    width¹). -/
theorem sinkhorn_witness (asm : String → Prop) :
    Pre.sinkhornFixed 2 20 (1 / 1000000) wA (fun _ => 1) asm witnessSrc sinkhornWitness gaussianEntries
        ⟨[fun N => ⌈N⌉₊ * (2 * 2)], [gaussRow 0 fun _ => 1]⟩ (fun N => ⌈N⌉₊ * (2 * 2)) ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries (fun N => ⌈N⌉₊ * (2 * 2)) (gaussRow 0 fun _ => 1)
        (gaussRowCert one) ∧
      ∃ c, sinkhornWitness.certify [gaussRowCert one] = some c ∧ c.hi = 1 ∧ c.lo = some (1 / 16) := by
  refine ⟨⟨_, _, _, Exp.one, rfl, rfl, rfl, rfl, by simp, by norm_num, by norm_num, fun _ hN => wdim_pos hN,
    inferInstance, rfl, rfl, rfl⟩,
    gaussRow_conc asm 0 (fun N _ => by simp) fun _ hN => Nat.mul_pos (wdim_pos hN) (by norm_num), ?_⟩
  obtain ⟨e, he⟩ := Option.isSome_iff_exists.mp
    (show (sinkhornWitness.rule.rule [Exp.one]).isSome = true by decide)
  have hc : sinkhornWitness.certify [gaussRowCert one] = some (Cert.of e (sinkhornWitness.κ [gaussRowCert one])
      (sinkhornWitness.stated ++ []).eraseDups (sinkhornWitness.law [gaussRowCert one])
      (sinkhornWitness.deps [gaussRowCert one])) := by
    rw [Node.certify]
    simp only [show sinkhornWitness.fresh [gaussRowCert one] = true from rfl, ↓reduceIte]
    rw [show [gaussRowCert one].map (·.exp) = [Exp.one] from rfl, he]
    rfl
  refine ⟨_, hc, by simp [Cert.of, sinkhornWitness, sinkhornκ], ?_⟩
  simp [Cert.of, sinkhornWitness, sinkhornκ]
  norm_num

end TensorEngine.AbsInt
