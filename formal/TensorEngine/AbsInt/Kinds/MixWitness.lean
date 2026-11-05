/- Non-vacuity of the mixing reads' init obligations (`Kinds/Mix.lean`, `Kinds/Sinkhorn.lean`) on the Gaussian
   witness space: pool, depth_read and attend over growing outputs with random weights (softmaxes of Gaussian logits
   or of the inputs themselves) on Gaussian values of exponent width¹, and sinkhorn over a growing batch of Gaussian
   logits, each certificate computed. -/
import TensorEngine.AbsInt.GaussInputs
import TensorEngine.AbsInt.Pre.Mix
import TensorEngine.AbsInt.Pre.Sinkhorn
import TensorEngine.OpsReal.SinkhornFacts

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory Pre

/-- A row softmax entry is measurable in its logits (any σ-algebra). -/
theorem measurable_softmaxRow {Ω : Type*} {m : MeasurableSpace Ω} {n : ℕ} {x : Ω → Fin n → ℝ} (hx : Measurable[m] x)
    (j : Fin n) : Measurable[m] fun ω => Ops.softmaxRow (x ω) j := by
  have hmax := Ops.measurable_maxFin hx
  simp only [Ops.softmaxRow, Ops.sumFin_eq_sum, Ops.exp_real]
  exact (((measurable_pi_apply j).comp hx).sub hmax).exp.div
    (Finset.measurable_sum _ fun k _ => (((measurable_pi_apply k).comp hx).sub hmax).exp)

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
  refine ⟨⟨⟨fun _ => 2, fun _ i k => some (0, 2 * i + k), poolWt, rfl, rfl, fun a => by positivity, rfl, rfl, rfl,
    fun N _ ω i hi => ?_, fun N hN => ⟨?_, fun xs => ?_⟩,
    ⟨fun l hl => by simp [poolWitness, FOp.src, drawOf, drawTable] at hl, fun N m hN hin _ i k => ?_⟩⟩,
    fun a ha => by simp [ha], rfl, Exp.one, rfl, by simp⟩,
    .cons (gaussRow_conc asm 0 (fun N _ => width_sq N) fun _ hN => two_ceil_pos hN)
      (.cons (gaussRow_conc asm 1 (fun N _ => by simp) fun _ hN => two_ceil_pos hN) .nil), ?_⟩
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
  refine ⟨⟨⟨fun _ => 2, fun _ i k => some (k, i), depthReadWt, rfl, rfl, fun a => by dsimp only; split_ifs <;> norm_num, rfl,
    rfl, rfl, fun N _ ω i hi => ⟨fun k hk => ?_, ?_⟩, fun N hN => ⟨?_, fun xs => ?_⟩,
    ⟨fun l hl => by simp [depthReadWitness, FOp.src, drawOf, drawTable] at hl, fun N m hN hin _ i k => ?_⟩⟩,
    rfl, le_rfl, Exp.one, rfl, by simp⟩,
    .cons (gaussRow_conc asm 0 (fun N _ => width_sq N) fun _ hN => wdim_pos hN)
      (.cons (gaussRow_conc asm 1 (fun N _ => width_sq N) fun _ hN => wdim_pos hN) .nil), ?_⟩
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

/-- The witness probabilities: `⌈N⌉` rows of 2, entry `2i + k` the softmax of the logits `2i, 2i + 1` (row 1 of the
    `input` source, `gaussRow 1 1`), zero past `2⌈N⌉`. -/
noncomputable def attnProbs (N : ℝ) (ω : WΩ) (j : ℕ) : ℝ :=
  if j < 2 * ⌈N⌉₊ then
    Ops.softmaxRow (n := 2) (fun k => gaussRow 1 (fun _ => 1) N ω (2 * (j / 2) + k)) ⟨j % 2, Nat.mod_lt _ two_pos⟩
  else 0

theorem attnProbs_row {N : ℝ} {i : ℕ} (hi : i < ⌈N⌉₊) (ω : WΩ) (k : Fin 2) :
    attnProbs N ω (2 * i + k) = Ops.softmaxRow (n := 2) (fun k' => gaussRow 1 (fun _ => 1) N ω (2 * i + k')) k := by
  have h1 : (2 * i + k) / 2 = i := by omega
  have h2 : (⟨(2 * i + k) % 2, Nat.mod_lt _ two_pos⟩ : Fin 2) = k := Fin.ext (by simp; omega)
  simp only [attnProbs, show 2 * i + (k : ℕ) < 2 * ⌈N⌉₊ by omega, ↓reduceIte, h1, h2]

theorem attnProbs_mem (N : ℝ) (ω : WΩ) (j : ℕ) : 0 ≤ attnProbs N ω j ∧ attnProbs N ω j ≤ 1 := by
  unfold attnProbs
  split_ifs
  · obtain ⟨h0, h1⟩ := Ops.softmaxRow_prob (by norm_num : 0 < 2) fun k : Fin 2 =>
      gaussRow 1 (fun _ => 1) N ω (2 * (j / 2) + k)
    exact ⟨h0 _, (Finset.single_le_sum (fun k _ => h0 k) (Finset.mem_univ _)).trans_eq h1⟩
  · simp

/-- The probabilities are measurable for any σ-algebra their logits' coordinates are. -/
theorem measurable_attnProbs {m : MeasurableSpace WΩ} {N : ℝ}
    (h : ∀ j, Measurable[m] fun ω : WΩ => ω (2 * ⌈N⌉₊ + 1, j)) (j : ℕ) : Measurable[m] fun ω => attnProbs N ω j := by
  unfold attnProbs
  split_ifs
  · exact measurable_softmaxRow (measurable_pi_iff.mpr fun k => (h _).const_mul _) _
  · exact @measurable_const _ _ _ m _

/-- The probabilities' certificate: entries in [0, 1], so `E ms ≤ 1`; a function of the `input` draw. -/
def probsCert : Cert := ⟨one, 1, none, 1, [], {}, some ["input"]⟩

theorem attnProbs_conc (asm : String → Prop) :
    ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries (fun N => 2 * ⌈N⌉₊) attnProbs probsCert := by
  have hms : ∀ N ω, ms (2 * ⌈N⌉₊) (attnProbs N ω) ≤ 1 := fun N ω => by
    refine div_le_one_of_le₀ ?_ (Nat.cast_nonneg _)
    calc ∑ j ∈ Finset.range (2 * ⌈N⌉₊), attnProbs N ω j ^ 2 ≤ ∑ _j ∈ Finset.range (2 * ⌈N⌉₊), (1 : ℝ) :=
          Finset.sum_le_sum fun j _ => pow_le_one₀ (attnProbs_mem N ω j).1 (attnProbs_mem N ω j).2
      _ = _ := by simp
  have hm : ∀ N, Measurable fun ω (j : Fin (2 * ⌈N⌉₊)) => attnProbs N ω j := fun N =>
    measurable_pi_iff.mpr fun j => measurable_attnProbs (fun _ => measurable_pi_apply _) j
  have hI : ∀ N, Integrable (fun ω => ms (2 * ⌈N⌉₊) (attnProbs N ω)) gaussianEntries := fun N =>
    (integrable_const (1 : ℝ)).mono' (measurable_ms (hm N)).aestronglyMeasurable
      (ae_of_all _ fun ω => by rw [Real.norm_of_nonneg (ms_nonneg _ _)]; exact hms N ω)
  refine ⟨fun _ => ⟨fun N _ _ => hI N, ⟨fun _ hl => by simp [probsCert] at hl, fun N _ _ =>
    ⟨?_, fun _ hl => by simp [probsCert] at hl⟩⟩⟩,
    fun _ => ⟨lawHolds_unknown _ _ _ _ _, fun N _ => ?_, fun N _ => hm N⟩⟩
  · simp only [probsCert, val_one, mul_zero, Real.rpow_zero, mul_one]
    calc ems gaussianEntries (fun N => 2 * ⌈N⌉₊) attnProbs N ≤ ∫ _ω, (1 : ℝ) ∂gaussianEntries :=
          integral_mono (hI N) (integrable_const _) (hms N)
      _ = 1 := by simp
  · let _ : MeasurableSpace WΩ := ⨆ l ∈ ["input"], witnessSrc l N
    exact measurable_pi_iff.mpr fun j => measurable_attnProbs (fun j => (measurable_coordSigma
      (B := witnessBlocks "input" N) (q := (2 * ⌈N⌉₊ + 1, j)) (by simp [witnessBlocks])).mono
      (le_iSup₂ (f := fun l (_ : l ∈ ["input"]) => witnessSrc l N) "input" (by simp)) le_rfl) j

/-- The attend witness node: `⌈N⌉` outputs, output `i` over 2 keys, key `k` reading value `2i + k` with probability
    entry `2i + k`. -/
noncomputable def attendWitness : Node WΩ :=
  { op := ⟨{ kind := "attend", keys := some Exp.one }, [0, 1], none, {}⟩
    exec := convexExec wdim (fun _ => 2) (fun _ i k => some (1, 2 * i + k)) fun _ _ xs i k => xs.getD 0 0 (2 * i + k)
    κ := convexκ fun a => if a = 1 then 2 else 0 }

/-- **`Pre.attendFixed` is satisfiable with a nonzero exponent** (`CK = Cw = 2`): rows of the softmax of Gaussian
    logits (`attnProbs`) over values iid N(0, N²) (width¹, an independent row), within their certificates, and the
    run computes `(width¹; hi = 2)`. -/
theorem attend_witness (asm : String → Prop) :
    let ins : Inputs WΩ := ⟨[fun N => 2 * ⌈N⌉₊, fun N => 2 * ⌈N⌉₊], [attnProbs, gaussRow 0 fun N => N]⟩
    let cs : List Cert := [probsCert, gaussRowCert (Mlp2.width 1)]
    Pre.attendFixed 2 2 wA (fun _ => 1) asm witnessSrc attendWitness gaussianEntries ins wdim ∧
      List.Forall₂ (fun t c => ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries t.1 t.2 c)
        (ins.dims.zip ins.vals) cs ∧
      ∃ c, attendWitness.certify cs = some c ∧ c.exp = Mlp2.width 1 ∧ c.hi = 2 := by
  intro ins cs
  refine ⟨⟨fun _ => 2, fun _ i k => some (1, 2 * i + k), fun _ i k => 2 * i + k, ⟨rfl, rfl,
    fun a => by dsimp only; split_ifs <;> norm_num, rfl, rfl, rfl,
    fun N _ ω i hi => ⟨fun k _ => (attnProbs_mem N ω _).1, ?_⟩, fun N hN => ⟨?_, fun xs => ?_⟩,
    ⟨fun l hl => by simp [attendWitness, FOp.src, drawOf, drawTable] at hl, fun N m _ hin _ i k => ?_⟩⟩, rfl,
    inferInstance, Exp.one, rfl, by simp, fun N hN => ⟨wdim_pos hN, by norm_num, fun ω i hi => ?_, fun x => ?_⟩⟩,
    .cons (attnProbs_conc asm) (.cons (gaussRow_conc asm 0 (fun N _ => width_sq N) fun _ hN => two_ceil_pos hN)
      .nil), ?_⟩
  · simp only [ins, List.map_cons, List.map_nil, List.getD_cons_zero]
    rw [Finset.sum_congr rfl fun k _ => attnProbs_row hi ω k]
    exact (Ops.softmaxRow_prob (by norm_num) _).2.le
  · intro i hi k hk a j h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h)
    have : i < ⌈N⌉₊ := hi
    have : k < 2 := hk
    exact ⟨by simp [ins], by simp only [ins, List.getD_cons_succ, List.getD_cons_zero]; omega⟩
  · simp only [slotVal, ins, List.length_cons, List.length_nil, Finset.sum_range_succ, Finset.sum_range_zero,
      List.getD_cons_zero, List.getD_cons_succ, ↓reduceIte, zero_ne_one, zero_mul, zero_add]
    exact (pairs_load (wdim_pos hN) _).le
  · by_cases h : 2 * i + k < 2 * ⌈N⌉₊
    · simpa [ins] using measurable_pi_iff.mp (hin 0 (by simp [ins])) ⟨2 * i + k, h⟩
    · simp only [ins, List.map_cons, List.map_nil, List.getD_cons_zero, attnProbs, h, ↓reduceIte]
      exact @measurable_const _ _ _ m _
  · simp only [ins, List.getD_cons_zero]
    rw [Finset.sum_congr rfl fun k _ => attnProbs_row hi ω k]
    exact (Ops.softmaxRow_prob (by norm_num) _).2
  · simp only [ins, List.getD_cons_zero]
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
