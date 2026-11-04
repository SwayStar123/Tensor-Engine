/- `add` at init (`KindSound "add" Pre.addDominant`): the engine's exponent (claims.ADD_FORWARD, the componentwise
   max) bounds the executed sum's expected mean square by 2(hi_a + hi_b) for any law; when one input dominates
   (componentwise exponent and hi_b < lo_a) the sum attains it, with lo = (√lo_a − √hi_b)² (L² Minkowski);
   otherwise lo = none (equal exponents can cancel; a strict exponent gap alone needs a ray-dependent threshold,
   which the ray-free `κ` cannot express). -/
import TensorEngine.AbsInt.Pre.Add
import TensorEngine.AbsInt.Kinds.Shape
import TensorEngine.Proofs.RuleCheck.Forward2Basic
import TensorEngine.Proofs.TrainedAttention.Det

namespace TensorEngine.AbsInt

open Rules Exp Claims MeasureTheory

theorem ms_nonneg (d : ℕ) (x : ℕ → ℝ) : 0 ≤ ms d x :=
  div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg _)

theorem ms_add_le (d : ℕ) (x y : ℕ → ℝ) : ms d (fun j => x j + y j) ≤ 2 * (ms d x + ms d y) := by
  simpa only [ms_eq_meanSquare] using TrainedAttn.ms_add2 d (fun i => x i) (fun i => y i)

/-- The pointwise Minkowski step: `s t (x+y)² − (s−t)(t x² − s y²) = (t x + s y)²`. -/
theorem ms_add_ge (d : ℕ) (x y : ℕ → ℝ) (s t : ℝ) :
    (s - t) * (t * ms d x - s * ms d y) ≤ s * t * ms d (fun j => x j + y j) := by
  have key : (s - t) * (t * ∑ j ∈ Finset.range d, x j ^ 2 - s * ∑ j ∈ Finset.range d, y j ^ 2) ≤
      s * t * ∑ j ∈ Finset.range d, (x j + y j) ^ 2 := by
    rw [mul_sub, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum,
      ← Finset.sum_sub_distrib]
    exact Finset.sum_le_sum fun j _ => by nlinarith [sq_nonneg (t * x j + s * y j)]
  unfold ms
  calc (s - t) * (t * ((∑ j ∈ Finset.range d, x j ^ 2) / d) - s * ((∑ j ∈ Finset.range d, y j ^ 2) / d))
      = (s - t) * (t * ∑ j ∈ Finset.range d, x j ^ 2 - s * ∑ j ∈ Finset.range d, y j ^ 2) / d := by ring
    _ ≤ s * t * (∑ j ∈ Finset.range d, (x j + y j) ^ 2) / d := div_le_div_of_nonneg_right key (Nat.cast_nonneg _)
    _ = s * t * ((∑ j ∈ Finset.range d, (x j + y j) ^ 2) / d) := by ring

/-- From the Minkowski step for all `s, t`, `lo_a M ≤ qx` and `qy ≤ hi_b M` with `0 ≤ hi_b < lo_a`:
    `(√lo_a − √hi_b)² M ≤ qz`. -/
theorem minkowski_lower {qz qx qy M l h : ℝ} (hM : 0 < M)
    (hz : ∀ s t : ℝ, (s - t) * (t * qx - s * qy) ≤ s * t * qz) (hx : l * M ≤ qx) (hy : qy ≤ h * M)
    (hh : 0 ≤ h) (hlt : h < l) : (√l - √h) ^ 2 * M ≤ qz := by
  set s := √l
  have hs : 0 < s := Real.sqrt_pos.mpr (hh.trans_lt hlt)
  have hss : s ^ 2 = l := Real.sq_sqrt (hh.trans hlt.le)
  have key : ∀ t, 0 < t → t < s → h ≤ t ^ 2 → (s - t) ^ 2 * M ≤ qz := by
    intro t ht hts hht
    have h1 : t * (s ^ 2 * M) - s * (t ^ 2 * M) ≤ t * qx - s * qy := by
      rw [hss]
      nlinarith [mul_le_mul_of_nonneg_right hht hM.le]
    have h2 := (mul_le_mul_of_nonneg_left h1 (sub_nonneg.mpr hts.le)).trans (hz s t)
    have hst : 0 < s * t := mul_pos hs ht
    nlinarith
  rcases hh.lt_or_eq with hh0 | hh0
  · exact key _ (Real.sqrt_pos.mpr hh0) ((Real.sqrt_lt_sqrt hh hlt)) (Real.sq_sqrt hh).ge
  · rw [← hh0, Real.sqrt_zero, sub_zero]
    have ht : Filter.Tendsto (fun t => (s - t) ^ 2 * M) (nhdsWithin 0 (Set.Ioi 0)) (nhds ((s - 0) ^ 2 * M)) :=
      ((by fun_prop : Continuous fun t : ℝ => (s - t) ^ 2 * M).tendsto 0).mono_left nhdsWithin_le_nhds
    rw [sub_zero] at ht
    refine le_of_tendsto ht ?_
    filter_upwards [Ioo_mem_nhdsGT hs] with t ht'
    exact key t ht'.1 ht'.2 (by rw [← hh0]; positivity)

variable {A : Finset String} {r : String → ℝ}

/-- A certificate held by a nonnegative quantity has a nonnegative upper constant. -/
theorem Holds.hi_nonneg {q : ℝ → ℝ} {c : Cert} (h : Holds A r q c) (h0 : ∀ N, 0 ≤ q N) : 0 ≤ c.hi := by
  have hN : 1 ≤ max c.N0 1 := le_max_right _ _
  exact nonneg_of_mul_nonneg_left ((h0 _).trans (h.2 _ hN (le_max_left _ _)).1)
    (Real.rpow_pos_of_pos (by linarith) _)

/-- The lower half of a dominant input's transfer: `addLo ca cb = some l` and the output exponent's value is
    `ca`'s give `l N^(2 val m) ≤ qz N` beyond both thresholds. -/
theorem addLo_holds {qz qx qy : ℝ → ℝ} {ca cb : Cert} {m : Exp} {l : ℝ} (hr : ∀ a, 0 ≤ r a)
    (hca : Holds A r qx ca) (hcb : Holds A r qy cb) (hhi : 0 ≤ cb.hi) (hl : addLo ca cb = some l)
    (hm : ∀ z, get m z = get ca.exp z)
    (hz : ∀ N : ℝ, 1 ≤ N → ∀ s t : ℝ, (s - t) * (t * qx N - s * qy N) ≤ s * t * qz N) :
    0 < l ∧ ∀ N : ℝ, 1 ≤ N → max ca.N0 cb.N0 ≤ N → l * N ^ (2 * val A r m) ≤ qz N := by
  have hv : val A r m = val A r ca.exp := by simp [val, hm]
  unfold addLo at hl
  cases hlo : ca.lo with
  | none => simp [hlo] at hl
  | some la =>
    simp only [hlo, Option.bind_some] at hl
    split_ifs at hl with hd
    cases hl
    obtain ⟨hle, hlt⟩ := hd
    refine ⟨pow_pos (sub_pos.mpr (Real.sqrt_lt_sqrt hhi hlt)) 2, fun N hN hN0 => ?_⟩
    have hx := (hca.2 N hN ((le_max_left _ _).trans hN0)).2 la hlo
    have hy := (hcb.2 N hN ((le_max_right _ _).trans hN0)).1
    have hvb : val A r cb.exp ≤ val A r ca.exp := val_mono A r hr ((le_true_iff _ _).mp hle)
    have hpow : N ^ (2 * val A r cb.exp) ≤ N ^ (2 * val A r ca.exp) :=
      Real.rpow_le_rpow_of_exponent_le hN (by linarith)
    rw [hv]
    exact minkowski_lower (Real.rpow_pos_of_pos (by linarith) _) (hz N hN) hx
      (hy.trans (mul_le_mul_of_nonneg_left hpow hhi)) hhi hlt

/-- The engine's `add` exponent (claims.ADD_FORWARD through `forwardNode`) is the componentwise max of its two
    inputs'. -/
theorem add_rule_get {op : OpInfo} (hk : op.kind = "add") {p : Option ParamScales} (hng : pretrainedShape p = false)
    {inputs : List ℕ} {ctx : Ctx} {x y m : Exp} (h : (forwardNode op inputs p ctx).rule [x, y] = some m) :
    ∀ z, get m z = max (get x z) (get y z) := by
  obtain ⟨ts, eff, hrun, -, hmax⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  simp [forwardPrim, hk, nth, need, Claim.exponent, ADD_FORWARD] at hrun
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun)
  simp [maxList] at hmax
  subst hmax
  simp

variable {Ω : Type*} [MeasurableSpace Ω]

theorem aesm_ms {μ : Measure Ω} {d : ℕ} {v : Ω → ℕ → ℝ} (h : ∀ j, AEStronglyMeasurable (fun ω => v ω j) μ) :
    AEStronglyMeasurable (fun ω => ms d (v ω)) μ := by
  unfold ms
  have h2 : ∀ j, AEStronglyMeasurable (fun ω => v ω j ^ 2) μ := fun j => (h j).pow 2
  simp_rw [div_eq_mul_inv]
  exact (Finset.aestronglyMeasurable_fun_sum _ fun j _ => h2 j).mul_const _

/-- **The executed sum lies within `add`'s certificate.** Inputs `va, vb` of size `d` with measurable entries and
    integrable mean squares, holding `ca, cb`; `m` the engine's exponent for them: the sum `va + vb`
    (`Ops.biasAdd`) has an integrable mean square and holds the certificate of exponent `m` with `add`'s
    constants (`addκ`): hi = 2(hi_a + hi_b), N0 = max(N0_a, N0_b), lo = (√lo_a − √hi_b)² when an input dominates. -/
theorem add_local (hr : ∀ a, 0 ≤ r a) {μ : Measure Ω} {d : ℝ → ℕ} {va vb : ℝ → Ω → ℕ → ℝ} {ca cb : Cert}
    {m : Exp} (st : List String) (hget : ∀ z, get m z = max (get ca.exp z) (get cb.exp z))
    (hma : ∀ N j, AEStronglyMeasurable (fun ω => va N ω j) μ)
    (hmb : ∀ N j, AEStronglyMeasurable (fun ω => vb N ω j) μ)
    (ia : ∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ms (d N) (va N ω)) μ)
    (ib : ∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ms (d N) (vb N ω)) μ)
    (hca : Holds A r (fun N => ∫ ω, ms (d N) (va N ω) ∂μ) ca)
    (hcb : Holds A r (fun N => ∫ ω, ms (d N) (vb N ω) ∂μ) cb) :
    (∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ms (d N) (fun j => Ops.biasAdd (va N ω j) (vb N ω j))) μ) ∧
      Holds A r (fun N => ∫ ω, ms (d N) (fun j => Ops.biasAdd (va N ω j) (vb N ω j)) ∂μ)
        (Cert.of m (addκ [ca, cb]) st) := by
  simp only [Ops.biasAdd]
  set qa := fun N => ∫ ω, ms (d N) (va N ω) ∂μ
  set qb := fun N => ∫ ω, ms (d N) (vb N ω) ∂μ
  set qz := fun N => ∫ ω, ms (d N) (fun j => va N ω j + vb N ω j) ∂μ
  have iz : ∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ms (d N) (fun j => va N ω j + vb N ω j)) μ := fun N hN =>
    (((ia N hN).add (ib N hN)).const_mul 2).mono' (aesm_ms fun j => (hma N j).add (hmb N j))
      (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_of_nonneg (ms_nonneg _ _)]
        exact ms_add_le _ _ _)
  refine ⟨iz, ?_⟩
  have h0 : ∀ (v : ℝ → Ω → ℕ → ℝ) N, 0 ≤ ∫ ω, ms (d N) (v N ω) ∂μ := fun v N =>
    integral_nonneg fun ω => ms_nonneg _ _
  have hz : ∀ N : ℝ, 1 ≤ N → ∀ s t : ℝ, (s - t) * (t * qa N - s * qb N) ≤ s * t * qz N := by
    intro N hN s t
    simp only [qa, qb, qz]
    rw [← integral_const_mul, ← integral_const_mul, ← integral_sub ((ia N hN).const_mul _) ((ib N hN).const_mul _),
      ← integral_const_mul, ← integral_const_mul]
    exact integral_mono ((((ia N hN).const_mul _).sub ((ib N hN).const_mul _)).const_mul _)
      ((iz N hN).const_mul _) fun ω => ms_add_ge _ _ _ s t
  have hza : ∀ N : ℝ, 1 ≤ N → ∀ s t : ℝ, (s - t) * (t * qb N - s * qa N) ≤ s * t * qz N :=
    fun N hN s t => by linarith [hz N hN t s]
  have hia := hca.hi_nonneg (h0 va)
  have hib := hcb.hi_nonneg (h0 vb)
  have hva : val A r ca.exp ≤ val A r m := val_mono A r hr fun z => by rw [hget]; exact le_max_left _ _
  have hvb : val A r cb.exp ≤ val A r m := val_mono A r hr fun z => by rw [hget]; exact le_max_right _ _
  simp only [Cert.of, addκ]
  refine ⟨fun l hl => ?_, fun N hN hN0 => ⟨?_, fun l hl => ?_⟩⟩
  rotate_left
  · have hp : ∀ v, v ≤ val A r m → N ^ (2 * v) ≤ N ^ (2 * val A r m) := fun v hv =>
      Real.rpow_le_rpow_of_exponent_le hN (by linarith)
    have hua := (hca.2 N hN ((le_max_left _ _).trans hN0)).1
    have hub := (hcb.2 N hN ((le_max_right _ _).trans hN0)).1
    calc qz N ≤ 2 * (qa N + qb N) := by
          simp only [qa, qb, qz]
          rw [← integral_add (ia N hN) (ib N hN), ← integral_const_mul]
          exact integral_mono (iz N hN) (((ia N hN).add (ib N hN)).const_mul _) fun ω => ms_add_le _ _ _
      _ ≤ 2 * (ca.hi * N ^ (2 * val A r m) + cb.hi * N ^ (2 * val A r m)) := by
          gcongr
          · exact hua.trans (mul_le_mul_of_nonneg_left (hp _ hva) hia)
          · exact hub.trans (mul_le_mul_of_nonneg_left (hp _ hvb) hib)
      _ = 2 * (ca.hi + cb.hi) * N ^ (2 * val A r m) := by ring
  all_goals
    rcases Option.or_eq_some_iff.mp hl with hl | ⟨-, hl⟩
    · have hm : ∀ z, get m z = get ca.exp z := fun z => by
        unfold addLo at hl
        cases hlo : ca.lo <;> simp only [hlo, Option.bind_none, Option.bind_some, reduceCtorEq] at hl
        split_ifs at hl with hd
        rw [hget, max_eq_left ((le_true_iff _ _).mp hd.1 z)]
      have := addLo_holds hr hca hcb hib hl hm hz
      first | exact this.1 | exact this.2 N hN hN0
    · have hm : ∀ z, get m z = get cb.exp z := fun z => by
        unfold addLo at hl
        cases hlo : cb.lo <;> simp only [hlo, Option.bind_none, Option.bind_some, reduceCtorEq] at hl
        split_ifs at hl with hd
        rw [hget, max_eq_right ((le_true_iff _ _).mp hd.1 z)]
      have := addLo_holds hr hcb hca hia hl hm hza
      first | exact this.1 | exact this.2 N hN (by rwa [max_comm])

/-- **`add` is sound at init** wherever it executes the sum of two inputs of the output's size: the engine's exponent
    (the componentwise max, claims.ADD_FORWARD), upper constant 2(hi_a + hi_b), threshold max(N0_a, N0_b), and lower
    constant (√lo_a − √hi_b)² when an input dominates (`addLo`). -/
theorem add_kindSound : KindSound "add" (Pre.addDominant (Ω := Ω)) := by
  intro A r hr asm n μ ins od hk ⟨va, vb, hdims, hvals, hex, hκ, hng, hm⟩ cs c hcs hc
  rw [hdims, hvals] at hcs
  obtain ⟨ca, cb, hca, hcb, rfl⟩ : ∃ ca cb, Conc A r asm μ od va ca ∧ Conc A r asm μ od vb cb ∧ cs = [ca, cb] := by
    cases hcs with
    | cons h1 h2 => cases h2 with
      | cons h3 h4 => cases h4; exact ⟨_, _, h1, h3, rfl⟩
  obtain ⟨m, hrule, rfl⟩ := Option.map_eq_some_iff.mp hc
  have hget : ∀ z, get m z = max (get ca.exp z) (get cb.exp z) := add_rule_get hk hng hrule
  intro hasm
  have hst : ∀ c' ∈ [ca, cb], ∀ s ∈ c'.stated, asm s := fun c' hc' s hs => hasm s (by
    simp only [Cert.of, List.mem_eraseDups, List.mem_append, List.mem_flatMap]
    exact Or.inr ⟨c', hc', hs⟩)
  obtain ⟨ia, hca⟩ := hca (hst ca (by simp))
  obtain ⟨ib, hcb⟩ := hcb (hst cb (by simp))
  have hexec : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) = fun N ω j => Ops.biasAdd (va N ω j) (vb N ω j) := by
    funext N ω j
    simp [hex, hvals, addExec]
  rw [hexec, hκ]
  exact add_local hr _ hget (fun N j => (hm N j).1) (fun N j => (hm N j).2) ia ib hca hcb

section witness

theorem ms_const {d : ℕ} (hd : d ≠ 0) (c : ℝ) : ms d (fun _ => c) = c ^ 2 := by
  simp [ms, Finset.sum_const, hd]

/-- The witness node: `add` of tensors 0 and 1 with `add`'s executed op and constants. -/
noncomputable def addWitness : Node Unit :=
  { op := ⟨{ kind := "add" }, [0, 1], none, {}⟩, exec := addExec, κ := addκ }

/-- The witness certificates: tensor 0 has exponent width¹ (two-sided), tensor 1 is O(1) with hi = 1/4. -/
noncomputable def addWitnessCerts : List Cert := [⟨[("width", 1)], 1, some 1, 1, []⟩, ⟨Exp.one, 1 / 4, none, 1, []⟩]

/-- **`Pre.addDominant` is satisfiable with the lower bound firing**: on the width ray, inputs of size ⌈N⌉ with
    entries N and 1/2 hold the witness certificates, the precondition holds, and the transfer is two-sided with
    lo = (1 − 1/2)² = 1/4. -/
theorem add_witness (asm : String → Prop) :
    let d : ℝ → ℕ := fun N => ⌈N⌉₊
    let ins : Inputs Unit := ⟨[d, d], [fun N _ _ => N, fun _ _ _ => 1 / 2]⟩
    Pre.addDominant {"width"} (fun _ => 1) addWitness (Measure.dirac ()) ins d ∧
      List.Forall₂ (fun t c => Conc {"width"} (fun _ => 1) asm (Measure.dirac ()) t.1 t.2 c) (ins.dims.zip ins.vals)
        addWitnessCerts ∧
      ∃ c, addWitness.certify addWitnessCerts = some c ∧ c.lo = some (1 / 4) := by
  intro d ins
  have hd : ∀ N : ℝ, 1 ≤ N → d N ≠ 0 := fun N hN => by simp [d]; linarith
  have hval : val {"width"} (fun _ => 1) [("width", 1)] = 1 := by simp [val, Exp.get]
  refine ⟨⟨_, _, rfl, rfl, rfl, rfl, rfl, fun N j => ⟨?_, ?_⟩⟩, ?_, ?_⟩
  · exact aestronglyMeasurable_const
  · exact aestronglyMeasurable_const
  · refine .cons ?_ (.cons ?_ .nil) <;> intro _ <;>
      refine ⟨fun N _ => Integrable.of_finite, by simp, fun N hN _ => ?_⟩ <;>
      simp only [ems, integral_dirac, ms_const (hd N hN)]
    · rw [hval]
      refine ⟨by norm_num, fun l hl => ?_⟩
      cases hl
      norm_num
    · norm_num
  · obtain ⟨m, hrule⟩ := Option.isSome_iff_exists.mp
      (show (addWitness.rule.rule [[("width", 1)], Exp.one]).isSome = true by decide)
    have hle : Exp.le Exp.one [("width", 1)] = true := (le_true_iff _ _).mpr fun x => by
      rw [get_one]
      simp only [Exp.get, List.find?]
      cases "width" == x <;> norm_num
    have h4 : √(1 / 4 : ℝ) = 1 / 2 := by
      rw [show (1 / 4 : ℝ) = (1 / 2) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    refine ⟨_, by rw [Node.certify, show addWitnessCerts.map (·.exp) = [[("width", 1)], Exp.one] from rfl, hrule]; rfl,
      ?_⟩
    simp only [Cert.of, addWitness, addWitnessCerts, addκ, addLo, hle, Option.bind_some, h4, Real.sqrt_one]
    norm_num

end witness

end TensorEngine.AbsInt

