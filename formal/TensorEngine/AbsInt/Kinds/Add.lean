/- `add` at init (`KindSound "add" Pre.addDominant`): the engine's exponent (claims.ADD_FORWARD, the componentwise
   max) bounds the executed sum's expected mean square by 2(hi_a + hi_b) for any law; when one input dominates
   (componentwise exponent, and hi_b < lo_a or a positive exponent gap along the ray) the sum attains it, with
   lo = (√lo_a − √hi_b)², resp. lo_a/4 beyond a threshold from the gap (L² Minkowski); otherwise lo = none (equal
   exponents with overlapping constants can cancel); the entry fourth moment by L⁴ Minkowski (`ms4_add_le`). -/
import TensorEngine.AbsInt.Deterministic
import TensorEngine.AbsInt.Kinds.Shape
import TensorEngine.AbsInt.Pre.Add
import TensorEngine.Proofs.Elementwise

namespace TensorEngine.AbsInt

open Rules Exp Claims MeasureTheory

theorem ms_add_le (d : ℕ) (x y : ℕ → ℝ) : ms d (fun j => x j + y j) ≤ 2 * (ms d x + ms d y) := by
  simpa only [ms_eq_meanSquare, Ops.biasAdd] using add_bound_identity_holds.2.2 d (fun i => x i) (fun i => y i)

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

theorem addLo_le {ca cb : Cert} {p : ℝ × ℝ} (h : addLo A r ca cb = some p) : cb.exp.le ca.exp = true := by
  unfold addLo at h
  cases hlo : ca.lo with
  | none => simp [hlo] at h
  | some l =>
    simp only [hlo, Option.bind_some] at h
    split_ifs at h with hd <;> exact hd

/-- The lower half of a dominant input's transfer: `addLo A r ca cb = some (l, n1)` and the output exponent's value
    is `ca`'s give `l N^(2 val m) ≤ qz N` beyond both thresholds and `n1`. In the strict-gap branch
    (`g = val a − val b > 0`), `N ≥ (4 hi_b/lo_a)^(1/(2g))` makes `hi_b N^(2 val b) ≤ lo_a/4 N^(2 val a)`, and the
    Minkowski step gives `(√lo_a − √(lo_a/4))² = lo_a/4`. -/
theorem addLo_holds {qz qx qy : ℝ → ℝ} {ca cb : Cert} {m : Exp} {l n1 : ℝ} (hr : ∀ a, 0 ≤ r a)
    (hca : Holds A r qx ca) (hcb : Holds A r qy cb) (hhi : 0 ≤ cb.hi) (hl : addLo A r ca cb = some (l, n1))
    (hm : ∀ z, get m z = get ca.exp z)
    (hz : ∀ N : ℝ, 1 ≤ N → max ca.N0 cb.N0 ≤ N → ∀ s t : ℝ, (s - t) * (t * qx N - s * qy N) ≤ s * t * qz N) :
    0 < l ∧ ∀ N : ℝ, 1 ≤ N → max (max ca.N0 cb.N0) n1 ≤ N → l * N ^ (2 * val A r m) ≤ qz N := by
  have hv : val A r m = val A r ca.exp := by simp [val, hm]
  unfold addLo at hl
  cases hlo : ca.lo with
  | none => simp [hlo] at hl
  | some la =>
    simp only [hlo, Option.bind_some] at hl
    have hla := hca.1 la hlo
    split_ifs at hl with hle hlt hgap <;> cases hl
    all_goals
      have hvb : val A r cb.exp ≤ val A r ca.exp := val_mono A r hr ((le_true_iff _ _).mp hle)
      rw [hv]
    · refine ⟨pow_pos (sub_pos.mpr (Real.sqrt_lt_sqrt hhi hlt)) 2, fun N hN hN0 => ?_⟩
      rw [max_le_iff, max_le_iff] at hN0
      have hx := (hca.2 N hN hN0.1.1).2 la hlo
      have hy := (hcb.2 N hN hN0.1.2).1
      have hpow : N ^ (2 * val A r cb.exp) ≤ N ^ (2 * val A r ca.exp) :=
        Real.rpow_le_rpow_of_exponent_le hN (by linarith)
      exact minkowski_lower (Real.rpow_pos_of_pos (by linarith) _) (hz N hN (max_le hN0.1.1 hN0.1.2)) hx
        (hy.trans (mul_le_mul_of_nonneg_left hpow hhi)) hhi hlt
    · refine ⟨by positivity, fun N hN hN0 => ?_⟩
      rw [max_le_iff, max_le_iff] at hN0
      have hx := (hca.2 N hN hN0.1.1).2 la hlo
      have hy := (hcb.2 N hN hN0.1.2).1
      have hNp : 0 < N := by linarith
      set g := val A r ca.exp - val A r cb.exp
      have hg : 0 < 2 * g := by simp only [g]; linarith
      have hq : 0 ≤ 4 * cb.hi / la := by positivity
      -- beyond the gap's threshold, `4 hi_b / lo_a ≤ N^(2g)`
      have hgN : 4 * cb.hi / la ≤ N ^ (2 * g) := by
        calc 4 * cb.hi / la = ((4 * cb.hi / la) ^ (1 / (2 * g))) ^ (2 * g) := by
              rw [← Real.rpow_mul hq, one_div_mul_cancel hg.ne', Real.rpow_one]
          _ ≤ N ^ (2 * g) := Real.rpow_le_rpow (by positivity) hN0.2 hg.le
      have hsplit : N ^ (2 * val A r ca.exp) = N ^ (2 * val A r cb.exp) * N ^ (2 * g) := by
        rw [← Real.rpow_add hNp]
        congr 1
        ring
      have hy' : qy N ≤ la / 4 * N ^ (2 * val A r ca.exp) := by
        refine hy.trans ?_
        rw [hsplit]
        have hb : cb.hi ≤ la / 4 * N ^ (2 * g) := by
          rw [div_le_iff₀ hla] at hgN
          linarith
        calc cb.hi * N ^ (2 * val A r cb.exp) ≤ la / 4 * N ^ (2 * g) * N ^ (2 * val A r cb.exp) :=
              mul_le_mul_of_nonneg_right hb (by positivity)
          _ = _ := by ring
      have h4 : √(la / 4) = √la / 2 := by
        rw [Real.sqrt_div' _ (by norm_num : (0 : ℝ) ≤ 4), show (4 : ℝ) = 2 ^ 2 by norm_num,
          Real.sqrt_sq (by norm_num)]
      have := minkowski_lower (Real.rpow_pos_of_pos hNp (2 * val A r ca.exp)) (hz N hN (max_le hN0.1.1 hN0.1.2)) hx
        hy' (by positivity) (by linarith)
      rwa [h4, show (√la - √la / 2) ^ 2 = la / 4 by nlinarith [Real.sq_sqrt hla.le]] at this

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

omit [MeasurableSpace Ω] in
/-- The executed sum of measurable entries is measurable (any σ-algebra). -/
theorem measurable_add_vec {m : MeasurableSpace Ω} {d : ℕ} {x y : Ω → ℕ → ℝ}
    (hx : Measurable[m] fun ω (j : Fin d) => x ω j) (hy : Measurable[m] fun ω (j : Fin d) => y ω j) :
    Measurable[m] fun ω (j : Fin d) => Ops.biasAdd (x ω j) (y ω j) :=
  measurable_pi_iff.mpr fun j => ((measurable_pi_apply j).comp hx).add ((measurable_pi_apply j).comp hy)

/-- **The executed sum lies within `add`'s certificate.** Inputs `va, vb` of size `d` with measurable entries and
    mean squares integrable beyond their thresholds, holding `ca, cb`; `m` the engine's exponent for them: the sum
    `va + vb` (`Ops.biasAdd`) has a mean square integrable beyond both and holds the certificate of exponent `m` with
    `add`'s constants (`addκ`): hi = 2(hi_a + hi_b), and when an input dominates (`addLo`) lo = (√lo_a − √hi_b)² or,
    by an exponent gap, lo_a/4; N0 = max(N0_a, N0_b) and the gap's threshold. -/
theorem add_local (hr : ∀ a, 0 ≤ r a) {μ : Measure Ω} {d : ℝ → ℕ} {va vb : ℝ → Ω → ℕ → ℝ} {ca cb : Cert}
    {m : Exp} (st : List String) (hget : ∀ z, get m z = max (get ca.exp z) (get cb.exp z))
    (hma : VecMeas (fun _ => ‹_›) d va) (hmb : VecMeas (fun _ => ‹_›) d vb)
    (ia : ∀ N : ℝ, 1 ≤ N → ca.N0 ≤ N → Integrable (fun ω => ms (d N) (va N ω)) μ)
    (ib : ∀ N : ℝ, 1 ≤ N → cb.N0 ≤ N → Integrable (fun ω => ms (d N) (vb N ω)) μ)
    (hca : Holds A r (fun N => ∫ ω, ms (d N) (va N ω) ∂μ) ca)
    (hcb : Holds A r (fun N => ∫ ω, ms (d N) (vb N ω) ∂μ) cb) :
    (∀ N : ℝ, 1 ≤ N → max ca.N0 cb.N0 ≤ N →
      Integrable (fun ω => ms (d N) (fun j => Ops.biasAdd (va N ω j) (vb N ω j))) μ) ∧
      Holds A r (fun N => ∫ ω, ms (d N) (fun j => Ops.biasAdd (va N ω j) (vb N ω j)) ∂μ)
        (Cert.of m (addκ A r [ca, cb]) st {} none) := by
  simp only [Ops.biasAdd]
  set qa := fun N => ∫ ω, ms (d N) (va N ω) ∂μ
  set qb := fun N => ∫ ω, ms (d N) (vb N ω) ∂μ
  set qz := fun N => ∫ ω, ms (d N) (fun j => va N ω j + vb N ω j) ∂μ
  have iab : ∀ N : ℝ, 1 ≤ N → max ca.N0 cb.N0 ≤ N → Integrable (fun ω => ms (d N) (va N ω)) μ ∧
      Integrable (fun ω => ms (d N) (vb N ω)) μ := fun N hN hN0 =>
    ⟨ia N hN ((le_max_left _ _).trans hN0), ib N hN ((le_max_right _ _).trans hN0)⟩
  have iz : ∀ N : ℝ, 1 ≤ N → max ca.N0 cb.N0 ≤ N →
      Integrable (fun ω => ms (d N) (fun j => va N ω j + vb N ω j)) μ := fun N hN hN0 =>
    (((iab N hN hN0).1.add (iab N hN hN0).2).const_mul 2).mono'
      (measurable_ms (measurable_add_vec (hma N hN) (hmb N hN))).aestronglyMeasurable
      (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_of_nonneg (ms_nonneg _ _)]
        exact ms_add_le _ _ _)
  refine ⟨iz, ?_⟩
  have h0 : ∀ (v : ℝ → Ω → ℕ → ℝ) N, 0 ≤ ∫ ω, ms (d N) (v N ω) ∂μ := fun v N =>
    integral_nonneg fun ω => ms_nonneg _ _
  have hz : ∀ N : ℝ, 1 ≤ N → max ca.N0 cb.N0 ≤ N → ∀ s t : ℝ, (s - t) * (t * qa N - s * qb N) ≤ s * t * qz N := by
    intro N hN hN0 s t
    obtain ⟨ia', ib'⟩ := iab N hN hN0
    simp only [qa, qb, qz]
    rw [← integral_const_mul, ← integral_const_mul, ← integral_sub (ia'.const_mul _) (ib'.const_mul _),
      ← integral_const_mul, ← integral_const_mul]
    exact integral_mono (((ia'.const_mul _).sub (ib'.const_mul _)).const_mul _)
      ((iz N hN hN0).const_mul _) fun ω => ms_add_ge _ _ _ s t
  have hza : ∀ N : ℝ, 1 ≤ N → max cb.N0 ca.N0 ≤ N → ∀ s t : ℝ, (s - t) * (t * qb N - s * qa N) ≤ s * t * qz N :=
    fun N hN hN0 s t => by linarith [hz N hN (by rwa [max_comm]) t s]
  have hia := hca.hi_nonneg (h0 va)
  have hib := hcb.hi_nonneg (h0 vb)
  have hva : val A r ca.exp ≤ val A r m := val_mono A r hr fun z => by rw [hget]; exact le_max_left _ _
  have hvb : val A r cb.exp ≤ val A r m := val_mono A r hr fun z => by rw [hget]; exact le_max_right _ _
  have key : ∀ p, (addLo A r ca cb).or (addLo A r cb ca) = some p →
      0 < p.1 ∧ ∀ N : ℝ, 1 ≤ N → max (max ca.N0 cb.N0) p.2 ≤ N → p.1 * N ^ (2 * val A r m) ≤ qz N := by
    rintro ⟨l, n1⟩ hp
    rcases Option.or_eq_some_iff.mp hp with hl | ⟨-, hl⟩
    · exact addLo_holds hr hca hcb hib hl (fun z => by rw [hget, max_eq_left ((le_true_iff _ _).mp (addLo_le hl) z)])
        hz
    · obtain ⟨h1, h2⟩ := addLo_holds hr hcb hca hia hl
        (fun z => by rw [hget, max_eq_right ((le_true_iff _ _).mp (addLo_le hl) z)]) hza
      exact ⟨h1, fun N hN hN0 => h2 N hN (by rwa [max_comm cb.N0])⟩
  simp only [Cert.of, addκ]
  refine ⟨fun l hl => ?_, fun N hN hN0 => ⟨?_, fun l hl => ?_⟩⟩
  · obtain ⟨p, hp, rfl⟩ := Option.map_eq_some_iff.mp hl
    exact (key p hp).1
  · have hN1 := (le_max_left _ _).trans hN0
    have hp : ∀ v, v ≤ val A r m → N ^ (2 * v) ≤ N ^ (2 * val A r m) := fun v hv =>
      Real.rpow_le_rpow_of_exponent_le hN (by linarith)
    have hua := (hca.2 N hN ((le_max_left _ _).trans hN1)).1
    have hub := (hcb.2 N hN ((le_max_right _ _).trans hN1)).1
    calc qz N ≤ 2 * (qa N + qb N) := by
          simp only [qa, qb, qz]
          rw [← integral_add (iab N hN hN1).1 (iab N hN hN1).2, ← integral_const_mul]
          exact integral_mono (iz N hN hN1) (((iab N hN hN1).1.add (iab N hN hN1).2).const_mul _) fun ω =>
            ms_add_le _ _ _
      _ ≤ 2 * (ca.hi * N ^ (2 * val A r m) + cb.hi * N ^ (2 * val A r m)) := by
          gcongr
          · exact hua.trans (mul_le_mul_of_nonneg_left (hp _ hva) hia)
          · exact hub.trans (mul_le_mul_of_nonneg_left (hp _ hvb) hib)
      _ = 2 * (ca.hi + cb.hi) * N ^ (2 * val A r m) := by ring
  · obtain ⟨p, hp, rfl⟩ := Option.map_eq_some_iff.mp hl
    rw [hp] at hN0
    exact (key p hp).2 N hN hN0

/-- `(x + y)⁴ ≤ ((α + β)/α)³ x⁴ + ((α + β)/β)³ y⁴` for `α, β > 0` (convexity of `z⁴` at the weights
    `α/(α+β)`, `β/(α+β)`). -/
theorem add_pow_four_le {α β : ℝ} (hα : 0 < α) (hβ : 0 < β) (x y : ℝ) :
    (x + y) ^ 4 ≤ (α + β) ^ 3 / α ^ 3 * x ^ 4 + (α + β) ^ 3 / β ^ 3 * y ^ 4 := by
  have hc := (Even.convexOn_pow (𝕜 := ℝ) (n := 4) ⟨2, rfl⟩).2 (Set.mem_univ ((α + β) / α * x))
    (Set.mem_univ ((α + β) / β * y)) (by positivity : 0 ≤ α / (α + β)) (by positivity : 0 ≤ β / (α + β))
    (by field_simp)
  simp only [smul_eq_mul] at hc
  have e1 : α / (α + β) * ((α + β) / α * x) + β / (α + β) * ((α + β) / β * y) = x + y := by field_simp
  have e2 : α / (α + β) * ((α + β) / α * x) ^ 4 + β / (α + β) * ((α + β) / β * y) ^ 4 =
      (α + β) ^ 3 / α ^ 3 * x ^ 4 + (α + β) ^ 3 / β ^ 3 * y ^ 4 := by
    field_simp
  rwa [e1, e2] at hc

/-- **Minkowski in L⁴ over (draw × entry)**: for entry fourth moments of expectation at most `Ma` and `Mb`, the
    sum's is integrable (given measurable) with `E ms4(a + b) ≤ (Ma^(1/4) + Mb^(1/4))⁴` (any joint law). -/
theorem ms4_add_le {μ : Measure Ω} {d : ℕ} {a b : Ω → ℕ → ℝ} {Ma Mb : ℝ}
    (hm : AEStronglyMeasurable (fun ω => ms4 d fun j => a ω j + b ω j) μ)
    (ia : Integrable (fun ω => ms4 d (a ω)) μ) (ib : Integrable (fun ω => ms4 d (b ω)) μ)
    (ha : ∫ ω, ms4 d (a ω) ∂μ ≤ Ma) (hb : ∫ ω, ms4 d (b ω) ∂μ ≤ Mb) :
    Integrable (fun ω => ms4 d fun j => a ω j + b ω j) μ ∧
      ∫ ω, ms4 d (fun j => a ω j + b ω j) ∂μ ≤ (Ma ^ (1 / 4 : ℝ) + Mb ^ (1 / 4 : ℝ)) ^ 4 := by
  have hpt : ∀ {α β : ℝ}, 0 < α → 0 < β → ∀ ω, ms4 d (fun j => a ω j + b ω j) ≤
      (α + β) ^ 3 / α ^ 3 * ms4 d (a ω) + (α + β) ^ 3 / β ^ 3 * ms4 d (b ω) := fun hα hβ ω => by
    simp only [ms4]
    rw [mul_div_assoc', mul_div_assoc', ← add_div, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun j _ => add_pow_four_le hα hβ _ _) (Nat.cast_nonneg _)
  have iz : Integrable (fun ω => ms4 d fun j => a ω j + b ω j) μ :=
    ((ia.const_mul _).add (ib.const_mul _)).mono' hm (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_of_nonneg (ms4_nonneg _ _)]
      exact hpt (α := 1) (β := 1) one_pos one_pos ω)
  refine ⟨iz, ?_⟩
  have hMa : 0 ≤ Ma := (integral_nonneg fun ω => ms4_nonneg _ _).trans ha
  have hMb : 0 ≤ Mb := (integral_nonneg fun ω => ms4_nonneg _ _).trans hb
  set p := Ma ^ (1 / 4 : ℝ)
  set q := Mb ^ (1 / 4 : ℝ)
  have hp : 0 ≤ p := Real.rpow_nonneg hMa _
  have hq : 0 ≤ q := Real.rpow_nonneg hMb _
  have h4 : ∀ {M : ℝ}, 0 ≤ M → (M ^ (1 / 4 : ℝ)) ^ 4 = M := fun hM => by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hM]
    norm_num
  -- the bound at `α = p + ε`, `β = q + ε`, then `ε → 0`
  have hε : ∀ ε : ℝ, 0 < ε → ∫ ω, ms4 d (fun j => a ω j + b ω j) ∂μ ≤ (p + q + 2 * ε) ^ 3 * (p + q) := by
    intro ε hε
    have hα : 0 < p + ε := by linarith
    have hβ : 0 < q + ε := by linarith
    have hfrac : ∀ {t : ℝ}, 0 ≤ t → 0 < t + ε → t ^ 4 / (t + ε) ^ 3 ≤ t := fun {t} ht htε => by
      rw [div_le_iff₀ (by positivity)]
      nlinarith [pow_le_pow_left₀ ht (by linarith : t ≤ t + ε) 3]
    calc ∫ ω, ms4 d (fun j => a ω j + b ω j) ∂μ
        ≤ ∫ ω, ((p + ε + (q + ε)) ^ 3 / (p + ε) ^ 3 * ms4 d (a ω) +
            (p + ε + (q + ε)) ^ 3 / (q + ε) ^ 3 * ms4 d (b ω)) ∂μ :=
          integral_mono iz ((ia.const_mul _).add (ib.const_mul _)) (hpt hα hβ)
      _ ≤ (p + ε + (q + ε)) ^ 3 / (p + ε) ^ 3 * Ma + (p + ε + (q + ε)) ^ 3 / (q + ε) ^ 3 * Mb := by
          rw [integral_add (ia.const_mul _) (ib.const_mul _), integral_const_mul, integral_const_mul]
          gcongr
      _ = (p + q + 2 * ε) ^ 3 * (p ^ 4 / (p + ε) ^ 3 + q ^ 4 / (q + ε) ^ 3) := by
          rw [h4 hMa, h4 hMb]
          ring
      _ ≤ (p + q + 2 * ε) ^ 3 * (p + q) := by gcongr <;> exact hfrac ‹_› ‹_›
  have ht : Filter.Tendsto (fun ε => (p + q + 2 * ε) ^ 3 * (p + q)) (nhdsWithin 0 (Set.Ioi 0))
      (nhds ((p + q + 2 * 0) ^ 3 * (p + q))) :=
    ((by fun_prop : Continuous fun ε : ℝ => (p + q + 2 * ε) ^ 3 * (p + q)).tendsto 0).mono_left nhdsWithin_le_nhds
  exact (ge_of_tendsto ht (eventually_nhdsWithin_of_forall fun ε hε0 => hε ε hε0)).trans_eq (by ring)

/-- **The executed sum's law facts.** With the inputs' effective entry fourth moments (`la`, `lb`, at their
    exponents' values, which are at most the output's `m`) and measurable entries: an entry fourth moment bound
    `(Ma^(1/4) + Mb^(1/4))⁴ N^(4 val m)` when both inputs have one (`ms4_add_le`; any laws, any dependence), and no
    mixture claim. -/
theorem add_lawHolds {μ : Measure Ω} {d : ℝ → ℕ} {va vb : ℝ → Ω → ℕ → ℝ} {ca cb : Cert}
    {m : Exp} {N0 : ℝ} (hma : VecMeas (fun _ => ‹_›) d va) (hmb : VecMeas (fun _ => ‹_›) d vb)
    (la : LawHolds μ d va (val A r ca.exp) ca.N0 { m4 := ca.m4e })
    (lb : LawHolds μ d vb (val A r cb.exp) cb.N0 { m4 := cb.m4e })
    (hva : val A r ca.exp ≤ val A r m) (hvb : val A r cb.exp ≤ val A r m) (ha0 : ca.N0 ≤ N0) (hb0 : cb.N0 ≤ N0) :
    LawHolds μ d (fun N ω j => Ops.biasAdd (va N ω j) (vb N ω j)) (val A r m) N0 (addLaw [ca, cb]) := by
  simp only [Ops.biasAdd]
  refine ⟨fun M hM N hN hN' => ?_, fun T hT => by simp [addLaw] at hT, fun _ h => by simp [addLaw] at h⟩
  simp only [addLaw, Option.bind_eq_some_iff, Option.map_eq_some_iff] at hM
  obtain ⟨a, ha, b, hb, rfl⟩ := hM
  obtain ⟨ia, hla⟩ := la.1 a ha N hN (ha0.trans hN')
  obtain ⟨ib, hlb⟩ := lb.1 b hb N hN (hb0.trans hN')
  have ha' := m4_nonneg la ha
  have hb' := m4_nonneg lb hb
  set K := N ^ (4 * val A r m)
  have hK : 0 ≤ K := Real.rpow_nonneg (by linarith) _
  have hp : ∀ v, v ≤ val A r m → N ^ (4 * v) ≤ K := fun v hv => Real.rpow_le_rpow_of_exponent_le hN (by linarith)
  have hmz := (measurable_ms4 (v := fun ω j => va N ω j + vb N ω j)
    (measurable_add_vec (hma N hN) (hmb N hN))).aestronglyMeasurable (μ := μ)
  obtain ⟨iz, hz⟩ := ms4_add_le hmz ia ib (hla.trans (mul_le_mul_of_nonneg_left (hp _ hva) ha'))
    (hlb.trans (mul_le_mul_of_nonneg_left (hp _ hvb) hb'))
  refine ⟨iz, hz.trans_eq ?_⟩
  have hK4 : (K ^ (1 / 4 : ℝ)) ^ 4 = K := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hK]
    norm_num
  rw [Real.mul_rpow ha' hK, Real.mul_rpow hb' hK, ← add_mul, mul_pow, hK4]

/-- **`add` is sound at init** wherever it executes the sum of two inputs of the output's size: the engine's exponent
    (the componentwise max, claims.ADD_FORWARD), upper constant 2(hi_a + hi_b), a lower constant when an input
    dominates (`addLo`: (√lo_a − √hi_b)², or lo_a/4 beyond the exponent gap's threshold), the entry fourth moment
    bound `(Ma^(1/4) + Mb^(1/4))⁴` (L⁴ Minkowski) and the union of the inputs' sources. -/
theorem add_kindSound : KindSound "add" (Pre.addDominant (Ω := Ω)) := by
  intro A r hr asm S n μ ins od hk ⟨va, vb, hdims, hvals, hex, hκ, hlaw, hng⟩ cs c hcs _ hc
  rw [hdims, hvals] at hcs
  obtain ⟨ca, cb, hca, hcb, rfl⟩ : ∃ ca cb, ConcF A r asm S μ od va ca ∧ ConcF A r asm S μ od vb cb ∧
      cs = [ca, cb] := by
    cases hcs with
    | cons h1 h2 => cases h2 with
      | cons h3 h4 => cases h4; exact ⟨_, _, h1, h3, rfl⟩
  unfold Node.certify at hc
  split at hc
  swap
  · simp at hc
  obtain ⟨m, hrule, rfl⟩ := Option.map_eq_some_iff.mp hc
  have hget : ∀ z, get m z = max (get ca.exp z) (get cb.exp z) := add_rule_get hk hng hrule
  have hexec : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) = fun N ω j => Ops.biasAdd (va N ω j) (vb N ω j) := by
    funext N ω j
    simp [hex, hvals, addExec]
  rw [hexec]
  have hst : ∀ (hasm : ∀ s ∈ (Cert.of m (n.κ [ca, cb]) (n.stated ++ [ca, cb].flatMap (·.stated)).eraseDups
      (n.law [ca, cb]) (n.deps [ca, cb])).stated, asm s), ∀ c' ∈ [ca, cb], ∀ s ∈ c'.stated, asm s :=
    fun hasm c' hc' s hs => hasm s (by
      simp only [Cert.of, List.mem_eraseDups, List.mem_append, List.mem_flatMap]
      exact Or.inr ⟨c', hc', hs⟩)
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · obtain ⟨ia, hca1⟩ := hca.1 (hst hasm ca (by simp))
    obtain ⟨ib, hcb1⟩ := hcb.1 (hst hasm cb (by simp))
    obtain ⟨-, -, ma⟩ := hca.2 (hst hasm ca (by simp))
    obtain ⟨-, -, mb⟩ := hcb.2 (hst hasm cb (by simp))
    rw [hκ]
    have h := add_local hr (n.stated ++ [ca, cb].flatMap (·.stated)).eraseDups hget ma mb ia ib hca1 hcb1
    exact ⟨fun N hN hN0 => h.1 N hN ((le_max_left _ _).trans hN0), h.2⟩
  · obtain ⟨ia, hca1⟩ := hca.1 (hst hasm ca (by simp))
    obtain ⟨ib, hcb1⟩ := hcb.1 (hst hasm cb (by simp))
    obtain ⟨la, da, ma⟩ := hca.2 (hst hasm ca (by simp))
    obtain ⟨lb, db, mb⟩ := hcb.2 (hst hasm cb (by simp))
    have hva : val A r ca.exp ≤ val A r m := val_mono A r hr fun z => by rw [hget]; exact le_max_left _ _
    have hvb : val A r cb.exp ≤ val A r m := val_mono A r hr fun z => by rw [hget]; exact le_max_right _ _
    refine ⟨?_, n.facts_of_outMeas (ins := [(od, va), (od, vb)])
      (fun N _ h => measurable_add_vec (h (od, va) (by simp)) (h (od, vb) (by simp)))
      (.cons ⟨da, ma⟩ (.cons ⟨db, mb⟩ .nil))⟩
    simp only [Cert.of, hκ, hlaw, addκ]
    exact add_lawHolds ma mb (m4e_sound ia hca1 la) (m4e_sound ib hcb1 lb) hva hvb
      (le_max_of_le_left (le_max_left _ _)) (le_max_of_le_left (le_max_right _ _))

section witness

/-- The witness node: `add` of tensors 0 and 1 with `add`'s executed op, constants and law on the width ray. -/
noncomputable def addWitness : Node Unit :=
  { op := ⟨{ kind := "add" }, [0, 1], none, {}⟩
    exec := addExec
    κ := addκ {"width"} (fun _ => 1)
    law := addLaw }

/-- The witness certificates: tensor 0 has exponent width¹ (two-sided), tensor 1 is O(1) with hi = b²; both are
    constants, a function of no draw. -/
noncomputable def addWitnessCerts (b : ℝ) : List Cert :=
  [⟨[("width", 1)], 1, some 1, 1, [], {}, some []⟩, ⟨Exp.one, b ^ 2, none, 1, [], {}, some []⟩]

theorem val_width_one : val {"width"} (fun _ => 1) [("width", 1)] = 1 := by simp [val, Exp.get]

/-- On the width ray, inputs of size ⌈N⌉ with entries N and b hold the witness certificates and `Pre.addDominant`
    holds. -/
theorem add_witness_pre (asm : String → Prop) (S : String → ℝ → MeasurableSpace Unit) (b : ℝ) :
    let d : ℝ → ℕ := fun N => ⌈N⌉₊
    let ins : Inputs Unit := ⟨[d, d], [fun N _ _ => N, fun _ _ _ => b]⟩
    Pre.addDominant {"width"} (fun _ => 1) asm S addWitness (Measure.dirac ()) ins d ∧
      List.Forall₂ (fun t c => ConcF {"width"} (fun _ => 1) asm S (Measure.dirac ()) t.1 t.2 c)
        (ins.dims.zip ins.vals) (addWitnessCerts b) := by
  intro d ins
  have hd : ∀ N : ℝ, 1 ≤ N → d N ≠ 0 := fun N hN => by simp [d]; linarith
  refine ⟨⟨_, _, rfl, rfl, rfl, rfl, rfl, rfl⟩, ?_⟩
  refine .cons ⟨?_, fun _ => ⟨lawHolds_unknown _ _ _ _ _, depsHold_const S d [] (fun N _ => N),
    fun _ _ => measurable_const (a := fun _ => _)⟩⟩ (.cons ⟨?_, fun _ => ⟨lawHolds_unknown _ _ _ _ _,
      depsHold_const S d [] (fun _ _ => b), fun _ _ => measurable_const (a := fun _ => _)⟩⟩ .nil) <;> intro _ <;>
    refine ⟨fun N _ _ => Integrable.of_finite, by simp, fun N hN _ => ?_⟩ <;>
    simp only [ems, integral_dirac, ms_const (hd N hN)]
  · rw [val_width_one]
    refine ⟨by norm_num, fun l hl => ?_⟩
    cases hl
    norm_num
  · norm_num

/-- The engine's exponent for the witness inputs: width¹, which dominates `Exp.one` componentwise. -/
theorem addWitness_rule : ∃ m, addWitness.rule.rule [[("width", 1)], Exp.one] = some m ∧
    Exp.le Exp.one [("width", 1)] = true := by
  obtain ⟨m, hrule⟩ := Option.isSome_iff_exists.mp
    (show (addWitness.rule.rule [[("width", 1)], Exp.one]).isSome = true by decide)
  refine ⟨m, hrule, (le_true_iff _ _).mpr fun x => ?_⟩
  rw [get_one]
  simp only [Exp.get, List.find?]
  cases "width" == x <;> norm_num

/-- The witness node's own draws are fresh: it has none. -/
theorem addWitness_fresh (cs : List Cert) : addWitness.fresh cs = true := rfl

/-- **`Pre.addDominant` is satisfiable with the constant-dominance branch firing**: with b = 1/2
    (hi_b = 1/4 < lo_a = 1) the transfer is two-sided with lo = (1 − 1/2)² = 1/4. -/
theorem add_witness (asm : String → Prop) (S : String → ℝ → MeasurableSpace Unit) :
    let d : ℝ → ℕ := fun N => ⌈N⌉₊
    let ins : Inputs Unit := ⟨[d, d], [fun N _ _ => N, fun _ _ _ => 1 / 2]⟩
    Pre.addDominant {"width"} (fun _ => 1) asm S addWitness (Measure.dirac ()) ins d ∧
      List.Forall₂ (fun t c => ConcF {"width"} (fun _ => 1) asm S (Measure.dirac ()) t.1 t.2 c)
        (ins.dims.zip ins.vals) (addWitnessCerts (1 / 2)) ∧
      ∃ c, addWitness.certify (addWitnessCerts (1 / 2)) = some c ∧ c.lo = some (1 / 4) := by
  intro d ins
  obtain ⟨hpre, hconc⟩ := add_witness_pre asm S (1 / 2)
  obtain ⟨m, hrule, hle⟩ := addWitness_rule
  have h4 : √((1 / 2) ^ 2 : ℝ) = 1 / 2 := Real.sqrt_sq (by norm_num)
  have hmap : (addWitnessCerts (1 / 2)).map (·.exp) = [[("width", 1)], Exp.one] := rfl
  refine ⟨hpre, hconc, _, by rw [Node.certify]; simp only [addWitness_fresh, ↓reduceIte]; rw [hmap, hrule]; rfl, ?_⟩
  simp only [Cert.of, addWitness, addWitnessCerts, addκ, addLo, hle, Option.bind_some, h4, Real.sqrt_one]
  norm_num

/-- **The exponent-gap branch fires**: with b = 2 (hi_b = 4 ≥ lo_a = 1, gap 1 along the ray) the transfer is
    two-sided with lo = lo_a/4 = 1/4 beyond N0 = (4·4/1)^(1/2) = 4. -/
theorem add_witness_gap (asm : String → Prop) (S : String → ℝ → MeasurableSpace Unit) :
    let d : ℝ → ℕ := fun N => ⌈N⌉₊
    let ins : Inputs Unit := ⟨[d, d], [fun N _ _ => N, fun _ _ _ => 2]⟩
    Pre.addDominant {"width"} (fun _ => 1) asm S addWitness (Measure.dirac ()) ins d ∧
      List.Forall₂ (fun t c => ConcF {"width"} (fun _ => 1) asm S (Measure.dirac ()) t.1 t.2 c)
        (ins.dims.zip ins.vals) (addWitnessCerts 2) ∧
      ∃ c, addWitness.certify (addWitnessCerts 2) = some c ∧ c.lo = some (1 / 4) ∧ c.N0 = 4 := by
  intro d ins
  obtain ⟨hpre, hconc⟩ := add_witness_pre asm S 2
  obtain ⟨m, hrule, hle⟩ := addWitness_rule
  have h16 : (4 * 2 ^ 2 / 1 : ℝ) ^ (1 / (2 * (1 - 0)) : ℝ) = 4 := by
    rw [show (4 * 2 ^ 2 / 1 : ℝ) = 4 ^ (2 : ℝ) by norm_num, ← Real.rpow_mul (by norm_num)]
    norm_num
  have hmap : (addWitnessCerts 2).map (·.exp) = [[("width", 1)], Exp.one] := rfl
  refine ⟨hpre, hconc, _, by rw [Node.certify]; simp only [addWitness_fresh, ↓reduceIte]; rw [hmap, hrule]; rfl, ?_⟩
  simp only [Cert.of, addWitness, addWitnessCerts, addκ, addLo, hle, Option.bind_some, val_width_one, val_one]
  norm_num [h16]

end witness

end TensorEngine.AbsInt
