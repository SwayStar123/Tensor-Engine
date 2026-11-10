/- Local soundness at init of the batched grouped op and the short convolution (`Pre/LinearMore.lean`), and a
   lookup's witness for `freshGaussianLinear`. Grouped: the linear map row by row on each member's slice,
   E ms(y) = k² s² fi E ms(x) (`linear_init_forward_identity_holds`). Short convolution: one window sum per entry
   (`shortconv_window_identity_holds`), each input position in at least one and at most K windows, so
   s² E ms(x) ≤ E ms(y) ≤ s² K E ms(x). -/
import TensorEngine.AbsInt.GaussInputs
import TensorEngine.AbsInt.Pre.LinearMore
import TensorEngine.Proofs.Recurrence

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory ProbabilityTheory Pre

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ}

/-! ### Batched grouped -/

/-- The batched grouped op's output mean square at `N`: integrable, and (output nonempty) of expectation
    E ms(y) = k² s² fi E ms(x) (`linear_init_forward_identity_holds` per row against its member's slice, each
    member's `O` rows reading its slice). -/
theorem grouped_ems {μ : Measure Ω} [IsProbabilityMeasure μ] {G O d od fi : ℝ → ℕ}
    {oix : ∀ N, Fin (G N) × Fin (O N) ≃ Fin (od N)} {ix : ∀ N, Fin (G N) × Fin (fi N) ≃ Fin (d N)}
    {v : ℝ → Ω → ℕ → ℝ} {kf s : ℝ → ℝ} {W : ℝ → Ω → ℕ → ℕ → ℝ} {N : ℝ}
    (hx : ∀ l : Fin (d N), MemLp (fun ω => v N ω l) 2 μ)
    (hrow : ∀ i : Fin (od N), (∀ l : Fin (fi N), MemLp (fun ω => W N ω i l) 2 μ) ∧
      (∀ l l' : Fin (fi N), l ≠ l' → ∫ ω, W N ω i l * W N ω i l' ∂μ = 0) ∧
      (∀ l : Fin (fi N), ∫ ω, W N ω i l ^ 2 ∂μ = s N ^ 2) ∧
      IndepFun (fun ω (l : Fin (fi N)) => W N ω i l)
        (fun ω (l : Fin (fi N)) => v N ω (ix N (((oix N).symm i).1, l))) μ) :
    Integrable (fun ω => ms (od N) (groupedExec od fi oix ix kf W N ω [v N ω])) μ ∧
      (0 < od N → ems μ od (fun N ω => groupedExec od fi oix ix kf W N ω [v N ω]) N
        = kf N ^ 2 * s N ^ 2 * (fi N * ems μ d v N)) := by
  let _ : MeasureSpace Ω := ⟨μ⟩
  set X : Fin (od N) → Fin (fi N) → Ω → ℝ := fun i l ω => v N ω (ix N (((oix N).symm i).1, l))
  set Y : Fin (od N) → Ω → ℝ := fun i ω =>
    Ops.linear (kf N) (fun (i' : Fin (od N)) (l : Fin (fi N)) => W N ω i' l) (fun l => X i l ω) i
  have hval : ∀ ω, ms (od N) (groupedExec od fi oix ix kf W N ω [v N ω]) = (∑ i, Y i ω ^ 2) / od N := fun ω =>
      by
    rw [ms, Finset.sum_range]
    simp [groupedExec, Y, X]
  have hX : ∀ i l, MemLp (X i l) 2 μ := fun i l => hx _
  have hYint : ∀ i, Integrable (fun ω => Y i ω ^ 2) μ := fun i =>
    integrable_sq_linear_row (W := fun ω (i' : Fin (od N)) (l : Fin (fi N)) => W N ω i' l)
      (x := fun ω l => X i l ω) (kf N) i (hrow i).1 (hX i) (hrow i).2.2.2
  refine ⟨(integrable_finsetSum _ fun i _ => hYint i).div_const _ |>.congr
    (Filter.Eventually.of_forall fun ω => (hval ω).symm), fun hm => ?_⟩
  have hY : ∀ i, ∫ ω, Y i ω ^ 2 ∂μ = kf N ^ 2 * (s N ^ 2 * ∑ l, ∫ ω, X i l ω ^ 2 ∂μ) := fun i =>
    linear_init_forward_identity_holds (od N) (fi N) (kf N) (s N) (fun i' l ω => W N ω i' l) (X i) i
      (hrow i).1 (hX i) (hrow i).2.1 (hrow i).2.2.1 (hrow i).2.2.2
  set F : Fin (G N) → ℝ := fun g => ∑ l, ∫ ω, v N ω (ix N (g, l)) ^ 2 ∂μ
  have hsum : ∑ i, ∫ ω,
      Y i ω ^ 2 ∂μ = kf N ^ 2 * s N ^ 2 * (O N * ∑ j : Fin (d N), ∫ ω, v N ω j ^ 2 ∂μ) := by
    simp only [hY, X]
    rw [← Equiv.sum_comp (oix N) (fun i => kf N ^ 2 * (s N ^ 2 * F ((oix N).symm i).1)), Fintype.sum_prod_type]
    simp only [Equiv.symm_apply_apply, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [← sum_member (ix N) (fun j => ∫ ω, v N ω j ^ 2 ∂μ), Finset.mul_sum, Finset.mul_sum]
    exact Finset.sum_congr rfl fun g _ => by ring
  have hin : ems μ d v N = (∑ j : Fin (d N), ∫ ω, v N ω j ^ 2 ∂μ) / d N := by
    simp only [ems, ms, Finset.sum_range]
    rw [integral_div, integral_finsetSum _ fun l _ => (hx l).integrable_sq]
  have hGO : (G N : ℝ) * O N = od N := by exact_mod_cast (by simpa using Fintype.card_congr (oix N))
  have hGf : (G N : ℝ) * fi N = d N := by exact_mod_cast (by simpa using Fintype.card_congr (ix N))
  have hm0 : (od N : ℝ) ≠ 0 := by positivity
  have hG : (G N : ℝ) ≠ 0 := fun h => hm0 (by rw [← hGO, h, zero_mul])
  have hO : (O N : ℝ) ≠ 0 := fun h => hm0 (by rw [← hGO, h, mul_zero])
  simp only [ems]
  rw [integral_congr_ae (Filter.Eventually.of_forall hval), integral_div,
    integral_finsetSum _ fun i _ => hYint i, hsum, ← ems, hin, ← hGO, ← hGf]
  rcases eq_or_ne (fi N : ℝ) 0 with hf | hf
  · have hd : d N = 0 := by exact_mod_cast (show (d N : ℝ) = 0 by rw [← hGf, hf, mul_zero])
    have h0 : ∑ j : Fin (d N), ∫ ω, v N ω j ^ 2 ∂μ = 0 := by
      rw [show (Finset.univ : Finset (Fin (d N))) = ∅ from Finset.univ_eq_empty_iff.mpr (by rw [hd]; infer_instance),
        Finset.sum_empty]
    rw [h0, hf]
    simp
  · field_simp

omit [MeasurableSpace Ω] in
/-- The batched grouped op's output is measurable where its rows and its input are (any σ-algebra). -/
theorem measurable_groupedExec {mΩ : MeasurableSpace Ω} {G O d od fi : ℝ → ℕ}
    {oix : ∀ N, Fin (G N) × Fin (O N) ≃ Fin (od N)} {ix : ∀ N, Fin (G N) × Fin (fi N) ≃ Fin (d N)}
        {kf : ℝ → ℝ}
    {W : ℝ → Ω → ℕ → ℕ → ℝ} {x : ℝ → Ω → ℕ → ℝ} {N : ℝ}
    (hW : ∀ i < od N, Measurable[mΩ] fun ω (l : Fin (fi N)) => W N ω i l)
    (hx : Measurable[mΩ] fun ω (l : Fin (d N)) => x N ω l) :
    Measurable[mΩ] fun ω (i : Fin (od N)) => groupedExec od fi oix ix kf W N ω [x N ω] i := by
  refine measurable_pi_iff.mpr fun i => ?_
  simp only [groupedExec, i.2, dite_true, List.headD_cons, Ops.linear_apply]
  exact (Finset.measurable_sum _ fun j _ =>
    ((measurable_pi_apply j).comp (hW i i.2)).mul ((measurable_pi_apply _).comp hx)).mul_const _

/-- **A batched grouped op at init is locally sound** under `Pre.groupedBatched C`: on an input within a certificate
    of exponent `x`, the executed block-diagonal op is within the certificate of the engine's generated forward rule
    (linear's, σ + fan_in/2 + x + factor with the per-member fan-in) with the constants `linearκ C` (upper
    `b sHi kHi hi`, lower `a sLo kLo lo` when the input's is declared, threshold `max N0 C.N0`); no law fact, its
    sources the weight's and the input's. -/
theorem grouped_batched_kindSound (C : LinearConsts) : KindSound "grouped" (groupedBatched (Ω := Ω) C) := by
  intro A r _ asm S n μ ins od hk hpre cs c hcs _ hc
  obtain ⟨d, v, σ, k, mu, g, kf, s, W, p, G, O, fi, oix, ix, hd, hv, hp, hpn, -, hng, hf, hcoh, hexec, hκ, hlaw, hS,
    hμ, ha, hsLo, hkLo, hsr, hb⟩ := hpre
  have := hμ
  have hdraw : drawOf n.op.op.kind = some .param := by rw [hk]; rfl
  have hkind : ∃ rs, Gen.forwardRules n.op.op.kind = some rs ∧ rs.forward = Gen.linearForward := by
    rw [hk]
    exact ⟨_, rfl, rfl⟩
  have hsrc : n.op.src = some [p] := by simp [FOp.src, hdraw, hp, hpn]
  obtain ⟨cx, e, ⟨hcx, hfx⟩, he, hfresh, rfl⟩ := certify_one hd hv hcs hc
  rw [hp] at hng he
  have hval := linear_init_rule_val (A := A) (r := r) hkind hng hf hcoh he
  obtain ⟨D, hD, hpD⟩ : ∃ D, cx.deps = some D ∧ p ∉ D := by
    cases hD : cx.deps with
    | none => simp [Node.fresh, FOp.fresh, hsrc, hD] at hfresh
    | some D => exact ⟨D, rfl, by simpa [Node.fresh, FOp.fresh, hsrc, hD] using hfresh⟩
  simp only [hv, hexec, List.map_cons, List.map_nil]
  set vf := val A r (fans n.op.op).1
  set ξ := val A r cx.exp
  have hasm0 : (∀ t ∈ (Cert.of e (n.κ [cx]) (n.stated ++ cx.stated).eraseDups (n.law [cx]) (n.deps [cx])).stated,
      asm t) → ∀ t ∈ cx.stated, asm t := fun hasm t ht => hasm t (stated_sub (List.Subset.refl _) t ht)
  have hgain : ∀ N : ℝ, 1 ≤ N → C.N0 ≤ N → 0 < od N ∧ 0 ≤ kf N ^ 2 * s N ^ 2 * fi N ∧
      kf N ^ 2 * s N ^ 2 * fi N ≤ C.b * C.sHi * C.kHi * (N ^ (2 * val A r σ) * N ^ vf * N ^ (2 * val A r k)) ∧
      C.a * C.sLo * C.kLo * (N ^ (2 * val A r σ) * N ^ vf * N ^ (2 * val A r k)) ≤ kf N ^ 2 * s N ^ 2 * fi N ∧
      N ^ (2 * val A r e) = N ^ (2 * val A r σ) * N ^ vf * N ^ (2 * val A r k) * N ^ (2 * ξ) := fun N hN hN0 => by
    have hN' : 0 < N := by linarith
    have hbN := hb N hN hN0
    obtain ⟨-, hup, hlo⟩ := linear_gain_bounds ha hsLo (by positivity) (by positivity) hbN
    refine ⟨hbN.1, by positivity, hup, hlo, ?_⟩
    rw [hval, ← Real.rpow_add hN', ← Real.rpow_add hN', ← Real.rpow_add hN']
    ring_nf
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  all_goals
    obtain ⟨hxint, hxhold⟩ := hcx (hasm0 hasm)
    obtain ⟨-, hxdeps, hxm⟩ := hfx (hasm0 hasm)
    rw [hD] at hxdeps
  · have hfr := fun N (hN : 1 ≤ N) (hN0 : cx.N0 ≤ N) => grouped_ems (μ := μ) (oix := oix) (ix := ix) (kf := kf)
      (s := s) (fun l => memLp_of_ms (hxint N hN hN0) l.2
        ((measurable_pi_apply l).comp (hxm N hN)).aestronglyMeasurable)
      fun i => by
        obtain ⟨hmeas, h1, h2, h3⟩ := hsr N hN i i.2
        exact ⟨h1, h2, h3, indepFun_of_sources hS hpD hmeas
          (measurable_vec fun l => (measurable_pi_apply (ix N (((oix N).symm i).1, l))).comp (hxdeps N hN))⟩
    have hN0x : ∀ N, (n.κ [cx]).2.2 ≤ N → cx.N0 ≤ N := fun N h => by
      rw [hκ] at h
      exact le_of_max_le_left h
    refine ⟨fun N hN hN0 => (hfr N hN (hN0x N hN0)).1, ?_⟩
    simp only [Holds, Cert.of, hκ, linearκ]
    refine Within.mul hxhold (fun N => kf N ^ 2 * s N ^ 2 * fi N)
      (fun N => N ^ (2 * val A r σ) * N ^ vf * N ^ (2 * val A r k)) (le_max_left _ _) rfl lo_map
      (fun _ => by positivity) fun N hN hN0 => ?_
    obtain ⟨hm, h0, hup, hlo, hsc⟩ := hgain N hN ((le_max_right _ _).trans hN0)
    refine ⟨by rw [(hfr N hN ((le_max_left _ _).trans hN0)).2 hm]; ring, by rw [hsc], ems_nonneg μ d v N,
      by positivity, h0, hup, fun _ => hlo⟩
  · refine ⟨by simp only [Cert.of, hlaw]; exact lawHolds_unknown _ _ _ _ _, ?_,
      fun N hN => measurable_groupedExec (fun i hi => (hsr N hN i hi).1.mono ((hS N).1 p) le_rfl) (hxm N hN)⟩
    simp only [Cert.of]
    rw [Node.deps_one hsrc hD]
    intro N hN
    exact measurable_groupedExec (fun i hi => (hsr N hN i hi).1.mono
      (le_iSup₂ (f := fun l (_ : l ∈ ([p] ++ D).eraseDups) => S l N) p (by simp)) le_rfl)
      (measurable_deps_mono (fun l hl => by simp [hl]) (hxdeps N hN))

/-! ### Short convolution -/

/-- The rule's output exponent for a short convolution with random taps at init: σ + kernel/2 + x
    (claims.SHORTCONV_WINDOW's random-taps term). -/
theorem shortconv_rule_val {op : OpInfo} (hk : op.kind = "shortconv") {kt : Exp} (hkt : op.kernel = some kt)
    {js : List ℕ} {σ x e : Exp} {mu g : Option Exp} {ctx : Ctx}
        (hng : pretrainedShape (some ⟨some σ, mu, g⟩) = false)
    (h : (forwardNode op js (some ⟨some σ, mu, g⟩) ctx).rule [x] = some e) :
    val A r e = val A r σ + val A r kt / 2 + val A r x := by
  obtain ⟨ts, eff, hrun, -, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  have hrs : Gen.forwardRules op.kind = some Gen.shortconv := by rw [hk]; rfl
  simp [forwardPrim_gen hrs, RuleSet.runForward, Gen.shortconvForward, hkt, nth, need, Claim.exponent,
    Claim.termValue, Claims.SHORTCONV_WINDOW, StateT.run] at hrun
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun)
  simp only [maxList, List.foldl_nil, Option.some.injEq] at hm
  subst hm
  simp
  ring

/-- Each of `T` positions lies in at least one (its own tap, `K ≥ 1`) and at most `K` of the zero-padded windows:
    `Σ_t e_t ≤ Σ_t Σ_(j < K, j ≤ t) e_(t−j) ≤ K Σ_t e_t` for `e ≥ 0`. -/
theorem window_sum_bounds {T K : ℕ} (hK : 1 ≤ K) (e : ℕ → ℝ) (he : ∀ u, 0 ≤ e u) :
    ∑ t : Fin T, e t ≤ ∑ t : Fin T, ∑ j : Fin K, (if (j : ℕ) ≤ t then e (t - j) else 0) ∧
      ∑ t : Fin T, ∑ j : Fin K, (if (j : ℕ) ≤ t then e (t - j) else 0) ≤ K * ∑ t : Fin T, e t := by
  have hnn : ∀ (t : Fin T) (j : Fin K), 0 ≤ if (j : ℕ) ≤ t then e (t - j) else 0 := fun _ _ => by
    split_ifs
    exacts [he _, le_rfl]
  refine ⟨Finset.sum_le_sum fun t _ => ?_, ?_⟩
  · simpa using Finset.single_le_sum (fun j _ => hnn t j) (Finset.mem_univ (⟨0, hK⟩ : Fin K))
  rw [Finset.sum_comm]
  calc ∑ j : Fin K, ∑ t : Fin T, (if (j : ℕ) ≤ t then e (t - j) else 0) ≤ ∑ _j : Fin K, ∑ t : Fin T,
      e t := by
        refine Finset.sum_le_sum fun j _ => ?_
        rw [Fin.sum_univ_eq_sum_range (fun t => if (j : ℕ) ≤ t then e (t - j) else 0), Fin.sum_univ_eq_sum_range e,
          ← Finset.sum_filter, show (Finset.range T).filter (fun t => (j : ℕ) ≤ t) = Finset.Ico (j : ℕ) T by
            ext; simp; omega, Finset.sum_Ico_eq_sum_range]
        simp only [Nat.add_sub_cancel_left]
        exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono (Nat.sub_le _ _)) fun _ _ _ => he _
    _ = _ := by simp

/-- The short convolution's output mean square at `N`: integrable, and `s² E ms(x) ≤ E ms(y) ≤ s² K E ms(x)`
    (`shortconv_window_identity_holds` per output entry, its taps independent of its window; `window_sum_bounds`). -/
theorem shortconv_ems {μ : Measure Ω} [IsProbabilityMeasure μ] {B T Ch d K : ℝ → ℕ}
    {ix : ∀ N, (Fin (B N) × Fin (T N)) × Fin (Ch N) ≃ Fin (d N)} {v : ℝ → Ω → ℕ → ℝ}
        {s : ℝ → ℝ}
    {W : ℝ → Ω → ℕ → ℕ → ℝ} {N : ℝ} (hK : 1 ≤ K N)
        (hx : ∀ l : Fin (d N), MemLp (fun ω => v N ω l) 2 μ)
    (hrow : ∀ c : Fin (Ch N), (∀ j : Fin (K N), MemLp (fun ω => W N ω c j) 2 μ) ∧
      (∀ j j' : Fin (K N), j ≠ j' → ∫ ω, W N ω c j * W N ω c j' ∂μ = 0) ∧
      ∀ j : Fin (K N), ∫ ω, W N ω c j ^ 2 ∂μ = s N ^ 2)
    (hind : ∀ (bt : Fin (B N) × Fin (T N)) (c : Fin (Ch N)), IndepFun (fun ω (j : Fin (K N)) => W N ω c j)
      (fun ω (j : Fin (K N)) => shortconvWindow ix N (v N ω) bt c j) μ) :
    Integrable (fun ω => ms (d N) (shortconvWindowExec K ix W N ω [v N ω])) μ ∧
      s N ^ 2 * ems μ d v N ≤ ems μ d (fun N ω => shortconvWindowExec K ix W N ω [v N ω]) N ∧
      ems μ d (fun N ω => shortconvWindowExec K ix W N ω [v N ω]) N ≤ s N ^ 2 * K N * ems μ d v N := by
  let _ : MeasureSpace Ω := ⟨μ⟩
  set u : (Fin (B N) × Fin (T N)) × Fin (Ch N) → Fin (K N) → Ω → ℝ := fun tc j ω =>
    shortconvWindow ix N (v N ω) tc.1 tc.2 j
  set Y : (Fin (B N) × Fin (T N)) × Fin (Ch N) → Ω → ℝ := fun tc ω =>
      ∑ j : Fin (K N), W N ω tc.2 j * u tc j ω
  have hval : ∀ ω, ms (d N) (shortconvWindowExec K ix W N ω [v N ω]) = (∑ tc, Y tc ω ^ 2) / d N := fun ω => by
    rw [ms, Finset.sum_range, ← Equiv.sum_comp (ix N).symm (fun tc => Y tc ω ^ 2)]
    simp [shortconvWindowExec_apply, Y, u]
  have hu : ∀ tc j, MemLp (u tc j) 2 μ := fun tc j => by
    simp only [u, shortconvWindow]
    split_ifs
    exacts [hx _, memLp_const 0]
  have hYint : ∀ tc, Integrable (fun ω => Y tc ω ^ 2) μ := fun tc =>
    (integrable_sq_linear_row (W := fun ω (c : Fin (Ch N)) (j : Fin (K N)) => W N ω c j)
      (x := fun ω j => u tc j ω) 1 tc.2 (hrow tc.2).1 (hu tc) (hind tc.1 tc.2)).congr
      (Filter.Eventually.of_forall fun ω => by simp [Ops.linear_apply, Y])
  set e : Fin (Ch N) → Fin (B N) → ℕ → ℝ := fun c b t =>
    if h : t < T N then ∫ ω, v N ω (ix N ((b, ⟨t, h⟩), c)) ^ 2 ∂μ else 0
  have he : ∀ c b t, 0 ≤ e c b t := fun c b t => by
    simp only [e]
    split_ifs
    exacts [integral_nonneg fun _ => sq_nonneg _, le_rfl]
  have hY : ∀ tc, ∫ ω, Y tc ω ^ 2 ∂μ = s N ^ 2 * ∑ j : Fin (K N),
      (if (j : ℕ) ≤ tc.1.2 then e tc.2 tc.1.1 (tc.1.2 - j) else 0) := fun tc => by
    refine (shortconv_window_identity_holds.1 (K N) (s N) (fun j ω => W N ω tc.2 j) (u tc) (hrow tc.2).1 (hu tc)
      (hrow tc.2).2.1 (hrow tc.2).2.2 (hind tc.1 tc.2)).trans ?_
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [u, shortconvWindow, e]
    split_ifs with h h'
    · rfl
    · exact absurd (lt_of_le_of_lt (Nat.sub_le _ _) tc.1.2.2) h'
    · simp
  have hSx : ∑ j : Fin (d N), ∫ ω, v N ω j ^ 2 ∂μ = ∑ c : Fin (Ch N), ∑ b : Fin (B N), ∑ t : Fin (T N),
      e c b t := by
    rw [← Equiv.sum_comp (ix N) (fun j => ∫ ω, v N ω j ^ 2 ∂μ), Fintype.sum_prod_type, Finset.sum_comm]
    simp [e, Fintype.sum_prod_type]
  have hSy : ∑ tc, ∫ ω, Y tc ω ^ 2 ∂μ = s N ^ 2 * ∑ c : Fin (Ch N), ∑ b : Fin (B N), ∑ t : Fin (T N),
      ∑ j : Fin (K N), (if (j : ℕ) ≤ t then e c b (t - j) else 0) := by
    have hcomm : ∀ F : Fin (B N) → Fin (T N) → Fin (Ch N) →
        ℝ, ∑ b, ∑ t, ∑ c, F b t c = ∑ c, ∑ b, ∑ t, F b t c :=
      fun F => (Finset.sum_congr rfl fun b _ => Finset.sum_comm).trans Finset.sum_comm
    simp only [hY, Fintype.sum_prod_type, ← Finset.mul_sum]
    exact congrArg _ (hcomm _)
  have hin : ems μ d v N = (∑ j : Fin (d N), ∫ ω, v N ω j ^ 2 ∂μ) / d N := by
    simp only [ems, ms, Finset.sum_range]
    rw [integral_div, integral_finsetSum _ fun l _ => (hx l).integrable_sq]
  have hout : ems μ d (fun N ω => shortconvWindowExec K ix W N ω [v N ω]) N =
      (∑ tc, ∫ ω, Y tc ω ^ 2 ∂μ) / d N := by
    simp only [ems]
    rw [integral_congr_ae (Filter.Eventually.of_forall hval), integral_div,
      integral_finsetSum _ fun i _ => hYint i]
  refine ⟨(integrable_finsetSum _ fun i _ => hYint i).div_const _ |>.congr
    (Filter.Eventually.of_forall fun ω => (hval ω).symm), ?_, ?_⟩
  all_goals
    rw [hout, hin, hSy, hSx]
    have hb := fun c b => window_sum_bounds (T := T N) hK (e c b) (he c b)
  · rw [← mul_div_assoc]
    exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun c _ =>
      Finset.sum_le_sum fun b _ => (hb c b).1) (sq_nonneg _)) (Nat.cast_nonneg _)
  · calc (s N ^ 2 * ∑ c : Fin (Ch N), ∑ b : Fin (B N), ∑ t : Fin (T N), ∑ j : Fin (K N),
          (if (j : ℕ) ≤ t then e c b (t - j) else 0)) / d N
        ≤ (s N ^ 2 * ∑ c : Fin (Ch N), ∑ b : Fin (B N), K N * ∑ t : Fin (T N), e c b t) / d N := by
          gcongr with c _ b
          exact (hb c b).2
      _ = _ := by simp only [← Finset.mul_sum]; ring

omit [MeasurableSpace Ω] in
/-- A window entry is measurable where the input is (any σ-algebra). -/
theorem measurable_shortconvWindow {mΩ : MeasurableSpace Ω} {B T Ch d : ℝ → ℕ}
    {ix : ∀ N, (Fin (B N) × Fin (T N)) × Fin (Ch N) ≃ Fin (d N)} {x : ℝ → Ω → ℕ → ℝ} {N : ℝ}
    (hx : Measurable[mΩ] fun ω (l : Fin (d N)) => x N ω l) (bt : Fin (B N) × Fin (T N)) (c : Fin (Ch N)) (j : ℕ) :
    Measurable[mΩ] fun ω => shortconvWindow ix N (x N ω) bt c j := by
  unfold shortconvWindow
  split_ifs
  exacts [(measurable_pi_apply (ix N ((bt.1, ⟨bt.2 - j, lt_of_le_of_lt (Nat.sub_le _ _) bt.2.2⟩), c))).comp hx,
    measurable_const]

omit [MeasurableSpace Ω] in
/-- The short convolution's output is measurable where its taps and its input are (any σ-algebra). -/
theorem measurable_shortconvWindowExec {mΩ : MeasurableSpace Ω} {B T Ch d K : ℝ → ℕ}
    {ix : ∀ N, (Fin (B N) × Fin (T N)) × Fin (Ch N) ≃ Fin (d N)} {W : ℝ → Ω → ℕ → ℕ → ℝ}
        {x : ℝ → Ω → ℕ → ℝ} {N : ℝ}
    (hW : ∀ c < Ch N, Measurable[mΩ] fun ω (j : Fin (K N)) => W N ω c j)
    (hx : Measurable[mΩ] fun ω (l : Fin (d N)) => x N ω l) :
    Measurable[mΩ] fun ω (i : Fin (d N)) => shortconvWindowExec K ix W N ω [x N ω] i := by
  refine measurable_pi_iff.mpr fun i => ?_
  simp only [shortconvWindowExec_apply, i.2, dite_true, List.headD_cons]
  exact Finset.measurable_sum _ fun j _ => ((measurable_pi_apply j).comp (hW _ ((ix N).symm i).2.2)).mul
    (measurable_shortconvWindow hx _ _ _)

/-- **A short convolution with random taps at init is locally sound** under `Pre.shortconvRandomTaps C`: on an input
    within a certificate of exponent `x`, the executed convolution is within the certificate of the engine's
    generated forward rule (σ + kernel/2 + x, the kernel's exponent 0 on the ray) with the constants
    `shortconvκ C`: upper `b CK hi`, lower `a lo` when the input's is declared, threshold `max N0 C.N0`; no law
    fact, its sources the taps' and the input's. -/
theorem shortconv_kindSound (C : ShortconvConsts) : KindSound "shortconv" (shortconvRandomTaps (Ω := Ω) C) := by
  intro A r _ asm S n μ ins od hk hpre cs c hcs _ hc
  obtain ⟨d, v, σ, kt, mu, g, B, T, Ch, K, ix, s, W, p, hd, hv, hod, hp, hpn, hng, hkt, hkt0, hexec, hκ, hlaw, hS,
      hμ,
    ha, hsr, hb⟩ := hpre
  subst hod
  have := hμ
  have hdraw : drawOf n.op.op.kind = some .param := by rw [hk]; rfl
  have hsrc : n.op.src = some [p] := by simp [FOp.src, hdraw, hp, hpn]
  obtain ⟨cx, e, ⟨hcx, hfx⟩, he, hfresh, rfl⟩ := certify_one hd hv hcs hc
  rw [hp] at hng he
  have hval := shortconv_rule_val (A := A) (r := r) hk hkt hng he
  rw [hkt0, zero_div, add_zero] at hval
  obtain ⟨D, hD, hpD⟩ : ∃ D, cx.deps = some D ∧ p ∉ D := by
    cases hD : cx.deps with
    | none => simp [Node.fresh, FOp.fresh, hsrc, hD] at hfresh
    | some D => exact ⟨D, rfl, by simpa [Node.fresh, FOp.fresh, hsrc, hD] using hfresh⟩
  simp only [hv, hexec, List.map_cons, List.map_nil]
  have hasm0 : (∀ t ∈ (Cert.of e (n.κ [cx]) (n.stated ++ cx.stated).eraseDups (n.law [cx]) (n.deps [cx])).stated,
      asm t) → ∀ t ∈ cx.stated, asm t := fun hasm t ht => hasm t (stated_sub (List.Subset.refl _) t ht)
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  all_goals
    obtain ⟨hxint, hxhold⟩ := hcx (hasm0 hasm)
    obtain ⟨-, hxdeps, hxm⟩ := hfx (hasm0 hasm)
    rw [hD] at hxdeps
  · have hems := fun N (hN : 1 ≤ N) (hN0 : cx.N0 ≤ N) (hK : 1 ≤ K N) =>
      shortconv_ems (μ := μ) (ix := ix) (s := s)
      hK (fun l => memLp_of_ms (hxint N hN hN0) l.2 ((measurable_pi_apply l).comp (hxm N hN)).aestronglyMeasurable)
      (fun c => (hsr N hN c c.2).2) fun bt c => indepFun_of_sources hS hpD (hsr N hN c c.2).1
        (measurable_vec fun j => measurable_shortconvWindow (hxdeps N hN) bt c j)
    refine ⟨fun N hN hN0 => ?_, ?_, fun N hN hN0 => ?_⟩
    · simp only [Cert.of, hκ, shortconvκ] at hN0
      obtain ⟨hint⟩ : Nonempty (Integrable (fun ω => ms (od N) (shortconvWindowExec K ix W N ω [v N ω])) μ) :=
          by
        rcases Nat.lt_or_ge (K N) 1 with hK | hK
        · refine ⟨(integrable_const 0).congr (Filter.Eventually.of_forall fun ω => ?_)⟩
          simp [ms, shortconvWindowExec_apply, Nat.lt_one_iff.mp hK]
        · exact ⟨(hems N hN ((le_max_left _ _).trans hN0) hK).1⟩
      exact hint
    · simp only [Cert.of, hκ, shortconvκ]
      intro l hl
      obtain ⟨l0, hl0, rfl⟩ := Option.map_eq_some_iff.mp hl
      exact mul_pos ha (hxhold.1 l0 hl0)
    simp only [Cert.of, hκ, shortconvκ] at hN0
    obtain ⟨hK, hKC, hslo, hshi⟩ := hb N hN ((le_max_right _ _).trans hN0)
    obtain ⟨-, hlo, hup⟩ := hems N hN ((le_max_left _ _).trans hN0) hK
    obtain ⟨hxu, hxl⟩ := hxhold.2 N hN ((le_max_left _ _).trans hN0)
    have hN' : 0 < N := by linarith
    have hsc : N ^ (2 * val A r e) = N ^ (2 * val A r σ) * N ^ (2 * val A r cx.exp) := by
      rw [hval, ← Real.rpow_add hN']
      ring_nf
    have hPσ : 0 ≤ N ^ (2 * val A r σ) := Real.rpow_nonneg hN'.le _
    have hPx : 0 ≤ N ^ (2 * val A r cx.exp) := Real.rpow_nonneg hN'.le _
    have hex := ems_nonneg μ od v N
    simp only [Cert.of, hκ, shortconvκ, hsc]
    refine ⟨hup.trans ?_, fun l hl => ?_⟩
    · calc s N ^ 2 * K N * ems μ od v N ≤ (C.b * N ^ (2 * val A r σ)) * C.CK *
        (cx.hi * N ^ (2 * val A r cx.exp)) :=
            mul_le_mul (mul_le_mul hshi hKC (Nat.cast_nonneg _) ((sq_nonneg _).trans hshi)) hxu hex
              (mul_nonneg ((sq_nonneg _).trans hshi) (by linarith [show (1 : ℝ) ≤ K N by exact_mod_cast hK]))
        _ = _ := by ring
    · obtain ⟨l0, hl0, rfl⟩ := Option.map_eq_some_iff.mp hl
      calc C.a * l0 * (N ^ (2 * val A r σ) * N ^ (2 * val A r cx.exp))
          = (C.a * N ^ (2 * val A r σ)) * (l0 * N ^ (2 * val A r cx.exp)) := by ring
        _ ≤ s N ^ 2 * ems μ od v N := mul_le_mul hslo (hxl l0 hl0) (by positivity [hxhold.1 l0 hl0]) (sq_nonneg _)
        _ ≤ _ := hlo
  · refine ⟨by simp only [Cert.of, hlaw]; exact lawHolds_unknown _ _ _ _ _, ?_,
      fun N hN => measurable_shortconvWindowExec (fun c hc => (hsr N hN c hc).1.mono ((hS N).1 p) le_rfl) (hxm N hN)⟩
    simp only [Cert.of]
    rw [Node.deps_one hsrc hD]
    intro N hN
    exact measurable_shortconvWindowExec (fun c hc => (hsr N hN c hc).1.mono
      (le_iSup₂ (f := fun l (_ : l ∈ ([p] ++ D).eraseDups) => S l N) p (by simp)) le_rfl)
      (measurable_deps_mono (fun l hl => by simp [hl]) (hxdeps N hN))

/-! ### Non-vacuity: Gaussian weights on a growing ray -/

/-- A batched grouped op of two members, parameter `W_h1` (σ = 0, per-member fan-in width, factor 1), reading
    tensor 0. -/
def groupedWitnessOp : FOp :=
  ⟨{ kind := "grouped", fn := "-", paramName := some "W_h1", paramFanIn := Mlp2.width 1,
     paramFanOut := Mlp2.width 1, positions := some Exp.one, normKind := "-", batched := true,
     inputSizes := [Mlp2.width 1], outputSize := Mlp2.width 1, outputName := "W_h1" }, [0],
   some { sigma := some Exp.one, mu := some (Mlp2.width (-1)), grown := some (Mlp2.width (-1)) },
   { assumptions := Mlp2.assumptions, factor := some Exp.one, exact := some Exp.one }⟩

/-- `groupedWitnessOp` executed with two members of `⌈N⌉` rows on slices of `⌈N⌉` entries, iid N(0, 1)
    weights from `W_h1`'s block (row `i`, entry `l` at coordinate `(0, i ⌈N⌉ + l)`). -/
noncomputable def groupedWitness : Node (ℕ × ℕ → ℝ) where
  op := groupedWitnessOp
  exec := groupedExec (G := fun _ => 2) (O := fun N => ⌈N⌉₊) (fun N => 2 * ⌈N⌉₊) (fun N => ⌈N⌉₊)
    (fun _ => finProdFinEquiv) (fun _ => finProdFinEquiv) (fun _ => 1) fun N ω i l => 1 * ω (0, i * ⌈N⌉₊ + l)
  κ := linearκ ⟨1, 2, 1, 1, 1, 1, 1⟩

/-- **`groupedBatched` is satisfiable on a growing ray**, two-sided: on `groupedWitness` and `2⌈N⌉` iid N(0, 1)
    input entries (independent of the weights) the precondition holds and the rule certifies the output (exponent
    width^(1/2)) with a lower constant. -/
theorem grouped_batched_witness (asm : String → Prop) :
    groupedBatched ⟨1, 2, 1, 1, 1, 1, 1⟩ wA (fun _ => 1) asm witnessSrc groupedWitness gaussianEntries
        ⟨[fun N => 2 * ⌈N⌉₊], [gaussRow 0 fun _ => 1]⟩ (fun N => 2 * ⌈N⌉₊) ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries (fun N => 2 * ⌈N⌉₊) (gaussRow 0 fun _ => 1)
        (gaussRowCert one) ∧
      ∃ c, groupedWitness.certify [gaussRowCert one] = some c ∧ c.lo = some 1 := by
  refine ⟨⟨_, _, Exp.one, Exp.one, _, _, fun _ => 1, fun _ => 1, _, "W_h1", fun _ => 2, fun N => ⌈N⌉₊,
    fun N => ⌈N⌉₊, fun _ => finProdFinEquiv, fun _ =>
        finProdFinEquiv, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
    rfl, rfl, witnessSrc_sources, inferInstance, one_pos, one_pos, one_pos,
    fun N _ => srcRows_of_gaussRows (gaussRows_coords (fun N i l => (0, i * ⌈N⌉₊ + l))
      (fun i l l' h => Fin.ext (by simp only [Prod.mk.injEq] at h; omega))
      fun i _ l hl => by
        show (0, _) ∈ witnessBlocks "W_h1" N
        simp only [witnessBlocks, ↓reduceIte]
        exact (show 0 < ⌈N⌉₊ by omega)), fun N hN _ => ?_⟩,
    gaussRow_conc asm 0 (fun N _ => by simp) fun _ hN => Nat.mul_pos two_pos (wdim_pos hN), ?_⟩
  · obtain ⟨h0, hlo, hhi⟩ := ceil_bounds hN
    have hfan : (fans groupedWitnessOp.op).1 = Mlp2.width 1 := rfl
    simp only [groupedWitness, hfan, val_wwidth, val_one, mul_zero, Real.rpow_zero, Rat.cast_one, Real.rpow_one,
      one_pow]
    exact ⟨by omega, hlo, hhi, by norm_num⟩
  · have : ((forwardNode groupedWitnessOp.op groupedWitnessOp.inputs groupedWitnessOp.p
        groupedWitnessOp.ctx).rule [Exp.one]).isSome = true := by decide +kernel
    obtain ⟨e, he⟩ := Option.isSome_iff_exists.mp this
    have hfr : groupedWitness.fresh [gaussRowCert one] = true := rfl
    refine ⟨_, by simp only [Node.certify, hfr, ↓reduceIte]; exact congrArg (Option.map _) he, ?_⟩
    simp [Cert.of, groupedWitness, linearκ, gaussRowCert]

/-- A broadcast grouped op with `W_h1`'s scales: `witnessNode` of kind `grouped`. -/
noncomputable def groupedFreshWitness : Node (ℕ × ℕ → ℝ) :=
  { witnessNode with op := { witnessNode.op with op := { witnessNode.op.op with kind := "grouped" } } }

/-- **`freshGaussianLinear` is satisfiable for `grouped`, two-sided**: `groupedFreshWitness` with iid Gaussian weights
    of variance `N^(-1)` from `W_h1`'s block on `⌈N⌉` iid N(0, N²) input entries (width¹, from the `input`
    block) is certified at exponent width¹ with constants `(1, 2)`. -/
theorem grouped_fresh_witness (asm : String → Prop) :
    freshGaussianLinear witnessConsts true wA (fun _ => 1) asm witnessSrc groupedFreshWitness gaussianEntries
        ⟨[wdim], [gaussRow 0 fun N => N]⟩ wdim ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries wdim (gaussRow 0 fun N => N)
          (gaussRowCert (Mlp2.width 1)) ∧
      ∃ c, groupedFreshWitness.certify [gaussRowCert (Mlp2.width 1)] = some c ∧ c.exp = Mlp2.width 1 ∧
          c.hi = 2 ∧
        c.lo = some 1 := by
  refine ⟨freshGaussianLinear_gaussian (n := groupedFreshWitness) asm witnessBlocks_disjoint
    (fun N i j hi _ => by simp [witnessBlocks, hi]) rfl rfl rfl rfl rfl rfl rfl rfl rfl _,
    gaussRow_conc asm 0 (fun N _ => width_sq N) fun _ hN => wdim_pos hN, ?_⟩
  have h : groupedFreshWitness.rule.rule [(gaussRowCert (Mlp2.width 1)).exp] = some (Mlp2.width 1) := by
    decide +kernel
  have hfr : groupedFreshWitness.fresh [gaussRowCert (Mlp2.width 1)] = true := by decide +kernel
  refine ⟨_, by rw [Node.certify]; simp only [hfr, ↓reduceIte, List.map_cons, List.map_nil]; rw [h]; rfl, ?_⟩
  simp [Cert.of, groupedFreshWitness, witnessNode, linearκ, witnessConsts, gaussRowCert]

/-- A short convolution, parameter `W_h1` (σ = width^(-1/2), a fixed kernel), reading tensor 0. -/
def shortconvWitnessOp : FOp :=
  ⟨{ kind := "shortconv", fn := "-", paramName := some "W_h1", kernel := some Exp.one, normKind := "-",
     inputSizes := [Mlp2.width 1], outputSize := Mlp2.width 1, outputName := "W_h1" }, [0],
   some { sigma := some (Mlp2.width (-1/2)), mu := some (Mlp2.width (-1)), grown := some (Mlp2.width (-1)) },
   { assumptions := Mlp2.assumptions, exact := some Exp.one }⟩

/-- The layout of 2 sequences of 2 positions of `⌈N⌉` channels. -/
noncomputable def seqLayout (N : ℝ) : (Fin 2 × Fin 2) × Fin ⌈N⌉₊ ≃ Fin (2 * 2 * ⌈N⌉₊) :=
  (finProdFinEquiv.prodCongr (Equiv.refl _)).trans finProdFinEquiv

/-- `shortconvWitnessOp` executed on 2 sequences of 2 positions of `⌈N⌉` channels with 2 taps per channel,
    `N^(-1/2)` times iid N(0, 1) from `W_h1`'s block (channel `c`, tap `j` at coordinate `(0, 2c + j)`). -/
noncomputable def shortconvWitness : Node (ℕ × ℕ → ℝ) where
  op := shortconvWitnessOp
  exec := shortconvWindowExec (B := fun _ => 2) (T := fun _ => 2) (Ch := fun N => ⌈N⌉₊) (fun _ => 2) seqLayout
    fun N ω c j => N ^ (-1/2 : ℝ) * ω (0, c * 2 + j)
  κ := shortconvκ ⟨1, 1, 2, 1⟩

/-- `shortconvRandomTaps` holds for `shortconvWitness` (each sequence's first position sees one tap, the zero
    padding) on any input of its size. -/
theorem shortconv_pre (asm : String → Prop) (v : ℝ → (ℕ × ℕ → ℝ) → ℕ → ℝ) :
    shortconvRandomTaps ⟨1, 1, 2, 1⟩ wA (fun _ => 1) asm witnessSrc shortconvWitness gaussianEntries
      ⟨[fun N => 2 * 2 * ⌈N⌉₊], [v]⟩ (fun N => 2 * 2 * ⌈N⌉₊) := by
  refine ⟨_, _, Mlp2.width (-1/2), Exp.one, _, _, fun _ => 2, fun _ => 2, fun N => ⌈N⌉₊, fun _ => 2, seqLayout,
    fun N => N ^ (-1/2 : ℝ), _, "W_h1", rfl, rfl, rfl, rfl, rfl, rfl, rfl, val_one _ _, rfl, rfl, rfl,
    witnessSrc_sources, inferInstance, one_pos,
    fun N _ => srcRows_of_gaussRows (gaussRows_coords (fun N c j => (0, c * 2 + j))
      (fun c j j' h => Fin.ext (by simp only [Prod.mk.injEq] at h; omega))
      fun c hc j _ => by
        simp only [witnessBlocks, ↓reduceIte]
        exact (show 0 < ⌈N⌉₊ by omega)), fun N hN _ => ?_⟩
  have hN' : 0 < N := by linarith
  refine ⟨by norm_num, by norm_num, ?_⟩
  rw [← Real.rpow_natCast, ← Real.rpow_mul hN'.le, val_wwidth]
  norm_num

/-- **`shortconvRandomTaps` is satisfiable on a growing ray**, two-sided: on `shortconvWitness` and `4⌈N⌉` iid
    N(0, 1) input entries (independent of the taps) the precondition holds and the rule certifies the output
    (exponent width^(-1/2)) with a lower constant. -/
theorem shortconv_witness (asm : String → Prop) :
    shortconvRandomTaps ⟨1, 1, 2, 1⟩ wA (fun _ => 1) asm witnessSrc shortconvWitness gaussianEntries
        ⟨[fun N => 2 * 2 * ⌈N⌉₊], [gaussRow 0 fun _ => 1]⟩ (fun N => 2 * 2 * ⌈N⌉₊) ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries (fun N => 2 * 2 * ⌈N⌉₊) (gaussRow 0 fun _ => 1)
        (gaussRowCert one) ∧
      ∃ c, shortconvWitness.certify [gaussRowCert one] = some c ∧ c.lo = some 1 := by
  refine ⟨shortconv_pre asm _,
    gaussRow_conc asm 0 (fun N _ => by simp) fun _ hN => Nat.mul_pos (by norm_num) (wdim_pos hN), ?_⟩
  have : ((forwardNode shortconvWitnessOp.op shortconvWitnessOp.inputs shortconvWitnessOp.p
      shortconvWitnessOp.ctx).rule [Exp.one]).isSome = true := by decide +kernel
  obtain ⟨e, he⟩ := Option.isSome_iff_exists.mp this
  have hfr : shortconvWitness.fresh [gaussRowCert one] = true := rfl
  refine ⟨_, by simp only [Node.certify, hfr, ↓reduceIte]; exact congrArg (Option.map _) he, ?_⟩
  simp [Cert.of, shortconvWitness, shortconvκ, gaussRowCert]

/-! ### A lookup: `freshGaussianLinear` at the fan-in a lookup's rule reads -/

/-- A lookup (`selects`: a linear map of a one-hot graph input), parameter `W_h1` (σ = width^(-1/2), a fixed
    vocabulary, fan-out width), reading tensor 0. -/
def lookupWitnessOp : FOp :=
  ⟨{ kind := "linear", fn := "-", paramName := some "W_h1", paramFanOut := Mlp2.width 1, selects := true,
     positions := some Exp.one, normKind := "-", inputSizes := [Exp.one], outputSize := Mlp2.width 1,
     outputName := "W_h1" }, [0],
   some { sigma := some (Mlp2.width (-1/2)), mu := some (Mlp2.width (-1)), grown := some (Mlp2.width (-1)) },
   { assumptions := Mlp2.assumptions, factor := some Exp.one, exact := some Exp.one }⟩

/-- `lookupWitnessOp` executed as `Ops.linear` of a vocabulary of 2 into `⌈N⌉` rows, iid N(0, 1/N) entries
    `(i, l)` of `W_h1`'s block. -/
noncomputable def lookupWitness : Node (ℕ × ℕ → ℝ) where
  op := lookupWitnessOp
  exec := linearExec (fun N => ⌈N⌉₊) (fun _ => 2) (fun _ => 1) fun N ω i l => N ^ (-1/2 : ℝ) * ω (i, l)
  κ := linearκ ⟨2, 2, 1, 1, 1, 1, 1⟩
  law := linearLaw ⟨2, 2, 1, 1, 1, 1, 1⟩ true

/-- The one-hot input `e_0` of a vocabulary of 2 (`x_0 = 1`, `x_1 = 0`): a lookup's input is a one-hot index by
    definition, so it stays deterministic. -/
def oneHot (l : ℕ) : ℝ := if l = 0 then 1 else 0

/-- **`freshGaussianLinear` is satisfiable on both of its branches**: the dense one (`freshGaussianLinear_witness`)
    and a lookup, two-sided: the one-hot `e_0` of a fixed vocabulary of 2 (exact mean square 1/2) read by
    `lookupWitness` meets the precondition (the rule reads fan-in N^0, so the vocabulary bounds are `[2, 2]`), and
    the rule certifies the output (exponent width^(-1/2)) with a lower constant. -/
theorem linear_fresh_witness (asm : String → Prop) :
    (freshGaussianLinear witnessConsts true wA (fun _ => 1) asm witnessSrc witnessNode gaussianEntries
        ⟨[fun N => ⌈N⌉₊], [fun _ _ _ => 1]⟩ (fun N => ⌈N⌉₊) ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries (fun N => ⌈N⌉₊) (fun _ _ _ => 1) onesCert ∧
      ∃ c, witnessNode.certify [onesCert] = some c) ∧
    freshGaussianLinear ⟨2, 2, 1, 1, 1, 1, 1⟩ true wA (fun _ => 1) asm witnessSrc lookupWitness gaussianEntries
        ⟨[fun _ => 2], [fun _ _ => oneHot]⟩ (fun N => ⌈N⌉₊) ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries (fun _ => 2) (fun _ _ => oneHot) (constCert (1/2) (1/2)) ∧
      ∃ c, lookupWitness.certify [constCert (1/2) (1/2)] = some c ∧ c.lo = some 1 := by
  refine ⟨freshGaussianLinear_witness asm, ?_⟩
  refine ⟨⟨_, _, Mlp2.width (-1/2), Exp.one, _, _, fun _ => 1, fun N => N ^ (-1/2 : ℝ), _, "W_h1", rfl, rfl, rfl,
    rfl, rfl, rfl, rfl, rfl, rfl, rfl, witnessSrc_sources, inferInstance, by norm_num, one_pos, one_pos,
    ⟨fun N ω i l => ω (i, l), rfl, fun N _ => gaussRows_coords (fun _ i l => (i, l))
      (fun i l l' h => Fin.ext (by simpa using h)) fun i hi l _ => by simp [witnessBlocks, hi]⟩,
    fun N hN _ => ?_⟩, constCert_conc asm _ (by norm_num) (fun _ _ => by simp [ms, oneHot])
      (fun _ _ => by simp [ms4, oneHot]), ?_⟩
  · have hN' : 0 < N := by linarith
    have hfan : (fans lookupWitness.op.op).1 = Exp.one.smul lookupFanIn := rfl
    have hz : val wA (fun _ => 1) (Exp.one.smul lookupFanIn) = 0 := by simp
    simp only [hfan, hz, val_wwidth, val_one, mul_zero, Real.rpow_zero, one_pow, le_refl, and_true, mul_one,
      Nat.cast_ofNat]
    refine ⟨Nat.ceil_pos.mpr hN', by norm_num, ?_⟩
    rw [← Real.rpow_natCast, ← Real.rpow_mul hN'.le]
    norm_num
  · have : ((forwardNode lookupWitnessOp.op lookupWitnessOp.inputs lookupWitnessOp.p
        lookupWitnessOp.ctx).rule [Exp.one]).isSome = true := by decide +kernel
    obtain ⟨e, he⟩ := Option.isSome_iff_exists.mp this
    have hfr : lookupWitness.fresh [constCert (1/2) (1/2)] = true := rfl
    refine ⟨_, by simp only [Node.certify, hfr, ↓reduceIte]; exact congrArg (Option.map _) he, ?_⟩
    simp [Cert.of, lookupWitness, linearκ, constCert]

end TensorEngine.AbsInt
