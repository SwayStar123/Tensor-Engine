/- Forward per-op hypotheses discharged from the proven claim identities, continued (the semantics of Link3.lean:
   a tensor's quantity is its expected mean square `EQ`): the linear map at init, the score contraction at init (one
   query row of scores), the causal softmax row under spread (bounded-score) attention, attention over
   mean-plus-noise values, and a two-part concatenation. The claims' own hypotheses remain hypotheses (stated in each
   docstring). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RuleCheck.Link3

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- The product of two independent L² variables is L². -/
theorem memLp_two_mul_of_indep {α : Type} [MeasureSpace α] [IsProbabilityMeasure (volume : Measure α)]
    {f g : α → ℝ} (hf : MemLp f 2) (hg : MemLp g 2) (h : IndepFun f g) : MemLp (fun ω => f ω * g ω) 2 := by
  refine (memLp_two_iff_integrable_sq (hf.aestronglyMeasurable.mul hg.aestronglyMeasurable)).2 ?_
  have hi := (h.comp (measurable_id.pow_const 2) (measurable_id.pow_const 2)).integrable_mul hf.integrable_sq
    hg.integrable_sq
  refine hi.congr (ae_of_all _ fun ω => ?_)
  simp only [Function.comp, id, Pi.mul_apply]; ring

/-- E ms(X) = (Σ_j E X_j²) / n for a vector of L² entries. -/
theorem EQ_eq_sum {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (N : ℝ) (hX : ∀ j, MemLp (fun ω => X N ω j) 2) :
    EQ Ω n X N = (∑ j, ∫ ω, (X N ω j) ^ 2) / n N := by
  unfold EQ
  simp only [Ops.meanSquare_eq]
  rw [integral_div, integral_finset_sum _ fun j _ => (hX j).integrable_sq]

theorem msInt_of_memLp {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (hX : ∀ N j, MemLp (fun ω => X N ω j) 2) : MsInt Ω n X := fun N => by
  simp only [Ops.meanSquare_eq]
  exact (integrable_finset_sum _ fun j _ => (hX N j).integrable_sq).div_const _

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- claims.LINEAR_INIT_FORWARD on every output row, as expected mean squares: each row of W (orthogonal entries of
    second moment sd², in L²) independent of x (entries in L²) gives E ms(k W x) = k² sd² n E ms(x). -/
theorem EQ_linear_init (m nn : ℝ → ℕ) (kf sd : ℝ → ℝ) (W : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ)
    (X : ∀ N, Ω N → Fin (nn N) → ℝ) (N : ℝ) (hmpos : (0 : ℝ) < m N) (hnpos : (0 : ℝ) < nn N)
    (hW2 : ∀ i j, MemLp (W N i j) 2) (hX2 : ∀ j, MemLp (fun ω => X N ω j) 2)
    (horth : ∀ i j j', j ≠ j' → ∫ ω, W N i j ω * W N i j' ω = 0) (hsd : ∀ i j, ∫ ω, (W N i j ω) ^ 2 = sd N ^ 2)
    (hind : ∀ i, IndepFun (fun ω j => W N i j ω) (fun ω j => X N ω j)) :
    EQ Ω m (fun N ω => Ops.linear (kf N) (fun i j => W N i j ω) (X N ω)) N
      = kf N ^ 2 * sd N ^ 2 * ((nn N : ℝ) * EQ Ω nn X N) := by
  -- each output entry is in L² (a finite sum of products of independent L² variables)
  have hY2 : ∀ i, MemLp (fun ω => Ops.linear (kf N) (fun i j => W N i j ω) (X N ω) i) 2 := by
    intro i
    have hprod : ∀ j, MemLp (fun ω => W N i j ω * X N ω j) 2 := fun j =>
      memLp_two_mul_of_indep (hW2 i j) (hX2 j) ((hind i).comp
        (φ := fun y : Fin (nn N) → ℝ => y j) (ψ := fun y : Fin (nn N) → ℝ => y j) (by fun_prop) (by fun_prop))
    have hs := (memLp_finset_sum Finset.univ fun j _ => hprod j).mul_const (kf N)
    have he : (fun ω => Ops.linear (kf N) (fun i j => W N i j ω) (X N ω) i)
        = fun ω => (∑ j, W N i j ω * X N ω j) * kf N := by
      funext ω; simp [Ops.linear_apply]
    rw [he]; exact hs
  rw [EQ_eq_sum m _ N hY2, EQ_eq_sum nn X N hX2]
  have hrow : ∀ i, ∫ ω, (Ops.linear (kf N) (fun i j => W N i j ω) (X N ω) i) ^ 2
      = kf N ^ 2 * (sd N ^ 2 * ∑ j, ∫ ω, (X N ω j) ^ 2) := fun i =>
    linear_init_forward_identity_holds (m N) (nn N) (kf N) (sd N) (W N) (fun j ω => X N ω j) i (hW2 i)
      hX2 (horth i) (hsd i) (hind i)
  simp only [hrow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

/-- The linear map at init (fan-in nn of order N^fi: `SizeTheta`), from claims.LINEAR_INIT_FORWARD applied to every
    output row: each row of W (orthogonal
    entries of second moment sd², in L²) is independent of the input x (entries in L²), m ≥ 1 rows. The quantities
    are the expected mean squares of x and of y = k W x. -/
theorem fwdHyp_linearInit_of_claim {op : OpInfo} (hk : op.kind = "linear") {σ k : Exp} {μ g : Option Exp}
    {ctx : Ctx} (hf : ctx.factor = some k) (hcoh : initCoherent op ctx.assumptions = false) {rest : List (ℝ → ℝ)}
    (m nn : ℝ → ℕ) (hm : ∀ N, 0 < m N) (kf sd : ℝ → ℝ) (W : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ)
    (X : ∀ N, Ω N → Fin (nn N) → ℝ) (hW2 : ∀ N i j, MemLp (W N i j) 2) (hX2 : ∀ N j, MemLp (fun ω => X N ω j) 2)
    (horth : ∀ N i j j', j ≠ j' → ∫ ω, W N i j ω * W N i j' ω = 0)
    (hsd : ∀ N i j, ∫ ω, (W N i j ω) ^ 2 = sd N ^ 2)
    (hind : ∀ N i, IndepFun (fun ω j => W N i j ω) (fun ω j => X N ω j))
    (hn : SizeTheta A r nn (fans op).1)
    (hs : Upper A r (fun N => sd N ^ 2) σ) (hk2 : Upper A r (fun N => kf N ^ 2) k) :
    FwdHypPrim A r op (some ⟨some σ, μ, g⟩) ctx (EQ Ω nn X :: rest)
      (EQ Ω m fun N ω => Ops.linear (kf N) (fun i j => W N i j ω) (X N ω)) := by
  obtain ⟨c1, c2, hc1, hc2, hb⟩ := hn.ratio_bounds
  have hρ0 : ∀ N : ℝ, 1 ≤ N → 0 ≤ sizeRatio A r nn (fans op).1 N := fun N hN => (hn.ratio_pos hN).le
  refine FwdHypPrim.linearInit hk hf hcoh hs
    (upper_fmul (c := c2) (fun N hN => ⟨hρ0 N hN, (hb N hN).2⟩) (fun N _ => sq_nonneg _) hk2)
    (n := fun N => N ^ val A r (fans op).1)
    (fun N _ => rfl) ⟨fun N _ => sq_nonneg _, EQ_nonneg nn X, fun N hN => mul_nonneg (hρ0 N hN) (sq_nonneg _)⟩
    (fun N hN => ?_)
  rw [EQ_linear_init m nn kf sd W X N (by exact_mod_cast hm N) (count_pos_c hn N hN) (hW2 N) (hX2 N) (horth N)
    (hsd N) (hind N), sizeRatio_mul (A := A) (r := r) nn (fans op).1 hN]
  ring

/-- One query row of the score contraction at init, from the UNCONDITIONAL form of claims.CONTRACT_INIT_FORWARD (`contract_init_forward_unconditional`: the rows read independent inputs; the conditional claim, which covers the self score, needs its own link: the quantities are then E_x[sa(x)² sb(x)²], not a product of means) applied to every key k: the
    query row a_q and each key row b_k are independent, a_q has orthogonal entries, entries of second moment sa²
    (resp. sb²), in L², over d features, d of order N^o (`SizeTheta`). The quantity of the scores is the expected mean square of the row
    S_q· over the Tk keys; the inputs' quantities are sa² and sb² (their entries' second moment). -/
theorem fwdHyp_contractInit_of_claim {op : OpInfo} (hk : op.kind = "contract") (hsame : op.sameInputs = false)
    {o k : Exp} (ho : op.over = some o) {p : Option ParamScales} {ctx : Ctx} (hf : ctx.factor = some k)
    (hcoh : initCoherent op ctx.assumptions = false) {rest : List (ℝ → ℝ)}
    (Tq Tk d : ℝ → ℕ) (hTk : ∀ N, 0 < Tk N) (kf sa sb : ℝ → ℝ) (a : ∀ N, Fin (Tq N) → Fin (d N) → Ω N → ℝ)
    (b : ∀ N, Fin (Tk N) → Fin (d N) → Ω N → ℝ) (q : ∀ N, Fin (Tq N))
    (ha2 : ∀ N c, MemLp (a N (q N) c) 2) (hb2 : ∀ N kk c, MemLp (b N kk c) 2)
    (horth : ∀ N c c', c ≠ c' → ∫ ω, a N (q N) c ω * a N (q N) c' ω = 0)
    (hind : ∀ N kk, IndepFun (fun ω c => a N (q N) c ω) (fun ω c => b N kk c ω))
    (hsa : ∀ N c, ∫ ω, (a N (q N) c ω) ^ 2 = sa N ^ 2) (hsb : ∀ N kk c, ∫ ω, (b N kk c ω) ^ 2 = sb N ^ 2)
    (hn : SizeTheta A r d o)
    (hk2 : Upper A r (fun N => kf N ^ 2) k)
    (hS2 : ∀ N kk, MemLp (fun ω => Ops.contract (kf N) (fun q' c => a N q' c ω) (fun k' c => b N k' c ω) (q N) kk) 2) :
    FwdHypPrim A r op p ctx ((fun N => sa N ^ 2) :: (fun N => sb N ^ 2) :: rest)
      (EQ Ω Tk fun N ω kk => Ops.contract (kf N) (fun q' c => a N q' c ω) (fun k' c => b N k' c ω) (q N) kk) := by
  obtain ⟨c1, c2, hc1, hc2, hb⟩ := hn.ratio_bounds
  have hρ0 : ∀ N : ℝ, 1 ≤ N → 0 ≤ sizeRatio A r d o N := fun N hN => (hn.ratio_pos hN).le
  refine FwdHypPrim.contractInit hk hsame ho hf hcoh
    (upper_fmul (c := c2) (fun N hN => ⟨hρ0 N hN, (hb N hN).2⟩) (fun N _ => sq_nonneg _) hk2)
    (n := fun N => N ^ val A r o)
    (fun N _ => rfl) ⟨fun N _ => sq_nonneg _, fun N _ => sq_nonneg _, fun N hN => mul_nonneg (hρ0 N hN) (sq_nonneg _)⟩
    (fun N hN => ?_)
  rw [EQ_eq_sum Tk _ N (hS2 N)]
  have hrow : ∀ kk, ∫ ω, (Ops.contract (kf N) (fun q' c => a N q' c ω) (fun k' c => b N k' c ω) (q N) kk) ^ 2
      = kf N ^ 2 * ((d N : ℝ) * (sa N ^ 2 * sb N ^ 2)) := fun kk =>
    contract_init_forward_unconditional (Tq N) (Tk N) (d N) (kf N) (sa N) (sb N) (a N) (b N) (q N) kk
      (ha2 N) (hb2 N kk) (horth N) (hind N kk) (hsa N) (hsb N kk)
  simp only [hrow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have : (Tk N : ℝ) ≠ 0 := by exact_mod_cast (hTk N).ne'
  rw [sizeRatio_mul (A := A) (r := r) d o hN]
  field_simp

/-- The mean square of a causal softmax row is at most e^(4M) c / T² when the attended scores differ by at most 2M
    and the row attends at least T / c of the T keys (claims.SOFTMAX_UNIFORM_INIT, third part). -/
theorem softmax_row_ms_le {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (M c : ℝ)
    (hM : ∀ j k, j ≤ q → k ≤ q → s j - s k ≤ 2 * M) (hc : (T : ℝ) ≤ c * (((q : ℕ) : ℝ) + 1)) :
    Ops.meanSquare T (Ops.causalSoftmaxRow q s) * (T : ℝ) ^ 2 ≤ Real.exp (4 * M) * |c| := by
  have hTpos : (0 : ℝ) < T := by
    have : 0 < T := Fin.pos q
    exact_mod_cast this
  set Q : ℝ := ((q : ℕ) : ℝ) + 1 with hQ
  have hQpos : 0 < Q := by positivity
  have hbound := (softmax_uniform_init_identity_holds).2.2 T q s M hM
  have hent : ∀ k, Ops.causalSoftmaxRow q s k ^ 2 ≤ if k ≤ q then Real.exp (2 * M) ^ 2 / Q ^ 2 else 0 := by
    intro k
    split_ifs with hkq
    · obtain ⟨-, hhi⟩ := hbound k hkq
      have h0 : 0 ≤ Ops.causalSoftmaxRow q s k := (softmax_uniform_init_identity_holds.2.1 T q s k).1
      have h2 := pow_le_pow_left₀ h0 hhi 2
      rw [div_pow] at h2
      simpa [hQ] using h2
    · have : Ops.causalSoftmaxRow q s k = 0 := by
        rw [Ops.causalSoftmaxRow_eq]; simp [hkq]
      rw [this]; simp
  have hsum : ∑ k, Ops.causalSoftmaxRow q s k ^ 2 ≤ Real.exp (2 * M) ^ 2 / Q := by
    calc ∑ k, Ops.causalSoftmaxRow q s k ^ 2
        ≤ ∑ k : Fin T, (if k ≤ q then Real.exp (2 * M) ^ 2 / Q ^ 2 else 0) := Finset.sum_le_sum fun k _ => hent k
      _ = ((Finset.univ.filter fun k : Fin T => k ≤ q).card : ℝ) * (Real.exp (2 * M) ^ 2 / Q ^ 2) := by
          rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul]
      _ ≤ Q * (Real.exp (2 * M) ^ 2 / Q ^ 2) := by
          apply mul_le_mul_of_nonneg_right _ (by positivity)
          have : (Finset.univ.filter fun k : Fin T => k ≤ q) = Finset.Iic q := by ext; simp
          rw [this, Fin.card_Iic]; simp [hQ]
      _ = Real.exp (2 * M) ^ 2 / Q := by field_simp
  have hexp : Real.exp (2 * M) ^ 2 = Real.exp (4 * M) := by rw [← Real.exp_nat_mul]; ring_nf
  rw [Ops.meanSquare_eq]
  rw [div_mul_eq_mul_div, pow_two, ← mul_assoc, mul_div_assoc, div_self hTpos.ne', mul_one]
  calc (∑ k, Ops.causalSoftmaxRow q s k ^ 2) * (T : ℝ)
      ≤ Real.exp (2 * M) ^ 2 / Q * (c * Q) := mul_le_mul hsum hc hTpos.le (by positivity)
    _ = Real.exp (4 * M) * c := by rw [hexp]; field_simp
    _ ≤ Real.exp (4 * M) * |c| := mul_le_mul_of_nonneg_left (le_abs_self c) (Real.exp_pos _).le

/-- The softmax row's expected mean square with T ≥ cT N^kx keys: E ms(p) (N^kx)² ≤ e^(4M) |c| / cT². -/
theorem EQ_softmax_row_le_c {kx : Exp} (T : ℝ → ℕ) (q : ∀ N, Fin (T N)) (s : ∀ N, Ω N → Fin (T N) → ℝ) (M c : ℝ)
    (hM : ∀ N ω j k, j ≤ q N → k ≤ q N → s N ω j - s N ω k ≤ 2 * M)
    (hc : ∀ N, (T N : ℝ) ≤ c * (((q N : ℕ) : ℝ) + 1)) (cT : ℝ) (hcT : 0 < cT)
    (hT : ∀ N : ℝ, 1 ≤ N → cT * N ^ val A r kx ≤ (T N : ℝ)) (N : ℝ) (hN : 1 ≤ N) :
    EQ Ω T (fun N ω => Ops.causalSoftmaxRow (q N) (s N ω)) N * (N ^ val A r kx) ^ 2
      ≤ Real.exp (4 * M) * |c| / cT ^ 2 := by
  have hP : (0 : ℝ) < N ^ val A r kx := Real.rpow_pos_of_pos (by linarith) _
  have hlow := hT N hN
  have hTpos : (0 : ℝ) < T N := lt_of_lt_of_le (by positivity) hlow
  have := EQ_le_const (Ω := Ω) (m := T) (fun N ω => Ops.causalSoftmaxRow (q N) (s N ω))
    (Real.exp (4 * M) * |c| / (T N : ℝ) ^ 2) N (fun ω => by
      rw [le_div_iff₀ (by positivity)]
      exact softmax_row_ms_le (q N) (s N ω) M c (hM N ω) (hc N))
  have hB : 0 ≤ Real.exp (4 * M) * |c| := by positivity
  calc EQ Ω T (fun N ω => Ops.causalSoftmaxRow (q N) (s N ω)) N * (N ^ val A r kx) ^ 2
      ≤ Real.exp (4 * M) * |c| / (T N : ℝ) ^ 2 * (N ^ val A r kx) ^ 2 :=
        mul_le_mul_of_nonneg_right this (by positivity)
    _ ≤ Real.exp (4 * M) * |c| / (cT * N ^ val A r kx) ^ 2 * (N ^ val A r kx) ^ 2 :=
        mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_left hB (by positivity)
          (pow_le_pow_left₀ (by positivity) hlow 2)) (by positivity)
    _ = Real.exp (4 * M) * |c| / cT ^ 2 := by field_simp

/-- A causal softmax row, from claims.SOFTMAX_UNIFORM_INIT: if the attended scores differ by at most 2M for every
    draw (spread attention, M fixed along the ray) and the query attends at least a fraction 1/c of the
    T keys, T of order N^keys (`SizeTheta`; T ≤ c (q + 1)), the row's expected mean square is at most e^(4M) |c| / T².
    These two are the claim's hypotheses, not consequences of the rule's x ≤ 1 requirement. -/
theorem fwdHyp_softmax_of_claim {op : OpInfo} (hk : op.kind = "softmax") {kx : Exp} (hkeys : op.keys = some kx)
    {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} (T : ℝ → ℕ) (q : ∀ N, Fin (T N))
    (s : ∀ N, Ω N → Fin (T N) → ℝ) (M c : ℝ) (hM : ∀ N ω j k, j ≤ q N → k ≤ q N → s N ω j - s N ω k ≤ 2 * M)
    (hc : ∀ N, (T N : ℝ) ≤ c * (((q N : ℕ) : ℝ) + 1)) (hT : SizeTheta A r T kx) :
    FwdHypPrim A r op p ctx (qx :: rest) (EQ Ω T fun N ω => Ops.causalSoftmaxRow (q N) (s N ω)) := by
  obtain ⟨c1, c2, hc1, hc2, hb⟩ := hT
  refine FwdHypPrim.softmax hk hkeys (n := fun N => N ^ val A r kx) (fun N _ => rfl)
    (Real.exp (4 * M) * |c| / c1 ^ 2)
    (fun N hN => EQ_softmax_row_le_c T q s M c hM hc c1 hc1 (fun N hN => (hb N hN).1) N hN)

/-- One output row of attention over values v_kc = m + ξ_kc (a common part m and, per feature c, uncorrelated
    mean-zero noise ξ_·c of second moment s²), from claims.ATTEND_MEAN_PLUS_NOISE applied to every feature c, with the
    weights p FIXED (not random: the claim's hypothesis; a softmax of random scores is not covered). The output's
    expected mean square is at most T² ms(p) m² + T ms(p) (m² + s²) over the T keys, T of order N^keys (`SizeTheta`); the
    values' common part is read with the effective count `eff` (`hcommon`: m² N^eff ≤ Km (m² + s²), the value-independence assumption).
    The inputs' quantities: ms(p) and the values' second moment m² + s². -/
theorem fwdHyp_attend_of_claim {op : OpInfo} (hk : op.kind = "attend") {kx eff : Exp} (hkeys : op.keys = some kx)
    {p : Option ParamScales} {ctx : Ctx} (heff : effectiveCount kx ctx.assumptions.valueIndependence = pure eff)
    {rest : List (ℝ → ℝ)} (T d : ℝ → ℕ) (hd : ∀ N, 0 < d N) (pw : ∀ N, Fin (T N) → ℝ) (mv sv : ℝ → ℝ)
    (ξ : ∀ N, Fin (T N) → Fin (d N) → Ω N → ℝ)
    (hξ2 : ∀ N k c, MemLp (ξ N k c) 2) (horth : ∀ N c k k', k ≠ k' → ∫ ω, ξ N k c ω * ξ N k' c ω = 0)
    (hξ0 : ∀ N k c, ∫ ω, ξ N k c ω = 0) (hξs : ∀ N k c, ∫ ω, (ξ N k c ω) ^ 2 = sv N ^ 2)
    (hout2 : ∀ N c, MemLp (fun ω => Ops.attend (pw N) fun k => mv N + ξ N k c ω) 2)
    (hT : SizeTheta A r T kx) (Km : ℝ)
    (hcommon : ∀ N : ℝ, 1 ≤ N → mv N ^ 2 * N ^ val A r eff ≤ Km * (mv N ^ 2 + sv N ^ 2)) :
    FwdHypPrim A r op p ctx ((fun N => Ops.meanSquare (T N) (pw N)) :: (fun N => mv N ^ 2 + sv N ^ 2) :: rest)
      (EQ Ω d fun N ω c => Ops.attend (pw N) fun k => mv N + ξ N k c ω) := by
  obtain ⟨c1, cT, hc1, hcT, hb⟩ := hT
  refine FwdHypPrim.attend hk hkeys heff (n := fun N => N ^ val A r kx) (qm := fun N => mv N ^ 2) (fun N _ => rfl)
    ⟨fun N _ => Ops.meanSquare_nonneg _ _, fun N _ => sq_nonneg _, fun N _ => by positivity⟩ Km hcommon
    (cT ^ 2 + cT) (fun N hN => ?_)
  have hTpos : (0 : ℝ) < T N := lt_of_lt_of_le
    (mul_pos hc1 (Real.rpow_pos_of_pos (by linarith) _)) (hb N hN).1
  have hdpos : (0 : ℝ) < d N := by exact_mod_cast hd N
  rw [EQ_eq_sum d _ N (hout2 N)]
  set P2 : ℝ := ∑ k, pw N k ^ 2
  have hP2 : 0 ≤ P2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hms : Ops.meanSquare (T N) (pw N) = P2 / T N := Ops.meanSquare_eq _ _
  have hcs : (∑ k, pw N k) ^ 2 ≤ (T N : ℝ) * P2 := by
    have h2 := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun _ : Fin (T N) => (1 : ℝ)) (pw N)
    simpa [P2] using h2
  have hm := sq_nonneg (mv N)
  have hs := sq_nonneg (sv N)
  have hc : ∀ c, ∫ ω, (Ops.attend (pw N) fun k => mv N + ξ N k c ω) ^ 2
      ≤ (T N : ℝ) ^ 2 * (P2 / T N) * mv N ^ 2 + T N * (P2 / T N) * (mv N ^ 2 + sv N ^ 2) := by
    intro c
    rw [attend_mean_plus_noise_identity_holds (T N) (pw N) (mv N) (sv N) (fun k => ξ N k c) (fun k => hξ2 N k c)
      (horth N c) (fun k => hξ0 N k c) (fun k => hξs N k c)]
    have e1 : (∑ k, pw N k) ^ 2 * mv N ^ 2 ≤ (T N : ℝ) ^ 2 * (P2 / T N) * mv N ^ 2 := by
      rw [show (T N : ℝ) ^ 2 * (P2 / T N) = T N * P2 by field_simp]
      exact mul_le_mul_of_nonneg_right hcs hm
    have e2 : P2 * sv N ^ 2 ≤ (T N : ℝ) * (P2 / T N) * (mv N ^ 2 + sv N ^ 2) := by
      rw [show (T N : ℝ) * (P2 / T N) = P2 by field_simp]
      nlinarith [mul_nonneg hP2 hm]
    linarith
  rw [hms]
  have hB : (∑ c, ∫ ω, (Ops.attend (pw N) fun k => mv N + ξ N k c ω) ^ 2) / d N
      ≤ (T N : ℝ) ^ 2 * (P2 / T N) * mv N ^ 2 + T N * (P2 / T N) * (mv N ^ 2 + sv N ^ 2) := by
    calc (∑ c, ∫ ω, (Ops.attend (pw N) fun k => mv N + ξ N k c ω) ^ 2) / d N
        ≤ (∑ _c : Fin (d N), ((T N : ℝ) ^ 2 * (P2 / T N) * mv N ^ 2 + T N * (P2 / T N) * (mv N ^ 2 + sv N ^ 2)))
          / d N := div_le_div_of_nonneg_right (Finset.sum_le_sum fun c _ => hc c) hdpos.le
      _ = _ := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp
  refine hB.trans ?_
  have hP : (0 : ℝ) < N ^ val A r kx := Real.rpow_pos_of_pos (by linarith) _
  have hq : 0 ≤ P2 / T N := div_nonneg hP2 hTpos.le
  set Q := P2 / (T N : ℝ)
  set n := N ^ val A r kx
  have hTn : (T N : ℝ) ≤ cT * n := (hb N hN).2
  have hT0 : (0 : ℝ) ≤ T N := hTpos.le
  have a1 : 0 ≤ n ^ 2 * Q * mv N ^ 2 := by positivity
  have a2 : 0 ≤ n * Q * (mv N ^ 2 + sv N ^ 2) := by positivity
  have b1 : (T N : ℝ) ^ 2 * Q * mv N ^ 2 ≤ (cT * n) ^ 2 * Q * mv N ^ 2 :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hT0 hTn 2) hq) (sq_nonneg _)
  have b2 : (T N : ℝ) * Q * (mv N ^ 2 + sv N ^ 2) ≤ cT * n * Q * (mv N ^ 2 + sv N ^ 2) :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hTn hq) (by positivity)
  have e : (cT * n) ^ 2 * Q * mv N ^ 2 + cT * n * Q * (mv N ^ 2 + sv N ^ 2)
      = cT ^ 2 * (n ^ 2 * Q * mv N ^ 2) + cT * (n * Q * (mv N ^ 2 + sv N ^ 2)) := by ring
  nlinarith [mul_nonneg hcT.le a1, mul_nonneg (sq_nonneg cT) a2, mul_nonneg hcT.le a2]

/-- `concat_total` returns one of the parts' sizes. -/
theorem concatTotal_mem {op : OpInfo} {tot : Exp} (h : concatTotal op = pure tot) : tot ∈ op.inputSizes := by
  have h1 := congrArg (fun m => m.run {}) h
  cases hm : Exp.maxList op.inputSizes with
  | none => simp [concatTotal, maxOf, need, hm] at h1; cases h1
  | some t =>
    by_cases hc : t ∈ op.inputSizes
    · simp [concatTotal, maxOf, need, hm, hc] at h1
      have : t = tot := by
        have h2 := congrArg (fun r : Except String (Exp × Effects) => match r with | .ok p => some p.1 | _ => none) h1
        exact Option.some.inj h2
      subst this
      exact hc
    · simp [concatTotal, maxOf, need, hm, hc] at h1
      cases h1

/-- A concatenation of two parts of sizes m, n of orders N^sa and N^sb (`op.inputSizes = [sa, sb]`, `SizeTheta`),
    from claims.CONCAT_FORWARD: (m + n) ms(cat) = m ms a + n ms b, and N^total is at most a constant times m + n
    (the total is a part's size). -/
theorem fwdHyp_concat_of_claim {op : OpInfo} (hk : op.kind = "concat") {p : Option ParamScales} {ctx : Ctx}
    {sa sb tot : Exp} (hsz : op.inputSizes = [sa, sb]) (htot : concatTotal op = pure tot) (m n : ℝ → ℕ)
    (hm : SizeTheta A r m sa) (hn : SizeTheta A r n sb)
    (X : ∀ N, Ω N → Fin (m N) → ℝ) (Y : ∀ N, Ω N → Fin (n N) → ℝ) (hX : MsInt Ω m X) (hY : MsInt Ω n Y) :
    FwdHypPrim A r op p ctx [EQ Ω m X, EQ Ω n Y]
      (EQ Ω (fun N => m N + n N) fun N ω => Ops.concat2 (X N ω) (Y N ω)) := by
  obtain ⟨a1, a2, ha1, ha2, ha⟩ := hm
  obtain ⟨b1, b2, hb1, hb2, hb⟩ := hn
  have hns : List.Forall₂ (fun (nf : ℝ → ℝ) sz => ∀ N : ℝ, 1 ≤ N → nf N = N ^ val A r sz)
      [fun N => N ^ val A r sa, fun N => N ^ val A r sb] op.inputSizes := by
    rw [hsz]
    exact List.Forall₂.cons (fun _ _ => rfl) (List.Forall₂.cons (fun _ _ => rfl) List.Forall₂.nil)
  refine FwdHypPrim.concat hk htot [fun N => N ^ val A r sa, fun N => N ^ val A r sb] hns
    (by simp only [List.mem_cons, List.mem_nil_iff, or_false]; rintro q (rfl | rfl) <;> exact EQ_nonneg _ _)
    (max a2 b2 / min a1 b1) (fun N hN => ?_)
  have hmem := concatTotal_mem htot
  rw [hsz] at hmem
  have hN0 : (0 : ℝ) < N := by linarith
  have hPa : 0 < N ^ val A r sa := Real.rpow_pos_of_pos hN0 _
  have hPb : 0 < N ^ val A r sb := Real.rpow_pos_of_pos hN0 _
  have hm0 : (0 : ℝ) ≤ m N := Nat.cast_nonneg _
  have hn0 : (0 : ℝ) ≤ n N := Nat.cast_nonneg _
  obtain ⟨ma1, ma2⟩ := ha N hN
  obtain ⟨mb1, mb2⟩ := hb N hN
  have hmin : 0 < min a1 b1 := lt_min ha1 hb1
  have htotle : min a1 b1 * N ^ val A r tot ≤ (m N : ℝ) + n N := by
    simp only [List.mem_cons, List.mem_nil_iff, or_false] at hmem
    rcases hmem with rfl | rfl
    · have := mul_le_mul_of_nonneg_right (min_le_left a1 b1) hPa.le
      linarith
    · have := mul_le_mul_of_nonneg_right (min_le_right a1 b1) hPb.le
      linarith
  -- the claim, integrated
  have hid : ((m N : ℝ) + n N) * EQ Ω (fun N => m N + n N) (fun N ω => Ops.concat2 (X N ω) (Y N ω)) N
      = m N * EQ Ω m X N + n N * EQ Ω n Y N := by
    unfold EQ
    rw [← integral_const_mul, ← integral_const_mul, ← integral_const_mul,
      ← integral_add ((hX N).const_mul _) ((hY N).const_mul _)]
    refine integral_congr_ae (ae_of_all _ fun ω => ?_)
    have := (concat_forward_identity_holds (m N) (n N) (X N ω) (Y N ω)).1
    push_cast at this ⊢
    exact this
  have hq0 := EQ_nonneg (Ω := Ω) (fun N => m N + n N) (fun N ω => Ops.concat2 (X N ω) (Y N ω)) N hN
  have hq1 := EQ_nonneg (Ω := Ω) m X N hN
  have hq2 := EQ_nonneg (Ω := Ω) n Y N hN
  simp only [List.zip_cons_cons, List.zip_nil_right, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    add_zero]
  set Q := EQ Ω (fun N => m N + n N) (fun N ω => Ops.concat2 (X N ω) (Y N ω)) N
  have hUa : (m N : ℝ) ≤ max a2 b2 * N ^ val A r sa :=
    ma2.trans (mul_le_mul_of_nonneg_right (le_max_left _ _) hPa.le)
  have hUb : (n N : ℝ) ≤ max a2 b2 * N ^ val A r sb :=
    mb2.trans (mul_le_mul_of_nonneg_right (le_max_right _ _) hPb.le)
  have hU : (m N : ℝ) * EQ Ω m X N + n N * EQ Ω n Y N
      ≤ max a2 b2 * (N ^ val A r sa * EQ Ω m X N + N ^ val A r sb * EQ Ω n Y N) := by
    have e1 := mul_le_mul_of_nonneg_right hUa hq1
    have e2 := mul_le_mul_of_nonneg_right hUb hq2
    nlinarith
  rw [div_mul_eq_mul_div, le_div_iff₀ hmin]
  calc Q * N ^ val A r tot * min a1 b1 = Q * (min a1 b1 * N ^ val A r tot) := by ring
    _ ≤ Q * ((m N : ℝ) + n N) := mul_le_mul_of_nonneg_left htotle hq0
    _ = (m N : ℝ) * EQ Ω m X N + n N * EQ Ω n Y N := by rw [mul_comm]; exact hid
    _ ≤ _ := hU

end TensorEngine.Rules
