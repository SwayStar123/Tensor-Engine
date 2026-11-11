/- The forward per-op hypothesis of attention's overlap read (`FwdHypPrim.attendOverlap`) on the executed ops, from
   claims.ATTENTION_SCORE_SCALE_MOMENT's exact-output bound (`AttentionScale.attention_exact_moment_dominated`). -/
import TensorEngine.Proofs.AttentionScale.Exact
import TensorEngine.Proofs.RuleBundles.Attend
import TensorEngine.Proofs.RuleCheck.BridgeRule
import TensorEngine.Proofs.RuleCheck.Link3Basic
import TensorEngine.Proofs.RuleCheck.Sizes

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp AttentionScale

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- One output row of attention read through its score-value covariance (`Assumptions.across_overlaps` entry `e`),
    on the executed ops: queries, keys and values `W_q h`, `W_k h`, `W_v h` of one input `h` (query row of squared
    norm `d`), the scores of row `t0` by `contract` (factor `c`) on base scores `s0`, `causalSoftmaxRow`, `attend`.
    Premises:
    `attention_exact_moment_dominated`'s (Theorem A's moments, scores within `M ≤ M₀` on the attended keys for every
    draw, `M⁴ √P ≤ K (m + λP)`), the overlap read `P ≤ C N^(2e)` (`hP`, the GRAM_ACROSS_POSITIONS premise), and the
    values' common part `m N^eff ≤ Km` (`hcommon`, the value-independence assumption), with `w = causalSoftmaxRow t0
    s0`, `m = wᵀCw`, `P = wᵀ(C∘C)w`, `λ = c² n σq² σk²`, `T` of order `N^keys`. The inputs' quantities: the executed
    weights' E ms, `σv²` and `λ`; the common part `σv² m`. `n² E ms(weights) ≥ 1 / cT²` (a probability row) carries
    `σv² (m + λP)` to the rule's terms. -/
theorem fwdHyp_attend_overlap_of_claim {op : OpInfo} (hk : op.kind = "attend") {kx eff e : Exp}
    (hkeys : op.keys = some kx) {p : Option ParamScales} {ctx : Ctx}
    (hcoh : op.outputName ∈ ctx.assumptions.coherentAverages)
    (heff : effectiveCount kx ctx.assumptions.valueIndependence = pure eff)
    (hao : acrossOverlapOf op ctx.assumptions = some e) {rest : List (ℝ → ℝ)} (T nh m d : ℝ → ℕ)
    (hm : ∀ N, 0 < m N) (hd : ∀ N, 0 < d N)
    (Wq Wk : ∀ N, Ω N → Fin (nh N) → Fin (d N) → ℝ) (Wv : ∀ N, Ω N → Fin (m N) → Fin (d N) → ℝ)
    (hqk : ∀ N, IndepFun (Wq N) (Wk N)) (hv : ∀ N, IndepFun (Wv N) (fun ω => (Wq N ω, Wk N ω)))
    (hq2 : ∀ N i a, MemLp (fun ω => Wq N ω i a) 2) (hk2 : ∀ N i a, MemLp (fun ω => Wk N ω i a) 2)
    (σq σk σv : ℝ → ℝ) (hv2 : ∀ N j a, MemLp (fun ω => Wv N ω j a) 2)
    (hqcov : ∀ N i i' a b, ∫ ω, Wq N ω i a * Wq N ω i' b = if i = i' ∧ a = b then σq N ^ 2 / d N else 0)
    (hkcov : ∀ N i a b, ∫ ω, Wk N ω i a * Wk N ω i b = if a = b then σk N ^ 2 / d N else 0)
    (hkmean : ∀ N i a, ∫ ω, Wk N ω i a = 0)
    (hvcov : ∀ N j a b, ∫ ω, Wv N ω j a * Wv N ω j b = if a = b then σv N ^ 2 / d N else 0)
    (h : ∀ N, Fin (T N) → Fin (d N) → ℝ) (c : ℝ → ℝ) (s0 : ∀ N, Fin (T N) → ℝ) (t0 : ∀ N, Fin (T N))
    (hx : ∀ N, ∑ a, h N (t0 N) a ^ 2 = d N) (M : ℝ → ℝ) (M₀ K : ℝ)
    (hz : ∀ N ω k, k ≤ t0 N → |Ops.contract (c N) (fun t => Ops.linear 1 (Wq N ω) (h N t))
      (fun s => Ops.linear 1 (Wk N ω) (h N s)) (t0 N) k| ≤ M N)
    (hM : ∀ N, M N ≤ M₀)
    (hK : ∀ N : ℝ, 1 ≤ N → M N ^ 4 * Real.sqrt (DeltaMemory.gramQuad (h N) (Ops.causalSoftmaxRow (t0 N) (s0 N)))
      ≤ K * (meanSq (h N) (Ops.causalSoftmaxRow (t0 N) (s0 N))
        + c N ^ 2 * nh N * σq N ^ 2 * σk N ^ 2 * DeltaMemory.gramQuad (h N) (Ops.causalSoftmaxRow (t0 N) (s0 N))))
    (hT : SizeTheta A r T kx) (C : ℝ)
    (hP : ∀ N : ℝ, 1 ≤ N →
      DeltaMemory.gramQuad (h N) (Ops.causalSoftmaxRow (t0 N) (s0 N)) ≤ C * N ^ (2 * val A r e))
    (Km : ℝ) (hcommon : ∀ N : ℝ, 1 ≤ N → meanSq (h N) (Ops.causalSoftmaxRow (t0 N) (s0 N)) * N ^ val A r eff ≤ Km) :
    FwdHypPrim A r op p ctx
      ((EQ Ω T fun N ω => Ops.causalSoftmaxRow (t0 N) fun k => s0 N k + Ops.contract (c N)
          (fun t => Ops.linear 1 (Wq N ω) (h N t)) (fun s => Ops.linear 1 (Wk N ω) (h N s)) (t0 N) k)
        :: (fun N => σv N ^ 2) :: (fun N => c N ^ 2 * nh N * σq N ^ 2 * σk N ^ 2) :: rest)
      (EQ Ω m fun N ω j => Ops.attend (Ops.causalSoftmaxRow (t0 N) fun k => s0 N k + Ops.contract (c N)
          (fun t => Ops.linear 1 (Wq N ω) (h N t)) (fun s => Ops.linear 1 (Wk N ω) (h N s)) (t0 N) k)
        (fun s => Ops.linear 1 (Wv N ω) (h N s) j)) := by
  obtain ⟨c1, cT, hc1, hcT, hb⟩ := hT
  set AK := 2 + 8 * Real.exp (4 * M₀) * K
  refine FwdHypPrim.attendOverlap hk hkeys hcoh heff hao (n := fun N => N ^ val A r kx)
    (qm := fun N => σv N ^ 2 * meanSq (h N) (Ops.causalSoftmaxRow (t0 N) (s0 N))) (fun N _ => rfl)
    ⟨EQ_nonneg T _, fun N _ => mul_nonneg (sq_nonneg _) (meanSq_nonneg _ _), fun N _ => sq_nonneg _,
      fun N _ => by positivity⟩ Km
    (fun N hN => by
      rw [mul_assoc, mul_comm Km]
      exact mul_le_mul_of_nonneg_left (hcommon N hN) (sq_nonneg _))
    (|AK| * cT ^ 2 * (1 + |C|)) (fun N hN => ?_)
  set w := Ops.causalSoftmaxRow (t0 N) (s0 N)
  set lam := c N ^ 2 * nh N * σq N ^ 2 * σk N ^ 2
  set n := N ^ val A r kx
  have hZ : ∀ ω, Ops.contract (c N) (fun t => Ops.linear 1 (Wq N ω) (h N t)) (fun s => Ops.linear 1 (Wk N ω) (h N s))
      (t0 N) = scoreOf (h N) (t0 N) (c N) (Wq N ω, Wk N ω) := fun ω => funext fun s => by simp [scoreOf]
  -- the executed weights: a probability row, measurable in (W_q, W_k)
  set Pw : Ω N → Fin (T N) → ℝ := fun ω => Ops.causalSoftmaxRow (t0 N) fun k => s0 N k + Ops.contract (c N)
    (fun t => Ops.linear 1 (Wq N ω) (h N t)) (fun s => Ops.linear 1 (Wk N ω) (h N s)) (t0 N) k
  have hPw : ∀ ω, Pw ω = exactWeight (h N) (t0 N) (c N) (s0 N) (Wq N ω, Wk N ω) := fun ω => by
    simp only [Pw, hZ, exactWeight]
  have hT0 : 0 < T N := (t0 N).pos
  have hTpos : (0 : ℝ) < T N := by exact_mod_cast hT0
  have hqkm : AEMeasurable (fun ω => (Wq N ω, Wk N ω)) :=
    (aemeasurable_of_memLp (hq2 N)).prodMk (aemeasurable_of_memLp (hk2 N))
  have hPw1 : ∀ ω k, 0 ≤ Pw ω k ∧ Pw ω k ≤ 1 := fun ω k =>
    ⟨causalSoftmaxRow_nonneg _ _ k, (Ops.causalSoftmaxRow_sum (t0 N) _) ▸
      Finset.single_le_sum (f := Pw ω) (fun j _ => causalSoftmaxRow_nonneg _ _ j) (Finset.mem_univ k)⟩
  have hmsle : ∀ ω, Ops.meanSquare (T N) (Pw ω) ≤ 1 := fun ω => by
    rw [Ops.meanSquare_eq]
    refine div_le_one_of_le₀ ?_ hTpos.le
    calc ∑ k, Pw ω k ^ 2 ≤ ∑ _k : Fin (T N), (1 : ℝ) := Finset.sum_le_sum fun k _ => by
          nlinarith [hPw1 ω k]
      _ = T N := by simp
  have hint : Integrable fun ω => Ops.meanSquare (T N) (Pw ω) := by
    refine .of_bound ?_ 1 (ae_of_all _ fun ω => by
      rw [Real.norm_eq_abs, abs_of_nonneg (Ops.meanSquare_nonneg _ _)]
      exact hmsle ω)
    simp only [hPw, Ops.meanSquare_eq]
    refine (Measurable.div_const (Finset.measurable_sum _ fun k _ => (measurable_exactWeight (h N) (t0 N) (c N)
      (s0 N) k).pow_const 2) _).comp_aemeasurable hqkm |>.aestronglyMeasurable
  -- n² E ms(weights) ≥ 1 / cT²
  set qw := EQ Ω T (fun N ω => Ops.causalSoftmaxRow (t0 N) fun k => s0 N k + Ops.contract (c N)
    (fun t => Ops.linear 1 (Wq N ω) (h N t)) (fun s => Ops.linear 1 (Wk N ω) (h N s)) (t0 N) k) N
  have hq0 : 0 ≤ qw := EQ_nonneg T _ N hN
  have hw : 1 / (T N : ℝ) ^ 2 ≤ qw := by
    have := integral_mono (integrable_const _) hint fun ω =>
      Bundles.ms_prob_ge hT0 (Pw ω) (Ops.causalSoftmaxRow_sum _ _)
    simp at this
    rw [one_div]
    exact this
  have hG : 1 ≤ cT ^ 2 * (n ^ 2 * qw) := by
    have hsq : (T N : ℝ) ^ 2 ≤ cT ^ 2 * n ^ 2 := by
      rw [← mul_pow]
      exact pow_le_pow_left₀ hTpos.le (hb N hN).2 2
    calc (1 : ℝ) = (T N : ℝ) ^ 2 * (1 / (T N : ℝ) ^ 2) := by field_simp
      _ ≤ cT ^ 2 * n ^ 2 * qw := mul_le_mul hsq hw (by positivity) (by positivity)
      _ = cT ^ 2 * (n ^ 2 * qw) := by ring
  -- the exact output, every feature: E o_j² ≤ AK σv² (m + λP)
  have hj : ∀ j, ∫ ω, Ops.attend (Pw ω) (fun s => Ops.linear 1 (Wv N ω) (h N s) j) ^ 2
      ≤ AK * σv N ^ 2 * (meanSq (h N) w + lam * DeltaMemory.gramQuad (h N) w) := fun j =>
    attention_exact_moment_dominated (Wq N) (Wk N) (Wv N) (hqk N) (hv N) (hq2 N) (hk2 N) (σq N) (σk N) (σv N) j
      (hv2 N j) (hqcov N) (hkcov N) (hkmean N) (hvcov N j) (h N) (hd N) (c N) (s0 N) (t0 N) (hx N) (hz N) (hM N)
      (hK N hN)
  have hjint : ∀ j, Integrable fun ω => Ops.attend (Pw ω) (fun s => Ops.linear 1 (Wv N ω) (h N s) j) ^ 2 :=
    fun j => by
      simp only [hPw]
      exact (integral_attend_sq (hv N) hqkm (hv2 N j) (hvcov N j) (h N) (exactWeight (h N) (t0 N) (c N) (s0 N))
        (measurable_exactWeight (h N) (t0 N) (c N) (s0 N)) (B := 1) fun ω s => by
          rw [← hPw]
          exact abs_le.2 ⟨by linarith [(hPw1 ω s).1], (hPw1 ω s).2⟩).1
  have hmpos : (0 : ℝ) < m N := by exact_mod_cast hm N
  have hz' : EQ Ω m (fun N ω j => Ops.attend (Ops.causalSoftmaxRow (t0 N) fun k => s0 N k + Ops.contract (c N)
      (fun t => Ops.linear 1 (Wq N ω) (h N t)) (fun s => Ops.linear 1 (Wk N ω) (h N s)) (t0 N) k)
      (fun s => Ops.linear 1 (Wv N ω) (h N s) j)) N
      ≤ AK * σv N ^ 2 * (meanSq (h N) w + lam * DeltaMemory.gramQuad (h N) w) := by
    unfold EQ
    simp only [Ops.meanSquare_eq]
    rw [integral_div, integral_finsetSum _ fun j _ => hjint j, div_le_iff₀ hmpos]
    calc ∑ j, ∫ ω, Ops.attend (Pw ω) (fun s => Ops.linear 1 (Wv N ω) (h N s) j) ^ 2
        ≤ ∑ _j : Fin (m N), AK * σv N ^ 2 * (meanSq (h N) w + lam * DeltaMemory.gramQuad (h N) w) :=
          Finset.sum_le_sum fun j _ => hj j
      _ = _ := by simp [mul_comm]
  -- matching the rule's terms
  have hlam : 0 ≤ σv N ^ 2 * lam := by positivity
  have hmean : 0 ≤ σv N ^ 2 * meanSq (h N) w := mul_nonneg (sq_nonneg _) (meanSq_nonneg _ _)
  have hNe : 0 ≤ N ^ (2 * val A r e) := Real.rpow_nonneg (by linarith) _
  have hnw : 0 ≤ n ^ 2 * qw := by positivity
  have hX1 : σv N ^ 2 * meanSq (h N) w ≤ cT ^ 2 * (n ^ 2 * qw * (σv N ^ 2 * meanSq (h N) w)) := by
    nlinarith [mul_le_mul_of_nonneg_right hG hmean]
  have hX2 : σv N ^ 2 * (lam * DeltaMemory.gramQuad (h N) w)
      ≤ cT ^ 2 * |C| * (n ^ 2 * qw * (σv N ^ 2 * lam * N ^ (2 * val A r e))) := by
    have h1 : σv N ^ 2 * lam * DeltaMemory.gramQuad (h N) w ≤ σv N ^ 2 * lam * (|C| * N ^ (2 * val A r e)) :=
      mul_le_mul_of_nonneg_left ((hP N hN).trans (mul_le_mul_of_nonneg_right (le_abs_self C) hNe)) hlam
    have h2 := mul_le_mul_of_nonneg_right hG (by positivity : 0 ≤ σv N ^ 2 * lam * (|C| * N ^ (2 * val A r e)))
    nlinarith
  have hX3 : 0 ≤ n * qw * σv N ^ 2 := by positivity
  have hR : 0 ≤ σv N ^ 2 * (meanSq (h N) w + lam * DeltaMemory.gramQuad (h N) w) := by
    have hl : 0 ≤ lam := by positivity
    exact mul_nonneg (sq_nonneg _) (add_nonneg (meanSq_nonneg _ _)
      (mul_nonneg hl (gramQuad_nonneg (h := h N) (causalSoftmaxRow_nonneg (t0 N) (s0 N)))))
  have hS : σv N ^ 2 * (meanSq (h N) w + lam * DeltaMemory.gramQuad (h N) w)
      ≤ cT ^ 2 * (1 + |C|) * (n ^ 2 * qw * (σv N ^ 2 * meanSq (h N) w)
        + n ^ 2 * qw * (σv N ^ 2 * lam * N ^ (2 * val A r e)) + n * qw * σv N ^ 2) := by
    have e1 : 0 ≤ n ^ 2 * qw * (σv N ^ 2 * meanSq (h N) w) := mul_nonneg hnw hmean
    have e2 : 0 ≤ n ^ 2 * qw * (σv N ^ 2 * lam * N ^ (2 * val A r e)) := by positivity
    nlinarith [mul_nonneg (sq_nonneg cT) (abs_nonneg C), mul_nonneg (mul_nonneg (sq_nonneg cT) (abs_nonneg C)) e1,
      mul_nonneg (sq_nonneg cT) e2, mul_nonneg (sq_nonneg cT) hX3,
      mul_nonneg (mul_nonneg (sq_nonneg cT) (abs_nonneg C)) hX3]
  calc _ ≤ AK * σv N ^ 2 * (meanSq (h N) w + lam * DeltaMemory.gramQuad (h N) w) := hz'
    _ ≤ |AK| * (σv N ^ 2 * (meanSq (h N) w + lam * DeltaMemory.gramQuad (h N) w)) := by
        rw [mul_assoc]
        exact mul_le_mul_of_nonneg_right (le_abs_self _) hR
    _ ≤ |AK| * (cT ^ 2 * (1 + |C|) * (n ^ 2 * qw * (σv N ^ 2 * meanSq (h N) w)
        + n ^ 2 * qw * (σv N ^ 2 * lam * N ^ (2 * val A r e)) + n * qw * σv N ^ 2)) :=
        mul_le_mul_of_nonneg_left hS (abs_nonneg _)
    _ = _ := by ring

end TensorEngine.Rules
