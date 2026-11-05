/- Local soundness at init under `Pre/Gain.lean` of `gain` by a deterministic gain (claims.GAIN_FORWARD): `scale`'s
   constants and law at the generated rule's exponent σ + ξ. With a satisfiability witness. -/
import TensorEngine.AbsInt.GaussDraw
import TensorEngine.AbsInt.Moments
import TensorEngine.AbsInt.Obligation
import TensorEngine.AbsInt.Pre.Gain
import TensorEngine.AbsInt.Terms
import TensorEngine.Proofs.ElementwiseClaims
import TensorEngine.Proofs.RuleCheck.Forward2Basic

namespace TensorEngine.AbsInt

open Rules Exp Claims MeasureTheory ProbabilityTheory

variable {A : Finset String} {r : String → ℝ}

section rule

variable {op : OpInfo} {inputs : List ℕ} {p : Option ParamScales} {ctx : Ctx}

/-- The engine's `gain` exponent (claims.GAIN_FORWARD): the gain's declared scale σ plus the input's. -/
theorem gain_rule_val (hk : op.kind = "gain") {σ : Exp} {mu g : Option Exp}
    (hp : p = some ⟨some σ, mu, g⟩) (hng : pretrainedShape p = false) {x m : Exp}
    (h : (forwardNode op inputs p ctx).rule [x] = some m) : val A r m = val A r (σ.add x) := by
  obtain ⟨ts, eff, hrun, -, hmax⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  subst hp
  simp [forwardPrim, hk, nth, need, Claim.exponent, GAIN_FORWARD, Claim.termValue] at hrun
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun)
  simp only [maxList, List.foldl_nil, Option.some.injEq] at hmax
  subst hmax
  simp

end rule

variable {Ω : Type*} [MeasurableSpace Ω]

/-- A gain's mean square within its squared entries' bounds (claims.GAIN_FORWARD, `gain_forward_identity_holds`). -/
theorem ms_gain (d : ℕ) (x w : ℕ → ℝ) {lo hi : ℝ} (hlo : ∀ j < d, lo ≤ w j ^ 2) (hhi : ∀ j < d, w j ^ 2 ≤ hi) :
    lo * ms d x ≤ ms d (fun j => Ops.gainMul (x j) (w j)) ∧ ms d (fun j => Ops.gainMul (x j) (w j)) ≤ hi * ms d x := by
  rw [ms_eq_meanSquare, ms_eq_meanSquare]
  have h := gain_forward_identity_holds d lo hi (fun i : Fin d => w i) (fun i : Fin d => x i)
  exact ⟨h.2.2.1 fun i => hlo i i.2, h.2.2.2 fun i => hhi i i.2⟩

/-- **`gain` by a deterministic gain is sound at init** (`Pre.gainBounded`): with `w_j² ∈ [cLo, cHi] N^(2σ)` for every
    entry, `cLo N^(2σ) ms(x) ≤ ms(x w) ≤ cHi N^(2σ) ms(x)` (`ms_gain`), so the output holds `scale`'s constants at the
    engine's exponent σ + ξ (claims.GAIN_FORWARD): (cLo lo_x, cHi hi_x, max(N0_x, N0)); its law `scaleLaw cHi`: entry
    fourth moment cHi² M (w_j⁴ ≤ cHi² N^(4σ)), a Gaussian mixture stays one of ratio cHi T (each entry's mixing law
    pushed forward by w_j²); the input's sources. -/
theorem gain_kindSound (w : ℝ → ℕ → ℝ) (cHi cLo N0 : ℝ) :
    KindSound "gain" (Pre.gainBounded w cHi cLo N0 (Ω := Ω)) := by
  intro A r hr asm S n μ ins od hk ⟨v, σ, mu, g, hd, hv, hp, hng, hex, hκ, hlaw, hcLo, hw⟩ cs c hcs _ hc
  obtain ⟨c0, e, h0, he, -, rfl⟩ := certify_one hd hv hcs hc
  have hval := gain_rule_val (A := A) (r := r) hk hp hng he
  have hexec : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) = fun N ω j => Ops.gainMul (v N ω j) (w N j) := by
    funext N ω j
    simp [hex, hv, gainExec]
  rw [hexec]
  have hasm0 : (∀ s ∈ (n.stated ++ c0.stated).eraseDups, asm s) → ∀ s ∈ c0.stated, asm s := fun hasm s hs =>
    hasm s (stated_sub (List.Subset.refl _) s hs)
  have hN0 : ∀ N, max c0.N0 N0 ≤ N → c0.N0 ≤ N ∧ N0 ≤ N := fun N h => max_le_iff.mp h
  have hmeas : ∀ {m : MeasurableSpace Ω} N, Measurable[m] (fun ω (j : Fin (od N)) => v N ω j) →
      Measurable[m] fun ω (j : Fin (od N)) => Ops.gainMul (v N ω j) (w N j) := fun N h =>
    measurable_pi_iff.mpr fun j => ((measurable_pi_apply j).comp h).mul_const _
  have hsc : ∀ N : ℝ, 1 ≤ N → N ^ (2 * val A r e) = N ^ (2 * val A r σ) * N ^ (2 * val A r c0.exp) := fun N hN => by
    rw [hval, val_add, mul_add, Real.rpow_add (by linarith)]
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · obtain ⟨hi, hh⟩ := h0.1 (hasm0 hasm)
    obtain ⟨-, -, hm⟩ := h0.2 (hasm0 hasm)
    -- every entry's square is at most their sum: integrable beyond the input's threshold
    have iz : ∀ N : ℝ, 1 ≤ N → c0.N0 ≤ N → Integrable (fun ω => ms (od N) fun j => Ops.gainMul (v N ω j) (w N j)) μ :=
      fun N hN hNx => ((hi N hN hNx).const_mul (∑ j ∈ Finset.range (od N), w N j ^ 2)).mono'
        (measurable_ms (hmeas N (hm N hN))).aestronglyMeasurable (Filter.Eventually.of_forall fun ω => by
          rw [Real.norm_of_nonneg (ms_nonneg _ _)]
          exact (ms_gain _ _ _ (lo := 0) (fun j _ => sq_nonneg _) fun j hj =>
            Finset.single_le_sum (f := fun j => w N j ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_range.mpr hj)).2)
    have hN0x : ∀ N, (n.κ [c0]).2.2 ≤ N → c0.N0 ≤ N := fun N h => by
      rw [hκ] at h
      exact le_of_max_le_left h
    refine ⟨fun N hN hN' => iz N hN (hN0x N hN'), ?_⟩
    simp only [Holds, Cert.of, hκ, Pre.scaleκ]
    have hW := within_weighted (e := c0.exp) (σ := σ) (sLo := cLo) (sHi := cHi)
      (T := ems μ od fun N ω j => Ops.gainMul (v N ω j) (w N j)) hcLo (hh.mono_N0 (le_max_left _ _))
      fun N hN hN' => by
        obtain ⟨hpos, hb⟩ := hw N hN (hN0 N hN').2
        have hP : 0 < N ^ (2 * val A r σ) := Real.rpow_pos_of_pos (by linarith) _
        have hg := fun ω => ms_gain (od N) (v N ω) (w N) (fun j hj => (hb j hj).2) (fun j hj => (hb j hj).1)
        refine ⟨?_, ?_, nonneg_of_mul_nonneg_left ((mul_pos hcLo hP).le.trans ((hb 0 hpos).2.trans (hb 0 hpos).1))
          hP, ems_nonneg μ od v N⟩
        · rw [ems, ems, ← integral_const_mul]
          exact integral_mono ((hi N hN (hN0 N hN').1).const_mul _) (iz N hN (hN0 N hN').1) fun ω => (hg ω).1
        · rw [ems, ems, ← integral_const_mul]
          exact integral_mono (iz N hN (hN0 N hN').1) ((hi N hN (hN0 N hN').1).const_mul _) fun ω => (hg ω).2
    refine ⟨hW.1, fun N hN hN' => ?_⟩
    simpa only [hsc N hN, val_add, mul_add, Real.rpow_add (zero_lt_one.trans_le hN)] using hW.2 N hN hN'
  obtain ⟨hi, hh⟩ := h0.1 (hasm0 hasm)
  obtain ⟨hl, hd', hm⟩ := h0.2 (hasm0 hasm)
  have hl4 := m4e_sound hi hh hl
  refine ⟨⟨fun M' hM' N hN hN' => ?_, fun T' hT' N hN hN' => ?_, fun _ h => by
    simp [Cert.of, hlaw, Pre.scaleLaw] at h⟩,
    n.facts_of_outMeas (outMeas_one fun N _ hx => hmeas N hx) (.cons ⟨hd', hm⟩ .nil)⟩
  · simp only [Cert.of, hκ, hlaw, Pre.scaleLaw, Pre.scaleκ, Option.map_eq_some_iff] at hM' hN'
    obtain ⟨M, hM, rfl⟩ := hM'
    obtain ⟨hNx, hNk⟩ := hN0 N hN'
    obtain ⟨hi4, hle⟩ := hl4.1 M hM N hN hNx
    have hM0 := m4_nonneg hl4 hM
    obtain ⟨-, hb⟩ := hw N hN hNk
    have hNp : 0 < N := by linarith
    set P := N ^ (2 * val A r σ)
    have hP : 0 ≤ P := Real.rpow_nonneg hNp.le _
    have h4 : ∀ ω, ms4 (od N) (fun j => Ops.gainMul (v N ω j) (w N j)) ≤ (cHi * P) ^ 2 * ms4 (od N) (v N ω) :=
      fun ω => by
        simp only [ms4, Ops.gainMul, mul_pow, mul_div_assoc', Finset.mul_sum]
        refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun j hj => ?_) (Nat.cast_nonneg _)
        obtain ⟨hu, hlo⟩ := hb j (Finset.mem_range.mp hj)
        have hw4 : w N j ^ 4 ≤ (cHi * P) ^ 2 := by
          rw [show w N j ^ 4 = (w N j ^ 2) ^ 2 by ring]
          exact pow_le_pow_left₀ (sq_nonneg _) hu 2
        nlinarith [pow_nonneg (sq_nonneg (v N ω j)) 2, sq_nonneg (v N ω j)]
    have hmz : Measurable fun ω => ms4 (od N) fun j => Ops.gainMul (v N ω j) (w N j) :=
      measurable_ms4 (hmeas N (hm N hN))
    have iz4 : Integrable (fun ω => ms4 (od N) fun j => Ops.gainMul (v N ω j) (w N j)) μ :=
      (hi4.const_mul ((cHi * P) ^ 2)).mono' hmz.aestronglyMeasurable (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_of_nonneg (ms4_nonneg _ _)]
        exact h4 ω)
    refine ⟨iz4, ?_⟩
    have h2 : P ^ 2 = N ^ (4 * val A r σ) := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hNp.le]
      norm_num
      ring_nf
    calc ∫ ω, ms4 (od N) (fun j => Ops.gainMul (v N ω j) (w N j)) ∂μ
        ≤ ∫ ω, (cHi * P) ^ 2 * ms4 (od N) (v N ω) ∂μ := integral_mono iz4 (hi4.const_mul _) h4
      _ ≤ (cHi * P) ^ 2 * (M * N ^ (4 * val A r c0.exp)) := by
          rw [integral_const_mul]; exact mul_le_mul_of_nonneg_left hle (sq_nonneg _)
      _ = cHi ^ 2 * M * N ^ (4 * val A r e) := by
          rw [hval, val_add, mul_add, Real.rpow_add hNp, ← h2]
          ring
  · simp only [Cert.of, hκ, hlaw, Pre.scaleLaw, Pre.scaleκ, Option.map_eq_some_iff] at hT' hN'
    obtain ⟨T, hT, rfl⟩ := hT'
    obtain ⟨hNx, hNk⟩ := hN0 N hN'
    obtain ⟨ρ, hρ⟩ := hl.2.1 T hT N hN hNx
    obtain ⟨-, hb⟩ := hw N hN hNk
    have hmix : cHi * T * N ^ (2 * val A r e) = cHi * N ^ (2 * val A r σ) * (T * N ^ (2 * val A r c0.exp)) := by
      rw [hsc N hN]
      ring
    refine ⟨fun i => (ρ i).map fun t => (w N i ^ 2).toNNReal * t, fun i hi => ?_⟩
    obtain ⟨hfin, hratio⟩ := mix_map_const_mul (hρ i hi).2.1 (hρ i hi).2.2 (hb i hi).1
    refine ⟨(hasLaw_gaussMix_const_mul (hρ i hi).1 (w N i)).congr (Filter.Eventually.of_forall fun ω => ?_), hfin,
      by simpa only [Cert.of, hmix] using hratio⟩
    simp only [Ops.gainMul, mul_comm]

/-! ### Non-vacuity -/

/-- The witness node: `gain` of tensor 0 by `N^(1/2)` (the parameter's declared scale width^(1/2)), `scale`'s
    constants. -/
noncomputable def gainWitness : Node (ℕ × ℕ → ℝ) :=
  { op := ⟨{ kind := "gain" }, [0], some ⟨some (Mlp2.width (1 / 2)), none, none⟩, {}⟩
    exec := gainExec fun N _ _ => N ^ (1 / 2 : ℝ)
    κ := Pre.scaleκ 1 1 1
    law := Pre.scaleLaw 1 }

/-- **`Pre.gainBounded` is satisfiable with a nonzero exponent**: ones times the gain `N^(1/2)` (w² = N exactly) hold
    `(width^(1/2); 1, 1)`. -/
theorem gain_witness (asm : String → Prop) (S : String → ℝ → MeasurableSpace (ℕ × ℕ → ℝ)) :
    let d : ℝ → ℕ := fun N => ⌈N⌉₊
    let ins : Inputs (ℕ × ℕ → ℝ) := ⟨[d], [fun _ _ _ => 1]⟩
    Pre.gainBounded (fun N _ => N ^ (1 / 2 : ℝ)) 1 1 1 wA (fun _ => 1) asm S gainWitness gaussianEntries ins d ∧
      List.Forall₂ (fun t c => ConcF wA (fun _ => 1) asm S gaussianEntries t.1 t.2 c) (ins.dims.zip ins.vals)
        [onesCert] ∧
      ∃ c, gainWitness.certify [onesCert] = some c ∧ val wA (fun _ => 1) c.exp = 1 / 2 ∧ c.lo = some 1 := by
  intro d ins
  have hsq : ∀ N : ℝ, 1 ≤ N → (N ^ (1 / 2 : ℝ)) ^ 2 = N ^ (2 * val wA (fun _ => 1) (Mlp2.width (1 / 2))) :=
    fun N hN => by
      rw [val_wwidth, ← Real.rpow_natCast, ← Real.rpow_mul (by linarith)]
      norm_num
  refine ⟨⟨_, _, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl, one_pos, fun N hN _ =>
    ⟨Nat.ceil_pos.mpr (by linarith), fun j _ => by rw [hsq N hN, one_mul]; exact ⟨le_rfl, le_rfl⟩⟩⟩,
    .cons (onesCert_conc asm S) .nil, ?_⟩
  obtain ⟨m, hrule⟩ := Option.isSome_iff_exists.mp
    (show (gainWitness.rule.rule [Exp.one]).isSome = true by decide)
  have hf : gainWitness.fresh [onesCert] = true := rfl
  have hmap : [onesCert].map (·.exp) = [Exp.one] := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte]; rw [hmap, hrule]; rfl, ?_,
    by simp [Cert.of, gainWitness, Pre.scaleκ, onesCert]⟩
  show val wA (fun _ => 1) m = 1 / 2
  rw [gain_rule_val (op := gainWitness.op.op) rfl rfl rfl hrule]
  simp [val_wwidth]

end TensorEngine.AbsInt
