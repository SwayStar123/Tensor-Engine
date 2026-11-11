/- The attention ops' per-op claims (scores, probs, attn, merge) for `qAll`: the shapes of `ContractClaims`,
   `SoftmaxClaims`, `AttendOverlapClaims`, `ReshapeClaims`, from the scales and the base point's two forward claims (the
   scores' CLT bound, through the definition of `q6`'s forward; the attention output's common part and score-value
   covariance, `hZ`). -/
import TensorEngine.Proofs.RuleCheck.ConcreteAttnBasic
import TensorEngine.Proofs.TrainedAttention.Claims1
import TensorEngine.Proofs.TrainedAttention.Quant2Basic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Finset

namespace TensorEngine.Rules.TrainedAttn

open Exp TensorEngine.Rules Ops

variable {A : Finset String} {r : String → ℝ} {p : Par} {V H D T : ℝ → ℕ} {ed hk : Exp}

/-- Nonnegativity of a quantity's four components (for N ≥ 1). -/
def NonnegQ (q : ChangeQ) : Prop := Nonneg q.1 ∧ ∀ c, Nonneg (chq q c)

theorem NonnegQ.ch {q : ChangeQ} (h : NonnegQ q) :
    Nonneg q.2.1 ∧ Nonneg q.2.2.1 ∧ Nonneg q.2.2.2.1 ∧ Nonneg q.2.2.2.2 :=
  ⟨h.2 0, h.2 1, h.2 2, h.2 3⟩

theorem linQ_nonnegQ (k s a g : ℝ → ℝ) (nn : ℝ → ℕ) (ρ P Nfi : ℝ → ℝ) (qin : ChangeQ)
    (hρ : Nonneg ρ) (hP : Nonneg P) (hNf : Nonneg Nfi) (hin : NonnegQ qin) :
    NonnegQ (linQ k s a g nn ρ P Nfi qin) := by
  have h := fun N (hN : 1 ≤ N) => linQ_nonneg k s a g nn ρ P Nfi qin N (hρ N hN) (hP N hN) (hNf N hN)
    (hin.1 N hN) (hin.2 0 N hN) (hin.2 1 N hN) (hin.2 2 N hN) (hin.2 3 N hN)
  refine ⟨fun N hN => (h N hN).1, fun c => ?_⟩
  fin_cases c
  · exact fun N hN => (h N hN).2.1
  · exact fun N hN => (h N hN).2.2.1
  · exact fun N hN => (h N hN).2.2.2.1
  · exact fun N hN => (h N hN).2.2.2.2

theorem prefix_nonneg (S : Scales A r p V H D T ed hk) :
    NonnegQ (q3 A r p V H D) ∧ NonnegQ (q4 A r p V H D) ∧ NonnegQ (q5 A r p V H D) := by
  have n2 := q2_nonneg S
  have h2 : NonnegQ (q2 p V H D) := ⟨n2.1, fun c => by
    fin_cases c
    · exact n2.2.1
    · exact n2.2.2.1
    · exact n2.2.2.2.1
    · exact n2.2.2.2.2⟩
  have hρ : Nonneg (rho (PS H D) (NW A r)) := fun N _ => le_trans zero_le_one (one_le_rho _ _ _)
  have hW : Nonneg (NW A r) := fun N hN => (NW_pos N hN).le
  exact ⟨linQ_nonnegQ _ _ _ _ _ _ _ _ _ hρ PS_nonneg hW h2, linQ_nonnegQ _ _ _ _ _ _ _ _ _ hρ PS_nonneg hW h2,
    linQ_nonnegQ _ _ _ _ _ _ _ _ _ hρ PS_nonneg hW h2⟩

/-- **The score contraction's claims** (over head_dim, exponent ed; multiplier exponent hk; aligned gain ed). -/
theorem contract_claims (S : Scales A r p V H D T ed hk) (β KS : ℝ) (hβ : 0 ≤ β) (hKS : 0 < KS)
    (qq qk : ChangeQ) (hq : NonnegQ qq) (hk' : NonnegQ qk) :
    ContractClaims A r qq qk (q6 β KS p.κ D qq qk) ed hk ed := by
  obtain ⟨Cκ, hCκ⟩ := S.κ
  obtain ⟨cD, hcD, hD⟩ := size_le S.sD
  have hpow : ∀ N : ℝ, 1 ≤ N → 0 < N ^ val A r ed := fun N hN => Real.rpow_pos_of_pos (by linarith) _
  refine ⟨fun N => KS * p.κ N ^ 2 * D N / N ^ val A r ed, fun N => N ^ val A r ed,
    fun N => D N * N ^ val A r ed / KS, 3 * β, ?_, fun N _ => rfl, ?_, ⟨fun N hN => ?_, fun N hN => ?_,
      hq.1, hk'.1, fun c => ⟨hq.2 c, hk'.2 c⟩⟩, ⟨fun N hN => ?_, fun N hN => ?_, fun N hN => ?_, fun N hN => ?_⟩,
    fun N hN => ?_, fun c N hN => ?_⟩
  · refine ⟨KS * Cκ * cD, fun N hN => ?_⟩
    have h1 := hCκ N hN
    have h2 := hD N hN
    have hp := hpow N hN
    have hκ0 := sq_nonneg (p.κ N)
    rw [div_le_iff₀ hp]
    calc KS * p.κ N ^ 2 * D N ≤ KS * (Cκ * N ^ (2 * val A r hk)) * (cD * N ^ val A r ed) := by
          apply mul_le_mul (mul_le_mul_of_nonneg_left h1 hKS.le) h2 (Nat.cast_nonneg _)
          exact mul_nonneg hKS.le (le_trans hκ0 h1)
      _ = KS * Cκ * cD * N ^ (2 * val A r hk) * N ^ val A r ed := by ring
  · refine ⟨cD / KS, fun N hN => ?_⟩
    have h2 := hD N hN
    have hp := hpow N hN
    have e : N ^ (2 * val A r ed) = N ^ val A r ed * N ^ val A r ed := by
      rw [← Real.rpow_add (by linarith)]; ring_nf
    rw [e, div_le_iff₀ hKS]
    calc (D N : ℝ) * N ^ val A r ed ≤ cD * N ^ val A r ed * N ^ val A r ed := mul_le_mul_of_nonneg_right h2 hp.le
      _ = cD / KS * (N ^ val A r ed * N ^ val A r ed) * KS := by field_simp
  · exact div_nonneg (mul_nonneg (Nat.cast_nonneg _) (hpow N hN).le) hKS.le
  · exact div_nonneg (mul_nonneg (mul_nonneg hKS.le (sq_nonneg _)) (Nat.cast_nonneg _)) (hpow N hN).le
  · have := hq.2 0 N hN; have := hk'.2 0 N hN; have := hq.1 N hN; have := hk'.1 N hN
    show 0 ≤ 3 * β * (p.κ N ^ 2 * (D N : ℝ) ^ 2) * _; positivity
  · have := hq.2 1 N hN; have := hk'.2 1 N hN; have := hq.1 N hN; have := hk'.1 N hN
    show 0 ≤ 3 * β * (p.κ N ^ 2 * (D N : ℝ) ^ 2) * _; positivity
  · have := hq.2 2 N hN; have := hk'.2 2 N hN; have := hq.1 N hN; have := hk'.1 N hN
    show 0 ≤ 3 * β * (p.κ N ^ 2 * (D N : ℝ) ^ 2) * _; positivity
  · have := hq.2 3 N hN; have := hk'.2 3 N hN; have := hq.1 N hN; have := hk'.1 N hN
    show 0 ≤ 3 * β * (p.κ N ^ 2 * (D N : ℝ) ^ 2) * _; positivity
  · have hp := (hpow N hN).ne'
    show KS * p.κ N ^ 2 * D N * (qq.1 N * qk.1 N) = KS * p.κ N ^ 2 * D N / N ^ val A r ed * N ^ val A r ed * qq.1 N * qk.1 N
    field_simp
  · have hp := (hpow N hN).ne'
    have hG : D N * N ^ val A r ed / KS * (KS * p.κ N ^ 2 * D N / N ^ val A r ed) = p.κ N ^ 2 * (D N : ℝ) ^ 2 := by
      field_simp
    rw [hG]
    fin_cases c <;> exact le_of_eq (by simp only [chq, q6]; ring)

theorem q6_nonnegQ (β KS : ℝ) (hβ : 0 ≤ β) (hKS : 0 < KS) (qq qk : ChangeQ) (hq : NonnegQ qq) (hk' : NonnegQ qk) :
    NonnegQ (q6 β KS p.κ D qq qk) := by
  refine ⟨fun N hN => ?_, fun c => ?_⟩
  · have := hq.1 N hN; have := hk'.1 N hN
    show 0 ≤ KS * p.κ N ^ 2 * D N * (qq.1 N * qk.1 N); positivity
  · fin_cases c <;> intro N hN <;> simp only [chq, q6] <;>
      (have := hq.2 0 N hN; have := hk'.2 0 N hN; have := hq.2 1 N hN; have := hk'.2 1 N hN;
       have := hq.2 2 N hN; have := hk'.2 2 N hN; have := hq.2 3 N hN; have := hk'.2 3 N hN;
       have := hq.1 N hN; have := hk'.1 N hN;
       simp only [chq] at *; positivity)

/-- **The softmax row's claims** over T = Θ(N^seq) keys. -/
theorem softmax_claims (S : Scales A r p V H D T ed hk) (M0 M1 : ℝ) (qs : ChangeQ) (hs : NonnegQ qs) :
    SoftmaxClaims A r qs (q7 M0 M1 T qs) (Attn.seq 1) := by
  obtain ⟨c1, hc1, hT⟩ := size_ge S.sT
  have hT2 : ∀ N : ℝ, 1 ≤ N → (N ^ val A r (Attn.seq 1)) ^ 2 / (T N : ℝ) ^ 2 ≤ 1 / c1 ^ 2 := fun N hN => by
    have h1 := hT N hN
    have hp : 0 < N ^ val A r (Attn.seq 1) := Real.rpow_pos_of_pos (by linarith) _
    have hTp : 0 < (T N : ℝ) := lt_of_lt_of_le (mul_pos hc1 hp) h1
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith [pow_le_pow_left₀ (mul_pos hc1 hp).le h1 2]
  refine ⟨fun N => N ^ val A r (Attn.seq 1), Real.exp (2 * M0) / c1 ^ 2 + 4 * Real.exp (4 * M1) *
    Real.exp (4 * M0) / c1 ^ 2, fun N _ => rfl, hs.2, ⟨fun N hN => ?_, fun N hN => ?_, fun N hN => ?_, fun N hN => ?_⟩,
    fun N hN => ?_, fun c N hN => ?_⟩
  · have := hs.2 0 N hN; show 0 ≤ 4 * Real.exp (4 * M1) * Real.exp (4 * M0) / (T N : ℝ) ^ 2 * qs.2.1 N
    simp only [chq] at this; positivity
  · have := hs.2 1 N hN; show 0 ≤ 4 * Real.exp (4 * M1) * Real.exp (4 * M0) / (T N : ℝ) ^ 2 * qs.2.2.1 N
    simp only [chq] at this; positivity
  · have := hs.2 2 N hN; show 0 ≤ 4 * Real.exp (4 * M1) * Real.exp (4 * M0) / (T N : ℝ) ^ 2 * qs.2.2.2.1 N
    simp only [chq] at this; positivity
  · have := hs.2 3 N hN; show 0 ≤ 4 * Real.exp (4 * M1) * Real.exp (4 * M0) / (T N : ℝ) ^ 2 * qs.2.2.2.2 N
    simp only [chq] at this; positivity
  · show Real.exp (2 * M0) / (T N : ℝ) ^ 2 * (N ^ val A r (Attn.seq 1)) ^ 2 ≤ _
    have h := hT2 N hN
    have e : Real.exp (2 * M0) / (T N : ℝ) ^ 2 * (N ^ val A r (Attn.seq 1)) ^ 2
        = Real.exp (2 * M0) * ((N ^ val A r (Attn.seq 1)) ^ 2 / (T N : ℝ) ^ 2) := by ring
    rw [e]
    have := mul_le_mul_of_nonneg_left h (Real.exp_pos (2 * M0)).le
    have h4 : 0 ≤ 4 * Real.exp (4 * M1) * Real.exp (4 * M0) / c1 ^ 2 := by positivity
    calc _ ≤ Real.exp (2 * M0) * (1 / c1 ^ 2) := this
      _ ≤ _ := by rw [mul_one_div]; linarith
  · have h := hT2 N hN
    have hq := hs.2 c N hN
    have hK : 0 ≤ 4 * Real.exp (4 * M1) * Real.exp (4 * M0) := by positivity
    have e : chq (q7 M0 M1 T qs) c N * (N ^ val A r (Attn.seq 1)) ^ 2
        = 4 * Real.exp (4 * M1) * Real.exp (4 * M0) * ((N ^ val A r (Attn.seq 1)) ^ 2 / (T N : ℝ) ^ 2)
          * chq qs c N := by
      fin_cases c <;> simp only [chq, q7] <;> ring
    rw [e]
    have h2 : 4 * Real.exp (4 * M1) * Real.exp (4 * M0) * ((N ^ val A r (Attn.seq 1)) ^ 2 / (T N : ℝ) ^ 2)
        ≤ 4 * Real.exp (4 * M1) * Real.exp (4 * M0) / c1 ^ 2 := by
      have := mul_le_mul_of_nonneg_left h hK; rwa [mul_one_div] at this
    have h3 : 0 ≤ Real.exp (2 * M0) / c1 ^ 2 := by positivity
    nlinarith [mul_le_mul_of_nonneg_right h2 hq]

theorem q7_nonnegQ (M0 M1 : ℝ) (qs : ChangeQ) (hs : NonnegQ qs) : NonnegQ (q7 M0 M1 T qs) := by
  refine ⟨fun N _ => by show 0 ≤ Real.exp (2 * M0) / (T N : ℝ) ^ 2; positivity, fun c => ?_⟩
  fin_cases c <;> intro N hN <;> simp only [chq, q7] <;>
    (have := hs.2 0 N hN; have := hs.2 1 N hN; have := hs.2 2 N hN; have := hs.2 3 N hN; simp only [chq] at *;
     positivity)

/-- **The attention output's claims** (T = Θ(N^seq) keys, aligned gain T², `AttendOverlapClaims` at overlap exponent
    e with the scores qs as logits). The model's common-part count is 1 (fixed-vocabulary collision floor).
    The stronger base-point bound E[1_E ms(attn)] ≤ K_Z (q_v / T + q_v q_s N^(2e)) remains an explicit `zBound`
    hypothesis of this trained theorem; it is not derived from that collision floor. -/
theorem attend_claims (S : Scales A r p V H D T ed hk) (β KZ M0 : ℝ) (hKZ : 0 ≤ KZ) (M1 : ℝ)
    (qs qv : ChangeQ) (hs : NonnegQ qs) (hv : NonnegQ qv) (e : Exp) (zf : ℝ → ℝ)
    (hZ : ∀ N : ℝ, 1 ≤ N → zf N ≤ KZ * (qv.1 N / T N + qv.1 N * qs.1 N * N ^ (2 * val A r e))) :
    AttendOverlapClaims A r (q7 M0 M1 T qs) qv qs (q8 β T qv (q7 M0 M1 T qs) zf) (Attn.seq 1) one e
      (Attn.seq 1) := by
  obtain ⟨c2, hc2, hT⟩ := size_le S.sT
  obtain ⟨c1, hc1, hTl⟩ := size_ge S.sT
  have h7 := q7_nonnegQ (T := T) M0 M1 qs hs
  set K := 3 * max β 1 + KZ * (c2 + c2 ^ 2) * Real.exp (-(2 * M0)) with hK
  have hKZ' : 0 ≤ KZ * (c2 + c2 ^ 2) * Real.exp (-(2 * M0)) := by positivity
  have hK1 : 3 * max β 1 ≤ K := by linarith
  refine ⟨fun N => N ^ val A r (Attn.seq 1), fun _ => 0, fun N => (T N : ℝ) ^ 2, 0, K, fun N _ => rfl,
    upper_size_sq S.sT, ⟨h7.1, fun N _ => le_rfl, hv.1, hs.1, fun N _ => sq_nonneg _, fun c => ⟨h7.2 c, hv.2 c⟩⟩,
    ⟨fun N hN => ?_, fun N hN => ?_, fun N hN => ?_, fun N hN => ?_⟩, fun N hN => by simp [hv.1 N hN], fun N hN => ?_,
    fun c N hN => ?_⟩
  · have := h7.2 0 N hN; have := hv.2 0 N hN; have := hv.1 N hN; have := h7.1 N hN
    show 0 ≤ 3 * max β 1 * (T N : ℝ) ^ 2 * _; simp only [chq] at *; positivity
  · have := h7.2 1 N hN; have := hv.2 1 N hN; have := hv.1 N hN; have := h7.1 N hN
    show 0 ≤ 3 * max β 1 * (T N : ℝ) ^ 2 * _; simp only [chq] at *; positivity
  · have := h7.2 2 N hN; have := hv.2 2 N hN; have := hv.1 N hN; have := h7.1 N hN
    show 0 ≤ 3 * max β 1 * (T N : ℝ) ^ 2 * _; simp only [chq] at *; positivity
  · have := h7.2 3 N hN; have := hv.2 3 N hN; have := hv.1 N hN; have := h7.1 N hN
    show 0 ≤ 3 * max β 1 * (T N : ℝ) ^ 2 * _; simp only [chq] at *; positivity
  · -- forward: the common part at the noise's term, the covariance term at the overlap's
    set a := N ^ val A r (Attn.seq 1)
    set Z := qv.1 N * qs.1 N * N ^ (2 * val A r e)
    have ha : 0 < a := Real.rpow_pos_of_pos (by linarith) _
    have hTp : 0 < (T N : ℝ) := lt_of_lt_of_le (mul_pos hc1 ha) (hTl N hN)
    have hTu := hT N hN
    have hq := hv.1 N hN
    have hZ0 : 0 ≤ Z := mul_nonneg (mul_nonneg hq (hs.1 N hN)) (Real.rpow_nonneg (by linarith) _)
    -- q_v / T ≤ c2 e^{-2M0} · (a e^{2M0} / T² · q_v)
    have k1 : qv.1 N / T N ≤ c2 * Real.exp (-(2 * M0)) * (a * (Real.exp (2 * M0) / (T N : ℝ) ^ 2) * qv.1 N) := by
      have e1 : c2 * Real.exp (-(2 * M0)) * (a * (Real.exp (2 * M0) / (T N : ℝ) ^ 2) * qv.1 N)
          = qv.1 N * (c2 * a) / (T N : ℝ) ^ 2 := by
        rw [Real.exp_neg]
        field_simp
      rw [e1, div_le_div_iff₀ hTp (by positivity)]
      have : qv.1 N * (T N : ℝ) ≤ qv.1 N * (c2 * a) := mul_le_mul_of_nonneg_left hTu hq
      nlinarith
    -- Z ≤ c2² e^{-2M0} · (a² e^{2M0} / T² · Z)
    have k2 : Z ≤ c2 ^ 2 * Real.exp (-(2 * M0)) * (a ^ 2 * (Real.exp (2 * M0) / (T N : ℝ) ^ 2) * Z) := by
      have e2 : c2 ^ 2 * Real.exp (-(2 * M0)) * (a ^ 2 * (Real.exp (2 * M0) / (T N : ℝ) ^ 2) * Z)
          = (c2 * a) ^ 2 * Z / (T N : ℝ) ^ 2 := by
        rw [Real.exp_neg]
        field_simp
      rw [e2, le_div_iff₀ (by positivity)]
      have hsq : (T N : ℝ) ^ 2 ≤ (c2 * a) ^ 2 := pow_le_pow_left₀ hTp.le hTu 2
      nlinarith
    have hY : 0 ≤ a * (Real.exp (2 * M0) / (T N : ℝ) ^ 2) * qv.1 N := by positivity
    have hX : 0 ≤ a ^ 2 * (Real.exp (2 * M0) / (T N : ℝ) ^ 2) * Z := by positivity
    show zf N ≤ K * (a ^ 2 * (Real.exp (2 * M0) / (T N : ℝ) ^ 2) * 0
      + a ^ 2 * (Real.exp (2 * M0) / (T N : ℝ) ^ 2) * Z + a * (Real.exp (2 * M0) / (T N : ℝ) ^ 2) * qv.1 N)
    have hm : 0 ≤ 3 * max β 1 := by positivity
    have hc : KZ * c2 * Real.exp (-(2 * M0)) ≤ K := by
      have : 0 ≤ KZ * c2 ^ 2 * Real.exp (-(2 * M0)) := by positivity
      linarith
    have hc' : KZ * c2 ^ 2 * Real.exp (-(2 * M0)) ≤ K := by
      have : 0 ≤ KZ * c2 * Real.exp (-(2 * M0)) := by positivity
      linarith
    calc zf N ≤ KZ * (qv.1 N / T N + Z) := hZ N hN
      _ ≤ KZ * c2 * Real.exp (-(2 * M0)) * (a * (Real.exp (2 * M0) / (T N : ℝ) ^ 2) * qv.1 N)
          + KZ * c2 ^ 2 * Real.exp (-(2 * M0)) * (a ^ 2 * (Real.exp (2 * M0) / (T N : ℝ) ^ 2) * Z) := by
        nlinarith [mul_le_mul_of_nonneg_left k1 hKZ, mul_le_mul_of_nonneg_left k2 hKZ]
      _ ≤ K * (a * (Real.exp (2 * M0) / (T N : ℝ) ^ 2) * qv.1 N)
          + K * (a ^ 2 * (Real.exp (2 * M0) / (T N : ℝ) ^ 2) * Z) :=
        add_le_add (mul_le_mul_of_nonneg_right hc hY) (mul_le_mul_of_nonneg_right hc' hX)
      _ = _ := by ring
  · -- change
    have hx : 0 ≤ (T N : ℝ) ^ 2 * (chq (q7 M0 M1 T qs) c N * qv.1 N + (q7 M0 M1 T qs).1 N * chq qv c N
        + chq (q7 M0 M1 T qs) c N * chq qv c N) := by
      have := h7.2 c N hN; have := hv.2 c N hN; have := hv.1 N hN; have := h7.1 N hN
      positivity
    have e : chq (q8 β T qv (q7 M0 M1 T qs) zf) c N = 3 * max β 1 * ((T N : ℝ) ^ 2 *
        (chq (q7 M0 M1 T qs) c N * qv.1 N + (q7 M0 M1 T qs).1 N * chq qv c N
          + chq (q7 M0 M1 T qs) c N * chq qv c N)) := by
      fin_cases c <;> simp only [chq, q8] <;> ring
    rw [e]
    exact mul_le_mul_of_nonneg_right hK1 hx

theorem q8_nonnegQ (β : ℝ) (hβ : 0 ≤ β) (qv qp : ChangeQ) (hv : NonnegQ qv) (hp : NonnegQ qp) (zf : ℝ → ℝ)
    (hz : Nonneg zf) : NonnegQ (q8 β T qv qp zf) := by
  refine ⟨hz, fun c => ?_⟩
  fin_cases c <;> intro N hN <;> simp only [chq, q8] <;>
    (have := hv.2 0 N hN; have := hv.2 1 N hN; have := hv.2 2 N hN; have := hv.2 3 N hN; have := hp.2 0 N hN;
     have := hp.2 1 N hN; have := hp.2 2 N hN; have := hp.2 3 N hN; have := hv.1 N hN; have := hp.1 N hN;
     simp only [chq] at *; positivity)

theorem reshape_claims (q : ChangeQ) (hq : NonnegQ q) : ReshapeClaims A r q q :=
  ⟨1, hq.1, hq.2, ⟨hq.2 0, hq.2 1, hq.2 2, hq.2 3⟩, fun N _ => by simp, fun c N _ => by simp⟩

end TensorEngine.Rules.TrainedAttn
