/- ε = 0 for the pre-norm residual network in TRAINING (round 5 covered only ε > 0: the norm's scale 1/sqrt(m) is not
   Lipschitz at 0, so the program with it is outside the master theorem).

   The pattern of `norm_mlp_init_eps0` (NormLimit/Eps0): the program with the TRUNCATED scale s_δ(m) = 1/sqrt(max(m, δ))
   (`NormNet.sD`, Lipschitz for δ > 0) has the limits of `prenorm_t_steps_limit`, and it coincides with the executed ε = 0
   network on the event G = {every norm moment M(l,t) = ms(x_l^t), l < L, t ≤ T, is ≥ δ} (where s_δ(M) = 1/sqrt(M), the
   scale hypothesis `ScaleOK`, and the divisor M + 0 > 0, `ScalePos`). G has probability → 1 as soon as the LIMIT moments
   exceed δ: this is the one hypothesis (`hpos`), a statement about the explicit limit object, discharged at t = 0 by
   the recursion (`preEps0_init_*`: M*(l,0) = q_l ≥ s0² > δ) and not derivable for t ≥ 1 by theory alone (training can in
   principle drive a limit moment to 0: it is reported as a hypothesis, not filled in). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.NormLimit.Eps0
import TensorEngine.Proofs.PreNormLimit.InitLimit

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.PreNorm

open TensorEngine.Programs TensorEngine.Programs.GenX

section Union

/-- Convergence in probability to a limit above δ makes the event {some coordinate < δ} negligible (a finite union). -/
lemma bad_tendsto {M : ℕ} {ι : Type*} (S : Finset ι) (X : ι → (n : ℕ) → (Idx M n → ℝ) → ℝ) (m : ι → ℝ) (δ : ℝ)
    (h : ∀ p ∈ S, CvP (fun n => matsLaw M n) (X p) (m p)) (hm : ∀ p ∈ S, δ < m p) :
    Tendsto (fun n => matsLaw M n {Ws | ∃ p ∈ S, X p n Ws < δ}) atTop (𝓝 0) := by
  have hsum : Tendsto (fun n => ∑ p ∈ S, matsLaw M n {Ws | m p - δ ≤ |X p n Ws - m p|}) atTop (𝓝 0) := by
    have := tendsto_finset_sum S (fun p hp => h p hp (m p - δ) (by linarith [hm p hp]))
    simpa using this
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hsum (fun _ => zero_le) fun n => ?_
  refine le_trans (measure_mono fun Ws hW => ?_) (measure_biUnion_finset_le S _)
  obtain ⟨p, hp, hlt⟩ := hW
  simp only [Set.mem_iUnion, Set.mem_setOf_eq]
  refine ⟨p, hp, ?_⟩
  have := hm p hp
  rw [abs_sub_comm, abs_of_pos (by linarith)]
  linarith

end Union

section Eps0

variable {act dact dl : ℝ → ℝ} {B : ℝ} (c ηu ηW ηv γ s0 σv : ℝ) (L T : ℕ)

/-- The limit moment of the program with the truncated scale s_δ. -/
def momSD (act dact dl : ℝ → ℝ) (c ηu ηW ηv γ s0 σv δ : ℝ) (L T : ℕ) (b : ℕ) : ℝ :=
  GenX.momStar (rMat L T) (rTr L T) (rSig s0 σv) (rPhi act dact dl (NormNet.sD δ) c ηu ηW ηv γ L T)
    (rPsi act dact dl (NormNet.sD δ) c ηu ηW ηv γ L T) (tK L T) b

/-- The event that every norm moment of the program is at least δ. -/
def GoodMom (act dact dl : ℝ → ℝ) (c ηu ηW ηv γ s0 σv δ : ℝ) (L T : ℕ) {n : ℕ} (Ws : Idx (L + 3) n → ℝ) : Prop :=
  ∀ t ≤ T, ∀ l < L, δ ≤ rMo act dact dl (NormNet.sD δ) c ηu ηW ηv γ s0 σv L T Ws (iM L T l t)

/-- The program's norm moments converge to the limit moments of the truncated program. -/
lemma moment_cvp (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl) {δ : ℝ} (hδ : 0 < δ) {b : ℕ}
    (hb : b ≤ tK L T) :
    CvP (fun n => matsLaw (L + 3) n) (fun n Ws => rMo act dact dl (NormNet.sD δ) c ηu ηW ηv γ s0 σv L T Ws b)
      (momSD act dact dl c ηu ηW ηv γ s0 σv δ L T b) := fun ζ hζ =>
  (preT_limit c ηu ηW ηv γ s0 σv L T ha hd hB hl (NormNet.sD_lip hδ)).2 b hb ζ hζ

/-- The good event has probability → 1 once the limit norm moments exceed δ. -/
lemma good_tendsto (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl) {δ : ℝ} (hδ : 0 < δ)
    (hpos : ∀ t ≤ T, ∀ l < L, δ < momSD act dact dl c ηu ηW ηv γ s0 σv δ L T (iM L T l t)) :
    Tendsto (fun n => matsLaw (L + 3) n
      {Ws : Idx (L + 3) n → ℝ | ¬ GoodMom act dact dl c ηu ηW ηv γ s0 σv δ L T Ws}) atTop (𝓝 0) := by
  have h := bad_tendsto (M := L + 3) (Finset.range (T + 1) ×ˢ Finset.range L)
    (fun p n Ws => rMo act dact dl (NormNet.sD δ) c ηu ηW ηv γ s0 σv L T Ws (iM L T p.2 p.1))
    (fun p => momSD act dact dl c ηu ηW ηv γ s0 σv δ L T (iM L T p.2 p.1)) δ
    (fun p hp => by
      obtain ⟨h1, h2⟩ := Finset.mem_product.1 hp
      exact moment_cvp c ηu ηW ηv γ s0 σv L T ha hd hB hl hδ
        (iM_lt_tK (Finset.mem_range.1 h2) (Nat.lt_succ_iff.1 (Finset.mem_range.1 h1))).le)
    (fun p hp => by
      obtain ⟨h1, h2⟩ := Finset.mem_product.1 hp
      exact hpos p.1 (Nat.lt_succ_iff.1 (Finset.mem_range.1 h1)) p.2 (Finset.mem_range.1 h2))
  refine h.congr' (Eventually.of_forall fun n => ?_)
  have hset : {Ws : Idx (L + 3) n → ℝ | ∃ p ∈ Finset.range (T + 1) ×ˢ Finset.range L,
      rMo act dact dl (NormNet.sD δ) c ηu ηW ηv γ s0 σv L T Ws (iM L T p.2 p.1) < δ}
      = {Ws | ¬ GoodMom act dact dl c ηu ηW ηv γ s0 σv δ L T Ws} := by
    ext Ws
    simp only [Set.mem_setOf_eq, GoodMom]
    constructor
    · rintro ⟨p, hp, hlt⟩ hall
      obtain ⟨h1, h2⟩ := Finset.mem_product.1 hp
      exact absurd (hall p.1 (Nat.lt_succ_iff.1 (Finset.mem_range.1 h1)) p.2 (Finset.mem_range.1 h2))
        (not_le.2 hlt)
    · intro hn
      by_contra hcon
      push_neg at hcon
      refine hn fun t ht l hl => ?_
      by_contra hlt
      exact hlt (hcon (t, l) (Finset.mem_product.2 ⟨Finset.mem_range.2 (Nat.lt_succ_of_le ht), Finset.mem_range.2 hl⟩))
  exact congrArg (matsLaw (L + 3) n) hset

/-- On the good event the truncated scale is the executed norm's scale at ε = 0, and the divisor is positive. -/
lemma good_scale {n : ℕ} {δ : ℝ} (hδ : 0 < δ) (Ws : Idx (L + 3) n → ℝ)
    (hG : GoodMom act dact dl c ηu ηW ηv γ s0 σv δ L T Ws) :
    ScaleOK act dact dl (NormNet.sD δ) 0 c ηu ηW ηv γ s0 σv L T Ws ∧
      ScalePos act dact dl (NormNet.sD δ) 0 c ηu ηW ηv γ s0 σv L T Ws :=
  ⟨fun t ht l hl => NormNet.sD_of_le (hG t ht l hl),
    fun t ht l hl => by have := hG t ht l hl; linarith⟩

/-- **The executed ε = 0 pre-norm network after t ≤ T SGD steps: its output converges to the limit moment f*_t of the
    truncated program**, provided the limit norm moments exceed δ (`hpos`). -/
theorem preEps0_out_limit (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl) {δ : ℝ} (hδ : 0 < δ)
    (hpos : ∀ t ≤ T, ∀ l < L, δ < momSD act dact dl c ηu ηW ηv γ s0 σv δ L T (iM L T l t)) {t : ℕ} (ht : t ≤ T) :
    CvP (fun n => matsLaw (L + 3) n) (fun n Ws => netOut act 0 γ c L
        (rState act dact dl (NormNet.sD δ) 0 c ηu ηW ηv γ s0 σv L T Ws t).2.1
        (rState act dact dl (NormNet.sD δ) 0 c ηu ηW ηv γ s0 σv L T Ws t).1
        (rState act dact dl (NormNet.sD δ) 0 c ηu ηW ηv γ s0 σv L T Ws t).2.2)
      (momSD act dact dl c ηu ηW ηv γ s0 σv δ L T (iO L T t)) := by
  refine NormNet.cvp_of_good (good_tendsto c ηu ηW ηv γ s0 σv L T ha hd hB hl hδ hpos)
    (Y := fun n Ws => rMo act dact dl (NormNet.sD δ) c ηu ηW ηv γ s0 σv L T Ws (iO L T t)) ?_
    (moment_cvp c ηu ηW ηv γ s0 σv L T ha hd hB hl hδ (iO_lt_tK ht).le)
  intro n Ws hW
  have hG : GoodMom act dact dl c ηu ηW ηv γ s0 σv δ L T Ws := not_not.1 hW
  obtain ⟨hS, hP⟩ := good_scale c ηu ηW ηv γ s0 σv L T hδ Ws hG
  exact (rState_exec hS hP ht).1

/-- The mean square of the executed ε = 0 stream x_l^t (the norm's input, l < L) converges to the limit moment M*(l,t). -/
theorem preEps0_ms_limit (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl) {δ : ℝ} (hδ : 0 < δ)
    (hpos : ∀ t ≤ T, ∀ l < L, δ < momSD act dact dl c ηu ηW ηv γ s0 σv δ L T (iM L T l t)) {t : ℕ} (ht : t ≤ T)
    {l : ℕ} (hlL : l < L) :
    CvP (fun n => matsLaw (L + 3) n) (fun n Ws => Ops.meanSquare n (netX act 0 γ c
        (rState act dact dl (NormNet.sD δ) 0 c ηu ηW ηv γ s0 σv L T Ws t).2.1
        (rState act dact dl (NormNet.sD δ) 0 c ηu ηW ηv γ s0 σv L T Ws t).1 l))
      (momSD act dact dl c ηu ηW ηv γ s0 σv δ L T (iM L T l t)) := by
  refine NormNet.cvp_of_good (good_tendsto c ηu ηW ηv γ s0 σv L T ha hd hB hl hδ hpos)
    (Y := fun n Ws => rMo act dact dl (NormNet.sD δ) c ηu ηW ηv γ s0 σv L T Ws (iM L T l t)) ?_
    (moment_cvp c ηu ηW ηv γ s0 σv L T ha hd hB hl hδ (iM_lt_tK hlL ht).le)
  intro n Ws hW
  have hG : GoodMom act dact dl c ηu ηW ηv γ s0 σv δ L T Ws := not_not.1 hW
  obtain ⟨hS, hP⟩ := good_scale c ηu ηW ηv γ s0 σv L T hδ Ws hG
  have hX := (rState_exec hS hP ht).2.1 l hlL.le
  have hM := rMo_M act dact dl (NormNet.sD δ) c ηu ηW ηv γ s0 σv L T Ws hlL ht
  rw [hM, Ops.meanSquare_eq]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [hX j]
  ring

/-- On the good event the executed ε = 0 norm's output has mean square EXACTLY γ² (the engine's `rms_norm_output`, no
    ε correction), at every block l < L and every step t ≤ T. -/
theorem preEps0_norm_output_ms {n : ℕ} {δ : ℝ} (hδ : 0 < δ) (Ws : Idx (L + 3) n → ℝ)
    (hG : GoodMom act dact dl c ηu ηW ηv γ s0 σv δ L T Ws) {t : ℕ} (ht : t ≤ T) {l : ℕ} (hlL : l < L) :
    Ops.meanSquare n (nz 0 γ (netX act 0 γ c
        (rState act dact dl (NormNet.sD δ) 0 c ηu ηW ηv γ s0 σv L T Ws t).2.1
        (rState act dact dl (NormNet.sD δ) 0 c ηu ηW ηv γ s0 σv L T Ws t).1 l)) = γ ^ 2 := by
  obtain ⟨hS, hP⟩ := good_scale c ηu ηW ηv γ s0 σv L T hδ Ws hG
  have hX := (rState_exec hS hP ht).2.1 l hlL.le
  have hx : netX act 0 γ c (rState act dact dl (NormNet.sD δ) 0 c ηu ηW ηv γ s0 σv L T Ws t).2.1
      (rState act dact dl (NormNet.sD δ) 0 c ηu ηW ηv γ s0 σv L T Ws t).1 l
      = fun j => val act dact dl (NormNet.sD δ) c ηu ηW ηv γ L T
          (rRw act dact dl (NormNet.sD δ) c ηu ηW ηv γ s0 σv L T Ws j)
          (rMo act dact dl (NormNet.sD δ) c ηu ηW ηv γ s0 σv L T Ws) t l := funext hX
  have hM := rMo_M act dact dl (NormNet.sD δ) c ηu ηW ηv γ s0 σv L T Ws hlL ht
  set M := rMo act dact dl (NormNet.sD δ) c ηu ηW ηv γ s0 σv L T Ws (iM L T l t) with hMdef
  have hMpos : 0 < M := lt_of_lt_of_le hδ (hG t ht l hlL)
  have hsc : NormNet.sD δ M = 1 / Real.sqrt M := by
    have := hS t ht l hlL
    simpa using this
  rw [hx, Ops.meanSquare_eq]
  have hnz : ∀ j, nz 0 γ (fun j => val act dact dl (NormNet.sD δ) c ηu ηW ηv γ L T
      (rRw act dact dl (NormNet.sD δ) c ηu ηW ηv γ s0 σv L T Ws j)
      (rMo act dact dl (NormNet.sD δ) c ηu ηW ηv γ s0 σv L T Ws) t l) j
      = γ * NormNet.sD δ M * val act dact dl (NormNet.sD δ) c ηu ηW ηv γ L T
          (rRw act dact dl (NormNet.sD δ) c ηu ηW ηv γ s0 σv L T Ws j)
          (rMo act dact dl (NormNet.sD δ) c ηu ηW ηv γ s0 σv L T Ws) t l :=
    fun j => nz_eq hS ht hlL j
  simp only [hnz]
  have hsq : (NormNet.sD δ M) ^ 2 = 1 / M := by
    rw [hsc, div_pow, one_pow, Real.sq_sqrt hMpos.le]
  have hsum : ∑ j, (γ * NormNet.sD δ M * val act dact dl (NormNet.sD δ) c ηu ηW ηv γ L T
        (rRw act dact dl (NormNet.sD δ) c ηu ηW ηv γ s0 σv L T Ws j)
        (rMo act dact dl (NormNet.sD δ) c ηu ηW ηv γ s0 σv L T Ws) t l) ^ 2
      = γ ^ 2 * (NormNet.sD δ M) ^ 2 * ∑ j, (val act dact dl (NormNet.sD δ) c ηu ηW ηv γ L T
        (rRw act dact dl (NormNet.sD δ) c ηu ηW ηv γ s0 σv L T Ws j)
        (rMo act dact dl (NormNet.sD δ) c ηu ηW ηv γ s0 σv L T Ws) t l) ^ 2 := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  have hMv : (∑ j, (val act dact dl (NormNet.sD δ) c ηu ηW ηv γ L T
        (rRw act dact dl (NormNet.sD δ) c ηu ηW ηv γ s0 σv L T Ws j)
        (rMo act dact dl (NormNet.sD δ) c ηu ηW ηv γ s0 σv L T Ws) t l) ^ 2) / n = M := by
    rw [hM]
    congr 1
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [hsum, mul_div_assoc, hMv, hsq]
  have hM0 := hMpos.ne'
  field_simp

end Eps0


section Init

variable (act : ℝ → ℝ) (c γ s0 σv : ℝ) (L : ℕ)

/-- At initialisation (the T = 0 program, dact = dl = 0) with the truncation level δ = s0²/2 < s0² ≤ q_l, the limit norm
    moments are the recursion's q_l. -/
lemma momSD_init (ha : Lip act) (hs0 : s0 ≠ 0) {l : ℕ} (hl : l < L) :
    momSD act (fun _ => (0 : ℝ)) (fun _ => (0 : ℝ)) c 0 0 0 γ s0 σv (s0 ^ 2 / 2) L 0 (iM L 0 l 0)
      = preQ act 0 γ s0 c l := by
  have hs2 : 0 < s0 ^ 2 := by positivity
  have hsc : ScaleLim (NormNet.sD (s0 ^ 2 / 2)) act 0 γ s0 c L := fun l' _ =>
    NormNet.sD_of_le (by have := sq_le_preQ act 0 γ s0 c l'; linarith)
  exact momStar_iM_preQ act (fun _ => (0 : ℝ)) (fun _ => (0 : ℝ)) (NormNet.sD (s0 ^ 2 / 2)) c 0 0 0 γ s0 σv 0 L 0
    ha hsc le_rfl hl

/-- **ε = 0 at initialisation**: the mean square of the executed stream x_l (l < L, the norm's input) converges to the
    recursion's q_l = s0² + l c² Fsq act (γ²) (the executed network started from the program's arrays). -/
theorem preEps0_init_ms_limit (ha : Lip act) (hs0 : s0 ≠ 0) {l : ℕ} (hl : l < L) :
    CvP (fun n => matsLaw (L + 3) n) (fun n Ws => Ops.meanSquare n (netX act 0 γ c
        (rState act (fun _ => (0 : ℝ)) (fun _ => (0 : ℝ)) (NormNet.sD (s0 ^ 2 / 2)) 0 c 0 0 0 γ s0 σv L 0 Ws 0).2.1
        (rState act (fun _ => (0 : ℝ)) (fun _ => (0 : ℝ)) (NormNet.sD (s0 ^ 2 / 2)) 0 c 0 0 0 γ s0 σv L 0 Ws 0).1 l))
      (preQ act 0 γ s0 c l) := by
  have hs2 : 0 < s0 ^ 2 := by positivity
  have hδ : 0 < s0 ^ 2 / 2 := by positivity
  have hpos : ∀ t ≤ 0, ∀ l' < L, s0 ^ 2 / 2 < momSD act (fun _ => (0 : ℝ)) (fun _ => (0 : ℝ)) c 0 0 0 γ s0 σv
      (s0 ^ 2 / 2) L 0 (iM L 0 l' t) := by
    intro t ht l' hl'
    have : t = 0 := by omega
    subst this
    rw [momSD_init act c γ s0 σv L ha hs0 hl']
    have := sq_le_preQ act 0 γ s0 c l'
    linarith
  have h := preEps0_ms_limit (B := 0) c 0 0 0 γ s0 σv L 0 ha lip_zero (fun x => by simp) lip_zero hδ hpos
    (Nat.zero_le 0) hl
  rwa [momSD_init act c γ s0 σv L ha hs0 hl] at h

end Init

end TensorEngine.Programs.PreNorm
