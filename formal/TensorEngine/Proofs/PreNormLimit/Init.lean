/- The pre-norm residual stream AT INITIALISATION inside the pre-norm T-step NETSOR⊤+ program, and its infinite-width limit.

   Step t = 0 of the program reads no moments: the stream is x_l^0 = u_0 + c Σ_(j<l) g_j^0 with u_0 = the G-var of
   instruction 0 and g_j^0 = the G-var of the first use of matrix j (instruction `iF L T j 0`), `val_x0` (E0). Every one of
   these instructions is the FIRST use of a matrix, so in the limit row map its coordinate is its pivot times its own
   standard Gaussian coordinate (`GenX.zG_first_use`), with pivot² = the limit Gram entry of its input. By induction over the
   depth, the pivot² of block j is E act(γ sc(q_j) X_j)² where X_j = x_j^0 ~ N(0, q_j) is a linear combination of earlier
   DISTINCT Gaussian coordinates, and q_j = `preQ` (E1: the limit of the norm moment M(l,0); E2: the law of the stream).
   Under the scale hypothesis `ScaleLim` (sc(q) = 1/sqrt(q + ε) at the recursion's values) this is
   preFsq q_j = E act(γ sqrt(q_j/(q_j + ε)) Z)², i.e. exactly the recursion q_(l+1) = q_l + c² F_ε(q_l).

   Scope. (E1) holds for l < L: the instruction `iM L T L 0` is the output moment `iO 0` (the program has no norm moment
   at the readout), whose limit is E v_0 x_L^0 = 0, not q_L. The law of the stream (E2) holds for every l ≤ L and every
   MEASURABLE test function (no integrability or growth needed: both sides are integrals against the same law). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.PreNormLimit.Depth
import TensorEngine.Proofs.PreNormLimit.Order
import TensorEngine.Proofs.PreNormLimit.Prog
import TensorEngine.Proofs.Programs.Degenerate.FrozenDefs
import TensorEngine.Proofs.Programs.General.Algebra
import TensorEngine.Proofs.Programs.General.X.MlpStep
import TensorEngine.Proofs.Programs.Stability.Tail

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.PreNorm

open TensorEngine.Programs

/-! ### (E0) The stream at step 0 is read off the G-vars -/

section X0

variable {act dact dl sc : ℝ → ℝ} {c ηu ηW ηv γ : ℝ} {L T : ℕ}

/-- **(E0)** At step 0 the stream x_l^0 (l ≤ L) is u_0 + c Σ_(j<l) g_j^0: no moment enters, for any rows u and m. -/
theorem val_x0 (u m : ℕ → ℝ) {l : ℕ} (hl : l ≤ L) :
    val act dact dl sc c ηu ηW ηv γ L T u m 0 l = u 0 + c * ∑ j : Fin l, u (iF L T j 0) := by
  induction l with
  | zero =>
      rw [val_X0]
      simp
  | succ l ih =>
      rw [val_X 0 (by omega) hl, Nat.add_sub_cancel, ih (by omega), Fin.sum_univ_castSucc]
      simp
      ring

end X0

/-- The stream at step 0 read from a row g (the G-vars of a stage): g_0 + c Σ_(j<l) g_(iF j 0). -/
def x0Row (c : ℝ) (L T l : ℕ) {k : ℕ} (g : Fin k → ℝ) : ℝ := eg g 0 + c * ∑ j : Fin l, eg g (iF L T j 0)

/-- (E0) on rows: the step-0 stream `val` of the rows `eg g` and `eg m` is `x0Row` of g. -/
theorem val_x0_row {act dact dl sc : ℝ → ℝ} {c ηu ηW ηv γ : ℝ} {L T : ℕ} {k k' : ℕ} (g : Fin k → ℝ)
    (m : Fin k' → ℝ) {l : ℕ} (hl : l ≤ L) :
    val act dact dl sc c ηu ηW ηv γ L T (eg g) (eg m) 0 l = x0Row c L T l g :=
  val_x0 (eg g) (eg m) hl

/-! ### Layout: the first uses -/

section Layout

variable {L T : ℕ}

lemma iF_lt_iF {j l : ℕ} (h : j < l) : iF L T j 0 < iF L T l 0 := by
  unfold iF posF
  have := mulT_lt (T := T) h
  omega

lemma two_le_iF_zero (l : ℕ) : 2 ≤ iF L T l 0 := by
  unfold iF
  omega

/-- Instructions of the first step before the first forward use of block j decode by position only. -/
lemma dec_early {p : ℕ} (hp : p < L * (T + 2)) :
    dec L T (p + 2) = if p % (T + 2) = 0 then Role.mm 0 (p / (T + 2))
      else if p % (T + 2) < T + 1 then Role.pm 0 (p / (T + 2)) (p % (T + 2) - 1)
      else Role.fw 0 (p / (T + 2)) := by
  have hbz : p < bz L T := by unfold bz; omega
  unfold dec
  rw [if_neg (by omega), if_neg (by omega), Nat.add_sub_cancel, Nat.mod_eq_of_lt hbz,
    Nat.div_eq_of_lt hbz, if_pos hp]

lemma rMat_val_iF {l : ℕ} (t : ℕ) (hl : l < L) : (rMat L T (iF L T l t) : ℕ) = l := by
  have h : useBlk L T (iF L T l t) = some l := by
    unfold useBlk
    rw [dec_iF t hl]
  unfold rMat
  rw [h]
  simp [hl.le]

lemma rMat_val_none {s : ℕ} (hs : 2 ≤ s) (h : useBlk L T s = none) : (rMat L T s : ℕ) = L + 2 := by
  unfold rMat
  rw [h]
  dsimp only
  rw [if_neg (by omega), if_neg (by omega)]

/-- No instruction before the first forward use of block j uses matrix j. -/
lemma rMat_ne_early {j s : ℕ} (hj : j < L) (hs : s < iF L T j 0) : (rMat L T s : ℕ) ≠ j := by
  by_cases hs2 : s < 2
  · have hnone : useBlk L T s = none := by
      interval_cases s
      · unfold useBlk
        rw [dec_zero]
      · unfold useBlk
        rw [dec_one]
    unfold rMat
    rw [hnone]
    interval_cases s <;> simp <;> omega
  · push_neg at hs2
    obtain ⟨p, rfl⟩ : ∃ p, s = p + 2 := ⟨s - 2, by omega⟩
    have hpF : p < posF T j := by
      unfold iF at hs
      omega
    have hpL : p < L * (T + 2) := lt_trans hpF (posF_lt hj)
    have hdec := dec_early (L := L) (T := T) hpL
    have hdm := Nat.div_add_mod p (T + 2)
    have hlt := Nat.mod_lt p (show 0 < T + 2 by omega)
    by_cases h0 : p % (T + 2) = 0
    · rw [if_pos h0] at hdec
      have hnone : useBlk L T (p + 2) = none := by
        unfold useBlk
        rw [hdec]
      rw [rMat_val_none (by omega) hnone]
      omega
    · rw [if_neg h0] at hdec
      by_cases h1 : p % (T + 2) < T + 1
      · rw [if_pos h1] at hdec
        have hnone : useBlk L T (p + 2) = none := by
          unfold useBlk
          rw [hdec]
        rw [rMat_val_none (by omega) hnone]
        omega
      · rw [if_neg h1] at hdec
        have hsome : useBlk L T (p + 2) = some (p / (T + 2)) := by
          unfold useBlk
          rw [hdec]
        have hq : p / (T + 2) < j := by
          have hr : p % (T + 2) = T + 1 := by omega
          unfold posF at hpF
          by_contra hcon
          push_neg at hcon
          have := mulT_mono (T := T) hcon
          have e : (T + 2) * (p / (T + 2)) = p / (T + 2) * (T + 2) := Nat.mul_comm _ _
          omega
        unfold rMat
        rw [hsome]
        simp
        omega

/-- The first forward use of block j (step 0) is the first use of its matrix. -/
lemma first_use_iF {j : ℕ} (hj : j < L) : ∀ s < iF L T j 0, rMat L T s ≠ rMat L T (iF L T j 0) := by
  intro s hs h
  apply rMat_ne_early hj hs
  rw [h, rMat_val_iF 0 hj]

end Layout

/-! ### The limit row map at stage m -/

section Limit

variable (act dact dl sc : ℝ → ℝ) (c ηu ηW ηv γ s0 σv : ℝ) (L T : ℕ)

/-- The limit parameters at stage m (horizon `tK L T`). -/
abbrev thS (m : ℕ) : GenX.ParG m :=
  GenX.thetaStarG (rMat L T) (rTr L T) (rSig s0 σv) (rPhi act dact dl sc c ηu ηW ηv γ L T)
    (rPsi act dact dl sc c ηu ηW ηv γ L T) (tK L T) m

/-- The limit row map at stage m: the G-vars of a row ξ ~ N(0, I_m). -/
abbrev zS (m : ℕ) (ξ : Fin m → ℝ) : Fin m → ℝ :=
  GenX.zG (rMat L T) (rTr L T) (rSig s0 σv) (rPhi act dact dl sc c ηu ηW ηv γ L T) m
    (thS act dact dl sc c ηu ηW ηv γ s0 σv L T m) ξ

/-- The limit Gram entry of the input of instruction k at stage k. -/
abbrev gS (k : ℕ) : ℝ :=
  GenX.gramG (rMat L T) (rTr L T) (rSig s0 σv) (rPhi act dact dl sc c ηu ηW ηv γ L T) k
    (thS act dact dl sc c ηu ηW ηv γ s0 σv L T k) k k

/-- The scale hypothesis: the norm's scale function at the recursion's values is 1/sqrt(q + ε). -/
def ScaleLim (sc act : ℝ → ℝ) (ε γ s0 c : ℝ) (L : ℕ) : Prop :=
  ∀ l ≤ L, sc (preQ act ε γ s0 c l) = 1 / Real.sqrt (preQ act ε γ s0 c l + ε)

/-- A first-use coordinate of the limit row map is its pivot times its own Gaussian coordinate. -/
lemma eg_zS_first {k m : ℕ} (hkm : k < m) (hk : ∀ s < k, rMat L T s ≠ rMat L T k) (ξ : Fin m → ℝ) :
    eg (zS act dact dl sc c ηu ηW ηv γ s0 σv L T m ξ) k
      = Real.sqrt (gS act dact dl sc c ηu ηW ηv γ s0 σv L T k) * ξ ⟨k, hkm⟩ := by
  have h1 := GenX.zG_first_use (rMat L T) (rTr L T) (rSig s0 σv) (rPhi act dact dl sc c ηu ηW ηv γ L T) hk m hkm
    (thS act dact dl sc c ηu ηW ηv γ s0 σv L T m) ξ
  have hc : ∀ t < k, cls (rMat L T) (rTr L T) t ≠ cls (rMat L T) (rTr L T) k :=
    fun t ht h => hk t ht ((cls_eq_iff _ _).1 h).1
  have h2 := GenX.pivotStar_first (rMat L T) (rTr L T) (rSig s0 σv) (rPhi act dact dl sc c ηu ηW ηv γ L T)
    (rPsi act dact dl sc c ηu ηW ηv γ L T) (K := tK L T) hkm hc
  unfold eg
  rw [dif_pos hkm]
  exact h1.trans (by rw [h2])

/-- The input of instruction 0 is the constant s0. -/
lemma inpM_zero {m : ℕ} (θ : GenX.ParG m) (u : Fin 0 → ℝ) :
    GenX.inpM (rSig s0 σv) (rPhi act dact dl sc c ηu ηW ηv γ L T) θ 0 0 u = s0 := by
  unfold GenX.inpM
  rw [dif_pos le_rfl]
  simp [rSig, rPhi, dec_zero]

/-- The Gram entry of instruction 0 is s0². -/
lemma gS_zero : gS act dact dl sc c ηu ηW ηv γ s0 σv L T 0 = s0 ^ 2 := by
  unfold gS GenX.gramG
  simp only [inpM_zero]
  simp [sq]

/-- The input of the first forward use of block l (step 0) is act(γ sc(M(l,0)) x_l^0), the moment read from the parameters. -/
lemma inpM_iF {l : ℕ} (hl : l < L) {m : ℕ} (θ : GenX.ParG m) (u : Fin (iF L T l 0) → ℝ) :
    GenX.inpM (rSig s0 σv) (rPhi act dact dl sc c ηu ηW ηv γ L T) θ (iF L T l 0) (iF L T l 0) u
      = act (γ * sc (GenX.pg θ 4 (iM L T l 0) (iM L T l 0)) * x0Row c L T l u) := by
  have hσ : rSig s0 σv (iF L T l 0) = 1 := by
    have := two_le_iF_zero (L := L) (T := T) l
    unfold rSig
    rw [if_neg (by omega), if_neg (by omega)]
  have hlt : iM L T l 0 < iF L T l 0 := iM_lt_iF 0
  unfold GenX.inpM
  rw [dif_pos le_rfl, hσ, one_mul]
  simp only [rPhi, dec_iF 0 hl, zRow]
  rw [val_x0_row _ _ hl.le]
  have he : eg (fun b : Fin (iF L T l 0) => GenX.pg θ 4 (b : ℕ) (b : ℕ)) (iM L T l 0) = GenX.pg θ 4 (iM L T l 0) (iM L T l 0) := by
    unfold eg
    rw [dif_pos hlt]
  rw [he]
  rfl

end Limit

/-! ### The stream's Gaussian coefficients -/

section Coef

open TensorEngine.Programs.ResNet (Fsq_nonneg)

variable (act : ℝ → ℝ) (ε γ s0 c : ℝ) (L T : ℕ)

/-- The coefficient of the coordinate of block l's first use in the stream: c times the pivot sqrt(preFsq q_l). -/
def cfB (l : ℕ) : ℝ := c * Real.sqrt (preFsq act ε γ (preQ act ε γ s0 c l))

/-- The coefficients of the Gaussian coordinates in the stream x_l^0 = Σ_k ξ_k cfN l k: |s0| at coordinate 0 and
    c sqrt(preFsq q_j) at the coordinate iF j 0 of block j < l (the pivots of the first uses). -/
def cfN : ℕ → ℕ → ℝ
  | 0 => fun k => if k = 0 then Real.sqrt (s0 ^ 2) else 0
  | l + 1 => fun k => cfN l k + if k = iF L T l 0 then cfB act ε γ s0 c l else 0

lemma cfB_sq (l : ℕ) : cfB act ε γ s0 c l ^ 2 = c ^ 2 * preFsq act ε γ (preQ act ε γ s0 c l) := by
  unfold cfB
  rw [mul_pow, Real.sq_sqrt (by unfold preFsq; exact Fsq_nonneg act _)]

/-- The coordinate of block l' is not used by the first l ≤ l' blocks. -/
lemma cfN_at {l l' : ℕ} (h : l ≤ l') : cfN act ε γ s0 c L T l (iF L T l' 0) = 0 := by
  induction l with
  | zero =>
      have := two_le_iF_zero (L := L) (T := T) l'
      simp only [cfN]
      rw [if_neg (by omega)]
  | succ l ih =>
      simp only [cfN]
      rw [ih (by omega), if_neg (iF_lt_iF (show l < l' by omega)).ne', add_zero]

/-- A sum over Fin m with an indicator of one coordinate. -/
lemma sum_idx {m i0 : ℕ} (h : i0 < m) (F : Fin m → ℝ) :
    ∑ i : Fin m, (if (i : ℕ) = i0 then F i else 0) = F ⟨i0, h⟩ := by
  rw [Finset.sum_eq_single ⟨i0, h⟩]
  · simp
  · intro i _ hi
    rw [if_neg]
    intro h'
    exact hi (Fin.ext h')
  · intro hn
    exact absurd (Finset.mem_univ _) hn

/-- The squared coefficients add up to the recursion value q_l: coordinates are distinct, pivots² = preFsq. -/
lemma cfN_sq {m : ℕ} (h1 : 1 ≤ m) :
    ∀ l, (∀ j < l, iF L T j 0 < m) → ∑ i : Fin m, cfN act ε γ s0 c L T l i ^ 2 = preQ act ε γ s0 c l := by
  intro l
  induction l with
  | zero =>
      intro _
      have hpt : ∀ i : Fin m, cfN act ε γ s0 c L T 0 i ^ 2 = if (i : ℕ) = 0 then s0 ^ 2 else 0 := by
        intro i
        simp only [cfN]
        split_ifs
        · exact Real.sq_sqrt (sq_nonneg s0)
        · simp
      simp_rw [hpt]
      rw [sum_idx h1 (fun _ => s0 ^ 2)]
      rfl
  | succ l ih =>
      intro hm
      have hk : iF L T l 0 < m := hm l (Nat.lt_succ_self l)
      have hpt : ∀ i : Fin m, cfN act ε γ s0 c L T (l + 1) i ^ 2
          = cfN act ε γ s0 c L T l i ^ 2
            + if (i : ℕ) = iF L T l 0 then
                2 * cfN act ε γ s0 c L T l i * cfB act ε γ s0 c l + cfB act ε γ s0 c l ^ 2 else 0 := by
        intro i
        simp only [cfN]
        split_ifs
        · ring
        · ring
      simp_rw [hpt]
      have e : ∑ i : Fin m, (if (i : ℕ) = iF L T l 0 then
            2 * cfN act ε γ s0 c L T l i * cfB act ε γ s0 c l + cfB act ε γ s0 c l ^ 2 else 0)
          = 2 * cfN act ε γ s0 c L T l (iF L T l 0) * cfB act ε γ s0 c l + cfB act ε γ s0 c l ^ 2 :=
        sum_idx hk (fun i => 2 * cfN act ε γ s0 c L T l i * cfB act ε γ s0 c l + cfB act ε γ s0 c l ^ 2)
      rw [Finset.sum_add_distrib, ih (fun j hj => hm j (by omega)), e, cfN_at act ε γ s0 c L T le_rfl, preQ_succ,
        cfB_sq]
      ring

end Coef

/-! ### The law of the stream at step 0 under the limit row map -/

section Law

open TensorEngine.Limits (gaussAvg)

variable (act dact dl sc : ℝ → ℝ) (c ηu ηW ηv γ s0 σv ε : ℝ) (L T : ℕ)

/-- Under the limit row map at stage m, the stream x_l^0 is the linear combination Σ_k ξ_k cfN l k of the independent
    standard Gaussian coordinates (each first-use coordinate is its pivot times its own coordinate). -/
lemma x0_rep {l : ℕ} (hl : l ≤ L) {m : ℕ} (h1 : 1 ≤ m) (hm : ∀ j < l, iF L T j 0 < m)
    (hpiv : ∀ j < l, gS act dact dl sc c ηu ηW ηv γ s0 σv L T (iF L T j 0)
      = preFsq act ε γ (preQ act ε γ s0 c j)) (ξ : Fin m → ℝ) :
    x0Row c L T l (zS act dact dl sc c ηu ηW ηv γ s0 σv L T m ξ)
      = ∑ i : Fin m, ξ i * cfN act ε γ s0 c L T l i := by
  induction l with
  | zero =>
      have e0 : eg (zS act dact dl sc c ηu ηW ηv γ s0 σv L T m ξ) 0 = Real.sqrt (s0 ^ 2) * ξ ⟨0, h1⟩ := by
        rw [eg_zS_first act dact dl sc c ηu ηW ηv γ s0 σv L T (k := 0) h1
          (fun s hs => absurd hs (Nat.not_lt_zero s)) ξ, gS_zero]
      have hpt : ∀ i : Fin m, ξ i * cfN act ε γ s0 c L T 0 i
          = if (i : ℕ) = 0 then ξ i * Real.sqrt (s0 ^ 2) else 0 := by
        intro i
        simp only [cfN]
        split_ifs <;> simp
      simp_rw [hpt]
      rw [sum_idx h1 (fun i => ξ i * Real.sqrt (s0 ^ 2))]
      simp only [x0Row, Finset.univ_eq_empty, Finset.sum_empty, mul_zero, add_zero]
      rw [e0]
      ring
  | succ l ih =>
      have hk : iF L T l 0 < m := hm l (Nat.lt_succ_self l)
      have e1 : eg (zS act dact dl sc c ηu ηW ηv γ s0 σv L T m ξ) (iF L T l 0)
          = Real.sqrt (preFsq act ε γ (preQ act ε γ s0 c l)) * ξ ⟨iF L T l 0, hk⟩ := by
        rw [eg_zS_first act dact dl sc c ηu ηW ηv γ s0 σv L T hk (first_use_iF (by omega)) ξ,
          hpiv l (Nat.lt_succ_self l)]
      have hx : ∀ g : Fin m → ℝ, x0Row c L T (l + 1) g = x0Row c L T l g + c * eg g (iF L T l 0) := by
        intro g
        simp only [x0Row, Fin.sum_univ_castSucc, Fin.coe_castSucc, Fin.val_last]
        ring
      rw [hx, ih (by omega) (fun j hj => hm j (by omega)) (fun j hj => hpiv j (by omega)), e1]
      have hpt : ∀ i : Fin m, ξ i * cfN act ε γ s0 c L T (l + 1) i
          = ξ i * cfN act ε γ s0 c L T l i
            + if (i : ℕ) = iF L T l 0 then ξ i * cfB act ε γ s0 c l else 0 := by
        intro i
        simp only [cfN]
        split_ifs <;> ring
      simp_rw [hpt]
      rw [Finset.sum_add_distrib, sum_idx hk (fun i => ξ i * cfB act ε γ s0 c l)]
      simp only [cfB]
      ring

/-- **The law of the stream at step 0.** Under the limit row map at stage m, with the pivots of the first l blocks known,
    a·x_l^0 is N(0, a² q_l): ∫ f(a x0Row l (G-vars of ξ)) dN(0, I_m) = E f(Z), Z ~ N(0, a² q_l), for every measurable f. -/
theorem x0_law {l : ℕ} (hl : l ≤ L) {m : ℕ} (h1 : 1 ≤ m) (hm : ∀ j < l, iF L T j 0 < m)
    (hpiv : ∀ j < l, gS act dact dl sc c ηu ηW ηv γ s0 σv L T (iF L T j 0)
      = preFsq act ε γ (preQ act ε γ s0 c j)) {f : ℝ → ℝ} (hf : Measurable f) (a : ℝ) :
    ∫ ξ, f (a * x0Row c L T l (zS act dact dl sc c ηu ηW ηv γ s0 σv L T m ξ)) ∂(stdPi m)
      = gaussAvg f (a ^ 2 * preQ act ε γ s0 c l).toNNReal := by
  have hS : ∀ ξ : Fin m → ℝ, a * x0Row c L T l (zS act dact dl sc c ηu ηW ηv γ s0 σv L T m ξ)
      = ∑ i : Fin m, ξ i * (a * cfN act ε γ s0 c L T l i) := by
    intro ξ
    rw [x0_rep act dact dl sc c ηu ηW ηv γ s0 σv ε L T hl h1 hm hpiv ξ, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  simp_rw [hS]
  have hmeas : Measurable (fun w : Fin m → ℝ => ∑ i, w i * (a * cfN act ε γ s0 c L T l i)) := by fun_prop
  have h := Stab.map_sum_gaussian (ι := Fin m) (fun i => a * cfN act ε γ s0 c L T l i)
  have hmap : (stdPi m).map (fun w : Fin m → ℝ => ∑ i, w i * (a * cfN act ε γ s0 c L T l i))
      = gaussianReal 0 (∑ i : Fin m, (a * cfN act ε γ s0 c L T l i) ^ 2).toNNReal := h
  have hsq : ∑ i : Fin m, (a * cfN act ε γ s0 c L T l i) ^ 2 = a ^ 2 * preQ act ε γ s0 c l := by
    simp_rw [mul_pow]
    rw [← Finset.mul_sum, cfN_sq act ε γ s0 c L T h1 l (fun j hj => hm j hj)]
  rw [← integral_map hmeas.aemeasurable hf.aestronglyMeasurable, hmap, hsq]
  rfl

end Law
/-! ### The pivots and the norm moment by induction over the depth -/

section Induction

open TensorEngine.Limits (gaussAvg)

variable (act dact dl sc : ℝ → ℝ) (c ηu ηW ηv γ s0 σv ε : ℝ) (L T : ℕ)

lemma cont_of_lip {g : ℝ → ℝ} (hg : GenX.Lip g) : Continuous g := by
  obtain ⟨L, hL0, hL⟩ := hg
  refine Metric.continuous_iff.2 fun x ε hε => ⟨ε / (L + 1), by positivity, fun y hy => ?_⟩
  rw [Real.dist_eq] at hy ⊢
  calc |g y - g x| ≤ L * |y - x| := hL y x
    _ ≤ L * (ε / (L + 1)) := mul_le_mul_of_nonneg_left hy.le hL0
    _ < ε := by
        rw [mul_div_assoc', div_lt_iff₀ (by positivity)]
        nlinarith

/-- The limit of the norm moment M(l, 0) = ms(x_l^0), l < L, given the pivots of the first l blocks: the second moment
    of N(0, q_l). -/
lemma momStar_iM_aux {l : ℕ} (hl : l < L)
    (hpiv : ∀ j < l, gS act dact dl sc c ηu ηW ηv γ s0 σv L T (iF L T j 0)
      = preFsq act ε γ (preQ act ε γ s0 c j)) :
    GenX.momStar (rMat L T) (rTr L T) (rSig s0 σv) (rPhi act dact dl sc c ηu ηW ηv γ L T)
      (rPsi act dact dl sc c ηu ηW ηv γ L T) (tK L T) (iM L T l 0) = preQ act ε γ s0 c l := by
  have h1 : 1 ≤ iM L T l 0 := by
    unfold iM
    omega
  have hm : ∀ j < l, iF L T j 0 < iM L T l 0 := by
    intro j hj
    rw [iM_eq_iS]
    exact lt_of_lt_of_le (iF_lt_iS 0 (show j < L by omega)) (iS_mono hj 0)
  have hint : ∀ ξ : Fin (iM L T l 0) → ℝ,
      rPsi act dact dl sc c ηu ηW ηv γ L T (iM L T l 0)
        (fun b : Fin (iM L T l 0) => GenX.pg (thS act dact dl sc c ηu ηW ηv γ s0 σv L T (iM L T l 0)) 4 b b)
        (zS act dact dl sc c ηu ηW ηv γ s0 σv L T (iM L T l 0) ξ)
      = (fun x : ℝ => x ^ 2) (1 * x0Row c L T l (zS act dact dl sc c ηu ηW ηv γ s0 σv L T (iM L T l 0) ξ)) := by
    intro ξ
    simp only [rPsi, dec_iM 0 hl]
    rw [val_x0_row _ _ hl.le]
    simp [sq]
  unfold GenX.momStar
  refine (integral_congr_ae (Filter.Eventually.of_forall hint)).trans ?_
  rw [x0_law act dact dl sc c ηu ηW ηv γ s0 σv ε L T hl.le h1 hm hpiv (f := fun x : ℝ => x ^ 2)
    (measurable_id.pow_const 2) 1, Limits.gaussAvg_sq]
  simp only [one_pow, one_mul]
  exact Real.coe_toNNReal _ (preQ_nonneg act ε γ s0 c l)

/-- The limit Gram entry of the first forward use of block l (step 0) is preFsq q_l, given the pivots of the earlier
    blocks: the input is act(γ sc(q_l) X), X ~ N(0, q_l), and sc(q)² q = q/(q + ε) by `ScaleLim`. -/
lemma gS_iF (ha : GenX.Lip act) (hsc : ScaleLim sc act ε γ s0 c L) (hε : 0 ≤ ε) {l : ℕ} (hl : l < L)
    (hpiv : ∀ j < l, gS act dact dl sc c ηu ηW ηv γ s0 σv L T (iF L T j 0)
      = preFsq act ε γ (preQ act ε γ s0 c j)) :
    gS act dact dl sc c ηu ηW ηv γ s0 σv L T (iF L T l 0) = preFsq act ε γ (preQ act ε γ s0 c l) := by
  have hq := momStar_iM_aux act dact dl sc c ηu ηW ηv γ s0 σv ε L T hl hpiv
  have hlt : iM L T l 0 < iF L T l 0 := iM_lt_iF 0
  have hpg : GenX.pg (thS act dact dl sc c ηu ηW ηv γ s0 σv L T (iF L T l 0)) 4 (iM L T l 0) (iM L T l 0)
      = preQ act ε γ s0 c l :=
    (GenX.momStar_eq (rMat L T) (rTr L T) (rSig s0 σv) (rPhi act dact dl sc c ηu ηW ηv γ L T)
      (rPsi act dact dl sc c ηu ηW ηv γ L T) hlt).trans hq
  have h1 : 1 ≤ iF L T l 0 := by
    have := two_le_iF_zero (L := L) (T := T) l
    omega
  have hm : ∀ j < l, iF L T j 0 < iF L T l 0 := fun j hj => iF_lt_iF hj
  have hc : Continuous act := cont_of_lip ha
  have hint : ∀ ξ : Fin (iF L T l 0) → ℝ,
      GenX.inpM (rSig s0 σv) (rPhi act dact dl sc c ηu ηW ηv γ L T)
          (thS act dact dl sc c ηu ηW ηv γ s0 σv L T (iF L T l 0)) (iF L T l 0) (iF L T l 0)
          (zS act dact dl sc c ηu ηW ηv γ s0 σv L T (iF L T l 0) ξ)
        * GenX.inpM (rSig s0 σv) (rPhi act dact dl sc c ηu ηW ηv γ L T)
          (thS act dact dl sc c ηu ηW ηv γ s0 σv L T (iF L T l 0)) (iF L T l 0) (iF L T l 0)
          (zS act dact dl sc c ηu ηW ηv γ s0 σv L T (iF L T l 0) ξ)
      = (fun x : ℝ => act x * act x)
          ((γ * sc (preQ act ε γ s0 c l))
            * x0Row c L T l (zS act dact dl sc c ηu ηW ηv γ s0 σv L T (iF L T l 0) ξ)) := by
    intro ξ
    rw [inpM_iF act dact dl sc c ηu ηW ηv γ s0 σv L T hl, hpg]
  unfold gS GenX.gramG
  refine (integral_congr_ae (Filter.Eventually.of_forall hint)).trans ?_
  rw [x0_law act dact dl sc c ηu ηW ηv γ s0 σv ε L T hl.le h1 hm hpiv (f := fun x : ℝ => act x * act x)
    (hc.mul hc).measurable (γ * sc (preQ act ε γ s0 c l))]
  have hq0 : 0 ≤ preQ act ε γ s0 c l := preQ_nonneg act ε γ s0 c l
  have hv : (γ * sc (preQ act ε γ s0 c l)) ^ 2 * preQ act ε γ s0 c l
      = γ ^ 2 * (preQ act ε γ s0 c l / (preQ act ε γ s0 c l + ε)) := by
    rw [hsc l hl.le, mul_pow, div_pow, one_pow, Real.sq_sqrt (by linarith)]
    ring
  rw [hv]
  unfold preFsq TensorEngine.Programs.ResNet.Fsq
  simp only [sq]

/-- The pivots of the first l blocks (l ≤ L), by induction: the Gram entry of block j's first use is preFsq q_j. -/
theorem gS_piv (ha : GenX.Lip act) (hsc : ScaleLim sc act ε γ s0 c L) (hε : 0 ≤ ε) :
    ∀ l ≤ L, ∀ j < l, gS act dact dl sc c ηu ηW ηv γ s0 σv L T (iF L T j 0)
      = preFsq act ε γ (preQ act ε γ s0 c j) := by
  intro l
  induction l with
  | zero =>
      intro _ j hj
      exact absurd hj (Nat.not_lt_zero j)
  | succ l ih =>
      intro hl j hj
      by_cases hjl : j < l
      · exact ih (by omega) j hjl
      · have hj' : j = l := by omega
        subst hj'
        exact gS_iF act dact dl sc c ηu ηW ηv γ s0 σv ε L T ha hsc hε (by omega) (ih (by omega))

end Induction

/-! ### The identification at initialisation -/

section Main

open TensorEngine.Limits (gaussAvg)

variable (act dact dl sc : ℝ → ℝ) (c ηu ηW ηv γ s0 σv ε : ℝ) (L T : ℕ)

/-- **(E1) The limit of the norm moment M(l, 0) is the recursion's q_l.** For every depth L, horizon T, every Lipschitz
    activation and l < L (for l = L the instruction `iM L T L 0` is the output moment, not a norm moment):
    m*(iM l 0) = preQ l, under the scale hypothesis `ScaleLim` (sc(q_l) = 1/sqrt(q_l + ε)). -/
theorem momStar_iM_preQ (ha : GenX.Lip act) (hsc : ScaleLim sc act ε γ s0 c L) (hε : 0 ≤ ε) {l : ℕ} (hl : l < L) :
    GenX.momStar (rMat L T) (rTr L T) (rSig s0 σv) (rPhi act dact dl sc c ηu ηW ηv γ L T)
      (rPsi act dact dl sc c ηu ηW ηv γ L T) (tK L T) (iM L T l 0) = preQ act ε γ s0 c l :=
  momStar_iM_aux act dact dl sc c ηu ηW ηv γ s0 σv ε L T hl
    (gS_piv act dact dl sc c ηu ηW ηv γ s0 σv ε L T ha hsc hε l hl.le)

/-- **(E2) The law of the stream at step 0 in the limit.** For every l ≤ L and every measurable f (in particular every
    pseudo-Lipschitz f, and f = (·)²): the stream x_l^0 = x0Row l (G-vars of the limit row map at stage `tK L T`) has
    ∫ f(x_l^0(ξ)) dN(0, I_(tK)) = E f(Z), Z ~ N(0, preQ l). -/
theorem x0Row_law (ha : GenX.Lip act) (hsc : ScaleLim sc act ε γ s0 c L) (hε : 0 ≤ ε) {l : ℕ} (hl : l ≤ L)
    {f : ℝ → ℝ} (hf : Measurable f) :
    ∫ ξ, f (x0Row c L T l (GenX.zG (rMat L T) (rTr L T) (rSig s0 σv) (rPhi act dact dl sc c ηu ηW ηv γ L T) (tK L T)
        (GenX.thetaStarG (rMat L T) (rTr L T) (rSig s0 σv) (rPhi act dact dl sc c ηu ηW ηv γ L T)
          (rPsi act dact dl sc c ηu ηW ηv γ L T) (tK L T) (tK L T)) ξ)) ∂(stdPi (tK L T))
      = TensorEngine.Limits.gaussAvg f (preQ act ε γ s0 c l).toNNReal := by
  have h1 : 1 ≤ tK L T := by
    unfold tK
    omega
  have hm : ∀ j < l, iF L T j 0 < tK L T := by
    intro j hj
    have h := iF_lt_step (L := L) (T := T) (show j < L by omega) 0
    have h2 : bz L T * (0 + 1) ≤ bz L T * (T + 1) := Nat.mul_le_mul_left _ (by omega)
    unfold tK
    omega
  have h := x0_law act dact dl sc c ηu ηW ηv γ s0 σv ε L T hl h1 hm
    (fun j hj => gS_piv act dact dl sc c ηu ηW ηv γ s0 σv ε L T ha hsc hε l hl j hj) hf 1
  simpa using h

end Main

end TensorEngine.Programs.PreNorm
