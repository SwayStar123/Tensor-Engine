import TensorEngine.Proofs.RatesGeneral.Defs
import TensorEngine.Proofs.Programs.General.X.MCalc
import TensorEngine.Proofs.Programs.General.X.MlpTExec

open MeasureTheory Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.RatesGen

open Programs.GenX
open Programs (cls oppClass cholRec eg sg stdPi)

abbrev Mt : ℕ → Fin (tK 1 + 1) := tMat 1
abbrev Tt : ℕ → Bool := tTr 1

/-! ### Class tables of the T = 1 program -/

lemma same_cls : ∀ t k : Fin 12, t < k → (cls Mt Tt t = cls Mt Tt k ↔ (t.val = 3 ∧ k.val = 8)) := by
  decide

lemma opp_cls : ∀ t k : Fin 12, (cls Mt Tt t = oppClass Mt Tt k ↔
    ((t.val = 3 ∨ t.val = 8) ∧ k.val = 6) ∨ (t.val = 6 ∧ (k.val = 3 ∨ k.val = 8))) := by
  decide

lemma used_later : ∀ k : Fin 12, Programs.usedLater Mt (tK 1) k ↔ (k.val = 3 ∨ k.val = 6) := by
  decide

lemma same_cls' {t k : ℕ} (ht : t < k) (hk : k < 12) : cls Mt Tt t = cls Mt Tt k ↔ (t = 3 ∧ k = 8) := by
  simpa using same_cls ⟨t, by omega⟩ ⟨k, hk⟩ ht

lemma opp_cls' {t k : ℕ} (ht : t < 12) (hk : k < 12) :
    cls Mt Tt t = oppClass Mt Tt k ↔ (((t = 3 ∨ t = 8) ∧ k = 6) ∨ (t = 6 ∧ (k = 3 ∨ k = 8))) := by
  simpa using opp_cls ⟨t, ht⟩ ⟨k, hk⟩

lemma used_later' {k : ℕ} (hk : k < 12) : Programs.usedLater Mt (tK 1) k ↔ (k = 3 ∨ k = 6) := by
  simpa using used_later ⟨k, hk⟩

/-! ### Sums over the members of a class -/

lemma sum_single {k : ℕ} (C : Fin k → Prop) [DecidablePred C] (j : Fin k) (hC : ∀ t, C t ↔ t = j)
    (f : Fin k → ℝ) : ∑ t : Fin k, (if C t then f t else 0) = f j := by
  simp [hC]

lemma sum_none {k : ℕ} (C : Fin k → Prop) [DecidablePred C] (hC : ∀ t, ¬ C t) (f : Fin k → ℝ) :
    ∑ t : Fin k, (if C t then f t else 0) = 0 := by
  simp [hC]

/-- The earlier members of the class of use k: only use 3 for use 8. -/
lemma sum_same {k : ℕ} (hk : k < 12) (f : Fin k → ℝ) :
    ∑ t : Fin k, (if cls Mt Tt t = cls Mt Tt k then f t else 0) = if h : k = 8 then f ⟨3, by omega⟩ else 0 := by
  by_cases h8 : k = 8
  · subst h8
    rw [dif_pos rfl]
    exact sum_single _ ⟨3, by norm_num⟩ (fun t => by rw [same_cls' t.isLt hk]; simp [Fin.ext_iff]) f
  · rw [dif_neg h8]
    exact sum_none _ (fun t h => h8 ((same_cls' t.isLt hk).1 h).2) f

/-- The earlier members of the class opposite to use k: use 3 for use 6, use 6 for use 8. -/
lemma sum_opp {k : ℕ} (hk : k < 12) (f : Fin k → ℝ) :
    ∑ t : Fin k, (if cls Mt Tt t = oppClass Mt Tt k then f t else 0)
      = if h : k = 6 then f ⟨3, by omega⟩ else if h' : k = 8 then f ⟨6, by omega⟩ else 0 := by
  by_cases h6 : k = 6
  · subst h6
    rw [dif_pos rfl]
    refine sum_single _ ⟨3, by norm_num⟩ (fun t => ?_) f
    have := t.isLt
    rw [opp_cls' (by omega) hk]
    simp [Fin.ext_iff]
    omega
  · by_cases h8 : k = 8
    · subst h8
      rw [dif_neg h6, dif_pos rfl]
      refine sum_single _ ⟨6, by norm_num⟩ (fun t => ?_) f
      have := t.isLt
      rw [opp_cls' (by omega) hk]
      simp [Fin.ext_iff]
    · rw [dif_neg h6, dif_neg h8]
      refine sum_none _ (fun t h => ?_) f
      have := t.isLt
      rw [opp_cls' (by omega) hk] at h
      omega

/-! ### Gaussian integrals of products of coordinates -/

lemma integrable_eg_mul {u i p : ℕ} (hi : i < u) (hp : p < u) :
    Integrable (fun ξ : Fin u → ℝ => eg ξ i * eg ξ p) (stdPi u) := by
  simp only [eg, dif_pos hi, dif_pos hp]
  rw [← Programs.stdG_fin]
  exact (Programs.memLp_coord (⟨i, hi⟩ : Fin u)).integrable_mul (Programs.memLp_coord (⟨p, hp⟩ : Fin u))

lemma integral_eg_mul {u i p : ℕ} (hi : i < u) (hp : p < u) :
    ∫ ξ : Fin u → ℝ, eg ξ i * eg ξ p ∂(stdPi u) = if i = p then 1 else 0 := by
  simp only [eg, dif_pos hi, dif_pos hp]
  rw [Programs.integral_coord_mul]
  simp [Fin.ext_iff]

/-- E[(Σ_s A_s ξ_(I s)) (Σ_t B_t ξ_(P t))] = Σ_(s,t) A_s B_t [I s = P t]. -/
lemma int_lin {u : ℕ} {ι κ : Type*} [Fintype ι] [Fintype κ] (A : ι → ℝ) (I : ι → ℕ) (B : κ → ℝ) (P : κ → ℕ)
    (hI : ∀ s, I s < u) (hP : ∀ t, P t < u) :
    ∫ ξ : Fin u → ℝ, (∑ s, A s * eg ξ (I s)) * (∑ t, B t * eg ξ (P t)) ∂(stdPi u)
      = ∑ s, ∑ t, A s * B t * (if I s = P t then 1 else 0) := by
  have hexp : ∀ ξ : Fin u → ℝ, (∑ s, A s * eg ξ (I s)) * (∑ t, B t * eg ξ (P t))
      = ∑ s, ∑ t, (A s * B t) * (eg ξ (I s) * eg ξ (P t)) := by
    intro ξ
    rw [Finset.sum_mul_sum]
    exact sum_congr rfl fun s _ => sum_congr rfl fun t _ => by ring
  simp_rw [hexp]
  rw [integral_finsetSum _ fun s _ => integrable_finset_sum _ fun t _ => (integrable_eg_mul (hI s) (hP t)).const_mul _]
  refine sum_congr rfl fun s _ => ?_
  rw [integral_finsetSum _ fun t _ => (integrable_eg_mul (hI s) (hP t)).const_mul _]
  refine sum_congr rfl fun t _ => ?_
  rw [integral_const_mul, integral_eg_mul (hI s) (hP t)]

/-- Three-term linear forms. -/
lemma int_lin3 {u : ℕ} (a b c d e f : ℝ) {i j l p q r : ℕ} (hi : i < u) (hj : j < u) (hl : l < u) (hp : p < u)
    (hq : q < u) (hr : r < u) (F G : (Fin u → ℝ) → ℝ)
    (hF : ∀ ξ, F ξ = a * eg ξ i + b * eg ξ j + c * eg ξ l)
    (hG : ∀ ξ, G ξ = d * eg ξ p + e * eg ξ q + f * eg ξ r) :
    ∫ ξ, F ξ * G ξ ∂(stdPi u)
      = a * d * (if i = p then 1 else 0) + a * e * (if i = q then 1 else 0) + a * f * (if i = r then 1 else 0)
        + (b * d * (if j = p then 1 else 0) + b * e * (if j = q then 1 else 0) + b * f * (if j = r then 1 else 0))
        + (c * d * (if l = p then 1 else 0) + c * e * (if l = q then 1 else 0) + c * f * (if l = r then 1 else 0)) := by
  have h := int_lin (u := u) ![a, b, c] ![i, j, l] ![d, e, f] ![p, q, r]
    (fun s => by fin_cases s <;> simpa) (fun s => by fin_cases s <;> simpa)
  have e1 : ∀ ξ : Fin u → ℝ, (∑ s, ![a, b, c] s * eg ξ (![i, j, l] s)) = a * eg ξ i + b * eg ξ j + c * eg ξ l := by
    intro ξ
    simp [Fin.sum_univ_three]
  have e2 : ∀ ξ : Fin u → ℝ, (∑ s, ![d, e, f] s * eg ξ (![p, q, r] s)) = d * eg ξ p + e * eg ξ q + f * eg ξ r := by
    intro ξ
    simp [Fin.sum_univ_three]
  simp only [e1, e2] at h
  have hFG : (fun ξ => F ξ * G ξ) = fun ξ => (a * eg ξ i + b * eg ξ j + c * eg ξ l) * (d * eg ξ p + e * eg ξ q + f * eg ξ r) := by
    funext ξ
    rw [hF, hG]
  rw [hFG, h]
  simp [Fin.sum_univ_three]
  abel

/-! ### The program at T = 1, act = id, dact = 1, dl f = f − y -/

def lAct : ℝ → ℝ := fun x => x

def lDact : ℝ → ℝ := fun _ => 1

def lDl (y : ℝ) : ℝ → ℝ := fun f => f - y

abbrev Ph (y η : ℝ) := tPhi lAct lDact (lDl y) η 1

abbrev Ps (y η : ℝ) := tPsi lAct lDact (lDl y) η 1

abbrev Th (y η : ℝ) (m : ℕ) : ParG m := thetaStarG Mt Tt (fun _ => 1) (Ph y η) (Ps y η) (tK 1) m

section Inputs

variable (y η : ℝ)

lemma tPhi_3 (m u : Fin 3 → ℝ) : Ph y η 3 m u = eg u 0 :=
  (tPhi_fIdx lAct lDact (lDl y) η 1 0 m u).trans (by rw [h1F_zero]; rfl)

lemma tPhi_6 (m u : Fin 6 → ℝ) : Ph y η 6 m u = (eg m 4 - y) * eg u 1 :=
  (tPhi_bIdx lAct lDact (lDl y) η 1 (by norm_num : 0 < 1) m u).trans
    (by simp [d2F, vF, lDl, lDact, outIdx, bsz]; rfl)

lemma tPhi_8 (m u : Fin 8 → ℝ) : Ph y η 8 m u = eg u 0 - η * eg u 6 :=
  (tPhi_fIdx lAct lDact (lDl y) η 1 1 m u).trans
    (by simp [h1F_succ, h1F_zero, lAct, lDact, bIdx, bsz]; rfl)

lemma tPhi_other {k : ℕ} (hk : k < 12) (h3 : k ≠ 3) (h6 : k ≠ 6) (h8 : k ≠ 8) (m u : Fin k → ℝ) :
    Ph y η k m u = 1 := by
  interval_cases k <;> simp_all [tPhi, posOf, stepOf, bsz]

lemma vF_zero (u m : ℕ → ℝ) : vF lAct lDact (lDl y) η 1 u m 0 = u 1 := by simp [vF]

lemma h2F_zero (u m : ℕ → ℝ) : h2F lAct lDact (lDl y) η 1 u m 0 = u 3 := by
  rw [h2F_eq]
  simp [fIdx, bsz]

lemma d2F_zero (u m : ℕ → ℝ) : d2F lAct lDact (lDl y) η 1 u m 0 = (m 4 - y) * u 1 := by
  simp [d2F, vF_zero, lDl, lDact, outIdx, bsz]

lemma vF_one (u m : ℕ → ℝ) :
    vF lAct lDact (lDl y) η 1 u m 1 = u 1 - η * ((m 4 - y) * u 3) := by
  simp [vF, h2F_zero, lDl, lAct, outIdx, bsz]

lemma h2F_one (u m : ℕ → ℝ) :
    h2F lAct lDact (lDl y) η 1 u m 1 = u 8 - η * (m 7 * ((m 4 - y) * u 1)) := by
  rw [h2F_eq]
  simp [d2F_zero, fIdx, pIdx, bsz]

lemma d2F_one (u m : ℕ → ℝ) :
    d2F lAct lDact (lDl y) η 1 u m 1 = (m 9 - y) * (u 1 - η * ((m 4 - y) * u 3)) := by
  simp [d2F, vF_one, lDl, lDact, outIdx, bsz]

lemma tPsi_4 (m u : Fin 4 → ℝ) : Ps y η 4 m u = eg u 1 * eg u 3 := by
  simp [tPsi, posOf, stepOf, bsz, vF_zero, h2F_zero, lAct]

lemma tPsi_7 (m u : Fin 7 → ℝ) : Ps y η 7 m u = eg u 0 * (eg u 0 - η * eg u 6) := by
  simp [tPsi, posOf, stepOf, bsz, h1F_succ, h1F_zero, lAct, lDact, bIdx]

lemma tPsi_9 (m u : Fin 9 → ℝ) : Ps y η 9 m u
    = (eg u 1 - η * ((eg m 4 - y) * eg u 3)) * (eg u 8 - η * (eg m 7 * ((eg m 4 - y) * eg u 1))) := by
  simp [tPsi, posOf, stepOf, bsz, vF_one, h2F_one, lAct]

lemma tPsi_10 (m u : Fin 10 → ℝ) : Ps y η 10 m u
    = ((eg m 4 - y) * eg u 1) * ((eg m 9 - y) * (eg u 1 - η * ((eg m 4 - y) * eg u 3))) := by
  simp [tPsi, posOf, stepOf, bsz, d2F_zero, d2F_one]

lemma tPsi_zero {k : ℕ} (hk : k < 12) (h4 : k ≠ 4) (h7 : k ≠ 7) (h9 : k ≠ 9) (h10 : k ≠ 10)
    (m u : Fin k → ℝ) : Ps y η k m u = 0 := by
  interval_cases k <;> simp_all [tPsi, posOf, stepOf, bsz]

end Inputs

/-! ### The limit parameters and the row map in closed form -/

section Tab

variable (y η : ℝ)

def pivV (s : ℕ) : ℝ := if s = 6 then |y| else if s = 8 then |η * y| else 1

def lamV (s : ℕ) : ℝ := if s = 3 then 1 else if s = 6 then |y|⁻¹ else 0

def momV (s : ℕ) : ℝ :=
  if s = 7 then 1 else if s = 9 then 3 * η * y else if s = 10 then y ^ 2 * (1 - 3 * η) else 0

def lL (s t : ℕ) : ℝ := if t = s then pivV y η s else if s = 8 ∧ t = 3 then 1 else 0

def lC (s t : ℕ) : ℝ := if s = 8 ∧ t = 6 then -(η * |y|) else 0

def lD (s t : ℕ) : ℝ := if t = s then lamV y s else 0

def lM (s t : ℕ) : ℝ := if t = s then momV y η s else 0

/-- The limit parameters of the rows below u are the closed forms. -/
structure Good (u : ℕ) (θ : ParG u) : Prop where
  L : ∀ s t, s < u → t < u → pg θ 0 s t = lL y η s t
  h : ∀ s t, s < u → t < u → pg θ 1 s t = 0
  c : ∀ s t, s < u → t < u → pg θ 2 s t = lC y η s t
  lam : ∀ s t, s < u → t < u → pg θ 3 s t = lD y s t
  mom : ∀ s t, s < u → t < u → pg θ 4 s t = lM y η s t

/-- The G-var of use k in the Gaussian coordinates (read by index). -/
def Zv (k : ℕ) (e : ℕ → ℝ) : ℝ :=
  if k = 6 then |y| * e 6 else if k = 8 then e 3 + |η * y| * e 8 + η * y * e 1 else e k

/-- The direction of use k. -/
def Dv (k : ℕ) (e : ℕ → ℝ) : ℝ := if k = 3 then e 0 else if k = 6 then |y|⁻¹ * (-(y * e 1)) else 0

/-- The input of use a. -/
def Xv (a : ℕ) (e : ℕ → ℝ) : ℝ :=
  if a = 3 then e 0 else if a = 6 then -(y * e 1) else if a = 8 then e 0 - η * (|y| * e 6) else 1

end Tab

section Row

variable {y η : ℝ} {u : ℕ} {θ : ParG u}

lemma aRow_val (G : Good y η u θ) {k s : ℕ} (hs : s < u) (S : Fin k → Fin 2 → ℝ) (e : ℕ → ℝ) :
    aRow Mt Tt θ S e s = e s := by
  unfold aRow
  rw [Finset.sum_eq_zero, sub_zero]
  intro t _
  have : pg θ 1 s t = 0 := G.h s t hs (t.isLt.trans_le (by omega))
  simp [this]

lemma first_use : ∀ k s : Fin 12, k.val ≠ 6 → k.val ≠ 8 → s < k → Mt s ≠ Mt k := by decide

lemma z_first (G : Good y η u θ) {k : ℕ} (hk : k < u) (hk12 : k < 12) (h6 : k ≠ 6) (h8 : k ≠ 8)
    (ξ : Fin u → ℝ) : zG Mt Tt (fun _ => 1) (Ph y η) u θ ξ ⟨k, hk⟩ = eg ξ k := by
  rw [zG_first_use Mt Tt (fun _ => 1) (Ph y η) (k := k)
    (fun s hs => first_use ⟨k, hk12⟩ ⟨s, by omega⟩ h6 h8 hs) u hk θ ξ, G.L k k hk hk]
  simp [lL, pivV, h6, h8, eg, hk]

lemma z_six (G : Good y η u θ) (hk : 6 < u) (ξ : Fin u → ℝ) :
    zG Mt Tt (fun _ => 1) (Ph y η) u θ ξ ⟨6, hk⟩ = |y| * eg ξ 6 := by
  rw [zG_rec Mt Tt (fun _ => 1) (Ph y η) hk θ ξ, sum_same (by norm_num), sum_opp (by norm_num), aRow_val G hk]
  simp [G.L 6 6 hk hk, G.c 6 3 hk (by omega), lL, pivV, lC]

lemma eg_zlow (G : Good y η u θ) {j : ℕ} (hj : j < u) (hj12 : j < 12) (hj8 : j ≠ 8) (ξ : Fin u → ℝ) :
    eg (zG Mt Tt (fun _ => 1) (Ph y η) u θ ξ) j = Zv y η j (eg ξ) := by
  rw [Programs.GenX.eg_fin _ hj]
  by_cases h6 : j = 6
  · subst h6
    rw [z_six G hj]
    simp [Zv]
  · rw [z_first G hj hj12 h6 hj8]
    simp [Zv, h6, hj8]

lemma eg_mom' (θ : ParG u) {a b : ℕ} (hb : b < a) : eg (fun c : Fin a => pg θ 4 c c) b = pg θ 4 b b :=
  eg_mom (fun b => pg θ 4 b b) hb

/-- The limit inputs in the Gaussian coordinates. -/
lemma inp_val (G : Good y η u θ) {a : ℕ} (ha : a ≤ u) (ha12 : a < 12) (ξ : Fin u → ℝ) :
    inpM (fun _ => 1) (Ph y η) θ u a (zG Mt Tt (fun _ => 1) (Ph y η) u θ ξ) = Xv y η a (eg ξ) := by
  unfold inpM
  rw [dif_pos ha, one_mul]
  by_cases h3 : a = 3
  · subst h3
    rw [tPhi_3, eg_castLE ha (zG Mt Tt (fun _ => 1) (Ph y η) u θ ξ) (by norm_num),
      eg_zlow G (by omega) (by norm_num) (by norm_num)]
    simp [Zv, Xv]
  by_cases h6 : a = 6
  · subst h6
    rw [tPhi_6, eg_castLE ha (zG Mt Tt (fun _ => 1) (Ph y η) u θ ξ) (by norm_num : 1 < 6),
      eg_zlow G (by omega) (by norm_num) (by norm_num), eg_mom' θ (by norm_num : 4 < 6),
      G.mom 4 4 (by omega) (by omega)]
    simp [Zv, Xv, lM, momV]
  by_cases h8 : a = 8
  · subst h8
    rw [tPhi_8, eg_castLE ha (zG Mt Tt (fun _ => 1) (Ph y η) u θ ξ) (by norm_num : 0 < 8),
      eg_castLE ha (zG Mt Tt (fun _ => 1) (Ph y η) u θ ξ) (by norm_num : 6 < 8),
      eg_zlow G (by omega) (by norm_num) (by norm_num), eg_zlow G (by omega) (by norm_num) (by norm_num)]
    simp [Zv, Xv]
  · rw [tPhi_other y η ha12 h3 h6 h8]
    simp [Xv, h3, h6, h8]

/-- The limit directions in the Gaussian coordinates. -/
lemma dir_val (G : Good y η u θ) {k : ℕ} (hk : k < u) (hk12 : k < 12) (ξ : Fin u → ℝ) :
    sg (stG Mt Tt (fun _ => 1) (Ph y η) u θ ξ) 1 k = Dv y k (eg ξ) := by
  rw [sg_dir_rec Mt Tt (fun _ => 1) (Ph y η) hk θ ξ, inp_val G hk.le hk12, sum_same hk12, G.lam k k hk hk]
  by_cases h3 : k = 3
  · subst h3
    simp [lD, lamV, Xv, Dv]
  by_cases h6 : k = 6
  · subst h6
    simp [lD, lamV, Xv, Dv]
  · simp [lD, lamV, Dv, h3, h6]

/-- The G-var of the second forward use. -/
lemma z_eight (hy : y ≠ 0) (G : Good y η u θ) (hk : 8 < u) (ξ : Fin u → ℝ) :
    zG Mt Tt (fun _ => 1) (Ph y η) u θ ξ ⟨8, hk⟩ = eg ξ 3 + |η * y| * eg ξ 8 + η * y * eg ξ 1 := by
  have hg : gamRow Mt Tt θ (stG Mt Tt (fun _ => 1) (Ph y η) u θ ξ) (eg ξ) 3 = eg ξ 3 := by
    unfold gamRow
    rw [sum_opp (by norm_num), aRow_val G (by omega)]
    simp [G.lam 3 3 (by omega) (by omega), G.L 3 3 (by omega) (by omega), lD, lamV, lL, pivV]
  rw [zG_rec Mt Tt (fun _ => 1) (Ph y η) hk θ ξ, sum_same (by norm_num), sum_opp (by norm_num),
    aRow_val G hk]
  simp only [hg, dir_val G (by omega : 6 < u) (by norm_num : 6 < 12) ξ]
  simp [G.L 8 3 hk (by omega), G.L 8 8 hk hk, G.c 8 6 hk (by omega), lL, pivV, lC, Dv]
  field_simp

lemma z_val (hy : y ≠ 0) (G : Good y η u θ) {k : ℕ} (hk : k < u) (hk12 : k < 12) (ξ : Fin u → ℝ) :
    eg (zG Mt Tt (fun _ => 1) (Ph y η) u θ ξ) k = Zv y η k (eg ξ) := by
  by_cases h8 : k = 8
  · subst h8
    rw [Programs.GenX.eg_fin _ hk, z_eight hy G hk]
    simp [Zv]
  · exact eg_zlow G hk hk12 h8 ξ

/-! ### The Gram matrix and the pivots -/

lemma gram_val (G : Good y η u θ) {a b : ℕ} (ha : a ≤ u) (hb : b ≤ u) (ha12 : a < 12) (hb12 : b < 12) :
    gramG Mt Tt (fun _ => 1) (Ph y η) u θ a b
      = ∫ ξ : Fin u → ℝ, Xv y η a (eg ξ) * Xv y η b (eg ξ) ∂(stdPi u) := by
  unfold gramG
  simp only [inp_val G ha ha12, inp_val G hb hb12]

lemma gram_one (G : Good y η u θ) {a : ℕ} (ha : a ≤ u) (ha12 : a < 12) (h3 : a ≠ 3) (h6 : a ≠ 6)
    (h8 : a ≠ 8) : gramG Mt Tt (fun _ => 1) (Ph y η) u θ a a = 1 := by
  rw [gram_val G ha ha ha12 ha12]
  simp [Xv, h3, h6, h8]

lemma gram_33 (G : Good y η u θ) (h : 3 ≤ u) : gramG Mt Tt (fun _ => 1) (Ph y η) u θ 3 3 = 1 := by
  rw [gram_val G h h (by norm_num) (by norm_num)]
  simp only [Xv, if_true]
  rw [integral_eg_mul (by omega) (by omega)]
  simp

lemma gram_66 (G : Good y η u θ) (h : 6 ≤ u) : gramG Mt Tt (fun _ => 1) (Ph y η) u θ 6 6 = y ^ 2 := by
  rw [gram_val G h h (by norm_num) (by norm_num),
    int_lin3 (-y) 0 0 (-y) 0 0 (i := 1) (j := 0) (l := 0) (p := 1) (q := 0) (r := 0) (by omega) (by omega)
      (by omega) (by omega) (by omega) (by omega) _ _ (fun ξ => by simp [Xv]) (fun ξ => by simp [Xv])]
  simp
  ring

lemma gram_88 (G : Good y η u θ) (h : 8 ≤ u) :
    gramG Mt Tt (fun _ => 1) (Ph y η) u θ 8 8 = 1 + η ^ 2 * y ^ 2 := by
  rw [gram_val G h h (by norm_num) (by norm_num),
    int_lin3 1 (-(η * |y|)) 0 1 (-(η * |y|)) 0 (i := 0) (j := 6) (l := 0) (p := 0) (q := 6) (r := 0)
      (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) _ _
      (fun ξ => by simp [Xv]; ring) (fun ξ => by simp [Xv]; ring)]
  simp
  linear_combination η ^ 2 * sq_abs y

lemma gram_83 (G : Good y η u θ) (h : 8 ≤ u) : gramG Mt Tt (fun _ => 1) (Ph y η) u θ 8 3 = 1 := by
  rw [gram_val G h (by omega) (by norm_num) (by norm_num),
    int_lin3 1 (-(η * |y|)) 0 1 0 0 (i := 0) (j := 6) (l := 0) (p := 0) (q := 0) (r := 0)
      (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) _ _
      (fun ξ => by simp [Xv]; ring) (fun ξ => by simp [Xv])]
  simp

lemma cls_first_three : ∀ t < 3, cls Mt Tt t ≠ cls Mt Tt 3 := fun t ht h =>
  absurd ((same_cls' ht (by norm_num)).1 h).2 (by norm_num)

lemma chol_83 (G : Good y η u θ) (h : 8 ≤ u) :
    cholRec (cls Mt Tt) (gramG Mt Tt (fun _ => 1) (Ph y η) u θ) 8 3 = 1 := by
  rw [Programs.cholRec_lt_same _ _ (by norm_num : 3 < 8) ((same_cls' (by norm_num) (by norm_num)).2 ⟨rfl, rfl⟩),
    sum_none (k := 3) _ (fun t h => by have := ((same_cls' (by omega) (by norm_num)).1 h).1; omega),
    Programs.GenX.cholRec_first _ _ cls_first_three, gram_33 G (by omega), gram_83 G h]
  simp

lemma chol_lt (G : Good y η u θ) (h : k = 8 → 8 ≤ u) {k t : ℕ} (hk : k < 12) (htk : t < k) :
    cholRec (cls Mt Tt) (gramG Mt Tt (fun _ => 1) (Ph y η) u θ) k t = if k = 8 ∧ t = 3 then 1 else 0 := by
  by_cases hc : t = 3 ∧ k = 8
  · obtain ⟨rfl, rfl⟩ := hc
    rw [if_pos ⟨rfl, rfl⟩]
    exact chol_83 G (h rfl)
  · rw [if_neg (fun h' => hc ⟨h'.2, h'.1⟩), Programs.cholRec_lt_ne _ _ htk (fun h' => hc ((same_cls' htk hk).1 h'))]

end Row

end TensorEngine.RatesGen
