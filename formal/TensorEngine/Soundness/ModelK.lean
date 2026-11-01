/- The rows' trace (`gaussTr`) off the bad set is the per-layer row model: every layer's vectors are row functions
   (`hUp`, `tUp`, `h'Up`; `tBot`, `h'Bot`) of a random parameter `kTh` and random function `kFn`. -/
import TensorEngine.Soundness.LawK

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

section Model

variable {k d : ℕ} (S : Setup k d)

/-! Row functions. θ = (su, 1/su', κ, 1/R, α, β', rv): su the layer's input scale, su' the next one's. -/

/-- The normalised backprop entry φ'(h)(η + κ φ(h)/su') / R. -/
def tB (h η : ℝ) (θ : Fin 7 → ℝ) : ℝ := deriv S.φ h * (η + θ 2 * S.φ h * θ 1) * θ 3

/-- h on a layer-(u+1) row. -/
def hUp (u : Fin (k - 1)) (θ : Fin 7 → ℝ) (w : Fin 3 → ℝ) : ℝ := S.c (hidL u, .sigma) * θ 0 * w 0

def tUp (u : Fin (k - 1)) (θ : Fin 7 → ℝ) (w : Fin 3 → ℝ) : ℝ := tB S (hUp S u θ w) (w 1) θ

/-- h' = c(α su G + β' t + rv ζ) - cμ F(t) on a layer-(u+1) row. -/
def h'Up (u : Fin (k - 1)) (θ : Fin 7 → ℝ) (F : ℝ → ℝ) (w : Fin 3 → ℝ) : ℝ :=
  S.c (hidL u, .sigma) * (θ 4 * θ 0 * w 0 + θ 5 * tUp S u θ w + θ 6 * w 2) - S.c (hidL u, .mu) * F (tUp S u θ w)

def tBot (θ : Fin 7 → ℝ) (r : Fin (d + 1) → ℝ) : ℝ := tB S (hRowK S r) (r (Fin.last d)) θ

/-- h₀' = h₀ - σ Λ(t) on a layer-0 row. -/
def h'Bot (σ : ℝ) (θ : Fin 7 → ℝ) (r : Fin (d + 1) → ℝ) : ℝ := hRowK S r - σ * S.lamK (tBot S θ r)

variable {n : ℕ} (Q : RowsK k d n)

/-- Layer m's pre-activations at init. -/
def kH : ℕ → Fin n → ℝ
  | 0 => fun j => hRowK S (Q.1 j)
  | m + 1 => if h : m < k - 1 then fun i => S.c (hidL ⟨m, h⟩, .sigma) * rms (S.φ ∘ kH m) * Q.2 ⟨m, h⟩ i 0 else 0

/-- su' of layer m: rms φ(h_m). -/
def kSu (m : ℕ) : ℝ := rms (S.φ ∘ kH S Q m)

def unitRms (v : Fin n → ℝ) : Fin n → ℝ := fun i => v i / rms v

/-- κ_m from the normalised backprop t above: (G_m·t)/n - (φ(h_m)·η_m)/(n su'). -/
def kKap (m : ℕ) (t : Fin n → ℝ) : ℝ :=
  (if h : m < k - 1 then (∑ i, Q.2 ⟨m, h⟩ i 0 * t i) / n else 0) - (∑ j, S.φ (kH S Q m j) * rEta Q m j) / (n * kSu S Q m)

/-- The unnormalised backprop φ'(h)(η + κ φ(h)/su'), by distance from the readout. -/
def kBR : ℕ → Fin n → ℝ
  | 0 => fun i => deriv S.φ (kH S Q (k - 1) i) * rEta Q (k - 1) i
  | r + 1 => fun j => deriv S.φ (kH S Q (k - 2 - r) j) * (rEta Q (k - 2 - r) j +
      kKap S Q (k - 2 - r) (unitRms (kBR r)) * S.φ (kH S Q (k - 2 - r) j) / kSu S Q (k - 2 - r))

def kB (m : ℕ) : Fin n → ℝ := kBR S Q (k - 1 - m)

def kT (m : ℕ) : Fin n → ℝ := unitRms (kB S Q m)

def kR (m : ℕ) : ℝ := rms (kB S Q m)

def kKappa (m : ℕ) : ℝ := if m + 1 < k then kKap S Q m (kT S Q (m + 1)) else 0

/-- α = ⟨φ(h), φ(h')⟩ / ⟨φ(h), φ(h)⟩. -/
def stAl (h h' : Fin n → ℝ) : ℝ := ((∑ j, S.φ (h j) * S.φ (h' j)) / n) / rms (S.φ ∘ h) ^ 2

def stV (h h' : Fin n → ℝ) : Fin n → ℝ := fun j => S.φ (h' j) - stAl S h h' * S.φ (h j)

/-- F(t) = (1/n) Σ dn(σ t φ(h)/rms φ(h)) φ(h'). -/
def stF (σ : ℝ) (h h' : Fin n → ℝ) (t : ℝ) : ℝ :=
  (∑ j, S.dnK (σ * t * (S.φ (h j) / rms (S.φ ∘ h))) * S.φ (h' j)) / n

/-- β' = η·v/n - rv (t·ζ)/n of weight m. -/
def kBe (m : ℕ) (h h' : Fin n → ℝ) : ℝ :=
  (∑ j, rEta Q m j * stV S h h' j) / n -
    rms (stV S h h') * (if hm : m < k - 1 then (∑ l, kT S Q (m + 1) l * Q.2 ⟨m, hm⟩ l 2) / n else 0)

/-- Layer m's pre-activations after the step, at the loss sign σ. -/
def kH' (σ : ℝ) : ℕ → Fin n → ℝ
  | 0 => fun j => hRowK S (Q.1 j) - σ * S.lamK (kT S Q 0 j)
  | m + 1 => if h : m < k - 1 then fun i =>
      S.c (hidL ⟨m, h⟩, .sigma) * (stAl S (kH S Q m) (kH' σ m) * kSu S Q m * Q.2 ⟨m, h⟩ i 0 +
          kBe S Q m (kH S Q m) (kH' σ m) * kT S Q (m + 1) i + rms (stV S (kH S Q m) (kH' σ m)) * Q.2 ⟨m, h⟩ i 2) -
        S.c (hidL ⟨m, h⟩, .mu) * stF S σ (kH S Q m) (kH' σ m) (kT S Q (m + 1) i)
    else 0

/-- Layer m's random parameter. -/
def kTh (σ : ℝ) : ℕ → Fin 7 → ℝ
  | 0 => ![0, 1 / kSu S Q 0, kKappa S Q 0, 1 / kR S Q 0, 0, 0, 0]
  | m + 1 => ![kSu S Q m, 1 / kSu S Q (m + 1), kKappa S Q (m + 1), 1 / kR S Q (m + 1),
      stAl S (kH S Q m) (kH' S Q σ m), kBe S Q m (kH S Q m) (kH' S Q σ m), rms (stV S (kH S Q m) (kH' S Q σ m))]

/-- Layer m's random function (built from layer m - 1). -/
def kFn (σ : ℝ) : ℕ → ℝ → ℝ
  | 0 => 0
  | m + 1 => stF S σ (kH S Q m) (kH' S Q σ m)

/-- The top backprop is the readout's: `φ'(h) η`. -/
lemma kB_top (hk : 1 ≤ k) : kB S Q (k - 1) = fun i => deriv S.φ (kH S Q (k - 1) i) * rEta Q (k - 1) i := by
  have _ := hk
  unfold kB
  rw [Nat.sub_self]
  rfl

/-- The backprop recursion in layer order. -/
lemma kB_hid (m : Fin (k - 1)) : kB S Q m.val = fun j => deriv S.φ (kH S Q m.val j) *
    (rEta Q m.val j + kKappa S Q m.val * S.φ (kH S Q m.val j) / kSu S Q m.val) := by
  have hm := m.isLt
  have e : k - 1 - m.val = (k - 2 - m.val) + 1 := by omega
  have e2 : k - 2 - (k - 2 - m.val) = m.val := by omega
  have e3 : k - 1 - (m.val + 1) = k - 2 - m.val := by omega
  have e4 : m.val + 1 < k := by omega
  unfold kB
  rw [e]
  simp only [kBR, e2, kKappa, e4, ↓reduceIte, kT, kB, e3]

/-- The backprop recursion at every layer of a net (layer 0 of a net with no hidden weight included). -/
private lemma kB_eq (m : ℕ) (hm : m < k ∨ m = 0) : kB S Q m = fun j => deriv S.φ (kH S Q m j) *
    (rEta Q m j + kKappa S Q m * S.φ (kH S Q m j) / kSu S Q m) := by
  rcases lt_or_ge m (k - 1) with h | h
  · exact kB_hid S Q ⟨m, h⟩
  · obtain rfl : m = k - 1 := by omega
    have hk : kKappa S Q (k - 1) = 0 := by
      simp only [kKappa, show ¬ k - 1 + 1 < k by omega, ↓reduceIte]
    funext j
    rw [hk]
    unfold kB
    rw [Nat.sub_self]
    simp [kBR]

/-- A layer-(u + 1) pre-activation is `hUp` of its row at the layer's parameter. -/
lemma kH_up (σ : ℝ) (u : Fin (k - 1)) (i : Fin n) :
    kH S Q (u.val + 1) i = hUp S u (kTh S Q σ (u.val + 1)) (Q.2 u i) := by
  simp only [kH, u.isLt, ↓reduceDIte, hUp, kTh, kSu]
  rfl

private lemma rEta_succ (u : Fin (k - 1)) (i : Fin n) : rEta Q (u.val + 1) i = Q.2 u i 1 := by
  simp [rEta]

private lemma rEta_zero (i : Fin n) : rEta Q 0 i = Q.1 i (Fin.last d) := by
  simp [rEta]

/-- The normalised backprop of layer u + 1 is `tUp` of its row. -/
lemma kT_up (σ : ℝ) (u : Fin (k - 1)) (i : Fin n) :
    kT S Q (u.val + 1) i = tUp S u (kTh S Q σ (u.val + 1)) (Q.2 u i) := by
  have hu := u.isLt
  have e := congrFun (kB_eq S Q (u.val + 1) (Or.inl (by omega))) i
  show kB S Q (u.val + 1) i / rms (kB S Q (u.val + 1)) = _
  rw [e, tUp, tB, ← kH_up S Q σ u i, rEta_succ]
  show _ = _ * (_ + kKappa S Q (u.val + 1) * _ * (1 / kSu S Q (u.val + 1))) * (1 / kR S Q (u.val + 1))
  unfold kR
  field_simp

/-- The moved pre-activation of layer u + 1 is `h'Up` of its row. -/
lemma kH'_up (σ : ℝ) (u : Fin (k - 1)) (i : Fin n) :
    kH' S Q σ (u.val + 1) i = h'Up S u (kTh S Q σ (u.val + 1)) (kFn S Q σ (u.val + 1)) (Q.2 u i) := by
  simp only [kH', u.isLt, ↓reduceDIte, h'Up, kT_up S Q σ u i]
  rfl

/-- The normalised backprop of layer 0 is `tBot` of its row. -/
lemma kT_bot (σ : ℝ) (j : Fin n) : kT S Q 0 j = tBot S (kTh S Q σ 0) (Q.1 j) := by
  have e := congrFun (kB_eq S Q 0 (Or.inr rfl)) j
  show kB S Q 0 j / rms (kB S Q 0) = _
  rw [e, tBot, tB, rEta_zero]
  show _ = _ * (_ + kKappa S Q 0 * _ * (1 / kSu S Q 0)) * (1 / kR S Q 0)
  unfold kR
  have : kH S Q 0 j = hRowK S (Q.1 j) := rfl
  rw [this]
  field_simp

/-- The moved pre-activation of layer 0 is `h'Bot` of its row. -/
lemma kH'_bot (σ : ℝ) (j : Fin n) : kH' S Q σ 0 j = h'Bot S σ (kTh S Q σ 0) (Q.1 j) := by
  rw [h'Bot, ← kT_bot S Q σ j]
  rfl

/-! ### The rows' trace is the model -/

section Trace

/-- The unit direction of a vector of nonzero RMS. -/
private lemma unitDir_eq {a : Fin n → ℝ} (ha : rms a ≠ 0) (j : Fin n) :
    unitDir a j = a j / (Real.sqrt n * rms a) := by
  have hs : ∑ i, a i ^ 2 ≠ 0 := fun h => ha (by simp [rms, h])
  rw [sqrt_mul_rms]
  simp only [unitDir, hs, ↓reduceIte]

private lemma sqrt_n_pos (hn : 0 < n) : 0 < Real.sqrt n := Real.sqrt_pos.2 (Nat.cast_pos.2 hn)

/-- The conditioned `Wᵀ y`, normalised: `√n rms y (η + u/su (G·ŷ/n - u·η/(n su)))`. -/
private lemma bw_calc (hn : 0 < n) (g : Fin 3 → Fin n → ℝ) (u y : Fin n → ℝ) (hu : rms u ≠ 0)
    (hy : rms y ≠ 0) (j : Fin n) : (gaussUses g).bw u y j = Real.sqrt n * rms y * (g 1 j + u j / rms u *
      ((∑ i, g 0 i * (y i / rms y)) / n - (∑ l, u l * g 1 l) / (n * rms u))) := by
  have hsn := (sqrt_n_pos hn).ne'
  have hn2 : (n : ℝ) = Real.sqrt n ^ 2 := (Real.sq_sqrt (Nat.cast_nonneg n)).symm
  have hG : ∑ i, g 0 i * y i = rms y * ∑ i, g 0 i * (y i / rms y) := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by field_simp
  have hE : ∑ l, unitDir u l * g 1 l = (∑ l, u l * g 1 l) / (Real.sqrt n * rms u) := by
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun l _ => by rw [unitDir_eq hu, div_mul_eq_mul_div]
  simp only [gaussUses, lawVec]
  rw [hE, hG, unitDir_eq hu, ← sqrt_mul_rms y]
  generalize ∑ i, g 0 i * (y i / rms y) = A
  generalize ∑ l, u l * g 1 l = B
  generalize Real.sqrt n = s at *
  rw [hn2]
  field_simp
  ring

/-- The third use on the moved input, normalised: `√n (α su G + β' ŷ + rv ζ)`. -/
private lemma fw'_calc (hn : 0 < n) (g : Fin 3 → Fin n → ℝ) (h y h' : Fin n → ℝ) (hu : rms (S.φ ∘ h) ≠ 0)
    (hy : rms y ≠ 0) (i : Fin n) : (gaussUses g).fw' (S.φ ∘ h) y (S.φ ∘ h') i = Real.sqrt n *
      (stAl S h h' * rms (S.φ ∘ h) * g 0 i + ((∑ j, g 1 j * stV S h h' j) / n -
        rms (stV S h h') * (∑ l, y l / rms y * g 2 l) / n) * (y i / rms y) + rms (stV S h h') * g 2 i) := by
  have hsn := (sqrt_n_pos hn).ne'
  have hn2 : (n : ℝ) = Real.sqrt n ^ 2 := (Real.sq_sqrt (Nat.cast_nonneg n)).symm
  have hn0 : (n : ℝ) ≠ 0 := (Nat.cast_pos.2 hn).ne'
  have hsum : ∑ l, unitDir (S.φ ∘ h) l * (S.φ ∘ h') l =
      (∑ l, S.φ (h l) * S.φ (h' l)) / (Real.sqrt n * rms (S.φ ∘ h)) := by
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [unitDir_eq hu, div_mul_eq_mul_div]
    rfl
  have hdot : ∑ l, unitDir (S.φ ∘ h) l * (S.φ ∘ h') l = Real.sqrt n * stAl S h h' * rms (S.φ ∘ h) := by
    rw [hsum, stAl]
    generalize ∑ l, S.φ (h l) * S.φ (h' l) = T
    generalize Real.sqrt n = s at *
    rw [hn2]
    field_simp
  have hperp : perp (unitDir (S.φ ∘ h)) (S.φ ∘ h') = stV S h h' := by
    funext j
    simp only [perp]
    rw [hdot, unitDir_eq hu, stV]
    simp only [Function.comp_apply]
    field_simp
  have hz : ∑ l, unitDir y l * g 2 l = (∑ l, y l / rms y * g 2 l) / Real.sqrt n := by
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [unitDir_eq hy]
    field_simp
  simp only [gaussUses, lawVec, hperp, hdot]
  rw [hz, unitDir_eq hy, ← sqrt_mul_rms (stV S h h')]
  generalize ∑ l, y l / rms y * g 2 l = A
  generalize ∑ j, g 1 j * stV S h h' j = B
  generalize Real.sqrt n = s at *
  rw [hn2]
  field_simp
  ring

private abbrev gUses (Q : RowsK k d n) : Fin (k - 1) → Uses n := fun m => gaussUses (rGs Q m)

/-- The hidden init scale `c n^-1/2` as `1/√n`. -/
private lemma rpow_hid (m : Fin (k - 1)) : (n : ℝ) ^ xstar k (hidL m, .sigma) = (Real.sqrt n)⁻¹ := by
  rw [xstar_hid_sigma, show (-1 : ℝ) / 2 = -(1 / 2) by norm_num, Real.rpow_neg (Nat.cast_nonneg n),
    ← Real.sqrt_eq_rpow]

/-- The executed init pre-activations are `kH`. -/
private lemma runH_eq (hn : 0 < n) (m : ℕ) : runH S (rWin Q) (gUses Q) m = kH S Q m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    by_cases h : m < k - 1
    · funext i
      simp only [runH, kH, h, ↓reduceDIte, ih]
      show _ * _ * (Real.sqrt (∑ j, (S.φ ∘ kH S Q m) j ^ 2) * Q.2 ⟨m, h⟩ i 0) = _
      have := (sqrt_n_pos hn).ne'
      rw [rpow_hid, ← sqrt_mul_rms]
      field_simp
    · simp [runH, kH, h]

private lemma rGs_zero (m : Fin (k - 1)) : rGs Q m 0 = fun i => Q.2 m i 0 := rfl

private lemma rGs_one (m : Fin (k - 1)) : rGs Q m 1 = rEta Q m.val := rfl

private lemma rGs_two (m : Fin (k - 1)) : rGs Q m 2 = fun i => Q.2 m i 2 := rfl

/-- The executed backprop is a positive multiple of the model's `kBR`, as long as no normaliser vanishes. -/
private lemma runYR_eq (hS : Hyp S) (hn : 0 < n) (hsu : ∀ m, m < k → rms (S.φ ∘ kH S Q m) ≠ 0)
    (hy : ∀ m, m < k → rms (runY S (rWin Q) (rEta Q (k - 1)) (gUses Q) m) ≠ 0) :
    ∀ r, r < k → ∃ a : ℝ, 0 < a ∧
      runYR S (rWin Q) (rEta Q (k - 1)) (gUses Q) r = fun i => a * kBR S Q r i := by
  intro r
  induction r with
  | zero =>
    intro hr
    refine ⟨S.c (Fin.last k, .sigma) * (n : ℝ) ^ xstar k (Fin.last k, .sigma),
      mul_pos (hS.consts _) (Real.rpow_pos_of_pos (Nat.cast_pos.2 hn) _), ?_⟩
    funext i
    simp only [runYR, kBR, runH_eq S Q hn]
    ring
  | succ r ih =>
    intro hr
    obtain ⟨a, ha, hYr⟩ := ih (by omega)
    have hy0 : rms (fun i => a * kBR S Q r i) ≠ 0 := by
      have := hy (k - 1 - r) (by omega)
      have e : k - 1 - (k - 1 - r) = r := by omega
      simpa [runY, e, hYr] using this
    have hR : rms (kBR S Q r) ≠ 0 := by
      rw [rms_smul, abs_of_pos ha] at hy0
      exact right_ne_zero_of_mul hy0
    have hR' : 0 < rms (kBR S Q r) := lt_of_le_of_ne (rms_nonneg _) hR.symm
    have hm : k - 2 - r < k - 1 := by omega
    have hs := hsu (k - 2 - r) (by omega)
    have hc := hS.consts (hidL ⟨k - 2 - r, hm⟩, .sigma)
    refine ⟨S.c (hidL ⟨k - 2 - r, hm⟩, .sigma) * a * rms (kBR S Q r), by positivity, ?_⟩
    funext j
    simp only [runYR, kBR, hr, ↓reduceDIte]
    rw [hYr, runH_eq S Q hn, rpow_hid]
    have hb := bw_calc hn (rGs Q ⟨k - 2 - r, hm⟩) (S.φ ∘ kH S Q (k - 2 - r)) (fun i => a * kBR S Q r i) hs hy0 j
    have hrm : rms (fun i => a * kBR S Q r i) = a * rms (kBR S Q r) := by
      rw [rms_smul, abs_of_pos ha]
    show _ * _ * _ * (gaussUses (rGs Q ⟨k - 2 - r, hm⟩)).bw _ _ j = _
    rw [hb]
    simp only [hrm, mul_div_mul_left _ _ ha.ne', kKap, hm, ↓reduceDIte, unitRms, kSu, rGs_zero, rGs_one,
      Function.comp_apply]
    generalize ∑ x, Q.2 ⟨k - 2 - r, hm⟩ x 0 * (kBR S Q r x / rms (kBR S Q r)) = A
    generalize ∑ l, S.φ (kH S Q (k - 2 - r) l) * rEta Q (k - 2 - r) l = B
    have := (sqrt_n_pos hn).ne'
    have hn0 : (n : ℝ) ≠ 0 := (Nat.cast_pos.2 hn).ne'
    field_simp

/-- The executed moved pre-activations are `kH'`, given the normalised backprop is `kT`. -/
private lemma runH'_eq (hn : 0 < n) (σ : ℝ) (hsu : ∀ m, m < k → rms (S.φ ∘ kH S Q m) ≠ 0)
    (hy : ∀ m, m < k → rms (runY S (rWin Q) (rEta Q (k - 1)) (gUses Q) m) ≠ 0)
    (hT : ∀ m, m < k → ∀ i, runY S (rWin Q) (rEta Q (k - 1)) (gUses Q) m i /
      rms (runY S (rWin Q) (rEta Q (k - 1)) (gUses Q) m) = kT S Q m i) :
    ∀ m, m < k → runH' S (rWin Q) (rEta Q (k - 1)) (gUses Q) σ m = kH' S Q σ m := by
  intro m
  induction m with
  | zero =>
    intro hm
    funext i
    simp only [runH', kH']
    rw [runH_eq S Q hn, hT 0 hm i]
    rfl
  | succ m ih =>
    intro hm1
    have hm : m < k - 1 := by omega
    funext i
    simp only [runH', kH', hm, ↓reduceDIte]
    rw [runH_eq S Q hn, ih (by omega), rpow_hid, hT (m + 1) hm1 i]
    show _ * _ * (gaussUses (rGs Q ⟨m, hm⟩)).fw' (S.φ ∘ kH S Q m) _ (S.φ ∘ kH' S Q σ m) i - _ = _
    rw [fw'_calc S hn (rGs Q ⟨m, hm⟩) (kH S Q m) _ (kH' S Q σ m) (hsu m (by omega)) (hy (m + 1) hm1) i]
    simp only [hT (m + 1) hm1, kBe, hm, ↓reduceDIte, rGs_zero, rGs_one, rGs_two, stF, stAl, kSu]
    have := (sqrt_n_pos hn).ne'
    field_simp

end Trace

/-- Off the bad set the rows' trace is the model, at the loss sign. -/
theorem gaussTr_model (hS : Hyp S) (hn : 0 < n) (hk : 2 ≤ k) (hQ : gaussTr S Q ∉ trBad S) (m : Fin k) :
    (gaussTr S Q).1.1 m = kH S Q m ∧ unitRms ((gaussTr S Q).1.2.1 m) = kT S Q m ∧
      (gaussTr S Q).1.2.2 m = kH' S Q (Real.sign (gaussTr S Q).2.2) m := by
  simp only [trBad, Set.mem_ofPred_eq, not_or, not_exists] at hQ
  have _ := hk
  have hreg := hQ.1
  have hsu : ∀ m, m < k → rms (S.φ ∘ kH S Q m) ≠ 0 := fun m hm => by
    rw [← runH_eq S Q hn m]
    exact (hreg ⟨m, hm⟩).1
  have hy : ∀ m, m < k → rms (runY S (rWin Q) (rEta Q (k - 1)) (gUses Q) m) ≠ 0 := fun m hm =>
    (hreg ⟨m, hm⟩).2
  have hY : ∀ m, m < k → unitRms (runY S (rWin Q) (rEta Q (k - 1)) (gUses Q) m) = kT S Q m := by
    intro m hm
    obtain ⟨a, ha, h⟩ := runYR_eq S Q hS hn hsu hy (k - 1 - m) (by omega)
    funext i
    show runYR S (rWin Q) (rEta Q (k - 1)) (gUses Q) (k - 1 - m) i /
      rms (runYR S (rWin Q) (rEta Q (k - 1)) (gUses Q) (k - 1 - m)) = kBR S Q (k - 1 - m) i / rms (kBR S Q (k - 1 - m))
    rw [h]
    simp only [rms_smul, abs_of_pos ha, mul_div_mul_left _ _ ha.ne']
  have hT : ∀ m, m < k → ∀ i, runY S (rWin Q) (rEta Q (k - 1)) (gUses Q) m i /
      rms (runY S (rWin Q) (rEta Q (k - 1)) (gUses Q) m) = kT S Q m i := fun m hm i => congrFun (hY m hm) i
  exact ⟨runH_eq S Q hn m, hY m m.2, runH'_eq S Q hn _ hsu hy hT m m.2⟩

end Model

end TensorEngine.Soundness
