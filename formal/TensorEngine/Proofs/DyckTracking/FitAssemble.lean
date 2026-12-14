/- P483 §14.1: the induction record of one step from the closeness of its tests. The empirical Gram, fourth moment,
   gate square and tagged cross moment are within `Q` of their populations, and the fitted slope and scale
   then have relative error `ε` under the smallness `ρ Q ≤ 1/2`. -/
import TensorEngine.Proofs.DyckTracking.FitRecord

open MeasureTheory Finset Real

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ} {R : WithTop ℝ} {U : Usage C M}

local notation "outC" => U.skeleton.outputClass k
local notation "inC" => U.skeleton.inputClass k

/-- The empirical Gram, fourth moment, gate square and tagged cross moment of one step are within `Q` of their
populations (the cross moment after the Stein factor, within `Q` of the span), and a dead pivot has exactly zero fit. -/
structure TestsClose (y : Sample U K R k) (t : ℕ) (Q : ℝ) : Prop where
  gram : |empiricalD y t - pop y.i fun u => feature U k t u ^ 2| ≤ Q
  fourth : |emp y outC (fun u => (feature U k t u ^ 2) ^ 2) - pop y.i fun u => (feature U k t u ^ 2) ^ 2| ≤ Q
  scale : |emp y inC (fun u => gate U k u ^ 2) - pop y.i fun u => gate U k u ^ 2| ≤ Q
  cross : |U.edgeRatio k y.i.val * (emp y inC (tag t (gate U k)) - pop y.i (tag t (gate U k)))| ≤ Q * span y.i k t
  dead_gate : pivot U y.i.val k = 0 → scaleHat y = 0 ∧ slopeHat y t = 0
  dead_feature : U.Opp t k → pivot U y.i.val t = 0 → empiricalD y t = 0

lemma mono_pow {ρ b B : ℝ} {a c : ℕ} (hρ : 1 ≤ ρ) (hb : 0 ≤ b) (hB : b ≤ B) (hc : a ≤ c) :
    b * ρ ^ a ≤ B * ρ ^ c :=
  mul_le_mul hB (pow_le_pow_right₀ hρ hc) (by positivity) (hb.trans hB)

/-- The ratio of two close empirical averages, against a regression coefficient with the population identity. -/
lemma ratio_err {ER Ne N0 P De s Q m : ℝ} (hP : 0 < P) (hQ : Q ≤ P / 2) (hD : |De - P| ≤ Q)
    (hs : P * s = ER * N0) (hn : |ER * Ne - ER * N0| ≤ m) :
    |ER * Ne / De - s| ≤ 2 / P * (m + |s| * Q) := by
  have hDge : P / 2 ≤ De := by linarith [(abs_le.mp hD).1]
  have hDp : 0 < De := lt_of_lt_of_le (half_pos hP) hDge
  have hm : 0 ≤ m := (abs_nonneg _).trans hn
  have hQ0 : 0 ≤ Q := (abs_nonneg _).trans hD
  have e : ER * Ne / De - s = ((ER * Ne - ER * N0) + s * (P - De)) / De := by
    field_simp
    linear_combination -hs
  rw [e, abs_div, abs_of_pos hDp]
  have hnum : |(ER * Ne - ER * N0) + s * (P - De)| ≤ m + |s| * Q := by
    refine (abs_add_le _ _).trans (add_le_add hn ?_)
    rw [abs_mul, abs_sub_comm]
    exact mul_le_mul_of_nonneg_left hD (abs_nonneg _)
  calc _ ≤ (m + |s| * Q) / De := div_le_div_of_nonneg_right hnum hDp.le
    _ ≤ (m + |s| * Q) / (P / 2) :=
        div_le_div_of_nonneg_left (by positivity) (half_pos hP) hDge
    _ = _ := by field_simp

/-- A nonnegative test bounded by a polynomial has population bounded by the moments. -/
lemma integral_le_moment {μ : Measure (Row k)} (hμ : PolyMoments μ) {f : Row k → ℝ} {A : ℝ} {q : ℕ}
    (hf0 : ∀ u, 0 ≤ f u) (hf : ∀ u, f u ≤ A * (1 + ‖u‖) ^ q) :
    ∫ u, f u ∂μ ≤ A * ∫ u, (1 + ‖u‖) ^ q ∂μ := by
  rw [← integral_const_mul]
  exact integral_mono_of_nonneg (ae_of_all _ hf0) ((hμ q).const_mul A) (ae_of_all _ hf)

lemma moment_bound {a b B : ℝ} {c c' : ℕ} (ha : 1 ≤ a) (hb : 0 ≤ b) (hB : b + 1 ≤ B) (hc : c' ≤ c) :
    b * a ^ c' + 1 / 2 ≤ B * a ^ c := by
  have h1 : 1 ≤ a ^ c := one_le_pow₀ ha
  have h2 : b * a ^ c' ≤ b * a ^ c := mul_le_mul_of_nonneg_left (pow_le_pow_right₀ ha hc) hb
  have h3 := mul_le_mul_of_nonneg_right hB (zero_le_one.trans h1)
  nlinarith

/-- The fitted slope of one step, relative to the Stein coefficient, from the closeness of its tests. -/
lemma slope_close (h : Admissible U K) {t : ℕ} (hk : k < K) (ht : Link U k t) {ρ : PosProfile C → ℝ}
    (h1 : ∀ n, 1 ≤ ρ n) (hsz : ∀ n, size U K n ≤ ρ n) {Bt Bs B : ℝ} {ct cs c : ℕ} (hBt : 0 ≤ Bt)
    (hBs : 0 ≤ Bs) (hsl : ∀ n, |slope U k t n| ≤ Bs * ρ n ^ cs * U.refocusSum n k t)
    (hB1 : 2 * (Bt * (1 + Bs)) ≤ B) (hB2 : 2 * Bs + 2 ≤ B) (hc1 : ct + 1 + cs ≤ c) (hc2 : cs + 1 ≤ c)
    (y : Sample U K R k) {ε : ℝ} (hε : 0 ≤ ε) (hsm : ρ y.i.val * (ε * (Bt * ρ y.i.val ^ ct)) ≤ 1 / 2)
    (T : TestsClose y t (ε * (Bt * ρ y.i.val ^ ct))) :
    |slopeHat y t - slope U k t y.i.val| ≤ B * ρ y.i.val ^ c * ε * span y.i k t ∧
      |slopeHat y t| ≤ B * ρ y.i.val ^ c := by
  have hρ := h1 y.i.val
  have hsp0 := span_pos y.i k t
  have hB0 : 0 ≤ B := by linarith
  have hacn : 0 ≤ B * ρ y.i.val ^ c := by positivity
  rcases ht with ⟨he, -⟩ | hopp
  · have h0 : empiricalD y t = 0 := by simp [empiricalD, emp, feature, winAvg, he]
    have hz : slopeHat y t = 0 := by simp [slopeHat, h0]
    have hs0 : slope U k t y.i.val = 0 := by simp [slope, he]
    rw [hz, hs0]
    simp only [sub_self, abs_zero]
    exact ⟨by positivity, hacn⟩
  have htk := hopp.1
  have hsT : slope U k t y.i.val = stein U y.i.val k t := by simp [slope, htk]
  rcases (h.pivot_nonneg (htk.trans hk) y.i.val).lt_or_eq with hP | hP
  · have hP1 : 1 ≤ ρ y.i.val * pivot U y.i.val t :=
      (one_le_size_mul_pivot (htk.trans hk) hP).trans (mul_le_mul_of_nonneg_right (hsz _) hP.le)
    have hgram : pop y.i (fun u => feature U k t u ^ 2) = pivot U y.i.val t := opp_gram hopp h hk y.i
    have hD := T.gram
    rw [hgram] at hD
    have hs : pivot U y.i.val t * slope U k t y.i.val = U.edgeRatio k y.i.val * pop y.i (tag t (gate U k)) := by
      rw [hsT]
      exact (h.regression y.i.val hk hopp).2 hP
    have hn : |U.edgeRatio k y.i.val * emp y inC (tag t (gate U k)) -
        U.edgeRatio k y.i.val * pop y.i (tag t (gate U k))| ≤
        ε * (Bt * ρ y.i.val ^ ct) * span y.i k t := by
      have := T.cross
      rwa [mul_sub] at this
    have hrefa : U.refocusSum y.i.val k t ≤ ρ y.i.val :=
      (refocusSum_le_size hk htk).trans (hsz _)
    have hrefs : U.refocusSum y.i.val k t ≤ span y.i k t := le_add_of_nonneg_right (floor_pos _ _).le
    have hspa : span y.i k t ≤ 2 * ρ y.i.val := by
      have := floor_le y.i (U.skeleton.outputClass k)
      unfold span
      linarith
    have hsl1 := hsl y.i.val
    set a := ρ y.i.val with ha
    set Q := ε * (Bt * a ^ ct) with hQd
    set sp := span y.i k t
    set P := pivot U y.i.val t
    set S := |slope U k t y.i.val| with hSd
    have hQ0 : 0 ≤ Q := by positivity
    have hQP : Q ≤ P / 2 := by
      have e1 := mul_le_mul_of_nonneg_left hP1 hQ0
      have e2 := mul_le_mul_of_nonneg_left hsm hP.le
      linarith
    have hS : S ≤ Bs * a ^ cs * sp := hsl1.trans (mul_le_mul_of_nonneg_left hrefs (by positivity))
    have hS0 : 0 ≤ S := abs_nonneg _
    have h2P : 2 / P ≤ 2 * a := by
      rw [div_le_iff₀ hP]
      linarith
    have hrs : |slopeHat y t - slope U k t y.i.val| ≤ 2 / P * (Q * sp + S * Q) := ratio_err hP hQP hD hs hn
    have hr2 : |slopeHat y t - slope U k t y.i.val| ≤ 2 * a * (Q * sp + S * Q) :=
      hrs.trans (mul_le_mul_of_nonneg_right h2P (by positivity))
    constructor
    · refine hr2.trans ?_
      have hpoly : 2 * a * (Bt * a ^ ct) * (1 + Bs * a ^ cs) ≤ B * a ^ c := by
        have e1 : a ^ (ct + 1) ≤ a ^ c := pow_le_pow_right₀ hρ (by omega)
        have e2 : a ^ (ct + 1 + cs) ≤ a ^ c := pow_le_pow_right₀ hρ hc1
        calc 2 * a * (Bt * a ^ ct) * (1 + Bs * a ^ cs) = 2 * Bt * a ^ (ct + 1) + 2 * (Bt * Bs) * a ^ (ct + 1 + cs) := by
              ring
          _ ≤ 2 * Bt * a ^ c + 2 * (Bt * Bs) * a ^ c := by gcongr
          _ = 2 * (Bt * (1 + Bs)) * a ^ c := by ring
          _ ≤ B * a ^ c := mul_le_mul_of_nonneg_right hB1 (by positivity)
      calc 2 * a * (Q * sp + S * Q) ≤ 2 * a * (Q * sp + Bs * a ^ cs * sp * Q) := by gcongr
        _ = ε * sp * (2 * a * (Bt * a ^ ct) * (1 + Bs * a ^ cs)) := by rw [hQd]; ring
        _ ≤ ε * sp * (B * a ^ c) := mul_le_mul_of_nonneg_left hpoly (by positivity)
        _ = B * a ^ c * ε * sp := by ring
    · have h2aQ : 2 * a * Q ≤ 1 := by linarith
      have hQ1 : 2 * a * (Q * sp + S * Q) ≤ sp + S := by
        have : 2 * a * (Q * sp + S * Q) = (2 * a * Q) * (sp + S) := by ring
        rw [this]
        exact mul_le_of_le_one_left (by positivity) h2aQ
      have hS2 : S ≤ Bs * a ^ cs * a := hsl1.trans (mul_le_mul_of_nonneg_left hrefa (by positivity))
      calc |slopeHat y t| ≤ |slope U k t y.i.val| + |slopeHat y t - slope U k t y.i.val| := by
            simpa using abs_add_le (slope U k t y.i.val) (slopeHat y t - slope U k t y.i.val)
        _ ≤ S + (sp + S) := add_le_add le_rfl (hr2.trans hQ1)
        _ ≤ 2 * (Bs * a ^ cs * a) + 2 * a := by linarith
        _ = (2 * Bs) * a ^ (cs + 1) + 2 * a := by ring
        _ ≤ (2 * Bs + 2) * a ^ c := by
            have e1 : a ^ (cs + 1) ≤ a ^ c := pow_le_pow_right₀ hρ hc2
            have e2 : a ≤ a ^ c := by
              calc a = a ^ 1 := (pow_one a).symm
                _ ≤ a ^ c := pow_le_pow_right₀ hρ (by omega)
            nlinarith
        _ ≤ B * a ^ c := mul_le_mul_of_nonneg_right hB2 (by positivity)
  · have hs0 : slope U k t y.i.val = 0 := by
      rw [hsT]
      exact (h.regression y.i.val hk hopp).1 hP.ge
    have h0 : empiricalD y t = 0 := T.dead_feature hopp hP.symm
    have hz : slopeHat y t = 0 := by simp [slopeHat, h0]
    rw [hz, hs0]
    simp only [sub_self, abs_zero]
    exact ⟨by positivity, hacn⟩

/-- The fitted scale, from the closeness of its square to the pivot. -/
lemma scale_fields {a Q E Pk s B Bp ε : ℝ} {c cp : ℕ} (hρ : 1 ≤ a) (hs0 : 0 ≤ s) (hsc : s ^ 2 = E)
    (hP0 : 0 ≤ Pk) (hEq : |E - Pk| ≤ Q) (hQ0 : 0 ≤ Q) (hsm : a * Q ≤ 1 / 2) (hQB : Q ≤ B * a ^ c * ε)
    (hone : 0 < Pk → 1 ≤ a * Pk) (hdead : Pk = 0 → s = 0) (hPk : Pk ≤ Bp * a ^ cp) (hBp0 : 0 ≤ Bp) (hBp : Bp + 2 ≤ B) (hcp : cp ≤ c)
    (hc1 : 1 ≤ c) :
    |s ^ 2 - Pk| ≤ B * a ^ c * ε ∧ (0 < s ↔ 0 < Pk) ∧ s ≤ B * a ^ c ∧ (0 < s → (B * a ^ c)⁻¹ ≤ s) := by
  have hQh : Q ≤ 1 / 2 := by nlinarith
  have hlive : 0 < Pk → 1 / 2 ≤ a * E := fun hp => by
    have := mul_le_mul_of_nonneg_left (show Pk - Q ≤ E by linarith [(abs_le.mp hEq).1]) (zero_le_one.trans hρ)
    nlinarith [hone hp]
  have hpos : 0 < s ↔ 0 < Pk := by
    refine ⟨fun hs => ?_, fun hp => ?_⟩
    · by_contra hnp
      exact hs.ne' (hdead (le_antisymm (not_lt.mp hnp) hP0))
    · have := hlive hp
      by_contra hne
      have h0 : s = 0 := le_antisymm (not_lt.mp hne) hs0
      rw [h0] at hsc
      nlinarith
  have hac : 1 ≤ a ^ c := one_le_pow₀ hρ
  have hpc : 1 ≤ a ^ cp := one_le_pow₀ hρ
  have hBc : 2 * a ≤ B * a ^ c := by
    have e : a ≤ a ^ c := by
      calc a = a ^ 1 := (pow_one a).symm
        _ ≤ a ^ c := pow_le_pow_right₀ hρ hc1
    nlinarith
  refine ⟨by rw [hsc]; exact hEq.trans hQB, hpos, ?_, fun hs => ?_⟩
  · have hE : E ≤ Bp * a ^ cp + Q := by linarith [(abs_le.mp hEq).2]
    have := moment_bound hρ (b := Bp + 1) (B := B) (by linarith) (by linarith) hcp
    nlinarith [sq_nonneg (s - 1 / 2)]
  · have hl := hlive (hpos.mp hs)
    rw [inv_eq_one_div, div_le_iff₀ (by nlinarith)]
    rcases le_or_gt 1 s with h1 | h1
    · nlinarith
    · have : s ^ 2 ≤ s := by nlinarith
      nlinarith

/-- The record of one step from the closeness of its tests, with the constants fixed before the sample and `ε`. -/
theorem step_record_close (h : Admissible U K) {t : ℕ} (hk : k < K) (ht : Link U k t) {ρ : PosProfile C → ℝ}
    (h1 : ∀ n, 1 ≤ ρ n) (hsz : ∀ n, size U K n ≤ ρ n) {Bt : ℝ} (hBt : 0 ≤ Bt) (ct : ℕ) :
    ∃ (B : ℝ) (c : ℕ), 0 < B ∧ ∀ (y : Sample U K R k) (ε : ℝ), 0 ≤ ε →
      ρ y.i.val * (ε * (Bt * ρ y.i.val ^ ct)) ≤ 1 / 2 →
      TestsClose y t (ε * (Bt * ρ y.i.val ^ ct)) → StepRecord B c ε (ρ y.i.val) t y := by
  have Hk := dyck_population (N := id) h hk.le fun n => (size_mono hk.le).trans (hsz n)
  have Hk1 := dyck_population (N := id) h (Nat.succ_le_of_lt hk) fun n =>
    (size_mono (Nat.succ_le_of_lt hk)).trans (hsz n)
  obtain ⟨Bp, cp, hBp, hpv⟩ := (Hk1.pivots k (Nat.lt_succ_self k)).2
  obtain ⟨A4, q4, w4, hA4, -⟩ := (ht.feature_classOsc h hk).sq.sq
  obtain ⟨Bm4, cm4, hBm4, hm4⟩ := Hk.regular.moments q4
  obtain ⟨Bs, cs, hBs, hsl⟩ := slope_ctl Hk1 (Nat.lt_succ_self k) ht
  have hA40 := hA4.nonneg
  have h1' : 0 ≤ A4 * Bm4 := mul_nonneg hA40 hBm4
  have h2' : 0 ≤ Bt * (1 + Bs) := mul_nonneg hBt (by linarith)
  have h3' : 0 ≤ Bt * Bs := mul_nonneg hBt hBs
  obtain ⟨B, hB⟩ : ∃ B : ℝ, B = 3 + Bt + A4 * Bm4 + Bp + 2 * Bs + 2 * (Bt * (1 + Bs)) := ⟨_, rfl⟩
  obtain ⟨c, hc⟩ : ∃ c : ℕ, c = ct + cm4 + cp + cs + 1 := ⟨_, rfl⟩
  have hBt' : Bt ≤ B := by linarith
  have hB4 : A4 * Bm4 + 1 ≤ B := by linarith
  have hBp' : Bp + 2 ≤ B := by linarith
  have hB2 : 2 ≤ B := by linarith
  have hBsl : 2 * (Bt * (1 + Bs)) ≤ B := by linarith
  have hBs' : 2 * Bs + 2 ≤ B := by linarith
  refine ⟨B, c, by linarith, fun y ε hε hsm T => ?_⟩
  have hρ := h1 y.i.val
  have hpop4 : pop y.i (fun u => (feature U k t u ^ 2) ^ 2) ≤ A4 * (Bm4 * ρ y.i.val ^ cm4) :=
    (integral_le_moment (Hk.regular.poly y.i.val) (fun u => by positivity) (fun u => (le_abs_self _).trans (hA4.growth u))).trans
      (mul_le_mul_of_nonneg_left ((le_abs_self _).trans (hm4 y.i.val)) hA40)
  have hpiv : pivot U y.i.val k ≤ Bp * ρ y.i.val ^ cp := (le_abs_self _).trans (hpv y.i.val)
  have hE0 : 0 ≤ emp y inC (fun u => gate U k u ^ 2) := emp_square y _ _
  have hsc : scaleHat y ^ 2 = emp y inC (fun u => gate U k u ^ 2) := sq_sqrt hE0
  have hpk : pop y.i (fun u => gate U k u ^ 2) = pivot U y.i.val k := (h.pivot_eq y.i.val hk).symm
  have hEq := T.scale
  rw [hpk] at hEq
  have hsl2 := slope_close h hk ht h1 hsz hBt hBs hsl hBsl hBs' (c := c) (by omega) (by omega) y hε hsm T
  have hQ0 : 0 ≤ ε * (Bt * ρ y.i.val ^ ct) := by positivity
  have hQB : ε * (Bt * ρ y.i.val ^ ct) ≤ B * ρ y.i.val ^ c * ε := by
    calc _ = Bt * ρ y.i.val ^ ct * ε := by ring
      _ ≤ B * ρ y.i.val ^ c * ε := mul_le_mul_of_nonneg_right (mono_pow hρ hBt hBt' (by omega)) hε
  have hQh : ε * (Bt * ρ y.i.val ^ ct) ≤ 1 / 2 := by nlinarith
  have hone : 0 < pivot U y.i.val k → 1 ≤ ρ y.i.val * pivot U y.i.val k := fun hp =>
    (one_le_size_mul_pivot hk hp).trans (mul_le_mul_of_nonneg_right (hsz _) hp.le)
  obtain ⟨f1, f2, f3, f4⟩ := scale_fields hρ (sqrt_nonneg _) hsc (h.pivot_nonneg hk y.i.val) hEq hQ0 hsm hQB hone
    (fun hz => (T.dead_gate hz).1) hpiv hBp hBp' (by omega) (by omega)
  refine ⟨hsl2.1, f1, f2, hsl2.2, f3, f4, T.gram.trans hQB, ?_⟩
  have := moment_bound hρ (mul_nonneg hA40 hBm4) hB4 (show cm4 ≤ c by omega)
  linarith [(abs_le.mp T.fourth).2]

/-- A local-error budget `S` and a parameter distance `d ≤ ε Dd ρ^cd` bound the test error by a multiple of `ε`. -/
lemma err_le {a ε d S Be Bs Dd P : ℝ} {ce cd cs : ℕ} (ha : 1 ≤ a) (hP : 0 ≤ P) (hBe : 0 ≤ Be) (hDd : 0 ≤ Dd)
    (hε : 0 ≤ ε) (hd : d ≤ ε * (Dd * a ^ cd)) (hS : S ≤ ε) (hB : Be ≤ Bs) (hce : ce ≤ cs) :
    S + P * (Be * a ^ ce) * d ≤ ε * ((1 + P * Bs * Dd) * a ^ (cs + cd)) := by
  have h0 : 0 ≤ a := zero_le_one.trans ha
  have h1 : 1 ≤ a ^ (cs + cd) := one_le_pow₀ ha
  have e1 : a ^ ce * a ^ cd ≤ a ^ (cs + cd) := by
    rw [← pow_add]
    exact pow_le_pow_right₀ ha (by omega)
  have hBs : 0 ≤ Bs := hBe.trans hB
  calc S + P * (Be * a ^ ce) * d ≤ ε + P * (Be * a ^ ce) * (ε * (Dd * a ^ cd)) :=
        add_le_add hS (mul_le_mul_of_nonneg_left hd (by positivity))
    _ = ε + ε * (P * Be * Dd * (a ^ ce * a ^ cd)) := by ring
    _ ≤ ε + ε * (P * Bs * Dd * a ^ (cs + cd)) := by
        gcongr
    _ ≤ ε * ((1 + P * Bs * Dd) * a ^ (cs + cd)) := by nlinarith [mul_nonneg hε (sub_nonneg.mpr h1)]

lemma budget_poly {a : ℝ} (ha : 1 ≤ a) (k : ℕ) :
    (k : ℝ) * k * k * (1 + k * k * (a + 1)) ^ (2 * k) ≤ (k * k * k * (1 + 2 * k * k) ^ (2 * k)) * a ^ (2 * k) := by
  have h0 : (0 : ℝ) ≤ (k : ℝ) * k := by positivity
  have e : 1 + (k : ℝ) * k * (a + 1) ≤ (1 + 2 * k * k) * a := by nlinarith
  calc (k : ℝ) * k * k * (1 + k * k * (a + 1)) ^ (2 * k) ≤ k * k * k * ((1 + 2 * k * k) * a) ^ (2 * k) := by
        gcongr
    _ = _ := by rw [mul_pow]; ring

/-- The cross-moment version of `err_le`, with the floor term of the read-path budget. -/
lemma cross_err {a ε d Sg ER r0 f Be Bs Dd P K1 W : ℝ} {ce cd cs k2 : ℕ} (ha : 1 ≤ a) (hP : 0 ≤ P) (hBe : 0 ≤ Be)
    (hDd : 0 ≤ Dd) (hε : 0 ≤ ε) (hd : d ≤ ε * (Dd * a ^ cd)) (hr0 : 0 ≤ r0) (hf : 0 ≤ f) (hS : ER * Sg ≤ ε * f)
    (hB : Be ≤ Bs) (hce : ce ≤ cs) (hK1 : 0 ≤ K1) (hW : W ≤ K1 * a ^ k2) (hW0 : 0 ≤ W) :
    ER * Sg + P * (Be * a ^ ce) * d * (r0 + W * f) ≤
      ε * ((1 + P * Bs * Dd * (1 + K1)) * a ^ (cs + cd + k2)) * (r0 + f) := by
  have h0 : 0 ≤ a := zero_le_one.trans ha
  have h1 : 1 ≤ a ^ k2 := one_le_pow₀ ha
  have hT : 1 ≤ a ^ (cs + cd + k2) := one_le_pow₀ ha
  have hBs : 0 ≤ Bs := hBe.trans hB
  have hsum : r0 + W * f ≤ (1 + K1) * a ^ k2 * (r0 + f) := by
    have e1 : r0 ≤ a ^ k2 * r0 := le_mul_of_one_le_left hr0 h1
    have e2 : W * f ≤ K1 * a ^ k2 * f := mul_le_mul_of_nonneg_right hW hf
    nlinarith [mul_nonneg (pow_nonneg h0 k2) hf, mul_nonneg (mul_nonneg hK1 (pow_nonneg h0 k2)) hr0]
  have e3 : a ^ ce * a ^ cd * a ^ k2 ≤ a ^ (cs + cd + k2) := by
    rw [← pow_add, ← pow_add]
    exact pow_le_pow_right₀ ha (by omega)
  have p2 : P * (Be * a ^ ce) * d * (r0 + W * f) ≤
      P * (Be * a ^ ce) * (ε * (Dd * a ^ cd)) * ((1 + K1) * a ^ k2 * (r0 + f)) :=
    mul_le_mul (mul_le_mul_of_nonneg_left hd (by positivity)) hsum (by positivity) (by positivity)
  have p3 : P * (Be * a ^ ce) * (ε * (Dd * a ^ cd)) * ((1 + K1) * a ^ k2 * (r0 + f)) ≤
      ε * (P * Bs * Dd * (1 + K1)) * a ^ (cs + cd + k2) * (r0 + f) := by
    calc _ = ε * (P * Be * Dd * (1 + K1)) * (a ^ ce * a ^ cd * a ^ k2) * (r0 + f) := by ring
      _ ≤ _ := by gcongr
  have p1 : ER * Sg ≤ ε * a ^ (cs + cd + k2) * (r0 + f) :=
    hS.trans (by
      have : f ≤ a ^ (cs + cd + k2) * (r0 + f) := by nlinarith
      nlinarith [mul_le_mul_of_nonneg_left this hε])
  calc _ ≤ ε * a ^ (cs + cd + k2) * (r0 + f) + ε * (P * Bs * Dd * (1 + K1)) * a ^ (cs + cd + k2) * (r0 + f) :=
        add_le_add p1 (p2.trans p3)
    _ = _ := by ring

namespace FitData

variable (D : FitData U p)

/-- One test of a class packaged with its backward chain: closeness at a matching parameter near the cube centre. -/
theorem test_pkg (h : Admissible U K) (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ n, 1 ≤ D.ρ n)
    (hρ : ∀ n, size U K n ≤ D.ρ n) (hB : ∀ j, 0 ≤ D.B j) (H : Population U id D.ρ K) (hk : k ≤ K) (a : C)
    {f : Row k → ℝ} (hf : ClassOsc U a f) (κ0 : Fin p) :
    ∃ (Bg Be : ℝ) (cg ce : ℕ) (r : ℕ → ℕ) (v : PosProfile C → ℕ → Mask p → ℕ → ℝ)
      (G : PosProfile C → ∀ j, Row j → Jet p), 0 ≤ Bg ∧ 0 ≤ Be ∧
      (∀ n, ∀ j ≤ k, POsc (Bg * D.ρ n ^ cg) (r j) (v n j) (G n j)) ∧
      (∀ n, ∀ j ≤ k, ∀ a' y, inside y → Reads U a fun u => G n j u a' y) ∧
      ∀ (x : Sample U K R k) (thr ε : ℕ → ℝ) (z : Param p) (d : ℝ), inside z → (∀ j, |z j - 1 / 2| ≤ d) →
        Matches D.tt D.Mn D.Sd z x → LocalGood a D.tt (G x.i.val) thr ε x → (∀ j, 0 ≤ thr j + ε j) →
        |emp x a f - pop x.i f| ≤ ∑ j ∈ range k, (thr j + ε j) + p * (Be * D.ρ x.i.val ^ ce) * d := by
  obtain ⟨A, q, w, hA, hw⟩ := hf
  obtain ⟨B, B₁, c, c₁, r, hB0, hB1, T⟩ := D.const_test_close (R := R) h htt h1 hρ hB H hk q a κ0
  choose G v hG hR hX using fun n => T n A w f hA hw
  exact ⟨A * B₁, A * B, c₁, c, r, v, G, mul_nonneg hA.nonneg hB1, mul_nonneg hA.nonneg hB0, hG, hR,
    fun x thr ε z d hz hd hm hg hη => by simpa using hX x.i.val x rfl thr ε z d hz hd hm hg hη⟩

/-- The tagged cross moment of a return, packaged with its backward chain, after the Stein factor. -/
theorem cross_pkg (h : Admissible U K) (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ n, 1 ≤ D.ρ n)
    (hρ : ∀ n, size U K n ≤ D.ρ n) (hB : ∀ j, 0 ≤ D.B j) (H : Population U id D.ρ K) (hk : k < K)
    (hopp : U.Opp (D.tt k) k) (κ0 : Fin p) :
    ∃ (Bg Be : ℝ) (cg ce : ℕ) (r : ℕ → ℕ) (v : PosProfile C → ℕ → Mask p → ℕ → ℝ)
      (G : PosProfile C → ∀ j, Row j → Jet p), 0 ≤ Bg ∧ 0 ≤ Be ∧
      (∀ n, ∀ j ≤ k, POsc (Bg * D.ρ n ^ cg) (r j) (v n j) (G n j)) ∧
      (∀ n, ∀ j ≤ k, ∀ a' y, inside y → Reads U (U.skeleton.inputClass k) fun u => G n j u a' y) ∧
      ∀ (x : Sample U K R k) (thr ε : ℕ → ℝ) (z : Param p) (d : ℝ), 0 ≤ d → inside z → (∀ j, |z j - 1 / 2| ≤ d) →
        Matches D.tt D.Mn D.Sd z x → LocalGood (U.skeleton.inputClass k) D.tt (G x.i.val) thr ε x →
        (∀ j, 0 ≤ thr j + ε j) →
        |U.edgeRatio k x.i.val * (emp x (U.skeleton.inputClass k) (tag (D.tt k) (gate U k)) -
          pop x.i (tag (D.tt k) (gate U k)))| ≤ U.edgeRatio k x.i.val * ∑ j ∈ range k, (thr j + ε j) +
          p * (Be * D.ρ x.i.val ^ ce) * d * (U.refocusSum x.i.val k (D.tt k) +
            (k * k * k * (1 + k * k * (D.ρ x.i.val + 1)) ^ (2 * k)) * profFloor x.i.val (U.skeleton.outputClass k)) := by
  obtain ⟨A, q, -, hg⟩ := h.gate_osc hk
  obtain ⟨B, B₁, c, c₁, r, hB0, hB1, T⟩ := D.cross_test_close (R := R) h htt h1 hρ hB H hk.le q (U.skeleton.inputClass k) κ0
  have hw : ∀ j < k, U.skeleton.outputClass j ≠ U.skeleton.inputClass k → touched U k j = 0 := fun j _ hc => by
    simp only [touched, ite_eq_right_iff, one_ne_zero, imp_false]
    exact fun hr => hc (U.causal k j hr).2
  choose G v hG hR hX using fun n => T n (D.tt k) hopp.1 (partner_first U h.simple hk hopp) (opp_classes hopp).2 A (touched U k)
    (gate U k) hg hw
  refine ⟨A * B₁, B * A, c₁, c, r, v, G, mul_nonneg hg.nonneg hB1, mul_nonneg hB0 hg.nonneg, hG, hR,
    fun x thr ε z d hd0 hz hd hm hgood hη => ?_⟩
  have hX' : |emp x (U.skeleton.inputClass k) (tag (D.tt k) (gate U k)) - pop x.i (tag (D.tt k) (gate U k))| ≤
      ∑ j ∈ range k, (thr j + ε j) + p * (B * D.ρ x.i.val ^ c * A *
        wbudget (floorSpan U (profFloor x.i.val) x.i.val) k (D.tt k) (touched U k)) * d :=
    hX x.i.val x rfl thr ε z d hz hd hm hgood hη
  have hER : 0 ≤ U.edgeRatio k x.i.val := by
    unfold Usage.edgeRatio
    positivity
  have hb := edgeRatio_budget_le hk hopp x.i.val (hρ x.i.val)
  rw [abs_mul, abs_of_nonneg hER]
  have hc0 : 0 ≤ p * (B * D.ρ x.i.val ^ c * A) * d := by
    have := hg.nonneg
    have := (zero_le_one.trans (h1 x.i.val))
    positivity
  calc _ ≤ U.edgeRatio k x.i.val * (∑ j ∈ range k, (thr j + ε j) +
        p * (B * D.ρ x.i.val ^ c * A * wbudget (floorSpan U (profFloor x.i.val) x.i.val) k (D.tt k) (touched U k)) * d) :=
        mul_le_mul_of_nonneg_left hX' hER
    _ = U.edgeRatio k x.i.val * ∑ j ∈ range k, (thr j + ε j) + p * (B * D.ρ x.i.val ^ c * A) * d *
          (U.edgeRatio k x.i.val * wbudget (floorSpan U (profFloor x.i.val) x.i.val) k (D.tt k) (touched U k)) := by ring
    _ ≤ U.edgeRatio k x.i.val * ∑ j ∈ range k, (thr j + ε j) + p * (B * D.ρ x.i.val ^ c * A) * d *
          (U.refocusSum x.i.val k (D.tt k) + (k * k * k * (1 + k * k * (D.ρ x.i.val + 1)) ^ (2 * k)) *
            profFloor x.i.val (U.skeleton.outputClass k)) := add_le_add le_rfl (mul_le_mul_of_nonneg_left hb hc0)
    _ = _ := by ring

end FitData

/-- The class read by the `i`-th test of a step: gram and fourth moment read the output class, the gate square and the
cross moment the input class, and the extra test of a Borel observable the class `c`. -/
def testClass (U : Usage C M) (c : C) (k : ℕ) : Fin 5 → C :=
  ![U.skeleton.outputClass k, U.skeleton.outputClass k, U.skeleton.inputClass k, U.skeleton.inputClass k, c]

namespace FitData

variable (D : FitData U p)

/-- The four tests of a step, with their backward chains: under the good local events at a matching parameter within
`d` of the centre, each is within `ε` times a controlled constant of its population. -/
theorem tests_close (h : Admissible U K) (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ n, 1 ≤ D.ρ n)
    (hρ : ∀ n, size U K n ≤ D.ρ n) (hB : ∀ j, 0 ≤ D.B j) (H : Population U id D.ρ K) (hk : k < K)
    (κ0 : Fin p) {Dd : ℝ} (hDd : 0 ≤ Dd) (cd : ℕ) :
    ∃ (Bt : ℝ) (ct : ℕ) (Bg : Fin 4 → ℝ) (cg : Fin 4 → ℕ) (r : Fin 4 → ℕ → ℕ)
      (v : Fin 4 → PosProfile C → ℕ → Mask p → ℕ → ℝ) (G : Fin 4 → PosProfile C → ∀ j, Row j → Jet p),
      0 ≤ Bt ∧ (∀ i, 0 ≤ Bg i) ∧
      (∀ i n, ∀ j ≤ k, POsc (Bg i * D.ρ n ^ cg i) (r i j) (v i n j) (G i n j)) ∧
      (∀ i n, ∀ j ≤ k, ∀ a' y, inside y → Reads U (testClass U D.cls k i.castSucc) fun u => G i n j u a' y) ∧
      ∀ (y : Sample U K R k) (thr ε' : Fin 4 → ℕ → ℝ) (ε d : ℝ) (z : Param p), 0 ≤ ε → 0 ≤ d →
        d ≤ ε * (Dd * D.ρ y.i.val ^ cd) → inside z → (∀ j, |z j - 1 / 2| ≤ d) → Matches D.tt D.Mn D.Sd z y →
        (∀ i, LocalGood (testClass U D.cls k i.castSucc) D.tt (G i y.i.val) (thr i) (ε' i) y) → (∀ i j, 0 ≤ thr i j + ε' i j) →
        (∀ i, i ≠ 3 → ∑ j ∈ range k, (thr i j + ε' i j) ≤ ε) →
        U.edgeRatio k y.i.val * ∑ j ∈ range k, (thr 3 j + ε' 3 j) ≤ ε * floorScale y.i (U.skeleton.outputClass k) →
        (pivot U y.i.val k = 0 → scaleHat y = 0 ∧ slopeHat y (D.tt k) = 0) →
        (U.Opp (D.tt k) k → pivot U y.i.val (D.tt k) = 0 → empiricalD y (D.tt k) = 0) →
        TestsClose y (D.tt k) (ε * (Bt * D.ρ y.i.val ^ ct)) := by
  have ht := htt k hk
  obtain ⟨Bg0, Be0, cg0, ce0, r0, v0, G0, hBg0, hBe0, hP0, hR0, hX0⟩ :=
    D.test_pkg (R := R) h htt h1 hρ hB H hk.le _ (ht.feature_classOsc h hk).sq κ0
  obtain ⟨Bg1, Be1, cg1, ce1, r1, v1, G1, hBg1, hBe1, hP1, hR1, hX1⟩ :=
    D.test_pkg (R := R) h htt h1 hρ hB H hk.le _ (ht.feature_classOsc h hk).sq.sq κ0
  obtain ⟨Bg2, Be2, cg2, ce2, r2, v2, G2, hBg2, hBe2, hP2, hR2, hX2⟩ :=
    D.test_pkg (R := R) h htt h1 hρ hB H hk.le _ (h.gate_classOsc hk).sq κ0
  obtain ⟨Bg3, Be3, cg3, ce3, r3, v3, G3, hBg3, hBe3, hP3, hR3, hX3⟩ : ∃ (Bg Be : ℝ) (cg ce : ℕ) (r : ℕ → ℕ)
      (v : PosProfile C → ℕ → Mask p → ℕ → ℝ) (G : PosProfile C → ∀ j, Row j → Jet p), 0 ≤ Bg ∧ 0 ≤ Be ∧
      (∀ n, ∀ j ≤ k, POsc (Bg * D.ρ n ^ cg) (r j) (v n j) (G n j)) ∧
      (∀ n, ∀ j ≤ k, ∀ a' y, inside y → Reads U (U.skeleton.inputClass k) fun u => G n j u a' y) ∧
      ∀ (x : Sample U K R k) (thr ε : ℕ → ℝ) (z : Param p) (d : ℝ), 0 ≤ d → inside z → (∀ j, |z j - 1 / 2| ≤ d) →
        Matches D.tt D.Mn D.Sd z x → LocalGood (U.skeleton.inputClass k) D.tt (G x.i.val) thr ε x →
        (∀ j, 0 ≤ thr j + ε j) →
        |U.edgeRatio k x.i.val * (emp x (U.skeleton.inputClass k) (tag (D.tt k) (gate U k)) -
          pop x.i (tag (D.tt k) (gate U k)))| ≤ U.edgeRatio k x.i.val * ∑ j ∈ range k, (thr j + ε j) +
          p * (Be * D.ρ x.i.val ^ ce) * d * (U.refocusSum x.i.val k (D.tt k) +
            (k * k * k * (1 + k * k * (D.ρ x.i.val + 1)) ^ (2 * k)) * profFloor x.i.val (U.skeleton.outputClass k)) := by
    rcases ht with ⟨he, -⟩ | hopp
    · refine ⟨Bg2, Be2, cg2, ce2, r2, v2, G2, hBg2, hBe2, hP2, hR2, fun x thr ε z d hd0 hz hd hm hg hη => ?_⟩
      have e0 : tag (D.tt k) (gate U k) = fun _ => 0 := by
        funext u
        simp [tag, eg, he]
      have hS : 0 ≤ ∑ j ∈ range k, (thr j + ε j) := sum_nonneg fun j _ => hη j
      have hEr : 0 ≤ U.edgeRatio k x.i.val := by
        unfold Usage.edgeRatio
        positivity
      have hf := profFloor_pos x.i.val (U.skeleton.outputClass k)
      have hr := refocus_nonneg U x.i.val k (D.tt k)
      have hr1 := h1 x.i.val
      have hBe := hBe2
      have e1 : emp x (U.skeleton.inputClass k) (fun _ : Row k => (0 : ℝ)) = 0 := by simp [emp, winAvg]
      have e2 : pop x.i (fun _ : Row k => (0 : ℝ)) = 0 := by simp [pop]
      rw [e0, e1, e2, sub_zero, mul_zero, abs_zero]
      exact add_nonneg (mul_nonneg hEr hS) (by positivity)
    · exact D.cross_pkg (R := R) h htt h1 hρ hB H hk hopp κ0
  obtain ⟨Bs, hBsd⟩ : ∃ Bs : ℝ, Bs = Be0 + Be1 + Be2 + Be3 := ⟨_, rfl⟩
  obtain ⟨cs, hcsd⟩ : ∃ cs : ℕ, cs = ce0 + ce1 + ce2 + ce3 := ⟨_, rfl⟩
  obtain ⟨K1, hK1d⟩ : ∃ K1 : ℝ, K1 = (k : ℝ) * k * k * (1 + 2 * k * k) ^ (2 * k) := ⟨_, rfl⟩
  have hK1 : 0 ≤ K1 := by
    rw [hK1d]
    positivity
  have hBs0 : 0 ≤ Bs := by linarith
  have hP : (0 : ℝ) ≤ p := Nat.cast_nonneg p
  refine ⟨1 + p * Bs * Dd * (1 + K1), cs + cd + 2 * k, ![Bg0, Bg1, Bg2, Bg3], ![cg0, cg1, cg2, cg3],
    ![r0, r1, r2, r3], ![v0, v1, v2, v3], ![G0, G1, G2, G3], by positivity, ?_, ?_, ?_, ?_⟩
  · intro i
    fin_cases i
    exacts [hBg0, hBg1, hBg2, hBg3]
  · intro i n
    fin_cases i
    exacts [hP0 n, hP1 n, hP2 n, hP3 n]
  · intro i n
    fin_cases i
    exacts [hR0 n, hR1 n, hR2 n, hR3 n]
  intro y thr ε' ε d z hε hd0 hd hz hdz hm hgood hη hSm hSc hdead1 hdead2
  have hρ1 := h1 y.i.val
  have hBt : ε * ((1 + p * Bs * Dd) * D.ρ y.i.val ^ (cs + cd)) ≤
      ε * ((1 + p * Bs * Dd * (1 + K1)) * D.ρ y.i.val ^ (cs + cd + 2 * k)) := by
    refine mul_le_mul_of_nonneg_left ?_ hε
    refine mul_le_mul ?_ (pow_le_pow_right₀ hρ1 (by omega)) (by positivity) (by positivity)
    nlinarith [mul_nonneg (mul_nonneg (mul_nonneg hP hBs0) hDd) hK1]
  refine ⟨?_, ?_, ?_, ?_, hdead1, hdead2⟩
  · exact (hX0 y (thr 0) (ε' 0) z d hz hdz hm (hgood 0) (hη 0)).trans ((err_le hρ1 hP hBe0 hDd hε hd
      (hSm 0 (by decide)) (by linarith) (by omega)).trans hBt)
  · exact (hX1 y (thr 1) (ε' 1) z d hz hdz hm (hgood 1) (hη 1)).trans ((err_le hρ1 hP hBe1 hDd hε hd
      (hSm 1 (by decide)) (by linarith) (by omega)).trans hBt)
  · exact (hX2 y (thr 2) (ε' 2) z d hz hdz hm (hgood 2) (hη 2)).trans ((err_le hρ1 hP hBe2 hDd hε hd
      (hSm 2 (by decide)) (by linarith) (by omega)).trans hBt)
  · refine (hX3 y (thr 3) (ε' 3) z d hd0 hz hdz hm (hgood 3) (hη 3)).trans ?_
    exact cross_err (f := floorScale y.i (U.skeleton.outputClass k)) hρ1 hP hBe3 hDd hε hd
      (refocus_nonneg U y.i.val k (D.tt k)) (floor_pos _ _).le hSc (by linarith) (by omega) hK1
      (hK1d ▸ budget_poly hρ1 k) (by positivity)

/-- The fit data with other slope-cube constants. -/
def withB (B' : ℕ → ℝ) (c' : ℕ → ℕ) : FitData U p := { D with B := B', c := c' }

/-- The controlled constants of the chain of the extra Borel test. -/
structure SlotBounds where
  Bg : ℝ
  cg : ℕ
  r : ℕ → ℕ
  g_nonneg : 0 ≤ Bg

/-- The chain of the extra Borel test of step `k`, read class `c`: controlled constants, jets and read class. -/
structure Slot (U : Usage C M) (p : ℕ) (ρ : PosProfile C → ℝ) (c : C) (k : ℕ) extends SlotBounds where
  G : PosProfile C → ∀ j, Row j → Jet p
  fam : ∀ n, ∀ j ≤ k, PFam (Bg * ρ n ^ cg) (r j) (G n j)
  reads : ∀ n, ∀ j ≤ k, ∀ a' y, inside y → Reads U c fun u => G n j u a' y

/-- The zero chain. -/
def Slot.zero (U : Usage C M) (p : ℕ) (ρ : PosProfile C → ℝ) (c : C) (k : ℕ) : Slot U p ρ c k where
  Bg := 0
  cg := 0
  r := fun _ => 0
  G := fun _ _ _ => constJ 0
  g_nonneg := le_rfl
  fam _ _ _ := by
    simp only [zero_mul]
    exact ⟨le_rfl, fun _ => measurable_const, fun _ => JReg.constJ (p := p) 0, fun _ _ _ _ => by simp [constJ]⟩
  reads _ _ _ _ _ _ _ _ _ := rfl

/-- The controlled constants of the four tests of a step and of one extra Borel test. -/
structure PkgBounds where
  Bsm : ℝ
  csm : ℕ
  Bg : Fin 5 → ℝ
  cg : Fin 5 → ℕ
  r : Fin 5 → ℕ → ℕ
  sm_nonneg : 0 ≤ Bsm
  g_nonneg : ∀ i, 0 ≤ Bg i

/-- The constants of four tests with the given constants of the fifth. -/
def PkgBounds.snoc (Bsm : ℝ) (csm : ℕ) (hsm : 0 ≤ Bsm) (Bg : Fin 4 → ℝ) (cg : Fin 4 → ℕ) (r : Fin 4 → ℕ → ℕ)
    (hg : ∀ i, 0 ≤ Bg i) (b : SlotBounds) : PkgBounds where
  Bsm := Bsm
  csm := csm
  Bg := Fin.snoc Bg b.Bg
  cg := Fin.snoc cg b.cg
  r := Fin.snoc r b.r
  sm_nonneg := hsm
  g_nonneg i := by
    cases i using Fin.lastCases with
    | last =>
      show (0 : ℝ) ≤ Fin.snoc (α := fun _ => ℝ) Bg b.Bg (Fin.last 4)
      rw [Fin.snoc_last]
      exact b.g_nonneg
    | cast i => simpa using hg i

/-- The constants of the package with zero oscillating chains. -/
def PkgBounds.ofSlot (b : SlotBounds) : PkgBounds :=
  PkgBounds.snoc 0 0 le_rfl (fun _ => 0) (fun _ => 0) (fun _ _ => 0) (fun _ => le_rfl) b

instance : Inhabited PkgBounds := ⟨PkgBounds.ofSlot ⟨0, 0, fun _ => 0, le_rfl⟩⟩

/-- The backward chains of the four tests of step `k` and of one extra Borel test of the class `c`: their controlled
constants, jets and read classes. -/
structure ChainPkg (U : Usage C M) (p : ℕ) (ρ : PosProfile C → ℝ) (c : C) (k : ℕ) extends PkgBounds where
  G : Fin 5 → PosProfile C → ∀ j, Row j → Jet p
  fam : ∀ i n, ∀ j ≤ k, PFam (Bg i * ρ n ^ cg i) (r i j) (G i n j)
  reads : ∀ i n, ∀ j ≤ k, ∀ a' y, inside y → Reads U (testClass U c k i) fun u => G i n j u a' y

/-- Under a smallness bound, the record of the prefix and the good events of the four chains give the record of the
step with constants `Bk`, `ck`. -/
def ChainPkg.Claims (D : FitData U p) (P : ChainPkg U p D.ρ D.cls k) (K : ℕ) (R : WithTop ℝ) (Bk : ℝ) (ck : ℕ) : Prop :=
  ∀ (y : Sample U K R k) (thr ε' : Fin 5 → ℕ → ℝ) (ε : ℝ), 0 ≤ ε → ε * (P.Bsm * D.ρ y.i.val ^ P.csm) ≤ 1 →
    Record D.B D.c ε (D.ρ y.i.val) D.tt y → DeadFit D.tt y →
    (∀ i : Fin 4, LocalGood (testClass U D.cls k i.castSucc) D.tt (P.G i.castSucc y.i.val) (thr i.castSucc)
      (ε' i.castSucc) y) → (∀ i : Fin 4, ∀ j, 0 ≤ thr i.castSucc j + ε' i.castSucc j) →
    (∀ i : Fin 4, i ≠ 3 → ∑ j ∈ range k, (thr i.castSucc j + ε' i.castSucc j) ≤ ε) →
    U.edgeRatio k y.i.val * ∑ j ∈ range k, (thr 3 j + ε' 3 j) ≤ ε * floorScale y.i (U.skeleton.outputClass k) →
    (pivot U y.i.val k = 0 → scaleHat y = 0 ∧ slopeHat y (D.tt k) = 0) →
    (U.Opp (D.tt k) k → pivot U y.i.val (D.tt k) = 0 → empiricalD y (D.tt k) = 0) →
    StepRecord Bk ck ε (D.ρ y.i.val) (D.tt k) y

/-- The package of four oscillating chains with the given fifth chain. -/
def ChainPkg.ofFour {ρ : PosProfile C → ℝ} {c : C} (Bsm : ℝ) (csm : ℕ) (hsm : 0 ≤ Bsm) (Bg : Fin 4 → ℝ) (cg : Fin 4 → ℕ)
    (r : Fin 4 → ℕ → ℕ) (v : Fin 4 → PosProfile C → ℕ → Mask p → ℕ → ℝ) (G : Fin 4 → PosProfile C → ∀ j, Row j → Jet p)
    (hg : ∀ i, 0 ≤ Bg i) (hP : ∀ i n, ∀ j ≤ k, POsc (Bg i * ρ n ^ cg i) (r i j) (v i n j) (G i n j))
    (hR : ∀ i n, ∀ j ≤ k, ∀ a' y, inside y → Reads U (testClass U c k i.castSucc) fun u => G i n j u a' y)
    (S : Slot U p ρ c k) : ChainPkg U p ρ c k where
  toPkgBounds := PkgBounds.snoc Bsm csm hsm Bg cg r hg S.toSlotBounds
  G := Fin.snoc (α := fun _ => PosProfile C → ∀ j, Row j → Jet p) G S.G
  fam i n j hj := by
    cases i using Fin.lastCases with
    | last => simpa only [PkgBounds.snoc, Fin.snoc_last] using S.fam n j hj
    | cast i => simpa [PkgBounds.snoc] using (hP i n j hj).toPFam
  reads i n j hj a' y hy := by
    cases i using Fin.lastCases with
    | last =>
      have e : testClass U c k (Fin.last 4) = c := rfl
      simp only [Fin.snoc_last, e]
      exact S.reads n j hj a' y hy
    | cast i => simpa using hR i n j hj a' y hy

/-- The zero family is a parametrised oscillation of amplitude zero. -/
lemma POsc.zero {A : ℝ} {q : ℕ} {k : ℕ} (hA : A = 0) :
    POsc A q (fun _ _ => 0) fun (_ : Row k) => (constJ 0 : Jet p) where
  nonneg := hA ▸ le_rfl
  weights _ _ := le_rfl
  mono _ _ _ _ := le_rfl
  meas a := by
    by_cases ha : a = base p
    · simp only [constJ, ha, if_true]
      exact measurable_const
    · simp only [constJ, ha, if_false]
      exact measurable_const
  reg _ := JReg.constJ 0
  growth u a x _ := by
    simp only [constJ, hA, zero_mul]
    split_ifs <;> simp
  osc j _ u v _ a x _ := by
    simp only [constJ, hA, zero_mul]
    split_ifs <;> simp

/-- The package with zero oscillating chains and the given fifth chain. -/
def ChainPkg.ofSlot {ρ : PosProfile C → ℝ} {c : C} (S : Slot U p ρ c k) : ChainPkg U p ρ c k :=
  ChainPkg.ofFour 0 0 le_rfl (fun _ => 0) (fun _ => 0) (fun _ _ => 0) (fun _ _ _ _ _ => 0) (fun _ _ _ _ => constJ 0)
    (fun _ => le_rfl) (fun i n j hj => by
      simp only [zero_mul]
      exact POsc.zero rfl) (fun _ _ _ _ _ _ _ _ _ _ => rfl) S

/-- The statement of one step of the induction: for every fifth chain of the given constants, chains of the given
constants whose good events give the step record. -/
def StepClaim (K : ℕ) (R : WithTop ℝ) (k : ℕ) (b : SlotBounds) (Q : PkgBounds) (Bk : ℝ) (ck : ℕ) : Prop :=
  ∀ S : Slot U p D.ρ D.cls k, S.toSlotBounds = b →
    ∃ P : ChainPkg U p D.ρ D.cls k, P.toPkgBounds = Q ∧ P.G (Fin.last 4) = S.G ∧ P.Claims D K R Bk ck

/-- The step claim only reads the slope-cube constants of the earlier steps. -/
lemma StepClaim.congr {B B' : ℕ → ℝ} {c c' : ℕ → ℕ} {k : ℕ} {b : SlotBounds} {Q : PkgBounds} {Bk : ℝ} {ck : ℕ}
    (hBc : ∀ j < k, B' j = B j ∧ c' j = c j) (hE : (D.withB B c).StepClaim K R k b Q Bk ck) :
    (D.withB B' c').StepClaim K R k b Q Bk ck := fun S hS => by
  obtain ⟨P, hQ, hP, T⟩ := hE S hS
  exact ⟨P, hQ, hP, fun y thr ε' ε hε hsm hrec hdf hgood hη hS hSc hd1 hd2 =>
    T y thr ε' ε hε hsm (hrec.congr y fun j hj => hBc j hj) hdf hgood hη hS hSc hd1 hd2⟩

/-- One step of the induction: constants fixed by the earlier steps and the step claim they give. -/
theorem step_stmt (h : Admissible U K) (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ n, 1 ≤ D.ρ n)
    (hρ : ∀ n, size U K n ≤ D.ρ n) (hB : ∀ j, 0 < D.B j) (H : Population U id D.ρ K)
    (hκ : ∀ j < K, ∀ j' < K, D.κ j = D.κ j' → j = j') (hκ' : ∀ j < K, ∀ j' < K, D.κ' j = D.κ' j' → j = j')
    (hκκ' : ∀ j < K, ∀ j' < K, D.κ j ≠ D.κ' j') (hk : k < K) (b : SlotBounds) :
    ∃ (Bk : ℝ) (ck : ℕ) (Q : PkgBounds), 0 < Bk ∧ D.StepClaim K R k b Q Bk ck := by
  set Dd : ℝ := 1 + ∑ j ∈ range k, D.B j with hDd
  set cd : ℕ := 1 + ∑ j ∈ range k, D.c j with hcd
  have hDd1 : 1 ≤ Dd := by
    have := sum_nonneg fun j (_ : j ∈ range k) => (hB j).le
    linarith
  obtain ⟨Bt, ct, Bg, cg, r, v, G, hBt, hBg, hP, hR, T⟩ := D.tests_close (R := R) h htt h1 hρ (fun j => (hB j).le) H hk
    (D.κ 0) (zero_le_one.trans hDd1) cd
  obtain ⟨Bk, ck, hBk, Hs⟩ := step_record_close (R := R) h hk (htt k hk) h1 hρ hBt ct
  refine ⟨Bk, ck, PkgBounds.snoc (2 * Bt + 2 * Dd) (ct + cd + 1) (by linarith) Bg cg r hBg b, hBk, fun S hSb => ?_⟩
  refine ⟨ChainPkg.ofFour (2 * Bt + 2 * Dd) (ct + cd + 1) (by linarith) Bg cg r v G hBg hP hR S, by simp [ChainPkg.ofFour, hSb],
    by simp only [ChainPkg.ofFour, Fin.snoc_last], fun y thr ε' ε hε hsm hrec hdf hgood hη hS hSc hd1 hd2 => ?_⟩
  have hρ1 := h1 y.i.val
  have hρ0 : 0 < D.ρ y.i.val := zero_lt_one.trans_le hρ1
  have hsm' : ε * (2 * Bt * D.ρ y.i.val ^ (ct + 1)) ≤ 1 := by
    refine le_trans (mul_le_mul_of_nonneg_left ?_ hε) hsm
    show 2 * Bt * D.ρ y.i.val ^ (ct + 1) ≤ (2 * Bt + 2 * Dd) * D.ρ y.i.val ^ (ct + cd + 1)
    have := pow_le_pow_right₀ hρ1 (show ct + 1 ≤ ct + cd + 1 by omega)
    nlinarith [mul_nonneg hBt (sub_nonneg.mpr this), mul_nonneg (zero_le_one.trans hDd1) (sub_nonneg.mpr this),
      pow_nonneg hρ0.le (ct + 1), pow_nonneg hρ0.le (ct + cd + 1)]
  have hρcd : 1 ≤ D.ρ y.i.val ^ cd := one_le_pow₀ hρ1
  have hDρ : 1 ≤ Dd * D.ρ y.i.val ^ cd := one_le_mul_of_one_le_of_one_le hDd1 hρcd
  have hd0 : 0 ≤ ε * (Dd * D.ρ y.i.val ^ cd) := by positivity
  have hdle : ε * (Dd * D.ρ y.i.val ^ cd) ≤ 1 / 2 := by
    have hsm0 : ε * ((2 * Bt + 2 * Dd) * D.ρ y.i.val ^ (ct + cd + 1)) ≤ 1 := hsm
    have := mul_le_mul_of_nonneg_left (mono_pow hρ1 (a := cd) (c := ct + cd + 1) (b := 2 * Dd) (B := 2 * Bt + 2 * Dd)
      (by linarith) (by linarith) (by omega)) hε
    nlinarith
  have hdl : ε / 2 ≤ ε * (Dd * D.ρ y.i.val ^ cd) := by nlinarith
  have hd2' : ∀ j < k, D.B j * D.ρ y.i.val ^ D.c j * ε * D.ρ y.i.val ≤ ε * (Dd * D.ρ y.i.val ^ cd) := by
    intro j hj
    have hBj : D.B j ≤ Dd := by
      have := single_le_sum (f := D.B) (fun i _ => (hB i).le) (mem_range.mpr hj)
      linarith
    have hcj : D.c j + 1 ≤ cd := by
      have := single_le_sum (f := D.c) (fun i _ => Nat.zero_le _) (mem_range.mpr hj)
      omega
    calc D.B j * D.ρ y.i.val ^ D.c j * ε * D.ρ y.i.val = ε * (D.B j * D.ρ y.i.val ^ (D.c j + 1)) := by ring
      _ ≤ ε * (Dd * D.ρ y.i.val ^ cd) := mul_le_mul_of_nonneg_left (mono_pow hρ1 (hB j).le hBj hcj) hε
  obtain ⟨z, hin, hz, hm⟩ := D.exists_param h hB y.i.val hρ1 (hρ _) hκ hκ' hκκ' hε hdl hdle y rfl hk.le hd2' hrec hdf
  have TC := T y (fun i => thr i.castSucc) (fun i => ε' i.castSucc) ε _ z hε hd0 le_rfl hin hz hm
    (fun i => by simpa [ChainPkg.ofFour] using hgood i) hη hS hSc hd1 hd2
  have e : D.ρ y.i.val * (ε * (Bt * D.ρ y.i.val ^ ct)) * 2 = ε * (2 * Bt * D.ρ y.i.val ^ (ct + 1)) := by ring
  exact Hs y ε hε (by linarith) TC

/-- Constants for the first `n` steps, each step claim holding at the constants of the earlier ones. -/
theorem exists_consts (h : Admissible U K) (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ n, 1 ≤ D.ρ n)
    (hρ : ∀ n, size U K n ≤ D.ρ n) (H : Population U id D.ρ K)
    (hκ : ∀ j < K, ∀ j' < K, D.κ j = D.κ j' → j = j') (hκ' : ∀ j < K, ∀ j' < K, D.κ' j = D.κ' j' → j = j')
    (hκκ' : ∀ j < K, ∀ j' < K, D.κ j ≠ D.κ' j') (b : ℕ → SlotBounds) :
    ∀ n ≤ K, ∃ (B : ℕ → ℝ) (c : ℕ → ℕ) (Q : ℕ → PkgBounds), (∀ j, 0 < B j) ∧
      ∀ k < n, (D.withB B c).StepClaim K R k (b k) (Q k) (B k) (c k) := by
  intro n
  induction n with
  | zero =>
    exact fun _ => ⟨fun _ => 1, fun _ => 0, fun _ => default, fun _ => one_pos, fun k hk => absurd hk (Nat.not_lt_zero k)⟩
  | succ n ih =>
    intro hn
    obtain ⟨B, c, Q, hB, hS⟩ := ih (Nat.le_of_succ_le hn)
    obtain ⟨Bk, ck, Qk, hBk, hC⟩ := (D.withB B c).step_stmt (R := R) h htt h1 hρ hB H hκ hκ' hκκ' hn (b n)
    refine ⟨Function.update B n Bk, Function.update c n ck, Function.update Q n Qk, fun j => ?_, fun k hk => ?_⟩
    · by_cases hj : j = n
      · subst hj
        simpa using hBk
      · rw [Function.update_of_ne hj]
        exact hB j
    · have hold (j : ℕ) (hj : j < n) : (D.withB (Function.update B n Bk) (Function.update c n ck)).B j = B j ∧
          (D.withB (Function.update B n Bk) (Function.update c n ck)).c j = c j :=
        ⟨Function.update_of_ne hj.ne _ _, Function.update_of_ne hj.ne _ _⟩
      rcases Nat.lt_succ_iff_lt_or_eq.mp hk with hk | rfl
      · have e1 : Function.update B n Bk k = B k := Function.update_of_ne hk.ne _ _
        have e2 : Function.update c n ck k = c k := Function.update_of_ne hk.ne _ _
        have e3 : Function.update Q n Qk k = Q k := Function.update_of_ne hk.ne _ _
        rw [e1, e2, e3]
        exact StepClaim.congr D (fun j hj => hold j (hj.trans hk)) (hS k hk)
      · simp only [Function.update_self]
        exact StepClaim.congr D (fun j hj => hold j hj) hC

end FitData

end TensorEngine.DyckTracking
