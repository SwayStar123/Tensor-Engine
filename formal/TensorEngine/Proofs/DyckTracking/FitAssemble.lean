/- P483 §14.1: the induction record of one step from the closeness of its tests, and the four tests of a step with their
   backward chains. The empirical Gram, fourth moment, gate square and tagged cross moment are within `Q` of their
   populations, and the fitted slope and scale then have relative error `ε` under the smallness `ρ Q ≤ 1/2`. -/
import TensorEngine.Proofs.DyckTracking.FitArith
import TensorEngine.Proofs.DyckTracking.FitRecord

open MeasureTheory Finset Real

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k p : ℕ} {R : WithTop ℝ} {U : Usage C M L}

local notation "outC" => U.skeleton.outputClass k
local notation "inC" => U.skeleton.inputClass k

/-- The empirical Gram, fourth moment, gate square and tagged cross moment of one step, at the sample's scalars, are within
`Q` of their populations at the population scalars (the cross moment after the Stein factor, within `Q` of the span),
and a dead pivot has exactly zero fit. -/
structure TestsClose (y : Sample U K R k) (t : ℕ) (Q : ℝ) : Prop where
  gram : |empiricalD y t - pop y.i fun u => feature U k t (thetaStar U y.i.val k) u ^ 2| ≤ Q
  fourth : |emp y outC (fun u => (feature U k t (thetaHat y) u ^ 2) ^ 2) -
    pop y.i fun u => (feature U k t (thetaStar U y.i.val k) u ^ 2) ^ 2| ≤ Q
  scale : |emp y inC (fun u => gate U k u (thetaHat y) ^ 2) - pop y.i fun u => gate U k u (thetaStar U y.i.val k) ^ 2| ≤ Q
  cross : |U.edgeRatio k y.i.val * (emp y inC (tag t fun u => gate U k u (thetaHat y)) -
    pop y.i (tag t fun u => gate U k u (thetaStar U y.i.val k)))| ≤ Q * span y.i k t
  dead_gate : pivot U y.i.val k = 0 → scaleHat y = 0 ∧ slopeHat y t = 0
  dead_feature : U.Opp t k → pivot U y.i.val t = 0 → empiricalD y t = 0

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
    have hD := T.gram
    rw [opp_gram hopp h hk y.i] at hD
    have hs : pivot U y.i.val t * slope U k t y.i.val =
        U.edgeRatio k y.i.val * pop y.i (tag t fun u => gate U k u (thetaStar U y.i.val k)) := by
      rw [hsT]
      exact (h.regression y.i.val hk hopp).2 hP
    have hn : |U.edgeRatio k y.i.val * emp y inC (tag t fun u => gate U k u (thetaHat y)) -
        U.edgeRatio k y.i.val * pop y.i (tag t fun u => gate U k u (thetaStar U y.i.val k))| ≤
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

/-- The record of one step from the closeness of its tests, with the constants fixed before the sample and `ε`. -/
theorem step_record_close (h : Admissible U K) {t : ℕ} (hk : k < K) (ht : Link U k t) {ρ : PosProfile C → ℝ}
    (hbr : ∀ j < K, Branched U id ρ j) (hθ : ∀ j < K, Ctl ρ fun n => ‖thetaStar U n j‖) (h1 : ∀ n, 1 ≤ ρ n)
    (hsz : ∀ n, size U K n ≤ ρ n) {Bt : ℝ} (hBt : 0 ≤ Bt) (ct : ℕ) :
    ∃ (B : ℝ) (c : ℕ), 0 < B ∧ ∀ (y : Sample U K R k) (ε : ℝ), 0 ≤ ε →
      ρ y.i.val * (ε * (Bt * ρ y.i.val ^ ct)) ≤ 1 / 2 →
      TestsClose y t (ε * (Bt * ρ y.i.val ^ ct)) → StepRecord B c ε (ρ y.i.val) t y := by
  have Hk := dyck_population (N := id) h hbr hk.le fun n => (size_mono hk.le).trans (hsz n)
  have Hk1 := dyck_population (N := id) h hbr (Nat.succ_le_of_lt hk) fun n =>
    (size_mono (Nat.succ_le_of_lt hk)).trans (hsz n)
  obtain ⟨Bp, cp, hBp, hpv⟩ := (Hk1.pivots k (Nat.lt_succ_self k)).2
  obtain ⟨Af, df, ef, hAf, -, hof⟩ := ht.feature_osc h hk
  obtain ⟨Be4, ce4, hBe4, hE4⟩ := (ctl_amp h1 (hθ k hk) Af ef).pow h1 4
  obtain ⟨Bm4, cm4, hBm4, hm4⟩ := Hk.regular.moments (df * 4)
  obtain ⟨Bs, cs, hBs, hsl⟩ := slope_ctl Hk1 (Nat.lt_succ_self k) ht
  have h1' : 0 ≤ Be4 * Bm4 := mul_nonneg hBe4 hBm4
  have h2' : 0 ≤ Bt * (1 + Bs) := mul_nonneg hBt (by linarith)
  have h3' : 0 ≤ Bt * Bs := mul_nonneg hBt hBs
  set B : ℝ := 3 + Bt + Be4 * Bm4 + Bp + 2 * Bs + 2 * (Bt * (1 + Bs)) with hB
  set c : ℕ := ct + (ce4 + cm4) + cp + cs + 1 with hc
  have hBt' : Bt ≤ B := by linarith
  have hB4 : Be4 * Bm4 + 1 ≤ B := by linarith
  have hBp' : Bp + 2 ≤ B := by linarith
  have hB2 : 2 ≤ B := by linarith
  have hBsl : 2 * (Bt * (1 + Bs)) ≤ B := by linarith
  have hBs' : 2 * Bs + 2 ≤ B := by linarith
  refine ⟨B, c, by linarith, fun y ε hε hsm T => ?_⟩
  have hρ := h1 y.i.val
  have hpop4 : pop y.i (fun u => (feature U k t (thetaStar U y.i.val k) u ^ 2) ^ 2) ≤
      Be4 * Bm4 * ρ y.i.val ^ (ce4 + cm4) := by
    have hb : ∀ u, (feature U k t (thetaStar U y.i.val k) u ^ 2) ^ 2 ≤
        (Af * (2 + ‖thetaStar U y.i.val k‖) ^ ef) ^ 4 * (1 + ‖u‖) ^ (df * 4) := fun u => by
      calc _ = |feature U k t (thetaStar U y.i.val k) u| ^ 4 := by
            rw [← pow_mul, ← abs_pow, abs_of_nonneg (by positivity)]
        _ ≤ (Af * (2 + ‖thetaStar U y.i.val k‖) ^ ef * (1 + ‖u‖) ^ df) ^ 4 :=
            pow_le_pow_left₀ (abs_nonneg _) ((hof (thetaStar U y.i.val k)).growth u) 4
        _ = _ := by rw [mul_pow, ← pow_mul]
    calc _ ≤ (Af * (2 + ‖thetaStar U y.i.val k‖) ^ ef) ^ 4 * ∫ u, (1 + ‖u‖) ^ (df * 4) ∂lawsAt U id k y.i.val :=
          integral_le_moment (Hk.regular.poly y.i.val) (fun u => by positivity) hb
      _ ≤ (Be4 * ρ y.i.val ^ ce4) * (Bm4 * ρ y.i.val ^ cm4) :=
          mul_le_mul ((le_abs_self _).trans (hE4 y.i.val)) ((le_abs_self _).trans (hm4 y.i.val))
            (integral_nonneg fun u => by positivity) (by positivity)
      _ = _ := by
          rw [pow_add]
          ring
  have hpiv : pivot U y.i.val k ≤ Bp * ρ y.i.val ^ cp := (le_abs_self _).trans (hpv y.i.val)
  have hE0 : 0 ≤ emp y inC (fun u => gate U k u (thetaHat y) ^ 2) := emp_square y _ _
  have hsc : scaleHat y ^ 2 = emp y inC (fun u => gate U k u (thetaHat y) ^ 2) := sq_sqrt hE0
  have hpk : pop y.i (fun u => gate U k u (thetaStar U y.i.val k) ^ 2) = pivot U y.i.val k :=
    (h.simple.pivot_eq y.i.val hk).symm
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
  have := moment_bound hρ (mul_nonneg hBe4 hBm4) hB4 (show ce4 + cm4 ≤ c by omega)
  linarith [(abs_le.mp T.fourth).2]

/-- The tests of a step: the four oscillating ones, then one slot per scalar and one for the observable. -/
abbrev TestIdx (L : ℕ) := Fin (4 + (L + 1))

/-- The tagged cross moment among the tests. -/
abbrev tagged (L : ℕ) : TestIdx L := (3 : Fin 4).castAdd (L + 1)

/-- The class read by slot `x` of step `k`: the moment class of the scalar `x` executed at `k`, the class `c` of the
observable at the last slot and elsewhere. -/
def slotClass (U : Usage C M L) (c : C) (k : ℕ) : Fin (L + 1) → C :=
  Fin.lastCases c fun ℓ => if U.skeleton.time ℓ = k then U.skeleton.momentClass ℓ else c

@[simp] lemma slotClass_last (U : Usage C M L) (c : C) (k : ℕ) : slotClass U c k (Fin.last L) = c := by
  simp [slotClass]

/-- The class read by the `i`-th test of a step: gram and fourth moment read the output class, the gate square and the
cross moment the input class, and the slots their `slotClass`. -/
def testClass (U : Usage C M L) (c : C) (k : ℕ) : TestIdx L → C :=
  Fin.append ![U.skeleton.outputClass k, U.skeleton.outputClass k, U.skeleton.inputClass k, U.skeleton.inputClass k]
    (slotClass U c k)

@[simp] lemma testClass_castAdd (U : Usage C M L) (c : C) (k : ℕ) (i : Fin 4) :
    testClass U c k (i.castAdd (L + 1)) =
      ![U.skeleton.outputClass k, U.skeleton.outputClass k, U.skeleton.inputClass k, U.skeleton.inputClass k] i :=
  Fin.append_left _ _ i

@[simp] lemma testClass_natAdd (U : Usage C M L) (c : C) (k : ℕ) (x : Fin (L + 1)) :
    testClass U c k (x.natAdd 4) = slotClass U c k x :=
  Fin.append_right _ _ x

/-- A backward chain of a test reading the class `c`: controlled constants, jets and read class. -/
structure TestChain (U : Usage C M L) (p : ℕ) (ρ : PosProfile C → ℝ) (c : C) (k : ℕ) where
  Bg : ℝ
  Be : ℝ
  cg : ℕ
  ce : ℕ
  r : ℕ → ℕ
  v : PosProfile C → ℕ → Mask p → ℕ → ℝ
  G : PosProfile C → ∀ j, Row j → Jet p
  Bg_nonneg : 0 ≤ Bg
  Be_nonneg : 0 ≤ Be
  osc : ∀ n, ∀ j ≤ k, POsc (Bg * ρ n ^ cg) (r j) (v n j) (G n j)
  reads : ∀ n, ∀ j ≤ k, ∀ a' y, inside y → Reads U c fun u => G n j u a' y

omit [Fintype C] [DecidableEq C] [Nonempty C] in
/-- A gate coordinate read by step `k` is of its input class, so the gate's weights vanish off that class. -/
lemma touched_gate_class {j : ℕ} (hc : U.skeleton.outputClass j ≠ U.skeleton.inputClass k) : touched U k j = 0 := by
  simp only [touched, ite_eq_right_iff, one_ne_zero, imp_false]
  exact fun hr => hc (U.causal k j hr).2

namespace FitData

variable (D : FitData U p)

/-- The tagged cross moment of a return, through the chain `T`: at a matching parameter within `d` of the centre, under
the good local events, it is within the summed local errors and `d` times the read-path budget after the Stein factor. -/
def CrossClose (K : ℕ) (R : WithTop ℝ) (k : ℕ) (T : TestChain U p D.ρ (U.skeleton.inputClass k) k) : Prop :=
  ∀ (x : Sample U K R k) (thr ε : ℕ → ℝ) (z : Param p) (d : ℝ), 0 ≤ d → inside z → (∀ j, |z j - 1 / 2| ≤ d) →
    D.AtTheta x z → Matches D.tt D.Mn D.Sd z x → LocalGood (U.skeleton.inputClass k) D.tt (T.G x.i.val) thr ε x →
    (∀ j, 0 ≤ thr j + ε j) →
    |U.edgeRatio k x.i.val * (emp x (U.skeleton.inputClass k) (tag (D.tt k) fun u => gate U k u (thetaHat x)) -
      pop x.i (tag (D.tt k) fun u => gate U k u (thetaStar U x.i.val k)))| ≤
      U.edgeRatio k x.i.val * ∑ j ∈ range k, (thr j + ε j) +
      p * (T.Be * D.ρ x.i.val ^ T.ce) * d * (U.refocusSum x.i.val k (D.tt k) +
        (k * k * k * (1 + k * k * (D.ρ x.i.val + 1)) ^ (2 * k)) * profFloor x.i.val (U.skeleton.outputClass k))

/-- The feature jet of step `k` is a parametrised oscillation whose weights vanish off the output class of its step. -/
lemma feat_posc (hJ : D.Jets K) (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ n, 1 ≤ D.ρ n)
    (hθ : ∀ j < K, Ctl D.ρ fun n => ‖thetaStar U n j‖) (hk : k < K) :
    ∃ (V : PosProfile C → ℝ) (q : ℕ) (w : ℕ → ℝ), Ctl D.ρ V ∧ (∀ n, POsc (V n) q (fun _ => w) (D.featJ k n)) ∧
      ∀ j < k, U.skeleton.outputClass j ≠ U.skeleton.outputClass k → w j = 0 := by
  by_cases he : D.tt k = k
  · refine ⟨fun _ => 0, 0, fun _ => 0, Ctl.const D.ρ 0, fun n => ?_, fun _ _ _ => rfl⟩
    have : D.featJ k n = 0 := funext fun u => funext fun a => funext fun x => D.featJ_zero hJ hk he n u a x
    rw [this]
    exact POsc.zero (fun _ _ => le_rfl) fun _ _ _ _ => le_rfl
  · obtain ⟨V, q, -, hV, hP⟩ := D.hjet hJ h1 hθ k hk
    have ho : U.Opp (D.tt k) k := (htt k hk).resolve_left fun h' => he h'.1
    refine ⟨V, q, touched U (D.tt k), hV, hP, fun j _ hc => ?_⟩
    simp only [touched, ite_eq_right_iff, one_ne_zero, imp_false]
    exact fun hr => hc ((U.causal (D.tt k) j hr).2.trans (opp_classes ho).1)

/-- The gate jet of step `k` is a parametrised oscillation with controlled amplitude whose cube value is the gate at the
box point. -/
lemma gate_posc (hJ : D.Jets K) (h : Admissible U K) (h1 : ∀ n, 1 ≤ D.ρ n)
    (hθ : ∀ j < K, Ctl D.ρ fun n => ‖thetaStar U n j‖) (hk : k < K) :
    ∃ (Γ : Row k → Mask L → Row L → ℝ) (V : PosProfile C → ℝ) (q : ℕ), Ctl D.ρ V ∧
      (∀ n, POsc (V n) q (fun _ => touched U k) (D.pulled k n Γ)) ∧
      ∀ n u z, D.pulled k n Γ u (base p) z = gate U k u (D.thz k n z) := by
  obtain ⟨Γ, A, d, e, -, -, hT, hS⟩ := h.gate_tjet hk
  obtain ⟨V, hV, hP⟩ := D.pulled_posc hJ h1 hT hS (hθ k hk)
  exact ⟨Γ, V, d, hV, hP, fun n u z => by
    rw [pulled_base]
    exact congrFun ((hT 0 1 one_pos le_rfl).at_base u) _⟩

/-- A test with a θ-jet, at the sample's scalars against the population scalars, through its backward chain: closeness at
a matching parameter near the cube centre. -/
theorem test_pkg (hJ : D.Jets K) (hθ : ∀ j < K, Ctl D.ρ fun n => ‖thetaStar U n j‖) (h : Admissible U K)
    (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ n, 1 ≤ D.ρ n) (hρ : ∀ n, size U K n ≤ D.ρ n) (hB : ∀ j, 0 ≤ D.B j)
    (H : Population U id D.ρ K) (hk : k ≤ K) (a : C) {V : PosProfile C → ℝ} (hV : Ctl D.ρ V) {q : ℕ} {w : ℕ → ℝ}
    (hw : ∀ j < k, U.skeleton.outputClass j ≠ a → w j = 0) {F : PosProfile C → Row k → Jet p}
    (hF : ∀ n, POsc (V n) q (fun _ => w) (F n)) {g : Row k → Row L → ℝ}
    (hg : ∀ n u z, F n u (base p) z = g u (D.thz k n z))
    (hvis : ∀ u θ θ', (∀ ℓ, U.skeleton.time ℓ ≤ k → θ ℓ = θ' ℓ) → g u θ = g u θ') :
    ∃ T : TestChain U p D.ρ a k, ∀ (x : Sample U K R k) (thr ε : ℕ → ℝ) (z : Param p) (d : ℝ), inside z →
      (∀ j, |z j - 1 / 2| ≤ d) → D.AtTheta x z → Matches D.tt D.Mn D.Sd z x → LocalGood a D.tt (T.G x.i.val) thr ε x →
      (∀ j, 0 ≤ thr j + ε j) →
      |emp x a (fun u => g u (thetaHat x)) - pop x.i (fun u => g u (thetaStar U x.i.val k))| ≤
        ∑ j ∈ range k, (thr j + ε j) + p * (T.Be * D.ρ x.i.val ^ T.ce) * d := by
  obtain ⟨Bv, cv, hBv, hVb⟩ := hV
  obtain ⟨B, B₁, c, c₁, r, hB0, hB1, T⟩ := D.theta_test_close (R := R) hJ hθ h htt h1 hρ hB H hk q a
  choose G v hG hR hX using fun n =>
    T n (Bv * D.ρ n ^ cv) w (F n) ((hF n).relax ((le_abs_self _).trans (hVb n))) hw
  refine ⟨⟨Bv * B₁, Bv * B, cv + c₁, cv + c, r, v, G, mul_nonneg hBv hB1, mul_nonneg hBv hB0,
    fun n j hj => (hG n j hj).relax (le_of_eq (by ring)), hR⟩, fun x thr ε z d hz hd hat hm hgood hη => ?_⟩
  have e1 : (fun u => F x.i.val u (base p) z) = fun u => g u (thetaHat x) := funext fun u => by
    rw [hg]
    exact hvis _ _ _ fun ℓ hℓ => D.thz_eq hat (hJ.rad _).1 ℓ hℓ
  have e2 : (fun u => F x.i.val u (base p) fun _ => 1 / 2) = fun u => g u (thetaStar U x.i.val k) :=
    funext fun u => by rw [hg, thz_centre]
  have := hX x.i.val x rfl thr ε z d hz hd hm hgood hη
  rw [e1, e2] at this
  refine this.trans (le_of_eq ?_)
  ring

/-- The tagged cross moment of a return at the sample's scalars, through its backward chain, after the Stein factor. -/
theorem cross_pkg (hJ : D.Jets K) (hθ : ∀ j < K, Ctl D.ρ fun n => ‖thetaStar U n j‖) (h : Admissible U K)
    (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ n, 1 ≤ D.ρ n) (hρ : ∀ n, size U K n ≤ D.ρ n) (hB : ∀ j, 0 ≤ D.B j)
    (H : Population U id D.ρ K) (hk : k < K) (hopp : U.Opp (D.tt k) k) :
    ∃ T : TestChain U p D.ρ (U.skeleton.inputClass k) k, D.CrossClose K R k T := by
  obtain ⟨Γ, V, q, ⟨Bv, cv, hBv, hVb⟩, hP, hg⟩ := D.gate_posc hJ h h1 hθ hk
  obtain ⟨B, B₁, c, c₁, r, hB0, hB1, T⟩ :=
    D.theta_cross_test_close (R := R) hJ hθ h htt h1 hρ hB H hk.le q (U.skeleton.inputClass k)
  choose G v hG hR hX using fun n =>
    T n (D.tt k) hopp.1 (partner_first U h.simple hk hopp) (opp_classes hopp).2 (Bv * D.ρ n ^ cv) (touched U k)
      (D.pulled k n Γ) ((hP n).relax ((le_abs_self _).trans (hVb n))) fun j _ hc => touched_gate_class hc
  refine ⟨⟨Bv * B₁, B * Bv, cv + c₁, c + cv, r, v, G, mul_nonneg hBv hB1, mul_nonneg hB0 hBv,
    fun n j hj => (hG n j hj).relax (le_of_eq (by ring)), hR⟩, fun x thr ε z d hd0 hz hd hat hm hgood hη => ?_⟩
  have e1 : (fun u => D.pulled k x.i.val Γ u (base p) z) = fun u => gate U k u (thetaHat x) := funext fun u => by
    rw [hg]
    exact gate_visible U k u fun ℓ hℓ => D.thz_eq hat (hJ.rad _).1 ℓ hℓ
  have e2 : (fun u => D.pulled k x.i.val Γ u (base p) fun _ => 1 / 2) =
      fun u => gate U k u (thetaStar U x.i.val k) := funext fun u => by rw [hg, thz_centre]
  have hX' := hX x.i.val x rfl thr ε z d hz hd hm hgood hη
  rw [e1, e2] at hX'
  have hER : 0 ≤ U.edgeRatio k x.i.val := by
    unfold Usage.edgeRatio
    positivity
  have hb := edgeRatio_budget_le hk hopp x.i.val (hρ x.i.val)
  rw [abs_mul, abs_of_nonneg hER]
  have hc0 : 0 ≤ p * (B * D.ρ x.i.val ^ c * (Bv * D.ρ x.i.val ^ cv)) * d := by
    have := zero_le_one.trans (h1 x.i.val)
    positivity
  calc _ ≤ U.edgeRatio k x.i.val * (∑ j ∈ range k, (thr j + ε j) +
        p * (B * D.ρ x.i.val ^ c * (Bv * D.ρ x.i.val ^ cv) *
          wbudget (floorSpan U (profFloor x.i.val) x.i.val) k (D.tt k) (touched U k)) * d) :=
        mul_le_mul_of_nonneg_left hX' hER
    _ = U.edgeRatio k x.i.val * ∑ j ∈ range k, (thr j + ε j) + p * (B * D.ρ x.i.val ^ c * (Bv * D.ρ x.i.val ^ cv)) * d *
          (U.edgeRatio k x.i.val * wbudget (floorSpan U (profFloor x.i.val) x.i.val) k (D.tt k) (touched U k)) := by
        ring
    _ ≤ U.edgeRatio k x.i.val * ∑ j ∈ range k, (thr j + ε j) + p * (B * D.ρ x.i.val ^ c * (Bv * D.ρ x.i.val ^ cv)) * d *
          (U.refocusSum x.i.val k (D.tt k) + (k * k * k * (1 + k * k * (D.ρ x.i.val + 1)) ^ (2 * k)) *
            profFloor x.i.val (U.skeleton.outputClass k)) := add_le_add le_rfl (mul_le_mul_of_nonneg_left hb hc0)
    _ = _ := by ring

/-- The four tests of a step, with their backward chains: under the good local events at a matching parameter within
`d` of the centre, each is within `ε` times a controlled constant of its population. -/
theorem tests_close (hJ : D.Jets K) (hθ : ∀ j < K, Ctl D.ρ fun n => ‖thetaStar U n j‖) (h : Admissible U K)
    (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ n, 1 ≤ D.ρ n) (hρ : ∀ n, size U K n ≤ D.ρ n) (hB : ∀ j, 0 ≤ D.B j)
    (H : Population U id D.ρ K) (hk : k < K) {Dd : ℝ} (hDd : 0 ≤ Dd) (cd : ℕ) :
    ∃ (Bt : ℝ) (ct : ℕ) (Bg : Fin 4 → ℝ) (cg : Fin 4 → ℕ) (r : Fin 4 → ℕ → ℕ)
      (v : Fin 4 → PosProfile C → ℕ → Mask p → ℕ → ℝ) (G : Fin 4 → PosProfile C → ∀ j, Row j → Jet p),
      0 ≤ Bt ∧ (∀ i, 0 ≤ Bg i) ∧
      (∀ i n, ∀ j ≤ k, POsc (Bg i * D.ρ n ^ cg i) (r i j) (v i n j) (G i n j)) ∧
      (∀ i n, ∀ j ≤ k, ∀ a' y, inside y → Reads U (testClass U D.cls k (i.castAdd (L + 1))) fun u => G i n j u a' y) ∧
      ∀ (y : Sample U K R k) (thr ε' : Fin 4 → ℕ → ℝ) (ε d : ℝ) (z : Param p), 0 ≤ ε → 0 ≤ d →
        d ≤ ε * (Dd * D.ρ y.i.val ^ cd) → inside z → (∀ j, |z j - 1 / 2| ≤ d) → D.AtTheta y z →
        Matches D.tt D.Mn D.Sd z y →
        (∀ i, LocalGood (testClass U D.cls k (i.castAdd (L + 1))) D.tt (G i y.i.val) (thr i) (ε' i) y) →
          (∀ i j, 0 ≤ thr i j + ε' i j) →
        (∀ i, i ≠ 3 → ∑ j ∈ range k, (thr i j + ε' i j) ≤ ε) →
        U.edgeRatio k y.i.val * ∑ j ∈ range k, (thr 3 j + ε' 3 j) ≤ ε * floorScale y.i (U.skeleton.outputClass k) →
        (pivot U y.i.val k = 0 → scaleHat y = 0 ∧ slopeHat y (D.tt k) = 0) →
        (U.Opp (D.tt k) k → pivot U y.i.val (D.tt k) = 0 → empiricalD y (D.tt k) = 0) →
        TestsClose y (D.tt k) (ε * (Bt * D.ρ y.i.val ^ ct)) := by
  have ht := htt k hk
  obtain ⟨Vf, qf, wf, hVf, hPf, hwf⟩ := D.feat_posc hJ htt h1 hθ hk
  obtain ⟨Γ, Vg, qg, hVg, hPg, hbg⟩ := D.gate_posc hJ h h1 hθ hk
  have hP2 : ∀ {V : PosProfile C → ℝ}, Ctl D.ρ V → Ctl D.ρ fun n => 2 ^ p * (V n * V n) := fun hV =>
    (Ctl.const D.ρ (2 ^ p)).mul h1 (hV.mul h1 hV)
  have hfv : ∀ u θ θ', (∀ ℓ, U.skeleton.time ℓ ≤ k → θ ℓ = θ' ℓ) →
      feature U k (D.tt k) θ u = feature U k (D.tt k) θ' u := fun u θ θ' hθθ => by
    rw [feature_visible (htt k hk).le hθθ]
  have hgv : ∀ u θ θ', (∀ ℓ, U.skeleton.time ℓ ≤ k → θ ℓ = θ' ℓ) → gate U k u θ = gate U k u θ' := fun u =>
    fun θ θ' hθθ => gate_visible U k u hθθ
  have hsq : ∀ x : ℝ, x * x = x ^ 2 := fun x => (sq x).symm
  obtain ⟨T0, hX0⟩ := D.test_pkg (R := R) hJ hθ h htt h1 hρ hB H hk.le (U.skeleton.outputClass k) (hP2 hVf)
    (w := fun j => wf j + wf j) (fun j hj hc => by simp only [hwf j hj hc, add_zero])
    (F := fun n u => mulJ (D.featJ k n u) (D.featJ k n u)) (fun n => (hPf n).mul (hPf n))
    (g := fun u θ => feature U k (D.tt k) θ u ^ 2) (fun n u z => by
      rw [mulJ_base, D.featJ_val hJ hk, hsq])
    fun u θ θ' hθθ => by simp only [hfv u θ θ' hθθ]
  obtain ⟨T1, hX1⟩ := D.test_pkg (R := R) hJ hθ h htt h1 hρ hB H hk.le (U.skeleton.outputClass k) (hP2 (hP2 hVf))
    (w := fun j => (wf j + wf j) + (wf j + wf j)) (fun j hj hc => by simp only [hwf j hj hc, add_zero])
    (F := fun n u => mulJ (mulJ (D.featJ k n u) (D.featJ k n u)) (mulJ (D.featJ k n u) (D.featJ k n u)))
    (fun n => ((hPf n).mul (hPf n)).mul ((hPf n).mul (hPf n)))
    (g := fun u θ => (feature U k (D.tt k) θ u ^ 2) ^ 2) (fun n u z => by
      rw [mulJ_base, mulJ_base, D.featJ_val hJ hk, hsq, hsq])
    fun u θ θ' hθθ => by simp only [hfv u θ θ' hθθ]
  obtain ⟨T2, hX2⟩ := D.test_pkg (R := R) hJ hθ h htt h1 hρ hB H hk.le (U.skeleton.inputClass k) (hP2 hVg)
    (w := fun j => touched U k j + touched U k j) (fun j _ hc => by simp only [touched_gate_class hc, add_zero])
    (F := fun n u => mulJ (D.pulled k n Γ u) (D.pulled k n Γ u)) (fun n => (hPg n).mul (hPg n))
    (g := fun u θ => gate U k u θ ^ 2) (fun n u z => by
      rw [mulJ_base, hbg, hsq])
    fun u θ θ' hθθ => by simp only [hgv u θ θ' hθθ]
  obtain ⟨T3, hX3⟩ : ∃ T : TestChain U p D.ρ (U.skeleton.inputClass k) k, D.CrossClose K R k T := by
    rcases ht with ⟨he, -⟩ | hopp
    · refine ⟨T2, fun x thr ε z d hd0 hz hd hat hm hg hη => ?_⟩
      have e0 (f : Row k → ℝ) : tag (D.tt k) f = fun _ => 0 := by
        funext u
        simp [tag, eg, he]
      have hS : 0 ≤ ∑ j ∈ range k, (thr j + ε j) := sum_nonneg fun j _ => hη j
      have hEr : 0 ≤ U.edgeRatio k x.i.val := by
        unfold Usage.edgeRatio
        positivity
      have hf := profFloor_pos x.i.val (U.skeleton.outputClass k)
      have hr := refocus_nonneg U x.i.val k (D.tt k)
      have hr1 := h1 x.i.val
      have hBe := T2.Be_nonneg
      have e1 : emp x (U.skeleton.inputClass k) (fun _ : Row k => (0 : ℝ)) = 0 := by simp [emp, winAvg]
      have e2 : pop x.i (fun _ : Row k => (0 : ℝ)) = 0 := by simp [pop]
      rw [e0, e0, e1, e2, sub_zero, mul_zero, abs_zero]
      exact add_nonneg (mul_nonneg hEr hS) (by positivity)
    · exact D.cross_pkg (R := R) hJ hθ h htt h1 hρ hB H hk hopp
  set Bs : ℝ := T0.Be + T1.Be + T2.Be + T3.Be with hBsd
  set cs : ℕ := T0.ce + T1.ce + T2.ce + T3.ce with hcsd
  set K1 : ℝ := (k : ℝ) * k * k * (1 + 2 * k * k) ^ (2 * k) with hK1d
  have hK1 : 0 ≤ K1 := by
    rw [hK1d]
    positivity
  have := T0.Be_nonneg
  have := T1.Be_nonneg
  have := T2.Be_nonneg
  have := T3.Be_nonneg
  have hBs0 : 0 ≤ Bs := by linarith
  have hP : (0 : ℝ) ≤ p := Nat.cast_nonneg p
  refine ⟨1 + p * Bs * Dd * (1 + K1), cs + cd + 2 * k, ![T0.Bg, T1.Bg, T2.Bg, T3.Bg], ![T0.cg, T1.cg, T2.cg, T3.cg],
    ![T0.r, T1.r, T2.r, T3.r], ![T0.v, T1.v, T2.v, T3.v], ![T0.G, T1.G, T2.G, T3.G], by positivity, ?_, ?_, ?_, ?_⟩
  · intro i
    fin_cases i
    exacts [T0.Bg_nonneg, T1.Bg_nonneg, T2.Bg_nonneg, T3.Bg_nonneg]
  · intro i n
    fin_cases i
    exacts [T0.osc n, T1.osc n, T2.osc n, T3.osc n]
  · intro i n
    fin_cases i
    exacts [T0.reads n, T1.reads n, T2.reads n, T3.reads n]
  intro y thr ε' ε d z hε hd0 hd hz hdz hat hm hgood hη hSm hSc hdead1 hdead2
  have hρ1 := h1 y.i.val
  have hBt : ε * ((1 + p * Bs * Dd) * D.ρ y.i.val ^ (cs + cd)) ≤
      ε * ((1 + p * Bs * Dd * (1 + K1)) * D.ρ y.i.val ^ (cs + cd + 2 * k)) := by
    refine mul_le_mul_of_nonneg_left ?_ hε
    refine mul_le_mul ?_ (pow_le_pow_right₀ hρ1 (by omega)) (by positivity) (by positivity)
    nlinarith [mul_nonneg (mul_nonneg (mul_nonneg hP hBs0) hDd) hK1]
  refine ⟨?_, ?_, ?_, ?_, hdead1, hdead2⟩
  · exact (hX0 y (thr 0) (ε' 0) z d hz hdz hat hm (hgood 0) (hη 0)).trans ((err_le hρ1 hP T0.Be_nonneg hDd hε hd
      (hSm 0 (by decide)) (by linarith) (by omega)).trans hBt)
  · exact (hX1 y (thr 1) (ε' 1) z d hz hdz hat hm (hgood 1) (hη 1)).trans ((err_le hρ1 hP T1.Be_nonneg hDd hε hd
      (hSm 1 (by decide)) (by linarith) (by omega)).trans hBt)
  · exact (hX2 y (thr 2) (ε' 2) z d hz hdz hat hm (hgood 2) (hη 2)).trans ((err_le hρ1 hP T2.Be_nonneg hDd hε hd
      (hSm 2 (by decide)) (by linarith) (by omega)).trans hBt)
  · refine (hX3 y (thr 3) (ε' 3) z d hd0 hz hdz hat hm (hgood 3) (hη 3)).trans ?_
    exact cross_err (f := floorScale y.i (U.skeleton.outputClass k)) hρ1 hP T3.Be_nonneg hDd hε hd
      (refocus_nonneg U y.i.val k (D.tt k)) (floor_pos _ _).le hSc (by linarith) (by omega) hK1
      (hK1d ▸ budget_poly hρ1 k) (by positivity)

end FitData

end TensorEngine.DyckTracking
