/- The slope and scale cubes of the fitted chain (P484 §10, P483 §14): the centre is the population chain, and the
   empirical slope and scale of a record sample sit at a cube parameter close to the centre. -/
import TensorEngine.Proofs.DyckTracking.Avoid
import TensorEngine.Proofs.DyckTracking.FitCenter
import TensorEngine.Proofs.DyckTracking.FitMatch
import TensorEngine.Proofs.DyckTracking.FitStep
import TensorEngine.Proofs.DyckTracking.Record

open MeasureTheory Finset Real

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K p : ℕ} {R : WithTop ℝ} {U : Usage C M}

/-- The floor of a class at a profile: `floorScale` as a function of the profile. -/
def profFloor (n : PosProfile C) (c : C) : ℝ := √((minDim n.val : ℝ) / n.val c)

lemma profFloor_pos (n : PosProfile C) (c : C) : 0 < profFloor n c :=
  sqrt_pos.mpr (div_pos (Nat.cast_pos.mpr (minDim_pos n.property)) (Nat.cast_pos.mpr (n.property c)))

lemma profFloor_le_one (n : PosProfile C) (c : C) : profFloor n c ≤ 1 :=
  sqrt_le_one.mpr ((div_le_one (Nat.cast_pos.mpr (n.property c))).mpr (Nat.cast_le.mpr (minDim_le _ _)))

/-- The data of the fitted cube: the links, the per-step constants, the size, the two cube coordinates of each step and
the class read by the extra Borel test of every step. -/
structure FitData (U : Usage C M) (p : ℕ) where
  cls : C
  tt : ℕ → ℕ
  B : ℕ → ℝ
  c : ℕ → ℕ
  ρ : PosProfile C → ℝ
  κ : ℕ → Fin p
  κ' : ℕ → Fin p

/-- Lower end of the scale cube: `√pivot / 2`, zero at a dead step. -/
def scaleLo (U : Usage C M) (j : ℕ) (n : PosProfile C) : ℝ := if 0 < pivot U n j then √(pivot U n j) / 2 else 0

/-- Length of the scale cube: `√pivot`, zero at a dead step. -/
def scaleLen (U : Usage C M) (j : ℕ) (n : PosProfile C) : ℝ := if 0 < pivot U n j then √(pivot U n j) else 0

namespace FitData

variable (D : FitData U p)

/-- The slope cube radius `R_j = B_j ρ^c_j span_j` of step `j` at a profile. -/
def rad (j : ℕ) (n : PosProfile C) : ℝ :=
  D.B j * D.ρ n ^ D.c j * (U.refocusSum n j (D.tt j) + profFloor n (U.skeleton.outputClass j))

/-- Lower end of the slope cube: `slope - R`, zero at a dead step. -/
def lc (j : ℕ) (n : PosProfile C) : ℝ := if 0 < pivot U n j then slope U j (D.tt j) n - D.rad j n else 0

/-- Length of the slope cube: `2R`, zero at a dead step. -/
def lr (j : ℕ) (n : PosProfile C) : ℝ := if 0 < pivot U n j then 2 * D.rad j n else 0

/-- The fitted mean of step `j`: the feature times an affine coordinate. -/
def Mn : ∀ k : ℕ, PosProfile C → Row k → Jet p := fun j n u a x =>
  feature U j (D.tt j) u * affJ (D.κ j) (D.lc j n) (D.lr j n) a x

/-- The fitted std of step `j`: an affine coordinate. -/
def Sd : ℕ → PosProfile C → Jet p := fun j n => affJ (D.κ' j) (scaleLo U j n) (scaleLen U j n)

lemma Mn_base (j : ℕ) (n : PosProfile C) (u : Row j) (z : Param p) :
    D.Mn j n u (base p) z = feature U j (D.tt j) u * (D.lc j n + D.lr j n * z (D.κ j)) := by
  simp [Mn, affJ_base]

lemma Sd_base (j : ℕ) (n : PosProfile C) (z : Param p) :
    D.Sd j n (base p) z = scaleLo U j n + scaleLen U j n * z (D.κ' j) := by
  simp [Sd, affJ_base]

end FitData

lemma slope_dead (h : Admissible U K) {k t : ℕ} (hk : k < K) (ht : Link U k t) {n : PosProfile C}
    (hz : pivot U n k = 0) : slope U k t n = 0 := by
  rcases ht with ⟨rfl, -⟩ | ht
  · simp [slope]
  · simp only [slope, ht.1, ite_true]
    exact zero_stein h hk ht n hz

lemma live_or_dead (h : Admissible U K) {k : ℕ} (hk : k < K) (n : PosProfile C) :
    0 < pivot U n k ∨ pivot U n k = 0 :=
  (h.pivot_nonneg hk n).lt_or_eq.imp id Eq.symm

namespace FitData

variable (D : FitData U p) {j : ℕ}

lemma Mn_centre (h : Admissible U K) (hj : j < K) (ht : Link U j (D.tt j)) (n : PosProfile C) (u : Row j) :
    D.Mn j n u (base p) (fun _ => 1/2) = meanAt U n j u := by
  rw [Mn_base, ht.mean h hj n]
  rcases live_or_dead h hj n with hp | hz
  · simp only [lc, lr, hp, ite_true]
    ring
  · simp only [lc, lr, (not_lt.mpr hz.le), ite_false, slope_dead h hj ht hz]
    ring

lemma Sd_centre (h : Admissible U K) (hj : j < K) (n : PosProfile C) :
    D.Sd j n (base p) (fun _ => 1/2) = √(pivot U n j) := by
  rw [Sd_base]
  rcases live_or_dead h hj n with hp | hz
  · simp only [scaleLo, scaleLen, hp, ite_true]
    ring
  · simp [scaleLo, scaleLen, hz]

/-- At the cube centre the fitted chain is the population chain. -/
theorem chain_centre (h : Admissible U K) (htt : ∀ j < K, Link U j (D.tt j)) {k : ℕ} (hk : k ≤ K)
    (hpop : ∀ j < k, BoundedStep U id D.ρ j) (n : PosProfile C) :
    chainLaw D.Mn D.Sd k n (fun _ => 1/2) = lawAt U n k :=
  chainLaw_centre (N := id) hpop (fun j hj i u => D.Mn_centre h (hj.trans_le hk) (htt j (hj.trans_le hk)) i u)
    (fun j hj i => D.Sd_centre h (hj.trans_le hk) i) n

end FitData


lemma slope_ctl {ρ : PosProfile C → ℝ} (H : Population U id ρ K) {j t : ℕ} (hj : j < K) (ht : Link U j t) :
    ∃ (B : ℝ) (c : ℕ), 0 ≤ B ∧ ∀ n : PosProfile C, |slope U j t n| ≤ B * ρ n ^ c * U.refocusSum n j t := by
  rcases ht with ⟨rfl, -⟩ | ht
  · exact ⟨0, 0, le_rfl, fun n => by simp [slope]⟩
  · obtain ⟨B, c, hB, hb⟩ := H.steins j hj t ht
    exact ⟨B, c, hB, fun n => by simpa [slope, ht.1] using hb n⟩

namespace FitData

variable (D : FitData U p)

/-- The slope cube is within a controlled multiple of the span of its step. -/
lemma mean_ctl (H : Population U id D.ρ K) (h1 : ∀ n, 1 ≤ D.ρ n) (hB : ∀ j, 0 ≤ D.B j) {j : ℕ} (hj : j < K)
    (ht : Link U j (D.tt j)) : ∃ (B : ℝ) (c : ℕ), 0 ≤ B ∧ ∀ n : PosProfile C, |D.lc j n| + |D.lr j n| ≤
      B * D.ρ n ^ c * (U.refocusSum n j (D.tt j) + profFloor n (U.skeleton.outputClass j)) := by
  obtain ⟨Bs, cs, hBs, hs⟩ := slope_ctl H hj ht
  refine ⟨Bs + 3 * D.B j, max cs (D.c j), by have := hB j; positivity, fun n => ?_⟩
  have hρ := h1 n
  have hr := refocus_nonneg U n j (D.tt j)
  have hf := profFloor_pos n (U.skeleton.outputClass j)
  have hR : 0 ≤ D.rad j n := by have := hB j; unfold rad; positivity
  have e1 : D.ρ n ^ cs ≤ D.ρ n ^ max cs (D.c j) := pow_le_pow_right₀ hρ (le_max_left _ _)
  have e2 : D.ρ n ^ D.c j ≤ D.ρ n ^ max cs (D.c j) := pow_le_pow_right₀ hρ (le_max_right _ _)
  by_cases hp : 0 < pivot U n j
  · simp only [lc, lr, hp, ite_true]
    have hrad : D.rad j n ≤ D.B j * D.ρ n ^ max cs (D.c j) * (U.refocusSum n j (D.tt j) + profFloor n (U.skeleton.outputClass j)) := by
      unfold rad
      gcongr
      exact hB j
    calc |slope U j (D.tt j) n - D.rad j n| + |2 * D.rad j n| ≤ |slope U j (D.tt j) n| + D.rad j n + 2 * D.rad j n := by
          rw [abs_of_nonneg (by linarith : 0 ≤ 2 * D.rad j n)]
          have := abs_sub (slope U j (D.tt j) n) (D.rad j n)
          rw [abs_of_nonneg hR] at this
          linarith
      _ ≤ Bs * D.ρ n ^ cs * U.refocusSum n j (D.tt j) + 3 * D.rad j n := by linarith [hs n]
      _ ≤ _ := by
          have : Bs * D.ρ n ^ cs * U.refocusSum n j (D.tt j) ≤ Bs * D.ρ n ^ max cs (D.c j) *
              (U.refocusSum n j (D.tt j) + profFloor n (U.skeleton.outputClass j)) := by gcongr; linarith
          nlinarith
  · simp only [lc, lr, hp, ite_false, abs_zero, add_zero]
    have := hB j
    positivity

/-- Every step of the fitted chain is a parametrised transition. -/
theorem psteps (h : Admissible U K) (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ n, 1 ≤ D.ρ n)
    (hρ : ∀ n, size U K n ≤ D.ρ n) (hB : ∀ j, 0 ≤ D.B j) (H : Population U id D.ρ K) :
    ∀ k ≤ K, ∀ j < k, PStep U D.ρ (fitWeights U id profFloor) (chainLaw D.Mn D.Sd) D.Mn D.Sd j :=
  psteps_affine (N := id) (fl := profFloor) (lc := D.lc) (lr := D.lr) (qc := scaleLo U) (qr := scaleLen U)
    (κ := D.κ) (κ' := D.κ') h htt h1 hρ (fun _ _ => profFloor_pos _ _) (fun _ _ => profFloor_le_one _ _)
    (fun _ _ _ => rfl) (fun _ _ _ => rfl) (fun j hj => D.mean_ctl H h1 hB hj (htt j hj)) (fun j hj => by
      rcases (H.pivots j hj).1 with hz | hp
      · refine .inr fun n => ?_
        have := hz n
        have h0 : ¬ 0 < pivot U n j := this.not_gt
        simp [lc, lr, scaleLo, scaleLen, h0]
      · refine .inl ⟨fun n => √(pivotFloor U K n) / 2, fun n => √(pivot U n j) * (3 / 2), ?_, ?_, fun n => ?_⟩
        · exact (Ctl.sqrt h1 (H.pivots j hj).2 fun n => h.pivot_nonneg hj n).mul h1 (Ctl.const D.ρ (3 / 2))
        · exact ((ctl_inv_sqrt_pivotFloor (U := U) (N := id) (k := K) h1 hρ).mul h1 (Ctl.const D.ρ 2)).mono
            fun n => by rw [inv_div, div_eq_inv_mul]; rfl
        · have hs : √(pivotFloor U K n) ≤ √(pivot U n j) := sqrt_le_sqrt (pivotFloor_le_pivot hj (hp n))
          have h0 := sqrt_pos.mpr (hp n)
          have hf := sqrt_pos.mpr (pivotFloor_pos (U := U) (k := K) (n := n))
          have hpn : 0 < pivot U n j := hp n
          simp only [scaleLo, scaleLen, hpn, ite_true]
          refine ⟨by positivity, by linarith, by linarith, ?_⟩
          rw [abs_of_nonneg (by positivity), abs_of_nonneg (by positivity)]
          linarith)

end FitData


lemma scale_dev {s q : ℝ} (hs : 0 ≤ s) (hq : 0 < q) : |(s - √q / 2) / √q - 1 / 2| ≤ |s ^ 2 - q| / q := by
  have h0 := sqrt_pos.mpr hq
  have h2 : √q * √q = q := mul_self_sqrt hq.le
  have e : (s - √q / 2) / √q - 1 / 2 = (s - √q) / √q := by
    field_simp
    ring
  rw [e, abs_div, abs_of_pos h0]
  have hsq : |s ^ 2 - q| = |s - √q| * (s + √q) := by
    rw [show s ^ 2 - q = (s - √q) * (s + √q) by nlinarith, abs_mul, abs_of_nonneg (by positivity : 0 ≤ s + √q)]
  rw [div_le_div_iff₀ h0 hq, hsq]
  calc |s - √q| * q = |s - √q| * √q * √q := by rw [mul_assoc, h2]
    _ ≤ |s - √q| * (s + √q) * √q := by
        gcongr
        linarith

/-- A dead step of a sample has exactly zero fitted scale and slope. -/
def DeadFit (tt : ℕ → ℕ) : ∀ {k}, Sample U K R k → Prop
  | 0, _ => True
  | k+1, x => (pivot U x.i.val k = 0 → scaleHat x.prev = 0 ∧ slopeHat x.prev (tt k) = 0) ∧ DeadFit tt x.prev

namespace FitData

variable (D : FitData U p)

/-- The matching of a parameter only reads the coordinates of the steps it covers. -/
lemma matches_congr {z z0 : Param p} :
    ∀ {k} (x : Sample U K R k), (∀ j < k, z (D.κ j) = z0 (D.κ j) ∧ z (D.κ' j) = z0 (D.κ' j)) →
      Matches D.tt D.Mn D.Sd z0 x → Matches D.tt D.Mn D.Sd z x
  | 0, _, _, _ => trivial
  | k+1, x, hc, hm => by
    obtain ⟨h1, h2, h3⟩ := hm
    obtain ⟨hk, hk'⟩ := hc k (Nat.lt_succ_self k)
    refine ⟨fun u => ?_, ?_, matches_congr x.prev (fun j hj => hc j (hj.trans (Nat.lt_succ_self k))) h3⟩
    · rw [Mn_base, hk, ← Mn_base]
      exact h1 u
    · rw [Sd_base, hk', ← Sd_base]
      exact h2

/-- The slope and scale coordinates of one live or dead step of a record sample, within `d` of the centre. -/
lemma step_coords (h : Admissible U K) {k : ℕ} (hk : k < K) (hB : 0 < D.B k) {ε d : ℝ}
    (hε : 0 ≤ ε) {y : Sample U K R k} (hρ : 1 ≤ D.ρ y.i.val)
    (hsz : size U K y.i.val ≤ D.ρ y.i.val) (hsr : StepRecord (D.B k) (D.c k) ε (D.ρ y.i.val) (D.tt k) y)
    (hdead : pivot U y.i.val k = 0 → scaleHat y = 0 ∧ slopeHat y (D.tt k) = 0)
    (hd1 : ε / 2 ≤ d) (hd2 : D.B k * D.ρ y.i.val ^ D.c k * ε * D.ρ y.i.val ≤ d) :
    ∃ a b : ℝ, |a - 1 / 2| ≤ d ∧ |b - 1 / 2| ≤ d ∧
      (∀ u, feature U k (D.tt k) u * (D.lc k y.i.val + D.lr k y.i.val * a) = slopeHat y (D.tt k) * feature U k (D.tt k) u) ∧
      scaleLo U k y.i.val + scaleLen U k y.i.val * b = scaleHat y := by
  have hd0 : 0 ≤ d := hd1.trans' (by positivity)
  rcases live_or_dead h hk y.i.val with hp | hz
  · have hs0 : 0 ≤ scaleHat y := sqrt_nonneg _
    have hrad : 0 < D.rad k y.i.val := by
      unfold rad
      have := profFloor_pos y.i.val (U.skeleton.outputClass k)
      have := refocus_nonneg U y.i.val k (D.tt k)
      have : 0 < D.ρ y.i.val := zero_lt_one.trans_le hρ
      positivity
    have hlr : D.lr k y.i.val = 2 * D.rad k y.i.val := by simp only [lr, hp, ite_true]
    have hlc : D.lc k y.i.val = slope U k (D.tt k) y.i.val - D.rad k y.i.val := by simp only [lc, hp, ite_true]
    have hq := sqrt_pos.mpr hp
    refine ⟨(slopeHat y (D.tt k) - D.lc k y.i.val) / D.lr k y.i.val, (scaleHat y - √(pivot U y.i.val k) / 2) / √(pivot U y.i.val k),
      ?_, ?_, fun u => ?_, ?_⟩
    · have e : (slopeHat y (D.tt k) - D.lc k y.i.val) / D.lr k y.i.val - 1 / 2 =
          (slopeHat y (D.tt k) - slope U k (D.tt k) y.i.val) / (2 * D.rad k y.i.val) := by
        rw [hlr, hlc]
        field_simp
        ring
      rw [e, abs_div, abs_of_pos (by positivity : 0 < 2 * D.rad k y.i.val), div_le_iff₀ (by positivity)]
      have h3 : |slopeHat y (D.tt k) - slope U k (D.tt k) y.i.val| ≤ D.B k * D.ρ y.i.val ^ D.c k * ε *
          (U.refocusSum y.i.val k (D.tt k) + profFloor y.i.val (U.skeleton.outputClass k)) := hsr.slope
      unfold rad at hrad ⊢
      have h4 := mul_le_mul_of_nonneg_right hd1 hrad.le
      linarith
    · refine (scale_dev hs0 hp).trans ?_
      have hρp : 1 ≤ D.ρ y.i.val * pivot U y.i.val k :=
        (one_le_size_mul_pivot hk hp).trans (mul_le_mul_of_nonneg_right hsz hp.le)
      rw [div_le_iff₀ hp]
      refine hsr.scale.trans ?_
      have h0 : 0 ≤ D.B k * D.ρ y.i.val ^ D.c k * ε := by
        have : 0 < D.ρ y.i.val := zero_lt_one.trans_le hρ
        have := hB
        positivity
      calc D.B k * D.ρ y.i.val ^ D.c k * ε ≤ D.B k * D.ρ y.i.val ^ D.c k * ε * (D.ρ y.i.val * pivot U y.i.val k) :=
            le_mul_of_one_le_right h0 hρp
        _ = D.B k * D.ρ y.i.val ^ D.c k * ε * D.ρ y.i.val * pivot U y.i.val k := by ring
        _ ≤ d * pivot U y.i.val k := mul_le_mul_of_nonneg_right hd2 hp.le
    · have hl0 : D.lr k y.i.val ≠ 0 := by
        rw [hlr]
        positivity
      have e : D.lc k y.i.val + D.lr k y.i.val * ((slopeHat y (D.tt k) - D.lc k y.i.val) / D.lr k y.i.val) =
          slopeHat y (D.tt k) := by
        rw [← mul_div_assoc, mul_div_cancel_left₀ _ hl0]
        ring
      rw [e, mul_comm]
    · simp only [scaleLo, scaleLen, hp, ite_true]
      field_simp
      ring
  · obtain ⟨hs, hl⟩ := hdead hz
    refine ⟨1 / 2, 1 / 2, by simpa using hd0, by simpa using hd0, fun u => ?_, ?_⟩
    · simp [lc, lr, hz, hl]
    · simp [scaleLo, scaleLen, hz, hs]


/-- A record sample has a cube parameter within `d` of the centre that reproduces its fitted slopes and scales. -/
theorem exists_param (h : Admissible U K) (hB : ∀ j, 0 < D.B j) (n : PosProfile C) (hρ : 1 ≤ D.ρ n)
    (hsz : size U K n ≤ D.ρ n) (hκ : ∀ j < K, ∀ j' < K, D.κ j = D.κ j' → j = j')
    (hκ' : ∀ j < K, ∀ j' < K, D.κ' j = D.κ' j' → j = j') (hκκ' : ∀ j < K, ∀ j' < K, D.κ j ≠ D.κ' j')
    {ε d : ℝ} (hε : 0 ≤ ε) (hd1 : ε / 2 ≤ d) (hd : d ≤ 1 / 2) :
    ∀ {k} (x : Sample U K R k), x.i.val = n → k ≤ K → (∀ j < k, D.B j * D.ρ n ^ D.c j * ε * D.ρ n ≤ d) →
      Record D.B D.c ε (D.ρ n) D.tt x → DeadFit D.tt x →
      ∃ z, inside z ∧ (∀ j, |z j - 1 / 2| ≤ d) ∧ Matches D.tt D.Mn D.Sd z x
  | 0, _, _, _, _, _, _ => ⟨fun _ => 1 / 2, fun _ => ⟨by norm_num, by norm_num⟩,
      fun _ => by simpa using hd1.trans' (by positivity), trivial⟩
  | k+1, x, hn, hk, hd2, hr, hdf => by
    have hkK : k < K := hk
    have hn' : x.prev.i.val = n := hn
    obtain ⟨z0, hin, hcl, hm⟩ := exists_param h hB n hρ hsz hκ hκ' hκκ' hε hd1 hd x.prev hn'
      (Nat.le_of_succ_le hk) (fun j hj => hd2 j (hj.trans (Nat.lt_succ_self k))) hr.prev hdf.2
    have hsr : StepRecord (D.B k) (D.c k) ε (D.ρ x.prev.i.val) (D.tt k) x.prev := by
      rw [hn']
      exact hr.step
    obtain ⟨a, b, ha, hb, hmn, hsd⟩ := D.step_coords h hkK (hB k) hε (by rw [hn']; exact hρ)
      (by rw [hn']; exact hsz) hsr hdf.1 hd1 (by rw [hn']; exact hd2 k (Nat.lt_succ_self k))
    have hmem {v : ℝ} (hv : |v - 1 / 2| ≤ d) : v ∈ Set.Icc (0 : ℝ) 1 := by
      obtain ⟨h1, h2⟩ := abs_le.mp hv
      exact ⟨by linarith, by linarith⟩
    have hne : D.κ k ≠ D.κ' k := hκκ' k hkK k hkK
    set z := Function.update (Function.update z0 (D.κ k) a) (D.κ' k) b with hz
    have hzb : z (D.κ' k) = b := Function.update_self _ _ _
    have hza : z (D.κ k) = a := by
      rw [hz, Function.update_of_ne hne, Function.update_self]
    have hold (j : ℕ) (hj : j < k) : z (D.κ j) = z0 (D.κ j) ∧ z (D.κ' j) = z0 (D.κ' j) := by
      have hjK : j < K := hj.trans hkK
      refine ⟨?_, ?_⟩
      · rw [hz, Function.update_of_ne (hκκ' j hjK k hkK), Function.update_of_ne]
        exact fun e => hj.ne (hκ j hjK k hkK e)
      · rw [hz, Function.update_of_ne (fun e => hj.ne (hκ' j hjK k hkK e)), Function.update_of_ne]
        exact fun e => hκκ' k hkK j hjK e.symm
    refine ⟨z, fun c => ?_, fun c => ?_, fun u => ?_, ?_, D.matches_congr x.prev (fun j hj => hold j hj) hm⟩
    · by_cases h1 : c = D.κ' k
      · rw [h1, hzb]
        exact hmem hb
      · by_cases h2 : c = D.κ k
        · rw [h2, hza]
          exact hmem ha
        · rw [hz, Function.update_of_ne h1, Function.update_of_ne h2]
          exact hin c
    · by_cases h1 : c = D.κ' k
      · rw [h1, hzb]
        exact hb
      · by_cases h2 : c = D.κ k
        · rw [h2, hza]
          exact ha
        · rw [hz, Function.update_of_ne h1, Function.update_of_ne h2]
          exact hcl c
    · rw [Mn_base, hza]
      exact hmn u
    · rw [Sd_base, hzb]
      exact hsd

end FitData

/-- Two disjoint families of distinct coordinates of a cube of dimension `2K` for the `K` steps. -/
lemma exists_coords {K : ℕ} (hK : 0 < K) : ∃ κ κ' : ℕ → Fin (2 * K),
    (∀ j < K, ∀ j' < K, κ j = κ j' → j = j') ∧ (∀ j < K, ∀ j' < K, κ' j = κ' j' → j = j') ∧
      ∀ j < K, ∀ j' < K, κ j ≠ κ' j' := by
  refine ⟨fun j => ⟨j % K, by have := Nat.mod_lt j hK; omega⟩, fun j => ⟨K + j % K, by have := Nat.mod_lt j hK; omega⟩,
    fun j hj j' hj' e => ?_, fun j hj j' hj' e => ?_, fun j hj j' hj' e => ?_⟩
  · simpa [Nat.mod_eq_of_lt hj, Nat.mod_eq_of_lt hj'] using congrArg Fin.val e
  · simpa [Nat.mod_eq_of_lt hj, Nat.mod_eq_of_lt hj'] using congrArg Fin.val e
  · have := congrArg Fin.val e
    have := Nat.mod_lt j hK
    simp only at *
    omega

end TensorEngine.DyckTracking
