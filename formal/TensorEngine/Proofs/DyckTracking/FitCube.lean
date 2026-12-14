/- The slope and scale cubes of the fitted chain (P484 §10, P483 §14): the centre is the population chain, and the
   empirical slope and scale of a record sample sit at a cube parameter close to the centre. -/
import TensorEngine.Proofs.DyckTracking.FitClose
import TensorEngine.Proofs.DyckTracking.FitCenter
import TensorEngine.Proofs.DyckTracking.Avoid

open MeasureTheory Finset Real

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K p : ℕ} {R : ℝ} {U : Usage C M}

/-- The floor of a class at a profile: `floorScale` as a function of the profile. -/
def profFloor (n : PosProfile C) (c : C) : ℝ := √((minDim n.val : ℝ) / n.val c)

lemma profFloor_pos (n : PosProfile C) (c : C) : 0 < profFloor n c :=
  sqrt_pos.mpr (div_pos (Nat.cast_pos.mpr (minDim_pos n.property)) (Nat.cast_pos.mpr (n.property c)))

lemma profFloor_le_one (n : PosProfile C) (c : C) : profFloor n c ≤ 1 :=
  sqrt_le_one.mpr ((div_le_one (Nat.cast_pos.mpr (n.property c))).mpr (Nat.cast_le.mpr (minDim_le _ _)))

/-- The data of the fitted cube: the links, the per-step constants, the size, and the two cube coordinates of each step. -/
structure FitData (U : Usage C M) (p : ℕ) where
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

end TensorEngine.DyckTracking
