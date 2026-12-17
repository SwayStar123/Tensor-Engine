/- The slope and scale cubes of the fitted chain (P484 §10, P483 §14): the centre is the population chain, and the
   empirical slope and scale of a record sample sit at a cube parameter close to the centre. -/
import TensorEngine.Proofs.DyckTracking.FitClose
import TensorEngine.Proofs.DyckTracking.FitStep
import TensorEngine.Proofs.DyckTracking.Record

open MeasureTheory Finset Real

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K p : ℕ} {R : WithTop ℝ} {U : Usage C M L}
  {N : ι → PosProfile C}

/-- The floor of a class at a profile: `floorScale` as a function of the profile. -/
def profFloor (n : PosProfile C) (c : C) : ℝ := √((minDim n.val : ℝ) / n.val c)

lemma profFloor_pos (n : PosProfile C) (c : C) : 0 < profFloor n c :=
  sqrt_pos.mpr (div_pos (Nat.cast_pos.mpr (minDim_pos n.property)) (Nat.cast_pos.mpr (n.property c)))

lemma profFloor_le_one (n : PosProfile C) (c : C) : profFloor n c ≤ 1 :=
  sqrt_le_one.mpr ((div_le_one (Nat.cast_pos.mpr (n.property c))).mpr (Nat.cast_le.mpr (minDim_le _ _)))

/-- The data of the fitted cube over a family of profiles: the links, the per-step constants, the size, the two cube
coordinates of each step, the class read by the slot tests, and the scalar block: its cube coordinates, the box radius
around the population scalars and the θ-jets of the step features. -/
structure FitData (U : Usage C M L) (N : ι → PosProfile C) (p : ℕ) where
  cls : C
  tt : ℕ → ℕ
  B : ℕ → ℝ
  c : ℕ → ℕ
  ρ : ι → ℝ
  κ : ℕ → Fin p
  κ' : ℕ → Fin p
  κθ : Fin L → Fin p
  rθ : ι → ℝ
  Γ : ∀ j : ℕ, Row j → Mask L → Row L → ℝ

/-- The slope-cube coefficient `B_j ρ^c_j` of step `j` at a profile. -/
abbrev FitData.coef (D : FitData U N p) (i : ι) (j : ℕ) : ℝ := D.B j * D.ρ i ^ D.c j

lemma FitData.coef_nonneg {D : FitData U N p} (hB : ∀ j, 0 < D.B j) {i : ι} (hρ : 0 ≤ D.ρ i) (j : ℕ) :
    0 ≤ D.coef i j :=
  mul_nonneg (hB j).le (pow_nonneg hρ _)

/-- Lower end of the scale cube: `√pivot / 2`, zero at a dead step. -/
def scaleLo (U : Usage C M L) (j : ℕ) (n : PosProfile C) : ℝ := if 0 < pivot U n j then √(pivot U n j) / 2 else 0

/-- Length of the scale cube: `√pivot`, zero at a dead step. -/
def scaleLen (U : Usage C M L) (j : ℕ) (n : PosProfile C) : ℝ := if 0 < pivot U n j then √(pivot U n j) else 0

namespace FitData

variable (D : FitData U N p)

/-- The slope cube radius `R_j = B_j ρ^c_j span_j` of step `j` at a profile. -/
def rad (j : ℕ) (i : ι) : ℝ :=
  D.coef i j * (U.refocusSum (N i) j (D.tt j) + profFloor (N i) (U.skeleton.outputClass j))

/-- Lower end of the slope cube: `slope - R`, zero at a dead step. -/
def lc (j : ℕ) (i : ι) : ℝ := if 0 < pivot U (N i) j then slope U j (D.tt j) (N i) - D.rad j i else 0

/-- Length of the slope cube: `2R`, zero at a dead step. -/
def lr (j : ℕ) (i : ι) : ℝ := if 0 < pivot U (N i) j then 2 * D.rad j i else 0

/-- The scalar vector at a cube parameter: the box of radius `rθ` around the population scalars of step `j`. -/
def thz (j : ℕ) (i : ι) (z : Param p) : Row L :=
  fun l => thetaStar U (N i) j l + D.rθ i * (2 * z (D.κθ l) - 1)

/-- A θ-jet at step `j` on the box around the population scalars of `j`, pulled into the cube. -/
def pulled (j : ℕ) (i : ι) (Γ : Row j → Mask L → Row L → ℝ) (u : Row j) : Jet p :=
  pullJ D.κθ (cubeJ (thetaStar U (N i) j) (D.rθ i) (Γ u))

/-- The feature jet of step `j` on the cube: the θ-jet of the link feature. -/
abbrev featJ (j : ℕ) (i : ι) : Row j → Jet p := D.pulled j i (D.Γ j)

/-- The fitted mean of step `j`: the feature jet times an affine coordinate. -/
def Mn : ∀ k : ℕ, ι → Row k → Jet p := fun j i u =>
  mulJ (D.featJ j i u) (affJ (D.κ j) (D.lc j i) (D.lr j i))

/-- The fitted std of step `j`: an affine coordinate. -/
def Sd : ℕ → ι → Jet p := fun j i => affJ (D.κ' j) (scaleLo U j (N i)) (scaleLen U j (N i))

lemma pulled_base (j : ℕ) (i : ι) (Γ : Row j → Mask L → Row L → ℝ) (u : Row j) (z : Param p) :
    D.pulled j i Γ u (base p) z = Γ u (base L) (D.thz j i z) := by
  have hc : (univ.filter fun i : Fin L => base L i = true).card = 0 := by simp [base]
  rw [pulled, pullJ_base, cubeJ, hc, pow_zero, one_mul]
  rfl

lemma featJ_base (j : ℕ) (i : ι) (u : Row j) (z : Param p) :
    D.featJ j i u (base p) z = D.Γ j u (base L) (D.thz j i z) :=
  D.pulled_base j i (D.Γ j) u z

lemma Mn_base (j : ℕ) (i : ι) (u : Row j) (z : Param p) :
    D.Mn j i u (base p) z = D.Γ j u (base L) (D.thz j i z) * (D.lc j i + D.lr j i * z (D.κ j)) := by
  rw [Mn, mulJ_base, featJ_base, affJ_base]

lemma Sd_base (j : ℕ) (i : ι) (z : Param p) :
    D.Sd j i (base p) z = scaleLo U j (N i) + scaleLen U j (N i) * z (D.κ' j) := by
  simp [Sd, affJ_base]

end FitData

lemma slope_dead (h : Admissible U K) {k t : ℕ} (hk : k < K) (ht : Link U k t) {n : PosProfile C}
    (hg : ∀ j < K, PolyBounded (U.skeleton.freeze (moving U n) j)) (hz : pivot U n k = 0) : slope U k t n = 0 := by
  rcases ht with ⟨rfl, -⟩ | ht
  · simp [slope]
  · simp only [slope, ht.1, ite_true]
    exact zero_stein h hk ht n hg hz

lemma live_or_dead (h : Admissible U K) {k : ℕ} (hk : k < K) (n : PosProfile C) :
    0 < pivot U n k ∨ pivot U n k = 0 :=
  (h.pivot_nonneg hk n).lt_or_eq.imp id Eq.symm

namespace FitData

variable (D : FitData U N p) {j : ℕ}

/-- The cube parameter places the scalar coordinates at the sample's scalars: `z (κθ ℓ) = 1/2 + (θ̂ℓ - θ*ℓ) / (2 rθ)`. -/
def AtTheta (i : ι) {k : ℕ} (x : Sample U K R k) (z : Param p) : Prop :=
  ∀ ℓ, U.skeleton.time ℓ ≤ k → z (D.κθ ℓ) = 1 / 2 + (thetaHat x ℓ - thetaStar U (N i) k ℓ) / (2 * D.rθ i)

/-- At such a parameter the box point is the sample's scalars, up to the scalars not yet executed. -/
lemma thz_eq {i : ι} {k : ℕ} {x : Sample U K R k} {z : Param p} (hz : D.AtTheta i x z) (hrθ : 0 < D.rθ i) (ℓ : Fin L)
    (hℓ : U.skeleton.time ℓ ≤ k) : D.thz k i z ℓ = thetaHat x ℓ := by
  simp only [thz, hz ℓ hℓ]
  field_simp
  ring

/-- The θ-jets of the step features: the cube coordinates of the scalars are an order embedding apart from those of the
steps, the radius is at most one and at least the inverse size, the gates and moments have jets on the boxes of that
radius, every box inside a set holding those of a step carries a θ-jet of the link feature reading what the linked gate
reads, and a first use has none. -/
structure Jets (D : FitData U N p) (K : ℕ) : Prop where
  mono : StrictMono D.κθ
  sep : ∀ l, ∀ j < K, D.κθ l ≠ D.κ j ∧ D.κθ l ≠ D.κ' j
  rad : ∀ i, 0 < D.rθ i ∧ D.rθ i ≤ 1
  inv_rad : ∀ i, 1 ≤ D.rθ i * D.ρ i
  boxes : JetBoxes U K N D.rθ
  tjet : ∀ j < K, ∃ (S : Set (Row L)) (A : ℝ) (d e : ℕ), 0 ≤ A ∧ 1 ≤ d ∧
    (∀ i, Metric.closedBall (thetaStar U (N i) j) (D.rθ i) ⊆ S) ∧ ∀ (c : Row L) (r : ℝ), 0 < r → r ≤ 1 →
      Metric.closedBall c r ⊆ S → TJet (A * (2 + ‖c‖) ^ e) d c r (fun u θ => feature U j (D.tt j) θ u) (D.Γ j)
  reads : ∀ j < K, ∀ u v : Row j, (∀ i : Fin j, i.val ∈ U.reads (D.tt j) → u i = v i) → D.Γ j u = D.Γ j v
  zero : ∀ j < K, D.tt j = j → ∀ u a θ, D.Γ j u a θ = 0

/-- The structural hypotheses of a fitted cube: admissibility, polynomial scalar maps or bounded sizes, the θ-jets,
the links, positive step constants and distinct step coordinates. -/
structure Fitted (D : FitData U N p) (K : ℕ) : Prop where
  adm : Admissible U K
  maps : PolyMaps U ∨ ∃ s, ∀ i, D.ρ i ≤ s
  jets : D.Jets K
  link : ∀ j < K, Link U j (D.tt j)
  pos : ∀ j, 0 < D.B j
  kap : ∀ j < K, ∀ j' < K, D.κ j = D.κ j' → j = j'
  kap' : ∀ j < K, ∀ j' < K, D.κ' j = D.κ' j' → j = j'
  kapkap' : ∀ j < K, ∀ j' < K, D.κ j ≠ D.κ' j'

variable {D}

lemma Jets.base (hJ : D.Jets K) (hj : j < K) (i : ι) (u : Row j) (θ : Row L) :
    D.Γ j u (base L) θ = feature U j (D.tt j) θ u := by
  obtain ⟨S, A, d, e, -, -, hB, hT⟩ := hJ.tjet j hj
  exact congrFun ((hT _ _ (hJ.rad i).1 (hJ.rad i).2 (hB i)).at_base u) θ

lemma featJ_val (hJ : D.Jets K) (hj : j < K) (i : ι) (u : Row j) (z : Param p) :
    D.featJ j i u (base p) z = feature U j (D.tt j) (D.thz j i z) u := by
  rw [featJ_base, hJ.base hj i]

lemma Mn_base' (hJ : D.Jets K) (hj : j < K) (i : ι) (u : Row j) (z : Param p) :
    D.Mn j i u (base p) z = feature U j (D.tt j) (D.thz j i z) u * (D.lc j i + D.lr j i * z (D.κ j)) := by
  rw [Mn_base, hJ.base hj i]

lemma thz_centre (j : ℕ) (i : ι) : D.thz j i (fun _ => 1/2) = thetaStar U (N i) j := by
  funext l
  simp [thz]

variable (D)

lemma Mn_centre (hJ : D.Jets K) (h : Admissible U K) (hj : j < K) (ht : Link U j (D.tt j)) (i : ι)
    (u : Row j) : D.Mn j i u (base p) (fun _ => 1/2) = meanAt U (N i) j u := by
  rw [Mn_base' hJ hj, thz_centre, ht.mean h hj (N i)]
  rcases live_or_dead h hj (N i) with hp | hz
  · simp only [lc, lr, hp, ite_true]
    ring
  · simp only [lc, lr, (not_lt.mpr hz.le), ite_false, slope_dead h hj ht (hJ.boxes.jetted.growth i) hz]
    ring

lemma Sd_centre (h : Admissible U K) (hj : j < K) (i : ι) :
    D.Sd j i (base p) (fun _ => 1/2) = √(pivot U (N i) j) := by
  rw [Sd_base]
  rcases live_or_dead h hj (N i) with hp | hz
  · simp only [scaleLo, scaleLen, hp, ite_true]
    ring
  · simp [scaleLo, scaleLen, hz]

/-- At the cube centre the fitted chain is the population chain. -/
theorem chain_centre (hJ : D.Jets K) (h : Admissible U K) (htt : ∀ j < K, Link U j (D.tt j)) {k : ℕ} (hk : k ≤ K)
    (hpop : ∀ j < k, BoundedStep U N D.ρ j) (i : ι) :
    chainLaw D.Mn D.Sd k i (fun _ => 1/2) = lawAt U (N i) k :=
  chainLaw_centre (N := N) hpop (fun j hj i u => D.Mn_centre hJ h (hj.trans_le hk) (htt j (hj.trans_le hk)) i u)
    (fun j hj i => D.Sd_centre h (hj.trans_le hk) i) i

end FitData

lemma slope_ctl {ρ : ι → ℝ} (H : Population U N ρ K) {j t : ℕ} (hj : j < K) (ht : Link U j t) :
    ∃ (B : ℝ) (c : ℕ), 0 ≤ B ∧ ∀ i : ι, |slope U j t (N i)| ≤ B * ρ i ^ c * U.refocusSum (N i) j t := by
  rcases ht with ⟨rfl, -⟩ | ht
  · exact ⟨0, 0, le_rfl, fun i => by simp [slope]⟩
  · obtain ⟨B, c, hB, hb⟩ := H.steins j hj t ht
    exact ⟨B, c, hB, fun i => by simpa [slope, ht.1] using hb i⟩

namespace FitData

variable (D : FitData U N p)

/-- The slope cube is within a controlled multiple of the span of its step. -/
lemma mean_ctl (H : Population U N D.ρ K) (h1 : ∀ i, 1 ≤ D.ρ i) (hB : ∀ j, 0 ≤ D.B j) {j : ℕ} (hj : j < K)
    (ht : Link U j (D.tt j)) : ∃ (B : ℝ) (c : ℕ), 0 ≤ B ∧ ∀ i : ι, |D.lc j i| + |D.lr j i| ≤
      B * D.ρ i ^ c * (U.refocusSum (N i) j (D.tt j) + profFloor (N i) (U.skeleton.outputClass j)) := by
  obtain ⟨Bs, cs, hBs, hs⟩ := slope_ctl H hj ht
  have hBj := hB j
  refine ⟨Bs + 3 * D.B j, max cs (D.c j), by positivity, fun i => ?_⟩
  have hρ := h1 i
  have hr := refocus_nonneg U (N i) j (D.tt j)
  have hf := profFloor_pos (N i) (U.skeleton.outputClass j)
  have hR : 0 ≤ D.rad j i := by
    unfold rad
    positivity
  have e1 : D.ρ i ^ cs ≤ D.ρ i ^ max cs (D.c j) := pow_le_pow_right₀ hρ (le_max_left _ _)
  have e2 : D.ρ i ^ D.c j ≤ D.ρ i ^ max cs (D.c j) := pow_le_pow_right₀ hρ (le_max_right _ _)
  by_cases hp : 0 < pivot U (N i) j
  · simp only [lc, lr, hp, ite_true]
    have hrad : D.rad j i ≤ D.B j * D.ρ i ^ max cs (D.c j) *
      (U.refocusSum (N i) j (D.tt j) + profFloor (N i) (U.skeleton.outputClass j)) := by
      unfold rad FitData.coef
      gcongr
    calc |slope U j (D.tt j) (N i) - D.rad j i| + |2 * D.rad j i| ≤ |slope U j (D.tt j) (N i)| + D.rad j i + 2 *
        D.rad j i := by
          rw [abs_of_nonneg (by linarith : 0 ≤ 2 * D.rad j i)]
          have := abs_sub (slope U j (D.tt j) (N i)) (D.rad j i)
          rw [abs_of_nonneg hR] at this
          linarith
      _ ≤ Bs * D.ρ i ^ cs * U.refocusSum (N i) j (D.tt j) + 3 * D.rad j i := by linarith [hs i]
      _ ≤ _ := by
          have : Bs * D.ρ i ^ cs * U.refocusSum (N i) j (D.tt j) ≤ Bs * D.ρ i ^ max cs (D.c j) *
              (U.refocusSum (N i) j (D.tt j) + profFloor (N i) (U.skeleton.outputClass j)) := by
            gcongr
            linarith
          nlinarith
  · simp only [lc, lr, hp, ite_false, abs_zero, add_zero]
    have := hB j
    positivity

lemma featJ_zero (hJ : D.Jets K) (hj : j < K) (he : D.tt j = j) (i : ι) (u : Row j) (a : Mask p)
    (x : Param p) :
    D.featJ j i u a x = 0 := by
  simp [featJ, pulled, pullJ, cubeJ, hJ.zero j hj he]

/-- A pulled θ-jet, read at the coordinates `t` reads, is a parametrised oscillation with controlled amplitude. -/
lemma pulled_posc (hJ : D.Jets K) (h1 : ∀ i, 1 ≤ D.ρ i) {j t : ℕ} {g : Row j → Row L → ℝ}
    {Γ : Row j → Mask L → Row L → ℝ} {A : ℝ} {d e : ℕ}
    {S : Set (Row L)} (hB : ∀ i, Metric.closedBall (thetaStar U (N i) j) (D.rθ i) ⊆ S)
    (hT : ∀ (c : Row L) (r : ℝ), 0 < r → r ≤ 1 → Metric.closedBall c r ⊆ S → TJet (A * (2 + ‖c‖) ^ e) d c r g Γ)
    (hS : ∀ u v : Row j, (∀ i : Fin j, i.val ∈ U.reads t → u i = v i) → Γ u = Γ v)
    (hθ : Ctl D.ρ fun i => ‖thetaStar U (N i) j‖) :
    ∃ V₀ : ι → ℝ, Ctl D.ρ V₀ ∧ ∀ i, POsc (V₀ i) d (fun _ => touched U t) (D.pulled j i Γ) := by
  refine ⟨fun i => 2 ^ L * (A * (2 + ‖thetaStar U (N i) j‖) ^ e) * 2,
    ((Ctl.const _ (2 ^ L)).mul h1 ((Ctl.const _ A).mul h1 (((Ctl.const _ 2).add h1 hθ).pow h1 e))).mul h1
      (Ctl.const _ 2), fun i => ?_⟩
  exact (hT (thetaStar U (N i) j) (D.rθ i) (hJ.rad i).1 (hJ.rad i).2 (hB i)).posc_pull hJ.mono (hJ.rad i).1.le
    (hJ.rad i).2 hS

/-- The feature jets of the steps are parametrised oscillations with controlled amplitude. -/
lemma hjet (hJ : D.Jets K) (h1 : ∀ i, 1 ≤ D.ρ i) (hθ : ∀ j < K, Ctl D.ρ fun i => ‖thetaStar U (N i) j‖) :
    ∀ j < K, ∃ (V₀ : ι → ℝ) (d : ℕ), 1 ≤ d ∧ Ctl D.ρ V₀ ∧
      ∀ i, POsc (V₀ i) d (fun _ => touched U (D.tt j)) (D.featJ j i) := by
  intro j hj
  obtain ⟨S, A, d, e, hA, hd, hB, hT⟩ := hJ.tjet j hj
  obtain ⟨V₀, hV₀, hP⟩ := D.pulled_posc hJ h1 hB hT (hJ.reads j hj) (hθ j hj)
  exact ⟨V₀, d, hd, hV₀, hP⟩

/-- Every step of the fitted chain is a parametrised transition. -/
theorem psteps (hJ : D.Jets K) (hθ : ∀ j < K, Ctl D.ρ fun i => ‖thetaStar U (N i) j‖) (h : Admissible U K)
    (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ i, 1 ≤ D.ρ i)
    (hρ : ∀ i, size U K (N i) ≤ D.ρ i) (hB : ∀ j, 0 ≤ D.B j) (H : Population U N D.ρ K) :
    ∀ k ≤ K, ∀ j < k, PStep U D.ρ (fitWeights U N fun i => profFloor (N i)) (chainLaw D.Mn D.Sd) D.Mn D.Sd j :=
  psteps_affine (N := N) (fl := fun i => profFloor (N i)) (lc := D.lc) (lr := D.lr) (qc := fun j i => scaleLo U j (N i))
    (qr := fun j i => scaleLen U j (N i))
    (κ := D.κ) (κ' := D.κ') (Fe := D.featJ) h htt h1 hρ (fun _ _ => profFloor_pos _ _)
    (fun _ _ => profFloor_le_one _ _) (D.hjet hJ h1 hθ)
    (fun j hj he i u a x => D.featJ_zero hJ hj ((htt j hj).eq_of_partners_empty he) i u a x)
    (fun _ _ _ => rfl) (fun _ _ _ => rfl) (fun j hj => D.mean_ctl H h1 hB hj (htt j hj)) (fun j hj => by
      rcases (H.pivots j hj).1 with hz | hp
      · refine .inr fun i => ?_
        have := hz i
        have h0 : ¬ 0 < pivot U (N i) j := this.not_gt
        simp [lc, lr, scaleLo, scaleLen, h0]
      · refine .inl ⟨fun i => √(pivotFloor U K (N i)) / 2, fun i => √(pivot U (N i) j) * (3 / 2), ?_, ?_, fun i => ?_⟩
        · exact (Ctl.sqrt h1 (H.pivots j hj).2 fun i => h.pivot_nonneg hj (N i)).mul h1 (Ctl.const D.ρ (3 / 2))
        · exact ((ctl_inv_sqrt_pivotFloor (U := U) (N := N) (k := K) h1 hρ).mul h1 (Ctl.const D.ρ 2)).mono
            fun i => by rw [inv_div, div_eq_inv_mul]
        · have hs : √(pivotFloor U K (N i)) ≤ √(pivot U (N i) j) := sqrt_le_sqrt (pivotFloor_le_pivot hj (hp i))
          have h0 := sqrt_pos.mpr (hp i)
          have hf := sqrt_pos.mpr (pivotFloor_pos (U := U) (k := K) (n := N i))
          have hpn : 0 < pivot U (N i) j := hp i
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

variable (D : FitData U N p)

/-- The matching of a parameter only reads the coordinates of the steps it covers and the scalar block. -/
lemma matches_congr (hJ : D.Jets K) {i : ι} {z z0 : Param p} (hθ : ∀ l, z (D.κθ l) = z0 (D.κθ l)) :
    ∀ {k} (x : Sample U K R k), k ≤ K → (∀ j < k, z (D.κ j) = z0 (D.κ j) ∧ z (D.κ' j) = z0 (D.κ' j)) →
      Matches i D.tt D.Mn D.Sd z0 x → Matches i D.tt D.Mn D.Sd z x
  | 0, _, _, _, _ => trivial
  | k+1, x, hK, hc, hm => by
    obtain ⟨h1, h2, h3⟩ := hm
    obtain ⟨hk, hk'⟩ := hc k (Nat.lt_succ_self k)
    have hz (i : ι) : D.thz k i z = D.thz k i z0 := funext fun l => by simp only [thz, hθ l]
    refine ⟨fun u => ?_, ?_, matches_congr hJ hθ x.prev (Nat.le_of_succ_le hK)
      (fun j hj => hc j (hj.trans (Nat.lt_succ_self k))) h3⟩
    · have := h1 u
      rw [Mn_base' hJ hK] at this ⊢
      rwa [hz, hk]
    · rw [Sd_base, hk', ← Sd_base]
      exact h2

/-- The slope and scale coordinates of one live or dead step of a record sample, within `d` of the centre. -/
lemma step_coords (h : Admissible U K) {k : ℕ} (hk : k < K) (hB : 0 < D.B k) {ε d : ℝ}
    (hε : 0 ≤ ε) {i : ι} {y : Sample U K R k} (hi : y.i.val = N i) (hρ : 1 ≤ D.ρ i)
    (hsz : size U K (N i) ≤ D.ρ i) (hsr : StepRecord (D.B k) (D.c k) ε (D.ρ i) (D.tt k) y)
    (hdead : pivot U (N i) k = 0 → scaleHat y = 0 ∧ slopeHat y (D.tt k) = 0)
    (hd1 : ε / 2 ≤ d) (hd2 : D.coef i k * ε * D.ρ i ≤ d) :
    ∃ a b : ℝ, |a - 1 / 2| ≤ d ∧ |b - 1 / 2| ≤ d ∧
      (∀ u, feature U k (D.tt k) (thetaHat y) u * (D.lc k i + D.lr k i * a) =
        slopeHat y (D.tt k) * feature U k (D.tt k) (thetaHat y) u) ∧
      scaleLo U k (N i) + scaleLen U k (N i) * b = scaleHat y := by
  have hsl : |slopeHat y (D.tt k) - slope U k (D.tt k) (N i)| ≤ D.coef i k * ε *
      (U.refocusSum (N i) k (D.tt k) + profFloor (N i) (U.skeleton.outputClass k)) := by
    rw [← hi]
    exact hsr.slope
  have hsc : |scaleHat y ^ 2 - pivot U (N i) k| ≤ D.coef i k * ε := by
    rw [← hi]
    exact hsr.scale
  have hd0 : 0 ≤ d := hd1.trans' (by positivity)
  rcases live_or_dead h hk (N i) with hp | hz
  · have hs0 : 0 ≤ scaleHat y := sqrt_nonneg _
    have hrad : 0 < D.rad k i := by
      unfold rad
      have := profFloor_pos (N i) (U.skeleton.outputClass k)
      have := refocus_nonneg U (N i) k (D.tt k)
      have : 0 < D.ρ i := zero_lt_one.trans_le hρ
      positivity
    have hlr : D.lr k i = 2 * D.rad k i := by simp only [lr, hp, ite_true]
    have hlc : D.lc k i = slope U k (D.tt k) (N i) - D.rad k i := by simp only [lc, hp, ite_true]
    have hq := sqrt_pos.mpr hp
    refine ⟨(slopeHat y (D.tt k) - D.lc k i) / D.lr k i,
      (scaleHat y - √(pivot U (N i) k) / 2) / √(pivot U (N i) k),
      ?_, ?_, fun u => ?_, ?_⟩
    · have e : (slopeHat y (D.tt k) - D.lc k i) / D.lr k i - 1 / 2 =
          (slopeHat y (D.tt k) - slope U k (D.tt k) (N i)) / (2 * D.rad k i) := by
        rw [hlr, hlc]
        field_simp
        ring
      rw [e, abs_div, abs_of_pos (by positivity : 0 < 2 * D.rad k i), div_le_iff₀ (by positivity)]
      unfold rad at hrad ⊢
      have h4 := mul_le_mul_of_nonneg_right hd1 hrad.le
      linarith [hsl]
    · refine (scale_dev hs0 hp).trans ?_
      have hρp : 1 ≤ D.ρ i * pivot U (N i) k :=
        (one_le_size_mul_pivot hk hp).trans (mul_le_mul_of_nonneg_right hsz hp.le)
      rw [div_le_iff₀ hp]
      refine hsc.trans ?_
      have h0 : 0 ≤ D.coef i k * ε := by
        have : 0 < D.ρ i := zero_lt_one.trans_le hρ
        have := hB
        positivity
      calc D.coef i k * ε ≤ D.coef i k * ε * (D.ρ i * pivot U (N i) k) :=
            le_mul_of_one_le_right h0 hρp
        _ = D.coef i k * ε * D.ρ i * pivot U (N i) k := by ring
        _ ≤ d * pivot U (N i) k := mul_le_mul_of_nonneg_right hd2 hp.le
    · have hl0 : D.lr k i ≠ 0 := by
        rw [hlr]
        positivity
      have e : D.lc k i + D.lr k i * ((slopeHat y (D.tt k) - D.lc k i) / D.lr k i) =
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

/-- With the scalar coordinates fixed, a record sample has a cube parameter within `d` of the centre that reproduces
its fitted slopes and scales. -/
lemma exists_param_aux (hJ : D.Jets K) (h : Admissible U K) (hB : ∀ j, 0 < D.B j) (i : ι)
    (hρ : 1 ≤ D.ρ i) (hsz : size U K (N i) ≤ D.ρ i) (htt : ∀ j < K, Link U j (D.tt j))
    (hκ : ∀ j < K, ∀ j' < K, D.κ j = D.κ j' → j = j')
    (hκ' : ∀ j < K, ∀ j' < K, D.κ' j = D.κ' j' → j = j') (hκκ' : ∀ j < K, ∀ j' < K, D.κ j ≠ D.κ' j')
    (hθκ : ∀ l, ∀ j < K, D.κθ l ≠ D.κ j) (hθκ' : ∀ l, ∀ j < K, D.κθ l ≠ D.κ' j)
    {ε d : ℝ} (hε : 0 ≤ ε) (hd1 : ε / 2 ≤ d) (hd : d ≤ 1 / 2) {zθ : Param p} (hin : inside zθ)
    (hcl : ∀ c, |zθ c - 1 / 2| ≤ d) (Q : Fin L → Prop) :
    ∀ {k} (x : Sample U K R k), x.i.val = N i → k ≤ K → (∀ j < k, D.coef i j * ε * D.ρ i ≤ d) →
      Record D.B D.c ε (D.ρ i) D.tt x → DeadFit D.tt x → (∀ ℓ, U.skeleton.time ℓ < k → Q ℓ) →
      (∀ ℓ, Q ℓ → U.skeleton.time ℓ ≤ k → zθ (D.κθ ℓ) =
        1 / 2 + (thetaHat x ℓ - thetaStar U (N i) k ℓ) / (2 * D.rθ i)) →
      ∃ z, inside z ∧ (∀ j, |z j - 1 / 2| ≤ d) ∧ (∀ l, z (D.κθ l) = zθ (D.κθ l)) ∧ Matches i D.tt D.Mn D.Sd z x
  | 0, _, _, _, _, _, _, _, _ => ⟨zθ, hin, hcl, fun _ => rfl, trivial⟩
  | k+1, x, hn, hk, hd2, hr, hdf, hQ, hθ => by
    have hkK : k < K := hk
    have hn' : x.prev.i.val = N i := hn
    have hrθ := (hJ.rad i).1
    have hθ' : ∀ ℓ, Q ℓ → U.skeleton.time ℓ ≤ k → zθ (D.κθ ℓ) =
        1 / 2 + (thetaHat x.prev ℓ - thetaStar U (N i) k ℓ) / (2 * D.rθ i) := fun ℓ hQℓ hℓ => by
      have e : thetaStar U (N i) (k + 1) ℓ = thetaStar U (N i) k ℓ :=
        windowPopulation_slot_preserved (moving U (N i)) k.le_succ ℓ hℓ
      rw [hθ ℓ hQℓ (hℓ.trans k.le_succ), thetaHat_prev x hℓ, e]
    obtain ⟨z0, hin0, hcl0, hθz, hm⟩ := exists_param_aux hJ h hB i hρ hsz htt hκ hκ' hκκ' hθκ hθκ' hε hd1 hd hin hcl Q
      x.prev hn' (Nat.le_of_succ_le hk) (fun j hj => hd2 j (hj.trans (Nat.lt_succ_self k))) hr.prev hdf.2
      (fun ℓ hℓ => hQ ℓ (hℓ.trans (Nat.lt_succ_self k))) hθ'
    obtain ⟨a, b, ha, hb, hmn, hsd⟩ := D.step_coords h hkK (hB k) hε hn' hρ hsz hr.step
      (fun hz => hdf.1 (by
        rw [hn]
        exact hz)) hd1 (hd2 k (Nat.lt_succ_self k))
    have hmem {v : ℝ} (hv : |v - 1 / 2| ≤ d) : v ∈ Set.Icc (0 : ℝ) 1 := by
      obtain ⟨h1, h2⟩ := abs_le.mp hv
      exact ⟨by linarith, by linarith⟩
    have hne : D.κ k ≠ D.κ' k := hκκ' k hkK k hkK
    set z := Function.update (Function.update z0 (D.κ k) a) (D.κ' k) b with hz
    have hzb : z (D.κ' k) = b := Function.update_self _ _ _
    have hza : z (D.κ k) = a := by
      rw [hz, Function.update_of_ne hne, Function.update_self]
    have hzθ (l : Fin L) : z (D.κθ l) = z0 (D.κθ l) := by
      rw [hz, Function.update_of_ne (hθκ' l k hkK), Function.update_of_ne (hθκ l k hkK)]
    have hold (j : ℕ) (hj : j < k) : z (D.κ j) = z0 (D.κ j) ∧ z (D.κ' j) = z0 (D.κ' j) := by
      have hjK : j < K := hj.trans hkK
      refine ⟨?_, ?_⟩
      · rw [hz, Function.update_of_ne (hκκ' j hjK k hkK), Function.update_of_ne]
        exact fun e => hj.ne (hκ j hjK k hkK e)
      · rw [hz, Function.update_of_ne (fun e => hj.ne (hκ' j hjK k hkK e)), Function.update_of_ne]
        exact fun e => hκκ' k hkK j hjK e.symm
    refine ⟨z, fun c => ?_, fun c => ?_, fun l => (hzθ l).trans (hθz l), fun u => ?_, ?_,
      D.matches_congr hJ hzθ x.prev (Nat.le_of_succ_le hk) (fun j hj => hold j hj) hm⟩
    · by_cases h1 : c = D.κ' k
      · rw [h1, hzb]
        exact hmem hb
      · by_cases h2 : c = D.κ k
        · rw [h2, hza]
          exact hmem ha
        · rw [hz, Function.update_of_ne h1, Function.update_of_ne h2]
          exact hin0 c
    · by_cases h1 : c = D.κ' k
      · rw [h1, hzb]
        exact hb
      · by_cases h2 : c = D.κ k
        · rw [h2, hza]
          exact ha
        · rw [hz, Function.update_of_ne h1, Function.update_of_ne h2]
          exact hcl0 c
    · have hth : ∀ ℓ, U.skeleton.time ℓ ≤ k → D.thz k i z ℓ = thetaHat x.prev ℓ := fun ℓ hℓ => by
        have e1 : z (D.κθ ℓ) = 1 / 2 + (thetaHat x.prev ℓ - thetaStar U (N i) k ℓ) / (2 * D.rθ i) :=
          ((hzθ ℓ).trans (hθz ℓ)).trans (hθ' ℓ (hQ ℓ (Nat.lt_succ_of_le hℓ)) hℓ)
        simp only [thz, e1]
        field_simp
        ring
      rw [Mn_base' hJ hkK, hza,
        feature_visible (htt k hkK).le (fun ℓ hℓ => hth ℓ hℓ)]
      exact hmn u
    · rw [Sd_base, hzb]
      exact hsd

/-- A record sample whose scalars are within `e` has a cube parameter within `d` of the centre that reproduces its
fitted slopes and scales and sits at its scalars: `z (κθ ℓ) = 1/2 + (θ̂ℓ - θ*ℓ) / (2 rθ)`. -/
theorem exists_param (hF : D.Fitted K) (i : ι) (hρ : 1 ≤ D.ρ i) (hsz : size U K (N i) ≤ D.ρ i)
    {ε d e : ℝ} (hε : 0 ≤ ε) (hd1 : ε / 2 ≤ d) (hd : d ≤ 1 / 2)
    (he : e ≤ 2 * D.rθ i * d) {k : ℕ} (x : Sample U K R k) (hn : x.i.val = N i) (hk : k ≤ K)
    (hc : ∀ j < k, D.coef i j * ε * D.ρ i ≤ d) (hr : Record D.B D.c ε (D.ρ i) D.tt x) (hdf : DeadFit D.tt x)
    (Q : Fin L → Prop) (hQ : ∀ ℓ, U.skeleton.time ℓ < k → Q ℓ)
    (hθ : ∀ ℓ, Q ℓ → U.skeleton.time ℓ ≤ k → θerr x ℓ ≤ e) :
    ∃ z, inside z ∧ (∀ j, |z j - 1 / 2| ≤ d) ∧
      (∀ ℓ, Q ℓ → U.skeleton.time ℓ ≤ k → z (D.κθ ℓ) = 1 / 2 + (thetaHat x ℓ - thetaStar U (N i) k ℓ) / (2 * D.rθ i)) ∧
      Matches i D.tt D.Mn D.Sd z x := by
  have hrθ := (hF.jets.rad i).1
  have hinj := hF.jets.mono.injective
  classical
  let zθ : Param p := fun c => if hc : ∃ ℓ, D.κθ ℓ = c ∧ Q ℓ ∧ U.skeleton.time ℓ ≤ k then
    1 / 2 + (thetaHat x hc.choose - thetaStar U (N i) k hc.choose) / (2 * D.rθ i) else 1 / 2
  have hzθ : ∀ ℓ, Q ℓ → U.skeleton.time ℓ ≤ k → zθ (D.κθ ℓ) =
      1 / 2 + (thetaHat x ℓ - thetaStar U (N i) k ℓ) / (2 * D.rθ i) := fun ℓ hQℓ hℓ => by
    have hc : ∃ l, D.κθ l = D.κθ ℓ ∧ Q l ∧ U.skeleton.time l ≤ k := ⟨ℓ, rfl, hQℓ, hℓ⟩
    simp only [zθ, dif_pos hc, hinj hc.choose_spec.1]
  have hcl : ∀ c, |zθ c - 1 / 2| ≤ d := fun c => by
    simp only [zθ]
    split_ifs with hc
    · have h1 := hθ hc.choose hc.choose_spec.2.1 hc.choose_spec.2.2
      have h2 : |thetaHat x hc.choose - thetaStar U (N i) k hc.choose| ≤ e := by
        simpa only [θerr, hn] using h1
      rw [add_sub_cancel_left, abs_div, abs_of_pos (by positivity : 0 < 2 * D.rθ i), div_le_iff₀ (by positivity)]
      nlinarith
    · simpa using (by linarith : 0 ≤ d)
  have hin : inside zθ := fun c => by
    obtain ⟨h1, h2⟩ := abs_le.mp (hcl c)
    exact ⟨by linarith, by linarith⟩
  obtain ⟨z, hz, hzc, hzt, hm⟩ := D.exists_param_aux hF.jets hF.adm hF.pos i hρ hsz hF.link hF.kap hF.kap' hF.kapkap'
    (fun l j hj => (hF.jets.sep l j hj).1) (fun l j hj => (hF.jets.sep l j hj).2) hε hd1 hd hin hcl Q x hn hk
    hc hr hdf hQ hzθ
  exact ⟨z, hz, hzc, fun ℓ hQℓ hℓ => (hzt ℓ).trans (hzθ ℓ hQℓ hℓ), hm⟩

end FitData

end TensorEngine.DyckTracking
