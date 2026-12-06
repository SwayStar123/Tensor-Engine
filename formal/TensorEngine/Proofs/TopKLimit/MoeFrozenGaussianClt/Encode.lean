import TensorEngine.Proofs.Blocks.GaussRows
import TensorEngine.Proofs.CLT.GaussianMatrix
import TensorEngine.Proofs.Programs.Degenerate.Cvp
import TensorEngine.Proofs.Programs.Initial.Law
import TensorEngine.Proofs.Programs.K4
import TensorEngine.Proofs.TopKLimit.MoeFrozenGaussianClt.Core

/-! Compile the held-selection logits under a regular update map to mean readouts on a common Gaussian tape. -/

open MeasureTheory Filter Topology
noncomputable section
namespace TensorEngine.TopKLimit.FrozenClt
open Programs

abbrev Col (N : ℕ) := ∀ n, MoeW N n → Vec n

def mean {N} (x : Col N) (n) (w : MoeW N n) := (∑ i, x n w i) / n

/-- Local C¹,¹ regularity for functions of stored moments. -/
abbrev ScalarSmooth {k} (f : Vec k → ℝ) : Prop := LocC11 f

private lemma norm_smul_sub_smul_le {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {a b : ℝ} {u v : E} {A B d : ℝ}
    (hb : ‖b‖ ≤ A) (hu : ‖u‖ ≤ B) (hab : ‖a - b‖ ≤ A * d)
    (huv : ‖u - v‖ ≤ B * d) (hd : 0 ≤ d) :
    ‖a • u - b • v‖ ≤ 2 * (A * B) * d := by
  have heq : a • u - b • v = (a - b) • u + b • (u - v) := by
    rw [sub_smul, smul_sub]
    abel
  have hA := (norm_nonneg b).trans hb
  have hB := (norm_nonneg u).trans hu
  calc
    _ ≤ ‖(a - b) • u‖ + ‖b • (u - v)‖ := by
      rw [heq]
      exact norm_add_le _ _
    _ ≤ (A * d) * B + A * (B * d) := by
      simp only [norm_smul]
      gcongr
    _ = _ := by ring

/-- A weighted derivative has a common bound for its size and its Lipschitz constant on balls. -/
private lemma C11Wn.fderiv_envelope {m} {g : Vec m → ℝ} (hg : C11Wn g) :
    ∃ A ≥ (0 : ℝ), ∃ q : ℕ, ∀ T ≥ (0 : ℝ), ∀ u v : Vec m, ‖u‖ ≤ T → ‖v‖ ≤ T →
      ‖fderiv ℝ g u‖ ≤ A * (1 + T + T)^q ∧
      ‖fderiv ℝ g u - fderiv ℝ g v‖ ≤ A * (1 + T + T)^q * ‖u - v‖ := by
  obtain ⟨_, L, p, hL⟩ := hg
  let A := ‖fderiv ℝ g 0‖ + max L 0
  have hA : 0 ≤ A := by
    dsimp [A]
    positivity
  refine ⟨A, hA, p + 1, fun T hT u v hu hv => ?_⟩
  let r := 1 + T + T
  have hr : 1 ≤ r := by
    dsimp [r]
    linarith
  have hdiff (w : Vec m) (hw : ‖w‖ ≤ T) :
      ‖fderiv ℝ g u - fderiv ℝ g w‖ ≤ max L 0 * r^p * ‖u - w‖ :=
    (hL u w).trans (by
      have hb : 1 + ‖u‖ + ‖w‖ ≤ r := add_le_add (add_le_add le_rfl hu) hw
      gcongr
      exact le_max_left _ _)
  constructor
  · calc
      _ ≤ ‖fderiv ℝ g u - fderiv ℝ g 0‖ + ‖fderiv ℝ g 0‖ := norm_le_norm_sub_add _ _
      _ ≤ max L 0 * r^p * ‖u‖ + ‖fderiv ℝ g 0‖ := by
        simpa using add_le_add_right (hdiff 0 (by simpa using hT)) ‖fderiv ℝ g 0‖
      _ ≤ A * r^(p + 1) := by
        rw [show A = ‖fderiv ℝ g 0‖ + max L 0 from rfl, add_comm ‖fderiv ℝ g 0‖, add_mul]
        apply add_le_add
        · rw [pow_succ, ← mul_assoc]
          gcongr
          exact hu.trans (by
            dsimp [r]
            linarith)
        · exact le_mul_of_one_le_right (norm_nonneg _) (one_le_pow₀ hr)
  · refine (hdiff v hv).trans ?_
    gcongr
    · exact le_add_of_nonneg_left (norm_nonneg _)
    · exact Nat.le_succ p

/-- A finite family of slots has a common envelope in the supremum norm. -/
private lemma slot_family_envelope {m} {f : Fin m → Slot} (hf : ∀ a, Regular (f a))
    (k : ℕ) (s : Vec k) :
    let F (z : Vec k × Vec k) : Vec m := fun a => f a k z.1 z.2
    ∃ δ > 0, ∃ C ≥ (0 : ℝ), ∃ p : ℕ, ∀ R ≥ (0 : ℝ), ∀ x y,
      ‖x.1 - s‖ < δ → ‖y.1 - s‖ < δ → ‖x.2‖ ≤ R → ‖y.2‖ ≤ R →
      DifferentiableAt ℝ F x ∧ ‖F x‖ ≤ C * (1 + R)^p ∧
      ‖fderiv ℝ F x‖ ≤ C * (1 + R)^p ∧
      ‖F x - F y‖ ≤ C * (1 + R)^p * ‖x - y‖ ∧
      ‖fderiv ℝ F x - fderiv ℝ F y‖ ≤ C * (1 + R)^p * ‖x - y‖ := by
  classical
  dsimp only
  choose δ hδ C hC p h using fun a => (hf a).row_envelope k s
  let U := insert (1 : ℝ) (Finset.univ.image δ)
  have hU : U.Nonempty := ⟨1, Finset.mem_insert_self _ _⟩
  let r := U.min' hU
  have hr : 0 < r := by
    change 0 < U.min' hU
    have hm := Finset.min'_mem U hU
    rcases Finset.mem_insert.mp hm with hm | hm
    · rw [hm]
      exact zero_lt_one
    · obtain ⟨a, _, ha⟩ := Finset.mem_image.mp hm
      rw [← ha]
      exact hδ a
  let A := ∑ a, C a
  let q := ∑ a, p a
  have hA : 0 ≤ A := Finset.sum_nonneg fun a _ => hC a
  refine ⟨r, hr, A, hA, q, fun R hR x y hx hy hxR hyR => ?_⟩
  have hb (a : Fin m) : C a * (1 + R)^p a ≤ A * (1 + R)^q := by
    have hbase : 1 ≤ 1 + R := by linarith
    gcongr
    · exact Finset.single_le_sum (fun b _ => hC b) (Finset.mem_univ a)
    · exact Finset.single_le_sum (fun b _ => Nat.zero_le (p b)) (Finset.mem_univ a)
  have hsmall (a : Fin m) : r ≤ δ a :=
    Finset.min'_le U _ (Finset.mem_insert_of_mem (Finset.mem_image.mpr ⟨a, Finset.mem_univ _, rfl⟩))
  have est (a : Fin m) := h a R hR x y (hx.trans_le (hsmall a)) (hy.trans_le (hsmall a)) hxR hyR
  have deriv (z : Vec k × Vec k) (hz : ‖z.1 - s‖ < r) (hzR : ‖z.2‖ ≤ R) :
      HasFDerivAt (fun z a => f a k z.1 z.2)
        (ContinuousLinearMap.pi fun a => fderiv ℝ (Function.uncurry (f a k)) z) z :=
    hasFDerivAt_pi.mpr fun a => (h a R hR z z (hz.trans_le (hsmall a))
      (hz.trans_le (hsmall a)) hzR hzR).1.hasFDerivAt
  have hbound : 0 ≤ A * (1 + R)^q := by positivity
  refine ⟨(deriv x hx hxR).differentiableAt, ?_, ?_, ?_, ?_⟩
  · exact (pi_norm_le_iff_of_nonneg hbound).2 fun a => (est a).2.1.trans (hb a)
  · rw [(deriv x hx hxR).fderiv]
    exact ContinuousLinearMap.norm_pi_le_of_le (fun a => (est a).2.2.1.trans (hb a)) hbound
  · exact (pi_norm_le_iff_of_nonneg (mul_nonneg hbound (norm_nonneg _))).2 fun a =>
      (est a).2.2.2.1.trans (mul_le_mul_of_nonneg_right (hb a) (norm_nonneg _))
  · rw [(deriv x hx hxR).fderiv, (deriv y hy hyR).fderiv]
    change ‖ContinuousLinearMap.pi (fun a =>
      fderiv ℝ (Function.uncurry (f a k)) x - fderiv ℝ (Function.uncurry (f a k)) y)‖ ≤ _
    exact ContinuousLinearMap.norm_pi_le_of_le (fun a =>
      (est a).2.2.2.2.trans (mul_le_mul_of_nonneg_right (hb a) (norm_nonneg _)))
      (mul_nonneg hbound (norm_nonneg (x - y)))

/-- Weighted smooth maps of finite row families preserve slot regularity. -/
lemma regular_map {m} {f : Fin m → Slot} (hf : ∀ a, Regular (f a)) {g : Vec m → ℝ} (hg : C11Wn g) :
    Regular (fun k s z => g (fun a => f a k s z)) := by
  intro k s
  obtain ⟨δ, hδ, C, hC, p, hf⟩ := slot_family_envelope hf k s
  obtain ⟨A, hA, q, hdg⟩ := C11Wn.fderiv_envelope hg
  let K := A * (1 + C + C)^q
  refine ⟨δ, hδ, 2 * (K * C) * (1 + C), p * q + (p + p), ?_⟩
  intro x y hx hy
  let R := ‖x.2‖ + ‖y.2‖
  let r := 1 + R
  let T := C * r^p
  have hR : 0 ≤ R := by positivity
  have hr : 1 ≤ r := by
    dsimp [r]
    linarith
  have hrp : 1 ≤ r^p := one_le_pow₀ hr
  have hT : 0 ≤ T := by positivity
  have hxR : ‖x.2‖ ≤ R := le_add_of_nonneg_right (norm_nonneg _)
  have hyR : ‖y.2‖ ≤ R := le_add_of_nonneg_left (norm_nonneg _)
  obtain ⟨hfx, hFx, hDx, hFxy, hDxy⟩ := hf R hR x y hx hy hxR hyR
  obtain ⟨hfy, hFy, _, _, _⟩ := hf R hR y x hy hx hyR hxR
  let F (z : Vec k × Vec k) : Vec m := fun a => f a k z.1 z.2
  change DifferentiableAt ℝ (g ∘ F) x ∧ _
  refine ⟨(hg.1 (F x)).comp x hfx, ?_⟩
  change ‖fderiv ℝ (g ∘ F) x - fderiv ℝ (g ∘ F) y‖ ≤ _
  rw [fderiv_comp x (hg.1 (F x)) hfx, fderiv_comp y (hg.1 (F y)) hfy, add_assoc 1 ‖x.2‖ ‖y.2‖]
  let D := fderiv ℝ g
  let E := fderiv ℝ F
  have heq : (D (F x)).comp (E x) - (D (F y)).comp (E y) =
      (D (F x) - D (F y)).comp (E x) + (D (F y)).comp (E x - E y) := by
    rw [ContinuousLinearMap.sub_comp, ContinuousLinearMap.comp_sub]
    abel
  change ‖(D (F x)).comp (E x) - (D (F y)).comp (E y)‖ ≤ _
  rw [heq]
  let G := K * r^(p*q)
  have hG : 0 ≤ G := by
    dsimp [G, K]
    positivity
  have hfactor : A * (1 + T + T)^q ≤ G := by
    dsimp [G, K]
    rw [pow_mul, mul_assoc, ← mul_pow]
    have hb : 1 + T + T ≤ (1 + C + C) * r^p := by
      calc
        _ ≤ r^p + T + T := add_le_add (add_le_add hrp le_rfl) le_rfl
        _ = _ := by
          dsimp [T]
          ring
    gcongr
  have hgy := (hdg T hT (F y) (F x) hFy hFx).1.trans hfactor
  have hgxy : ‖D (F x) - D (F y)‖ ≤ G * (T * ‖x - y‖) :=
    ((hdg T hT (F x) (F y) hFx hFy).2).trans
      (mul_le_mul hfactor hFxy (norm_nonneg _) hG)
  have hterm : 1 + T ≤ (1 + C) * r^p := by
    rw [add_mul, one_mul]
    exact add_le_add hrp le_rfl
  calc
    _ ≤ ‖D (F x) - D (F y)‖ * ‖E x‖ + ‖D (F y)‖ * ‖E x - E y‖ :=
      (norm_add_le _ _).trans (add_le_add (ContinuousLinearMap.opNorm_comp_le _ _)
        (ContinuousLinearMap.opNorm_comp_le _ _))
    _ ≤ (G * (T * ‖x - y‖)) * T + G * (T * ‖x - y‖) := by gcongr
    _ ≤ 2 * (G * ((1 + C) * r^p) * T) * ‖x - y‖ := by
      calc
        _ ≤ 2 * (G * (1 + T) * T) * ‖x - y‖ := by nlinarith [mul_nonneg (mul_nonneg hG hT) (norm_nonneg (x-y))]
        _ ≤ _ := by gcongr
    _ = _ := by
      change _ = 2 * (K * C) * (1 + C) * r^(p * q + (p + p)) * ‖x - y‖
      dsimp [G, T]
      rw [pow_add, pow_add]
      ring

/-- Slot regularity is closed under addition and multiplication. -/
lemma regular_arithmetic {f g : Slot} (hf : Regular f) (hg : Regular g) :
    Regular (fun k s z => f k s z * g k s z) ∧ Regular (fun k s z => f k s z + g k s z) := by
  constructor
  · intro k s
    obtain ⟨δf, hδf, Cf, _, p, hf⟩ := hf.row_envelope k s
    obtain ⟨δg, hδg, Cg, _, q, hg⟩ := hg.row_envelope k s
    refine ⟨min δf δg, lt_min hδf hδg, 4 * (Cf * Cg), p + q, ?_⟩
    intro x y hx hy
    let R := ‖x.2‖ + ‖y.2‖
    have hR : 0 ≤ R := by positivity
    have hxR : ‖x.2‖ ≤ R := le_add_of_nonneg_right (norm_nonneg _)
    have hyR : ‖y.2‖ ≤ R := le_add_of_nonneg_left (norm_nonneg _)
    obtain ⟨hfx, _, hDx, hFxy, hDxy⟩ :=
      hf R hR x y (lt_min_iff.mp hx).1 (lt_min_iff.mp hy).1 hxR hyR
    obtain ⟨hfy, hFy, _, _, _⟩ :=
      hf R hR y x (lt_min_iff.mp hy).1 (lt_min_iff.mp hx).1 hyR hxR
    obtain ⟨hgx, _, hEx, hGxy, hExy⟩ :=
      hg R hR x y (lt_min_iff.mp hx).2 (lt_min_iff.mp hy).2 hxR hyR
    obtain ⟨hgy, hGy, _, _, _⟩ :=
      hg R hR y x (lt_min_iff.mp hy).2 (lt_min_iff.mp hx).2 hyR hxR
    change DifferentiableAt ℝ (fun z => Function.uncurry (f k) z * Function.uncurry (g k) z) x ∧ _
    refine ⟨hfx.mul hgx, ?_⟩
    change ‖fderiv ℝ (fun z => Function.uncurry (f k) z * Function.uncurry (g k) z) x -
      fderiv ℝ (fun z => Function.uncurry (f k) z * Function.uncurry (g k) z) y‖ ≤ _
    rw [fderiv_fun_mul hfx hgx, fderiv_fun_mul hfy hgy, add_sub_add_comm]
    refine (norm_add_le _ _).trans (le_trans (add_le_add
      (norm_smul_sub_smul_le hFy hEx hFxy hExy (norm_nonneg _))
      (norm_smul_sub_smul_le hGy hDx hGxy hDxy (norm_nonneg _))) ?_)
    rw [add_assoc 1 ‖x.2‖ ‖y.2‖]
    change _ ≤ 4 * (Cf * Cg) * (1 + R)^(p + q) * ‖x - y‖
    rw [pow_add]
    apply le_of_eq
    ring
  · intro k s
    obtain ⟨δf, hδf, Cf, p, hf⟩ := hf k s
    obtain ⟨δg, hδg, Cg, q, hg⟩ := hg k s
    refine ⟨min δf δg, lt_min hδf hδg, |Cf| + |Cg|, p + q, ?_⟩
    intro x y hx hy
    obtain ⟨hfx, hFxy⟩ := hf x y (lt_min_iff.mp hx).1 (lt_min_iff.mp hy).1
    obtain ⟨hgx, hGxy⟩ := hg x y (lt_min_iff.mp hx).2 (lt_min_iff.mp hy).2
    have hfy := (hf y x (lt_min_iff.mp hy).1 (lt_min_iff.mp hx).1).1
    have hgy := (hg y x (lt_min_iff.mp hy).2 (lt_min_iff.mp hx).2).1
    refine ⟨hfx.add hgx, ?_⟩
    change ‖fderiv ℝ (fun z => Function.uncurry (f k) z + Function.uncurry (g k) z) x -
      fderiv ℝ (fun z => Function.uncurry (f k) z + Function.uncurry (g k) z) y‖ ≤ _
    rw [fderiv_fun_add hfx hgx, fderiv_fun_add hfy hgy, add_sub_add_comm, add_mul, add_mul]
    have hb : 1 ≤ 1 + ‖x.2‖ + ‖y.2‖ := by
      linarith [norm_nonneg x.2, norm_nonneg y.2]
    refine (norm_add_le _ _).trans (add_le_add (hFxy.trans ?_) (hGxy.trans ?_))
    · gcongr
      · exact le_abs_self Cf
      · exact Nat.le_add_right p q
    · gcongr
      · exact le_abs_self Cg
      · exact Nat.le_add_left q p

/-- A smooth function of stored moments needs no row bounds. -/
lemma regular_scalar (f : (k : ℕ) → Vec k → ℝ) (hf : ∀ k, ScalarSmooth (f k)) :
    Regular (fun k s _ => f k s) := by
  intro k s
  obtain ⟨hd, h⟩ := hf k
  obtain ⟨δ, hδ, L, hL⟩ := h s
  let P := ContinuousLinearMap.fst ℝ (Vec k) (Vec k)
  have hP : ‖P‖ ≤ 1 :=
    P.opNorm_le_bound zero_le_one fun z => by
      rw [one_mul]
      exact norm_fst_le z
  have hcomp (x : Vec k × Vec k) :
      HasFDerivAt (Function.uncurry (fun s _ => f k s)) ((fderiv ℝ (f k) x.1).comp P) x :=
    (hd x.1).hasFDerivAt.comp x P.hasFDerivAt
  refine ⟨δ, hδ, max L 0, 0, ?_⟩
  intro x y hx hy
  refine ⟨(hcomp x).differentiableAt, ?_⟩
  simp only [(hcomp x).fderiv, (hcomp y).fderiv, pow_zero, mul_one]
  rw [← ContinuousLinearMap.sub_comp]
  have hxy := hL x.1 (by simpa [dist_eq_norm] using hx) y.1 (by simpa [dist_eq_norm] using hy)
  calc
    _ ≤ ‖fderiv ℝ (f k) x.1 - fderiv ℝ (f k) y.1‖ * ‖P‖ := ContinuousLinearMap.opNorm_comp_le _ _
    _ ≤ ‖fderiv ℝ (f k) x.1 - fderiv ℝ (f k) y.1‖ :=
      mul_le_of_le_one_right (norm_nonneg _) hP
    _ ≤ L * ‖x.1 - y.1‖ := hxy
    _ ≤ max L 0 * ‖x - y‖ := by
      calc
        _ ≤ max L 0 * ‖x.1 - y.1‖ :=
          mul_le_mul_of_nonneg_right (le_max_left _ _) (norm_nonneg _)
        _ ≤ _ := mul_le_mul_of_nonneg_left (norm_fst_le (x - y)) (le_max_right _ _)

/-- Columns built from seed columns, matrix actions, row operations and empirical means. -/
inductive Writable (N : ℕ) : Col N → Prop where
  | const (a : ℝ) : Writable N (fun _ _ _ => a)
  | input (l : Fin 2) : Writable N (fun _ w i => wU w i l)
  | router (e : Fin N) : Writable N (fun _ w => wQ w e)
  | readout : Writable N (fun _ w => wv w)
  | rowMap {k} (F : Vec k → ℝ) (hF : C11Wn F) {x : Fin k → Col N}
      (hx : ∀ a, Writable N (x a)) :
      Writable N (fun n w i => F (fun a => x a n w i))
  | add {x y} (hx : Writable N x) (hy : Writable N y) :
      Writable N (fun n w i => x n w i + y n w i)
  | mul {x y} (hx : Writable N x) (hy : Writable N y) :
      Writable N (fun n w i => x n w i * y n w i)
  | stat {k} (f : Vec k → ℝ) (hf : ScalarSmooth f) {x : Fin k → Col N}
      (hx : ∀ a, Writable N (x a)) :
      Writable N (fun n w _ => f (fun a => mean (x a) n w))
  | query (second tr : Bool) (e : Fin N) {x} (hx : Writable N x) :
      Writable N (fun n w =>
        let A := if second then wW2 w e else wW w e
        (if tr then Ops.linearT else Ops.linear) (1 / Real.sqrt n) A (x n w))

/-- A scalar row map is a one-coordinate weighted smooth map. -/
lemma Writable.scaleMap {g dg : ℝ → ℝ} (hg : C11W g dg) {x : Col N} (hx : Writable N x) :
    Writable N (fun n w i => g (x n w i)) := by
  let P : Vec 1 →L[ℝ] ℝ := ContinuousLinearMap.proj 0
  have hP (z : Vec 1) : ‖P z‖ ≤ ‖z‖ := norm_le_pi_norm z 0
  have hp : ‖P‖ ≤ 1 := P.opNorm_le_bound zero_le_one fun z => by simpa using hP z
  have hd (z : Vec 1) : HasFDerivAt (g ∘ P) (dg (P z) • P) z :=
    (hg.1 (P z)).comp_hasFDerivAt z P.hasFDerivAt
  obtain ⟨_, L, p, hL⟩ := hg
  refine Writable.rowMap (g ∘ P) ⟨fun z => (hd z).differentiableAt, max L 0, p, ?_⟩
    (x := fun _ => x) (fun _ => hx)
  intro u v
  rw [(hd u).fderiv, (hd v).fderiv, ← sub_smul (dg (P u)) (dg (P v)) P, norm_smul]
  calc
    _ ≤ ‖dg (P u) - dg (P v)‖ := by simpa using mul_le_mul_of_nonneg_left hp (norm_nonneg (dg (P u) - dg (P v)))
    _ ≤ L * (1 + ‖P u‖ + ‖P v‖)^p * ‖P u - P v‖ := by
      simpa only [Real.norm_eq_abs] using hL (P u) (P v)
    _ ≤ _ := by
      rw [← map_sub]
      have hu := hP u
      have hv := hP v
      have huv := hP (u - v)
      gcongr
      exact le_max_left _ _

/-- The trained state has writable vector columns and square-matrix actions. -/
def Represents {N} (θ : ∀ n, MoeW N n → MoeW N n) : Prop :=
  (∀ l, Writable N (fun n w i => wU (θ n w) i l)) ∧
  (∀ e, Writable N (fun n w => wQ (θ n w) e)) ∧
  Writable N (fun n w => wv (θ n w)) ∧
  ∀ (second tr : Bool) (e : Fin N) (x : Col N), Writable N x →
      Writable N (fun n w =>
        let A := if second then wW2 (θ n w) e else wW (θ n w) e
        (if tr then Ops.linearT else Ops.linear) (1 / Real.sqrt n) A (x n w))

/-- The initial state is writable using seed columns and physical matrix actions. -/
lemma init_represents (N) : Represents (N := N) (fun _ w => w) := by
  exact ⟨Writable.input, Writable.router, Writable.readout,
    fun second tr e _ hx => Writable.query second tr e hx⟩

private lemma c11_derivative_locallyLipschitz {g dg : ℝ → ℝ} (h : C11W g dg) :
    LocallyLipschitz dg := by
  obtain ⟨A, hA, q, hLip⟩ := h.deriv_envelope
  intro s
  let R := ‖s‖ + 1
  refine ⟨⟨A * (1 + R + R)^q, by positivity⟩,
    Metric.ball s 1, Metric.ball_mem_nhds s zero_lt_one,
    LipschitzOnWith.of_dist_le_mul fun x hx y hy => ?_⟩
  have bound (z : ℝ) (hz : z ∈ Metric.ball s 1) : ‖z‖ ≤ R := by
    have hz' : ‖z - s‖ < 1 := by simpa [Metric.mem_ball, dist_eq_norm] using hz
    exact (norm_le_norm_sub_add z s).trans (by
      change ‖z - s‖ + ‖s‖ ≤ ‖s‖ + 1
      linarith)
  rw [dist_eq_norm, dist_eq_norm]
  exact (hLip R (by positivity) x y (bound x hx) (bound y hy)).2

private lemma scalarSmooth_of_derivative {f : Vec N → ℝ} {D : Vec N → Vec N →L[ℝ] ℝ}
    (hd : ∀ z, HasFDerivAt f (D z) z) (hD : LocallyLipschitz D) : ScalarSmooth f := by
  have heq : fderiv ℝ f = D := funext fun z => (hd z).fderiv
  refine ⟨fun z => (hd z).differentiableAt, fun s => ?_⟩
  obtain ⟨K, u, hu, hK⟩ := hD s
  obtain ⟨r, hr, hru⟩ := Metric.mem_nhds_iff.mp hu
  rw [heq]
  refine ⟨r, hr, K, fun x hx y hy => ?_⟩
  simpa only [dist_eq_norm] using hK.dist_le_mul x (hru hx) y (hru hy)

/-- A weighted scalar derivative is locally Lipschitz after coordinate projection. -/
private lemma C11W.coord_smooth {N : ℕ} {g dg : ℝ → ℝ} (hg : C11W g dg) (j : Fin N) :
    ContDiff ℝ 1 (fun x : Vec N => g (x j)) ∧
      LocallyLipschitz (fderiv ℝ (fun x : Vec N => g (x j))) := by
  have hdg := c11_derivative_locallyLipschitz hg
  have hderiv : deriv g = dg := funext fun t => (hg.1 t).deriv
  have hc : ContDiff ℝ 1 g := contDiff_one_iff_deriv.mpr
    ⟨fun t => (hg.1 t).differentiableAt, by simpa only [hderiv] using hdg.continuous⟩
  let P := ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin N => ℝ) j
  have heq : fderiv ℝ (fun x : Vec N => g (x j)) = fun x => dg (P x) • P := by
    funext x
    exact ((hg.1 (P x)).comp_hasFDerivAt x P.hasFDerivAt).fderiv
  refine ⟨hc.comp P.contDiff, ?_⟩
  rw [heq]
  exact ((contDiff_smul_const P : ContDiff ℝ 1 (fun c : ℝ => c • P)).locallyLipschitz).comp
    (hdg.comp P.lipschitzWith.locallyLipschitz)

/-- Scalar multiplication preserves local Lipschitz bounds. -/
private lemma locallyLipschitz_smul {X E : Type*} [PseudoMetricSpace X]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {a : X → ℝ} {b : X → E}
    (ha : LocallyLipschitz a) (hb : LocallyLipschitz b) :
    LocallyLipschitz (fun x => a x • b x) := by
  have hc : ContDiff ℝ 1 (fun p : ℝ × E => p.1 • p.2) := contDiff_smul
  exact hc.locallyLipschitz.comp (ha.prodMk hb)

private lemma score_sum_smooth {N : ℕ} {φ dφ : ℝ → ℝ} (h : C11W φ dφ)
    (S : Finset (Fin N)) :
    ContDiff ℝ 1 (fun x : Vec N => ∑ j ∈ S, φ (x j)) ∧
      LocallyLipschitz (fderiv ℝ (fun x : Vec N => ∑ j ∈ S, φ (x j))) := by
  refine ⟨ContDiff.sum fun j _ => (C11W.coord_smooth h j).1, ?_⟩
  have hsum : fderiv ℝ (fun x : Vec N => ∑ j ∈ S, φ (x j)) =
      fun x => ∑ j ∈ S, fderiv ℝ (fun z : Vec N => φ (z j)) x := by
    funext x
    exact fderiv_fun_sum fun j _ => (C11W.coord_smooth h j).1.differentiable one_ne_zero x
  rw [hsum]
  clear hsum
  induction S using Finset.cons_induction with
  | empty =>
    simpa only [Finset.sum_empty] using (LocallyLipschitz.const (α := Vec N)
      (0 : Vec N →L[ℝ] ℝ))
  | cons j S hj ih =>
    simpa only [Finset.sum_cons] using (C11W.coord_smooth h j).2.add ih

private lemma inverse_smooth {N : ℕ} {D : Vec N → ℝ} (hDc : ContDiff ℝ 1 D)
    (hDl : LocallyLipschitz (fderiv ℝ D)) (hD : ∀ x, D x ≠ 0) :
    ContDiff ℝ 1 (fun x => (D x)⁻¹) ∧
      LocallyLipschitz (fderiv ℝ (fun x => (D x)⁻¹)) := by
  refine ⟨hDc.inv hD, ?_⟩
  have hdf (x : Vec N) :
      fderiv ℝ (fun x => (D x)⁻¹) x = -(D x ^ 2)⁻¹ • fderiv ℝ D x :=
    ((hasDerivAt_inv (hD x)).comp_hasFDerivAt x
      (hDc.differentiable one_ne_zero x).hasFDerivAt).fderiv
  rw [show fderiv ℝ (fun x => (D x)⁻¹) = _ from funext hdf]
  exact locallyLipschitz_smul
    (((hDc.pow 2).inv (fun x => pow_ne_zero _ (hD x))).neg.locallyLipschitz) hDl

/-- Apply normalized outer products using empirical inner products. -/
lemma outer_action {I : Type*} [Fintype I] {n : ℕ} (d h : I → Vec n) (x : Vec n) (c : I → ℝ) (tr : Bool) :
    (if tr then Ops.linearT else Ops.linear) 1
        (fun i j => (∑ b, c b * d b i * h b j) / n) x =
      fun i => ∑ b, c b * (if tr then h b i else d b i) *
        ((∑ j, (if tr then d b j else h b j) * x j) / n) := by
  funext i
  cases tr
  all_goals simp only [Bool.false_eq_true, ite_false, ite_true, Ops.linear_apply, Ops.linearT_apply, mul_one]
  all_goals simp_rw [div_eq_mul_inv, Finset.sum_mul, Finset.mul_sum]
  all_goals rw [Finset.sum_comm]
  all_goals exact Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun j _ => by ring

variable {N B T : ℕ} {act dact ddact φ dφ ddφ : ℝ → ℝ} {dl ddl : Fin B → ℝ → ℝ}

/-- The two factor columns of a coherent token gradient. -/
def gradFactors {N n} (act dact φ : ℝ → ℝ) (S : Finset (Fin N)) (x : Fin 2 → ℝ)
    (dl : ℝ → ℝ) (w : MoeW N n) (second : Bool) (e : Fin N) : Vec n × Vec n :=
  let c := 1 / (n:ℝ)
  let χ := dl (moeOut act φ c S w x)
  if second then
    (fun i => χ * moeGate act φ c S w x e * wv w i, fun j => act (moeH2 act w x e j))
  else
    (moeDelta2 act dact φ c S w x χ e, moeH act w x)

/-- Finite sums use only the zero and addition constructors. -/
private lemma writable_sum {I : Type*} (S : Finset I) {x : I → Col N}
    (hx : ∀ a ∈ S, Writable N (x a)) :
    Writable N (fun n w i => ∑ a ∈ S, x a n w i) := by
  classical
  induction S using Finset.induction_on with
  | empty => simpa only [Finset.sum_empty] using (Writable.const (N := N) 0)
  | @insert a S ha ih =>
    simp only [Finset.sum_insert ha]
    exact (hx a (Finset.mem_insert_self _ _)).add
      (ih fun b hb => hx b (Finset.mem_insert_of_mem hb))

/-- A one-coordinate statistic broadcasts the empirical mean. -/
private lemma writable_mean {x : Col N} (hx : Writable N x) :
    Writable N (fun n w _ => mean x n w) := by
  let P : Vec 1 →L[ℝ] ℝ := ContinuousLinearMap.proj (0 : Fin 1)
  have hP : ScalarSmooth (fun s : Vec 1 => P s) := by
    refine ⟨P.differentiable, fun s => ⟨1, zero_lt_one, 0, ?_⟩⟩
    intro x _ y _
    simp [P.fderiv]
  exact Writable.stat (fun s => P s) hP (x := fun _ => x) (fun _ => hx)

/-- The input pre-activation is a sum of the trained input columns. -/
private lemma writable_h1 {θ : ∀ n, MoeW N n → MoeW N n} (hw : Represents θ)
    (x : Fin 2 → ℝ) : Writable N (fun n w => moeH1 (θ n w) x) := by
  have hh1 : (fun n w => moeH1 (θ n w) x) =
      (fun n w i => ∑ a, wU (θ n w) i a * x a) := by
    funext n w i
    simp only [moeH1, Ops.linear_apply, mul_one]
  rw [hh1]
  exact writable_sum Finset.univ fun a _ => (hw.1 a).mul (Writable.const (x a))

/-- Invert the positive score sum on a nonempty selection. -/
private lemma reciprocal_score_sum {φ dφ : ℝ → ℝ} (h : C11W φ dφ) (hp : ∀ z, 0 < φ z)
    (S : Finset (Fin N)) (hS : S.Nonempty) :
    ScalarSmooth (fun z : Vec N => (∑ e ∈ S, φ (z e))⁻¹) := by
  obtain ⟨hc, hl⟩ := score_sum_smooth h S
  obtain ⟨hi, hli⟩ := inverse_smooth hc hl (fun z => (Finset.sum_pos (fun e _ => hp (z e)) hS).ne')
  exact scalarSmooth_of_derivative
    (fun z => (hi.differentiable one_ne_zero z).hasFDerivAt) hli

/-- Router logits are empirical means. -/
private lemma mean_router {θ : ∀ n, MoeW N n → MoeW N n} (x : Fin 2 → ℝ)
    (n : ℕ) (w : MoeW N n) (a : Fin N) :
    mean (fun n w i => wQ (θ n w) a i * moeH act (θ n w) x i) n w =
      moeLogit act (1 / (n : ℝ)) (θ n w) x a := by
  rw [mean, moeLogit, div_eq_mul_inv, one_div, mul_comm]

/-- Lower the forward activation, gates and loss derivative once for both gradient paths. -/
private lemma forward_writable (hs : MoeSmooth act dact ddact φ dφ ddφ) {l l' : ℝ → ℝ}
    (hl : C11W l l') {θ : ∀ n, MoeW N n → MoeW N n} (hw : Represents θ)
    (S : Finset (Fin N)) (x : Fin 2 → ℝ) :
    Writable N (fun n w => moeH act (θ n w) x) ∧
    (∀ a, Writable N (fun n w => moeH2 act (θ n w) x a)) ∧
    (∀ a, Writable N (fun n w => moeU act (θ n w) x a)) ∧
    (∀ a, Writable N (fun n w _ => moeGate act φ (1 / (n : ℝ)) S (θ n w) x a)) ∧
    Writable N (fun n w => moeY act φ (1 / (n : ℝ)) S (θ n w) x) ∧
    Writable N (fun n w _ => l (moeOut act φ (1 / (n : ℝ)) S (θ n w) x)) ∧
    (S.Nonempty → Writable N
      (fun n w _ => (∑ e ∈ S, φ (moeLogit act (1 / (n : ℝ)) (θ n w) x e))⁻¹)) := by
  have hh : Writable N (fun n w => moeH act (θ n w) x) :=
    (writable_h1 hw x).scaleMap hs.act_c11
  have hh2 (a : Fin N) : Writable N (fun n w => moeH2 act (θ n w) x a) :=
    hw.2.2.2 false false a _ hh
  have hu (a : Fin N) : Writable N (fun n w => moeU act (θ n w) x a) :=
    hw.2.2.2 true false a _ ((hh2 a).scaleMap hs.act_c11)
  have hL (a : Fin N) := (hw.2.1 a).mul hh
  have hden (hS : S.Nonempty) : Writable N
      (fun n w _ => (∑ e ∈ S, φ (moeLogit act (1 / (n : ℝ)) (θ n w) x e))⁻¹) := by
    simpa only [mean_router (act := act) x] using
      Writable.stat _ (reciprocal_score_sum hs.φ_c11 hs.φ_pos S hS) hL
  have hg (e : Fin N) : Writable N (fun n w _ => moeGate act φ (1 / (n : ℝ)) S (θ n w) x e) := by
    by_cases he : e ∈ S
    · simpa only [moeGate, he, ite_true, div_eq_mul_inv, mean_router (act := act) x] using
        ((writable_mean (hL e)).scaleMap hs.φ_c11).mul (hden ⟨e, he⟩)
    · simpa only [moeGate, he, ite_false] using Writable.const (N := N) 0
  have hy : Writable N (fun n w => moeY act φ (1 / (n : ℝ)) S (θ n w) x) :=
    writable_sum S fun a _ => (hg a).mul (hu a)
  have hout (n) (w : MoeW N n) :
      mean (fun n w i => wv (θ n w) i * moeY act φ (1 / (n : ℝ)) S (θ n w) x i) n w =
        moeOut act φ (1 / (n : ℝ)) S (θ n w) x := by
    rw [mean, moeOut, Ops.linear_apply, div_eq_mul_inv, one_div]
  refine ⟨hh, hh2, hu, hg, hy, ?_, hden⟩
  simpa only [hout] using (writable_mean (hw.2.2.1.mul hy)).scaleMap hl

/-- The forward and backward gradient factors are writable. -/
lemma factors_writable (hs : MoeSmooth act dact ddact φ dφ ddφ) {l l' : ℝ → ℝ}
    (hl : C11W l l') {θ : ∀ n, MoeW N n → MoeW N n} (hw : Represents θ)
    (S : Finset (Fin N)) (x : Fin 2 → ℝ) (second : Bool) (e : Fin N) :
    Writable N (fun n w => (gradFactors act dact φ S x l (θ n w) second e).1) ∧
    Writable N (fun n w => (gradFactors act dact φ S x l (θ n w) second e).2) := by
  obtain ⟨hh, hh2, _, hg, _, hχ, _⟩ := forward_writable hs hl hw S x
  have ha (a : Fin N) := (hh2 a).scaleMap hs.act_c11
  have hv := (hχ.mul (hg e)).mul hw.2.2.1
  cases second with
  | true => exact ⟨hv, ha e⟩
  | false =>
    exact ⟨(hw.2.2.2 true true e _ hv).mul ((hh2 e).scaleMap hs.dact_c11), hh⟩

private lemma writable_sub {x y : Col N} (hx : Writable N x) (hy : Writable N y) :
    Writable N (fun n w i => x n w i - y n w i) := by
  simpa only [neg_one_mul, sub_eq_add_neg] using hx.add ((Writable.const (-1)).mul hy)

/-- The vector-like coherent gradient columns are writable. -/
private lemma vector_grad (hs : MoeSmooth act dact ddact φ dφ ddφ) (hl : ∀ b, C11W (dl b) (ddl b))
    (xs : Fin B → Fin 2 → ℝ) (S : Fin B → Finset (Fin N))
    {θ : ∀ n, MoeW N n → MoeW N n} (hw : Represents θ) :
    let G := fun (n : ℕ) w => moeCohGrad act dact φ dφ (1 / (n : ℝ)) dl xs S (θ n w)
    (∀ l, Writable N (fun n w i => wU (G n w) i l)) ∧
    (∀ e, Writable N (fun n w => wQ (G n w) e)) ∧ Writable N (fun n w => wv (G n w)) := by
  classical
  have hU (l : Fin 2) := hw.1 l
  have hQ (e : Fin N) := hw.2.1 e
  have hv := hw.2.2.1
  let G (b : Fin B) (n : ℕ) (w : MoeW N n) :=
    moeGrad act dact φ dφ (1 / (n : ℝ)) (S b) (θ n w) (xs b)
      (dl b (moeOut act φ (1 / (n : ℝ)) (S b) (θ n w) (xs b)))
  have hgrad (b : Fin B) :
      (∀ l, Writable N (fun n w i => n * wU (G b n w) i l)) ∧
      (∀ e, Writable N (fun n w i => n * wQ (G b n w) e i)) ∧
      Writable N (fun n w i => n * wv (G b n w) i) := by
    let x := xs b
    let s := S b
    obtain ⟨hh, _, hu, hgate, hy, hχ, hden⟩ := forward_writable hs (hl b) hw s x
    have hL (e : Fin N) := (hQ e).mul hh
    let χ (n : ℕ) (w : MoeW N n) :=
      dl b (moeOut act φ (1 / (n : ℝ)) s (θ n w) x)
    let r (n : ℕ) (w : MoeW N n) (e : Fin N) := (1 / (n : ℝ)) *
      ∑ i, wv (θ n w) i * moeU act (θ n w) x e i
    have hr (e : Fin N) : Writable N (fun n w _ => r n w e) := by
      simpa only [mean, r, one_div_mul_eq_div] using
        writable_mean (hv.mul (hu e))
    have hdlogit (e : Fin N) :
        Writable N (fun n w _ => moeDLogit act φ dφ (1 / (n : ℝ)) s (θ n w) x e) := by
      by_cases he : e ∈ s
      · simpa only [moeDLogit, he, ite_true, div_eq_mul_inv, mean_router (act := act) x, r] using
          (((writable_mean (hL e)).scaleMap hs.dφ_c11).mul (hden ⟨e, he⟩)).mul
            (writable_sub (hr e) (writable_sum s fun j _ => (hgate j).mul (hr j)))
      · simpa only [moeDLogit, he, ite_false] using Writable.const (N := N) 0
    have hδ2 (e : Fin N) : Writable N (fun n w =>
        moeDelta2 act dact φ (1 / (n : ℝ)) s (θ n w) x (χ n w) e) :=
      (factors_writable hs (hl b) hw s x false e).1
    have hδh : Writable N (fun n w =>
        moeDeltaH act dact φ dφ (1 / (n : ℝ)) s (θ n w) x (χ n w)) := by
      have hsum := writable_sum Finset.univ fun e _ =>
        ((hχ.mul (hdlogit e)).mul (hQ e)).add (hw.2.2.2 false true e _ (hδ2 e))
      convert hsum using 1
      funext n w i
      have hn : (n : ℝ) ≠ 0 := by exact_mod_cast (Fin.pos i).ne'
      simp only [χ, moeDeltaH, mul_div_cancel₀ 1 hn, one_mul, Bool.false_eq_true, ite_false, ite_true]
    refine ⟨fun l => ?_, fun e => ?_, ?_⟩
    · convert (hδh.mul ((writable_h1 hw x).scaleMap hs.dact_c11)).mul (Writable.const (x l)) using 1
      funext n w i
      have hn : (n : ℝ) ≠ 0 := by exact_mod_cast (Fin.pos i).ne'
      change (n : ℝ) * (_ / n) = _
      rw [mul_div_cancel₀ _ hn]
    · convert (hχ.mul (hdlogit e)).mul hh using 1
      funext n w i
      have hn : (n : ℝ) ≠ 0 := by exact_mod_cast (Fin.pos i).ne'
      change (n : ℝ) * (χ n w * _ * (1 / (n : ℝ)) * moeH act (θ n w) x i) = _
      rw [← mul_assoc, mul_left_comm (↑n : ℝ), mul_div_cancel₀ 1 hn, mul_one]
    · convert hχ.mul hy using 1
      funext n w i
      have hn : (n : ℝ) ≠ 0 := by exact_mod_cast (Fin.pos i).ne'
      change (n : ℝ) * (_ / n) = _
      rw [mul_div_cancel₀ _ hn]
  refine ⟨fun l => ?_, fun e => ?_, ?_⟩
  · simpa only [moeCohGrad, moeBatchGrad, wU, Finset.mul_sum] using
      writable_sum Finset.univ (fun b _ => (hgrad b).1 l)
  · simpa only [moeCohGrad, moeBatchGrad, wQ, Finset.mul_sum] using
      writable_sum Finset.univ (fun b _ => (hgrad b).2.1 e)
  · simpa only [moeCohGrad, moeBatchGrad, wv, Finset.mul_sum] using
      writable_sum Finset.univ (fun b _ => (hgrad b).2.2)

/-- The coherent matrix gradient is a sum of the token outer products. -/
private lemma cohGrad_factors {n : ℕ} (xs : Fin B → Fin 2 → ℝ)
    (S : Fin B → Finset (Fin N)) (w : MoeW N n) (second : Bool) (e : Fin N) :
    let G := moeCohGrad act dact φ dφ (1 / (n : ℝ)) dl xs S w
    let f := fun b => gradFactors act dact φ (S b) (xs b) (dl b) w second e
    (if second then wW2 G e else wW G e) = fun i j => ∑ b, (f b).1 i * (f b).2 j := by
  dsimp only
  funext i j
  have hn : (n : ℝ) ≠ 0 := by exact_mod_cast (Fin.pos i).ne'
  have hns : (n : ℝ) * Real.sqrt n ≠ 0 :=
    mul_ne_zero hn ((Real.sqrt_ne_zero (by positivity)).2 hn)
  cases second
  all_goals
    simp only [moeCohGrad, moeBatchGrad, moeGrad, wW, wW2, gradFactors, Bool.false_eq_true,
      ite_false, ite_true, ← Finset.sum_div, mul_div_cancel₀ _ hns]

/-- Normalized forward and transpose actions reduce to empirical inner products. -/
private lemma normalized_outer_step {I : Type*} [Fintype I] {n : ℕ} (A : Fin n → Vec n)
    (x : Vec n) (d h : I → Vec n) (c : ℝ) (K : I → ℝ) (tr : Bool) :
    (if tr then Ops.linearT else Ops.linear) (1 / Real.sqrt n)
        (fun i j => c * A i j + (∑ p, K p * d p i * h p j) / Real.sqrt n) x =
      fun i => c * (if tr then Ops.linearT else Ops.linear) (1 / Real.sqrt n) A x i +
        ∑ p, K p * (if tr then h p i else d p i) *
          ((∑ j, (if tr then d p j else h p j) * x j) / n) := by
  let M (i j : Fin n) : ℝ := (∑ p, K p * d p i * h p j) / n
  funext i
  have hsquare : Real.sqrt n * Real.sqrt n = n := Real.mul_self_sqrt (by positivity)
  have heq (j k : Fin n) :
      (c * A j k + (∑ p, K p * d p j * h p k) / Real.sqrt n) * (1 / Real.sqrt n) =
        c * (A j k * (1 / Real.sqrt n)) + M j k := by
    rw [add_mul, mul_assoc]
    congr 1
    dsimp [M]
    rw [one_div, div_eq_mul_inv, mul_assoc, ← mul_inv, hsquare, ← div_eq_mul_inv]
  rw [← congrFun (outer_action d h x K tr) i]
  change _ = _ + (if tr then Ops.linearT else Ops.linear) 1 M x i
  cases tr
  · simp only [Bool.false_eq_true, ite_false, Ops.linear_apply, mul_one, Finset.sum_mul]
    simp_rw [mul_right_comm _ (x _) (1 / Real.sqrt n), heq, add_mul, Finset.sum_add_distrib,
      mul_assoc c]
    rw [Finset.mul_sum]
  · simp only [ite_true, Ops.linearT_apply, mul_one, Finset.sum_mul]
    simp_rw [mul_assoc (x _), heq, mul_add, Finset.sum_add_distrib, mul_left_comm (x _) c]
    rw [Finset.mul_sum]

/-- Pull a locally smooth scalar statistic back through a continuous linear map. -/
private lemma scalarSmooth_comp {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {k : ℕ} {f : E → ℝ} (hf : LocC11 f) (P : Vec k →L[ℝ] E) : ScalarSmooth (f ∘ P) := by
  refine ⟨hf.1.comp P.differentiable, fun s => ?_⟩
  obtain ⟨δ, hδ, L, hL⟩ := hf.2 (P s)
  let C := max ‖P‖ 1
  have hC : 0 < C := zero_lt_one.trans_le (le_max_right _ _)
  refine ⟨δ / C, div_pos hδ hC, max L 0 * ‖P‖ * ‖P‖, fun x hx y hy => ?_⟩
  have hb (z : Vec k) (hz : z ∈ Metric.ball s (δ / C)) : P z ∈ Metric.ball (P s) δ := by
    rw [Metric.mem_ball, dist_eq_norm, ← map_sub]
    rw [Metric.mem_ball, dist_eq_norm, lt_div_iff₀ hC] at hz
    exact (P.le_opNorm _).trans_lt
      ((mul_le_mul_of_nonneg_right (le_max_left _ _) (norm_nonneg _)).trans_lt
        (by rwa [mul_comm]))
  rw [fderiv_comp _ (hf.1 _) P.differentiableAt, fderiv_comp _ (hf.1 _) P.differentiableAt,
    P.fderiv, P.fderiv, ← ContinuousLinearMap.sub_comp]
  calc
    _ ≤ ‖fderiv ℝ f (P x) - fderiv ℝ f (P y)‖ * ‖P‖ := ContinuousLinearMap.opNorm_comp_le _ _
    _ ≤ (L * ‖P x - P y‖) * ‖P‖ :=
      mul_le_mul_of_nonneg_right (hL (P x) (hb x hx) (P y) (hb y hy)) (norm_nonneg _)
    _ ≤ _ := by
      rw [← map_sub, show max L 0 * ‖P‖ * ‖P‖ * ‖x - y‖ =
        (max L 0 * (‖P‖ * ‖x - y‖)) * ‖P‖ by ring]
      gcongr
      · exact le_max_left _ _
      · exact P.le_opNorm _

/-- Smooth functions of a factor Gram matrix are statistics of writable column products. -/
private lemma gram_writable {t : ℕ} {d h : Factor t B → Col N}
    (hd : ∀ a, Writable N (d a)) (hh : ∀ a, Writable N (h a))
    {K : (Factor t B ⊕ Factor t B → Factor t B ⊕ Factor t B → ℝ) → ℝ} (hK : LocC11 K) :
    Writable N (fun n w _ => K (factorGram (fun p => d p n w) (fun q => h q n w))) := by
  let I := Factor t B ⊕ Factor t B
  let e := Fintype.equivFin (Σ _ : I, I)
  let L : Vec (Fintype.card (Σ _ : I, I)) ≃ₗ[ℝ] (I → I → ℝ) :=
    (LinearEquiv.piCongrLeft' ℝ (fun _ => ℝ) e.symm).trans
      (LinearEquiv.piCurry ℝ (fun (_ : I) (_ : I) => ℝ))
  let P := L.toLinearMap.toContinuousLinearMap
  let f : I → Col N := Sum.elim d h
  have hf (a : I) : Writable N (f a) := by
    cases a with
    | inl a => exact hd a
    | inr a => exact hh a
  have hw := Writable.stat (K ∘ P) (scalarSmooth_comp hK P)
    (x := fun a => fun n w i => f (e.symm a).1 n w i * f (e.symm a).2 n w i)
    (fun a => (hf (e.symm a).1).mul (hf (e.symm a).2))
  convert hw using 1
  funext n w i
  apply congrArg K
  funext a b
  change factorGram _ _ a b =
    mean (fun n w i => f (e.symm (e ⟨a, b⟩)).1 n w i * f (e.symm (e ⟨a, b⟩)).2 n w i) n w
  simp only [factorGram, mean, Equiv.symm_apply_apply]
  congr 1
  apply Finset.sum_congr rfl
  intro j _
  have he (u : I) : f u n w j = Sum.elim (fun p => d p n w) (fun q => h q n w) u j := by
    cases u
    all_goals rfl
  rw [he, he]

/-- A held-selection update preserves writable columns and matrix actions. -/
private lemma step_represents (hs : MoeSmooth act dact ddact φ dφ ddφ) (hl : ∀ b, C11W (dl b) (ddl b))
    {o : MoeOpt} (ho : o.Regular B) (xs : Fin B → Fin 2 → ℝ) {t : ℕ}
    (S : Fin (t + 1) → Fin B → Finset (Fin N))
    {θ : Fin (t + 1) → (n : ℕ) → MoeW N n → MoeW N n} (hw : ∀ s, Represents (θ s)) :
    Represents (fun n w => o.step t (θ (Fin.last t) n w)
      fun s => moeCohGrad act dact φ dφ (1 / (n : ℝ)) dl xs (S s) (θ s n w)) := by
  let G (s : Fin (t + 1)) (n : ℕ) (w : MoeW N n) :=
    moeCohGrad act dact φ dφ (1 / (n : ℝ)) dl xs (S s) (θ s n w)
  have hg (s : Fin (t + 1)) := vector_grad hs hl xs (S s) (hw s)
  have ent (a : Fin 3) {x : Col N} {g : Fin (t + 1) → Col N}
      (hx : Writable N x) (hG : ∀ s, Writable N (g s)) :
      Writable N (fun n w i => o.ent a t (x n w i) (fun s => g s n w i)) := by
    have h := Writable.rowMap _ (ho.ent_c11 a t) (x := Fin.cons x g) (Fin.cases hx hG)
    simpa only [Fin.cons_zero, Fin.cons_succ] using h
  let θt := θ (Fin.last t)
  have ht := hw (Fin.last t)
  refine ⟨fun l => ent 0 (ht.1 l) (fun s => (hg s).1 l),
    fun e => ent 1 (ht.2.1 e) (fun s => (hg s).2.1 e),
    ent 2 ht.2.2.1 (fun s => (hg s).2.2), fun second tr e x hx => ?_⟩
  obtain ⟨c, K, hK, hspan⟩ := ho.mat_span second t
  let f (p : Factor t B) (n : ℕ) (w : MoeW N n) :=
    gradFactors act dact φ (S p.1 p.2) (xs p.2) (dl p.2) (θ p.1 n w) second e
  let d : Factor t B → Col N := fun p n w => (f p n w).1
  let h : Factor t B → Col N := fun p n w => (f p n w).2
  have hf (p : Factor t B) := factors_writable hs (hl p.2) (hw p.1) (S p.1 p.2) (xs p.2) second e
  have hleft (p q : Factor t B) :
      Writable N (fun n w => if tr then h q n w else d p n w) := by
    cases tr
    · exact (hf p).1
    · exact (hf q).2
  have hright (p q : Factor t B) :
      Writable N (fun n w => if tr then d p n w else h q n w) := by
    cases tr
    · exact (hf q).2
    · exact (hf p).1
  have hcorr := writable_sum (Finset.univ : Finset (Factor t B × Factor t B)) fun pq _ =>
    ((gram_writable (fun p => (hf p).1) (fun q => (hf q).2) (hK pq.1 pq.2)).mul
      (hleft pq.1 pq.2)).mul (writable_mean ((hright pq.1 pq.2).mul hx))
  convert ((Writable.const c).mul (ht.2.2.2 second tr e x hx)).add hcorr using 1
  funext n w
  let A := if second then wW2 (θt n w) e else wW (θt n w) e
  let D := fun p => d p n w
  let H := fun p => h p n w
  have hmatrix :
      (let w' := o.step t (θt n w) (fun s => G s n w)
       if second then wW2 w' e else wW w' e) =
      fun i j => c * A i j + (∑ p, ∑ q, K p q (factorGram D H) * D p i * H q j) / Real.sqrt n := by
    have hG (s : Fin (t + 1)) :
        (if second then wW2 (G s n w) e else wW (G s n w) e) = fun i j => ∑ b, D (s,b) i * H (s,b) j :=
      cohGrad_factors xs (S s) (θ s n w) second e
    have hm := hspan n A D H
    cases second
    all_goals
      simp only [Bool.false_eq_true, ite_false, ite_true] at hG
      change o.mat _ n t A _ = _
      rw [funext hG]
      exact hm
  change (if tr then Ops.linearT else Ops.linear) (1 / Real.sqrt n)
    (if second then wW2 (o.step t (θt n w) (fun s => G s n w)) e
      else wW (o.step t (θt n w) (fun s => G s n w)) e) (x n w) = _
  rw [hmatrix]
  have ha := normalized_outer_step A (x n w) (fun pq : Factor t B × Factor t B => D pq.1)
    (fun pq => H pq.2) c (fun pq => K pq.1 pq.2 (factorGram D H)) tr
  cases tr
  all_goals
    simp only [mean, Bool.false_eq_true, ite_false, ite_true, Fintype.sum_prod_type] at ha ⊢
    exact ha

/-- Each frozen logit is the mean of a writable column. -/
lemma logit_columns (hs : MoeSmooth act dact ddact φ dφ ddφ) (hl : ∀ b, C11W (dl b) (ddl b))
    {o : MoeOpt} (ho : o.Regular B) (xs : Fin B → Fin 2 → ℝ) :
    ∃ x : Key T B N → Col N, (∀ a, Writable N (x a)) ∧ ∀ i n w,
      mean (x i) n w = frozenLogit act dact φ dφ o dl xs w i := by
  let S (A : Hist (T + 1) B N) (s : ℕ) (b : Fin B) :=
    if h : s < T + 1 then A ⟨s, h⟩ b else ∅
  let P (A : Hist (T + 1) B N) (t s n : ℕ) (w : MoeW N n) :=
    moeOptPath act dact φ dφ (1 / (n : ℝ)) o dl xs (fun r _ => S A r) w t s
  have hP (A : Hist (T + 1) B N) (t s : ℕ) (hst : s ≤ t) : Represents (P A t s) := by
    induction t generalizing s with
    | zero => exact init_represents N
    | succ t ih =>
      by_cases h : s ≤ t
      · simpa only [P, moeOptPath, ite_eq_left h] using ih s h
      · have he := step_represents hs hl ho xs (t := t) (fun r => S A r)
          (θ := fun r => P A t r) (fun r => ih r (Nat.le_of_lt_succ r.isLt))
        simpa only [P, moeOptPath, ite_eq_right h, Fin.val_last] using he
  let θ (A : Hist (T + 1) B N) (t n : ℕ) (w : MoeW N n) := P A t t n w
  let θi (i : Key T B N) := θ i.1 i.2.1.val
  refine ⟨fun i n w j => wQ (θi i n w) i.2.2.2 j * moeH act (θi i n w) (xs i.2.2.1) j,
    ?_, ?_⟩
  · intro i
    have hw : Represents (θi i) := hP i.1 i.2.1.val i.2.1.val le_rfl
    have hh1 := writable_h1 hw (xs i.2.2.1)
    exact Writable.mul (hw.2.1 i.2.2.2) (Writable.scaleMap hs.act_c11 hh1)
  · intro i n w
    simp only [mean, frozenLogit, θi, θ, P, S, moeOptFrozen, moeOptAt, moeLogit, div_eq_mul_inv, one_mul]
    exact mul_comm _ _

/-- Fixed ordering for physical labels: W_e,W2_e then the dummy matrices for U,Q,v. -/
abbrev MatCount (N : ℕ) := (N+N) + (2+N+1)

def unpack {N n} (w : Idx (MatCount N) n → ℝ) : MoeW N n :=
  let v := IV.xiOf (M := N+N) (d := 2+N+1) w
  let A := IV.restr (M := N+N) (d := 2+N+1) w
  (fun i l => v i ⟨l, by omega⟩,
   fun e i => v i ⟨2 + (e : ℕ), by omega⟩,
   fun e => blk A (Fin.castAdd N e),
   fun e => blk A (Fin.natAdd N e),
   fun i => v i (Fin.last (2+N)))

/-- Scalar coordinates of the five parameter blocks in `MoeW` order. -/
private abbrev MoeIdx (N n : ℕ) :=
  (Fin n × Fin 2) ⊕ (Fin N × Fin n) ⊕ Idx N n ⊕ Idx N n ⊕ Fin n

/-- U, Q and v read disjoint seed columns; W and W2 read disjoint matrix labels. -/
private def unpackIndex {N n : ℕ} : MoeIdx N n → (Fin n × Fin (2+N+1)) ⊕ Idx (N+N) n
  | .inl (i, l) => .inl (i, ⟨l, by omega⟩)
  | .inr (.inl (e, i)) => .inl (i, ⟨2 + (e : ℕ), by omega⟩)
  | .inr (.inr (.inl (e, i, j))) => .inr (Fin.castAdd N e, i, j)
  | .inr (.inr (.inr (.inl (e, i, j)))) => .inr (Fin.natAdd N e, i, j)
  | .inr (.inr (.inr (.inr i))) => .inl (i, Fin.last (2+N))

private lemma unpackIndex_injective {N n : ℕ} :
    Function.Injective (unpackIndex (N := N) (n := n)) := by
  rintro (⟨i, l⟩ | ⟨e, i⟩ | ⟨e, i, j⟩ | ⟨e, i, j⟩ | i)
    (⟨i', l'⟩ | ⟨e', i'⟩ | ⟨e', i', j'⟩ | ⟨e', i', j'⟩ | i') h
  all_goals simp only [unpackIndex, Sum.inl.injEq, Sum.inr.injEq, reduceCtorEq, Prod.mk.injEq,
      Fin.ext_iff, Fin.val_castAdd, Fin.val_natAdd, Fin.val_last] at h ⊢
  all_goals omega

/-- Split an iid family into two independent blocks and reshape each block. -/
private lemma stdG_prod {I J X Y : Type} [Fintype I] [Fintype J]
    [MeasurableSpace X] [MeasurableSpace Y]
    {f : (I → ℝ) → X} {g : (J → ℝ) → Y} {μ : Measure X} {ν : Measure Y}
    (hf : MeasurePreserving f (stdG I) μ) (hg : MeasurePreserving g (stdG J) ν) :
    MeasurePreserving (fun x => (f (fun i => x (.inl i)), g (fun j => x (.inr j))))
      (stdG (I ⊕ J)) (μ.prod ν) :=
  (hf.prod hg).comp (measurePreserving_sumPiEquivProdPi (fun _ : I ⊕ J => ProbabilityTheory.gaussianReal 0 1))

/-- Unpacking the physical draw gives the MoE initialization law. -/
lemma unpack_law (N n : ℕ) : (matsLaw (MatCount N) n).map unpack = moeLaw N n := by
  have hsplit : MeasurePreserving (IV.splitLin (M := N+N) (d := 2+N+1) (n := n))
      (matsLaw (MatCount N) n) (stdG ((Fin n × Fin (2+N+1)) ⊕ Idx (N+N) n)) :=
    ⟨(LinearMap.continuous_of_finiteDimensional _).measurable,
      map_linear_orthonormal _ IV.splitLin_orthonormal⟩
  have hindex : MeasurePreserving (fun x (a : MoeIdx N n) => x (unpackIndex a))
      (stdG ((Fin n × Fin (2+N+1)) ⊕ Idx (N+N) n)) (stdG (MoeIdx N n)) :=
    ⟨measurable_pi_iff.2 fun _ => measurable_pi_apply _, stdG_map_comp unpackIndex_injective⟩
  have hmat := (measurePreserving_pi _ _ fun _ : Fin N => stdG_curry (Fin n) (Fin n)).comp
    (stdG_curry (Fin N) (Fin n × Fin n))
  have hshape := stdG_prod (stdG_curry (Fin n) (Fin 2)) (stdG_prod (stdG_curry (Fin N) (Fin n))
    (stdG_prod hmat (stdG_prod hmat (MeasurePreserving.id (stdG (Fin n))))))
  exact (hshape.comp (hindex.comp hsplit)).map_eq

/-- Transfer a draw by relabeling its matrix count; no independent copy is introduced. -/
def packDraw (p : Tape) {N} (h : p.M = MatCount N) (n) (w : p.Draw n) : MoeW N n :=
  unpack (fun a => w (Fin.cast h.symm a.1, a.2))

/-- Use a common physical indexing even when two compiled tapes have different lengths. -/
structure Physical (N : ℕ) extends Tape where
  labels : M = MatCount N

def Physical.draw (p : Physical N) {n : ℕ} (w : Idx (MatCount N) n → ℝ) : p.toTape.Draw n :=
  fun a => w (Fin.cast p.labels a.1, a.2)

def Physical.row (p : Physical N) (n : ℕ) (w : Idx (MatCount N) n → ℝ) (i : Fin n) : Vec p.K :=
  GenX.gvarsT p.mat p.tr (GenX.xM (fun _ => 1) p.φ p.ψ) n p.K (p.draw w) i

/-- A slot embedding preserves moments and row registers on the same draw. -/
def Preserves (p q : Physical N) (ι : Fin p.K → Fin q.K) : Prop :=
  ∀ n w j, q.toTape.live n (q.draw w) (ι j) = p.toTape.live n (p.draw w) j ∧
    ∀ i, q.row n w i (ι j) = p.row n w i j

/-- Pulling a primitive back by separate scalar and row selections preserves its bounds. -/
private lemma regular_select {f : Slot} (hf : Regular f) {k a : ℕ}
    (e : Fin a → Fin k) (s : Vec k) :
    let F := fun x : Vec k × Vec k => f a (fun c => x.1 (e c)) (fun c => x.2 (e c))
    ∃ δ > 0, ∃ C : ℝ, ∃ p : ℕ,
      ∀ x y : Vec k × Vec k, ‖x.1 - s‖ < δ → ‖y.1 - s‖ < δ →
      DifferentiableAt ℝ F x ∧
      ‖fderiv ℝ F x - fderiv ℝ F y‖ ≤ C * (1 + ‖x.2‖ + ‖y.2‖)^p * ‖x - y‖ := by
  let L := selectCLM e
  let P := L.prodMap L
  let g := Function.uncurry (f a)
  change ∃ δ > 0, ∃ C : ℝ, ∃ p : ℕ,
    ∀ x y : Vec k × Vec k, ‖x.1 - s‖ < δ → ‖y.1 - s‖ < δ →
    DifferentiableAt ℝ (g ∘ P) x ∧
    ‖fderiv ℝ (g ∘ P) x - fderiv ℝ (g ∘ P) y‖ ≤ C * (1 + ‖x.2‖ + ‖y.2‖)^p * ‖x-y‖
  have hP (v : Vec k × Vec k) : ‖P v‖ ≤ ‖v‖ :=
    max_le_max (norm_selectCLM e v.1) (norm_selectCLM e v.2)
  have hPn : ‖P‖ ≤ 1 :=
    ContinuousLinearMap.opNorm_le_bound _ zero_le_one fun v => by simpa using hP v
  obtain ⟨δ, hδ, C, d, h⟩ := hf a (L s)
  refine ⟨δ, hδ, max C 0, d, fun x y hx hy => ?_⟩
  have hs (v : Vec k × Vec k) (hv : ‖v.1 - s‖ < δ) : ‖(P v).1 - L s‖ < δ := by
    change ‖L v.1 - L s‖ < δ
    rw [← map_sub]
    exact (norm_selectCLM e _).trans_lt hv
  obtain ⟨hdx, hxy⟩ := h (P x) (P y) (hs x hx) (hs y hy)
  have hdy := (h (P y) (P y) (hs y hy) (hs y hy)).1
  refine ⟨hdx.comp x P.differentiableAt, ?_⟩
  rw [fderiv_comp x hdx P.differentiableAt, fderiv_comp y hdy P.differentiableAt,
    P.fderiv, P.fderiv, ← ContinuousLinearMap.sub_comp]
  calc
    _ ≤ ‖fderiv ℝ g (P x) - fderiv ℝ g (P y)‖ * ‖P‖ :=
      ContinuousLinearMap.opNorm_comp_le _ _
    _ ≤ ‖fderiv ℝ g (P x) - fderiv ℝ g (P y)‖ := by
      simpa using mul_le_mul_of_nonneg_left hPn (norm_nonneg _)
    _ ≤ C * (1 + ‖(P x).2‖ + ‖(P y).2‖)^d * ‖P x - P y‖ := hxy
    _ ≤ max C 0 * (1 + ‖x.2‖ + ‖y.2‖)^d * ‖x-y‖ := by
      rw [← map_sub]
      gcongr
      · exact le_max_left _ _
      · exact norm_selectCLM e x.2
      · exact norm_selectCLM e y.2
      · exact hP (x-y)

section Join
variable {m : ℕ} (p : Fin m → Physical N)

private abbrev joinArity := ∑ a, (p a).K

private abbrev joinIndex (a : Fin m) (j : Fin (p a).K) : Fin (joinArity p) :=
  finSigmaFinEquiv ⟨a, j⟩

private lemma joinIndex_lt (a : Fin m) {b j : Fin (p a).K} (h : b < j) :
    joinIndex p a b < joinIndex p a j := by
  change (joinIndex p a b : ℕ) < (joinIndex p a j : ℕ)
  change (b : ℕ) < (j : ℕ) at h
  simpa only [finSigmaFinEquiv_apply, Nat.add_lt_add_iff_left] using h

/-- Select the earlier registers of this block from the global prefix. -/
private def joinPrefix (a : Fin m) (j : Fin (p a).K) (c : Fin (j : ℕ)) :
    Fin (joinIndex p a j : ℕ) :=
  ⟨joinIndex p a ⟨c, c.isLt.trans j.isLt⟩, joinIndex_lt p a c.isLt⟩

private abbrev joinBlock := (a : Fin m) × Fin (p a).K

private def joinLookup (k : Fin (joinArity p)) : joinBlock p :=
  finSigmaFinEquiv.symm k

private lemma joinLookup_at (a : Fin m) (j : Fin (p a).K) :
    joinLookup p ⟨joinIndex p a j, (joinIndex p a j).isLt⟩ = ⟨a, j⟩ :=
  finSigmaFinEquiv.symm_apply_apply _

private def joinSlotEval (f : Fin m → Slot) {k : ℕ} (aj : joinBlock p)
    (h : (joinIndex p aj.1 aj.2 : ℕ) = k) (s z : Vec k) : ℝ :=
  let e (c : Fin (aj.2 : ℕ)) := Fin.cast h (joinPrefix p aj.1 aj.2 c)
  f aj.1 aj.2 (fun c => s (e c)) (fun c => z (e c))

private def joinSlot (f : Fin m → Slot) : Slot := fun k s z =>
  if h : k < joinArity p then
    joinSlotEval p f (joinLookup p ⟨k, h⟩)
      (congrArg Fin.val (finSigmaFinEquiv.apply_symm_apply ⟨k, h⟩)) s z
  else 0

private lemma regular_joinSlot (f : Fin m → Slot) (hf : ∀ a, Regular (f a)) :
    Regular (joinSlot p f) := by
  intro k s
  by_cases hk : k < joinArity p
  · simp only [joinSlot, dite_eq_left hk, joinSlotEval, Function.uncurry_def]
    exact regular_select (hf _) _ s
  · simp only [joinSlot, dite_eq_right hk, Function.uncurry_def]
    refine ⟨1, zero_lt_one, 0, 0, fun x y _ _ => ?_⟩
    simp

private lemma joinSlot_at (f : Fin m → Slot) (a : Fin m) (j : Fin (p a).K)
    (s z : Vec (joinIndex p a j : ℕ)) :
    joinSlot p f (joinIndex p a j) s z =
      f a j (fun c => s (joinPrefix p a j c)) (fun c => z (joinPrefix p a j c)) := by
  rw [joinSlot, dite_eq_left (joinIndex p a j).isLt]
  have eval (aj : joinBlock p) (h : (joinIndex p aj.1 aj.2 : ℕ) = (joinIndex p a j : ℕ))
      (ha : aj = ⟨a, j⟩) :
      joinSlotEval p f aj h s z =
        f a j (fun c => s (joinPrefix p a j c)) (fun c => z (joinPrefix p a j c)) := by
    subst aj
    rfl
  exact eval _ _ (joinLookup_at p a j)

/-- Concatenate the blocks, with zero instructions past the last block. -/
private def joined : Physical N where
  M := MatCount N
  K := joinArity p
  labels := rfl
  mat k := if h : k < joinArity p then
      let aj := joinLookup p ⟨k, h⟩
      Fin.cast (p aj.1).labels ((p aj.1).mat aj.2)
    else ⟨0, by
      change 0 < (N+N) + (2+N+1)
      omega⟩
  tr k := if h : k < joinArity p then
      let aj := joinLookup p ⟨k, h⟩
      (p aj.1).tr aj.2
    else false
  φ := joinSlot p fun a => (p a).φ
  ψ := joinSlot p fun a => (p a).ψ
  regφ := regular_joinSlot p _ fun a => (p a).regφ
  regψ := regular_joinSlot p _ fun a => (p a).regψ

private lemma joined_mat (a : Fin m) (j : Fin (p a).K) :
    (joined p).mat (joinIndex p a j) = Fin.cast (p a).labels ((p a).mat j) := by
  simp only [joined, dite_eq_left (joinIndex p a j).isLt]
  exact congrArg (fun aj : joinBlock p => Fin.cast (p aj.1).labels ((p aj.1).mat aj.2))
    (joinLookup_at p a j)

private lemma joined_tr (a : Fin m) (j : Fin (p a).K) :
    (joined p).tr (joinIndex p a j) = (p a).tr j := by
  simp only [joined, dite_eq_left (joinIndex p a j).isLt]
  exact congrArg (fun aj : joinBlock p => (p aj.1).tr aj.2) (joinLookup_at p a j)

/-- A row register is the matrix action at its own stage, read at the final horizon. -/
private lemma physical_row_eq (q : Physical N) (n : ℕ) (w : Idx (MatCount N) n → ℝ)
    (j : Fin q.K) (i : Fin n) :
    let x := GenX.xin (GenX.xM (fun _ => 1) q.φ q.ψ) (q.row n w) j
    let W := blk (q.draw w) (q.mat j)
    q.row n w i j =
      (if q.tr j then Ops.linearT (1 / Real.sqrt n) W x else Ops.linear (1 / Real.sqrt n) W x) i := by
  let X : GenX.InMap := GenX.xM (fun _ => 1) q.φ q.ψ
  have hj : (j : ℕ) + 1 ≤ q.K := j.isLt
  have hrow := congrFun (congrFun (GenX.gvarsT_restrictD q.mat q.tr X hj (q.draw w)) i)
    (Fin.last (j : ℕ))
  change q.row n w i j = _ at hrow
  rw [hrow]
  simp only [GenX.gvarsT, Fin.snoc_last]
  rw [← GenX.xin_gvarsT_stage q.mat q.tr X le_rfl j.isLt.le (q.draw w)]
  rfl

private lemma joined_preserves (a : Fin m) : Preserves (p a) (joined p) (joinIndex p a) := by
  intro n w
  have wf : WellFounded (fun b j : Fin (p a).K => b < j) :=
    (measure (fun j : Fin (p a).K => j.val)).wf
  intro j
  induction j using wf.induction with
  | h j ih =>
    let q := joined p
    let r := p a
    let t : Fin q.K := joinIndex p a j
    have ht : (t : ℕ) ≤ q.K := t.isLt.le
    have hj : (j : ℕ) ≤ r.K := j.isLt.le
    have hm : (fun c : Fin (j : ℕ) =>
        GenX.momF q.ψ (q.row n w) (joinPrefix p a j c)) =
        fun c : Fin (j : ℕ) => GenX.momF r.ψ (r.row n w) c := by
      funext c
      exact (ih ⟨c, c.isLt.trans j.isLt⟩ c.isLt).1
    have hg (i : Fin n) :
        (fun c : Fin (j : ℕ) => q.row n w i (Fin.castLE t.isLt.le (joinPrefix p a j c))) =
          fun c : Fin (j : ℕ) => r.row n w i (Fin.castLE j.isLt.le c) := by
      funext c
      exact (ih ⟨c, c.isLt.trans j.isLt⟩ c.isLt).2 i
    constructor
    · change GenX.momF q.ψ (q.row n w) t = GenX.momF r.ψ (r.row n w) j
      rw [GenX.momF_eq q.ψ (q.row n w) t, GenX.momF_eq r.ψ (r.row n w) j,
        dite_eq_left ht, dite_eq_left hj]
      congr 1
      refine Finset.sum_congr rfl fun i _ => ?_
      change joinSlot p (fun a => (p a).ψ) t _ _ = _
      rw [joinSlot_at, hm, hg i]
    · have hx : GenX.xin (GenX.xM (fun _ => 1) q.φ q.ψ) (q.row n w) t =
          GenX.xin (GenX.xM (fun _ => 1) r.φ r.ψ) (r.row n w) j := by
        funext i
        rw [GenX.xin_xM (fun _ => 1) q.φ q.ψ (q.row n w) ht i,
          GenX.xin_xM (fun _ => 1) r.φ r.ψ (r.row n w) hj i]
        change 1 * joinSlot p (fun a => (p a).φ) t _ _ = _
        rw [joinSlot_at, hm, hg i]
      intro i
      change q.row n w i t = r.row n w i j
      rw [physical_row_eq q n w t i, physical_row_eq r n w j i]
      have htr : q.tr t = r.tr j := joined_tr p a j
      have hW : blk (q.draw w) (q.mat t) = blk (r.draw w) (r.mat j) := by
        have hmat : q.mat t = Fin.cast r.labels (r.mat j) := joined_mat p a j
        rw [hmat]
        rfl
      rw [htr, hW, hx]

end Join

/-- Join tapes on one draw by reindexing each block’s prefix. -/
lemma join_tapes {I : Type} [Fintype I] (p : I → Physical N) :
    ∃ (q : Physical N) (ι : (a : I) → Fin (p a).K → Fin q.K), ∀ a, Preserves (p a) q (ι a) := by
  let e := Fintype.equivFin I
  let r : Fin (Fintype.card I) → Physical N := fun a => p (e.symm a)
  have transport (u v q : Physical N) (h : u = v) (ι : Fin u.K → Fin q.K)
      (hp : Preserves u q ι) :
      Preserves v q (fun j => ι (Fin.cast (congrArg (fun t => t.K) h.symm) j)) := by
    subst v
    exact hp
  have h (a : I) : r (e a) = p a := congrArg p (e.symm_apply_apply a)
  exact ⟨joined r, fun a j => joinIndex r (e a) (Fin.cast (congrArg (fun t => t.K) (h a).symm) j),
    fun a => transport _ _ _ (h a) _ (joined_preserves r (e a))⟩

private lemma regular_const (c : ℝ) : Regular (fun _ _ _ => c) := by
  intro k s
  exact ⟨1, zero_lt_one, 0, 0, fun x y _ _ => by simp [Function.uncurry_def]⟩

/-- A single arity of a slot; all other arities are unused. -/
private def atArity (a : ℕ) (f : Vec a → Vec a → ℝ) : Slot := fun k s z =>
  if h : k = a then f (fun i => s (Fin.cast h.symm i)) (fun i => z (Fin.cast h.symm i))
  else 0

@[simp] private lemma atArity_self (a : ℕ) (f : Vec a → Vec a → ℝ) (s z : Vec a) :
    atArity a f a s z = f s z := by simp [atArity]

/-- Pull a decoder back to a tape with more registers. -/
private def pullSlot {k a : ℕ} (e : Fin a → Fin k) (f : Slot) : Slot :=
  atArity k fun s z => f a (fun i => s (e i)) (fun i => z (e i))

private lemma regular_pullSlot {k a : ℕ} (e : Fin a → Fin k) {f : Slot} (hf : Regular f) :
    Regular (pullSlot e f) := by
  intro b s
  by_cases hb : b = k
  · subst b
    simpa only [pullSlot, Function.uncurry_def, atArity_self] using regular_select hf e s
  · simpa only [pullSlot, atArity, dite_eq_right hb, Function.uncurry_def] using regular_const 0 b s

private def lastRow : Slot := fun k _ z =>
  if h : 0 < k then z ⟨k - 1, by omega⟩ else 0

private lemma regular_lastRow : Regular lastRow := by
  intro k s
  by_cases hk : 0 < k
  · simp only [lastRow, dite_eq_left hk, Function.uncurry_def]
    let L : (Vec k × Vec k) →L[ℝ] ℝ :=
      (ContinuousLinearMap.proj (⟨k - 1, by omega⟩ : Fin k)).comp
        (ContinuousLinearMap.snd ℝ (Vec k) (Vec k))
    refine ⟨1, zero_lt_one, 0, 0, fun x y _ _ => ?_⟩
    change DifferentiableAt ℝ L x ∧ ‖fderiv ℝ L x - fderiv ℝ L y‖ ≤ _
    simp [L.differentiableAt, L.fderiv]
  · simpa only [lastRow, dite_eq_right hk, Function.uncurry_def] using regular_const 0 k s

private lemma lastRow_succ (k : ℕ) (s z : Vec (k + 1)) :
    lastRow (k + 1) s z = z (Fin.last k) := by
  rw [lastRow, dite_eq_left (Nat.succ_pos k)]
  rfl

private def dummyLabel (N : ℕ) : Fin (MatCount N) :=
  Fin.natAdd (N+N) 0

private def emptyTape (N : ℕ) : Physical N where
  M := MatCount N
  K := 0
  mat := fun _ => dummyLabel N
  tr := fun _ => false
  φ := fun _ _ _ => 0
  ψ := fun _ _ _ => 0
  regφ := regular_const 0
  regψ := regular_const 0
  labels := rfl

/-- Append a simultaneous matrix action and moment, without changing earlier instructions. -/
private def appendStage (p : Physical N) (l : Fin (MatCount N)) (tr : Bool)
    (f g : Slot) (hf : Regular f) (hg : Regular g) : Physical N where
  M := p.M
  K := p.K + 1
  mat k := if k = p.K then Fin.cast p.labels.symm l else p.mat k
  tr k := if k = p.K then tr else p.tr k
  φ k := if k = p.K then f k else p.φ k
  ψ k := if k = p.K then g k else p.ψ k
  regφ := fun k s => by
    by_cases h : k = p.K
    · simpa only [ite_eq_left h] using hf k s
    · simpa only [ite_eq_right h] using p.regφ k s
  regψ := fun k s => by
    by_cases h : k = p.K
    · simpa only [ite_eq_left h] using hg k s
    · simpa only [ite_eq_right h] using p.regψ k s
  labels := p.labels

private lemma append_preserves (p : Physical N) (l : Fin (MatCount N)) (tr : Bool)
    (f g : Slot) (hf : Regular f) (hg : Regular g) :
    Preserves p (appendStage p l tr f g hf hg) Fin.castSucc := by
  let q := appendStage p l tr f g hf hg
  intro n w j
  have wf : WellFounded (fun b j : Fin p.K => b < j) :=
    (measure (fun j : Fin p.K => j.val)).wf
  induction j using wf.induction with
  | h j ih =>
    let t : Fin q.K := j.castSucc
    have hm : (fun c : Fin (j : ℕ) => GenX.momF q.ψ (q.row n w) c) =
        fun c : Fin (j : ℕ) => GenX.momF p.ψ (p.row n w) c := by
      funext c
      exact (ih ⟨c, c.isLt.trans j.isLt⟩ c.isLt).1
    have hr (i : Fin n) :
        (fun c : Fin (j : ℕ) => q.row n w i (Fin.castLE t.isLt.le c)) =
          fun c : Fin (j : ℕ) => p.row n w i (Fin.castLE j.isLt.le c) := by
      funext c
      exact (ih ⟨c, c.isLt.trans j.isLt⟩ c.isLt).2 i
    have ht : (j : ℕ) ≤ q.K := t.isLt.le
    have hne : (j : ℕ) ≠ p.K := j.isLt.ne
    constructor
    · change GenX.momF q.ψ (q.row n w) j = GenX.momF p.ψ (p.row n w) j
      rw [GenX.momF_eq q.ψ, GenX.momF_eq p.ψ, dite_eq_left ht, dite_eq_left j.isLt.le]
      congr 1
      refine Finset.sum_congr rfl fun i _ => ?_
      change (if (j : ℕ) = p.K then g j else p.ψ j) _ _ = _
      rw [ite_eq_right hne, hm, hr i]
    · have hx : GenX.xin (GenX.xM (fun _ => 1) q.φ q.ψ) (q.row n w) t =
          GenX.xin (GenX.xM (fun _ => 1) p.φ p.ψ) (p.row n w) j := by
        funext i
        change GenX.xin (GenX.xM (fun _ => 1) q.φ q.ψ) (q.row n w) j i = _
        rw [GenX.xin_xM _ _ _ _ ht i, GenX.xin_xM _ _ _ _ j.isLt.le i]
        change 1 * (if (j : ℕ) = p.K then f j else p.φ j) _ _ = _
        rw [ite_eq_right hne, hm, hr i]
      intro i
      change q.row n w i t = p.row n w i j
      rw [physical_row_eq q n w t i, physical_row_eq p n w j i]
      have htr : q.tr t = p.tr j := ite_eq_right hne
      have hmat : q.mat t = p.mat j := ite_eq_right hne
      rw [htr, hmat, hx]
      rfl

private def Decodes (p : Physical N) (f : Slot) (x : Col N) : Prop :=
  ∀ n w i, f p.K (p.toTape.live n (p.draw w)) (p.row n w i) = x n (unpack w) i

private abbrev Lowered (x : Col N) : Prop :=
  ∃ (p : Physical N) (j : Fin p.K) (f : Slot), Regular f ∧ Decodes p f x ∧
    ∀ n w, p.toTape.live n (p.draw w) j = mean x n (unpack w)

private lemma decodes_pull {p q : Physical N} {e : Fin p.K → Fin q.K} (he : Preserves p q e)
    {f : Slot} {x : Col N} (hx : Decodes p f x) : Decodes q (pullSlot e f) x := by
  intro n w i
  simp only [pullSlot, atArity_self]
  have hs : (fun j => q.toTape.live n (q.draw w) (e j)) = p.toTape.live n (p.draw w) :=
    funext fun j => (he n w j).1
  have hz : (fun j => q.row n w i (e j)) = p.row n w i :=
    funext fun j => (he n w j).2 i
  rw [hs, hz]
  exact hx n w i

/-- Store the average one stage after all registers used by the decoder are available. -/
private lemma recordMean (p : Physical N) {f : Slot} (hf : Regular f) {x : Col N}
    (hx : Decodes p f x) : Lowered x := by
  let q := appendStage p (dummyLabel N) false (fun _ _ _ => 0) f (regular_const 0) hf
  have he : Preserves p q Fin.castSucc := append_preserves p _ _ _ _ _ _
  refine ⟨q, Fin.last p.K, pullSlot Fin.castSucc f, regular_pullSlot _ hf, decodes_pull he hx, ?_⟩
  intro n w
  change GenX.momF q.ψ (q.row n w) p.K = _
  have hK : p.K ≤ q.K := Nat.le_succ p.K
  rw [GenX.momF_eq, dite_eq_left hK, mean]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  change (if p.K = p.K then f p.K else p.ψ p.K)
    (fun c => q.toTape.live n (q.draw w) c.castSucc)
    (fun c => q.row n w i c.castSucc) = _
  rw [ite_eq_left rfl, funext (fun c => (he n w c).1), funext (fun c => (he n w c).2 i)]
  exact hx n w i

/-- The newly appended row uses the original physical matrix on the decoded input. -/
private lemma appendQuery (p : Physical N) (l : Fin (MatCount N)) (tr : Bool)
    {f : Slot} (hf : Regular f) {x : Col N} (hx : Decodes p f x) :
    let q := appendStage p l tr f (fun _ _ _ => 0) hf (regular_const 0)
    ∀ n w i, lastRow q.K (q.toTape.live n (q.draw w)) (q.row n w i) =
      (if tr then Ops.linearT (1 / Real.sqrt n) (blk w l) (x n (unpack w))
        else Ops.linear (1 / Real.sqrt n) (blk w l) (x n (unpack w))) i := by
  let q := appendStage p l tr f (fun _ _ _ => 0) hf (regular_const 0)
  have he : Preserves p q Fin.castSucc := append_preserves p _ _ _ _ _ _
  dsimp only
  intro n w i
  refine (lastRow_succ p.K (q.toTape.live n (q.draw w)) (q.row n w i)).trans ?_
  refine (physical_row_eq q n w (Fin.last p.K) i).trans ?_
  have htr : q.tr p.K = tr := ite_eq_left rfl
  have hmat : q.mat p.K = Fin.cast p.labels.symm l := ite_eq_left rfl
  have hW : blk (q.draw w) (q.mat p.K) = blk w l := by
    rw [hmat]
    funext a b
    change w (Fin.cast p.labels (Fin.cast p.labels.symm l), a, b) = w (l, a, b)
    simp
  have hin : GenX.xin (GenX.xM (fun _ => 1) q.φ q.ψ) (q.row n w) p.K =
      x n (unpack w) := by
    funext a
    have hK : p.K ≤ q.K := Nat.le_succ p.K
    rw [GenX.xin_xM _ _ _ _ hK a, one_mul]
    change (if p.K = p.K then f p.K else p.φ p.K)
      (fun c => q.toTape.live n (q.draw w) c.castSucc)
      (fun c => q.row n w a c.castSucc) = _
    rw [ite_eq_left rfl, funext (fun c => (he n w c).1), funext (fun c => (he n w c).2 a)]
    exact hx n w a
  let input := GenX.xin (GenX.xM (fun _ => 1) q.φ q.ψ) (q.row n w) p.K
  change (if q.tr p.K then Ops.linearT _ (blk (q.draw w) (q.mat p.K)) input
      else Ops.linear _ (blk (q.draw w) (q.mat p.K)) input) i = _
  dsimp only [input]
  rw [htr, hW, hin]

/-- A seed is a forward action of its dummy matrix on the all-ones vector. -/
private lemma lower_seed (c : Fin (2+N+1)) {x : Col N}
    (hx : ∀ n (w : Idx (MatCount N) n → ℝ) i, IV.xiOf w i c = x n (unpack w) i) :
    Lowered x := by
  let p := emptyTape N
  let l := Fin.natAdd (N+N) c
  let q := appendStage p l false (fun _ _ _ => 1) (fun _ _ _ => 0)
    (regular_const 1) (regular_const 0)
  refine recordMean q regular_lastRow ?_
  intro n w i
  exact (appendQuery p l false (regular_const 1)
    (x := fun _ _ _ => 1) (fun _ _ _ => rfl) n w i).trans (hx n w i)

/-- Join a family and expose its decoders and mean indices on the common tape. -/
private lemma collectLowered {I : Type} [Fintype I] (x : I → Col N)
    (hx : ∀ a, Lowered (x a)) :
    ∃ (q : Physical N) (j : I → Fin q.K) (f : I → Slot),
      (∀ a, Regular (f a) ∧ Decodes q (f a) (x a)) ∧
      ∀ a n w, q.toTape.live n (q.draw w) (j a) = mean (x a) n (unpack w) := by
  choose p j f h using hx
  obtain ⟨q, e, he⟩ := join_tapes p
  refine ⟨q, fun a => e a (j a), fun a => pullSlot (e a) (f a), ?_, ?_⟩
  · exact fun a => ⟨regular_pullSlot _ (h a).1, decodes_pull (he a) (h a).2.1⟩
  · exact fun a n w => ((he a n w (j a)).1).trans ((h a).2.2 n w)

private lemma lower_arithmetic {x y : Col N} (hx : Lowered x) (hy : Lowered y) (mul : Bool) :
    Lowered (fun n w i => if mul then x n w i * y n w i else x n w i + y n w i) := by
  let cols : Fin 2 → Col N := ![x, y]
  have hc : ∀ a, Lowered (cols a) := by
    intro a
    fin_cases a
    · exact hx
    · exact hy
  obtain ⟨q, _, f, h, _⟩ := collectLowered cols hc
  obtain ⟨hm, ha⟩ := regular_arithmetic (h 0).1 (h 1).1
  cases mul
  · exact recordMean q ha fun n w i => congrArg₂ (· + ·) ((h 0).2 n w i) ((h 1).2 n w i)
  · exact recordMean q hm fun n w i => congrArg₂ (· * ·) ((h 0).2 n w i) ((h 1).2 n w i)

/-- Compile a writable column to a tape with a decoder and a stored mean. -/
lemma lower_one (x : Col N) (hx : Writable N x) :
    ∃ (p : Physical N) (j : Fin p.K) (decode : Slot), Regular decode ∧
      (∀ n w i, decode p.K (p.toTape.live n (p.draw w)) (p.row n w i) = x n (unpack w) i) ∧
      ∀ n w, p.toTape.live n (p.draw w) j = mean x n (unpack w) := by
  change Lowered x
  induction hx with
  | const a =>
    exact recordMean (emptyTape N) (regular_const a) (fun _ _ _ => rfl)
  | input l =>
    exact lower_seed ⟨l, by omega⟩ (fun _ _ _ => rfl)
  | router e =>
    exact lower_seed ⟨2 + (e : ℕ), by omega⟩ (fun _ _ _ => rfl)
  | readout =>
    exact lower_seed (Fin.last (2+N)) (fun _ _ _ => rfl)
  | @rowMap k F hF x _ ih =>
    obtain ⟨q, _, d, hd, _⟩ := collectLowered x ih
    refine recordMean q (regular_map (fun a => (hd a).1) hF) ?_
    intro n w i
    exact congrArg F (funext fun a => (hd a).2 n w i)
  | add _ _ ihx ihy => exact lower_arithmetic ihx ihy false
  | mul _ _ ihx ihy => exact lower_arithmetic ihx ihy true
  | @stat k f hf x _ ih =>
    obtain ⟨q, j, _, _, hm⟩ := collectLowered x ih
    let d := atArity k (fun s _ => f s)
    have hd : Regular d := by
      refine regular_scalar (fun a s => d a s 0) ?_
      intro a
      by_cases ha : a = k
      · subst a
        simpa only [d, atArity_self] using hf
      · simp only [d, atArity, dite_eq_right ha]
        refine ⟨differentiable_const 0, fun s => ⟨1, zero_lt_one, 0, ?_⟩⟩
        intro u hu v hv
        simp
    refine recordMean q (regular_pullSlot j hd) ?_
    intro n w i
    simp only [pullSlot, atArity_self, d, hm]
  | query second tr e _ ih =>
    obtain ⟨p, _, d, hd, hx, _⟩ := ih
    let l : Fin (MatCount N) :=
      Fin.castAdd (2+N+1) (if second then Fin.natAdd N e else Fin.castAdd N e)
    let q := appendStage p l tr d (fun _ _ _ => 0) hd (regular_const 0)
    refine recordMean q regular_lastRow ?_
    intro n w i
    have h := appendQuery p l tr hd hx n w i
    cases second
    all_goals cases tr
    all_goals exact h

/-- Compile a family of writable columns on one shared tape. -/
lemma lower_columns {I : Type} [Fintype I] (x : I → Col N) (hx : ∀ i, Writable N (x i)) :
    ∃ (p : Tape) (out : I → Fin p.K) (h : p.M = MatCount N),
      ∀ n w i, p.live n w (out i) = mean (x i) n (packDraw p h n w) := by
  obtain ⟨q, out, _, _, hm⟩ := collectLowered x (fun i => lower_one (x i) (hx i))
  refine ⟨q.toTape, out, q.labels, ?_⟩
  intro n w i
  let v : Idx (MatCount N) n → ℝ := fun a => w (Fin.cast q.labels.symm a.1, a.2)
  have he : q.draw v = w := by
    funext a
    change w (Fin.cast q.labels.symm (Fin.cast q.labels a.1), a.2) = w a
    simp
  have h := hm i n v
  rwa [he] at h

private lemma measurable_unpack (N n : ℕ) :
    Measurable (unpack : (Idx (MatCount N) n → ℝ) → MoeW N n) := by
  have hsplit : Measurable (fun w : Idx (MatCount N) n → ℝ =>
      (IV.xiOf (M := N+N) (d := 2+N+1) w, IV.restr w)) :=
    IV.measurable_splitE.comp (LinearMap.continuous_of_finiteDimensional IV.splitLin).measurable
  have hξ := measurable_fst.comp hsplit
  have hA := measurable_snd.comp hsplit
  unfold unpack blk
  fun_prop

/-- Compile and read the named means without changing the initialization law. -/
lemma compile_columns {I : Type} [Fintype I] (x : I → Col N) (hx : ∀ i, Writable N (x i)) :
    ∃ (p : Tape) (out : I → Fin p.K) (pack : ∀ n, p.Draw n → MoeW N n),
      (∀ n, Measurable (pack n)) ∧ (∀ n, (p.law n).map (pack n) = moeLaw N n) ∧
      ∀ n w i, p.live n w (out i) = mean (x i) n (pack n w) := by
  obtain ⟨p, out, h, he⟩ := lower_columns x hx
  refine ⟨p, out, packDraw p h, ?_, ?_, he⟩
  · intro n
    exact (measurable_unpack N n).comp (measurable_pi_iff.2 fun _ => measurable_pi_apply _)
  · intro n
    let reindex : Idx (MatCount N) n → Idx p.M n := fun a => (Fin.cast h.symm a.1, a.2)
    have hi : Function.Injective reindex := (Equiv.prodCongr (finCongr h.symm) (Equiv.refl _)).injective
    change ((stdG (Idx p.M n)).map (unpack ∘ fun w a => w (reindex a))) = moeLaw N n
    rw [← Measure.map_map (measurable_unpack N n)
      (measurable_pi_iff.2 fun _ => measurable_pi_apply _), stdG_map_comp hi]
    exact unpack_law N n

open scoped MatrixOrder in
/-- Project onto the named moments, allowing a rectangular Gaussian factor. -/
lemma project_field {I : Type} [Fintype I] (p : Tape) (out : I → Fin p.K)
    (pack : ∀ n, p.Draw n → MoeW N n) (hm : ∀ n, Measurable (pack n))
    (hp : ∀ n, (p.law n).map (pack n) = moeLaw N n)
    (F : ∀ n, MoeW N n → I → ℝ) (hF : ∀ n, Measurable (F n))
    (he : ∀ n w i, p.live n w (out i) = F n (pack n w) i)
    {R} (hc : InLawTo p.law (p.fine p.live) (gaussLaw R)) :
    ∃ S : I → I → ℝ, InLawTo (fun n => moeLaw N n)
      (fun n w i => Real.sqrt n * (F n w i - p.star (out i))) (gaussLaw S) := by
  classical
  let proj : Vec p.K → I → ℝ := fun v i => v (out i)
  have hcproj : Continuous proj := continuous_pi fun i => continuous_apply (out i)
  let A : Matrix I (Fin p.K) ℝ := Matrix.of fun i j => R (out i) j
  let S := CFC.sqrt (A * A.transpose)
  have hS : A * A.transpose = S * S.transpose :=
    (CLT.sqrt_mul_transpose (Blocks.posSemidef_mul_transpose A)).symm
  have hlaw : (gaussLaw R).map proj = gaussLaw S := by
    change ((stdG (Fin p.K)).map (fun v => (Matrix.of R).mulVec v)).map proj =
      (stdG I).map (fun v => S.mulVec v)
    rw [Measure.map_map hcproj.measurable (Blocks.measurable_mulVec (Matrix.of R))]
    exact Blocks.map_rows_eq A S hS
  let X (n : ℕ) (w : MoeW N n) (i : I) := Real.sqrt n * (F n w i - p.star (out i))
  have hmeas (n : ℕ) : Measurable (X n) :=
    measurable_pi_iff.2 fun i => (((measurable_pi_apply i).comp (hF n)).sub_const _).const_mul _
  refine ⟨S, fun n => (hmeas n).aemeasurable, ?_⟩
  intro g hg hb
  obtain ⟨C, hC⟩ := hb
  have hlim := hc.2 (g ∘ proj) (hg.comp hcproj) ⟨C, fun v => hC (proj v)⟩
  rw [← hlaw, integral_map hcproj.measurable.aemeasurable hg.measurable.aestronglyMeasurable]
  convert hlim using 1
  · funext n
    change (∫ w, (g ∘ X n) w ∂moeLaw N n) = _
    rw [← hp n, integral_map (hm n).aemeasurable (hg.measurable.comp (hmeas n)).aestronglyMeasurable]
    apply integral_congr_ae
    filter_upwards [] with w
    apply congrArg g
    funext i
    simp only [X, proj, Tape.fine, he]
  · rfl

/-- Each column is Borel, including the Gram statistics used by regular matrix updates. -/
private lemma Writable.measurable {x : Col N} (hx : Writable N x) (n : ℕ) :
    Measurable (x n) := by
  induction hx with
  | const => exact measurable_const
  | input =>
    unfold wU
    fun_prop
  | router =>
    unfold wQ
    fun_prop
  | readout =>
    unfold wv
    fun_prop
  | rowMap F hF _ ih =>
    exact measurable_pi_iff.2 fun i => hF.1.continuous.measurable.comp
      (measurable_pi_iff.2 fun a => (measurable_pi_apply i).comp (ih a))
  | add _ _ hx hy => exact hx.add hy
  | mul _ _ hx hy => exact hx.mul hy
  | stat f hf _ ih =>
    exact measurable_pi_iff.2 fun _ => hf.1.continuous.measurable.comp
      (measurable_pi_iff.2 fun a => (Finset.measurable_sum _ fun i _ =>
        (measurable_pi_apply i).comp (ih a)).div_const _)
  | query second tr e _ ih =>
    cases second
    all_goals cases tr
    all_goals
      apply measurable_pi_iff.2
      intro i
      simp only [Bool.false_eq_true, ite_false, ite_true, wW, wW2, Ops.linear_apply, Ops.linearT_apply]
      fun_prop

/-- The frozen logit field is Borel for every width. -/
lemma measurable_field (hs : MoeSmooth act dact ddact φ dφ ddφ) (hl : ∀ b, C11W (dl b) (ddl b))
    {o : MoeOpt} (ho : o.Regular B) (xs : Fin B → Fin 2 → ℝ) (n : ℕ) :
    Measurable (fun (w : MoeW N n) (i : Key T B N) => frozenLogit act dact φ dφ o dl xs w i) := by
  obtain ⟨x, hx, hout⟩ := logit_columns (T := T) hs hl ho xs
  apply measurable_pi_iff.2
  intro i
  change Measurable (fun w => frozenLogit act dact φ dφ o dl xs w i)
  rw [show (fun w => frozenLogit act dact φ dφ o dl xs w i) = mean (x i) n from
    funext fun w => (hout i n w).symm]
  exact (Finset.measurable_sum _ fun j _ => (measurable_pi_apply j).comp ((hx i).measurable n)).div_const _

end TensorEngine.TopKLimit.FrozenClt
