import TensorEngine.Proofs.Programs.Outer.MomBdd
import TensorEngine.Proofs.Programs.OuterAS.Program
import TensorEngine.Proofs.StableDegree.Domination

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterAS

variable {M d : ℕ} (P : ScalarProgram M d)

/-- Deterministic width-dependent kernels can be passed to the existing clipping induction. -/
abbrev inputAtWidth {r : ℕ → ℕ} (ψ : ℕ → Outer.Kern r) (σ : ℕ → ℝ) : GenX.InMap :=
  fun {n} k G => Outer.xO r (ψ n) σ k G

variable {s : ℕ → Fin d → ℝ} {B : ℝ}
local notation "X" => inputAtWidth (fun n => P.kernel (s n)) P.scale
local notation "Xc" => fun t : ℝ => inputAtWidth (fun n => Outer.clipK t (P.kernel (s n))) P.scale

theorem momDom_rows_atWidth (hs : ∀ n, ‖s n‖ ≤ B) {a : ℕ} (b : ℕ) (hb : b ≤ a) (q : ℕ) :
    Outer.MomDom fun n (G : Fin n → Fin a → ℝ) =>
      Outer.momA q (Outer.row P.order (P.kernel (s n)) G b hb) := by
  have hB : 0 ≤ B := (norm_nonneg (s 0)).trans (hs 0)
  -- The successor estimate needs several moment orders of the same prefix.
  revert hb q
  induction b with
  | zero =>
      intro hb q
      refine (Outer.momDom_const (a := a) 1).mono fun n _ G => ?_
      have hrow (i : Fin n) : ‖Outer.row P.order (P.kernel (s n)) G 0 hb i‖ = 0 := by
        rw [norm_eq_zero]
        funext j
        exact j.elim0
      simp only [Outer.momA, hrow, add_zero, one_pow]
      exact Outer.avg_const_le zero_le_one
  | succ b ih =>
      intro hb q
      have hprev : b ≤ a := Nat.le_of_succ_le hb
      obtain ⟨A, L, p, _, hkernel⟩ := kernel_bounds_on_cube P b hB
      -- The kernel value at zero may vary with width, but its bound is common to the cube.
      let C (n : ℕ) : ℝ := |P.kernel (s n) b 0 0| + |L|
      have hC (n : ℕ) : 0 ≤ C n := add_nonneg (abs_nonneg _) (abs_nonneg _)
      have hcoeff : Outer.MomDom (fun n (_ : Fin n → Fin a → ℝ) => C n) :=
        (Outer.momDom_const (a := a) (A + |L|)).mono fun n _ _ =>
          add_le_add (hkernel (s n) (hs n)).1 le_rfl
      -- Each inner slot contributes one power of the prefix moment.
      have hslots := (ih hprev (p + 1)).pow (fun _ _ => Outer.momA_nonneg _ _) (P.order b)
      have hprod := hcoeff.mul hslots (fun _ _ => pow_nonneg (Outer.momA_nonneg _ _) _)
      have hweight := ((Outer.momDom_const 1).add hprod).pow (fun n G =>
        add_nonneg zero_le_one (mul_nonneg (hC n)
          (pow_nonneg (Outer.momA_nonneg (p + 1) (Outer.row P.order (P.kernel (s n)) G b hprev)) _))) q
      have hsum := (Outer.momDom_momA (2 * q)).add (ih hprev (2 * q * (p + 1)))
      -- These two factors are exactly the pathwise successor bound at the selected scalar.
      refine (hweight.mul hsum (fun _ _ => add_nonneg (Outer.momA_nonneg _ _)
        (Outer.momA_nonneg _ _))).mono fun n _ G => ?_
      exact Outer.momA_row_succ_le (ψ := P.kernel (s n)) (hkernel (s n) (hs n)).2 G hb q

theorem boundedLip_clipped_atWidth (hs : ∀ n, ‖s n‖ ≤ B) (K : ℕ) :
    ∃ (Λ : ℝ) (p : ℕ), ∀ t : ℝ, 1 ≤ t →
      ClipMom.BLip (Xc t) K (Λ * t ^ p) (Λ * t ^ p) := by
  classical
  have hB : 0 ≤ B := (norm_nonneg (s 0)).trans (hs 0)
  choose A L p _hL hk using fun a => kernel_bounds_on_cube P a hB
  -- Sum the cube bounds over the finite program prefix before selecting a width.
  let D := ∑ b ∈ Finset.range K, (|A b| + |L b|)
  let q := (∑ b ∈ Finset.range K, p b) + 1
  let ρ := ∑ b ∈ Finset.range K, P.order b
  let S := ∑ b ∈ Finset.range K, |P.scale b|
  have hD : 0 ≤ D := Finset.sum_nonneg fun _ _ => by positivity
  have hS : 0 ≤ S := Finset.sum_nonneg fun _ _ => abs_nonneg _
  have hcoef (b : ℕ) (hb : b < K) : |A b| + |L b| ≤ D :=
    Finset.single_le_sum (f := fun j => |A j| + |L j|) (fun _ _ => by positivity) (Finset.mem_range.2 hb)
  have hq (b : ℕ) (hb : b < K) : p b + 1 ≤ q :=
    Nat.succ_le_succ (Finset.single_le_sum (f := p) (fun _ _ => Nat.zero_le _) (Finset.mem_range.2 hb))
  have hρ (b : ℕ) (hb : b < K) : P.order b ≤ ρ :=
    Finset.single_le_sum (f := P.order) (fun _ _ => Nat.zero_le _) (Finset.mem_range.2 hb)
  have hscale (b : ℕ) (hb : b < K) : |P.scale b| ≤ S :=
    Finset.single_le_sum (f := fun j => |P.scale j|) (fun _ _ => abs_nonneg _) (Finset.mem_range.2 hb)
  let F := 1 + D * (3 : ℝ) ^ q * (1 + (ρ : ℝ))
  have hF : 0 ≤ F := by
    dsimp only [F]
    positivity
  refine ⟨S * F ^ (K + 1), q * (K + 1), ?_⟩
  intro t ht
  have ht0 : 0 ≤ t := zero_le_one.trans ht
  -- The same polynomial bounds both clipped kernel estimates in P71 (4.1).
  let ℓ := D * (3 * t) ^ q
  have hℓ : 0 ≤ ℓ := mul_nonneg hD (pow_nonneg (by positivity) q)
  have hpow {u : ℝ} {j : ℕ} (hu : 0 ≤ u) (hut : u ≤ 3 * t) (hj : j ≤ q) :
      u ^ j ≤ (3 * t) ^ q :=
    (pow_le_pow_left₀ hu hut j).trans (pow_le_pow_right₀ (by linarith only [ht]) hj)
  let w := ℓ * (1 + (ρ : ℝ))
  have hw : 0 ≤ w := mul_nonneg hℓ (by positivity)
  let cap := F ^ (K + 1) * t ^ (q * (K + 1))
  -- Each register propagation contributes at most one factor of F * t^q.
  have hstep : 1 + w ≤ F * t ^ q := calc
    1 + w ≤ t ^ q + w := add_le_add (one_le_pow₀ ht) le_rfl
    _ = F * t ^ q := by
      dsimp only [w, ℓ, F]
      rw [mul_pow]
      ring
  have hcap (j : ℕ) (hj : j ≤ K + 1) : (1 + w) ^ j ≤ cap := calc
    (1 + w) ^ j ≤ (1 + w) ^ (K + 1) := pow_le_pow_right₀ (by linarith only [hw]) hj
    _ ≤ (F * t ^ q) ^ (K + 1) := pow_le_pow_left₀ (by positivity) hstep _
    _ = cap := by rw [mul_pow, ← pow_mul]
  rw [mul_assoc S]
  have hScap : 0 ≤ S * cap := mul_nonneg hS (mul_nonneg (pow_nonneg hF _) (pow_nonneg ht0 _))
  refine ⟨hScap, hScap, ?_, ?_, fun n => Outer.xO_equiv (Outer.clipK t (P.kernel (s n))) P.scale n,
    fun n a => Outer.meas_xO P.scale ((kernPL_at P (s n)).meas_clip t) n a⟩
  · intro n a ha G G'
    let ψ := Outer.clipK t (P.kernel (s n))
    have hlip (b : ℕ) (hb : b ≤ a) (x y : Slots b (P.order b)) :
        |ψ b x.1 x.2 - ψ b y.1 y.2| ≤ ℓ * ‖x - y‖ := by
      have hbK := lt_of_le_of_lt hb ha
      have hL : |L b| ≤ D := (le_add_of_nonneg_left (abs_nonneg (A b))).trans (hcoef b hbK)
      have hp := (Nat.le_succ (p b)).trans (hq b hbK)
      exact (Outer.clipK_lip (hk b (s n) (hs n)).2 ht0 x y).trans
        (mul_le_mul_of_nonneg_right (mul_le_mul hL (hpow (by positivity) (by linarith only [ht]) hp)
          (by positivity) hD) (norm_nonneg _))
    -- Comparing executions of the same clipped kernel cancels every kernel defect.
    have hreg := Outer.vn_reg_sub_le (ψ := ψ) (ψ' := ψ) hℓ
      (fun b hb => hρ b (lt_of_le_of_lt hb ha)) hlip G G'
    simp only [Outer.kgap_self, ClipMom.vn_zero, Finset.sum_const_zero, add_zero] at hreg
    let V := ∑ b, ClipMom.vn fun i => G i b - G' i b
    have hV : 0 ≤ V := Finset.sum_nonneg fun _ _ => ClipMom.vn_nonneg _
    have hgap : ClipMom.vn (Outer.reg P.order ψ G a - Outer.reg P.order ψ G' a) ≤ cap * V := calc
      _ ≤ w * V * (1 + w) ^ a := hreg
      _ ≤ (1 + w) * V * (1 + w) ^ a :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (le_add_of_nonneg_left zero_le_one) hV)
          (pow_nonneg (by positivity) a)
      _ = (1 + w) ^ (a + 1) * V := by
        rw [pow_succ]
        ring
      _ ≤ cap * V := mul_le_mul_of_nonneg_right (hcap _ (Nat.succ_le_succ ha.le)) hV
    -- Extract the instruction's scalar multiplier from the column norm.
    have heq : Xc t a G - Xc t a G' = P.scale a • (Outer.reg P.order ψ G a - Outer.reg P.order ψ G' a) := by
      funext i
      simp only [inputAtWidth, ψ, Outer.xO, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, mul_sub]
    rw [heq, ClipMom.vn_smul]
    calc
      _ ≤ S * (cap * V) := mul_le_mul (hscale a ha) hgap (ClipMom.vn_nonneg _) hS
      _ = S * cap * V := (mul_assoc _ _ _).symm
  · intro n a ha G j
    have hk' := hk a (s n) (hs n)
    have habs (x : Slots a (P.order a)) : |Outer.clipK t (P.kernel (s n)) a x.1 x.2| ≤ ℓ := by
      have hcoeff : |P.kernel (s n) a 0 0| + |L a| ≤ D :=
        (add_le_add (hk'.1.trans (le_abs_self _)) le_rfl).trans (hcoef a ha)
      exact (Outer.clipK_abs_le hk'.2 ht0 x).trans
        (mul_le_mul hcoeff (hpow (by positivity) (by linarith only [ht]) (hq a ha)) (by positivity) hD)
    -- Averaging preserves the absolute bound, which fits in one propagation factor.
    have hℓcap : ℓ ≤ cap := calc
      ℓ ≤ w := le_mul_of_one_le_right hℓ (le_add_of_nonneg_right (Nat.cast_nonneg ρ))
      _ ≤ 1 + w := le_add_of_nonneg_left zero_le_one
      _ = (1 + w) ^ 1 := (pow_one _).symm
      _ ≤ cap := hcap 1 (Nat.succ_le_succ (Nat.zero_le K))
    change |P.scale a * Outer.reg P.order (Outer.clipK t (P.kernel (s n))) G a j| ≤ S * cap
    rw [abs_mul]
    exact mul_le_mul (hscale a ha) ((Outer.abs_reg_le le_rfl habs G j).trans hℓcap) (abs_nonneg _) hS

open Finset Outer in
open ClipMom (vn vn_nonneg) in
theorem clipping_defect_stage (hs : ∀ n, ‖s n‖ ≤ B) (a e : ℕ) :
    ∃ (C : ℝ) (m : ℕ), 0 ≤ C ∧ ∀ t : ℝ, 1 ≤ t → ∀ n, 1 ≤ n → ∀ G : Fin n → Fin a → ℝ,
      (Stab.ms (X a G - Xc t a G)) ^ 2 ≤ C / t ^ e * Outer.momA m G := by
  classical
  -- Choose the kernel constants on the whole scalar cube before fixing the width.
  have hB := (norm_nonneg (s 0)).trans (hs 0)
  choose _A L p _hL hcube using fun b => kernel_bounds_on_cube P b hB
  have hPL (b n : ℕ) : Limits.PLn (fun x : Slots b (P.order b) =>
      P.kernel (s n) b x.1 x.2) (L b) (p b) := (hcube b (s n) (hs n)).2
  let Ls := ∑ b ∈ range (a + 1), |L b|
  let ps := ∑ b ∈ range (a + 1), p b
  let ρ := ∑ b ∈ range (a + 1), P.order b
  have hmem (b : ℕ) (hb : b ≤ a) : b ∈ range (a + 1) := mem_range.2 (Nat.lt_succ_of_le hb)
  have hr (b : ℕ) (hb : b ≤ a) : P.order b ≤ ρ :=
    single_le_sum (f := P.order) (fun _ _ => Nat.zero_le _) (hmem b hb)
  have hLs : 0 ≤ Ls := sum_nonneg fun _ _ => abs_nonneg _
  -- Each of the a propagation steps costs at most a factor proportional to K^ps.
  let u := ps * a + e
  let q (b : ℕ) := p b + 1 + u
  let R (b : Fin (a + 1)) (n : ℕ) (G : Fin n → Fin a → ℝ) :=
    row P.order (P.kernel (s n)) G b (Nat.lt_succ_iff.1 b.isLt)
  let N (b : Fin (a + 1)) (n : ℕ) (G : Fin n → Fin a → ℝ) :=
    (|L b| * 2 ^ q b) ^ 2 * (momA (2 * q b) (R b n G) * momA (q b) (R b n G) ^ (2 * P.order b))
  -- Dominate the squared sum of the kernel-gap moment bounds by one G-var moment.
  have hN (b : Fin (a + 1)) : MomDom (N b) := by
    have hrow (j : ℕ) : MomDom (fun n G => momA j (R b n G)) :=
      momDom_rows_atWidth P hs b (Nat.lt_succ_iff.1 b.isLt) j
    exact ((hrow (2 * q b)).mul
      ((hrow (q b)).pow (fun _ _ => momA_nonneg _ _) (2 * P.order b))
      (fun _ _ => pow_nonneg (momA_nonneg _ _) _)).const_mul (sq_nonneg _)
  have hsum0 (n : ℕ) (G : Fin n → Fin a → ℝ) : 0 ≤ ∑ b, N b n G :=
    sum_nonneg fun _ _ => mul_nonneg (sq_nonneg _)
      (mul_nonneg (momA_nonneg _ _) (pow_nonneg (momA_nonneg _ _) _))
  obtain ⟨A, m, hA, hdom⟩ := (momDom_sum (F := N) univ (fun b _ => hN b)).pow hsum0 2
  let D : ℝ := 1 + Ls * 3 ^ ps * (1 + (ρ : ℝ))
  let F := P.scale a ^ 2 * ((a : ℝ) + 1) * (D ^ a) ^ 2
  refine ⟨F ^ 2 * A, m, mul_nonneg (sq_nonneg _) hA, ?_⟩
  intro K hK n hn G
  have hK0 : 0 < K := lt_of_lt_of_le zero_lt_one hK
  let ψ := P.kernel (s n)
  let ℓ := Ls * (3 * K) ^ ps
  have hℓ : 0 ≤ ℓ := mul_nonneg hLs (pow_nonneg (by positivity) _)
  -- All clipped kernels through line a share this Lipschitz bound.
  have hLip (b : ℕ) (hb : b ≤ a) (x y : Slots b (P.order b)) :
      |clipK K ψ b x.1 x.2 - clipK K ψ b y.1 y.2| ≤ ℓ * ‖x - y‖ := by
    refine (clipK_lip (hPL b n) hK0.le x y).trans (mul_le_mul_of_nonneg_right ?_ (norm_nonneg _))
    have hL : |L b| ≤ Ls := single_le_sum (f := fun j => |L j|) (fun _ _ => abs_nonneg _) (hmem b hb)
    have hp : p b ≤ ps := single_le_sum (f := p) (fun _ _ => Nat.zero_le _) (hmem b hb)
    exact mul_le_mul hL ((pow_le_pow_left₀ (by positivity : 0 ≤ 1 + 2 * K)
      (by linarith : 1 + 2 * K ≤ 3 * K) (p b)).trans (pow_le_pow_right₀ (by linarith) hp))
      (by positivity) hLs
  have hamp : (1 + ℓ * (1 + (ρ : ℝ))) ^ a ≤ D ^ a * K ^ (ps * a) := by
    rw [pow_mul K ps a, ← mul_pow]
    refine pow_le_pow_left₀ (by positivity) ?_ a
    calc
      1 + ℓ * (1 + (ρ : ℝ)) ≤ K ^ ps + ℓ * (1 + (ρ : ℝ)) := add_le_add (one_le_pow₀ hK) le_rfl
      _ = D * K ^ ps := by
        dsimp only [ℓ, D]
        rw [mul_pow]
        ring
  let Δ := reg P.order ψ G a - reg P.order (clipK K ψ) G a
  let g (b : Fin (a + 1)) := vn (kgap ψ (clipK K ψ) G b (Nat.lt_succ_iff.1 b.isLt))
  -- With the same G on both sides, only the defects on the original rows propagate.
  have hΔ : vn Δ ≤ (∑ b, g b) * (D ^ a * K ^ (ps * a)) := by
    have hz (c : Fin a) : vn (fun i => G i c - G i c) = 0 := by
      -- Pointwise cancellation leaves the constant column with value zero.
      simp only [sub_self]
      rw [ClipMom.vn_const, abs_zero, zero_mul]
    have h := vn_reg_sub_le (ψ := ψ) (ψ' := clipK K ψ) hℓ hr hLip G G
    simp only [hz, sum_const_zero, mul_zero, zero_add] at h
    exact h.trans (mul_le_mul_of_nonneg_left hamp (sum_nonneg fun _ _ => vn_nonneg _))
  -- Cauchy–Schwarz and the one-kernel estimate retain the positive-width normalization.
  have hS : (∑ b, g b) ^ 2 / n ≤ ((a : ℝ) + 1) * (∑ b, N b n G) / (K ^ u) ^ 2 := by
    have hcs : (∑ b, g b) ^ 2 ≤ ((a : ℝ) + 1) * ∑ b, g b ^ 2 := by
      simpa using sum_mul_sq_le_sq_mul_sq univ (fun _ : Fin (a + 1) => (1 : ℝ)) g
    calc
      _ ≤ (((a : ℝ) + 1) * ∑ b, g b ^ 2) / n := div_le_div_of_nonneg_right hcs (Nat.cast_nonneg n)
      _ = ((a : ℝ) + 1) * ∑ b, g b ^ 2 / n := by simp only [mul_div_assoc, sum_div]
      _ ≤ ((a : ℝ) + 1) * ∑ b, N b n G / (K ^ u) ^ 2 := by
        refine mul_le_mul_of_nonneg_left (sum_le_sum fun b _ => ?_) (by positivity)
        simpa only [g, N, R, ψ, q, div_pow, div_mul_eq_mul_div] using
          (vn_kgap_sq_le (ψ := ψ) (hPL b n) hK u G (Nat.lt_succ_iff.1 b.isLt))
      _ = _ := by simp only [mul_div_assoc, sum_div]
  have hx : Stab.ms (X a G - Xc K a G) = P.scale a ^ 2 * (vn Δ ^ 2 / n) := by
    rw [ClipMom.vn_sq]
    exact ms_smul_sub (P.scale a) (reg P.order ψ G a) (reg P.order (clipK K ψ) G a)
  -- Cancel the amplification against the extra ps*a powers in the kernel estimate.
  have hms : Stab.ms (X a G - Xc K a G) ≤ F * (∑ b, N b n G) / (K ^ e) ^ 2 := by
    rw [hx]
    calc
      _ ≤ P.scale a ^ 2 * (((∑ b, g b) ^ 2 / n) * (D ^ a * K ^ (ps * a)) ^ 2) := by
        refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg _)
        rw [div_mul_eq_mul_div, ← mul_pow]
        exact div_le_div_of_nonneg_right (pow_le_pow_left₀ (vn_nonneg _) hΔ 2) (Nat.cast_nonneg n)
      _ ≤ P.scale a ^ 2 * ((((a : ℝ) + 1) * (∑ b, N b n G) / (K ^ u) ^ 2) *
          (D ^ a * K ^ (ps * a)) ^ 2) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hS (sq_nonneg _)) (sq_nonneg _)
      _ = _ := by
        dsimp only [F, u]
        rw [pow_add]
        field_simp [hK0.ne'] <;> ring
  -- Squaring gives four powers of K^e, of which the statement needs only one.
  have hden : K ^ e ≤ ((K ^ e) ^ 2) ^ 2 := by
    rw [← pow_mul, ← pow_mul]
    exact pow_le_pow_right₀ hK (by omega)
  calc
    _ ≤ (F * (∑ b, N b n G) / (K ^ e) ^ 2) ^ 2 := pow_le_pow_left₀ (Stab.ms_nonneg _) hms 2
    _ = F ^ 2 / ((K ^ e) ^ 2) ^ 2 * (∑ b, N b n G) ^ 2 := by rw [div_pow, mul_pow, div_mul_eq_mul_div]
    _ ≤ F ^ 2 / K ^ e * (A * momA m G) :=
      mul_le_mul (div_le_div_of_nonneg_left (sq_nonneg _) (pow_pos hK0 _) hden)
        (hdom n hn G) (sq_nonneg _) (by positivity)
    _ = F ^ 2 * A / K ^ e * momA m G := by ring

theorem clipping_defect_atWidth (hs : ∀ n, ‖s n‖ ≤ B) (K e : ℕ) :
    ∃ (C : ℝ) (m : ℕ), 0 ≤ C ∧ ∀ t : ℝ, 1 ≤ t → ∀ n a, a < K → ∀ G : Fin n → Fin a → ℝ,
      (Stab.ms (X a G - Xc t a G)) ^ 2 ≤ C / t ^ e * (1 + ∑ b, (∑ i, |G i b| ^ m) / n) := by
  classical
  choose C m hC hstage using fun a => clipping_defect_stage P hs a e
  -- These finite sums dominate every stage constant and moment order before K.
  let D := ∑ a ∈ Finset.range K, C a
  let q := ∑ a ∈ Finset.range K, m a
  have hD : 0 ≤ D := Finset.sum_nonneg fun a _ => hC a
  have hDq : 0 ≤ D * 2 ^ (q + 1) := mul_nonneg hD (by positivity)
  refine ⟨D * 2 ^ (q + 1), 2 * (q + 1), hDq, ?_⟩
  intro t ht n a ha G
  have htpow : 0 ≤ t ^ e := pow_nonneg (zero_le_one.trans ht) e
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · -- At width zero the mean square vanishes by real division by zero.
    have hz : Stab.ms (X a G - Xc t a G) = 0 := by simp only [Stab.ms, Nat.cast_zero, div_zero]
    rw [hz, sq, zero_mul]
    exact mul_nonneg (div_nonneg hDq htpow) (by positivity)
  have hCa : C a ≤ D := Finset.single_le_sum (f := C) (fun b _ => hC b) (Finset.mem_range.2 ha)
  have hma : m a ≤ q := Finset.single_le_sum (f := m) (fun _ _ => Nat.zero_le _) (Finset.mem_range.2 ha)
  -- Raise the row moment order first, then convert it to column moments at positive width.
  calc
    _ ≤ C a / t ^ e * Outer.momA (m a) G := hstage a t ht n hn G
    _ ≤ D / t ^ e * Outer.momA q G :=
      mul_le_mul (div_le_div_of_nonneg_right hCa htpow) (Outer.momA_mono hma G)
        (Outer.momA_nonneg _ G) (div_nonneg hD htpow)
    _ ≤ D / t ^ e * (2 ^ (q + 1) * (1 + ∑ b, (∑ i, |G i b| ^ (2 * (q + 1))) / n)) :=
      mul_le_mul_of_nonneg_left (Outer.momA_le_cols hn q G) (div_nonneg hD htpow)
    _ = _ := by ring

theorem clippable_atWidth (hs : ∀ n, ‖s n‖ ≤ B) (K : ℕ) :
    ∃ (Λ : ℝ) (p : ℕ), ClipMom.Clippable X Xc K Λ p := by
  obtain ⟨Λ, p, h⟩ := boundedLip_clipped_atWidth P hs K
  exact ⟨Λ, p, h, fun n a => Outer.meas_xO P.scale (kernPL_at P (s n)).meas n a,
    clipping_defect_atWidth P hs K⟩

/-- This diagonal uses a deterministic parameter at each width, so P71 applies directly. -/
theorem tight_rowMoment_atWidth (hs : ∀ n, ‖s n‖ ≤ B) (K q : ℕ) :
    Tight (fun n => matsLaw M n) (fun n W => Outer.momA q (P.rows K (s n) n W)) := by
  obtain ⟨_, _, hclip⟩ := clippable_atWidth P hs K
  have hG : NoRank.MomBdd (fun n W => GenX.gvarsT P.mat P.tr X n K W) :=
    ClipMom.momBdd_of_clippable hclip
  obtain ⟨C, m, hC, hrow⟩ := momDom_rows_atWidth P hs K (le_refl K) q
  -- Row domination holds at every positive width, hence eventually along the width sequence.
  refine Tight.mono ((eventually_ge_atTop (1 : ℕ)).mono ?_) ((Outer.tight_momA hG m).const_mul hC)
  intro n hn W
  let G := Outer.exG P.mat P.tr P.scale P.order (P.kernel (s n)) n K W
  -- Both input maps read the same scalar at every instruction of this width.
  have hexec : GenX.gvarsT P.mat P.tr X n K W = G :=
    StableDeg.gvarsT_congr_X P.mat P.tr X (Outer.xO P.order (P.kernel (s n)) P.scale) n W K
      (fun _ _ _ _ => rfl)
  calc
    Outer.momA q (P.rows K (s n) n W) ≤ C * Outer.momA m G := hrow n hn G
    _ = C * Outer.momA m (GenX.gvarsT P.mat P.tr X n K W) :=
      congrArg (fun H => C * Outer.momA m H) hexec.symm

/-- The probability bound at one deterministic parameter is uniform in that parameter. -/
theorem rowMoment_tight_uniform (K q : ℕ) (hB : 0 ≤ B) (η : ℝ≥0∞) (hη : 0 < η) :
    ∃ t : ℝ, ∀ᶠ n in atTop, ∀ c : Fin d → ℝ, ‖c‖ ≤ B →
      matsLaw M n {W | t < Outer.momA q (P.rows K c n W)} ≤ η := by
  classical
  let tail (n : ℕ) (c : Fin d → ℝ) (t : ℝ) : ℝ≥0∞ :=
    matsLaw M n {W | t < Outer.momA q (P.rows K c n W)}
  have anti (n : ℕ) (c : Fin d → ℝ) : Antitone (tail n c) := by
    intro u v huv
    exact measure_mono fun W hW => lt_of_le_of_lt huv hW
  let bad (n j : ℕ) : Prop := ∃ c : Fin d → ℝ, ‖c‖ ≤ B ∧ η < tail n c j
  -- A witness at the largest bad cutoff up to n also witnesses every smaller bad cutoff.
  have selectPoint (n : ℕ) : ∃ c : Fin d → ℝ, ‖c‖ ≤ B ∧
      ∀ j ≤ n, tail n c j ≤ η → ∀ x : Fin d → ℝ, ‖x‖ ≤ B → tail n x j ≤ η := by
    by_cases h : ∃ j ≤ n, bad n j
    · obtain ⟨j, hj, hbad⟩ := h
      obtain ⟨c, hc, hlarge⟩ := Nat.findGreatest_spec (P := bad n) hj hbad
      refine ⟨c, hc, ?_⟩
      intro k hk hsmall x hx
      apply le_of_not_gt
      intro hxlarge
      have hkg : k ≤ Nat.findGreatest (bad n) n :=
        Nat.le_findGreatest (P := bad n) hk ⟨x, hx, hxlarge⟩
      exact (not_lt_of_ge hsmall) (hlarge.trans_le (anti n c (Nat.cast_le.mpr hkg)))
    · refine ⟨0, by simpa only [norm_zero] using hB, ?_⟩
      intro k hk _ x hx
      exact le_of_not_gt fun hxlarge => h ⟨k, hk, x, hx, hxlarge⟩
  choose s hs huniform using selectPoint
  obtain ⟨t, ht⟩ := tight_rowMoment_atWidth P hs K q η hη
  -- Round the sequence's tightness cutoff up to an integer that is eventually at most n.
  obtain ⟨k, hk⟩ := exists_nat_ge t
  refine ⟨(k : ℝ), ?_⟩
  filter_upwards [ht, eventually_ge_atTop k] with n hn hkn
  exact huniform n k hkn ((anti n (s n) hk).trans hn)

end TensorEngine.Programs.OuterAS
