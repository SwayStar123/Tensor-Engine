/- Execution stability of a NETSOR⊤+ program with initial scalars (`atS`), jointly in the scalars and the matrices
   (P68 (9)–(18) with the scalars in the coefficient vector, P67 §7.1): around a reference (c, W) whose matrices have
   ‖W_w / √n‖ ≤ 8 and whose scalars, executed rows and moments are bounded by R ≥ 1, every (c', V) with Euclidean
   distance ‖V − W‖ ≤ R ≤ √n and √n ‖c' − c‖ ≤ R executes with error at most C R^D (`execErrS_le`). The constants
   depend only on (σ, φ, ψ) and the horizon, never on c: the scalars sit in the coefficient vector (c, m) of the fixed
   jointly pseudo-Lipschitz maps `joinS φ`, `joinS ψ`. Rows bounded by R bound the moments by C R^D (`momV_le`), so
   every average of a jointly pseudo-Lipschitz h((c, m), row) moves by at most C R^D / √n given the rows alone
   (`avgS_stable`). -/
import TensorEngine.Proofs.Programs.Univ.Layered.Append
import TensorEngine.Proofs.ProgramsAS.ExecStable
import TensorEngine.Proofs.ProgramsAS.ScalarDefs

open Finset

noncomputable section

namespace TensorEngine.ProgramsAS

open Programs (Idx blk norm_comp_castLE_le)
open Programs.Stab (OpNormLe gvars_restrict)
open Programs.GenX (gvarsT xM xin momF)
open Programs.NoRank (stacked jointPL_bound)
open Limits (PseudoLipschitz norm_snoc_le)

variable {M r : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin r → ℝ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- The program at scalars c. -/
abbrev gS (c : Fin r → ℝ) (n k : ℕ) (W : Idx M n → ℝ) : Fin n → Fin k → ℝ :=
  gvarsT mat tr (xM σ (atS φ c) (atS ψ c)) n k W

/-- The coefficient vector (c, m_<k) of a stage-k array of the program at c. -/
def coefS (c : Fin r → ℝ) {n k : ℕ} (G : Fin n → Fin k → ℝ) : Fin (r + k) → ℝ := Fin.append c (momV (atS ψ c) G)

/-- The execution error of (c', G') against (c, G): the ℓ² norm of the row distances plus √n times the distances of
the scalars and of the moments. -/
def execErrS {n k : ℕ} (c c' : Fin r → ℝ) (G G' : Fin n → Fin k → ℝ) : ℝ :=
  l2 (fun i => ‖G' i - G i‖) + √n * (‖c' - c‖ + ‖momV (atS ψ c') G' - momV (atS ψ c) G‖)

/-- The reference bounds at stage k: those of the program at c (`RefBdd`) and ‖c‖ ≤ R. -/
def RefBddS (n k : ℕ) (c : Fin r → ℝ) (W : Idx M n → ℝ) (R : ℝ) : Prop :=
  RefBdd mat tr σ (atS φ c) (atS ψ c) n k W R ∧ ‖c‖ ≤ R

variable {mat tr σ φ ψ}

lemma JointPLS.bound {f : (k : ℕ) → (Fin r → ℝ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (hf : JointPLS f) (k : ℕ) :
    ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (stacked (joinS f k)) L p := hf k

lemma coefS_sub_le (c c' : Fin r → ℝ) {n k : ℕ} (G G' : Fin n → Fin k → ℝ) :
    ‖coefS ψ c' G' - coefS ψ c G‖ ≤ ‖c' - c‖ + ‖momV (atS ψ c') G' - momV (atS ψ c) G‖ := by
  rw [coefS, coefS, Programs.NoRank.append_sub]
  exact Programs.norm_append_le _ _

lemma norm_coefS_le {c : Fin r → ℝ} {n k : ℕ} {G : Fin n → Fin k → ℝ} {R : ℝ} (hc : ‖c‖ ≤ R)
    (hm : ‖momV (atS ψ c) G‖ ≤ R) : ‖coefS ψ c G‖ ≤ R :=
  (Programs.Univ.norm_append_le _ _).trans (max_le hc hm)

lemma momF_atS_self (c : Fin r → ℝ) {n k : ℕ} (G : Fin n → Fin k → ℝ) :
    momF (atS ψ c) G k = (∑ i, joinS ψ k (coefS ψ c G) (G i)) / n := by
  rw [momF_self]
  simp only [coefS, joinS_append]

lemma xin_atS_self (c : Fin r → ℝ) {n k : ℕ} (G : Fin n → Fin k → ℝ) :
    xin (xM σ (atS φ c) (atS ψ c)) G k = fun j => σ k * joinS φ k (coefS ψ c G) (G j) := by
  rw [xin_self]
  simp only [coefS, joinS_append]

lemma RefBddS.mono {n k K : ℕ} (hk : k ≤ K) {c : Fin r → ℝ} {W : Idx M n → ℝ} {R : ℝ}
    (h : RefBddS mat tr σ φ ψ n K c W R) : RefBddS mat tr σ φ ψ n k c W R :=
  ⟨h.1.mono mat tr σ _ _ hk, h.2⟩

lemma avg_abs_le_of {n : ℕ} {v : Fin n → ℝ} {B : ℝ} (hB : 0 ≤ B) (h : ∀ i, |v i| ≤ B) : |(∑ i, v i) / n| ≤ B := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simpa using hB
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  rw [abs_div, abs_of_pos hn', div_le_iff₀ hn']
  calc |∑ i, v i| ≤ ∑ i, |v i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i : Fin n, B := sum_le_sum fun i _ => h i
    _ = B * n := by simp [mul_comm]

section Program

variable {n : ℕ}

local notation "GS" => gS mat tr σ φ ψ

/-- **One instruction** (P68 (18) with scalars): E_(k+1) ≤ E_k + 9 |σ_k| ‖Δφ_k‖ + R |x_k|_∞ + ‖Δψ_k‖. -/
lemma execErrS_succ_le {k : ℕ} {c c' : Fin r → ℝ} {W V : Idx M n → ℝ} {R S Lφ Lψ : ℝ} {pφ pψ : ℕ}
    (hφk : PseudoLipschitz (stacked (joinS φ k)) Lφ pφ) (hψk : PseudoLipschitz (stacked (joinS ψ k)) Lψ pψ)
    (hRn : R ≤ √n) (hd : √(∑ e, (V e - W e) ^ 2) ≤ R) (hW : RefBddS mat tr σ φ ψ n (k + 1) c W R)
    (hS : 1 + 4 * R + 2 * execErrS ψ c c' (GS c n k W) (GS c' n k V) ≤ S) :
    execErrS ψ c c' (GS c n (k + 1) W) (GS c' n (k + 1) V) ≤ execErrS ψ c c' (GS c n k W) (GS c' n k V)
      + 9 * (|σ k| * (|Lφ| * S ^ pφ * execErrS ψ c c' (GS c n k W) (GS c' n k V)))
      + R * (|σ k| * ((|stacked (joinS φ k) 0| + |Lφ|) * (1 + 2 * R) ^ (pφ + 1)))
      + |Lψ| * S ^ pψ * execErrS ψ c c' (GS c n k W) (GS c' n k V) := by
  obtain ⟨⟨hop, hrow, hmom⟩, hc⟩ := hW.mono (Nat.le_succ k)
  set g := GS c n k W
  set g' := GS c' n k V
  set E := execErrS ψ c c' g g'
  set x := xin (xM σ (atS φ c) (atS ψ c)) g k
  set x' := xin (xM σ (atS φ c') (atS ψ c')) g' k
  set κ := coefS ψ c g
  set κ' := coefS ψ c' g'
  have hR0 : 0 ≤ R := (Real.sqrt_nonneg _).trans hd
  have hκ : ‖κ‖ ≤ R := norm_coefS_le hc hmom
  have hκE : l2 (fun i => ‖g' i - g i‖) + √n * ‖κ' - κ‖ ≤ E :=
    add_le_add le_rfl (mul_le_mul_of_nonneg_left (coefS_sub_le c c' g g') (Real.sqrt_nonneg _))
  have hS' : 1 + 4 * R + 2 * (l2 (fun i => ‖g' i - g i‖) + √n * ‖κ' - κ‖) ≤ S := by linarith
  have hE0 : 0 ≤ l2 (fun i => ‖g' i - g i‖) + √n * ‖κ' - κ‖ := add_nonneg (l2_nonneg _) (by positivity)
  have hSp : ∀ q, 0 ≤ S ^ q := fun q => pow_nonneg (by linarith) q
  -- the nonlinearity differences
  have hφd : l2 (fun i => joinS φ k κ' (g' i) - joinS φ k κ (g i)) ≤ |Lφ| * S ^ pφ * E :=
    (l2_joint_le (abs_nonneg _) (jointPL_bound hφk) hκ hrow hS').trans
      (mul_le_mul_of_nonneg_left hκE (mul_nonneg (abs_nonneg _) (hSp _)))
  have hψd : l2 (fun i => joinS ψ k κ' (g' i) - joinS ψ k κ (g i)) ≤ |Lψ| * S ^ pψ * E :=
    (l2_joint_le (abs_nonneg _) (jointPL_bound hψk) hκ hrow hS').trans
      (mul_le_mul_of_nonneg_left hκE (mul_nonneg (abs_nonneg _) (hSp _)))
  have hx : l2 (x' - x) ≤ |σ k| * (|Lφ| * S ^ pφ * E) := by
    have e : x' - x = fun i => σ k * (joinS φ k κ' (g' i) - joinS φ k κ (g i)) := by
      funext i
      simp only [x, x', xin_atS_self, Pi.sub_apply, κ, κ']
      ring
    rw [e, l2_const_mul]
    exact mul_le_mul_of_nonneg_left hφd (abs_nonneg _)
  -- the reference input is bounded
  have hxb : l2 x ≤ √n * (|σ k| * ((|stacked (joinS φ k) 0| + |Lφ|) * (1 + 2 * R) ^ (pφ + 1))) := by
    refine l2_le_of_abs_le fun i => ?_
    have hg := hφk.growth (Fin.append κ (g i))
    have hn := Programs.norm_append_le κ (g i)
    simp only [stacked, Fin.append_left, Fin.append_right] at hg
    simp only [x, xin_atS_self, abs_mul]
    refine mul_le_mul_of_nonneg_left (hg.trans ?_) (abs_nonneg _)
    gcongr
    linarith [hrow i]
  -- the new G-var
  have hgd : l2 (fun i => opB (tr k) (blk V (mat k)) x' i - opB (tr k) (blk W (mat k)) x i)
      ≤ 9 * l2 (x' - x) + R / √n * l2 x :=
    l2_opB_sub_le (tr k) (mat k) (hop (mat k)) hd hRn x x'
  have hRx : R / √n * l2 x ≤ R * (|σ k| * ((|stacked (joinS φ k) 0| + |Lφ|) * (1 + 2 * R) ^ (pφ + 1))) := by
    refine (mul_le_mul_of_nonneg_left hxb (by positivity)).trans (le_of_eq ?_)
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp at hRn
      simp [le_antisymm hRn hR0]
    · have : √(n : ℝ) ≠ 0 := (Real.sqrt_pos.2 (by exact_mod_cast hn)).ne'
      field_simp
  -- the new moment
  have hmd : √n * |momF (atS ψ c') g' k - momF (atS ψ c) g k| ≤ |Lψ| * S ^ pψ * E := by
    rw [momF_atS_self, momF_atS_self, ← sub_div, ← sum_sub_distrib]
    exact (sqrt_mul_abs_avg_le _).trans hψd
  -- assemble
  have hrows : l2 (fun i => ‖GS c' n (k + 1) V i - GS c n (k + 1) W i‖)
      ≤ l2 (fun i => ‖g' i - g i‖)
        + l2 (fun i => opB (tr k) (blk V (mat k)) x' i - opB (tr k) (blk W (mat k)) x i) := by
    rw [← l2_abs (fun i => opB (tr k) (blk V (mat k)) x' i - opB (tr k) (blk W (mat k)) x i)]
    refine (l2_mono fun i => ?_).trans (l2_add_le _ _)
    rw [abs_of_nonneg (norm_nonneg _)]
    exact norm_snoc_sub_le _ _ _ _
  have hmoms : ‖momV (atS ψ c') (GS c' n (k + 1) V) - momV (atS ψ c) (GS c n (k + 1) W)‖
      ≤ ‖momV (atS ψ c') g' - momV (atS ψ c) g‖ + |momF (atS ψ c') g' k - momF (atS ψ c) g k| := by
    rw [show GS c' n (k + 1) V = fun i => Fin.snoc (α := fun _ => ℝ) (g' i)
        (opB (tr k) (blk V (mat k)) x' i) from rfl, show GS c n (k + 1) W = fun i => Fin.snoc (α := fun _ => ℝ) (g i)
        (opB (tr k) (blk W (mat k)) x i) from rfl, momV_snoc, momV_snoc]
    exact norm_snoc_sub_le _ _ _ _
  have hE : E = l2 (fun i => ‖g' i - g i‖) + √n * (‖c' - c‖ + ‖momV (atS ψ c') g' - momV (atS ψ c) g‖) := rfl
  unfold execErrS
  nlinarith [Real.sqrt_nonneg (n : ℝ), mul_le_mul_of_nonneg_left hmoms (Real.sqrt_nonneg (n : ℝ))]

/-- **Execution stability in (scalars, matrices)**: E_k ≤ C R^D for every reference (c, W) with the bounds `RefBddS`
at R ≥ 1 and every (c', V) with √n ‖c' − c‖ ≤ R and Euclidean distance ‖V − W‖ ≤ R ≤ √n; C and D depend only on
the program, not on the scalars. -/
theorem execErrS_le (hφ : JointPLS φ) (hψ : JointPLS ψ) (k : ℕ) :
    ∃ (C : ℝ) (D : ℕ), 1 ≤ C ∧ 1 ≤ D ∧ ∀ (n : ℕ) (R : ℝ) (c c' : Fin r → ℝ) (W V : Idx M n → ℝ), 1 ≤ R →
      R ≤ √n → √(∑ e, (V e - W e) ^ 2) ≤ R → √n * ‖c' - c‖ ≤ R → RefBddS mat tr σ φ ψ n k c W R →
        execErrS ψ c c' (GS c n k W) (GS c' n k V) ≤ C * R ^ D := by
  induction k with
  | zero =>
      refine ⟨1, 1, le_rfl, le_rfl, fun n R c c' W V hR _ _ hc _ => ?_⟩
      have hz : ∀ x : Fin 0 → ℝ, ‖x‖ = 0 := fun x => by rw [Subsingleton.elim x 0, norm_zero]
      simp only [execErrS, hz, mul_zero, add_zero, l2, sq, sum_const_zero, Real.sqrt_zero, zero_add]
      linarith
  | succ k ih =>
      obtain ⟨C, D, hC, hD, hb⟩ := ih
      obtain ⟨Lφ, pφ, hφk⟩ := hφ k
      obtain ⟨Lψ, pψ, hψk⟩ := hψ k
      set Q := pφ + pψ + 2
      set c0 := |stacked (joinS φ k) 0| + |Lφ|
      set cc := 1 + 9 * (|σ k| * |Lφ|) * 7 ^ pφ + |σ k| * c0 * 3 ^ (pφ + 1) + |Lψ| * 7 ^ pψ
      have hc : 1 ≤ cc := by
        have : 0 ≤ c0 := by positivity
        have : 0 ≤ 9 * (|σ k| * |Lφ|) * 7 ^ pφ := by positivity
        have : 0 ≤ |σ k| * c0 * 3 ^ (pφ + 1) := by positivity
        have : 0 ≤ |Lψ| * 7 ^ pψ := by positivity
        linarith
      refine ⟨cc * C ^ Q, D * Q, one_le_mul_of_one_le_of_one_le hc (one_le_pow₀ hC),
        Nat.one_le_iff_ne_zero.2 (Nat.mul_ne_zero (by omega) (by omega)),
        fun n R c c' W V hR hRn hd hcc hW => ?_⟩
      have hE := hb n R c c' W V hR hRn hd hcc (hW.mono (Nat.le_succ k))
      set E := execErrS ψ c c' (GS c n k W) (GS c' n k V)
      set A := C * R ^ D
      have hE0 : 0 ≤ E := add_nonneg (l2_nonneg _) (by positivity)
      have hA1 : 1 ≤ A := one_le_mul_of_one_le_of_one_le hC (one_le_pow₀ hR)
      have hRA : R ≤ A := (le_self_pow₀ hR (by omega)).trans (le_mul_of_one_le_left (by positivity) hC)
      have hstep := execErrS_succ_le (S := 7 * A) hφk hψk hRn hd hW (by linarith)
      have hAQ : ∀ e ≤ Q, A ^ e ≤ A ^ Q := fun e he => pow_le_pow_right₀ hA1 he
      have hpE : ∀ q, (7 * A) ^ q * E ≤ 7 ^ q * A ^ (q + 1) := fun q => by
        rw [mul_pow, pow_succ, mul_assoc]
        exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hE (by positivity)) (by positivity)
      have h2 : 9 * (|σ k| * (|Lφ| * (7 * A) ^ pφ * E)) ≤ 9 * (|σ k| * |Lφ|) * 7 ^ pφ * A ^ Q := by
        calc 9 * (|σ k| * (|Lφ| * (7 * A) ^ pφ * E)) = 9 * (|σ k| * |Lφ|) * ((7 * A) ^ pφ * E) := by ring
          _ ≤ 9 * (|σ k| * |Lφ|) * (7 ^ pφ * A ^ Q) := mul_le_mul_of_nonneg_left
              ((hpE pφ).trans (mul_le_mul_of_nonneg_left (hAQ _ (by omega)) (by positivity))) (by positivity)
          _ = _ := by ring
      have h3 : R * (|σ k| * (c0 * (1 + 2 * R) ^ (pφ + 1))) ≤ |σ k| * c0 * 3 ^ (pφ + 1) * A ^ Q := by
        have hR0 : 0 ≤ R := by linarith
        have e1 : (1 + 2 * R) ^ (pφ + 1) ≤ 3 ^ (pφ + 1) * A ^ (pφ + 1) := by
          rw [← mul_pow]
          exact pow_le_pow_left₀ (by positivity) (by linarith) _
        calc R * (|σ k| * (c0 * (1 + 2 * R) ^ (pφ + 1))) = |σ k| * c0 * (R * (1 + 2 * R) ^ (pφ + 1)) := by ring
          _ ≤ |σ k| * c0 * (A * (3 ^ (pφ + 1) * A ^ (pφ + 1))) := mul_le_mul_of_nonneg_left
              (mul_le_mul hRA e1 (by positivity) (by linarith)) (by positivity)
          _ = |σ k| * c0 * 3 ^ (pφ + 1) * A ^ (pφ + 2) := by ring
          _ ≤ _ := mul_le_mul_of_nonneg_left (hAQ _ (by omega)) (by positivity)
      have h4 : |Lψ| * (7 * A) ^ pψ * E ≤ |Lψ| * 7 ^ pψ * A ^ Q := by
        calc |Lψ| * (7 * A) ^ pψ * E = |Lψ| * ((7 * A) ^ pψ * E) := by ring
          _ ≤ |Lψ| * (7 ^ pψ * A ^ Q) := mul_le_mul_of_nonneg_left
              ((hpE pψ).trans (mul_le_mul_of_nonneg_left (hAQ _ (by omega)) (by positivity))) (abs_nonneg _)
          _ = _ := by ring
      have h1 : E ≤ A ^ Q := hE.trans ((pow_one A).symm.le.trans (hAQ 1 (by omega)))
      calc execErrS ψ c c' (GS c n (k + 1) W) (GS c' n (k + 1) V) ≤ cc * A ^ Q := by linarith
        _ = cc * C ^ Q * R ^ (D * Q) := by rw [mul_pow, ← pow_mul, mul_assoc]

/-- **Rows bound the moments**: if the scalars and the executed rows are bounded by R ≥ 1, so are the moments, by
C R^D. -/
theorem momV_le (hψ : JointPLS ψ) (k : ℕ) :
    ∃ (C : ℝ) (D : ℕ), 1 ≤ C ∧ 1 ≤ D ∧ ∀ (n : ℕ) (R : ℝ) (c : Fin r → ℝ) (W : Idx M n → ℝ), 1 ≤ R → ‖c‖ ≤ R →
      (∀ i, ‖GS c n k W i‖ ≤ R) → ‖momV (atS ψ c) (GS c n k W)‖ ≤ C * R ^ D := by
  induction k with
  | zero =>
      refine ⟨1, 1, le_rfl, le_rfl, fun n R c W hR _ _ => ?_⟩
      rw [Subsingleton.elim (momV (atS ψ c) (GS c n 0 W)) 0, norm_zero]
      positivity
  | succ k ih =>
      obtain ⟨C, D, hC, hD, hb⟩ := ih
      obtain ⟨L, p, hψk⟩ := hψ k
      set c0 := |stacked (joinS ψ k) 0| + |L|
      refine ⟨(1 + c0) * (3 * C) ^ (p + 1), D * (p + 1),
        one_le_mul_of_one_le_of_one_le (by linarith [show 0 ≤ c0 by positivity])
          (one_le_pow₀ (by linarith)), Nat.one_le_iff_ne_zero.2 (Nat.mul_ne_zero (by omega) (by omega)),
        fun n R c W hR hc hrow => ?_⟩
      set g := GS c n k W
      have hrow' : ∀ i, ‖g i‖ ≤ R := fun i => by
        rw [show g = fun i (b : Fin k) => GS c n (k + 1) W i (Fin.castLE (Nat.le_succ k) b) from
          (gvars_restrict mat tr _ W (Nat.le_succ k)).symm]
        exact (norm_comp_castLE_le _ _).trans (hrow i)
      have hm := hb n R c W hR hc hrow'
      set A := C * R ^ D
      have hA1 : 1 ≤ A := one_le_mul_of_one_le_of_one_le hC (one_le_pow₀ hR)
      have hRA : R ≤ A := (le_self_pow₀ hR (by omega)).trans (le_mul_of_one_le_left (by positivity) hC)
      have hκ : ‖coefS ψ c g‖ ≤ A := norm_coefS_le (hc.trans hRA) hm
      have hnew : |momF (atS ψ c) g k| ≤ c0 * (3 * A) ^ (p + 1) := by
        rw [momF_atS_self]
        refine avg_abs_le_of (by positivity) fun i => ?_
        have hg := hψk.growth (Fin.append (coefS ψ c g) (g i))
        have hn := Programs.norm_append_le (coefS ψ c g) (g i)
        simp only [Fin.append_left, Fin.append_right] at hg
        refine hg.trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ _) (by positivity))
        linarith [hrow' i]
      have e : momV (atS ψ c) (GS c n (k + 1) W) = Fin.snoc (α := fun _ => ℝ) (momV (atS ψ c) g) (momF (atS ψ c) g k) :=
        momV_snoc _ g _
      rw [e]
      refine (norm_snoc_le _ _).trans ?_
      have hAp : A ≤ A ^ (p + 1) := le_self_pow₀ hA1 (by omega)
      have h3 : (3 * A) ^ (p + 1) = 3 ^ (p + 1) * A ^ (p + 1) := mul_pow _ _ _
      have h3' : (3 * C) ^ (p + 1) * R ^ (D * (p + 1)) = 3 ^ (p + 1) * A ^ (p + 1) := by
        rw [mul_pow, pow_mul, mul_assoc, ← mul_pow]
      have h31 : (1 : ℝ) ≤ 3 ^ (p + 1) := one_le_pow₀ (by norm_num)
      rw [mul_assoc, h3']
      rw [h3] at hnew
      nlinarith [abs_nonneg (momF (atS ψ c) g k), norm_nonneg (momV (atS ψ c) g),
        show 0 ≤ c0 by positivity, pow_nonneg (show (0 : ℝ) ≤ A by linarith) (p + 1)]

/-- **Stability of an average given the rows** (the interface of the tail and grid bounds): an average of a jointly
pseudo-Lipschitz h((c, m), row) moves by at most C R^D / √n between a reference (c, W) whose matrices have
‖W_w / √n‖ ≤ 8 and whose scalars and rows are bounded by R ≥ 1 (with C R^D ≤ √n) and any (c', V) within R. -/
theorem avgS_stable (hφ : JointPLS φ) (hψ : JointPLS ψ) (k : ℕ) {h : (Fin (r + k) → ℝ) → (Fin k → ℝ) → ℝ}
    {L : ℝ} {p : ℕ} (hh : PseudoLipschitz (stacked h) L p) :
    ∃ (C : ℝ) (D : ℕ), 1 ≤ C ∧ 1 ≤ D ∧ ∀ (n : ℕ) (R : ℝ) (c c' : Fin r → ℝ) (W V : Idx M n → ℝ), 1 ≤ R →
      C * R ^ D ≤ √n → (∀ w, OpNormLe (fun i j => blk W w i j / √n) 8) → ‖c‖ ≤ R → (∀ i, ‖GS c n k W i‖ ≤ R) →
      √(∑ e, (V e - W e) ^ 2) ≤ R → √n * ‖c' - c‖ ≤ R →
        |(∑ i, h (coefS ψ c' (GS c' n k V)) (GS c' n k V i)) / n
          - (∑ i, h (coefS ψ c (GS c n k W)) (GS c n k W i)) / n| ≤ C * R ^ D / √n := by
  obtain ⟨Cm, Dm, hCm, hDm, hm⟩ := momV_le (mat := mat) (tr := tr) (σ := σ) (φ := φ) hψ k
  obtain ⟨Ce, De, hCe, hDe, he⟩ := execErrS_le (mat := mat) (tr := tr) (σ := σ) hφ hψ k
  set e := De * (p + 1)
  have he1 : 1 ≤ e := Nat.one_le_iff_ne_zero.2 (Nat.mul_ne_zero (by omega) (by omega))
  set K0 := (|L| + 1) * 7 ^ p * Ce ^ (p + 1) * Cm ^ e
  have hK0 : 1 ≤ K0 := one_le_mul_of_one_le_of_one_le (one_le_mul_of_one_le_of_one_le
    (one_le_mul_of_one_le_of_one_le (by linarith [abs_nonneg L]) (one_le_pow₀ (by norm_num)))
    (one_le_pow₀ hCe)) (one_le_pow₀ hCm)
  refine ⟨K0, Dm * e, hK0, Nat.one_le_iff_ne_zero.2 (Nat.mul_ne_zero (by omega) (by omega)),
    fun n R c c' W V hR hCn hop hc hrow hd hcc => ?_⟩
  set R' := Cm * R ^ Dm
  have hR' : 1 ≤ R' := one_le_mul_of_one_le_of_one_le hCm (one_le_pow₀ hR)
  have hRR' : R ≤ R' := (le_self_pow₀ hR (by omega)).trans (le_mul_of_one_le_left (by positivity) hCm)
  have hR'e : R' ^ e = Cm ^ e * R ^ (Dm * e) := by rw [mul_pow, ← pow_mul]
  have hR'n : R' ≤ √n := by
    refine le_trans ?_ hCn
    calc R' ≤ R' ^ e := le_self_pow₀ hR' (by omega)
      _ = 1 * Cm ^ e * R ^ (Dm * e) := by rw [hR'e, one_mul]
      _ ≤ K0 * R ^ (Dm * e) := by
          refine mul_le_mul_of_nonneg_right ?_ (by positivity)
          rw [show K0 = (|L| + 1) * 7 ^ p * Ce ^ (p + 1) * Cm ^ e from rfl]
          exact mul_le_mul_of_nonneg_right (one_le_mul_of_one_le_of_one_le (one_le_mul_of_one_le_of_one_le
            (by linarith [abs_nonneg L]) (one_le_pow₀ (by norm_num))) (one_le_pow₀ hCe)) (by positivity)
  have hW : RefBddS mat tr σ φ ψ n k c W R' :=
    ⟨⟨hop, fun i => (hrow i).trans hRR', hm n R c W hR hc hrow⟩, hc.trans hRR'⟩
  have hE := he n R' c c' W V hR' hR'n (hd.trans hRR') (hcc.trans hRR') hW
  set E := execErrS ψ c c' (GS c n k W) (GS c' n k V)
  set A := Ce * R' ^ De
  have hE0 : 0 ≤ E := add_nonneg (l2_nonneg _) (by positivity)
  have hRA : R' ≤ A := (le_self_pow₀ hR' (by omega)).trans (le_mul_of_one_le_left (by positivity) hCe)
  have hκE : l2 (fun i => ‖GS c' n k V i - GS c n k W i‖) + √n * ‖coefS ψ c' (GS c' n k V) - coefS ψ c (GS c n k W)‖
      ≤ E := add_le_add le_rfl (mul_le_mul_of_nonneg_left (coefS_sub_le c c' _ _) (Real.sqrt_nonneg _))
  have hl := l2_joint_le (S := 7 * A) (abs_nonneg L) (jointPL_bound hh)
    (norm_coefS_le (hc.trans hRR') (hm n R c W hR hc hrow)) (fun i => (hrow i).trans hRR')
    (by nlinarith [hE, hκE])
  rw [← sub_div, ← sum_sub_distrib]
  refine abs_avg_le (hl.trans ?_)
  have hA0 : 0 ≤ A := by positivity
  calc |L| * (7 * A) ^ p * (l2 (fun i => ‖GS c' n k V i - GS c n k W i‖)
        + √n * ‖coefS ψ c' (GS c' n k V) - coefS ψ c (GS c n k W)‖)
      ≤ (|L| + 1) * (7 ^ p * A ^ p) * A := by
        rw [mul_pow]
        exact mul_le_mul (mul_le_mul_of_nonneg_right (by linarith) (by positivity)) (hκE.trans hE)
          (add_nonneg (l2_nonneg _) (by positivity)) (by positivity)
    _ = K0 * R ^ (Dm * e) := by
        rw [show (|L| + 1) * (7 ^ p * A ^ p) * A = (|L| + 1) * 7 ^ p * A ^ (p + 1) by ring, mul_pow, ← pow_mul,
          show De * (p + 1) = e from rfl, hR'e]
        ring

end Program

end TensorEngine.ProgramsAS
