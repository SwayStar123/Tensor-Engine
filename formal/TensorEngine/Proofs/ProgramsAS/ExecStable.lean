/- Deterministic execution stability of a NETSOR⊤+ program with jointly pseudo-Lipschitz nonlinearities (P68 (9)–(18)):
   around a reference draw W whose matrices have ‖W_w / √n‖ ≤ 8 and whose executed rows and moments are bounded by
   R ≥ 1, every draw V within Euclidean distance R ≤ √n executes with error `execErr` (the ℓ² norm of the row
   distances plus √n times the moment distance, cumulative over the instructions) at most C R^D, with C, D depending
   only on (σ, φ, ψ) and the horizon k (`execErr_le`); hence every average of a jointly pseudo-Lipschitz function of
   (moments, row) moves by at most C R^D / √n (`avgJ_stable`). No bound on the execution at V is assumed. -/
import TensorEngine.Proofs.Programs.NoRank.JointStab
import TensorEngine.Proofs.Programs.Stability.Perturb
import TensorEngine.Proofs.Limits.Netsor
import TensorEngine.Proofs.ProgramsAS.ExecL2

open Finset

noncomputable section

namespace TensorEngine.ProgramsAS

open Programs (Idx blk norm_comp_castLE_le)
open Programs.Stab (OpNormLe gvars_restrict)
open Programs.GenX (gvarsT xM xin momF JointPL momF_snoc momF_restrict momF_eq xin_xM)
open Programs.NoRank (stacked jointPL_bound)
open Limits (norm_snoc_le)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- The moments m_<k of a stage-k array. -/
def momV {n k : ℕ} (G : Fin n → Fin k → ℝ) : Fin k → ℝ := fun b => momF ψ G b

/-- The execution error of G' against G (P68 (10)): the ℓ² norm of the row distances (sup norm) plus √n times the
distance of the moments m_<k. -/
def execErr {n k : ℕ} (G G' : Fin n → Fin k → ℝ) : ℝ :=
  l2 (fun i => ‖G' i - G i‖) + √n * ‖momV ψ G' - momV ψ G‖

/-- The reference bounds at stage k (P68 (7)–(8)): every matrix has ‖W_w / √n‖ ≤ 8, the executed rows and the
moments m_<k are bounded by R. -/
def RefBdd (n k : ℕ) (W : Idx M n → ℝ) (R : ℝ) : Prop :=
  (∀ w, OpNormLe (fun i j => blk W w i j / √n) 8) ∧ (∀ i, ‖gvarsT mat tr (xM σ φ ψ) n k W i‖ ≤ R) ∧
    ‖momV ψ (gvarsT mat tr (xM σ φ ψ) n k W)‖ ≤ R

section Arrays

variable {n : ℕ}

lemma momV_snoc {k : ℕ} (G : Fin n → Fin k → ℝ) (z : Fin n → ℝ) :
    momV ψ (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) = Fin.snoc (α := fun _ => ℝ) (momV ψ G) (momF ψ G k) := by
  funext b
  refine Fin.lastCases ?_ (fun c => ?_) b
  · simp only [momV, Fin.snoc_last, Fin.val_last]
    exact momF_snoc ψ G z k le_rfl
  · simp only [momV, Fin.snoc_castSucc, Fin.val_castSucc]
    exact momF_snoc ψ G z c c.isLt.le

/-- The last moment of a stage-k array is the average of ψ_k(m_<k; row). -/
lemma momF_self {k : ℕ} (G : Fin n → Fin k → ℝ) : momF ψ G k = (∑ i, ψ k (momV ψ G) (G i)) / n := by
  rw [momF_eq]
  simp only [le_refl, dite_true]
  rfl

lemma xin_self {k : ℕ} (G : Fin n → Fin k → ℝ) : xin (xM σ φ ψ) G k = fun j => σ k * φ k (momV ψ G) (G j) :=
  funext fun j => xin_xM σ φ ψ G le_rfl j

lemma norm_snoc_sub_le {k : ℕ} (u u' : Fin k → ℝ) (a a' : ℝ) :
    ‖(Fin.snoc (α := fun _ => ℝ) u' a' : Fin (k + 1) → ℝ) - Fin.snoc (α := fun _ => ℝ) u a‖ ≤ ‖u' - u‖ + |a' - a| := by
  have e : (Fin.snoc (α := fun _ => ℝ) u' a' : Fin (k + 1) → ℝ) - Fin.snoc (α := fun _ => ℝ) u a
      = Fin.snoc (α := fun _ => ℝ) (u' - u) (a' - a) := by
    funext i
    refine Fin.lastCases ?_ (fun j => ?_) i <;> simp
  rw [e]
  exact norm_snoc_le _ _

/-- One nonlinearity of (moments, row) read along two executions (P68 (12)–(13)). -/
lemma l2_joint_le {a k : ℕ} {h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} {L S R : ℝ} {p : ℕ} (hL : 0 ≤ L)
    (hh : ∀ m m' u u', |h m u - h m' u'| ≤ L * (1 + ‖m‖ + ‖u‖ + ‖m'‖ + ‖u'‖) ^ p * (‖m - m'‖ + ‖u - u'‖))
    {m m' : Fin a → ℝ} {G G' : Fin n → Fin k → ℝ} (hm : ‖m‖ ≤ R) (hG : ∀ i, ‖G i‖ ≤ R)
    (hS : 1 + 4 * R + 2 * (l2 (fun i => ‖G' i - G i‖) + √n * ‖m' - m‖) ≤ S) :
    l2 (fun i => h m' (G' i) - h m (G i)) ≤ L * S ^ p * (l2 (fun i => ‖G' i - G i‖) + √n * ‖m' - m‖) := by
  set E := l2 (fun i => ‖G' i - G i‖) + √n * ‖m' - m‖
  have hE0 : 0 ≤ E := add_nonneg (l2_nonneg _) (by positivity)
  have hR0 : 0 ≤ R := (norm_nonneg m).trans hm
  have hS0 : 0 ≤ S := by linarith
  have hpt : ∀ i, |h m' (G' i) - h m (G i)| ≤ L * S ^ p * (‖m' - m‖ + ‖G' i - G i‖) := fun i => by
    have hn : (1 : ℝ) ≤ √n := Real.one_le_sqrt.2 (by exact_mod_cast i.pos)
    have h1 : ‖m' - m‖ ≤ E := by nlinarith [l2_nonneg (fun i => ‖G' i - G i‖), norm_nonneg (m' - m)]
    have h2 : ‖G' i - G i‖ ≤ E := by
      have := abs_le_l2 (fun i => ‖G' i - G i‖) i
      rw [abs_of_nonneg (norm_nonneg _)] at this
      linarith [mul_nonneg (Real.sqrt_nonneg (n : ℝ)) (norm_nonneg (m' - m))]
    have h3 : ‖m'‖ ≤ ‖m‖ + ‖m' - m‖ := norm_le_insert' m' m |>.trans (by rw [norm_sub_rev])
    have h4 : ‖G' i‖ ≤ ‖G i‖ + ‖G' i - G i‖ := norm_le_insert' (G' i) (G i) |>.trans (by rw [norm_sub_rev])
    have hsum : 1 + ‖m'‖ + ‖G' i‖ + ‖m‖ + ‖G i‖ ≤ S := by linarith [hG i]
    refine (hh m' m (G' i) (G i)).trans ?_
    gcongr
  calc l2 (fun i => h m' (G' i) - h m (G i))
      ≤ l2 (fun i => L * S ^ p * (‖m' - m‖ + ‖G' i - G i‖)) := l2_mono hpt
    _ = L * S ^ p * l2 ((fun _ => ‖m' - m‖) + fun i => ‖G' i - G i‖) := by
        rw [l2_const_mul, abs_of_nonneg (by positivity)]
        rfl
    _ ≤ L * S ^ p * E := by
        refine mul_le_mul_of_nonneg_left ((l2_add_le _ _).trans (le_of_eq ?_)) (by positivity)
        rw [l2_const, abs_of_nonneg (norm_nonneg _)]
        ring

/-- A pseudo-Lipschitz function of the row alone, read as a function of (moments, row). -/
lemma jointBound_of_row {a k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f L p)
    (m m' : Fin a → ℝ) (u u' : Fin k → ℝ) :
    |f u - f u'| ≤ |L| * (1 + ‖m‖ + ‖u‖ + ‖m'‖ + ‖u'‖) ^ p * (‖m - m'‖ + ‖u - u'‖) := by
  have h1 : (1 + ‖u‖ + ‖u'‖) ^ p ≤ (1 + ‖m‖ + ‖u‖ + ‖m'‖ + ‖u'‖) ^ p :=
    pow_le_pow_left₀ (by positivity) (by linarith [norm_nonneg m, norm_nonneg m']) p
  have h2 : ‖u - u'‖ ≤ ‖m - m'‖ + ‖u - u'‖ := le_add_of_nonneg_left (norm_nonneg _)
  exact (hf.abs_const u u').trans
    (mul_le_mul (mul_le_mul_of_nonneg_left h1 (abs_nonneg L)) h2 (norm_nonneg _) (by positivity))

end Arrays

section Program

variable {n : ℕ}

local notation "G" => gvarsT mat tr (xM σ φ ψ)

lemma momF_gvarsT_restrict {k K : ℕ} (hk : k ≤ K) (W : Idx M n → ℝ) (b : ℕ) (hb : b ≤ k) :
    momF ψ (G n k W) b = momF ψ (G n K W) b := by
  rw [← gvars_restrict mat tr _ W hk]
  exact momF_restrict ψ _ hk b hb

lemma RefBdd.mono {k K : ℕ} (hk : k ≤ K) {W : Idx M n → ℝ} {R : ℝ} (h : RefBdd mat tr σ φ ψ n K W R) :
    RefBdd mat tr σ φ ψ n k W R := by
  obtain ⟨hop, hrow, hmom⟩ := h
  refine ⟨hop, fun i => ?_, ?_⟩
  · rw [← gvars_restrict mat tr _ W hk]
    exact (norm_comp_castLE_le hk _).trans (hrow i)
  · have e : momV ψ (G n k W) = fun c : Fin k => momV ψ (G n K W) (Fin.castLE hk c) :=
      funext fun c => momF_gvarsT_restrict mat tr σ φ ψ hk W c c.isLt.le
    rw [e]
    exact (norm_comp_castLE_le hk _).trans hmom

/-- **One instruction of the induction** (P68 (18)): E_(k+1) ≤ E_k + 9 |σ_k| ‖Δφ_k‖ + R |x_k|_∞ + ‖Δψ_k‖, with the
nonlinearity differences bounded by `l2_joint_le` at any S ≥ 1 + 4R + 2E_k. -/
lemma execErr_succ_le {k : ℕ} {W V : Idx M n → ℝ} {R S Lφ Lψ : ℝ} {pφ pψ : ℕ}
    (hφk : Limits.PseudoLipschitz (stacked (φ k)) Lφ pφ) (hψk : Limits.PseudoLipschitz (stacked (ψ k)) Lψ pψ)
    (hRn : R ≤ √n) (hd : √(∑ e, (V e - W e) ^ 2) ≤ R) (hW : RefBdd mat tr σ φ ψ n (k + 1) W R)
    (hS : 1 + 4 * R + 2 * execErr ψ (G n k W) (G n k V) ≤ S) :
    execErr ψ (G n (k + 1) W) (G n (k + 1) V) ≤ execErr ψ (G n k W) (G n k V)
      + 9 * (|σ k| * (|Lφ| * S ^ pφ * execErr ψ (G n k W) (G n k V)))
      + R * (|σ k| * ((|stacked (φ k) 0| + |Lφ|) * (1 + 2 * R) ^ (pφ + 1)))
      + |Lψ| * S ^ pψ * execErr ψ (G n k W) (G n k V) := by
  obtain ⟨hop, hrow, hmom⟩ := hW.mono mat tr σ φ ψ (Nat.le_succ k)
  set g := G n k W
  set g' := G n k V
  set E := execErr ψ g g'
  set x := xin (xM σ φ ψ) g k
  set x' := xin (xM σ φ ψ) g' k
  have hR0 : 0 ≤ R := (Real.sqrt_nonneg _).trans hd
  -- the nonlinearity differences
  have hφd : l2 (fun i => φ k (momV ψ g') (g' i) - φ k (momV ψ g) (g i)) ≤ |Lφ| * S ^ pφ * E :=
    l2_joint_le (abs_nonneg _) (jointPL_bound hφk) hmom hrow hS
  have hψd : l2 (fun i => ψ k (momV ψ g') (g' i) - ψ k (momV ψ g) (g i)) ≤ |Lψ| * S ^ pψ * E :=
    l2_joint_le (abs_nonneg _) (jointPL_bound hψk) hmom hrow hS
  have hx : l2 (x' - x) ≤ |σ k| * (|Lφ| * S ^ pφ * E) := by
    have e : x' - x = fun i => σ k * (φ k (momV ψ g') (g' i) - φ k (momV ψ g) (g i)) := by
      funext i
      simp only [x, x', xin_self, Pi.sub_apply]
      ring
    rw [e, l2_const_mul]
    exact mul_le_mul_of_nonneg_left hφd (abs_nonneg _)
  -- the reference input is bounded
  have hxb : l2 x ≤ √n * (|σ k| * ((|stacked (φ k) 0| + |Lφ|) * (1 + 2 * R) ^ (pφ + 1))) := by
    refine l2_le_of_abs_le fun i => ?_
    have hg := hφk.growth (Fin.append (momV ψ g) (g i))
    have hn := Programs.norm_append_le (momV ψ g) (g i)
    simp only [stacked, Fin.append_left, Fin.append_right] at hg
    simp only [x, xin_self, abs_mul]
    refine mul_le_mul_of_nonneg_left (hg.trans ?_) (abs_nonneg _)
    gcongr
    linarith [hrow i]
  -- the new G-var
  have hgd : l2 (fun i => opB (tr k) (blk V (mat k)) x' i - opB (tr k) (blk W (mat k)) x i)
      ≤ 9 * l2 (x' - x) + R / √n * l2 x :=
    l2_opB_sub_le (tr k) (mat k) (hop (mat k)) hd hRn x x'
  have hRx : R / √n * l2 x ≤ R * (|σ k| * ((|stacked (φ k) 0| + |Lφ|) * (1 + 2 * R) ^ (pφ + 1))) := by
    refine (mul_le_mul_of_nonneg_left hxb (by positivity)).trans (le_of_eq ?_)
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp at hRn
      simp [le_antisymm hRn hR0]
    · have : √(n : ℝ) ≠ 0 := (Real.sqrt_pos.2 (by exact_mod_cast hn)).ne'
      field_simp
  -- the new moment
  have hmd : √n * |momF ψ g' k - momF ψ g k| ≤ |Lψ| * S ^ pψ * E := by
    rw [momF_self, momF_self, ← sub_div, ← sum_sub_distrib]
    exact (sqrt_mul_abs_avg_le _).trans hψd
  -- assemble
  have hrows : l2 (fun i => ‖G n (k + 1) V i - G n (k + 1) W i‖)
      ≤ l2 (fun i => ‖g' i - g i‖)
        + l2 (fun i => opB (tr k) (blk V (mat k)) x' i - opB (tr k) (blk W (mat k)) x i) := by
    rw [← l2_abs (fun i => opB (tr k) (blk V (mat k)) x' i - opB (tr k) (blk W (mat k)) x i)]
    refine (l2_mono fun i => ?_).trans (l2_add_le _ _)
    rw [abs_of_nonneg (norm_nonneg _)]
    exact norm_snoc_sub_le _ _ _ _
  have hmoms : ‖momV ψ (G n (k + 1) V) - momV ψ (G n (k + 1) W)‖
      ≤ ‖momV ψ g' - momV ψ g‖ + |momF ψ g' k - momF ψ g k| := by
    rw [show G n (k + 1) V = fun i => Fin.snoc (α := fun _ => ℝ) (g' i)
        (opB (tr k) (blk V (mat k)) x' i) from rfl, show G n (k + 1) W = fun i => Fin.snoc (α := fun _ => ℝ) (g i)
        (opB (tr k) (blk W (mat k)) x i) from rfl, momV_snoc, momV_snoc]
    exact norm_snoc_sub_le _ _ _ _
  have hE : E = l2 (fun i => ‖g' i - g i‖) + √n * ‖momV ψ g' - momV ψ g‖ := rfl
  unfold execErr
  nlinarith [Real.sqrt_nonneg (n : ℝ), mul_le_mul_of_nonneg_left hmoms (Real.sqrt_nonneg (n : ℝ))]

/-- **Execution stability** (P68 (11)): E_k ≤ C R^D for every reference draw W with the bounds `RefBdd` at R ≥ 1 and
every V within Euclidean distance R ≤ √n; C and D depend only on the program. -/
theorem execErr_le (hφ : JointPL φ) (hψ : JointPL ψ) (k : ℕ) :
    ∃ (C : ℝ) (D : ℕ), 1 ≤ C ∧ 1 ≤ D ∧ ∀ (n : ℕ) (R : ℝ) (W V : Idx M n → ℝ), 1 ≤ R → R ≤ √n →
      √(∑ e, (V e - W e) ^ 2) ≤ R → RefBdd mat tr σ φ ψ n k W R →
        execErr ψ (G n k W) (G n k V) ≤ C * R ^ D := by
  induction k with
  | zero =>
      refine ⟨1, 1, le_rfl, le_rfl, fun n R W V hR _ _ _ => ?_⟩
      have hz : ∀ x : Fin 0 → ℝ, ‖x‖ = 0 := fun x => by rw [Subsingleton.elim x 0, norm_zero]
      simp only [execErr, hz, mul_zero, add_zero, l2, sq, sum_const_zero, Real.sqrt_zero]
      linarith
  | succ k ih =>
      obtain ⟨C, D, hC, hD, hb⟩ := ih
      obtain ⟨Lφ, pφ, hφk⟩ := hφ k
      obtain ⟨Lψ, pψ, hψk⟩ := hψ k
      set Q := pφ + pψ + 2
      set c0 := |stacked (φ k) 0| + |Lφ|
      set c := 1 + 9 * (|σ k| * |Lφ|) * 7 ^ pφ + |σ k| * c0 * 3 ^ (pφ + 1) + |Lψ| * 7 ^ pψ
      have hc : 1 ≤ c := by
        have : 0 ≤ c0 := by positivity
        have : 0 ≤ 9 * (|σ k| * |Lφ|) * 7 ^ pφ := by positivity
        have : 0 ≤ |σ k| * c0 * 3 ^ (pφ + 1) := by positivity
        have : 0 ≤ |Lψ| * 7 ^ pψ := by positivity
        linarith
      refine ⟨c * C ^ Q, D * Q, one_le_mul_of_one_le_of_one_le hc (one_le_pow₀ hC),
        Nat.one_le_iff_ne_zero.2 (Nat.mul_ne_zero (by omega) (by omega)), fun n R W V hR hRn hd hW => ?_⟩
      have hE := hb n R W V hR hRn hd (hW.mono mat tr σ φ ψ (Nat.le_succ k))
      set E := execErr ψ (G n k W) (G n k V)
      set A := C * R ^ D
      have hE0 : 0 ≤ E := add_nonneg (l2_nonneg _) (by positivity)
      have hA1 : 1 ≤ A := one_le_mul_of_one_le_of_one_le hC (one_le_pow₀ hR)
      have hRA : R ≤ A := (le_self_pow₀ hR (by omega)).trans (le_mul_of_one_le_left (by positivity) hC)
      have hstep := execErr_succ_le mat tr σ φ ψ (S := 7 * A) hφk hψk hRn hd hW (by linarith)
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
      calc execErr ψ (G n (k + 1) W) (G n (k + 1) V) ≤ c * A ^ Q := by linarith
        _ = c * C ^ Q * R ^ (D * Q) := by rw [mul_pow, ← pow_mul, mul_assoc]

/-- **Stability of a terminal average** (P68 (9)): an average of a function h(m_<k; row) with the joint
pseudo-Lipschitz bound moves by at most C R^D / √n. -/
theorem avgJ_stable (hφ : JointPL φ) (hψ : JointPL ψ) (k : ℕ) {h : (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hL : 0 ≤ L)
    (hh : ∀ m m' u u', |h m u - h m' u'| ≤ L * (1 + ‖m‖ + ‖u‖ + ‖m'‖ + ‖u'‖) ^ p * (‖m - m'‖ + ‖u - u'‖)) :
    ∃ (C : ℝ) (D : ℕ), 1 ≤ C ∧ 1 ≤ D ∧ ∀ (n : ℕ) (R : ℝ) (W V : Idx M n → ℝ), 1 ≤ R → R ≤ √n →
      √(∑ e, (V e - W e) ^ 2) ≤ R → RefBdd mat tr σ φ ψ n k W R →
        |(∑ i, h (momV ψ (G n k V)) (G n k V i)) / n - (∑ i, h (momV ψ (G n k W)) (G n k W i)) / n|
          ≤ C * R ^ D / √n := by
  obtain ⟨C, D, hC, hD, hb⟩ := execErr_le mat tr σ φ ψ hφ hψ k
  refine ⟨(L + 1) * 7 ^ p * C ^ (p + 1), D * (p + 1),
    one_le_mul_of_one_le_of_one_le (one_le_mul_of_one_le_of_one_le (by linarith) (one_le_pow₀ (by norm_num)))
      (one_le_pow₀ hC), Nat.one_le_iff_ne_zero.2 (Nat.mul_ne_zero (by omega) (by omega)),
    fun n R W V hR hRn hd hW => ?_⟩
  have hE := hb n R W V hR hRn hd hW
  set E := execErr ψ (G n k W) (G n k V)
  set A := C * R ^ D
  have hE0 : 0 ≤ E := add_nonneg (l2_nonneg _) (by positivity)
  have hRA : R ≤ A := (le_self_pow₀ hR (by omega)).trans (le_mul_of_one_le_left (by positivity) hC)
  have hl := l2_joint_le (S := 7 * A) hL hh hW.2.2 hW.2.1 (show 1 + 4 * R + 2 * E ≤ 7 * A by
    nlinarith [one_le_mul_of_one_le_of_one_le hC (one_le_pow₀ (n := D) hR)])
  rw [← sub_div, ← sum_sub_distrib]
  refine abs_avg_le (hl.trans ?_)
  calc L * (7 * A) ^ p * E ≤ (L + 1) * (7 ^ p * A ^ p) * A := by
        rw [mul_pow]
        exact mul_le_mul (mul_le_mul_of_nonneg_right (by linarith) (by positivity)) hE hE0 (by positivity)
    _ = (L + 1) * 7 ^ p * C ^ (p + 1) * R ^ (D * (p + 1)) := by
        rw [show (L + 1) * (7 ^ p * A ^ p) * A = (L + 1) * 7 ^ p * A ^ (p + 1) by ring, mul_pow, ← pow_mul]
        ring

/-- Stability of a pseudo-Lipschitz average of the executed rows. -/
theorem avg_stable (hφ : JointPL φ) (hψ : JointPL ψ) (K : ℕ) {f : (Fin K → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hf : Limits.PseudoLipschitz f L p) :
    ∃ (C : ℝ) (D : ℕ), 1 ≤ C ∧ 1 ≤ D ∧ ∀ (n : ℕ) (R : ℝ) (W V : Idx M n → ℝ), 1 ≤ R → R ≤ √n →
      √(∑ e, (V e - W e) ^ 2) ≤ R → RefBdd mat tr σ φ ψ n K W R →
        |(∑ i, f (G n K V i)) / n - (∑ i, f (G n K W i)) / n| ≤ C * R ^ D / √n :=
  avgJ_stable mat tr σ φ ψ hφ hψ K (h := fun _ u => f u) (abs_nonneg L) (jointBound_of_row hf)

/-- Stability of a moment m_b, b ≤ K. -/
theorem mom_stable (hφ : JointPL φ) (hψ : JointPL ψ) {K b : ℕ} (hb : b ≤ K) :
    ∃ (C : ℝ) (D : ℕ), 1 ≤ C ∧ 1 ≤ D ∧ ∀ (n : ℕ) (R : ℝ) (W V : Idx M n → ℝ), 1 ≤ R → R ≤ √n →
      √(∑ e, (V e - W e) ^ 2) ≤ R → RefBdd mat tr σ φ ψ n K W R →
        |momF ψ (G n K V) b - momF ψ (G n K W) b| ≤ C * R ^ D / √n := by
  obtain ⟨Lψ, pψ, hψb⟩ := hψ b
  obtain ⟨C, D, hC, hD, hs⟩ := avgJ_stable mat tr σ φ ψ hφ hψ b (abs_nonneg Lψ) (jointPL_bound hψb)
  refine ⟨C, D, hC, hD, fun n R W V hR hRn hd hW => ?_⟩
  rw [← momF_gvarsT_restrict mat tr σ φ ψ hb V b le_rfl, ← momF_gvarsT_restrict mat tr σ φ ψ hb W b le_rfl,
    momF_self, momF_self]
  exact hs n R W V hR hRn hd (hW.mono mat tr σ φ ψ hb)

end Program

end TensorEngine.ProgramsAS
