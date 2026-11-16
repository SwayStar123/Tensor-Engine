/- The arrays of deterministic execution stability (P68 (7)–(13)): the moments `momV` of a stage-k array, the execution
   error `execErr` (the ℓ² norm of the row distances plus √n times the moment distance), the reference bounds `RefBdd`,
   and one jointly pseudo-Lipschitz nonlinearity read along two executions (`l2_joint_le`). -/
import TensorEngine.Proofs.Programs.General.X.MMom
import TensorEngine.Proofs.Programs.Master
import TensorEngine.Proofs.Programs.Stability.Perturb
import TensorEngine.Proofs.ProgramsAS.ExecL2

open Finset

noncomputable section

namespace TensorEngine.ProgramsAS

open Programs (Idx blk norm_comp_castLE_le)
open Programs.Stab (OpNormLe gvars_restrict)
open Programs.GenX (gvarsT xM xin momF momF_snoc momF_restrict momF_eq xin_xM)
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

end Program

end TensorEngine.ProgramsAS
