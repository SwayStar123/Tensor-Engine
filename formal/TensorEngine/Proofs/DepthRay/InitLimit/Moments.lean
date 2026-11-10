import TensorEngine.Proofs.DepthRay.Basic
import TensorEngine.Proofs.DepthRay.StreamScale
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.Programs.Stability.Basic
import TensorEngine.Proofs.Programs.Stability.Tail
import TensorEngine.Proofs.DepthRay.InitLimit.Euler
import TensorEngine.Proofs.DepthRay.InitLimit.Row
import TensorEngine.Proofs.DepthRay.InitLimit.Core

/-! The side-branch hypotheses `Side` and the martingale moment bounds, Kolmogorov tail `Nsum_tail`. -/

set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

open scoped ENNReal

noncomputable section

namespace TensorEngine.DepthRay

open Programs (Idx stdG matsLaw)
open Programs.Stab (ms_nonneg)

section Core

variable {L n : ℕ}

local notation "ms" => Programs.Stab.ms

variable {c : ℝ} {u : Fin n → ℝ} {y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ}

/-- Hypotheses on the side branch (generic init-limit theorem). -/
structure Side {L n : ℕ} (Y Cv : ℝ) (F : ℝ → ℝ)
    (y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ) : Prop where
  reg : KReg y
  fm : Measurable F
  f0 : ∀ M, 0 ≤ F M
  fY : ∀ M, F M ≤ Y
  hint : ∀ k (hk : k < L) Ws x, Integrable
    (fun Z => ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x) ^ 2) (stdG (Fin n × Fin n))
  hmean : ∀ k (hk : k < L) Ws x,
    ∫ Z, ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x) ∂(stdG (Fin n × Fin n)) = F (ms x)
  hvar : ∀ k (hk : k < L) Ws x,
    ∫ Z, (ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x) - F (ms x)) ^ 2 ∂(stdG (Fin n × Fin n)) ≤ Cv / n
  hsq : ∀ k (hk : k < L) Ws x,
    ∫ Z, ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x) ^ 2 ∂(stdG (Fin n × Fin n)) ≤ Y ^ 2

section Moments

variable {Y Cv : ℝ} {F : ℝ → ℝ} (hs : Side Y Cv F y) (hn : 0 < n)

local notation "νI" => stdG (Idx (2 * L) n)
local notation "γn" => stdG (Fin n × Fin n)

include hs in
lemma Phi_meas (k : ℕ) : Measurable fun Ws : Idx (2 * L) n → ℝ => Phi c u y Ws k := by
  unfold Phi Programs.Stab.ms
  exact (Finset.measurable_sum _ fun j _ => (hs.reg.yk_meas (hs.reg.gs_meas k) j).pow_const 2).div_const _

include hs in
lemma Mk_meas (k : ℕ) : Measurable fun Ws : Idx (2 * L) n → ℝ => Mk c u y Ws k := by
  unfold Mk Programs.Stab.ms
  exact (Finset.measurable_sum _ fun j _ => ((measurable_pi_apply j).comp (hs.reg.gs_meas k)).pow_const 2).div_const _

include hs in
lemma Msb_meas {k : ℕ} : Measurable fun Ws : Idx (2 * L) n → ℝ => Msb c u y Ws k := by
  unfold Msb Programs.Stab.ms
  exact (Finset.measurable_sum _ fun j _ => (hs.reg.bvec_meas (hs.reg.gs_meas k) j).pow_const 2).div_const _

include hs in
lemma Aterm_meas {k : ℕ} : Measurable fun Ws : Idx (2 * L) n → ℝ => Aterm c u y Ws k := by
  unfold Aterm
  exact (measurable_const.mul hs.reg.xcross_meas).add (measurable_const.mul ((Msb_meas hs).sub (Phi_meas hs k)))

include hs in
lemma Bterm_meas (k : ℕ) : Measurable fun Ws : Idx (2 * L) n → ℝ => Bterm F c u y Ws k :=
  (Phi_meas hs k).sub (hs.fm.comp (Mk_meas hs k))

include hs in
/-- Z ↦ ms(y_k) with the side block resampled is measurable. -/
lemma msy_meas (k : ℕ) (hk : k < L) (Ws : Idx (2 * L) n → ℝ) (x : Fin n → ℝ) :
    Measurable fun Z : Fin n × Fin n → ℝ => ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x) := by
  unfold Programs.Stab.ms
  refine (Finset.measurable_sum _ fun j _ => ?_).div_const _
  exact ((measurable_pi_apply j).comp ((hs.reg.meas k).comp
    (((measurable_setBlk _).comp (measurable_const.prodMk measurable_id)).prodMk measurable_const))).pow_const 2

include hs in
lemma msy_integrable (k : ℕ) (hk : k < L) (Ws : Idx (2 * L) n → ℝ) (x : Fin n → ℝ) :
    Integrable (fun Z => ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x)) γn := by
  refine ((integrable_const (1 : ℝ)).fun_add (hs.hint k hk Ws x)).mono' (msy_meas hs k hk Ws x).aestronglyMeasurable
    (Filter.Eventually.of_forall fun Z => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (ms_nonneg _)]
  nlinarith [sq_nonneg (ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x) - 1)]

variable (hY : 0 ≤ Y)

include hs hY in
lemma Phi_moment {k : ℕ} (hk : k < L) :
    Integrable (fun Ws => Phi c u y Ws k) νI ∧ ∫ Ws, Phi c u y Ws k ∂νI ≤ Y := by
  have := moment_le (⟨L + k, by omega⟩ : Fin (2 * L)) (f := fun Ws => Phi c u y Ws k) (g := fun _ => Y)
    (Phi_meas hs k) (fun Ws => ms_nonneg _) (fun _ => hY) (integrable_const _)
    (fun Ws => by
      simp only [Phi_setBlk_side hs.reg hk]
      exact msy_integrable hs k hk Ws _)
    (fun Ws => by
      simp only [Phi_setBlk_side hs.reg hk]
      rw [hs.hmean k hk Ws]
      exact hs.fY _)
  simpa using this

include hs in
lemma Phi_sq_moment {k : ℕ} (hk : k < L) :
    Integrable (fun Ws => Phi c u y Ws k ^ 2) νI ∧ ∫ Ws, Phi c u y Ws k ^ 2 ∂νI ≤ Y ^ 2 := by
  have := moment_le (⟨L + k, by omega⟩ : Fin (2 * L)) (f := fun Ws => Phi c u y Ws k ^ 2) (g := fun _ => Y ^ 2)
    ((Phi_meas hs k).pow_const 2) (fun Ws => sq_nonneg _) (fun _ => sq_nonneg _) (integrable_const _)
    (fun Ws => by
      simp only [Phi_setBlk_side hs.reg hk]
      exact hs.hint k hk Ws _)
    (fun Ws => by
      simp only [Phi_setBlk_side hs.reg hk]
      exact hs.hsq k hk Ws _)
  simpa using this

omit hY in
lemma abs_xcross_le (Ws : Idx (2 * L) n → ℝ) (k : ℕ) :
    |xcross c u y Ws k| ≤ (Mk c u y Ws k + Msb c u y Ws k) / 2 := by
  unfold xcross Mk Msb Programs.Stab.ms
  have h : |∑ i, gstream c u y Ws k i * bvec c u y Ws k i|
      ≤ ((∑ i, gstream c u y Ws k i ^ 2) + ∑ i, bvec c u y Ws k i ^ 2) / 2 := by
    rw [← Finset.sum_add_distrib, Finset.sum_div]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => ?_)
    rw [abs_mul]
    nlinarith [sq_abs (gstream c u y Ws k i), sq_abs (bvec c u y Ws k i),
      sq_nonneg (|gstream c u y Ws k i| - |bvec c u y Ws k i|)]
  rw [abs_div, Nat.abs_cast, ← add_div, div_div, mul_comm, ← div_div]
  exact div_le_div_of_nonneg_right h (Nat.cast_nonneg n)

include hs hY in
/-- E ms(x_k) ≤ ms(u) + k c² Y: the stream keeps its mean square up to the drift of the branches. -/
lemma Mk_moment (hn : 0 < n) : ∀ k ≤ L, Integrable (fun Ws => Mk c u y Ws k) νI
    ∧ ∫ Ws, Mk c u y Ws k ∂νI ≤ ms u + k * (c ^ 2 * Y) := by
  intro k
  induction k with
  | zero => intro _; simp [Mk, gstream]
  | succ k ih =>
    intro hk
    have hk' : k < L := by omega
    obtain ⟨hI, hE⟩ := ih hk'.le
    obtain ⟨hPI, hPE⟩ := Phi_moment hs hY (c := c) (u := u) hk'
    have hB := moment_le (⟨k, by omega⟩ : Fin (2 * L)) (f := fun Ws => Msb c u y Ws k)
      (g := fun Ws => Phi c u y Ws k) (Msb_meas hs) (fun Ws => ms_nonneg _) (fun Ws => ms_nonneg _) hPI
      (fun Ws => by
        simp only [Msb_setBlk_blk hs.reg hk']
        exact integrable_rowM _)
      (fun Ws => by
        simp only [Msb_setBlk_blk hs.reg hk']
        rw [integral_rowM hn]
        rfl)
    have hXI : Integrable (fun Ws => xcross c u y Ws k) νI :=
      ((hI.fun_add hB.1).div_const 2).mono' hs.reg.xcross_meas.aestronglyMeasurable
        (Filter.Eventually.of_forall fun Ws => by
          rw [Real.norm_eq_abs]
          exact abs_xcross_le Ws k)
    have hX0 : ∫ Ws, xcross c u y Ws k ∂νI = 0 := by
      have := cond_orth (⟨k, by omega⟩ : Fin (2 * L)) (h := fun Ws => xcross c u y Ws k) (G := fun _ => 1)
        (by simpa using hXI) (fun _ _ => rfl) (fun Ws => by
          simp only [xcross_setBlk_blk hs.reg hk']
          exact integral_rowX _ _)
      simpa using this
    have e : ∀ Ws, Mk c u y Ws (k + 1) = Mk c u y Ws k + 2 * c * xcross c u y Ws k + c ^ 2 * Msb c u y Ws k := by
      intro Ws
      simp only [Mk, Msb, ms_succ]
    simp only [e]
    refine ⟨(hI.fun_add (hXI.const_mul _)).fun_add (hB.1.const_mul _), ?_⟩
    rw [integral_add (hI.fun_add (hXI.const_mul _)) (hB.1.const_mul _), integral_add hI (hXI.const_mul _),
      integral_const_mul, integral_const_mul, hX0]
    have := hB.2
    push_cast
    nlinarith [sq_nonneg c, mul_le_mul_of_nonneg_left (hB.2.trans hPE) (sq_nonneg c)]

include hs hY in
lemma MkPhi_moment (hn : 0 < n) {k : ℕ} (hk : k < L) :
    Integrable (fun Ws => Mk c u y Ws k * Phi c u y Ws k) νI
      ∧ ∫ Ws, Mk c u y Ws k * Phi c u y Ws k ∂νI ≤ Y * ∫ Ws, Mk c u y Ws k ∂νI := by
  have hM := Mk_moment hs hY hn (c := c) (u := u) k hk.le
  have := moment_le (⟨L + k, by omega⟩ : Fin (2 * L)) (f := fun Ws => Mk c u y Ws k * Phi c u y Ws k)
    (g := fun Ws => Y * Mk c u y Ws k) ((Mk_meas hs k).mul (Phi_meas hs k))
    (fun Ws => mul_nonneg (ms_nonneg _) (ms_nonneg _)) (fun Ws => mul_nonneg hY (ms_nonneg _))
    (hM.1.const_mul _)
    (fun Ws => by
      simp only [Phi_setBlk_side hs.reg hk, Mk_setBlk_side hs.reg hk]
      exact (msy_integrable hs k hk Ws _).const_mul _)
    (fun Ws => by
      simp only [Phi_setBlk_side hs.reg hk, Mk_setBlk_side hs.reg hk]
      rw [integral_const_mul, hs.hmean k hk Ws]
      have := hs.fY (ms (gstream c u y Ws k))
      have := ms_nonneg (gstream c u y Ws k)
      unfold Mk
      nlinarith)
  simpa [integral_const_mul] using this

include hs hY in
lemma Aterm_moment (hn : 0 < n) {k : ℕ} (hk : k < L) :
    Integrable (fun Ws => Aterm c u y Ws k ^ 2) νI ∧ ∫ Ws, Aterm c u y Ws k ^ 2 ∂νI
      ≤ (4 * c ^ 2 * Y * (ms u + k * (c ^ 2 * Y)) + 2 * c ^ 4 * Y ^ 2) / n := by
  obtain ⟨hMI, hME⟩ := Mk_moment hs hY hn (c := c) (u := u) k hk.le
  obtain ⟨hPI, hPE⟩ := MkPhi_moment hs hY hn (c := c) (u := u) hk
  obtain ⟨hQI, hQE⟩ := Phi_sq_moment hs (c := c) (u := u) hk
  have hg : Integrable (fun Ws => (4 * c ^ 2 * (Mk c u y Ws k * Phi c u y Ws k)
      + 2 * c ^ 4 * Phi c u y Ws k ^ 2) / n) νI :=
    ((hPI.const_mul _).fun_add (hQI.const_mul _)).div_const _
  have := moment_le (⟨k, by omega⟩ : Fin (2 * L)) (f := fun Ws => Aterm c u y Ws k ^ 2)
    (g := fun Ws => (4 * c ^ 2 * (Mk c u y Ws k * Phi c u y Ws k) + 2 * c ^ 4 * Phi c u y Ws k ^ 2) / n)
    ((Aterm_meas hs).pow_const 2) (fun Ws => sq_nonneg _)
    (fun Ws => by
      have := mul_nonneg (ms_nonneg (gstream c u y Ws k)) (ms_nonneg (y k Ws (gstream c u y Ws k)))
      unfold Mk Phi
      positivity)
    hg
    (fun Ws => by
      simp only [Aterm_setBlk hs.reg hk hn]
      exact integrable_rowA_sq _ _ _)
    (fun Ws => by
      simp only [Aterm_setBlk hs.reg hk hn]
      rw [integral_rowA_sq hn]
      refine le_of_eq ?_
      simp only [Mk, Phi]
      ring)
  refine ⟨this.1, this.2.trans ?_⟩
  rw [integral_div, integral_add (hPI.const_mul _) (hQI.const_mul _), integral_const_mul, integral_const_mul]
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  refine div_le_div_of_nonneg_right ?_ hn'.le
  have h1 : 4 * c ^ 2 * ∫ Ws, Mk c u y Ws k * Phi c u y Ws k ∂νI ≤ 4 * c ^ 2 * (Y * (ms u + k * (c ^ 2 * Y))) :=
    mul_le_mul_of_nonneg_left (hPE.trans (mul_le_mul_of_nonneg_left hME hY)) (by positivity)
  nlinarith [mul_le_mul_of_nonneg_left hQE (by positivity : 0 ≤ 2 * c ^ 4)]

variable (hCv : 0 ≤ Cv)

include hs hCv in
lemma Bterm_moment (hn : 0 < n) {k : ℕ} (hk : k < L) :
    Integrable (fun Ws => Bterm F c u y Ws k ^ 2) νI ∧ ∫ Ws, Bterm F c u y Ws k ^ 2 ∂νI ≤ Cv / n := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have := moment_le (⟨L + k, by omega⟩ : Fin (2 * L)) (f := fun Ws => Bterm F c u y Ws k ^ 2) (g := fun _ => Cv / n)
    ((Bterm_meas hs k).pow_const 2) (fun Ws => sq_nonneg _) (fun _ => by positivity) (integrable_const _)
    (fun Ws => by
      have e : ∀ Z, Bterm F c u y (setBlk Ws ⟨L + k, by omega⟩ Z) k ^ 2
          = (ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) (gstream c u y Ws k)) - F (ms (gstream c u y Ws k))) ^ 2 := fun Z => by
        simp only [Bterm, Phi_setBlk_side hs.reg hk, Mk_setBlk_side hs.reg hk]
        rfl
      simp only [e]
      have hm : Measurable fun Z : Fin n × Fin n → ℝ =>
          (ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) (gstream c u y Ws k)) - F (ms (gstream c u y Ws k))) ^ 2 :=
        ((msy_meas hs k hk Ws _).sub measurable_const).pow_const 2
      refine (((hs.hint k hk Ws (gstream c u y Ws k)).const_mul 2).fun_add
        (integrable_const (2 * F (ms (gstream c u y Ws k)) ^ 2))).mono' hm.aestronglyMeasurable
        (Filter.Eventually.of_forall fun Z => ?_)
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      nlinarith [sq_nonneg (ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) (gstream c u y Ws k))
        + F (ms (gstream c u y Ws k)))])
    (fun Ws => by
      have e : ∀ Z, Bterm F c u y (setBlk Ws ⟨L + k, by omega⟩ Z) k ^ 2
          = (ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) (gstream c u y Ws k)) - F (ms (gstream c u y Ws k))) ^ 2 := fun Z => by
        simp only [Bterm, Phi_setBlk_side hs.reg hk, Mk_setBlk_side hs.reg hk]
        rfl
      simp only [e]
      exact hs.hvar k hk Ws _)
  simpa using this


include hs in
lemma Aterm_det {k : ℕ} (hk : k < L) : Det (kn L n (k + 1) (k + 1)) fun Ws => Aterm c u y Ws k := by
  intro Ws Ws' hW
  have hg := gs_det_kn (c := c) (u := u) hs.reg k hk.le Ws Ws' fun p hp =>
    hW p (kn_mono (Nat.le_succ k) (Nat.le_succ k) hp)
  have hb := bvec_det_kn hs.reg hk hW hg
  have hy' : y k Ws (gstream c u y Ws' k) = y k Ws' (gstream c u y Ws' k) :=
    hs.reg.causal k Ws Ws' _ fun p hp => hW p (kn_mono (Nat.le_succ k) le_rfl hp)
  simp only [Aterm, xcross, Msb, Phi, hg, hb, hy']

include hs in
lemma Bterm_det {k : ℕ} (hk : k < L) : Det (kn L n k (k + 1)) fun Ws => Bterm F c u y Ws k := by
  intro Ws Ws' hW
  have hg := gs_det_kn (c := c) (u := u) hs.reg k hk.le Ws Ws' fun p hp =>
    hW p (kn_mono le_rfl (Nat.le_succ k) hp)
  have hy' : y k Ws (gstream c u y Ws' k) = y k Ws' (gstream c u y Ws' k) := hs.reg.causal k Ws Ws' _ hW
  simp only [Bterm, Phi, Mk, hg, hy']

include hs hY in
lemma Aterm_memLp (hn : 0 < n) {k : ℕ} (hk : k < L) : MemLp (fun Ws => Aterm c u y Ws k) 2 νI :=
  (memLp_two_iff_integrable_sq (Aterm_meas hs).aestronglyMeasurable).2 (Aterm_moment hs hY hn hk).1

include hs hCv in
lemma Bterm_memLp (hn : 0 < n) {k : ℕ} (hk : k < L) : MemLp (fun Ws => Bterm F c u y Ws k) 2 νI :=
  (memLp_two_iff_integrable_sq (Bterm_meas hs k).aestronglyMeasurable).2 (Bterm_moment hs hCv hn hk).1

include hs hY in
/-- A_k is orthogonal to every L² function of the blocks < k and the side blocks ≤ L + k. -/
lemma Aterm_orth (hn : 0 < n) {k : ℕ} (hk : k < L) {G : (Idx (2 * L) n → ℝ) → ℝ}
    (hGd : Det (kn L n k (k + 1)) G) (hG : MemLp G 2 νI) :
    ∫ Ws, Aterm c u y Ws k * G Ws ∂νI = 0 := by
  refine cond_orth (⟨k, by omega⟩ : Fin (2 * L)) ((Aterm_memLp hs hY hn hk).integrable_mul hG)
    (fun Ws Z => hGd _ _ (setBlk_agree Z fun p hp h => ?_)) (fun Ws => ?_)
  · simp only [kn, Set.mem_ofPred_eq] at hp
    have : (p.1 : ℕ) = k := by rw [h]
    omega
  · simp only [Aterm_setBlk hs.reg hk hn]
    exact integral_rowA _ _ _

include hs hCv in
/-- B_k is orthogonal to every L² function of the blocks < k and the side blocks < L + k. -/
lemma Bterm_orth (hn : 0 < n) {k : ℕ} (hk : k < L) {G : (Idx (2 * L) n → ℝ) → ℝ}
    (hGd : Det (kn L n k k) G) (hG : MemLp G 2 νI) :
    ∫ Ws, Bterm F c u y Ws k * G Ws ∂νI = 0 := by
  refine cond_orth (⟨L + k, by omega⟩ : Fin (2 * L)) ((Bterm_memLp hs hCv hn hk).integrable_mul hG)
    (fun Ws Z => hGd _ _ (setBlk_agree Z fun p hp h => ?_)) (fun Ws => ?_)
  · simp only [kn, Set.mem_ofPred_eq] at hp
    have : (p.1 : ℕ) = L + k := by rw [h]
    omega
  · have e : ∀ Z, Bterm F c u y (setBlk Ws ⟨L + k, by omega⟩ Z) k
        = ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) (gstream c u y Ws k)) - F (ms (gstream c u y Ws k)) := fun Z => by
      simp only [Bterm, Phi_setBlk_side hs.reg hk, Mk_setBlk_side hs.reg hk]
      rfl
    simp only [e]
    rw [integral_sub (msy_integrable hs k hk Ws _) (integrable_const _), hs.hmean k hk Ws]
    simp


/-- The increment D_k = A_k + c² B_k of ms(x_{k+1}) − ms(x_k) − c² F(ms x_k). -/
def Dterm (F : ℝ → ℝ) (c : ℝ) (u : Fin n → ℝ) (y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ)
    (Ws : Idx (2 * L) n → ℝ) (k : ℕ) : ℝ := Aterm c u y Ws k + c ^ 2 * Bterm F c u y Ws k

/-- N_l = Σ_{k<l} D_k. -/
def Nsum (F : ℝ → ℝ) (c : ℝ) (u : Fin n → ℝ) (y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ)
    (Ws : Idx (2 * L) n → ℝ) (l : ℕ) : ℝ := ∑ k ∈ Finset.range l, Dterm F c u y Ws k

include hs in
lemma Dterm_meas {k : ℕ} : Measurable fun Ws : Idx (2 * L) n → ℝ => Dterm F c u y Ws k :=
  (Aterm_meas hs).add (measurable_const.mul (Bterm_meas hs k))

include hs in
lemma Dterm_det {k : ℕ} (hk : k < L) : Det (kn L n (k + 1) (k + 1)) fun Ws => Dterm F c u y Ws k := fun Ws Ws' hW => by
  simp only [Dterm, Aterm_det hs hk Ws Ws' hW,
    Bterm_det (F := F) hs hk Ws Ws' fun p hp => hW p (kn_mono (Nat.le_succ k) le_rfl hp)]

include hs hY hCv in
lemma Dterm_memLp (hn : 0 < n) {k : ℕ} (hk : k < L) : MemLp (fun Ws => Dterm F c u y Ws k) 2 νI :=
  (Aterm_memLp hs hY hn hk (c := c) (u := u)).add ((Bterm_memLp hs hCv hn hk (c := c) (u := u)).const_mul _)

include hs hY hCv in
lemma Dterm_orth (hn : 0 < n) {k : ℕ} (hk : k < L) {G : (Idx (2 * L) n → ℝ) → ℝ}
    (hGd : Det (kn L n k k) G) (hG : MemLp G 2 νI) : ∫ Ws, Dterm F c u y Ws k * G Ws ∂νI = 0 := by
  have h1 := Aterm_orth hs hY hn hk (c := c) (u := u) (hGd.mono (kn_mono le_rfl (Nat.le_succ k))) hG
  have h2 := Bterm_orth hs hCv hn hk (c := c) (u := u) hGd hG
  have i1 : Integrable (fun Ws => Aterm c u y Ws k * G Ws) νI :=
    (Aterm_memLp hs hY hn hk (c := c) (u := u)).integrable_mul hG
  have i2 : Integrable (fun Ws => c ^ 2 * Bterm F c u y Ws k * G Ws) νI :=
    ((Bterm_memLp hs hCv hn hk (c := c) (u := u)).const_mul (c ^ 2)).integrable_mul hG
  simp only [Dterm, add_mul]
  rw [integral_add i1 i2]
  have : ∫ Ws, c ^ 2 * Bterm F c u y Ws k * G Ws ∂νI = c ^ 2 * ∫ Ws, Bterm F c u y Ws k * G Ws ∂νI := by
    rw [← integral_const_mul]
    exact integral_congr_ae (Filter.Eventually.of_forall fun Ws => by ring)
  rw [h1, this, h2]
  simp

include hs hY hCv in
lemma Dterm_sq (hn : 0 < n) {k : ℕ} (hk : k < L) :
    ∫ Ws, Dterm F c u y Ws k ^ 2 ∂νI ≤
      ((4 * c ^ 2 * Y * (ms u + k * (c ^ 2 * Y)) + 2 * c ^ 4 * Y ^ 2) + c ^ 4 * Cv) / n := by
  obtain ⟨iA, hA⟩ := Aterm_moment hs hY hn (c := c) (u := u) hk
  obtain ⟨iB, hB⟩ := Bterm_moment hs hCv hn (c := c) (u := u) hk
  have hAB := Aterm_orth hs hY hn hk (c := c) (u := u) (G := fun Ws => Bterm F c u y Ws k)
    (Bterm_det hs hk) (Bterm_memLp hs hCv hn hk (c := c) (u := u))
  have iAB : Integrable (fun Ws => Aterm c u y Ws k * Bterm F c u y Ws k) νI :=
    (Aterm_memLp hs hY hn hk (c := c) (u := u)).integrable_mul (Bterm_memLp hs hCv hn hk (c := c) (u := u))
  have e : ∀ Ws, Dterm F c u y Ws k ^ 2 = Aterm c u y Ws k ^ 2 + (2 * c ^ 2) * (Aterm c u y Ws k * Bterm F c u y Ws k)
      + c ^ 4 * Bterm F c u y Ws k ^ 2 := fun Ws => by
    simp only [Dterm]
    ring
  simp only [e]
  rw [integral_add (iA.fun_add (iAB.const_mul _)) (iB.const_mul _), integral_add iA (iAB.const_mul _),
    integral_const_mul, integral_const_mul, hAB]
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have : c ^ 4 * ∫ Ws, Bterm F c u y Ws k ^ 2 ∂νI ≤ c ^ 4 * (Cv / n) :=
    mul_le_mul_of_nonneg_left hB (by positivity)
  have e2 : (4 * c ^ 2 * Y * (ms u + k * (c ^ 2 * Y)) + 2 * c ^ 4 * Y ^ 2 + c ^ 4 * Cv) / n
      = (4 * c ^ 2 * Y * (ms u + k * (c ^ 2 * Y)) + 2 * c ^ 4 * Y ^ 2) / n + c ^ 4 * (Cv / n) := by
    field_simp
  rw [e2]
  linarith


include hs in
lemma Nsum_meas {l : ℕ} : Measurable fun Ws : Idx (2 * L) n → ℝ => Nsum F c u y Ws l :=
  Finset.measurable_sum _ fun _ _ => Dterm_meas hs

include hs in
lemma Nsum_det {l : ℕ} (hl : l ≤ L) : Det (kn L n l l) fun Ws => Nsum F c u y Ws l := fun w w' hw =>
  Finset.sum_congr rfl fun k hk => by
    have hk' := Finset.mem_range.1 hk
    exact Dterm_det hs (lt_of_lt_of_le hk' hl) w w' fun p hp => hw p (kn_mono hk' hk' hp)

include hs hY hCv in
lemma Nsum_memLp (hn : 0 < n) {l : ℕ} (hl : l ≤ L) : MemLp (fun Ws => Nsum F c u y Ws l) 2 νI :=
  memLp_finsetSum (f := fun k (Ws : Idx (2 * L) n → ℝ) => Dterm F c u y Ws k) _ fun _ hk =>
    Dterm_memLp hs hY hCv hn (lt_of_lt_of_le (Finset.mem_range.1 hk) hl)

include hs hY hCv in
/-- The increments of N are orthogonal to every L² function of the coordinates revealed before step l. -/
lemma Nsum_orth (hn : 0 < n) {l : ℕ} (hl : l ≤ L) {G : (Idx (2 * L) n → ℝ) → ℝ}
    (hGd : Det (kn L n l l) G) (hG : MemLp G 2 νI) :
    ∫ Ws, (Nsum F c u y Ws L - Nsum F c u y Ws l) * G Ws ∂νI = 0 :=
  integral_range_diff_orth hl hG (fun _ hk => Dterm_memLp hs hY hCv hn hk (c := c) (u := u)) fun _ hlk hkL =>
    Dterm_orth hs hY hCv hn hkL (hGd.mono (kn_mono hlk hlk)) hG

include hs hY hCv in
/-- E N_l² ≤ l (4c²Y(ms u + L c²Y) + 2c⁴Y² + c⁴Cv)/n. -/
lemma Nsum_sq_le (hn : 0 < n) : ∀ l ≤ L, ∫ Ws, Nsum F c u y Ws l ^ 2 ∂νI
    ≤ l * ((4 * c ^ 2 * Y * (ms u + L * (c ^ 2 * Y)) + 2 * c ^ 4 * Y ^ 2 + c ^ 4 * Cv) / n) := by
  intro l
  induction l with
  | zero => intro _; simp [Nsum]
  | succ l ih =>
    intro hl
    have hl' : l < L := by omega
    have hN := Nsum_memLp hs hY hCv hn hl'.le (c := c) (u := u)
    have hD := Dterm_memLp hs hY hCv hn hl' (c := c) (u := u)
    have e : ∀ Ws : Idx (2 * L) n → ℝ, Nsum F c u y Ws (l + 1) ^ 2 = Nsum F c u y Ws l ^ 2
        + 2 * (Dterm F c u y Ws l * Nsum F c u y Ws l) + Dterm F c u y Ws l ^ 2 := fun Ws => by
      rw [Nsum, Finset.sum_range_succ, ← Nsum]
      ring
    simp_rw [e]
    have i1 : Integrable (fun Ws : Idx (2 * L) n → ℝ => Nsum F c u y Ws l ^ 2) νI := hN.integrable_sq
    have i2 : Integrable (fun Ws : Idx (2 * L) n → ℝ => Dterm F c u y Ws l * Nsum F c u y Ws l) νI :=
      hD.integrable_mul hN
    have i3 : Integrable (fun Ws : Idx (2 * L) n → ℝ => Dterm F c u y Ws l ^ 2) νI := hD.integrable_sq
    rw [integral_add (i1.fun_add (i2.const_mul 2)) i3, integral_add i1 (i2.const_mul 2), integral_const_mul,
      Dterm_orth hs hY hCv hn hl' (Nsum_det hs hl'.le) hN]
    have h1 := Dterm_sq hs hY hCv hn hl' (c := c) (u := u)
    have hl'' : (l : ℝ) ≤ L := by exact_mod_cast hl'.le
    have hn' : (0 : ℝ) < n := by exact_mod_cast hn
    have h2 : ((4 * c ^ 2 * Y * (ms u + l * (c ^ 2 * Y)) + 2 * c ^ 4 * Y ^ 2) + c ^ 4 * Cv) / n
        ≤ (4 * c ^ 2 * Y * (ms u + L * (c ^ 2 * Y)) + 2 * c ^ 4 * Y ^ 2 + c ^ 4 * Cv) / n := by
      refine div_le_div_of_nonneg_right ?_ hn'.le
      have : 0 ≤ c ^ 2 * Y := by positivity
      nlinarith [mul_le_mul_of_nonneg_right hl'' this, mul_nonneg (mul_nonneg (by positivity : (0:ℝ) ≤ 4 * c ^ 2) hY)
        (mul_nonneg (sub_nonneg.2 hl'') this)]
    push_cast
    nlinarith [ih hl'.le]


include hs hY hCv in
/-- Kolmogorov for the martingale of the mean-square deviations: P(∃ l ≤ L, t ≤ |N_l|) ≤ bracket/(n t²). -/
lemma Nsum_tail (hn : 0 < n) {t : ℝ} (ht : 0 < t) :
    νI {Ws | ∃ l ≤ L, t ≤ |Nsum F c u y Ws l|} ≤ ENNReal.ofReal ((4 * c ^ 2 * L * Y * (ms u + c ^ 2 * L * Y)
      + 2 * c ^ 4 * L * Y ^ 2 + c ^ 4 * L * Cv) / (n * t ^ 2)) := by
  have hK := kolmogorov_orth (fun l => kn L n l l) (fun l Ws => Nsum F c u y Ws l) L
    (fun j l hjl _ => kn_mono hjl hjl) (fun l _ => Nsum_meas hs) (fun l hl => Nsum_det hs hl)
    (fun l hl => Nsum_memLp hs hY hCv hn hl) (fun l hl G hGd _ hG => Nsum_orth hs hY hCv hn hl hGd hG) ht
  refine hK.trans (ENNReal.ofReal_le_ofReal ?_)
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  calc _ ≤ (L * ((4 * c ^ 2 * Y * (ms u + L * (c ^ 2 * Y)) + 2 * c ^ 4 * Y ^ 2 + c ^ 4 * Cv) / n)) / t ^ 2 :=
        div_le_div_of_nonneg_right (Nsum_sq_le hs hY hCv hn L le_rfl) (sq_nonneg t)
    _ = _ := by
        field_simp

lemma Nsum_zero : Nsum F c u y Ws 0 = 0 := by simp [Nsum]

lemma Nsum_succ (l : ℕ) : Nsum F c u y Ws (l + 1) - Nsum F c u y Ws l = Dterm F c u y Ws l := by
  simp [Nsum, Finset.sum_range_succ]

end Moments

end Core

end TensorEngine.DepthRay
