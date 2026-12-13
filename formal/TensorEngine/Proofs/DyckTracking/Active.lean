/- Exact simple-use regression on active rows, including a zero input in either orientation. -/
import TensorEngine.Proofs.BorelFeedback.Envelope
import TensorEngine.Proofs.Programs.Measurable.Design
import TensorEngine.Proofs.VardimReal.Coupling

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback Programs Programs.Measurable

open Matrix GenX

variable {N r k M t : ℕ}

private lemma solve_one {x : ℕ → Row N} (ht : ip (x t) (x t) ≠ 0) :
    IsUnit (gramOn x {t}).det ∧ ∀ b : ℕ → ℝ, solveOn x {t} b t = b t / ip (x t) (x t) := by
  have H : IsUnit (gramOn x {t}).det := by
    rw [Matrix.det_unique]
    exact isUnit_iff_ne_zero.mpr ht
  refine ⟨H,fun b => ?_⟩
  have he := sum_mul_solveMat H b (mem_singleton_self t)
  rw [sum_singleton] at he
  exact (eq_div_iff ht).mpr ((mul_comm _ _).trans he)

lemma one_basis {mat : ℕ → Fin M} {tr : ℕ → Bool} (X : InMap)
    (E : Fin N → Row (k+1)) (G : Fin N → Row k) (hG : resGen mat tr X k (initCol E) = G)
    (hs : ∀ j < k, cls mat tr j ≠ cls mat tr k) (Y : Row N)
    (ho : ∀ j < k, cls mat tr j = oppClass mat tr k → j = t ∧ xin X G j = Y)
    (hy : Y ≠ 0 → t < k ∧ cls mat tr t = oppClass mat tr k) :
    colOf (resGen mat tr X (k+1) E) k =
      (ip (colOf G t) (xin X G k) / ip Y Y) • Y +
      √(ip (xin X G k) (xin X G k)) • (lastCol E - (ip Y (lastCol E) / ip Y Y) • Y) := by
  have he : IsUnit (gramOn (xin X G) ∅).det := by
    rw [Matrix.det_isEmpty]
    exact isUnit_one
  have H (SU : Finset ℕ) := resGen_basis_event mat tr X E hG (SX := ∅) (SU := SU)
    (fun _ h => (notMem_empty _ h).elim)
  have hn : gsNrm (cls mat tr) (xin X G) k = √(ip (xin X G k) (xin X G k)) := by
    rw [gsNrm, gsRes_fresh _ _ hs]
  by_cases hz : Y = 0
  · have hh := H (SU := ∅)
      (fun _ h => (notMem_empty _ h).elim)
      (fun j hj h => (hs j hj h).elim) (fun j hj h _ => ⟨0, by simp [(ho j hj h).2,hz]⟩) he he
    unfold lastCol
    simpa only [hn,hz,sum_empty, zero_add, sub_zero, smul_zero] using hh
  obtain ⟨ht,ht'⟩ := hy hz
  have heq := (ho t ht ht').2
  have hp : ip (xin X G t) (xin X G t) ≠ 0 := by
    rw [heq]
    exact fun h => hz (eq_zero_of_ip_self _ h)
  obtain ⟨hu,hd⟩ := solve_one hp
  have hh := H (SU := {t}) (by simpa using And.intro ht ht')
    (fun j hj h => (hs j hj h).elim)
    (fun j hj h h' => (h' (mem_singleton.mpr (ho j hj h).1)).elim) he hu
  have hc (j) : cReg (xin X G) ∅ k j = 0 := solveMat_of_not_mem (notMem_empty _)
  simp only [zero_add,sum_singleton,dReg,hc,zero_smul,sum_const_zero,sub_zero,hd,hn,heq] at hh
  exact hh

def block (r : ℕ) (g : Row N) : Row N :=
  fun i => if i.val < r then √((N:ℝ)/r) * g i else 0

def trim (hr : r ≤ N) (g : Row N) : Row r := fun j => g (Fin.castLE hr j)

lemma block_ip (hr : 0 < r) (hN : r ≤ N) (g : Row N) :
    ip (block r g) (block r g) = winAvg r (fun i => (g i)^2) := by
  have hp : 0 < (N : ℝ) := Nat.cast_pos.mpr (hr.trans_le hN)
  have H := inv_mul_sum_window hr ((N:ℝ)/r) (fun i => (g i)^2)
  rw [div_mul_cancel₀ _ (by positivity), div_self hp.ne',one_mul] at H
  rw [ip, div_eq_inv_mul, ← H]
  refine congrArg ((N:ℝ)⁻¹ * ·) (sum_congr rfl fun i _ => ?_)
  unfold block
  split_ifs
  · rw [← sq, mul_pow, sq_sqrt (by positivity)]
  · simp

lemma block_cross (hr : 0 < r) (hN : r ≤ N) (g y : Row N) :
    ip y (block r g) = √((r:ℝ)/N) * winAvg r (fun i => y i * g i) := by
  have hp : 0 < (N : ℝ) := Nat.cast_pos.mpr (hr.trans_le hN)
  have H := inv_mul_sum_window hr (√((N:ℝ)/r)) (fun i => y i * g i)
  have hq : √((N:ℝ)/r) * r / N = √((r:ℝ)/N) := by
    rw [sqrt_div (by positivity), sqrt_div (by positivity)]
    field_simp
    rw [sq_sqrt hp.le, sq_sqrt (by positivity)]
    ring
  rw [hq] at H
  rw [ip,div_eq_inv_mul,← H]
  refine congrArg ((N:ℝ)⁻¹ * ·) (sum_congr rfl fun i _ => ?_)
  simp [block,mul_ite,ite_mul,mul_left_comm]

/-- Active rank-zero or rank-one projector; the formula uses total division. -/
def project (g : Row r) : Matrix (Fin r) (Fin r) ℝ :=
  Matrix.of fun i j => g i * g j / ∑ a, (g a)^2

lemma project_symm (g : Row r) : (project g)ᵀ = project g := by
  ext i j
  simp [project,mul_comm]

lemma project_idem (g : Row r) : project g * project g = project g := by
  ext i j
  let D := ∑ a, (g a)^2
  change (project g * project g) i j = g i * g j / D
  rw [mul_apply]
  have he (a) : project g i a * project g a j = (g i * g j / D / D) * (g a)^2 := by
    simp only [project,of_apply,D]
    ring
  simp_rw [he, ← mul_sum]
  change g i * g j / D / D * D = _
  by_cases h : D = 0
  · simp [h]
  exact div_mul_cancel₀ _ h

lemma block_project (hr : 0 < r) (hN : r ≤ N) (g e : Row N) (i : Fin r) :
    (ip (block r g) e / ip (block r g) (block r g)) * block r g (Fin.castLE hN i) =
      (project (trim hN g) *ᵥ trim hN e) i := by
  have hp : 0 < (N : ℝ) := Nat.cast_pos.mpr (hr.trans_le hN)
  have he : √((r:ℝ)/N) * √((N:ℝ)/r) = 1 := by
    rw [← sqrt_mul (by positivity),div_mul_div_cancel₀ (by positivity),div_self (by positivity),sqrt_one]
  rw [ip_comm,block_cross hr hN, block_ip hr hN, winAvg_eq hN, winAvg_eq hN]
  simp only [block,Fin.val_castLE,ite_eq_left i.isLt,mulVec,dotProduct,project,of_apply,trim]
  rw [mul_div_assoc, mul_div_mul_left _ _ (by positivity : (r:ℝ)⁻¹ ≠ 0), mul_mul_mul_comm, he, one_mul,
    div_mul_eq_mul_div, sum_mul, sum_div]
  refine sum_congr rfl fun j _ => ?_
  ring

end TensorEngine.DyckTracking
