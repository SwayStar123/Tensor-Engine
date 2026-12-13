import TensorEngine.Proofs.DyckTower.Pivot
import TensorEngine.Proofs.DyckTower.Innovation
import TensorEngine.Proofs.Programs.Measurable.RegressionForm

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable
open Real VardimReal VardimReal.Forward VardimRate
open GenX

variable {M n K i j : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {X : InMap}

def rms (x : Row n) := √(ip x x)

variable (hs : Once mat tr K) (E : Fin n → Row K)

local notation "G" => resGen mat tr X K E
local notation "Y" => xin X G
local notation "A" => colOf (ansS mat tr X K E)
local notation "q" => qd (cls mat tr) X G
local notation "c" => cls mat tr

private lemma answer (hj : j < K) :
    A j = if gsNrm c Y j = 0 then 0 else projOut mat tr X G (oppClass mat tr j) j (colOf E j) := by
  cases K with
  | zero => omega
  | succ k =>
    rw [answer_at mat tr X (Nat.le_of_lt_succ hj) E]
    conv_rhs =>
      rw [resGen_succ, projOut_snoc _ _ _ _ _ _ hj.le]
    exact if_congr (by rw [(gs_congr c _ j fun a ha => xin_snoc X _ _ (ha.trans (Nat.le_of_lt_succ hj))).2.2.1]) rfl rfl

include hs

private lemma step (hj : j < K) :
    colOf G j = rms (Y j) • projOut mat tr X G (oppClass mat tr j) j (colOf E j) +
      rms (Y j) • ∑ t : Fin j, if c t = oppClass mat tr j then
        dotProduct (A t) (q j) • q t else 0 := by
  have hc := colOf_Fprog mat tr X K (ansS mat tr X K E) A (fun _ _ => rfl) j hj
  rw [sum_eq_single j, gsL_diag] at hc
  · have hn : gsNrm c Y j = rms (Y j) := by
      rw [gsNrm, gsRes_fresh _ _ (hs j hj)]
      rfl
    change colOf G j = gsNrm c Y j • gam mat tr X G A j at hc
    rw [hc, gam, smul_add, answer E hj, hn]
    split_ifs with h <;> simp [h]
  · intro i hi hne
    rw [gsL_of_ne _ _ (hs j hj i ((Nat.le_of_lt_succ (mem_range.mp hi)).lt_of_ne hne)), zero_smul]
  simp

/-- A new matrix, or a matrix with only a zero input on its previous use. -/
lemma freshColumn (hj : j < K) (hf : ∀ t < j, c t = oppClass mat tr j → Y t = 0) :
    colOf G j = rms (Y j) • colOf E j := by
  have hzero (t : Fin j) (ht : c t = oppClass mat tr j) : q t = 0 := by
    rw [qd, gsDir_fresh _ _ (hs _ (t.isLt.trans hj)), hf _ t.isLt ht, smul_zero, smul_zero]
  rw [step hs E hj, projOut, sum_eq_zero, sum_eq_zero]
  · simp
  all_goals
    intro t _
    split_ifs with h
    · rw [hzero t h, smul_zero]
    rfl

omit hs in
private lemma dotDir (x y v : Row n) (i : Fin n) :
    dotProduct ((√(n:ℝ))⁻¹ • x) y * ((√(n:ℝ))⁻¹ • v) i = ip x y * v i := by
  rw [smul_dotProduct, smul_eq_mul, Pi.smul_apply, smul_eq_mul, mul_mul_mul_comm,
    inv_sqrt_mul_self, ip, div_eq_inv_mul, mul_assoc]
  rfl

omit hs in
private lemma projTerm (x y f w : Row n) (i : Fin n) :
    let a := rms x
    let b := rms y
    let u := (√(n:ℝ))⁻¹ • a⁻¹ • x
    let v := (√(n:ℝ))⁻¹ • b⁻¹ • y
    b * (w i - dotProduct u w * u i) + b * (dotProduct (if a = 0 then 0 else f) v * u i) =
      ip f y / a * x i + b * perp x w i := by
  dsimp only
  rw [dotProduct_comm (ite ..), dotDir, dotDir, ip_smul_left, ip_smul_left, ip_comm y]
  simp only [perp, Pi.smul_apply, Pi.sub_apply, smul_eq_mul]
  have hx : ip x x = rms x ^ 2 := (sq_sqrt (ip_self_nonneg _)).symm
  rw [hx]
  by_cases ha : rms x = 0
  · simp [ha]
  rw [ite_eq_right ha]
  by_cases hb : rms y = 0
  · have he := eq_zero_of_ip_self y ((sqrt_eq_zero (ip_self_nonneg y)).mp hb)
    simp [he, rms, ip_zero_right]
  field_simp
  ring

/-- Exact projected return in the full-array coordinates, including zero pivots. -/
lemma returnColumn (hj : j < K) (hi : i < j) (ho : c i = oppClass mat tr j) :
    colOf G j = (ip (colOf E i) (Y j) / rms (Y i)) • Y i + rms (Y j) • perp (Y i) (colOf E j) := by
  have hi' := hi.trans hj
  have hu (t : Fin j) : c t = oppClass mat tr j ↔ t = ⟨i,hi⟩ := by
    rw [← ho]
    refine ⟨fun h => Fin.ext ?_, fun h => h ▸ rfl⟩
    exact le_antisymm (le_of_not_gt fun h' => hs _ (t.isLt.trans hj) i h' h.symm)
      (le_of_not_gt fun h' => hs _ hi' _ h' h)
  have he (t : Fin i) : c t ≠ oppClass mat tr i := by
    intro ht
    obtain ⟨hm,htr⟩ := (cls_eq_opp_iff ..).mp ho
    obtain ⟨hm',htr'⟩ := (cls_eq_opp_iff ..).mp ht
    apply hs _ hj _ (t.isLt.trans hi)
    exact (cls_eq_iff ..).mpr ⟨hm'.trans hm, by cases h : tr i <;> simp [h] at htr htr' <;> simp [htr,htr']⟩
  have ha : A i = if rms (Y i) = 0 then 0 else colOf E i := by
    rw [answer E hi', gsNrm, gsRes_fresh _ _ (hs i hi'), projOut]
    simp only [he, ite_false, sum_const_zero, sub_zero, rms]
    rfl
  rw [step hs E hj, projOut]
  simp only [hu, sum_ite_eq', mem_univ, ite_true]
  funext l
  simp only [ha, qd, gsDir_fresh _ _ (hs i hi'), gsDir_fresh _ _ (hs j hj),
    Pi.add_apply, Pi.smul_apply, Pi.sub_apply, smul_eq_mul]
  exact projTerm ..

end TensorEngine.BorelFeedback.VarDim.Tower
