import TensorEngine.Proofs.VardimRate.BorelTails.InnovationBound
import TensorEngine.Proofs.VardimRate.BorelTails.Propagation

open MeasureTheory Finset Matrix

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {k : ℕ} {z : A.ι} {E : Fin (A.N z) → Fin (k+1) → ℝ}
    {H : TailScale} {G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop} {R X : ℕ → ℝ → ℝ}

private lemma sum_bound {s : Finset ℕ} {a : ℕ → ℝ} {x : ℕ → Fin (A.N z) → ℝ}
    {C : ℝ} (i : Fin (A.N z)) (hx : ∀ j ∈ s, |a j * x j i| ≤ C) :
    |(∑ j ∈ s, a j • x j) i| ≤ s.card * C := by
  rw [Finset.sum_apply]
  refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum hx).trans_eq ?_)
  rw [sum_const,nsmul_eq_mul]

/-- On one prefix and for every row, same-oriented outputs and opposite inputs have the new row order. -/
def CompatibleBounds (A : Design mat tr σ φ θ) (k : ℕ) (z : A.ι)
    (e : Fin (A.N z) → Fin k → ℝ) (i : Fin (A.N z)) (b : ℝ) : Prop :=
  let u := prefixRows A k z e
  (∀ j < k, cls mat tr j = cls mat tr k → |GenX.colOf u j i| ≤ b) ∧
  ∀ j < k, cls mat tr j = oppClass mat tr k → |inp σ φ k j (u i)| ≤ b

lemma compatible_of_rows (hB : StageBudget A H G R X k) {B L : ℝ} (hb : 0 < B)
    (hp : RowBounds A R X k z (initCol E) B) (i : Fin (A.N z))
    (hs : ∀ r ≥ 1, r ≤ L*R k r ∧
      (∀ j < k, mat j = mat k → tr j = tr k → R j r ≤ L * R k r) ∧
      (∀ j < k, mat j = mat k → tr j ≠ tr k → X j r ≤ L * R k r)) :
    CompatibleBounds A k z (initCol E) i (B * (L*R k (1 + ‖E i‖))) := by
  obtain ⟨hr,hx⟩ := old_bounds hB hb hp i
  obtain ⟨_,hsame,hopp⟩ := hs (1+‖E i‖) (le_add_of_nonneg_right (norm_nonneg _))
  constructor
  · intro j hj he
    obtain ⟨hm,ht⟩ := (cls_eq_iff _ _).1 he
    rw [GenX.colOf,dite_eq_left hj]
    exact (hr ⟨j,hj⟩).trans (mul_le_mul_of_nonneg_left (hsame j hj hm ht) hb.le)
  · intro j hj he
    obtain ⟨hm,ht⟩ := (cls_eq_opp_iff _ _).1 he
    exact (hx j hj.le).trans (mul_le_mul_of_nonneg_left (hopp j hj hm ht) hb.le)

lemma positive_row_bound (ν : Measure (Fin k → ℝ)) (B C D b : ℝ)
    (hB : 0 < B) (hC : 0 < C) (hD : 0 < D) (hb : 0 ≤ b)
    (i : Fin (A.N z)) :
    let SX := retained mat tr σ φ ν (cls mat tr k)
    let SU := retained mat tr σ φ ν (oppClass mat tr k)
    let u := prefixRows A k z (initCol E)
    let x := GenX.xin (A.X z) u
    let w := A.ω z (oppClass mat tr k)
    GoodPrefix mat tr (A.X z) SX SU (initCol E) →
    ‖regCoefN mat tr σ φ ν (A.X z) w (initCol E)‖ ≤ C →
    gsNrm (cls mat tr) x k ≤ C →
    invNormF SU (fun a l => ip (x a) (x l)) ≤ 2*C →
    (∀ j ∈ SU, |w| ≤ C) →
    (∑ l, E l (Fin.last k)^2) ≤ D*A.N z →
    |E i (Fin.last k)| ≤ b →
    CompatibleBounds A k z (initCol E) i (B*b) →
    |GenX.colOf (prefixRows A (k+1) z E) k i| ≤
      ((SX.card + (SU.card:ℝ))*C*B + C*(1 + Real.sqrt (2*C*SU.card*D)*C*B))*b := by
  intro SX SU u x w hgood hcoef hgs hi hw he hlast hrows
  obtain ⟨hspanX,hspanU,hdetX,hdetU,_,_⟩ := hgood
  have hs (j) (hj : j ∈ SX) : j < k ∧ cls mat tr j = cls mat tr k :=
    (mem_retained_iff.1 hj).imp_right And.left
  have hu (j) (hj : j ∈ SU) : j < k ∧ cls mat tr j = oppClass mat tr k :=
    (mem_retained_iff.1 hj).imp_right And.left
  let c := cReg x SX k
  let d := dReg x (GenX.colOf u) SX SU k
  let e := fun l => E l (Fin.last k)
  have hc : ‖regCoef mat tr σ φ ν c (fun j => w * d j)‖ ≤ C := hcoef
  have hy : |(∑ j ∈ SX, c j • GenX.colOf u j) i| ≤ SX.card * (C * (B*b)) := by
    refine sum_bound (A := A) i fun j hj => ?_
    have hj' : |c j| ≤ C := by
      simpa only [Real.norm_eq_abs,regCoef,WithLp.ofLp_toLp,Sum.elim_inl] using
        (PiLp.norm_apply_le (regCoef mat tr σ φ ν c (fun j => w*d j)) (.inl ⟨j,hj⟩)).trans hc
    rw [abs_mul]
    exact mul_le_mul hj' (hrows.1 j (hs j hj).1 (hs j hj).2) (abs_nonneg _) hC.le
  have hxi (j) (hj : j ∈ SU) : x j i =
      (if i.val < A.r z (A.oOut k) then w else 0)*inp σ φ k j (u i) :=
    xin_opp z u (hu j hj).2 i
  have hx : |(∑ j ∈ SU, d j • x j) i| ≤ SU.card * (C * (B*b)) := by
    refine sum_bound (A := A) i fun j hj => ?_
    have hj' : |w*d j| ≤ C := by
      simpa only [Real.norm_eq_abs,regCoef,WithLp.ofLp_toLp,Sum.elim_inr] using
        (PiLp.norm_apply_le (regCoef mat tr σ φ ν c (fun j => w*d j)) (.inr ⟨j,hj⟩)).trans hc
    rw [hxi j hj,← mul_assoc, mul_comm (d j),abs_mul]
    refine mul_le_mul ?_ (hrows.2 j (hu j hj).1 (hu j hj).2) (abs_nonneg _) hC.le
    split_ifs
    · exact hj'
    · simpa using hC.le
  have hproj := projected_row_bound x SU hC (by positivity : 0 ≤ C*(B*b))
    hD hi hdetU e he i (fun j hj => by
      rw [hxi j hj,abs_mul]
      refine mul_le_mul ?_ (hrows.2 j (hu j hj).1 (hu j hj).2) (abs_nonneg _) hC.le
      split_ifs
      · exact hw _ hj
      · simpa using hC.le)
  have hres : |gsNrm (cls mat tr) x k * (e i - (projU x SU *ᵥ e) i)| ≤
      C*(b + Real.sqrt (2*C*SU.card*D) * (C*(B*b))) := by
    rw [abs_mul,abs_of_nonneg (show 0 ≤ gsNrm _ _ _ from Real.sqrt_nonneg _)]
    exact mul_le_mul hgs ((abs_sub _ _).trans (add_le_add hlast hproj)) (abs_nonneg _) hC.le
  unfold prefixRows
  rw [resGen_basis_event mat tr (A.X z) E (G := u) rfl hs hu hspanX hspanU hdetX hdetU,
    sum_solveOn_eq_projU,Pi.add_apply,Pi.add_apply,Pi.smul_apply,smul_eq_mul,Pi.sub_apply]
  refine (abs_add_le _ _).trans ?_
  refine (add_le_add ((abs_add_le _ _).trans (add_le_add hy hx)) hres).trans_eq ?_
  ring

end TensorEngine.Programs.Measurable
