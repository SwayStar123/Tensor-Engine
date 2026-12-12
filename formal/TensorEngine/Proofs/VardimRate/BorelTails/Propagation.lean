import TensorEngine.Proofs.VardimRate.BorelTails.StageBudget
import TensorEngine.Proofs.Programs.Kernel

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {k : ℕ} {z : A.ι} {E : Fin (A.N z) → Fin (k+1) → ℝ}
    {H : TailScale} {G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop} {R X : ℕ → ℝ → ℝ}

/-- The regression clauses that become the last entry of the stored prefix certificate. -/
def LastRegression (A : Design mat tr σ φ θ) (k : ℕ) (z : A.ι)
    (E : Fin (A.N z) → Fin (k+1) → ℝ) (B : ℝ) : Prop :=
  let ν := limLaw mat tr σ φ θ k
  let SX := retained mat tr σ φ ν (cls mat tr k)
  let SU := retained mat tr σ φ ν (oppClass mat tr k)
  let u := prefixRows A k z (initCol E)
  let x := GenX.xin (A.X z) u
  (qStar mat tr σ φ ν = 0 →
    x k = ∑ a ∈ SX, cStar mat tr σ φ ν a • x a ∧
    GenX.colOf (prefixRows A (k+1) z E) k =
      ∑ a ∈ SX, cStar mat tr σ φ ν a • GenX.colOf u a) ∧
  (0 < qStar mat tr σ φ ν →
    (∀ i, projU x SU i i ≤ 1/4) ∧
    ‖regCoefN mat tr σ φ ν (A.X z) (A.ω z (oppClass mat tr k)) (initCol E)‖ ≤ B ∧
    gsNrm (cls mat tr) x k / Real.sqrt (A.N z) ≤ B)

private lemma old_col (j : Fin k) :
    GenX.colOf (prefixRows A (k+1) z E) j = GenX.colOf (prefixRows A k z (initCol E)) j := by
  funext i
  rw [GenX.colOf,GenX.colOf,dite_eq_left (Nat.lt_succ_of_lt j.isLt),dite_eq_left j.isLt]
  exact congrFun (resGen_init (mat := mat) (tr := tr) (X := A.X z) E i) j

lemma prior_succ {B C L : ℝ} (hb : B ≤ L) (hc : C ≤ L)
    (hp : PriorRegression A k z (initCol E) B) (hl : LastRegression A k z E C) :
    PriorRegression A (k+1) z E L := by
  intro j
  induction j using Fin.lastCases with
  | last =>
    exact ⟨hl.1,fun h => ⟨(hl.2 h).1,(hl.2 h).2.1.trans hc,(hl.2 h).2.2.trans hc⟩⟩
  | cast j =>
    have hh := hp j
    refine ⟨fun h => ⟨(hh.1 h).1,?_⟩,fun h =>
      ⟨(hh.2 h).1,(hh.2 h).2.1.trans hb,(hh.2 h).2.2.trans hb⟩⟩
    exact (old_col j).trans (hh.1 h).2

def RowBounds (A : Design mat tr σ φ θ) (R X : ℕ → ℝ → ℝ)
    (k : ℕ) (z : A.ι) (e : Fin (A.N z) → Fin k → ℝ) (B : ℝ) : Prop :=
  ∀ i : Fin (A.N z),
    (∀ j : Fin k, |prefixRows A k z e i j| ≤ B * R j (1 + ‖e i‖)) ∧
    (∀ j ≤ k, |inp σ φ k j (prefixRows A k z e i)| ≤ B * X j (1 + ‖e i‖))

private lemma increase_bound {b c a r s : ℝ} (hb : 0 < b) (hbc : b ≤ c) (h : |a| ≤ b*r)
    (hrs : r ≤ s) : |a| ≤ c*s := by
  have hr := nonneg_of_mul_nonneg_right ((abs_nonneg _).trans h) hb
  exact h.trans (mul_le_mul hbc hrs hr (hb.le.trans hbc))

lemma old_bounds {B : ℝ} (hB : StageBudget A H G R X k) (hb : 0 < B)
    (hp : RowBounds A R X k z (initCol E) B) (i : Fin (A.N z)) :
    let r := 1 + ‖E i‖
    (∀ j : Fin k, |prefixRows A k z (initCol E) i j| ≤ B*R j r) ∧
    (∀ j ≤ k, |inp σ φ k j (prefixRows A k z (initCol E) i)| ≤ B*X j r) := by
  have he : 1 + ‖initCol E i‖ ≤ 1 + ‖E i‖ := add_le_add_right
    ((pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun (j : Fin k) => norm_le_pi_norm (E i) j.castSucc) _
  exact ⟨fun j => increase_bound hb le_rfl ((hp i).1 j) (hB.monotoneRow _ he),
    fun j hj => increase_bound hb le_rfl ((hp i).2 j hj) (hB.monotoneInput _ he)⟩

/-- Extend all previous bounds with one common constant, independent of the sampled array. -/
lemma propagation (hB : StageBudget A H G R X k) {B C : ℝ} (hb : 0 < B) (hc : 0 < C) :
    ∃ L > (0:ℝ), ∀ z (E : Fin (A.N z) → Fin (k+1) → ℝ),
      PriorRegression A k z (initCol E) B → RowBounds A R X k z (initCol E) B →
      LastRegression A k z E C →
      (∀ i, |GenX.colOf (prefixRows A (k+1) z E) k i| ≤ C * R k (1 + ‖E i‖)) →
      PriorRegression A (k+1) z E L ∧ RowBounds A R X (k+1) z E L := by
  let K := max B C
  have hk : 0 < K := hb.trans_le (le_max_left _ _)
  obtain ⟨D,hD,hd⟩ := hB.gate K hk
  let L := max K D
  have hkl : K ≤ L := le_max_left _ _
  refine ⟨L,hk.trans_le hkl,fun z E hp hu hl hv =>
    ⟨prior_succ ((le_max_left _ _).trans hkl) ((le_max_right _ _).trans hkl) hp hl,?_⟩⟩
  intro i
  let r := 1 + ‖E i‖
  have hinit : Fin.init (prefixRows A (k+1) z E i) = prefixRows A k z (initCol E) i :=
    resGen_init E i
  obtain ⟨hr,hx⟩ := old_bounds hB hb hu i
  have hrow (j : Fin (k+1)) : |prefixRows A (k+1) z E i j| ≤ K * R j r := by
    induction j using Fin.lastCases with
    | last =>
      have he : prefixRows A (k+1) z E i (Fin.last k) = GenX.colOf (prefixRows A (k+1) z E) k i :=
        by
          rw [GenX.colOf, dite_eq_left (Nat.lt_succ_self k)]
          rfl
      rw [he]
      exact increase_bound hc (le_max_right _ _) (hv i) le_rfl
    | cast j =>
      have he : prefixRows A (k+1) z E i j.castSucc = prefixRows A k z (initCol E) i j :=
        congrFun hinit j
      rw [he]
      exact increase_bound hb (le_max_left _ _) (hr j) le_rfl
  refine ⟨fun j => increase_bound hk hkl (hrow j) le_rfl,fun j hj => ?_⟩
  rcases Nat.lt_or_eq_of_le hj with hj | rfl
  · have hj' := Nat.le_of_lt_succ hj
    rw [inp_init σ φ hj',hinit]
    exact increase_bound hb ((le_max_left _ _).trans hkl) (hx j hj') le_rfl
  · exact increase_bound hD (le_max_right _ _) (hd r
      (le_add_of_nonneg_right (norm_nonneg _)) _ hrow) le_rfl

end TensorEngine.Programs.Measurable
