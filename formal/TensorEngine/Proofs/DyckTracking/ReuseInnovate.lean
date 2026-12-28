/- The triangular population recursion in independent Gaussian coordinates. Polynomial gates
   give a single degree bound for all profiles and all linear combinations of a block. -/
import TensorEngine.Proofs.DyckTracking.ReuseBox
import TensorEngine.Proofs.DyckTracking.ReuseMean

open MeasureTheory ProbabilityTheory Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k m : ℕ} {U : Usage C M 0}

variable (U) in
/-- Polynomiality in the row coordinates themselves, not a polynomial bound on scalar jets. -/
def RowPolynomial (K : ℕ) : Prop :=
  ∀ j < K, ∃ p : MvPolynomial (Fin j) ℝ, ∀ u, gate₀ U j u = MvPolynomial.eval u p

variable (U) in
/-- Reconstruct the population row from the independent standard normal innovations. -/
def innovate (n : PosProfile C) : (k : ℕ) → Row k → Row k
  | 0 => fun _ => Fin.elim0
  | k+1 => fun z => extend (rowMean U n k) (√(pivot U n k)) (innovate n k (Fin.init z), z (Fin.last k))

section Law

variable (h : FreeReusable U K) {n : PosProfile C}
include h

lemma measurable_innovate : ∀ k ≤ K, Measurable (innovate U n k)
  | 0, _ => measurable_const
  | k+1, hk => (measurable_extend (measurable_rowMean h (Nat.le_of_succ_le hk)) _).comp
      (((measurable_innovate k (Nat.le_of_succ_le hk)).comp (measurable_init k)).prodMk
        (measurable_pi_apply (Fin.last k)))

lemma lawAt_innovate (hk : k ≤ K) (hp : ∀ j < k, 0 < pivot U n j) :
    lawAt U n k = (stdPi k).map (innovate U n k) := by
  induction k with
  | zero =>
    rw [innovate, Measure.map_const, measure_univ, one_smul]
    rfl
  | succ k ih =>
    have hk' : k < K := hk
    have hm := measurable_innovate (n := n) h k hk'.le
    rw [lawAt_succ_eq h hk' hp, ih hk'.le (fun j hj => hp j (by omega)),
      TensorEngine.Programs.prod_map_left _ _ hm,
      Measure.map_map (measurable_extend (measurable_rowMean h hk'.le) _) (hm.prodMap measurable_id),
      ← (measurePreserving_snocRow k).map_eq,
      Measure.map_map (measurable_innovate h _ hk) (measurable_snoc k)]
    congr 1
    funext p
    simp [Function.comp, innovate, Prod.map]

end Law

/-- Uniform degree, without any restriction on the coefficients. -/
private def PolyFamily (f : ι → Row m → ℝ) : Prop :=
  ∃ D : ℕ, ∀ i, ∃ p : MvPolynomial (Fin m) ℝ, p.totalDegree ≤ D ∧ ∀ x, f i x = MvPolynomial.eval x p

namespace PolyFamily

open MvPolynomial

variable {f g : ι → Row m → ℝ}

private lemma const (a : ι → ℝ) : PolyFamily (m := m) fun i _ => a i :=
  ⟨0, fun i => ⟨MvPolynomial.C (a i), by simp, fun x => by simp⟩⟩

private lemma coord (j : Fin m) : PolyFamily (ι := ι) fun _ x => x j :=
  ⟨1, fun _ => ⟨X j, by simp, fun x => by simp⟩⟩

private lemma add (hf : PolyFamily f) (hg : PolyFamily g) : PolyFamily fun i x => f i x + g i x := by
  obtain ⟨d, hd⟩ := hf
  obtain ⟨e, he⟩ := hg
  refine ⟨max d e, fun i => ?_⟩
  obtain ⟨p, hp, fp⟩ := hd i
  obtain ⟨q, hq, gq⟩ := he i
  exact ⟨p + q, (totalDegree_add ..).trans (max_le_max hp hq), fun x => by simp only [fp, gq, map_add]⟩

private lemma mul (hf : PolyFamily f) (hg : PolyFamily g) : PolyFamily fun i x => f i x * g i x := by
  obtain ⟨d, hd⟩ := hf
  obtain ⟨e, he⟩ := hg
  refine ⟨d + e, fun i => ?_⟩
  obtain ⟨p, hp, fp⟩ := hd i
  obtain ⟨q, hq, gq⟩ := he i
  exact ⟨p * q, (totalDegree_mul ..).trans (Nat.add_le_add hp hq), fun x => by simp only [fp, gq, map_mul]⟩

private lemma sum {α : Type} (s : Finset α) {f : α → ι → Row m → ℝ}
    (hf : ∀ a ∈ s, PolyFamily (f a)) : PolyFamily fun i x => ∑ a ∈ s, f a i x := by
  induction s using Finset.induction_on with
  | empty => simpa using const (ι := ι) (m := m) (fun _ => 0)
  | insert a s ha ih =>
    simp_rw [sum_insert ha]
    exact (hf a (mem_insert_self ..)).add (ih fun b hb => hf b (mem_insert_of_mem hb))

private lemma subst {z : ι → Row m → Row k} (hz : ∀ j, PolyFamily fun i x => z i x j)
    (p : MvPolynomial (Fin k) ℝ) : PolyFamily fun i x => eval (z i x) p := by
  induction p using MvPolynomial.induction_on with
  | C a => simpa using const (ι := ι) (m := m) (fun _ => a)
  | add p q hp hq => simpa only [map_add] using hp.add hq
  | mul_X p j hp => simpa only [map_mul, eval_X] using hp.mul (hz j)

private lemma snoc {z : ι → Row m → Row k} (hz : ∀ j, PolyFamily fun i x => z i x j)
    (hf : PolyFamily f) (j : Fin (k+1)) : PolyFamily fun i x => append (z i x) (f i x) j := by
  induction j using Fin.lastCases with
  | last => simpa [append] using hf
  | cast j => simpa [append] using hz j

variable (hg : RowPolynomial U K) {N : ι → PosProfile C}
include hg

omit [Fintype C] [Nonempty C] in
private lemma input {z : ι → Row m → Row k} (hz : ∀ j, PolyFamily fun i x => z i x j)
    {a : ℕ} (ha : a ≤ k) (hK : a < K) : PolyFamily fun i x => xg U k a (z i x) := by
  obtain ⟨p, hp⟩ := hg a hK
  simp only [xg, ha, dite_true, hp]
  exact subst (z := fun i x => GenX.restrRow ha (z i x)) (fun j => hz (Fin.castLE ha j)) p

private lemma shift {z : ι → Row m → Row k} (hz : ∀ j, PolyFamily fun i x => z i x j)
    (hk : k ≤ K) : PolyFamily fun i x => yangShift U (N i) k (z i x) := by
  simp only [yangShift, inpAt_eq_xg]
  exact sum univ fun t _ => (const fun i => yangLink U (N i) k t).mul
    (input hg hz t.isLt.le (t.isLt.trans_le hk))

private lemma hats {z : ι → Row m → Row k} (hz : ∀ j, PolyFamily fun i x => z i x j)
    (hk : k ≤ K) : ∀ j, PolyFamily fun i x => hatOf U (N i) k (z i x) j := by
  induction k with
  | zero => exact fun j => j.elim0
  | succ k ih =>
    have hi (j : Fin k) : PolyFamily fun i x => Fin.init (z i x) j := hz j.castSucc
    have hy := shift (N := N) (z := fun i x => Fin.init (z i x)) hg hi (Nat.le_of_succ_le hk)
    have hsub := (hz (Fin.last k)).add ((const fun _ => -1).mul hy)
    simp only [hatOf, sub_eq_add_neg]
    apply snoc (ih hi (Nat.le_of_succ_le hk))
    simpa using hsub

private lemma mean {z : ι → Row m → Row k} (hz : ∀ j, PolyFamily fun i x => z i x j)
    (hk : k ≤ K) : PolyFamily fun i x => rowMean U (N i) k (z i x) := by
  unfold rowMean dotProduct
  exact (shift hg hz hk).add (sum univ fun a _ => (const fun i => hatCoef U (N i) k a).mul
    (hats (N := N) hg hz hk a))

private lemma rows {z : ι → Row m → Row k} (hz : ∀ j, PolyFamily fun i x => z i x j)
    (hk : k ≤ K) : ∀ j, PolyFamily fun i x => innovate U (N i) k (z i x) j := by
  induction k with
  | zero => exact fun j => j.elim0
  | succ k ih =>
    have hi (j : Fin k) : PolyFamily fun i x => Fin.init (z i x) j := hz j.castSucc
    have hr := ih (z := fun i x => Fin.init (z i x)) hi (Nat.le_of_succ_le hk)
    have hm := mean (N := N) hg hr (Nat.le_of_succ_le hk)
    exact snoc hr (hm.add ((const fun i => √(pivot U (N i) k)).mul (hz (Fin.last k))))

end PolyFamily

lemma block_polynomial (hg : RowPolynomial U K) (hk : k < K) :
    ∃ D : ℕ, ∀ (n : PosProfile C) (v : ℕ → ℝ) (w : Fin (2*M)),
      ∃ p : MvPolynomial (Fin k) ℝ, p.totalDegree ≤ D ∧ ∀ x,
        (∑ a ∈ classBlock U k w, v a * xg U k a (innovate U n k x)) = MvPolynomial.eval x p := by
  let I := PosProfile C × (ℕ → ℝ)
  have hz := PolyFamily.rows (N := fun i : I => i.1) (z := fun _ x => x) hg PolyFamily.coord hk.le
  have H : PolyFamily fun (i : I) (x : Row k) =>
      ∑ a ∈ range (k+1), i.2 a * xg U k a (innovate U i.1 k x) := by
    refine PolyFamily.sum _ fun a ha => (PolyFamily.const fun i : I => i.2 a).mul ?_
    have hle := Nat.le_of_lt_succ (mem_range.mp ha)
    exact PolyFamily.input hg hz hle (hle.trans_lt hk)
  obtain ⟨D, hD⟩ := H
  refine ⟨D, fun n v w => ?_⟩
  obtain ⟨p, hp, he⟩ := hD (n, fun a => if cls U.skeleton.mat U.skeleton.tr a = w then v a else 0)
  exact ⟨p, hp, fun x => by simpa [classBlock, sum_filter, ite_mul] using he x⟩

end TensorEngine.DyckTracking
