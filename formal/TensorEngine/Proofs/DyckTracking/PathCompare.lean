/- P484 Lemma 3.1a: enlarging the transition weights by a class floor moves the path budget by a program constant times the floor. -/
import TensorEngine.Proofs.DyckTracking.Bounds

open Finset
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

section Generic

variable {α : Type} {bw b' : ℕ → ℕ → ℝ} {cls : ℕ → α} {ε : α → ℝ} {a : ℝ} {t n : ℕ}

/-- A sequence driven by `q` plus its earlier values through weights of row sum at most `a` grows like `(1+a)^k`. -/
lemma recur_bound {x : ℕ → ℝ} {c : ℕ → ℕ → ℝ} {q : ℝ} (hc : ∀ k ≤ n, ∀ j, 0 ≤ c k j) (ha : 0 ≤ a)
    (hrow : ∀ k ≤ n, ∑ j ∈ range k, c k j ≤ a) (hq : 0 ≤ q)
    (hx : ∀ k ≤ n, x k ≤ q + ∑ j ∈ range k, x j * c k j) : ∀ k ≤ n, x k ≤ q * (1 + a) ^ k := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro hk
    rcases k with _ | m
    · simpa using hx 0 hk
    have h1 : 1 ≤ (1 + a) ^ m := one_le_pow₀ (by linarith)
    have hs : ∑ j ∈ range (m+1), x j * c (m+1) j ≤ q * (1 + a) ^ m * a :=
      calc ∑ j ∈ range (m+1), x j * c (m+1) j ≤ ∑ j ∈ range (m+1), q * (1 + a) ^ m * c (m+1) j :=
            sum_le_sum fun j hj => mul_le_mul_of_nonneg_right ((ih j (mem_range.mp hj)
              (by have := mem_range.mp hj; omega)).trans (mul_le_mul_of_nonneg_left
                (pow_le_pow_right₀ (by linarith) (Nat.lt_succ_iff.mp (mem_range.mp hj))) hq)) (hc _ hk _)
        _ = q * (1 + a) ^ m * ∑ j ∈ range (m+1), c (m+1) j := by rw [mul_sum]
        _ ≤ q * (1 + a) ^ m * a := mul_le_mul_of_nonneg_left (hrow _ hk) (by positivity)
    calc x (m+1) ≤ q + q * (1 + a) ^ m * a := (hx _ hk).trans (add_le_add le_rfl hs)
      _ ≤ q * (1 + a) ^ (m+1) := by
        rw [pow_succ]
        nlinarith [mul_le_mul_of_nonneg_left h1 hq]

/-- A path weight is zero off the class of its first use when the weights never join classes. -/
lemma pathW_class {c : ℕ → ℕ → ℝ} (hn : ∀ k ≤ n, ∀ j, 0 ≤ c k j) (hs : ∀ k ≤ n, ∀ j, 0 < c k j → cls j = cls k)
    {k : ℕ} (hkn : k ≤ n) (hk : cls k ≠ cls t) : pathW c t k = 0 := by
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    rw [pathW_rec, ite_eq_right (fun h : k = t => hk (congrArg cls h)), zero_add]
    refine sum_eq_zero fun j hj => ?_
    rcases (hn k hkn j).eq_or_lt with h | h
    · rw [← h, mul_zero]
    · rw [ih j (mem_range.mp hj) ((mem_range.mp hj).le.trans hkn) ((hs k hkn j h).trans_ne hk), zero_mul]

variable (hnn : ∀ k ≤ n, ∀ j, 0 ≤ bw k j) (hle : ∀ k ≤ n, ∀ j, bw k j ≤ b' k j) (ha : 0 ≤ a)
  (hrow : ∀ k ≤ n, ∑ j ∈ range k, b' k j ≤ a) (hsame : ∀ k ≤ n, ∀ j, 0 < b' k j → cls j = cls k)
  (herow : ∀ k ≤ n, ∑ j ∈ range k, (b' k j - bw k j) ≤ ε (cls k))
include hnn hle ha hrow

lemma pathW_le_pow (t : ℕ) : ∀ k ≤ n, pathW b' t k ≤ (1 + a) ^ k := by
  have := recur_bound (n := n) (x := pathW b' t) (fun k hk j => (hnn k hk j).trans (hle k hk j)) ha hrow
    zero_le_one fun k _ => by
      rw [pathW_rec]
      exact add_le_add (by split <;> simp) le_rfl
  simpa using this

include hsame herow

/-- Lemma 3.1a (11) on path weights: the floor adds its row-sum bound times `(1+a)^(n+k)`. -/
lemma pathW_perturb (t : ℕ) (htn : t ≤ n) :
    ∀ k ≤ n, pathW b' t k ≤ pathW bw t k + ε (cls t) * (1 + a) ^ (n + k) := by
  have hε : 0 ≤ ε (cls t) := (sum_nonneg fun j _ => sub_nonneg.mpr (hle t htn j)).trans (herow t htn)
  have hnn' : ∀ k ≤ n, ∀ j, 0 ≤ b' k j := fun k hk j => (hnn k hk j).trans (hle k hk j)
  have hsw : ∀ k ≤ n, ∀ j, 0 < bw k j → cls j = cls k := fun k hk j h => hsame k hk j (h.trans_le (hle k hk j))
  have key := recur_bound (n := n) (x := fun k => pathW b' t k - pathW bw t k) (c := bw)
    (q := ε (cls t) * (1 + a) ^ n) hnn ha
    (fun k hk => (sum_le_sum fun j _ => hle k hk j).trans (hrow k hk)) (mul_nonneg hε (by positivity)) ?_
  · intro k hk
    have := key k hk
    rw [pow_add]
    linarith
  intro k hk
  by_cases hc : cls k = cls t
  · have e : pathW b' t k - pathW bw t k = ∑ j ∈ range k, pathW b' t j * (b' k j - bw k j) +
        ∑ j ∈ range k, (pathW b' t j - pathW bw t j) * bw k j := by
      rw [pathW_rec b' t k, pathW_rec bw t k, ← sum_add_distrib, add_sub_add_left_eq_sub, ← sum_sub_distrib]
      exact sum_congr rfl fun j _ => by ring
    rw [e]
    refine add_le_add ?_ (le_of_eq (sum_congr rfl fun j _ => rfl))
    calc ∑ j ∈ range k, pathW b' t j * (b' k j - bw k j)
        ≤ ∑ j ∈ range k, (1 + a) ^ n * (b' k j - bw k j) := sum_le_sum fun j hj => mul_le_mul_of_nonneg_right
          ((pathW_le_pow hnn hle ha hrow t j ((mem_range.mp hj).le.trans hk)).trans (pow_le_pow_right₀
            (by linarith) ((mem_range.mp hj).le.trans hk))) (sub_nonneg.mpr (hle k hk j))
      _ = (1 + a) ^ n * ∑ j ∈ range k, (b' k j - bw k j) := by rw [mul_sum]
      _ ≤ (1 + a) ^ n * ε (cls t) := mul_le_mul_of_nonneg_left (hc ▸ herow k hk) (by positivity)
      _ = ε (cls t) * (1 + a) ^ n := mul_comm _ _
  · have h0 : pathW b' t k - pathW bw t k = 0 := by
      rw [pathW_class hnn' hsame hk hc, pathW_class hnn hsw hk hc, sub_zero]
    rw [h0]
    refine add_nonneg (mul_nonneg hε (by positivity)) (sum_nonneg fun j hj => ?_)
    have hjn : j ≤ n := (mem_range.mp hj).le.trans hk
    rcases (hnn k hk j).eq_or_lt with h | h
    · rw [← h, mul_zero]
    · have hj' := (hsw k hk j h).trans_ne hc
      rw [pathW_class hnn' hsame hjn hj', pathW_class hnn hsw hjn hj', sub_zero, zero_mul]

/-- Lemma 3.1a (11): the budget through the enlarged weights exceeds the original by `n W ε (1+a)^(2n)`. -/
theorem wbudget_perturb (htn : t ≤ n) {w : ℕ → ℝ} {W : ℝ} (hw : ∀ j, 0 ≤ w j) (hW : ∀ j, w j ≤ W) :
    wbudget b' n t w ≤ wbudget bw n t w + n * W * ε (cls t) * (1 + a) ^ (2 * n) := by
  have hε : 0 ≤ ε (cls t) := (sum_nonneg fun j _ => sub_nonneg.mpr (hle t htn j)).trans (herow t htn)
  have hW0 : 0 ≤ W := (hw 0).trans (hW 0)
  have hterm : ∀ k ∈ range n, pathW b' t k * w k ≤ pathW bw t k * w k + ε (cls t) * (1 + a) ^ (2 * n) * W := by
    intro k hk
    have hkn := (mem_range.mp hk).le
    have h1 := pathW_perturb hnn hle ha hrow hsame herow t htn k hkn
    have h2 : ε (cls t) * (1 + a) ^ (n + k) ≤ ε (cls t) * (1 + a) ^ (2 * n) :=
      mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (by linarith) (by omega)) hε
    calc pathW b' t k * w k ≤ (pathW bw t k + ε (cls t) * (1 + a) ^ (2 * n)) * w k :=
          mul_le_mul_of_nonneg_right (h1.trans (add_le_add le_rfl h2)) (hw k)
      _ ≤ _ := by
        rw [add_mul]
        exact add_le_add le_rfl (mul_le_mul_of_nonneg_left (hW k) (by positivity))
  calc wbudget b' n t w ≤ ∑ k ∈ range n, (pathW bw t k * w k + ε (cls t) * (1 + a) ^ (2 * n) * W) :=
        sum_le_sum hterm
    _ = wbudget bw n t w + n * W * ε (cls t) * (1 + a) ^ (2 * n) := by
        rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul]
        unfold wbudget
        ring

end Generic

section Instance

open BorelFeedback.VarDim Programs VardimReal VardimReal.Forward

variable {C : Type} {M : ℕ} (U : Usage C M)

/-- The transition weights of P484 (10): the refocusing weight plus the floor of the output class. -/
def floorSpan (fl : C → ℝ) (n : PosProfile C) : ℕ → ℕ → ℝ :=
  transferWith U fun k r => U.refocusSum n k r + fl (U.skeleton.outputClass k)

lemma touched_bounds (k j : ℕ) : 0 ≤ touched U k j ∧ touched U k j ≤ 1 := by
  unfold touched
  split <;> simp

/-- An opposite pair shares classes crosswise. -/
lemma opp_classes {r k : ℕ} (h : U.Opp r k) :
    U.skeleton.inputClass r = U.skeleton.outputClass k ∧ U.skeleton.outputClass r = U.skeleton.inputClass k := by
  obtain ⟨hm, ht⟩ := cls_eq_opp_iff _ _ |>.mp h.2
  cases hk : U.skeleton.tr k <;> cases hr : U.skeleton.tr r <;> simp_all [inputClass_eq, outputClass_eq]

lemma transferWith_mono {s s' : ℕ → ℕ → ℝ} (h : ∀ k r, s k r ≤ s' k r) (k j : ℕ) :
    transferWith U s k j ≤ transferWith U s' k j :=
  sum_le_sum fun r _ => by split <;> simp [h]

lemma transferWith_sub (s s' : ℕ → ℕ → ℝ) (k j : ℕ) :
    transferWith U s' k j - transferWith U s k j = transferWith U (fun k r => s' k r - s k r) k j := by
  simp only [transferWith, ← sum_sub_distrib]
  exact sum_congr rfl fun r _ => by split <;> simp

/-- The row sum of the transferred weights is at most `k²` times the bound on the weights. -/
lemma transferWith_row {s : ℕ → ℕ → ℝ} {T : ℝ} (hT : 0 ≤ T) (k : ℕ)
    (hs : ∀ r ∈ U.partners k, 0 ≤ s k r ∧ s k r ≤ T) :
    ∑ j ∈ range k, transferWith U s k j ≤ k * k * T := by
  have hc : (U.partners k).card ≤ k := by
    unfold Usage.partners
    exact (card_le_card (filter_subset _ _)).trans (by simp)
  calc ∑ j ∈ range k, transferWith U s k j = ∑ r ∈ U.partners k, ∑ j ∈ range k, if j ∈ U.reads r then s k r else 0 :=
        sum_comm
    _ ≤ ∑ r ∈ U.partners k, ∑ j ∈ range k, T := sum_le_sum fun r hr => sum_le_sum fun j _ => by
        split
        · exact (hs r hr).2
        · exact hT
    _ = (U.partners k).card * (k * T) := by simp
    _ ≤ k * (k * T) := mul_le_mul_of_nonneg_right (by exact_mod_cast hc) (by positivity)
    _ = k * k * T := by ring

variable {U} {fl : C → ℝ} {S : ℝ} {N : ℕ} (n : PosProfile C)

section Floor

variable (hfl : ∀ c, 0 ≤ fl c) (hS0 : 0 ≤ S)
  (hS : ∀ k ≤ N, ∀ r ∈ U.partners k, U.refocusSum n k r + fl (U.skeleton.outputClass k) ≤ S)
include hfl hS0 hS

/-- Lemma 3.1a (11) for the Usage weights: the floor span adds a program constant times the floor of the first use. -/
theorem floorSpan_budget {t : ℕ} (htn : t ≤ N) {w : ℕ → ℝ} {W : ℝ} (hw : ∀ j, 0 ≤ w j) (hW : ∀ j, w j ≤ W) :
    wbudget (floorSpan U fl n) N t w ≤ wbudget (transfer U n) N t w +
      N * W * (N * N * fl (U.skeleton.outputClass t)) * (1 + N * N * S) ^ (2 * N) := by
  have hNN : ∀ k ≤ N, (k : ℝ) * k ≤ N * N := fun k hk => by
    have : (k : ℝ) ≤ N := by exact_mod_cast hk
    nlinarith [(Nat.cast_nonneg k : (0 : ℝ) ≤ k)]
  refine wbudget_perturb (cls := U.skeleton.outputClass) (ε := fun c => N * N * fl c) (a := N * N * S)
    (fun k _ j => transfer_nonneg U n k j)
    (fun k _ j => transferWith_mono U (fun k r => by linarith [hfl (U.skeleton.outputClass k)]) k j)
    (by positivity) (fun k hk => ?_) (fun k hk j hj => ?_) (fun k hk => ?_) htn hw hW
  · exact (transferWith_row U hS0 k fun r hr => ⟨add_nonneg (refocus_nonneg U n k r) (hfl _), hS k hk r hr⟩).trans
      (mul_le_mul_of_nonneg_right (hNN k hk) hS0)
  · by_contra hne
    refine hj.ne' (sum_eq_zero fun r hr => ?_)
    split
    · rename_i hjr
      exact (hne ((U.causal r j hjr).2.trans (opp_classes U (U.mem_partners.mp hr)).1)).elim
    · rfl
  · have e : ∀ j, floorSpan U fl n k j - transfer U n k j =
        transferWith U (fun k _ => fl (U.skeleton.outputClass k)) k j := fun j => by
      rw [floorSpan, transfer, transferWith_sub U (U.refocusSum n)]
      exact congrArg (fun s => transferWith U s k j) (funext fun k => funext fun r => by ring)
    refine (sum_congr rfl fun j _ => e j).trans_le ?_
    exact (transferWith_row U (hfl _) k fun r _ => ⟨hfl _, le_rfl⟩).trans
      (mul_le_mul_of_nonneg_right (hNN k hk) (hfl _))

/-- Lemma 3.1a (12): at a return the Stein-weighted floor budget stays within a program constant of the floor. -/
theorem floorSpan_return {k t : ℕ} (ht : U.Opp t k) (hk : k ≤ N)
    (hγ : U.edgeRatio k n * fl (U.skeleton.inputClass k) = fl (U.skeleton.outputClass k)) :
    U.edgeRatio k n * wbudget (floorSpan U fl n) k t (touched U k) ≤ U.refocusSum n k t +
      (k * k * k * (1 + k * k * S) ^ (2 * k)) * fl (U.skeleton.outputClass k) := by
  have h := floorSpan_budget (N := k) n hfl hS0 (fun k' hk' => hS k' (hk'.trans hk)) ht.1.le
    (w := touched U k) (W := 1) (fun j => (touched_bounds U k j).1) fun j => (touched_bounds U k j).2
  rw [(opp_classes U ht).2] at h
  have hb : U.edgeRatio k n * wbudget (transfer U n) k t (touched U k) = U.refocusSum n k t := budget_close ht n
  calc U.edgeRatio k n * wbudget (floorSpan U fl n) k t (touched U k)
      ≤ U.edgeRatio k n * (wbudget (transfer U n) k t (touched U k) +
        k * 1 * (k * k * fl (U.skeleton.inputClass k)) * (1 + k * k * S) ^ (2 * k)) :=
        mul_le_mul_of_nonneg_left h (U.edgeRatio_pos k n).le
    _ = U.refocusSum n k t + (k * k * k * (1 + k * k * S) ^ (2 * k)) * (U.edgeRatio k n * fl (U.skeleton.inputClass k)) := by
        rw [← hb]
        ring
    _ = _ := by rw [hγ]

end Floor

end Instance

end TensorEngine.DyckTracking
