/- Nondegeneracy witness of the training dynamics: the base program of `trainSpec` with DETERMINISTIC orthogonal inputs to
   Q, K, V (x_p(c) = √dh [c = p], mean square 1, so the stream Gram is exactly the identity) and the constant readout
   r = 1 into W_O^T (the unused stream vectors are fed by dh x dh matrices on the basis input √dh e_0, so that every
   matrix has input block size dh). Every block row (the stream vectors of the unused embeddings, q_p, k_p, v_p, u = W_O^T r) is then
   EXACTLY iid N(0, 1) across the m heads and the coordinates at every width, so the master theorem's limit is a
   Gaussian expectation over one head and the training moments' limits can be evaluated. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.Train
import TensorEngine.Proofs.Blocks.AttnWitness

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

/-- Normalised sums over pairwise disjoint index sets of an iid N(0, 1) family, each normalised by its own size, are
    iid N(0, 1). -/
theorem map_sel_sum_var {A ι : Type*} [Fintype A] [DecidableEq A] [Fintype ι] [DecidableEq ι]
    (T : ι → Finset A) (hpos : ∀ i, 0 < (T i).card) (hdisj : ∀ i i', i ≠ i' → Disjoint (T i) (T i')) :
    (stdG A).map (fun (x : A → ℝ) (i : ι) => (∑ a ∈ T i, x a) / Real.sqrt (T i).card) = stdG ι := by
  let L : (A → ℝ) →ₗ[ℝ] (ι → ℝ) :=
    { toFun := fun x i => (∑ a ∈ T i, x a) / Real.sqrt (T i).card
      map_add' := fun x y => by
        funext i
        simp [Finset.sum_add_distrib, add_div]
      map_smul' := fun c x => by
        funext i
        simp [← Finset.mul_sum, mul_div_assoc] }
  have hcoef : ∀ i a, coefOf L i a = if a ∈ T i then 1 / Real.sqrt (T i).card else 0 := by
    intro i a
    simp only [coefOf, L, LinearMap.coe_mk, AddHom.coe_mk, Finset.sum_pi_single']
    split_ifs <;> simp
  have hsq : ∀ i, (1 / Real.sqrt (T i).card) * (1 / Real.sqrt (T i).card) = 1 / ((T i).card : ℝ) := by
    intro i
    rw [div_mul_div_comm, one_mul, Real.mul_self_sqrt (Nat.cast_nonneg _)]
  have horth : ∀ i i', ∑ a, coefOf L i a * coefOf L i' a = if i = i' then 1 else 0 := by
    intro i i'
    simp_rw [hcoef]
    by_cases h : i = i'
    · subst h
      simp only [if_true]
      have hmr : ((T i).card : ℝ) ≠ 0 := by have := hpos i; positivity
      calc ∑ a, (if a ∈ T i then 1 / Real.sqrt (T i).card else 0) * (if a ∈ T i then 1 / Real.sqrt (T i).card else 0)
          = ∑ a ∈ T i, (1 / Real.sqrt (T i).card) * (1 / Real.sqrt (T i).card) := by
            have : ∀ a, (if a ∈ T i then 1 / Real.sqrt (T i).card else 0) * (if a ∈ T i then 1 / Real.sqrt (T i).card else 0)
                = if a ∈ T i then (1 / Real.sqrt (T i).card) * (1 / Real.sqrt (T i).card) else 0 := fun a => by
              split_ifs <;> simp
            simp_rw [this]
            rw [Finset.sum_ite_mem, Finset.univ_inter]
        _ = 1 := by rw [Finset.sum_const, hsq, nsmul_eq_mul]; field_simp
    · rw [if_neg h]
      refine Finset.sum_eq_zero fun a _ => ?_
      by_cases ha : a ∈ T i
      · have : a ∉ T i' := fun ha' => Finset.disjoint_left.1 (hdisj i i' h) ha ha'
        simp [this]
      · simp [ha]
  exact map_linear_orthonormal L horth

/-- The witness program: the layout of `trainSpec` (x_p, q_p, k_p, v_p, W_O^T r), all matrices dh x dh, the stream
    vectors fed by the basis input √dh e_0 and Q, K, V by x_p(c) = √dh [c = p]. -/
abbrev trainWit (S dh : ℕ) (hdh : 0 < dh) : Spec dh :=
  Spec.mk' (S + 4) (fun _ => dh) (fun _ => dh) (hMat S) (fun k => decide (k = 4 * S)) (fun _ => 1)
    (fun k _ _ b => if k < 4 * S then (if (b : ℕ) = k % S ∧ S ≤ k ∨ (b : ℕ) = 0 ∧ k < S then Real.sqrt dh else 0)
      else if k = 4 * S then 1 else 0)
    (fun _ _ _ => 0) hdh (fun _ => le_rfl) (fun _ => le_rfl)

lemma trainWit_blockPL (S dh : ℕ) (hdh : 0 < dh) : BlockPL (trainWit S dh hdh) := by
  intro k
  refine ⟨fun b => ?_, ⟨0, 0, pl_const 0⟩⟩
  show PLx (fun v : Fin (k + k * dh) → ℝ => if k < 4 * S then
    (if (b : ℕ) = k % S ∧ S ≤ k ∨ (b : ℕ) = 0 ∧ k < S then Real.sqrt dh else 0) else if k = 4 * S then 1 else 0)
  split_ifs <;> exact PLx.const _

lemma trainWit_momentFree (S dh : ℕ) (hdh : 0 < dh) : BlockMomentFree (trainWit S dh hdh) := by
  intro k m m' u b
  rfl

/-- The input column channel of vector t < 4 S: 0 for the stream, the position t % S for Q, K, V. -/
def twCol (S t : ℕ) : ℕ := if t < S then 0 else t % S

lemma hMat_val (S k : ℕ) : (hMat S k : ℕ) = if k < S then k else if k < 2 * S then S else if k < 3 * S then S + 1
    else if k < 4 * S then S + 2 else S + 3 := by
  unfold hMat
  split_ifs <;> rfl

lemma twKey_inj (S : ℕ) (hS : 0 < S) {t t' : ℕ} (ht : t < 4 * S) (ht' : t' < 4 * S)
    (hm : (hMat S t : ℕ) = hMat S t') (hc : twCol S t = twCol S t') : t = t' := by
  rw [hMat_val, hMat_val] at hm
  unfold twCol at hc
  have hmod : ∀ x, (S ≤ x → x < 2 * S → x % S = x - S) ∧ (2 * S ≤ x → x < 3 * S → x % S = x - 2 * S) ∧
      (3 * S ≤ x → x < 4 * S → x % S = x - 3 * S) := fun x => by
    refine ⟨fun h1 h2 => ?_, fun h1 h2 => ?_, fun h1 h2 => ?_⟩
    · rw [Nat.mod_eq_sub_mod h1, Nat.mod_eq_of_lt (by omega)]
    · rw [Nat.mod_eq_sub_mod (by omega : S ≤ x), Nat.mod_eq_sub_mod (by omega : S ≤ x - S),
        Nat.mod_eq_of_lt (by omega)]
      omega
    · rw [Nat.mod_eq_sub_mod (by omega : S ≤ x), Nat.mod_eq_sub_mod (by omega : S ≤ x - S),
        Nat.mod_eq_sub_mod (by omega : S ≤ x - S - S), Nat.mod_eq_of_lt (by omega)]
      omega
  obtain ⟨a1, a2, a3⟩ := hmod t
  obtain ⟨b1, b2, b3⟩ := hmod t'
  split_ifs at hm hc <;> omega

/-- The matrix W_O of the programs. -/
def twO (S : ℕ) : Fin (S + 4) := ⟨S + 3, by omega⟩

lemma hMat_four (S : ℕ) : hMat S (4 * S) = twO S := by
  apply Fin.ext
  rw [hMat_val]
  show _ = S + 3
  split_ifs <;> first | rfl | omega

/-- At zero scores the weights of the last query are uniform over the S visible keys. -/
lemma causal_zero_last (S dh : ℕ) (hS : 0 < S) (τ : ℝ) (q : Fin S) :
    Ops.causalSoftmax (Ops.contract τ (fun (_ : Fin S) (_ : Fin dh) => (0 : ℝ)) (fun (_ : Fin S) (_ : Fin dh) => (0 : ℝ)))
        q ⟨S - 1, by omega⟩ = if q = ⟨S - 1, by omega⟩ then 1 / (S : ℝ) else 0 := by
  have hs : Ops.contract τ (fun (_ : Fin S) (_ : Fin dh) => (0 : ℝ)) (fun (_ : Fin S) (_ : Fin dh) => (0 : ℝ)) q
      = fun _ => (0 : ℝ) := by
    funext k
    rw [Ops.contract_apply]
    simp
  simp only [Ops.causalSoftmax]
  rw [hs, Ops.causalSoftmaxRow_eq]
  by_cases hq : q = ⟨S - 1, by omega⟩
  · subst hq
    have hsum : ∑ j : Fin S, (if j ≤ (⟨S - 1, by omega⟩ : Fin S) then (1 : ℝ) else 0) = S := by
      have : ∀ j : Fin S, j ≤ (⟨S - 1, by omega⟩ : Fin S) := fun j => by
        rw [Fin.le_def]
        have := j.isLt
        simp only
        omega
      simp [this]
    simp only [le_refl, if_true, Real.exp_zero, hsum]
  · have : ¬ (⟨S - 1, by omega⟩ : Fin S) ≤ q := by
      intro h
      apply hq
      apply Fin.ext
      have := q.isLt
      rw [Fin.le_def] at h
      simp only at h ⊢
      omega
    simp [this, hq]

lemma twCol_lt (S dh : ℕ) (hS : 0 < S) (hSd : S ≤ dh) (t : ℕ) : twCol S t < dh := by
  unfold twCol
  split_ifs with h
  · omega
  · exact (Nat.mod_lt _ hS).trans_le hSd

/-- The input column channel as a channel of the input block. -/
def twColF (S dh : ℕ) (hS : 0 < S) (hSd : S ≤ dh) (t : ℕ) : Fin dh := ⟨twCol S t, twCol_lt S dh hS hSd t⟩

section Rows

variable (S dh : ℕ) (hdh : 0 < dh) (hS : 0 < S) (hSd : S ≤ dh)
include hS hSd

/-- Vector t < 4 S of the witness at head j, channel b: a normalised sum of m weights of its row of its matrix. -/
lemma twit_row (m : ℕ) (hm : 0 < m) (W : DIdx (trainWit S dh hdh) m → ℝ) {t : ℕ} (ht : t < 4 * S) (j : Fin m) (b : Fin dh) :
    bvars (trainWit S dh hdh) m W (4 * S + 1) j ⟨t, by omega⟩ b
      = (∑ j' : Fin m, W ⟨hMat S t, finProdFinEquiv (j, b), finProdFinEquiv (j', twColF S dh hS hSd t)⟩)
        / Real.sqrt m := by
  rw [bvars_col _ m W (by omega : t < 4 * S + 1) j]
  unfold bnext
  have hdec : decide (t = 4 * S) = false := by
    simp only [decide_eq_false_iff_not]
    omega
  simp only [hdec, Bool.false_eq_true, if_false]
  unfold readOut
  rw [dif_pos b.isLt, Ops.linear_apply, sum_flat, Finset.sum_mul]
  have hx : ∀ (j' : Fin m) (b' : Fin dh),
      flatIn (D := dh) m dh (binp (trainWit S dh hdh) m (bvars (trainWit S dh hdh) m W t))
        (finProdFinEquiv (j', b')) = if (b' : ℕ) = twCol S t then Real.sqrt dh else 0 := by
    intro j' b'
    rw [flatIn_flat le_rfl]
    show 1 * (if t < 4 * S then (if ((Fin.castLE le_rfl b' : Fin dh) : ℕ) = t % S ∧ S ≤ t ∨
      ((Fin.castLE le_rfl b' : Fin dh) : ℕ) = 0 ∧ t < S then Real.sqrt dh else 0) else _) = _
    rw [one_mul]
    simp only [ht, if_true, Fin.coe_castLE, twCol]
    by_cases h1 : t < S
    · have h2 : ¬ S ≤ t := not_le.2 h1
      simp [h1, h2]
    · have : S ≤ t := not_lt.1 h1
      simp [h1, this]
  simp_rw [hx]
  have hs : ∀ j' : Fin m, ∑ b' : Fin dh,
      wblk W (hMat S t) (finProdFinEquiv (j, ⟨b, b.isLt⟩)) (finProdFinEquiv (j', b'))
        * (if (b' : ℕ) = twCol S t then Real.sqrt dh else 0)
      = W ⟨hMat S t, finProdFinEquiv (j, b), finProdFinEquiv (j', twColF S dh hS hSd t)⟩ * Real.sqrt dh := by
    intro j'
    rw [Finset.sum_eq_single (twColF S dh hS hSd t)]
    · simp [wblk, twColF]
    · intro b' _ hb'
      have : (b' : ℕ) ≠ twCol S t := fun h => hb' (Fin.ext h)
      simp [this]
    · intro h
      exact absurd (Finset.mem_univ _) h
  simp_rw [hs]
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hdh' : (0 : ℝ) < dh := Nat.cast_pos.2 hdh
  calc _ = (∑ i : Fin m, W ⟨hMat S t, finProdFinEquiv (j, b), finProdFinEquiv (i, twColF S dh hS hSd t)⟩)
        * (Real.sqrt dh * (1 / Real.sqrt ((m * dh : ℕ) : ℝ))) := by
        simp only [Finset.sum_mul, mul_assoc]
    _ = _ := by
        push_cast
        rw [Real.sqrt_mul hm'.le]
        have h1 : 0 < Real.sqrt dh := Real.sqrt_pos.2 hdh'
        have h2 : 0 < Real.sqrt m := Real.sqrt_pos.2 hm'
        field_simp

/-- The vector W_O^T r of the witness at head j, channel b: the normalised sum of the m dh entries of column (j, b). -/
lemma twit_row_u (m : ℕ) (hm : 0 < m) (W : DIdx (trainWit S dh hdh) m → ℝ) (j : Fin m) (b : Fin dh) :
    bvars (trainWit S dh hdh) m W (4 * S + 1) j ⟨4 * S, by omega⟩ b
      = (∑ r : Fin (m * dh), W ⟨twO S, r, finProdFinEquiv (j, b)⟩) / Real.sqrt ((m * dh : ℕ) : ℝ) := by
  rw [bvars_col _ m W (by omega : 4 * S < 4 * S + 1) j]
  unfold bnext
  simp only [decide_true, if_true]
  unfold readOut
  have hx : ∀ i : Fin (m * dh),
      flatIn (D := dh) m dh (binp (trainWit S dh hdh) m (bvars (trainWit S dh hdh) m W (4 * S))) i = 1 := by
    intro i
    unfold flatIn
    rw [dif_pos (finProdFinEquiv.symm i).2.isLt]
    show 1 * (if 4 * S < 4 * S then _ else if 4 * S = 4 * S then 1 else 0) = 1
    simp
  rw [dif_pos b.isLt, Ops.linearT_apply]
  rw [hMat_four S] 
  simp only [hx, mul_one, wblk, div_eq_mul_inv, one_mul]

/-! ### The rows of the witness are an iid array -/

/-- The vector index (position in the layout) and channel of a flat row coordinate. -/
def twT (m : ℕ) (i : Fin m × Fin ((4 * S + 1) * dh)) : Finset (DIdx (trainWit S dh hdh) m) :=
  if h : ((finProdFinEquiv.symm i.2).1 : ℕ) < 4 * S then
    (Finset.univ : Finset (Fin m)).image (fun j' => ⟨hMat S (finProdFinEquiv.symm i.2).1,
      finProdFinEquiv (i.1, (finProdFinEquiv.symm i.2).2), finProdFinEquiv (j', twColF S dh hS hSd (finProdFinEquiv.symm i.2).1)⟩)
  else
    (Finset.univ : Finset (Fin (m * dh))).image (fun r => ⟨twO S, r, finProdFinEquiv (i.1, (finProdFinEquiv.symm i.2).2)⟩)

lemma twT_card_pos (m : ℕ) (hm : 0 < m) (i : Fin m × Fin ((4 * S + 1) * dh)) : 0 < (twT S dh hdh hS hSd m i).card := by
  unfold twT
  split_ifs
  · rw [Finset.card_pos]
    exact ⟨_, Finset.mem_image_of_mem _ (Finset.mem_univ ⟨0, hm⟩)⟩
  · rw [Finset.card_pos]
    exact ⟨_, Finset.mem_image_of_mem _ (Finset.mem_univ (⟨0, Nat.mul_pos hm hdh⟩ : Fin (m * dh)))⟩

lemma twT_mem (m : ℕ) (i : Fin m × Fin ((4 * S + 1) * dh)) (a : DIdx (trainWit S dh hdh) m)
    (ha : a ∈ twT S dh hdh hS hSd m i) :
    (((finProdFinEquiv.symm i.2).1 : ℕ) < 4 * S ∧ ∃ j' : Fin m, a = ⟨hMat S (finProdFinEquiv.symm i.2).1,
      finProdFinEquiv (i.1, (finProdFinEquiv.symm i.2).2),
      finProdFinEquiv (j', twColF S dh hS hSd (finProdFinEquiv.symm i.2).1)⟩) ∨
    (¬ ((finProdFinEquiv.symm i.2).1 : ℕ) < 4 * S ∧ ∃ r : Fin (m * dh),
      a = ⟨twO S, r, finProdFinEquiv (i.1, (finProdFinEquiv.symm i.2).2)⟩) := by
  unfold twT at ha
  split_ifs at ha with h
  · obtain ⟨j', _, hj⟩ := Finset.mem_image.1 ha
    exact Or.inl ⟨h, j', hj.symm⟩
  · obtain ⟨r, _, hr⟩ := Finset.mem_image.1 ha
    exact Or.inr ⟨h, r, hr.symm⟩

lemma twT_disjoint (m : ℕ) (i i' : Fin m × Fin ((4 * S + 1) * dh)) (h : i ≠ i') :
    Disjoint (twT S dh hdh hS hSd m i) (twT S dh hdh hS hSd m i') := by
  rw [Finset.disjoint_left]
  intro a ha ha'
  -- reconstruct i from (head, vector, channel)
  have hi : ∀ (x y : Fin m × Fin ((4 * S + 1) * dh)), x.1 = y.1 →
      (finProdFinEquiv.symm x.2).1 = (finProdFinEquiv.symm y.2).1 →
      (finProdFinEquiv.symm x.2).2 = (finProdFinEquiv.symm y.2).2 → x = y := by
    intro x y h1 h2 h3
    refine Prod.ext h1 ?_
    apply finProdFinEquiv.symm.injective
    exact Prod.ext h2 h3
  rcases twT_mem S dh hdh hS hSd m i a ha with ⟨h1, j1, e1⟩ | ⟨h1, r1, e1⟩ <;>
    rcases twT_mem S dh hdh hS hSd m i' a ha' with ⟨h2, j2, e2⟩ | ⟨h2, r2, e2⟩
  · rw [e1] at e2
    simp only [Sigma.mk.inj_iff, heq_eq_eq, Prod.mk.injEq, EmbeddingLike.apply_eq_iff_eq] at e2
    obtain ⟨hmat, ⟨hj, hb⟩, ⟨_, hc⟩⟩ := e2
    have ht : ((finProdFinEquiv.symm i.2).1 : ℕ) = (finProdFinEquiv.symm i'.2).1 :=
      twKey_inj S hS h1 h2 (congrArg Fin.val hmat) (congrArg Fin.val hc)
    exact h (hi i i' hj (Fin.ext ht) hb)
  · rw [e1] at e2
    simp only [Sigma.mk.inj_iff] at e2
    have := congrArg Fin.val e2.1
    rw [hMat_val] at this
    simp only [twO] at this
    split_ifs at this <;> omega
  · rw [e1] at e2
    simp only [Sigma.mk.inj_iff] at e2
    have := congrArg Fin.val e2.1
    rw [hMat_val] at this
    simp only [twO] at this
    split_ifs at this <;> omega
  · rw [e1] at e2
    simp only [Sigma.mk.inj_iff, heq_eq_eq, Prod.mk.injEq, EmbeddingLike.apply_eq_iff_eq] at e2
    obtain ⟨_, ⟨_, hj, hb⟩⟩ := e2
    refine h (hi i i' hj ?_ hb)
    apply Fin.ext
    have := (finProdFinEquiv.symm i.2).1.isLt
    have := (finProdFinEquiv.symm i'.2).1.isLt
    omega

/-- The row array of the witness: row j (head j), coordinate (vector, channel). -/
def twRows (m : ℕ) (W : DIdx (trainWit S dh hdh) m → ℝ) : Fin m → Fin ((4 * S + 1) * dh) → ℝ :=
  fun j q => (∑ a ∈ twT S dh hdh hS hSd m (j, q), W a) / Real.sqrt (twT S dh hdh hS hSd m (j, q)).card

lemma measurable_twRows (m : ℕ) : Measurable (twRows S dh hdh hS hSd m) :=
  measurable_pi_iff.2 fun j => measurable_pi_iff.2 fun q =>
    (Finset.measurable_sum _ fun a _ => measurable_pi_apply a).div_const _

theorem twRows_law (m : ℕ) (hm : 0 < m) :
    (denseLaw (trainWit S dh hdh) m).map (twRows S dh hdh hS hSd m) = Limits.weightLaw m ((4 * S + 1) * dh) := by
  have h1 := map_sel_sum_var (A := DIdx (trainWit S dh hdh) m) (ι := Fin m × Fin ((4 * S + 1) * dh))
    (twT S dh hdh hS hSd m) (twT_card_pos S dh hdh hS hSd m hm) (twT_disjoint S dh hdh hS hSd m)
  have hflat : Measurable (fun (x : DIdx (trainWit S dh hdh) m → ℝ) (i : Fin m × Fin ((4 * S + 1) * dh)) =>
      (∑ a ∈ twT S dh hdh hS hSd m i, x a) / Real.sqrt (twT S dh hdh hS hSd m i).card) :=
    measurable_pi_iff.2 fun i => (Finset.measurable_sum _ fun a _ => measurable_pi_apply a).div_const _
  have hcurry : Measurable (fun (x : Fin m × Fin ((4 * S + 1) * dh) → ℝ) (i : Fin m) (l : Fin ((4 * S + 1) * dh)) => x (i, l)) :=
    measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun l => measurable_pi_apply _
  have e : twRows S dh hdh hS hSd m = (fun (x : Fin m × Fin ((4 * S + 1) * dh) → ℝ) (i : Fin m) (l : Fin ((4 * S + 1) * dh)) => x (i, l)) ∘
      (fun (x : DIdx (trainWit S dh hdh) m → ℝ) (i : Fin m × Fin ((4 * S + 1) * dh)) =>
        (∑ a ∈ twT S dh hdh hS hSd m i, x a) / Real.sqrt (twT S dh hdh hS hSd m i).card) := rfl
  rw [e, ← Measure.map_map hcurry hflat]
  have hd : denseLaw (trainWit S dh hdh) m = stdG (DIdx (trainWit S dh hdh) m) := rfl
  rw [hd, h1, stdG_nested]

lemma twT_card_fwd (m : ℕ) (j : Fin m) (t : Fin (4 * S + 1)) (b : Fin dh) (ht : (t : ℕ) < 4 * S) :
    (twT S dh hdh hS hSd m (j, finProdFinEquiv (t, b))).card = m := by
  unfold twT
  simp only [Equiv.symm_apply_apply, dif_pos ht]
  rw [Finset.card_image_of_injective _ (fun a b h => by
    simp only [Sigma.mk.inj_iff, heq_eq_eq, Prod.mk.injEq, EmbeddingLike.apply_eq_iff_eq] at h
    exact h.2.2.1)]
  simp

lemma twT_card_u (m : ℕ) (j : Fin m) (t : Fin (4 * S + 1)) (b : Fin dh) (ht : ¬ (t : ℕ) < 4 * S) :
    (twT S dh hdh hS hSd m (j, finProdFinEquiv (t, b))).card = m * dh := by
  unfold twT
  simp only [Equiv.symm_apply_apply, dif_neg ht]
  rw [Finset.card_image_of_injective _ (fun a b h => by
    simp only [Sigma.mk.inj_iff, heq_eq_eq, Prod.mk.injEq] at h
    exact h.2.1)]
  simp

/-- The block rows of the witness are the coordinates of the iid array. -/
lemma twit_bvars (m : ℕ) (hm : 0 < m) (W : DIdx (trainWit S dh hdh) m → ℝ) (j : Fin m) (t : Fin (4 * S + 1)) (b : Fin dh) :
    bvars (trainWit S dh hdh) m W (4 * S + 1) j t b = twRows S dh hdh hS hSd m W j (finProdFinEquiv (t, b)) := by
  unfold twRows
  by_cases ht : (t : ℕ) < 4 * S
  · rw [twT_card_fwd S dh hdh hS hSd m j t b ht]
    have := twit_row S dh hdh hS hSd m hm W ht j b
    simp only [Fin.eta] at this
    rw [this]
    congr 1
    unfold twT
    simp only [Equiv.symm_apply_apply, dif_pos ht]
    rw [Finset.sum_image (fun a _ b _ h => by
      simp only [Sigma.mk.inj_iff, heq_eq_eq, Prod.mk.injEq, EmbeddingLike.apply_eq_iff_eq] at h
      exact h.2.2.1)]
  · have h4 : (t : ℕ) = 4 * S := by omega
    have ht' : t = ⟨4 * S, Nat.lt_succ_self _⟩ := Fin.ext h4
    subst ht'
    rw [twT_card_u S dh hdh hS hSd m j _ b ht, twit_row_u S dh hdh hS hSd m hm W j b]
    congr 1
    unfold twT
    simp only [Equiv.symm_apply_apply, dif_neg ht]
    rw [Finset.sum_image (fun a _ b _ h => by
      simp only [Sigma.mk.inj_iff, heq_eq_eq, Prod.mk.injEq] at h
      exact h.2.1)]

/-- The head average of a test function of the witness is the row average of the iid array. -/
lemma twit_avg (m : ℕ) (hm : 0 < m) (W : DIdx (trainWit S dh hdh) m → ℝ)
    (f : (Fin (4 * S + 1) → Fin dh → ℝ) → ℝ) :
    (∑ j, f (bvars (trainWit S dh hdh) m W (4 * S + 1) j)) / m
      = (∑ j, blockFlat f (twRows S dh hdh hS hSd m W j)) / m := by
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  unfold blockFlat
  congr 1
  funext t b
  exact twit_bvars S dh hdh hS hSd m hm W j t b

/-- The head average converges (in probability) to the Gaussian expectation over one head's row. -/
theorem twit_cvp (f : (Fin (4 * S + 1) → Fin dh → ℝ) → ℝ)
    (hf : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (blockFlat f) L p) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun m => denseLaw (trainWit S dh hdh) m
      {W | ε ≤ |(∑ j, f (bvars (trainWit S dh hdh) m W (4 * S + 1) j)) / m
        - ∫ ξ, blockFlat f ξ ∂(stdPi ((4 * S + 1) * dh))|}) atTop (𝓝 0) := by
  obtain ⟨L, p, hf⟩ := hf
  have hl := lln_rows hf ε hε
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hl
    (Eventually.of_forall fun n => zero_le) ?_
  filter_upwards [eventually_gt_atTop 0] with m hm
  have := Measure.le_map_apply (μ := denseLaw (trainWit S dh hdh) m) (measurable_twRows S dh hdh hS hSd m).aemeasurable
    {E : Fin m → Fin ((4 * S + 1) * dh) → ℝ | ε ≤ |(∑ i, blockFlat f (E i)) / m - ∫ ξ, blockFlat f ξ ∂(stdPi ((4 * S + 1) * dh))|}
  rw [twRows_law S dh hdh hS hSd m hm] at this
  refine le_trans (le_of_eq ?_) this
  congr 1
  ext W
  simp only [Set.mem_setOf_eq, Set.mem_preimage]
  rw [twit_avg S dh hdh hS hSd m hm W f]

/-- **The master theorem's limit of the witness is the Gaussian expectation over one head's row.** -/
theorem twit_blockLimit (f : (Fin (4 * S + 1) → Fin dh → ℝ) → ℝ)
    (hf : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (blockFlat f) L p) :
    blockLimit (trainWit S dh hdh) (4 * S + 1) f = ∫ ξ, blockFlat f ξ ∂(stdPi ((4 * S + 1) * dh)) := by
  haveI : ∀ m, IsProbabilityMeasure (denseLaw (trainWit S dh hdh) m) := fun m => denseLaw_prob _ m
  refine prob_limit_unique (fun m => denseLaw (trainWit S dh hdh) m)
    (fun m W => (∑ j, f (bvars (trainWit S dh hdh) m W (4 * S + 1) j)) / m) ?_
    (fun ε hε => twit_cvp S dh hdh hS hSd f hf ε hε)
  intro ε hε
  exact block_master_free (trainWit S dh hdh) (trainWit_blockPL S dh hdh) (trainWit_momentFree S dh hdh) (4 * S + 1) f hf ε hε

end Rows

/-! ### The first step changes the value vectors: a nonzero limit -/

section Step

variable {S dh : ℕ} (hdh : 0 < dh) (hS : 0 < S)
variable (T : ℕ) (τ η : ℝ) (ys : Fin S → ℝ)

/-- The one-step change of the value of the last position at channel 0, squared. -/
def twStat : JV S dh T → ℝ := fun v =>
  ((stateAt S dh T τ η ys v 1).vv ⟨S - 1, by omega⟩ ⟨0, hdh⟩ - (stateAt S dh T τ η ys v 0).vv ⟨S - 1, by omega⟩ ⟨0, hdh⟩) ^ 2

lemma plx_twStat : PLx (twStat (S := S) (dh := dh) hdh hS T τ η ys) := by
  obtain ⟨_, _, h1, _⟩ := plx_state S dh T τ η ys 1
  obtain ⟨_, _, h0, _⟩ := plx_state S dh T τ η ys 0
  have := ((h1 ⟨S - 1, by omega⟩ ⟨0, hdh⟩).add ((h0 ⟨S - 1, by omega⟩ ⟨0, hdh⟩).const_mul (-1)))
  have h2 := this.mul this
  unfold twStat
  convert h2 using 2 <;> ring

/-- The probe row array: all zero except the channel 0 of the vector W_O^T r. -/
def twV0 (S dh : ℕ) (hdh : 0 < dh) : Fin ((4 * S + 1) * dh) → ℝ :=
  fun q => if q = finProdFinEquiv ((⟨4 * S, Nat.lt_succ_self _⟩ : Fin (4 * S + 1)), (⟨0, hdh⟩ : Fin dh)) then 1 else 0

lemma rv_probe {S dh T : ℕ} (hdh : 0 < dh) (μ : Fin (momN S T) → ℝ) (t c : ℕ) :
    rv (Fin.append μ (twV0 S dh hdh)) t c = if t = 4 * S ∧ c = 0 then 1 else 0 := by
  unfold rv
  by_cases h : t < 4 * S + 1 ∧ c < dh
  · simp only [dif_pos h, Fin.append_right, twV0]
    by_cases h2 : t = 4 * S ∧ c = 0
    · obtain ⟨rfl, rfl⟩ := h2
      simp
    · rw [if_neg h2, if_neg]
      intro he
      apply h2
      have := finProdFinEquiv.injective he
      simp only [Prod.mk.injEq, Fin.mk.injEq] at this
      exact this
  · simp only [dif_neg h]
    rw [if_neg]
    intro h2
    apply h
    obtain ⟨rfl, rfl⟩ := h2
    exact ⟨Nat.lt_succ_self _, hdh⟩

lemma twStat_at (μ : Fin (momN S T) → ℝ) (hG : ∀ p p', μ (idxG p p') = if p = p' then 1 else 0) :
    twStat hdh hS T τ η ys (Fin.append μ (twV0 S dh hdh))
      = (η * (μ (idxF (⟨0, Nat.succ_pos T⟩ : Fin (T + 1)) ⟨S - 1, by omega⟩) - ys ⟨S - 1, by omega⟩) / S) ^ 2 := by
  set v : JV S dh T := Fin.append μ (twV0 S dh hdh) with hv
  have hrv : ∀ t c : ℕ, rv v t c = if t = 4 * S ∧ c = 0 then 1 else 0 := rv_probe hdh μ
  have hgm : ∀ p p' : Fin S, gm v p p' = if p = p' then 1 else 0 := fun p p' => by
    unfold gm
    rw [hv, Fin.append_left]
    exact hG p p'
  have hfm : ∀ p : Fin S, fm v 0 p = μ (idxF (⟨0, Nat.succ_pos T⟩ : Fin (T + 1)) p) := fun p => by
    unfold fm
    rw [dif_pos (Nat.succ_pos T), hv, Fin.append_left]
  unfold twStat
  simp only [stateAt]
  have hq0 : (fun (p : Fin S) (c : Fin dh) => rv v (S + (p : ℕ)) (c : ℕ)) = fun _ _ => (0 : ℝ) := by
    funext p c
    rw [hrv, if_neg]
    rintro ⟨h, _⟩
    have := p.isLt
    omega
  have hk0 : (fun (p : Fin S) (c : Fin dh) => rv v (2 * S + (p : ℕ)) (c : ℕ)) = fun _ _ => (0 : ℝ) := by
    funext p c
    rw [hrv, if_neg]
    rintro ⟨h, _⟩
    have := p.isLt
    omega
  have hv0 : (fun (p : Fin S) (c : Fin dh) => rv v (3 * S + (p : ℕ)) (c : ℕ)) = fun _ _ => (0 : ℝ) := by
    funext p c
    rw [hrv, if_neg]
    rintro ⟨h, _⟩
    have := p.isLt
    omega
  have hvv : rv v (3 * S + (S - 1)) 0 = 0 := by
    rw [hrv, if_neg]
    rintro ⟨h, _⟩
    omega
  have hu : rv v (4 * S) 0 = 1 := by
    rw [hrv, if_pos ⟨rfl, rfl⟩]
  rw [hq0, hk0, hv0, hvv]
  have hsum : ∑ p : Fin S, headDV S dh τ (fun _ _ => (0 : ℝ)) (fun _ _ => (0 : ℝ)) (fun _ _ => (0 : ℝ))
      (fun p c => (fm v 0 p - ys p) * rv v (4 * S) (c : ℕ)) p ⟨0, hdh⟩ * gm v p ⟨S - 1, by omega⟩
      = (fm v 0 ⟨S - 1, by omega⟩ - ys ⟨S - 1, by omega⟩) / S := by
    rw [Finset.sum_eq_single (⟨S - 1, by omega⟩ : Fin S)]
    · rw [hgm, if_pos rfl, mul_one]
      unfold headDV
      rw [Ops.attendBackV_apply, Finset.sum_eq_single (⟨S - 1, by omega⟩ : Fin S)]
      · rw [causal_zero_last S dh hS, if_pos rfl]
        simp only [Nat.cast_zero, hu, mul_one, mul_one_div]
      · intro q _ hq
        rw [causal_zero_last S dh hS, if_neg hq, mul_zero]
      · intro h
        exact absurd (Finset.mem_univ _) h
    · intro p _ hp
      rw [hgm, if_neg hp, mul_zero]
    · intro h
      exact absurd (Finset.mem_univ _) h
  rw [hsum, hfm]
  ring

/-- The identity stream Gram (the deterministic orthogonal stream of the witness). -/
def twGram (S : ℕ) : Fin S → Fin S → ℝ := fun p p' => if p = p' then 1 else 0

/-- The limit moments after one step of the witness. -/
def twMom1 (S dh : ℕ) (hdh : 0 < dh) (T : ℕ) (τ η : ℝ) (ys : Fin S → ℝ) : Fin (momN S T) → ℝ :=
  momLim (trainWit S dh hdh) (4 * S + 1) (momN S T) (trPsi S dh T τ η ys) (trMom0 S T (twGram S)) 1

/-- The limit of the witness statistic: a Gaussian expectation over one head's row at the limit moments. -/
def twLimit (S dh : ℕ) (hdh : 0 < dh) (hS : 0 < S) (T : ℕ) (τ η : ℝ) (ys : Fin S → ℝ) : ℝ :=
  blockLimit (trainWit S dh hdh) (4 * S + 1) (fun r => twStat hdh hS T τ η ys (joint (twMom1 S dh hdh T τ η ys) r))

lemma bcvp_const {Sp : Spec dh} (c : ℝ) : BCvP Sp (fun _ _ => c) c := by
  intro ε hε
  simpa [abs_zero, not_le.2 hε] using tendsto_const_nhds

variable (hSd : S ≤ dh)

include hSd in
/-- **Nondegenerate trained limit.** One SGD step with learning rate η n on the witness (deterministic orthogonal stream
    with identity Gram): the head average of the squared change of the last position's value vector (channel 0)
    converges in probability to `twLimit`, which is STRICTLY POSITIVE whenever η ≠ 0 and the loss gradient at the
    last position is nonzero in the limit (the limit output f*_(S-1) is not the target). So the value matrices learn at
    Theta(1) after one step at fixed head_dim and H = m. -/
theorem twit_step_positive (hη : η ≠ 0)
    (hℓ : twMom1 S dh hdh T τ η ys (idxF (⟨0, Nat.succ_pos T⟩ : Fin (T + 1)) ⟨S - 1, by omega⟩) ≠ ys ⟨S - 1, by omega⟩) :
    0 < twLimit S dh hdh hS T τ η ys ∧
    BCvP (trainWit S dh hdh) (fun m W => (∑ j, twStat hdh hS T τ η ys
        (joint (momSeq (trainWit S dh hdh) (4 * S + 1) (momN S T) (trPsi S dh T τ η ys)
          (fun m W => trMom0 S T (twGram S)) 1 m W) (bvars (trainWit S dh hdh) m W (4 * S + 1) j))) / m)
      (twLimit S dh hdh hS T τ η ys) := by
  have hG : ∀ p p', BCvP (trainWit S dh hdh) (fun (m : ℕ) (W : DIdx (trainWit S dh hdh) m → ℝ) => twGram S p p') (twGram S p p') :=
    fun p p' => bcvp_const _
  refine ⟨?_, train_stat (trainWit S dh hdh) (trainWit_blockPL S dh hdh) (trainWit_momentFree S dh hdh)
    (fun m W => twGram S) (twGram S) hG (plx_twStat hdh hS T τ η ys) 1⟩
  have hpl := pl_fix_moments (plx_twStat hdh hS T τ η ys) (K := 4 * S + 1) (D := dh) (twMom1 S dh hdh T τ η ys)
  unfold twLimit
  rw [twit_blockLimit S dh hdh hS hSd _ (by
    obtain ⟨L, p, h⟩ := hpl
    refine ⟨L, p, ?_⟩
    rw [blockFlat_joint]
    exact h), blockFlat_joint]
  have := openPos_stdPi ((4 * S + 1) * dh)
  have hc : Continuous (fun v : Fin ((4 * S + 1) * dh) → ℝ =>
      twStat hdh hS T τ η ys (Fin.append (twMom1 S dh hdh T τ η ys) v)) := by
    obtain ⟨L, p, h⟩ := hpl
    exact h.continuous
  have hi : Integrable (fun v : Fin ((4 * S + 1) * dh) → ℝ =>
      twStat hdh hS T τ η ys (Fin.append (twMom1 S dh hdh T τ η ys) v)) (stdPi ((4 * S + 1) * dh)) := by
    obtain ⟨L, p, h⟩ := hpl
    exact Limits.integrable_pi_gaussian h (fun _ => 1)
  have hG1 : ∀ p p', twMom1 S dh hdh T τ η ys (idxG p p') = if p = p' then 1 else 0 := fun p p' =>
    momLim_one_G (trainWit S dh hdh) (twGram S) p p'
  have hne : twStat hdh hS T τ η ys (Fin.append (twMom1 S dh hdh T τ η ys) (twV0 S dh hdh)) ≠ 0 := by
    rw [twStat_at hdh hS T τ η ys _ hG1]
    have h1 : (S : ℝ) ≠ 0 := by exact_mod_cast hS.ne'
    have h2 := sub_ne_zero.2 hℓ
    positivity
  exact integral_pos_of_integrable_nonneg_nonzero (μ := stdPi ((4 * S + 1) * dh)) (x := twV0 S dh hdh) hc hi
    (fun v => sq_nonneg _) hne

end Step

end TensorEngine.Blocks
