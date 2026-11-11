import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Blocks.TrainAllExec.Rows

/-! The executed step is the program's state. -/

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs

section Exec

variable {S dh : ℕ}

lemma ra_joint (μ : Fin (aN S) → ℝ) (r : Fin (aK S) → Fin dh → ℝ) (t : ℕ) (ht : t < aK S) (c : Fin dh) :
    ra (joint μ r) t c = r ⟨t, ht⟩ c := by
  unfold ra
  rw [dif_pos ⟨ht, c.isLt⟩]
  exact joint_natAdd μ r ⟨t, ht⟩ c

lemma mr_joint (μ : Fin (aN S) → ℝ) (r : Fin (aK S) → Fin dh → ℝ) (i : ℕ) (hi : i < aN S) :
    mr (joint μ r) i = μ ⟨i, hi⟩ := by
  unfold mr
  rw [dif_pos hi]
  exact joint_castAdd μ r _

/-- Block average of channel averages is the flat average. -/
lemma blk_avg {m : ℕ} (hm : 0 < m) (hdh : 0 < dh) (F : Fin (m * dh) → ℝ) :
    (∑ j : Fin m, (1 / (dh : ℝ)) * ∑ c : Fin dh, F (finProdFinEquiv (j, c))) / m
      = (∑ i, F i) / ((m * dh : ℕ) : ℝ) := by
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  have hd' : (dh : ℝ) ≠ 0 := by exact_mod_cast hdh.ne'
  rw [sum_hv, ← Finset.mul_sum]
  push_cast
  field_simp

variable (S dh) (τ η : ℝ) (ys : Fin S → ℝ) (hdh : 0 < dh) {m : ℕ} (Wd : DIdx (allSpec S dh τ hdh) m → ℝ)

/-- The executed initial and stepped weights. -/
abbrev aW1 : TWA S (m * dh) := aStep S dh m τ η ys (aW0 S dh τ hdh Wd)

/-- The executed moments: f⁰, the stream Gram, <r, r>_n, and (level 2) the cross Gram G⁰¹. -/
def aExMom (lvl : ℕ) (i : Fin (aN S)) : ℝ :=
  if h : (i : ℕ) < S then aF S dh m τ (aW0 S dh τ hdh Wd) ⟨i, h⟩
  else if h2 : (i : ℕ) < S + S * S then
    (∑ l, aX S dh m (aW0 S dh τ hdh Wd) ⟨((i : ℕ) - S) / S, (aG_lt h h2).1⟩ l
      * aX S dh m (aW0 S dh τ hdh Wd) ⟨((i : ℕ) - S) % S, (aG_lt h h2).2⟩ l) / ((m * dh : ℕ) : ℝ)
  else if h4 : (i : ℕ) = S + S * S then
    (∑ l, aRo S dh m (aW0 S dh τ hdh Wd) l * aRo S dh m (aW0 S dh τ hdh Wd) l) / ((m * dh : ℕ) : ℝ)
  else if h3 : 2 ≤ lvl then
    aG01 (τ := τ) (η := η) (ys := ys) (aW0 S dh τ hdh Wd)
      ⟨((i : ℕ) - (S + S * S + 1)) / S, (aG1_lt (by omega) i.isLt).1⟩
      ⟨((i : ℕ) - (S + S * S + 1)) % S, (aG1_lt (by omega) i.isLt).2⟩
  else 0

lemma aExMom_f (lvl : ℕ) (p : Fin S) : aExMom S dh τ η ys hdh Wd lvl ⟨p, by simp only [aN]; omega⟩
    = aF S dh m τ (aW0 S dh τ hdh Wd) p := by
  unfold aExMom
  rw [dif_pos p.isLt]

lemma aExMom_G1 (p' p : Fin S) : aExMom S dh τ η ys hdh Wd 2 ⟨iG1 S p' p, by
      simp only [aN, iG1]; have := p.isLt; have := p'.isLt; nlinarith⟩
    = aG01 (τ := τ) (η := η) (ys := ys) (aW0 S dh τ hdh Wd) p' p := by
  have hp := p.isLt
  have hp' := p'.isLt
  unfold aExMom
  simp only [iG1]
  rw [dif_neg (by omega), dif_neg (by nlinarith), dif_neg (by nlinarith), dif_pos le_rfl]
  have e : S + S * S + 1 + S * (p' : ℕ) + p - (S + S * S + 1) = S * p' + p := by omega
  congr 1
  · exact Fin.ext (by simp only [e]; exact (zB_div hp).1)
  · exact Fin.ext (by simp only [e]; exact (zB_div hp).2)

lemma aExMom_R (lvl : ℕ) : aExMom S dh τ η ys hdh Wd lvl ⟨iR S, by simp only [aN, iR]; omega⟩
    = (∑ l, aRo S dh m (aW0 S dh τ hdh Wd) l * aRo S dh m (aW0 S dh τ hdh Wd) l) / ((m * dh : ℕ) : ℝ) := by
  unfold aExMom
  simp only [iR]
  rw [dif_neg (by nlinarith [Nat.zero_le (S * S)]), dif_neg (by omega), dif_pos trivial]

/-- The executed adjoint identity with a trained readout: f_p = <W_Oᵀ r/√n, o_p>_n, as a block average. -/
lemma aF_eq (hm : 0 < m) (hd : 0 < dh) (W : TWA S (m * dh)) (p : Fin S) :
    aF S dh m τ W p = (∑ j : Fin m, (1 / (dh : ℝ)) * ∑ c : Fin dh,
      hv (aU S dh m W) j c * hv (aOut S dh m τ W p) j c) / m := by
  have e1 : (∑ i : Fin (m * dh), aRo S dh m W i * ((∑ l, W.O i l * aOut S dh m τ W p l) * cn dh m))
      = ∑ l : Fin (m * dh), aU S dh m W l * aOut S dh m τ W p l := by
    simp only [aU, Ops.linearT_apply, Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun i _ => by ring
  simp only [hv]
  rw [blk_avg hm hd (fun l => aU S dh m W l * aOut S dh m τ W p l)]
  simp only [aF, aY, Ops.linear_apply]
  rw [e1]
  ring

variable {S dh τ η ys hdh Wd}

lemma a0_eq (μ : Fin (aN S) → ℝ) (j : Fin m) :
    a0 S dh (joint μ (bvars (allSpec S dh τ hdh) m Wd (aK S) j)) = aState S dh m (aW0 S dh τ hdh Wd) j := by
  unfold a0 aState
  congr 1
  · funext p c
    rw [ra_joint _ _ _ (by simp only [aK, aZB, aNZ]; omega)]
    exact ar_x S dh τ hdh Wd p j c
  · funext p c
    rw [ra_joint _ _ _ (by simp only [aK, aZB, aNZ]; omega)]
    exact ar_q S dh τ hdh Wd p j c
  · funext p c
    rw [ra_joint _ _ _ (by simp only [aK, aZB, aNZ]; omega)]
    exact ar_k S dh τ hdh Wd p j c
  · funext p c
    rw [ra_joint _ _ _ (by simp only [aK, aZB, aNZ]; omega)]
    exact ar_v S dh τ hdh Wd p j c
  · funext c
    rw [ra_joint _ _ _ (by simp only [aK, aZB, aNZ]; omega)]
    exact ar_u S dh τ hdh Wd j c

lemma aLam_eq (μ : Fin (aN S) → ℝ) (hμ : ∀ p : Fin S, μ ⟨p, by simp only [aN]; omega⟩ = aF S dh m τ (aW0 S dh τ hdh Wd) p)
    (j : Fin m) (p : Fin S) :
    aLam S dh ys (joint μ (bvars (allSpec S dh τ hdh) m Wd (aK S) j)) p = aL S dh m τ ys (aW0 S dh τ hdh Wd) p := by
  unfold aLam aL
  rw [mr_joint _ _ _ (by simp only [aN]; omega), hμ]

lemma aComb_src (μ : Fin (aN S) → ℝ) (hμ : ∀ p : Fin S, μ ⟨p, by simp only [aN]; omega⟩ = aF S dh m τ (aW0 S dh τ hdh Wd) p)
    (j : Fin m) (p : Fin S) (c : Fin dh) :
    aComb S dh ys (joint μ (bvars (allSpec S dh τ hdh) m Wd (aK S) j)) (6 * S + 2) p c
      = aL S dh m τ ys (aW0 S dh τ hdh Wd) p * aSrcA (τ := τ) (aW0 S dh τ hdh Wd) p (finProdFinEquiv (j, c))
        + ∑ p'' : Fin S, aL S dh m τ ys (aW0 S dh τ hdh Wd) p''
          * (aSrcB (τ := τ) (aW0 S dh τ hdh Wd) p'' p (finProdFinEquiv (j, c))
            + aSrcC (τ := τ) (aW0 S dh τ hdh Wd) p'' p (finProdFinEquiv (j, c))) := by
  have hp := p.isLt
  unfold aComb
  simp only [aLam_eq μ hμ j]
  rw [ra_joint _ _ _ (by simp only [aK, aZB, aNZ]; omega), ar_A]
  congr 1
  refine Finset.sum_congr rfl fun p'' _ => ?_
  have hp'' := p''.isLt
  rw [ra_joint _ _ _ (by simp only [aK, aZB, aNZ, zB]; nlinarith), ra_joint _ _ _ (by simp only [aK, aZB, aNZ, zC]; nlinarith),
    ar_B, ar_C]

lemma aComb_Z (a : ℕ) (ha : a < 3) (μ : Fin (aN S) → ℝ)
    (hμ : ∀ p : Fin S, μ ⟨p, by simp only [aN]; omega⟩ = aF S dh m τ (aW0 S dh τ hdh Wd) p)
    (j : Fin m) (p : Fin S) (c : Fin dh) :
    aComb S dh ys (joint μ (bvars (allSpec S dh τ hdh) m Wd (aK S) j)) (aZB S + a * aNZ S) p c
      = aL S dh m τ ys (aW0 S dh τ hdh Wd) p * Ops.linear (cn dh m) (wblk Wd (⟨S + 1 + a, by omega⟩ : Fin (S + 5)))
          (aSrcA (τ := τ) (aW0 S dh τ hdh Wd) p) (finProdFinEquiv (j, c))
        + ∑ p'' : Fin S, aL S dh m τ ys (aW0 S dh τ hdh Wd) p''
          * (Ops.linear (cn dh m) (wblk Wd (⟨S + 1 + a, by omega⟩ : Fin (S + 5)))
              (aSrcB (τ := τ) (aW0 S dh τ hdh Wd) p'' p) (finProdFinEquiv (j, c))
            + Ops.linear (cn dh m) (wblk Wd (⟨S + 1 + a, by omega⟩ : Fin (S + 5)))
              (aSrcC (τ := τ) (aW0 S dh τ hdh Wd) p'' p) (finProdFinEquiv (j, c))) := by
  have hp := p.isLt
  have hN : aNZ S = S + 2 * (S * S) := rfl
  unfold aComb
  simp only [aLam_eq μ hμ j]
  rw [ra_joint _ _ _ (by simp only [aK]; interval_cases a <;> omega),
    ar_Z S dh τ hdh Wd a ha p (by omega) _ (fun j' b => ar_A S dh τ hdh Wd p j' b)]
  congr 1
  refine Finset.sum_congr rfl fun p'' _ => ?_
  have hp'' := p''.isLt
  have hb : S * (p'' : ℕ) + p < S * S := by nlinarith
  rw [ra_joint _ _ _ (by simp only [aK, zB]; interval_cases a <;> omega),
    ra_joint _ _ _ (by simp only [aK, zC]; interval_cases a <;> omega),
    ar_Z S dh τ hdh Wd a ha (zB S p'' p) (by simp only [zB]; omega) _ (fun j' b => ar_B S dh τ hdh Wd p'' p j' b),
    ar_Z S dh τ hdh Wd a ha (zC S p'' p) (by simp only [zC]; omega) _ (fun j' b => ar_C S dh τ hdh Wd p'' p j' b)]
  rfl

/-- **The executed step is the program's state after the step** (exact, every width m > 0, every weight value): at the
    executed moments (f⁰, <r, r>_n, the cross Gram G⁰¹), `aSt1` of head j's block rows is the executed stream, queries,
    keys, values and readout adjoint of head j after one SGD step with every parameter trained. -/
theorem all_exec_state (hm : 0 < m) (μ : Fin (aN S) → ℝ)
    (hμF : ∀ p : Fin S, μ ⟨p, by simp only [aN]; omega⟩ = aF S dh m τ (aW0 S dh τ hdh Wd) p)
    (hμR : μ ⟨iR S, by simp only [aN, iR]; omega⟩
      = (∑ l, aRo S dh m (aW0 S dh τ hdh Wd) l * aRo S dh m (aW0 S dh τ hdh Wd) l) / ((m * dh : ℕ) : ℝ))
    (hμG : ∀ p' p : Fin S, μ ⟨iG1 S p' p, by simp only [aN, iG1]; have := p.isLt; have := p'.isLt; nlinarith⟩
      = aG01 (τ := τ) (η := η) (ys := ys) (aW0 S dh τ hdh Wd) p' p) (j : Fin m) :
    aSt1 S dh τ η ys (joint μ (bvars (allSpec S dh τ hdh) m Wd (aK S) j))
      = aState S dh m (aW1 S dh τ η ys hdh Wd) j := by
  set v := joint μ (bvars (allSpec S dh τ hdh) m Wd (aK S) j) with hv
  have hA0 : a0 S dh v = aState S dh m (aW0 S dh τ hdh Wd) j := a0_eq μ j
  have hL : ∀ p, aLam S dh ys v p = aL S dh m τ ys (aW0 S dh τ hdh Wd) p := aLam_eq μ hμF j
  have hG : ∀ p' p : Fin S, mr v (iG1 S p' p) = aG01 (τ := τ) (η := η) (ys := ys) (aW0 S dh τ hdh Wd) p' p := by
    intro p' p
    have := p.isLt
    have := p'.isLt
    rw [hv, mr_joint _ _ _ (by simp only [aN, iG1]; nlinarith), hμG]
  have hn : 0 < m * dh := Nat.mul_pos hm hdh
  have hdq : ∀ p' c, aGq S dh τ ys v p' c
      = aL S dh m τ ys (aW0 S dh τ hdh Wd) p' * aHQ (τ := τ) (aW0 S dh τ hdh Wd) p' (finProdFinEquiv (j, c)) := by
    intro p' c
    unfold aGq
    rw [hL, hA0]
    simp [aHQ, mg, aState]
  have hdk : ∀ p' c, aGk S dh τ ys v p' c
      = ∑ p'' : Fin S, aL S dh m τ ys (aW0 S dh τ hdh Wd) p'' * aHK (τ := τ) (aW0 S dh τ hdh Wd) p'' p' (finProdFinEquiv (j, c)) := by
    intro p' c
    unfold aGk
    simp only [hL, hA0]
    simp [aHK, mg, aState]
  have hdv : ∀ p' c, aGv S dh τ ys v p' c
      = ∑ p'' : Fin S, aL S dh m τ ys (aW0 S dh τ hdh Wd) p'' * aHV (τ := τ) (aW0 S dh τ hdh Wd) p'' p' (finProdFinEquiv (j, c)) := by
    intro p' c
    unfold aGv
    simp only [hL, hA0]
    simp [aHV, mg, aState]
  have hcQ := aComb_Z (ys := ys) 0 (by norm_num) μ hμF j
  have hcK := aComb_Z (ys := ys) 1 (by norm_num) μ hμF j
  have hcV := aComb_Z (ys := ys) 2 (by norm_num) μ hμF j
  simp only [zero_mul, add_zero, one_mul] at hcQ hcK
  unfold aSt1 aState
  congr 1
  · funext p c
    rw [hA0, aComb_src μ hμF j p c]
    show _ = aX S dh m (aW1 S dh τ η ys hdh Wd) p (finProdFinEquiv (j, c))
    rw [aX_step _ hm hdh, aBX_eq _ hn]
    rfl
  · funext p c
    rw [hA0, hcQ p c]
    show _ = aQ S dh m (aW1 S dh τ η ys hdh Wd) p (finProdFinEquiv (j, c))
    rw [aQ_step _ hm hdh]
    simp only [hdq, hG]
    rfl
  · funext p c
    rw [hA0, hcK p c]
    show _ = aKk S dh m (aW1 S dh τ η ys hdh Wd) p (finProdFinEquiv (j, c))
    rw [aK_step _ hm hdh]
    simp only [hdk, hG]
    rfl
  · funext p c
    rw [hA0, hcV p c]
    show _ = aVv S dh m (aW1 S dh τ η ys hdh Wd) p (finProdFinEquiv (j, c))
    rw [aV_step _ hm hdh]
    simp only [hdv, hG]
    rfl
  · funext c
    show _ = aU S dh m (aW1 S dh τ η ys hdh Wd) (finProdFinEquiv (j, c))
    rw [aU_step _ hm hdh]
    have hrr : aRR1 S dh η ys v = (∑ l, aRo S dh m (aW0 S dh τ hdh Wd) l * aRo S dh m (aW0 S dh τ hdh Wd) l)
        / ((m * dh : ℕ) : ℝ) - η * ∑ p, aL S dh m τ ys (aW0 S dh τ hdh Wd) p * aF S dh m τ (aW0 S dh τ hdh Wd) p := by
      unfold aRR1
      rw [hv, mr_joint _ _ _ (by simp only [aN, iR]; omega), hμR]
      congr 2
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [← hv, hL, hv, mr_joint _ _ _ (by simp only [aN]; omega), hμF]
    have ho : ∀ p, aO0 S dh τ v p c = aOut S dh m τ (aW0 S dh τ hdh Wd) p (finProdFinEquiv (j, c)) := by
      intro p
      unfold aO0
      rw [hA0]
      simp [aOut, mg, aState]
    have hy : ∀ p' : Fin S, ra v (5 * S + 2 + p') c
        = Ops.linearT (cn dh m) (aW0 S dh τ hdh Wd).O (aY S dh m τ (aW0 S dh τ hdh Wd) p') (finProdFinEquiv (j, c)) := by
      intro p'
      have := p'.isLt
      rw [hv, ra_joint _ _ _ (by simp only [aK, aZB, aNZ]; omega), ar_oty]
    simp only [hA0, hL, hrr, ho, hy]
    rfl

/-- The stream part of the state after the step needs only the outputs f⁰. -/
lemma all_exec_x (hm : 0 < m) (μ : Fin (aN S) → ℝ)
    (hμF : ∀ p : Fin S, μ ⟨p, by simp only [aN]; omega⟩ = aF S dh m τ (aW0 S dh τ hdh Wd) p) (j : Fin m) :
    (aSt1 S dh τ η ys (joint μ (bvars (allSpec S dh τ hdh) m Wd (aK S) j))).x
      = fun p => hv (aX S dh m (aW1 S dh τ η ys hdh Wd) p) j := by
  have hn : 0 < m * dh := Nat.mul_pos hm hdh
  funext p c
  unfold aSt1
  show (a0 S dh _).x p c - η * aComb S dh ys _ (6 * S + 2) p c = _
  rw [a0_eq μ j, aComb_src μ hμF j p c]
  show _ = aX S dh m (aW1 S dh τ η ys hdh Wd) p (finProdFinEquiv (j, c))
  rw [aX_step _ hm hdh, aBX_eq _ hn]
  rfl

omit hdh in
lemma aPsi_0f (i : Fin (aN S)) (v : JA S dh) (h : (i : ℕ) < S) :
    aPsi S dh τ η ys 0 i v = (1 / (dh : ℝ)) * ∑ c : Fin dh, (a0 S dh v).u c * aO0 S dh τ v ⟨i, h⟩ c := by
  show (if (0 : ℕ) = 0 then _ else _) = _
  rw [if_pos rfl, dif_pos h]

omit hdh in
lemma aPsi_0G (i : Fin (aN S)) (v : JA S dh) (h : ¬ (i : ℕ) < S) (h2 : (i : ℕ) < S + S * S) :
    aPsi S dh τ η ys 0 i v = (1 / (dh : ℝ)) * ∑ c : Fin dh,
      (a0 S dh v).x ⟨((i : ℕ) - S) / S, (aG_lt h h2).1⟩ c * (a0 S dh v).x ⟨((i : ℕ) - S) % S, (aG_lt h h2).2⟩ c := by
  show (if (0 : ℕ) = 0 then _ else _) = _
  rw [if_pos rfl, dif_neg h, dif_pos h2]

omit hdh in
lemma aPsi_0R (i : Fin (aN S)) (v : JA S dh) (h3 : (i : ℕ) = S + S * S) :
    aPsi S dh τ η ys 0 i v = (1 / (dh : ℝ)) * ∑ c : Fin dh, ra v S c * ra v S c := by
  show (if (0 : ℕ) = 0 then _ else _) = _
  rw [if_pos rfl, dif_neg (by omega), dif_neg (by omega), if_pos h3]

omit hdh in
lemma aPsi_0k (i : Fin (aN S)) (v : JA S dh) (h : S + S * S + 1 ≤ (i : ℕ)) : aPsi S dh τ η ys 0 i v = mr v i := by
  show (if (0 : ℕ) = 0 then _ else _) = _
  rw [if_pos rfl, dif_neg (by omega), dif_neg (by omega), if_neg (by omega)]

omit hdh in
lemma aPsi_1G (i : Fin (aN S)) (v : JA S dh) (h : S + S * S + 1 ≤ (i : ℕ)) :
    aPsi S dh τ η ys 1 i v = (1 / (dh : ℝ)) * ∑ c : Fin dh,
      (a0 S dh v).x ⟨((i : ℕ) - (S + S * S + 1)) / S, (aG1_lt h i.isLt).1⟩ c
        * (aSt1 S dh τ η ys v).x ⟨((i : ℕ) - (S + S * S + 1)) % S, (aG1_lt h i.isLt).2⟩ c := by
  show (if (1 : ℕ) = 0 then _ else if (1 : ℕ) = 1 then _ else _) = _
  rw [if_neg (by norm_num), if_pos rfl, dif_pos h]

omit hdh in
lemma aPsi_1k (i : Fin (aN S)) (v : JA S dh) (h : ¬ S + S * S + 1 ≤ (i : ℕ)) : aPsi S dh τ η ys 1 i v = mr v i := by
  show (if (1 : ℕ) = 0 then _ else if (1 : ℕ) = 1 then _ else _) = _
  rw [if_neg (by norm_num), if_pos rfl, dif_neg h]

/-- **The block program's moments are the executed moments**: level 1 (f⁰, the stream Gram, <r, r>_n) and level 2
    (the cross Gram G⁰¹ = <x_p', x¹_p>_n of the executed run). -/
theorem all_exec_moments (hm : 0 < m) :
    aMomSeq S dh τ η ys hdh 1 m Wd = aExMom S dh τ η ys hdh Wd 1 ∧
    aMomSeq S dh τ η ys hdh 2 m Wd = aExMom S dh τ η ys hdh Wd 2 := by
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  have hconst : ∀ c : ℝ, (∑ _j : Fin m, c) / m = c := fun c => by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  have h1 : aMomSeq S dh τ η ys hdh 1 m Wd = aExMom S dh τ η ys hdh Wd 1 := by
    funext i
    show (∑ j, aPsi S dh τ η ys 0 i (joint ((fun _ _ => (0 : Fin (aN S) → ℝ)) m Wd)
      (bvars (allSpec S dh τ hdh) m Wd (aK S) j))) / m = _
    by_cases h : (i : ℕ) < S
    · simp only [aPsi_0f _ _ h]
      unfold aO0
      simp only [a0_eq]
      unfold aExMom
      rw [dif_pos h, aF_eq S dh τ hm hdh]
      simp [aState, aOut, mg]
    by_cases h2 : (i : ℕ) < S + S * S
    · simp only [aPsi_0G _ _ h h2, a0_eq, aState]
      unfold aExMom
      rw [dif_neg h, dif_pos h2]
      exact blk_avg hm hdh (fun l => aX S dh m (aW0 S dh τ hdh Wd) ⟨((i : ℕ) - S) / S, (aG_lt h h2).1⟩ l
        * aX S dh m (aW0 S dh τ hdh Wd) ⟨((i : ℕ) - S) % S, (aG_lt h h2).2⟩ l)
    by_cases h3 : (i : ℕ) = S + S * S
    · have hr : ∀ (j : Fin m) (c : Fin dh), ra (joint ((fun _ _ => (0 : Fin (aN S) → ℝ)) m Wd)
          (bvars (allSpec S dh τ hdh) m Wd (aK S) j)) S c = aRo S dh m (aW0 S dh τ hdh Wd) (finProdFinEquiv (j, c)) := by
        intro j c
        rw [ra_joint _ _ _ (by simp only [aK, aZB, aNZ]; omega)]
        exact ar_r S dh τ hdh Wd j c
      simp only [aPsi_0R _ _ h3, hr]
      unfold aExMom
      rw [dif_neg h, dif_neg h2, dif_pos h3]
      exact blk_avg hm hdh (fun l => aRo S dh m (aW0 S dh τ hdh Wd) l * aRo S dh m (aW0 S dh τ hdh Wd) l)
    have hk : S + S * S + 1 ≤ (i : ℕ) := by omega
    have : ∀ j, mr (joint ((fun _ _ => (0 : Fin (aN S) → ℝ)) m Wd) (bvars (allSpec S dh τ hdh) m Wd (aK S) j)) i = 0 :=
      fun j => by rw [mr_joint _ _ _ i.isLt]; rfl
    simp only [aPsi_0k _ _ hk, this, hconst]
    unfold aExMom
    rw [dif_neg h, dif_neg h2, dif_neg h3, dif_neg (by norm_num)]
  refine ⟨h1, ?_⟩
  funext i
  show (∑ j, aPsi S dh τ η ys 1 i (joint (aMomSeq S dh τ η ys hdh 1 m Wd)
    (bvars (allSpec S dh τ hdh) m Wd (aK S) j))) / m = _
  rw [h1]
  by_cases hg : S + S * S + 1 ≤ (i : ℕ)
  · have hF : ∀ p : Fin S, aExMom S dh τ η ys hdh Wd 1 ⟨p, by simp only [aN]; omega⟩ = aF S dh m τ (aW0 S dh τ hdh Wd) p :=
      fun p => aExMom_f S dh τ η ys hdh Wd 1 p
    simp only [aPsi_1G _ _ hg, all_exec_x hm _ hF, a0_eq, aState, hv]
    rw [blk_avg hm hdh (fun l => aX S dh m (aW0 S dh τ hdh Wd) ⟨((i : ℕ) - (S + S * S + 1)) / S, (aG1_lt hg i.isLt).1⟩ l
      * aX S dh m (aW1 S dh τ η ys hdh Wd) ⟨((i : ℕ) - (S + S * S + 1)) % S, (aG1_lt hg i.isLt).2⟩ l)]
    unfold aExMom
    rw [dif_neg (by omega), dif_neg (by omega), dif_neg (by omega), dif_pos le_rfl]
    rfl
  · have : ∀ j, mr (joint (aExMom S dh τ η ys hdh Wd 1) (bvars (allSpec S dh τ hdh) m Wd (aK S) j)) i
        = aExMom S dh τ η ys hdh Wd 1 i := fun j => by rw [mr_joint _ _ _ i.isLt]
    simp only [aPsi_1k _ _ hg, this, hconst]
    unfold aExMom
    by_cases h : (i : ℕ) < S
    · simp only [dif_pos h]
    simp only [dif_neg h]
    by_cases h2 : (i : ℕ) < S + S * S
    · simp only [dif_pos h2]
    simp only [dif_neg h2]
    have h3 : (i : ℕ) = S + S * S := by omega
    simp only [dif_pos h3]

end Exec

end TensorEngine.Blocks
