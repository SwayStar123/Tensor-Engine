/- Coordinatewise common-dimension-class programs, as dense block programs. -/
import TensorEngine.Proofs.Blocks.Square

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

/-- A scalar nonlinearity reads only earlier vectors in its own dimension class. -/
structure Spec (C : Type) (D : ℕ) where
  M : ℕ
  size : C → ℕ
  source : Fin M → C
  target : Fin M → C
  mat : ℕ → Fin M
  tr : ℕ → Bool
  σ : ℕ → ℝ
  φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ
  ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ
  momentClass : ℕ → C
  hD : 0 < D
  size_pos : ∀ c, 0 < size c
  size_le : ∀ c, size c ≤ D

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

def Spec.inputClass (k : ℕ) : C := if S.tr k then S.target (S.mat k) else S.source (S.mat k)
def Spec.outputClass (k : ℕ) : C := if S.tr k then S.source (S.mat k) else S.target (S.mat k)

/-- Earlier scalar coordinates outside the requested class are inaccessible. -/
def Spec.history {k : ℕ} (c : C) (u : Fin k → Fin D → ℝ) (b : Fin D) : Fin k → ℝ :=
  fun t => if S.outputClass t = c then u t b else 0

def Spec.input (k : ℕ) (μ : Fin k → ℝ) (u : Fin k → Fin D → ℝ) (b : Fin D) : ℝ :=
  S.φ k μ (S.history (S.inputClass k) u b)

/-- Moments average over the actual channels of their class. -/
def Spec.moment (k : ℕ) (μ : Fin k → ℝ) (u : Fin k → Fin D → ℝ) : ℝ :=
  (∑ b : Fin D, if b.val < S.size (S.momentClass k) then
    S.ψ k μ (S.history (S.momentClass k) u b) else 0) / S.size (S.momentClass k)

/-- The existing dense evaluator executes the CDC program, with dimensions m * size(c). -/
abbrev Spec.blocks : Blocks.Spec D :=
  Blocks.Spec.mk' S.M (fun w => S.size (S.target w)) (fun w => S.size (S.source w))
    S.mat S.tr S.σ S.input S.moment S.hD (fun _ => S.size_le _) (fun _ => S.size_le _)

/-- Independent permutations of all coordinates of every dimension class. -/
abbrev Spec.CoordinatePerm (m : ℕ) := (c : C) → Equiv.Perm (Fin (m * S.size c))

variable {S}

open TensorEngine.Blocks.CDC.Spec

/-- The CDC history at one flat coordinate. -/
def flatHistory {m k : ℕ} (G : Fin m → Fin k → Fin D → ℝ) (c : C)
    (q : Fin (m * S.size c)) : Fin k → ℝ :=
  S.history c (G (finProdFinEquiv.symm q).1)
    (Fin.castLE (S.size_le c) (finProdFinEquiv.symm q).2)

/-- Relabel every vector by the permutation of its own CDC; padding remains zero. -/
def permuteArr {m k : ℕ} (π : S.CoordinatePerm m) (G : Fin m → Fin k → Fin D → ℝ) :
    Fin m → Fin k → Fin D → ℝ := fun j t b =>
  if hb : b.val < S.size (S.outputClass t) then
    let q := π (S.outputClass t) (finProdFinEquiv (j, ⟨b.val, hb⟩))
    G (finProdFinEquiv.symm q).1 t (Fin.castLE (S.size_le _) (finProdFinEquiv.symm q).2)
  else 0

lemma flatHistory_permute {m k : ℕ} (π : S.CoordinatePerm m) (G : Fin m → Fin k → Fin D → ℝ)
    (c : C) (q : Fin (m * S.size c)) :
    flatHistory (S := S) (permuteArr π G) c q = flatHistory (S := S) G c (π c q) := by
  funext t
  unfold flatHistory history
  split_ifs with hc
  · subst c
    unfold permuteArr
    rw [dite_eq_left (by exact (finProdFinEquiv.symm q).2.isLt)]
    change G (finProdFinEquiv.symm (π (S.outputClass t) (finProdFinEquiv (finProdFinEquiv.symm q)))).1 t
      (Fin.castLE (S.size_le _) (finProdFinEquiv.symm (π (S.outputClass t) (finProdFinEquiv (finProdFinEquiv.symm q)))).2) = _
    rw [Equiv.apply_symm_apply]
  · rfl

lemma sum_moment {m k : ℕ} (μ : Fin k → ℝ) (G : Fin m → Fin k → Fin D → ℝ) :
    (∑ j, S.moment k μ (G j)) =
      (∑ q : Fin (m * S.size (S.momentClass k)), S.ψ k μ (flatHistory (S := S) G (S.momentClass k) q))
        / S.size (S.momentClass k) := by
  simp only [Spec.moment, ← Finset.sum_div]
  congr 1
  rw [sum_flat]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [sum_fin_pad (S.size _) (S.size_le _)]
  refine Finset.sum_congr rfl fun a _ => ?_
  simp [flatHistory]

/-- Class moments are unchanged by independent coordinate permutations, including permutations between blocks. -/
theorem sum_moment_permute {m k : ℕ} (π : S.CoordinatePerm m) (μ : Fin k → ℝ)
    (G : Fin m → Fin k → Fin D → ℝ) :
    (∑ j, S.moment k μ (permuteArr π G j)) = ∑ j, S.moment k μ (G j) := by
  rw [sum_moment, sum_moment]
  simp_rw [flatHistory_permute]
  congr 1
  exact Equiv.sum_comp (π (S.momentClass k)) (fun q => S.ψ k μ (flatHistory (S := S) G (S.momentClass k) q))

/-- Every empirical scalar moment of a prefix is invariant under class permutations. -/
theorem bmom_permute {m a : ℕ} (π : S.CoordinatePerm m) (G : Fin m → Fin a → Fin D → ℝ) (b : ℕ) :
    bmom S.blocks m (permuteArr π G) b = bmom S.blocks m G b := by
  induction b using Nat.strong_induction_on with
  | h b ih =>
    unfold bmom
    split_ifs with hb
    · have hm : (fun c : Fin b => bmom S.blocks m (permuteArr π G) c)
          = fun c : Fin b => bmom S.blocks m G c := funext fun c => ih c c.isLt
      rw [hm]
      congr 1
      change (∑ j, S.moment b _ (fun t => permuteArr π G j (Fin.castLE hb t))) = _
      exact sum_moment_permute π _ (fun j t => G j (Fin.castLE hb t))
    · rfl

lemma flat_binp {m k : ℕ} (G : Fin m → Fin k → Fin D → ℝ)
    (q : Fin (m * S.size (S.inputClass k))) :
    flatIn m (S.size (S.inputClass k)) (binp S.blocks m G) q =
      S.σ k * S.φ k (fun c => bmom S.blocks m G c) (flatHistory (S := S) G (S.inputClass k) q) := by
  unfold flatIn
  rw [dite_eq_left ((finProdFinEquiv.symm q).2.isLt.trans_le (S.size_le _))]
  rfl

/-- Equivariance of the actual dense input, including every empirical moment coefficient. -/
theorem flat_binp_permute {m k : ℕ} (π : S.CoordinatePerm m) (G : Fin m → Fin k → Fin D → ℝ)
    (q : Fin (m * S.size (S.inputClass k))) :
    flatIn m (S.size (S.inputClass k)) (binp S.blocks m (permuteArr π G)) q =
      flatIn m (S.size (S.inputClass k)) (binp S.blocks m G) (π (S.inputClass k) q) := by
  rw [flat_binp, flat_binp, flatHistory_permute]
  simp_rw [bmom_permute]

/-- The corresponding row and column permutations of every actual dense matrix. -/
def weightEquiv {m : ℕ} (π : S.CoordinatePerm m) : Equiv.Perm (DIdx S.blocks m) where
  toFun x := ⟨x.1, π (S.target x.1) x.2.1, π (S.source x.1) x.2.2⟩
  invFun x := ⟨x.1, (π (S.target x.1)).symm x.2.1, (π (S.source x.1)).symm x.2.2⟩
  left_inv := by
    intro x
    rcases x with ⟨w, i, j⟩
    simp only [Equiv.symm_apply_apply]
  right_inv := by
    intro x
    rcases x with ⟨w, i, j⟩
    simp only [Equiv.apply_symm_apply]

def permuteWeights {m : ℕ} (π : S.CoordinatePerm m) (W : DIdx S.blocks m → ℝ) : DIdx S.blocks m → ℝ :=
  fun x => W (weightEquiv π x)

lemma linear_permute {m : ℕ} (π : S.CoordinatePerm m) (W : DIdx S.blocks m → ℝ) (w : Fin S.M)
    (x : Fin (m * S.size (S.source w)) → ℝ) (α : ℝ) (i : Fin (m * S.size (S.target w))) :
    Ops.linear α (wblk (permuteWeights π W) w) (fun j => x (π (S.source w) j)) i =
      Ops.linear α (wblk W w) x (π (S.target w) i) := by
  simp only [Ops.linear_apply, wblk, permuteWeights, weightEquiv, Equiv.coe_fn_mk]
  congr 1
  exact Equiv.sum_comp (π (S.source w)) (fun j => W ⟨w, π (S.target w) i, j⟩ * x j)

lemma linearT_permute {m : ℕ} (π : S.CoordinatePerm m) (W : DIdx S.blocks m → ℝ) (w : Fin S.M)
    (x : Fin (m * S.size (S.target w)) → ℝ) (α : ℝ) (i : Fin (m * S.size (S.source w))) :
    Ops.linearT α (wblk (permuteWeights π W) w) (fun j => x (π (S.target w) j)) i =
      Ops.linearT α (wblk W w) x (π (S.source w) i) := by
  simp only [Ops.linearT_apply, wblk, permuteWeights, weightEquiv, Equiv.coe_fn_mk]
  congr 1
  exact Equiv.sum_comp (π (S.target w)) (fun j => x j * W ⟨w, j, π (S.source w) i⟩)

/-- Relabelling one whole class vector, with zero padding outside that class. -/
def permuteVec {m : ℕ} (π : S.CoordinatePerm m) (c : C) (f : Fin m → Fin D → ℝ) : Fin m → Fin D → ℝ :=
  readOut m (S.size c) (fun q => flatIn m (S.size c) f (π c q))

omit [DecidableEq C] in
lemma permuteVec_apply {m : ℕ} (π : S.CoordinatePerm m) (c : C) (f : Fin m → Fin D → ℝ)
    (j : Fin m) (b : Fin D) :
    permuteVec π c f j b = if hb : b.val < S.size c then
      f (finProdFinEquiv.symm (π c (finProdFinEquiv (j, ⟨b.val, hb⟩)))).1
        (Fin.castLE (S.size_le c) (finProdFinEquiv.symm (π c (finProdFinEquiv (j, ⟨b.val, hb⟩)))).2)
      else 0 := by
  unfold permuteVec readOut
  split_ifs with hb
  · unfold flatIn
    dsimp only
    rw [dite_eq_left ((finProdFinEquiv.symm (π c (finProdFinEquiv (j, ⟨b.val, hb⟩)))).2.isLt.trans_le (S.size_le c))]
    rfl
  · rfl

lemma permuteArr_vec {m k : ℕ} (π : S.CoordinatePerm m) (G : Fin m → Fin k → Fin D → ℝ)
    (j : Fin m) (t : Fin k) (b : Fin D) :
    permuteArr π G j t b = permuteVec π (S.outputClass t) (fun j b => G j t b) j b := by
  rw [permuteVec_apply]
  rfl

lemma flatIn_readOut_of_le (m d : ℕ) (hd : d ≤ D) (v : Fin (m * d) → ℝ) :
    flatIn (D := D) m d (readOut m d v) = v := by
  funext q
  unfold flatIn
  rw [dite_eq_left ((finProdFinEquiv.symm q).2.isLt.trans_le hd)]
  unfold readOut
  rw [dite_eq_left (by exact (finProdFinEquiv.symm q).2.isLt)]
  change v (finProdFinEquiv (finProdFinEquiv.symm q)) = v q
  rw [Equiv.apply_symm_apply]

/-- Every forward or transposed dense matrix instruction commutes with independent class permutations. -/
theorem bnext_permute {m k : ℕ} (π : S.CoordinatePerm m) (W : DIdx S.blocks m → ℝ)
    (G : Fin m → Fin k → Fin D → ℝ) :
    bnext S.blocks m (permuteWeights π W) (permuteArr π G) =
      permuteVec π (S.outputClass k) (bnext S.blocks m W G) := by
  have hinput : flatIn m (S.size (S.inputClass k)) (binp S.blocks m (permuteArr π G)) =
      fun q => flatIn m (S.size (S.inputClass k)) (binp S.blocks m G) (π (S.inputClass k) q) := by
    funext q
    exact flat_binp_permute π G q
  cases ht : S.tr k
  · have hi : S.inputClass k = S.source (S.mat k) := by simp [Spec.inputClass, ht]
    have ho : S.outputClass k = S.target (S.mat k) := by simp [Spec.outputClass, ht]
    rw [hi] at hinput
    simp only [bnext, Spec.blocks, Blocks.Spec.mk', ht, Bool.false_eq_true, ↓reduceIte, permuteVec]
    rw [ho, hinput, flatIn_readOut_of_le _ _ (S.size_le _)]
    congr 1
    funext q
    exact linear_permute π W (S.mat k) _ _ q
  · have hi : S.inputClass k = S.target (S.mat k) := by simp [Spec.inputClass, ht]
    have ho : S.outputClass k = S.source (S.mat k) := by simp [Spec.outputClass, ht]
    rw [hi] at hinput
    simp only [bnext, Spec.blocks, Blocks.Spec.mk', ht, ↓reduceIte, permuteVec]
    rw [ho, hinput, flatIn_readOut_of_le _ _ (S.size_le _)]
    congr 1
    funext q
    exact linearT_permute π W (S.mat k) _ _ q

/-- Exact equivariance of every executed dense CDC program, including transposes, reuse and scalar moments. -/
theorem bvars_permute {m : ℕ} (π : S.CoordinatePerm m) (W : DIdx S.blocks m → ℝ) (K : ℕ) :
    bvars S.blocks m (permuteWeights π W) K = permuteArr π (bvars S.blocks m W K) := by
  induction K with
  | zero =>
    funext j t
    exact t.elim0
  | succ K ih =>
    funext j t b
    refine Fin.lastCases ?_ (fun t => ?_) t
    · simp only [bvars, Fin.snoc_last]
      rw [ih, bnext_permute, permuteArr_vec]
      simp only [Fin.snoc_last, Fin.val_last]
    · simp only [bvars, Fin.snoc_castSucc]
      rw [ih, permuteArr_vec, permuteArr_vec]
      simp only [Fin.snoc_castSucc, Fin.val_castSucc]

lemma measurable_permuteWeights {m : ℕ} (π : S.CoordinatePerm m) : Measurable (permuteWeights π) :=
  measurable_pi_iff.2 fun _ => measurable_pi_apply _

/-- Independent class coordinate permutations preserve the Gaussian dense matrix law. -/
theorem permuteWeights_law {m : ℕ} (π : S.CoordinatePerm m) :
    (denseLaw S.blocks m).map (permuteWeights π) = denseLaw S.blocks m := by
  classical
  exact pi_map_comp_inj (weightEquiv π) (weightEquiv π).injective

/-- Full scalar-coordinate histories of one CDC in the executed program. -/
def classRows (S : Spec C D) (m K : ℕ) (c : C) (W : DIdx S.blocks m → ℝ) :
    Fin (m * S.size c) → (Fin K → ℝ) := fun q => flatHistory (S := S) (bvars S.blocks m W K) c q

lemma classRows_permute {m : ℕ} (π : S.CoordinatePerm m) (W : DIdx S.blocks m → ℝ) (K : ℕ) (c : C) :
    classRows S m K c (permuteWeights π W) = fun q => classRows S m K c W (π c q) := by
  funext q
  unfold classRows
  rw [bvars_permute, flatHistory_permute]

lemma measurable_classRows (hPL : BlockPL S.blocks) (m K : ℕ) (c : C) : Measurable (classRows S m K c) := by
  have hX := Programs.GenX.meas_xM (eσ S.blocks) (jointPL_eφ S.blocks hPL) (jointPL_eψ S.blocks hPL)
  have hG := measurable_bvars S.blocks hX m K
  refine measurable_pi_iff.2 fun q => measurable_pi_iff.2 fun t => ?_
  unfold classRows flatHistory Spec.history
  split_ifs
  · exact ((measurable_pi_apply _).comp ((measurable_pi_apply t).comp ((measurable_pi_apply _).comp hG)))
  · exact measurable_const

/-- The joint law of coordinate histories in any CDC is exchangeable at every finite width. -/
theorem classRows_exchangeable (hPL : BlockPL S.blocks) (m K : ℕ) (c : C)
    (p : Equiv.Perm (Fin (m * S.size c))) :
    ((denseLaw S.blocks m).map (classRows S m K c)).map (fun x i => x (p i)) =
      (denseLaw S.blocks m).map (classRows S m K c) := by
  let π : S.CoordinatePerm m := fun c' => if h : c' = c then h.symm ▸ p else Equiv.refl _
  have hp : π c = p := by simp [π]
  have heq : (fun x i => x (p i)) ∘ classRows S m K c = classRows S m K c ∘ permuteWeights π := by
    funext W q
    simp only [Function.comp_apply, classRows_permute, hp]
  rw [Measure.map_map (measurable_pi_iff.2 fun i => measurable_pi_apply _) (measurable_classRows hPL m K c), heq,
    ← Measure.map_map (measurable_classRows hPL m K c) (measurable_permuteWeights π), permuteWeights_law]

#print axioms bvars_permute
#print axioms classRows_exchangeable

end TensorEngine.Blocks.CDC
