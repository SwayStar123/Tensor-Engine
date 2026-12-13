import TensorEngine.Proofs.DyckRegion.Eliminate
import TensorEngine.Proofs.Programs.ClipMom.Seed

open Finset
open scoped Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs VardimReal VardimReal.Forward

section Exec

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) {n : ℕ} (Ws : Idx M n → ℝ)
  {u : ℕ} {B : Finset ℕ} {c : ℕ → ℝ}

lemma act_comb (k : ℕ) (y : ℕ → Fin n → ℝ) (i : Fin n) :
    ClipMom.act mat tr Ws k (fun j => ∑ a ∈ B, c a * y a j) i =
      ∑ a ∈ B, c a * ClipMom.act mat tr Ws k (y a) i := by
  unfold ClipMom.act
  split_ifs
  · simp only [Ops.linearT_apply, Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  · simp only [Ops.linear_apply, Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

lemma act_zero (k : ℕ) (i : Fin n) : ClipMom.act mat tr Ws k (fun _ => 0) i = 0 := by
  unfold ClipMom.act
  split_ifs <;> simp

variable (X : GenX.InMap)

lemma gvarsT_castSucc {k : ℕ} (i : Fin n) (j : Fin k) :
    GenX.gvarsT mat tr X n (k + 1) Ws i j.castSucc = GenX.gvarsT mat tr X n k Ws i j := by
  show Fin.snoc (α := fun _ => ℝ) _ _ _ = _
  rw [Fin.snoc_castSucc]

/-- Column `u` of the run is the combination of the block-mates' columns when its input is. -/
lemma gvarsT_pivot_col (hB : ∀ a ∈ B, a < u ∧ mat a = mat u ∧ tr a = tr u)
    (hXu : ∀ {m : ℕ} (G : Fin m → Fin u → ℝ),
      X u G = fun i => ∑ a ∈ B, c a * X a (fun i' (b : Fin a) => eg (G i') b.val) i)
    {k : ℕ} (hu : u < k) (i : Fin n) :
    GenX.gvarsT mat tr X n k Ws i ⟨u, hu⟩ = ∑ a ∈ B, c a * eg (GenX.gvarsT mat tr X n k Ws i) a := by
  have hrest : ∀ a ∈ B, (fun i' (b : Fin a) => eg (GenX.gvarsT mat tr X n u Ws i') b.val) =
      GenX.gvarsT mat tr X n a Ws := fun a ha => by
    funext i' b
    have hau := (hB a ha).1
    rw [← congrFun (congrFun (GenX.gvarsT_restrict mat tr X Ws hau.le) i') b]
    simp only [eg, b.isLt.trans hau, ↓reduceDIte]
    rfl
  have hx : GenX.xin X (GenX.gvarsT mat tr X n u Ws) u =
      fun j => ∑ a ∈ B, c a * GenX.xin X (GenX.gvarsT mat tr X n a Ws) a j := by
    funext j
    rw [ClipMom.xin_self, hXu]
    refine sum_congr rfl fun a ha => ?_
    rw [ClipMom.xin_self, hrest a ha]
  rw [GenX.gvarsT_col mat tr X Ws hu i]
  change ClipMom.act mat tr Ws u _ i = _
  rw [hx, act_comb]
  refine sum_congr rfl fun a ha => ?_
  have hak : a < k := (hB a ha).1.trans hu
  rw [show eg (GenX.gvarsT mat tr X n k Ws i) a = GenX.gvarsT mat tr X n k Ws i ⟨a, hak⟩ by
    simp [eg, hak], GenX.gvarsT_col mat tr X Ws hak i]
  change _ = c a * ClipMom.act mat tr Ws a _ i
  simp only [ClipMom.act, (hB a ha).2.1, (hB a ha).2.2]

variable (X' : GenX.InMap)

/-- Eliminating the pivot leaves every other column of the run unchanged and zeroes column `u`. -/
theorem gvarsT_eliminate (hB : ∀ a ∈ B, a < u ∧ mat a = mat u ∧ tr a = tr u)
    (hXu : ∀ {m : ℕ} (G : Fin m → Fin u → ℝ),
      X u G = fun i => ∑ a ∈ B, c a * X a (fun i' (b : Fin a) => eg (G i') b.val) i)
    (hX' : ∀ {m : ℕ} (k : ℕ) (G : Fin m → Fin k → ℝ),
      X' k G = if k = u then 0 else X k (fun i => Row.substitute u B c (G i))) :
    ∀ (k : ℕ) (i : Fin n) (j : Fin k), GenX.gvarsT mat tr X' n k Ws i j =
      if j.val = u then 0 else GenX.gvarsT mat tr X n k Ws i j := by
  intro k
  induction k with
  | zero => exact fun _ j => j.elim0
  | succ k ih =>
    intro i j
    refine Fin.lastCases ?_ (fun j => ?_) j
    · have hsub : ∀ i' : Fin n, Row.substitute u B c (GenX.gvarsT mat tr X' n k Ws i') =
          GenX.gvarsT mat tr X n k Ws i' := fun i' => by
        funext j
        by_cases hj : j.val = u
        · have hu : u < k := hj ▸ j.isLt
          have hj' : j = ⟨u, hu⟩ := Fin.ext hj
          have hsum : ∀ a ∈ B, eg (GenX.gvarsT mat tr X' n k Ws i') a =
              eg (GenX.gvarsT mat tr X n k Ws i') a := fun a ha => by
            have hau := (hB a ha).1
            by_cases hak : a < k
            · simp only [eg, hak, ↓reduceDIte]
              rw [ih i' ⟨a, hak⟩]
              simp [hau.ne]
            · simp [eg, hak]
          simp only [Row.substitute, hj, ↓reduceIte]
          rw [hj', gvarsT_pivot_col mat tr Ws X hB hXu hu i']
          exact sum_congr rfl fun a ha => by rw [hsum a ha]
        · simp only [Row.substitute, hj, ↓reduceIte]
          rw [ih i' j]
          simp [hj]
      have hx : X' k (GenX.gvarsT mat tr X' n k Ws) =
          if k = u then 0 else X k (GenX.gvarsT mat tr X n k Ws) := by
        rw [hX']
        simp only [funext hsub]
      rw [congrFun (ClipMom.gvarsT_last (mat := mat) (tr := tr) X' Ws) i,
        congrFun (ClipMom.gvarsT_last (mat := mat) (tr := tr) X Ws) i, hx]
      by_cases hk : k = u
      · subst hk
        simp only [Fin.val_last, ↓reduceIte]
        exact act_zero mat tr Ws k i
      · simp [hk]
    · rw [gvarsT_castSucc, gvarsT_castSucc, ih]
      simp

end Exec

section Run

variable {C : Type} {M : ℕ} [DecidableEq C] (P : Program C M 0) {u : ℕ} {B : Finset ℕ} {c : ℕ → ℝ}

omit [DecidableEq C] in
/-- The classes of the block-mates of `u` are its own. -/
lemma Program.class_of_mate (hB : ∀ a ∈ B, a < u ∧ P.mat a = P.mat u ∧ P.tr a = P.tr u) {a : ℕ}
    (ha : a ∈ B) : P.inputClass a = P.inputClass u ∧ P.outputClass a = P.outputClass u := by
  simp only [inputClass_eq, outputClass_eq, (hB a ha).2.1, (hB a ha).2.2, and_self]

/-- Substituting the pivot commutes with the class mask. -/
lemma Program.mask_substitute (hB : ∀ a ∈ B, a < u ∧ P.mat a = P.mat u ∧ P.tr a = P.tr u) (d : C)
    {k : ℕ} (r : Row k) :
    P.mask d (Row.substitute u B c r) = Row.substitute u B c (P.mask d r) := by
  funext j
  by_cases hj : j.val = u
  · have hu : u < k := hj ▸ j.isLt
    have hterm : ∀ a ∈ B, eg (P.mask d r) a = if P.outputClass u = d then eg r a else 0 := fun a ha => by
      have hak : a < k := (hB a ha).1.trans hu
      simp only [eg, hak, ↓reduceDIte, Program.mask, (P.class_of_mate hB ha).2]
    simp only [Program.mask, Row.substitute, hj, ↓reduceIte]
    rw [sum_congr rfl fun a ha => congrArg (c a * ·) (hterm a ha)]
    by_cases ho : P.outputClass u = d <;> simp [ho]
  · simp [Program.mask, Row.substitute, hj]

lemma Program.gate_eliminate (hB : ∀ a ∈ B, a < u ∧ P.mat a = P.mat u ∧ P.tr a = P.tr u) (k : ℕ)
    (r : Row k) (t : Row 0) :
    (P.eliminate u B c).gate k r t = if k = u then 0 else P.gate k (Row.substitute u B c r) t := by
  by_cases hk : k = u
  · simp [Program.gate, Program.eliminate, BorelFeedback.Program.input, hk]
  · simp [Program.gate, BorelFeedback.Program.input, Program.eliminate, hk, P.mask_substitute hB]
    rfl

/-- If the gates of `U` depend only on its reads, those of the eliminated usage depend only on its reads. -/
theorem Usage.Pivot.gate_reads {U : Usage C M} (h : U.Pivot u B)
    (hr : ∀ (j : ℕ) (x y : Row j) (t : Row 0), (∀ i : Fin j, i.val ∈ U.reads j → x i = y i) →
      U.skeleton.gate j x t = U.skeleton.gate j y t) :
    ∀ (j : ℕ) (x y : Row j) (t : Row 0),
      (∀ i : Fin j, i.val ∈ (U.eliminate u B c h).reads j → x i = y i) →
      (U.eliminate u B c h).skeleton.gate j x t = (U.eliminate u B c h).skeleton.gate j y t := by
  intro j x y t hxy
  have hB := fun a ha => (⟨h.earlier a ha, h.mat_eq a ha, h.tr_eq a ha⟩ :
    a < u ∧ U.skeleton.mat a = U.skeleton.mat u ∧ U.skeleton.tr a = U.skeleton.tr u)
  change (U.skeleton.eliminate u B c).gate j x t = (U.skeleton.eliminate u B c).gate j y t
  rw [U.skeleton.gate_eliminate hB, U.skeleton.gate_eliminate hB]
  by_cases hj : j = u
  · simp [hj]
  simp only [hj, ↓reduceIte]
  refine hr j _ _ t fun i hi => ?_
  by_cases hiu : i.val = u
  · have hmem : ∀ a ∈ B, a ∈ (U.eliminate u B c h).reads j := fun a ha => by
      simp [Usage.eliminate, hj, hiu ▸ hi, ha]
    simp only [Row.substitute, hiu, ↓reduceIte]
    refine sum_congr rfl fun a ha => ?_
    have haj : a < j := (h.earlier a ha).trans (hiu ▸ i.isLt)
    simp only [eg, haj, ↓reduceDIte]
    rw [hxy ⟨a, haj⟩ (hmem a ha)]
  · simp only [Row.substitute, hiu, ↓reduceIte]
    exact hxy i (by simp [Usage.eliminate, hj, hiu, hi])

end Run

section Padded

variable {C : Type} {M : ℕ} [Fintype C] [DecidableEq C] [Nonempty C] (P : Program C M 0) {u : ℕ}
  {B : Finset ℕ} {c : ℕ → ℝ}

omit [Nonempty C] in
lemma Program.paddedWith_eliminate (hB : ∀ a ∈ B, a < u ∧ P.mat a = P.mat u ∧ P.tr a = P.tr u)
    (v : Convention) (n : PosProfile C) (seed : Fin 0 → Option ℝ) {m : ℕ} (k : ℕ)
    (G : Fin m → Fin k → ℝ) :
    (P.eliminate u B c).paddedWith v n seed k G =
      if k = u then 0 else P.paddedWith v n seed k (fun i => Row.substitute u B c (G i)) := by
  funext i
  by_cases hk : k = u
  · simp [Program.paddedWith, P.gate_eliminate hB, hk]
  · simp only [Program.paddedWith, P.gate_eliminate hB, hk, ite_false]
    rw [Subsingleton.elim ((P.eliminate u B c).scalarsWith n seed G)
      (P.scalarsWith n seed fun i => Row.substitute u B c (G i))]
    rfl

omit [Nonempty C] in
lemma Program.paddedWith_pivot (hB : ∀ a ∈ B, a < u ∧ P.mat a = P.mat u ∧ P.tr a = P.tr u)
    (hgate : ∀ (r : Row u) (t : Row 0),
      P.gate u r t = ∑ a ∈ B, c a * P.gate a (fun j : Fin a => eg r j.val) t)
    (v : Convention) (n : PosProfile C) (seed : Fin 0 → Option ℝ) {m : ℕ} (G : Fin m → Fin u → ℝ) :
    P.paddedWith v n seed u G = fun i => ∑ a ∈ B, c a * P.paddedWith v n seed a
      (fun i' (b : Fin a) => eg (G i') b.val) i := by
  have hnorm : ∀ a ∈ B, P.normalizer v a = P.normalizer v u := fun a ha => by
    unfold Program.normalizer
    split <;> simp [(P.class_of_mate hB ha).1, (hB a ha).2.1]
  funext i
  by_cases hi : i.val < n.1 (P.inputClass u)
  · simp only [Program.paddedWith, hi, ↓reduceIte]
    rw [hgate, Finset.mul_sum]
    refine sum_congr rfl fun a ha => ?_
    have hia : i.val < n.1 (P.inputClass a) := by rwa [(P.class_of_mate hB ha).1]
    simp only [hia, ↓reduceIte, hnorm a ha]
    rw [Subsingleton.elim (P.scalarsWith n seed fun i' (b : Fin a) => eg (G i') b.val)
      (P.scalarsWith n seed G)]
    ring
  · simp only [Program.paddedWith, hi, ↓reduceIte]
    refine (sum_eq_zero fun a ha => ?_).symm
    have hia : ¬ i.val < n.1 (P.inputClass a) := by rwa [(P.class_of_mate hB ha).1]
    simp [hia]

omit [Nonempty C] in
/-- Lemma Z, execution: eliminating a structural pivot (its gate the combination of the
block-mates' gates) leaves every other G-var of the run unchanged, at every width and matrix draw,
and zeroes the deleted one. -/
theorem Program.eliminate_run (hB : ∀ a ∈ B, a < u ∧ P.mat a = P.mat u ∧ P.tr a = P.tr u)
    (hgate : ∀ (r : Row u) (t : Row 0),
      P.gate u r t = ∑ a ∈ B, c a * P.gate a (fun j : Fin a => eg r j.val) t)
    (v : Convention) (n : PosProfile C) (k : ℕ) (W : Draw M n) (i : Fin (Width n)) (j : Fin k) :
    (P.eliminate u B c).run v n k W i j = if j.val = u then 0 else P.run v n k W i j :=
  gvarsT_eliminate P.mat P.tr W (P.paddedWith v n fun _ => none)
    ((P.eliminate u B c).paddedWith v n fun _ => none) hB
    (fun G => P.paddedWith_pivot hB hgate v n _ G)
    (fun k G => P.paddedWith_eliminate hB v n _ k G) k i j

omit [Nonempty C] in
/-- Lemma Z for a usage: the run of its eliminated skeleton. -/
theorem Usage.Pivot.run {U : Usage C M} (h : U.Pivot u B)
    (hgate : ∀ (r : Row u) (t : Row 0), U.skeleton.gate u r t =
      ∑ a ∈ B, c a * U.skeleton.gate a (fun j : Fin a => eg r j.val) t)
    (v : Convention) (n : PosProfile C) (k : ℕ) (W : Draw M n) (i : Fin (Width n)) (j : Fin k) :
    (U.eliminate u B c h).skeleton.run v n k W i j =
      if j.val = u then 0 else U.skeleton.run v n k W i j :=
  U.skeleton.eliminate_run (fun a ha => ⟨h.earlier a ha, h.mat_eq a ha, h.tr_eq a ha⟩) hgate v n k W i j

omit [Nonempty C] in
/-- Lemma Z, column `u`: `g^u = Σ c_a g^a` in the original run, at every width and matrix draw. -/
theorem Usage.Pivot.run_pivot {U : Usage C M} (h : U.Pivot u B)
    (hgate : ∀ (r : Row u) (t : Row 0), U.skeleton.gate u r t =
      ∑ a ∈ B, c a * U.skeleton.gate a (fun j : Fin a => eg r j.val) t)
    (v : Convention) (n : PosProfile C) {k : ℕ} (hu : u < k) (W : Draw M n) (i : Fin (Width n)) :
    U.skeleton.run v n k W i ⟨u, hu⟩ = ∑ a ∈ B, c a * eg (U.skeleton.run v n k W i) a :=
  gvarsT_pivot_col U.skeleton.mat U.skeleton.tr W (U.skeleton.paddedWith v n fun _ => none)
    (fun a ha => ⟨h.earlier a ha, h.mat_eq a ha, h.tr_eq a ha⟩)
    (fun G => U.skeleton.paddedWith_pivot (fun a ha => ⟨h.earlier a ha, h.mat_eq a ha, h.tr_eq a ha⟩)
      hgate v n _ G) hu i

end Padded

end TensorEngine.BorelFeedback.VarDim
