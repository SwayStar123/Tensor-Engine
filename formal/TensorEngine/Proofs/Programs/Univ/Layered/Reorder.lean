/- Layered programs can be sorted by matrix (task 41): the stable sort of the instructions of a layered program by their
   matrix is a layered program sorted by matrix (the hypothesis `hmono` of `netsor_layered_univ`) whose G-vars are those
   of the original program, permuted (`gvarsR_sort`). Under Gaussian entries the master theorem then gives the same limit
   up to the permutation (`integral_sort`), without Cholesky bookkeeping: the two test averages are equal at every width.
   `univConclusion_of_sorted` transfers any conclusion about sorted programs, under any entry law, to all layered programs. -/
import TensorEngine.Proofs.NetLaw.Sym
import TensorEngine.Proofs.Programs.Degenerate.Special
import TensorEngine.Proofs.Programs.Univ.Layered.Defs

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Univ

open Limits (PseudoLipschitz)

variable {M : ℕ}

/-! ### Pseudo-Lipschitz functions and contractions -/

section PL

variable {K : ℕ}

/-- Composing with a map that contracts the sup norm and fixes 0 keeps pseudo-Lipschitz (with constant |L|). -/
lemma pseudoLipschitz_comp_contract {a b : ℕ} {f : (Fin b → ℝ) → ℝ} {L : ℝ} {p : ℕ} {T : (Fin a → ℝ) → Fin b → ℝ}
    (hT : ∀ u u', ‖T u - T u'‖ ≤ ‖u - u'‖) (hT0 : T 0 = 0) (hf : PseudoLipschitz f L p) :
    PseudoLipschitz (fun u => f (T u)) |L| p := fun u u' => by
  have h1 : ∀ v, ‖T v‖ ≤ ‖v‖ := fun v => by simpa [hT0] using hT v 0
  refine (hf.abs_const (T u) (T u')).trans ?_
  gcongr
  · exact h1 u
  · exact h1 u'
  · exact hT u u'

/-- Precomposition with a permutation of the coordinates contracts the sup norm. -/
lemma norm_comp_perm_sub_le (e : Equiv.Perm (Fin K)) (u u' : Fin K → ℝ) :
    ‖(fun s => u (e s)) - fun s => u' (e s)‖ ≤ ‖u - u'‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun s => norm_le_pi_norm (u - u') (e s)

/-- A test function composed with a coordinate permutation is pseudo-Lipschitz. -/
lemma pseudoLipschitz_comp_perm {ψ : (Fin K → ℝ) → ℝ} {L : ℝ} {p : ℕ} (e : Equiv.Perm (Fin K))
    (hψ : PseudoLipschitz ψ L p) : PseudoLipschitz (fun u => ψ fun s => u (e s)) |L| p :=
  pseudoLipschitz_comp_contract (T := fun u s => u (e s)) (norm_comp_perm_sub_le e) rfl hψ

end PL

/-! ### The stable sort of the instructions by matrix -/

section Reorder

variable (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (K : ℕ)

/-- Instruction j of the sorted program is instruction `sortPerm j`: the stable sort of 0, ..., K-1 by matrix. -/
def sortPerm : Equiv.Perm (Fin K) := Tuple.sort fun k : Fin K => toLex (mat k, k)

variable {mat σ φ K}

/-- An instruction of an earlier matrix comes earlier in the sorted order. -/
lemma sortPerm_symm_lt {s k : Fin K} (h : mat s < mat k) : (sortPerm mat K).symm s < (sortPerm mat K).symm k := by
  by_contra hc
  have := Tuple.monotone_sort (fun k : Fin K => toLex (mat k, k)) (not_lt.1 hc)
  simp only [sortPerm, Function.comp_apply, Equiv.apply_symm_apply, Prod.Lex.le_iff, ofLex_toLex] at this
  rcases this with h1 | ⟨h1, -⟩
  · exact absurd h (not_lt.2 h1.le)
  · exact absurd h (h1 ▸ lt_irrefl _)

variable (mat σ φ K)

/-- The row of the first k original G-vars read off a row of the first j sorted G-vars (0 where not computed yet). -/
def pullRow (j : ℕ) (k : Fin K) (u : Fin j → ℝ) : Fin k → ℝ := fun s =>
  if h : ((sortPerm mat K).symm (Fin.castLE k.isLt.le s) : ℕ) < j then u ⟨_, h⟩ else 0

/-- The matrix of instruction j of the sorted program (unchanged from K on). -/
def sortMat (j : ℕ) : Fin M := if h : j < K then mat (sortPerm mat K ⟨j, h⟩) else mat j

/-- The scale of instruction j of the sorted program (unchanged from K on). -/
def sortσ (j : ℕ) : ℝ :=
  if h : j < K then σ (sortPerm mat K ⟨j, h⟩) else σ j

/-- The nonlinearity of instruction j of the sorted program: that of instruction `sortPerm j` applied to the row
    of original G-vars read off the sorted row (unchanged from K on). -/
def sortφ (j : ℕ) (u : Fin j → ℝ) : ℝ :=
  if h : j < K then φ (sortPerm mat K ⟨j, h⟩) (pullRow mat K j _ u) else φ j u

variable {mat σ φ K}

lemma sortMat_of_lt {j : ℕ} (hj : j < K) : sortMat mat K j = mat (sortPerm mat K ⟨j, hj⟩) := by simp [sortMat, hj]

lemma sortσ_of_lt {j : ℕ} (hj : j < K) : sortσ mat σ K j = σ (sortPerm mat K ⟨j, hj⟩) := by simp [sortσ, hj]

lemma sortφ_of_lt {j : ℕ} (hj : j < K) (u : Fin j → ℝ) :
    sortφ mat φ K j u = φ (sortPerm mat K ⟨j, hj⟩) (pullRow mat K j _ u) := by simp [sortφ, hj]

/-- The sorted program lists its instructions sorted by matrix. -/
lemma sortMat_mono : ∀ s k, s ≤ k → k < K → sortMat mat K s ≤ sortMat mat K k := by
  intro s k hsk hk
  have hs : s < K := hsk.trans_lt hk
  rw [sortMat_of_lt hs, sortMat_of_lt hk]
  by_contra hc
  have := sortPerm_symm_lt (not_le.1 hc)
  simp only [Equiv.symm_apply_apply, Fin.mk_lt_mk] at this
  omega

/-- The sorted program is layered. -/
theorem layered_sort (hL : Layered mat φ K) : Layered (sortMat mat K) (sortφ mat φ K) K := by
  intro j hj u u' h
  rw [sortφ_of_lt hj, sortφ_of_lt hj]
  refine hL _ (sortPerm mat K ⟨j, hj⟩).isLt _ _ fun s hs => ?_
  have hlt := sortPerm_symm_lt (s := Fin.castLE (sortPerm mat K ⟨j, hj⟩).isLt.le s) hs
  rw [Equiv.symm_apply_apply, Fin.mk_lt_mk] at hlt
  simp only [pullRow, hlt, ↓reduceDIte]
  refine h ⟨_, hlt⟩ ?_
  rw [sortMat_of_lt hj, sortMat_of_lt (hlt.trans hj)]
  simpa using hs

/-- **The G-vars of the sorted program are those of the original, permuted.** -/
theorem gvarsR_sort (hL : Layered mat φ K) (n : ℕ) (Ws : Idx M n → ℝ) (i : Fin n) :
    gvarsR (sortMat mat K) (sortσ mat σ K) (sortφ mat φ K) n K Ws i = gvarsR mat σ φ n K Ws i ∘ sortPerm mat K := by
  set π := sortPerm mat K
  have key : ∀ j (hj : j < K) (i : Fin n),
      gvarsR (sortMat mat K) (sortσ mat σ K) (sortφ mat φ K) n K Ws i ⟨j, hj⟩
        = gvarsR mat σ φ n K Ws i (π ⟨j, hj⟩) := by
    intro j
    induction j using Nat.strong_induction_on with
    | _ j ih =>
    intro hj i
    rw [gvarsR_apply _ _ _ _ hj]
    have h2 := gvarsR_apply mat σ φ n (π ⟨j, hj⟩).isLt Ws i
    rw [Fin.eta] at h2
    rw [h2, sortMat_of_lt hj, sortσ_of_lt hj]
    refine congrArg (fun x => Ops.linear _ _ x i) (funext fun j' => ?_)
    rw [sortφ_of_lt hj]
    refine hL _ (π ⟨j, hj⟩).isLt _ _ fun s hs => ?_
    have hlt := sortPerm_symm_lt (s := Fin.castLE (π ⟨j, hj⟩).isLt.le s) hs
    rw [Equiv.symm_apply_apply, Fin.mk_lt_mk] at hlt
    simp only [pullRow, hlt, ↓reduceDIte]
    have h3 := gvarsR_castLE (sortMat mat K) (sortσ mat σ K) (sortφ mat φ K) n hj.le Ws j' ⟨_, hlt⟩
    have h4 := gvarsR_castLE mat σ φ n (π ⟨j, hj⟩).isLt.le Ws j' s
    simp only [Fin.castLE_mk] at h3
    rw [← h3, ih _ hlt (hlt.trans hj)]
    exact (congrArg (gvarsR mat σ φ n K Ws j') (Equiv.apply_symm_apply (sortPerm mat K) _)).trans h4
  exact funext fun j => key j j.isLt i

/-- Reading a sorted row as an original row contracts the sup norm. -/
lemma norm_pullRow_sub_le (j : ℕ) (k : Fin K) (u u' : Fin j → ℝ) :
    ‖pullRow mat K j k u - pullRow mat K j k u'‖ ≤ ‖u - u'‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun s => by
    simp only [Pi.sub_apply, pullRow]
    split_ifs with h
    · exact norm_le_pi_norm (u - u') ⟨_, h⟩
    · simp

/-- Sorting keeps the nonlinearities pseudo-Lipschitz. -/
theorem pseudoLipschitz_sortφ (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) :
    ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (sortφ mat φ K k) L p := by
  intro j
  by_cases hj : j < K
  · obtain ⟨L, p, h⟩ := hφ (sortPerm mat K ⟨j, hj⟩)
    refine ⟨|L|, p, ?_⟩
    have := pseudoLipschitz_comp_contract (T := pullRow mat K j (sortPerm mat K ⟨j, hj⟩))
      (norm_pullRow_sub_le j _) (funext fun s => by simp [pullRow]) h
    convert this using 1
    exact funext fun u => sortφ_of_lt hj u
  · obtain ⟨L, p, h⟩ := hφ j
    refine ⟨L, p, ?_⟩
    convert h using 1
    exact funext fun u => by simp [sortφ, hj]

end Reorder

/-! ### The limit and the test averages are invariant under sorting -/

section Invariance

variable {mat : ℕ → Fin M} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {K : ℕ}

/-- The test function that undoes the permutation of the sorted G-vars. -/
def unsortTest (mat : ℕ → Fin M) (K : ℕ) (ψ : (Fin K → ℝ) → ℝ) : (Fin K → ℝ) → ℝ :=
  fun u => ψ fun s => u ((sortPerm mat K).symm s)

/-- The test averages of the sorted program (with the permuted test function) are those of the original. -/
lemma avg_sort (hL : Layered mat φ K) (ψ : (Fin K → ℝ) → ℝ) (n : ℕ) (Ws : Idx M n → ℝ) :
    (∑ i, unsortTest mat K ψ (gvarsR (sortMat mat K) (sortσ mat σ K) (sortφ mat φ K) n K Ws i)) / n
      = (∑ i, ψ (gvarsR mat σ φ n K Ws i)) / n := by
  simp [unsortTest, gvarsR_sort hL]

/-- **The Gaussian limit is invariant under sorting** (by uniqueness of limits in probability, since the test averages
    of the two programs coincide at every width). -/
theorem integral_sort (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) (hL : Layered mat φ K)
    {ψ : (Fin K → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz ψ L p) :
    ∫ ξ, ψ (mv (limStage mat σ φ K) ξ) ∂stdPi K
      = ∫ ξ, unsortTest mat K ψ (mv (limStage (sortMat mat K) (sortσ mat σ K) (sortφ mat φ K) K) ξ) ∂stdPi K := by
  have h1 : CvP (matsLaw M) (fun n Ws => (∑ i, ψ (gvarsR mat σ φ n K Ws i)) / n)
      (∫ ξ, ψ (mv (limStage mat σ φ K) ξ) ∂stdPi K) := fun ε hε =>
    netsor_master_reuse_free mat σ φ hφ K ψ L p hψ ε hε
  have h2 := fun ε hε => netsor_master_reuse_free (sortMat mat K) (sortσ mat σ K) (sortφ mat φ K)
    (pseudoLipschitz_sortφ hφ) K (unsortTest mat K ψ) _ p (pseudoLipschitz_comp_perm (sortPerm mat K).symm hψ) ε hε
  exact h1.unique (CvP.congr (avg_sort hL ψ) h2)

/-- The conclusion of `netsor_layered_univ` for one program, under the matrix laws P. -/
def UnivConclusion (P : ∀ n, Measure (Idx M n → ℝ)) (mat : ℕ → Fin M) (σ : ℕ → ℝ)
    (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (K : ℕ) : Prop :=
  ∀ (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz ψ L p → ∀ ε > 0,
    Tendsto (fun n => P n {Ws | ε ≤ |(∑ i, ψ (gvarsR mat σ φ n K Ws i)) / n
        - ∫ ξ, ψ (mv (limStage mat σ φ K) ξ) ∂(stdPi K)|}) atTop (𝓝 0)

/-- The conclusion for the sorted program (any law) is the conclusion for the program. -/
theorem univConclusion_of_sort {P : ∀ n, Measure (Idx M n → ℝ)}
    (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) (hL : Layered mat φ K)
    (h : UnivConclusion P (sortMat mat K) (sortσ mat σ K) (sortφ mat φ K) K) : UnivConclusion P mat σ φ K := by
  intro ψ L p hψ ε hε
  have := h (unsortTest mat K ψ) _ p (pseudoLipschitz_comp_perm (sortPerm mat K).symm hψ) ε hε
  rw [← integral_sort hφ hL hψ] at this
  simpa only [avg_sort (σ := σ) hL ψ] using this

/-- **Transfer.** If every layered program sorted by matrix (with pseudo-Lipschitz nonlinearities) satisfies the
    conclusion of `netsor_layered_univ` under the matrix laws P, so does every layered program. -/
theorem univConclusion_of_sorted {P : ∀ n, Measure (Idx M n → ℝ)} {K : ℕ}
    (H : ∀ (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ), Layered mat φ K →
      (∀ s k, s ≤ k → k < K → mat s ≤ mat k) → (∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) →
      UnivConclusion P mat σ φ K)
    (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (hL : Layered mat φ K)
    (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) : UnivConclusion P mat σ φ K :=
  univConclusion_of_sort hφ hL (H _ _ _ (layered_sort hL) sortMat_mono (pseudoLipschitz_sortφ hφ))

end Invariance

end TensorEngine.Programs.Univ
