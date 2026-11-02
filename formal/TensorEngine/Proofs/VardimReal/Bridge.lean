/- Profile ↔ Blocks. At class widths m * s(c), the engine execution `Profile.execute` is the dense CDC block program
   `Blocks.bvars` of the same data (coordinate i of a class-c vector is block / channel `finProdFinEquiv.symm i`),
   and the CDC class rows are the executed histories. Also the spec normalisation that moves σ_k φ_k(0, ·) into φ. -/
import TensorEngine.Proofs.VardimReal.Profile
import TensorEngine.Proofs.Blocks.CDC

open Finset

noncomputable section

namespace TensorEngine.VardimReal

open Blocks Blocks.CDC

variable {C : Type} [DecidableEq C] (S : Spec C)

/-- Unit σ, ψ = 0, and φ'_k = σ_k φ_k(0, ·) for k < T, 0 beyond. -/
def Spec.normalize (T : ℕ) : Spec C :=
  { S with
    σ := fun _ => 1
    φ := fun k _ u => if k < T then S.σ k * S.φ k 0 u else 0
    ψ := fun _ _ _ => 0 }

/-- A program whose first T inputs ignore the moments executes as its normalisation up to T. -/
theorem execute_normalize {T : ℕ} (hmf : ∀ k < T, ∀ μ μ' u, S.φ k μ u = S.φ k μ' u)
    (n : C → ℕ) (W : WIdx S n → ℝ) : ∀ k ≤ T, execute (S.normalize T) n W k = execute S n W k
  | 0, _ => rfl
  | k + 1, hk => by
    have ih := execute_normalize hmf n W k (by omega)
    have hin : input (S.normalize T) n (execute S n W k) = input S n (execute S n W k) := by
      funext i
      simp only [input, Spec.normalize, ite_eq_left (show k < T by omega), one_mul]
      rw [hmf k (by omega) (fun b => moments S n (execute S n W k) b) 0]
      rfl
    change Fin.snoc (α := fun _ => ℕ → ℝ) _ (next (S.normalize T) n W (execute (S.normalize T) n W k)) =
      Fin.snoc (α := fun _ => ℕ → ℝ) _ (next S n W (execute S n W k))
    rw [ih]
    unfold next
    rw [hin]
    rfl

/-- The CDC block program of S at class sizes s, every size at most the channel bound D. -/
abbrev Spec.cdc (s : C → ℕ) {D : ℕ} (hD : 0 < D) (hs : ∀ c, 0 < s c) (hle : ∀ c, s c ≤ D) :
    CDC.Spec C D where
  M := S.M
  size := s
  source := S.source
  target := S.target
  mat := S.mat
  tr := S.tr
  σ := S.σ
  φ := S.φ
  ψ := S.ψ
  momentClass := S.momentClass
  hD := hD
  size_pos := hs
  size_le := hle

variable {s : C → ℕ} {D : ℕ} (hD : 0 < D) (hs : ∀ c, 0 < s c) (hle : ∀ c, s c ≤ D)

omit [DecidableEq C] in
theorem cdc_outputClass (k : ℕ) : (S.cdc s hD hs hle).outputClass k = S.outputClass k := rfl

/-- Natural coordinates of one block vector of class c (zero beyond m * s c). -/
def natVec (m : ℕ) (c : C) (v : Fin m → Fin D → ℝ) (i : ℕ) : ℝ :=
  if h : i < m * s c then
    v (finProdFinEquiv.symm ⟨i, h⟩).1 (Fin.castLE (hle c) (finProdFinEquiv.symm ⟨i, h⟩).2)
  else 0

/-- A block array in the natural padded coordinates of `Profile.execute`. -/
def natView (m : ℕ) {k : ℕ} (G : Fin m → Fin k → Fin D → ℝ) : Fin k → ℕ → ℝ :=
  fun t => natVec hle m (S.outputClass t) (fun j => G j t)

omit [DecidableEq C] in
theorem extend_eq_natVec {m : ℕ} (c : C) (x : Fin (m * s c) → ℝ) :
    extend x = natVec hle m c (readOut m (s c) x) := by
  funext i
  unfold extend natVec readOut
  split_ifs with h h'
  · congr 1
    have hc : (⟨Fin.castLE (hle c) (finProdFinEquiv.symm ⟨i, h⟩).2, h'⟩ : Fin (s c)) =
        (finProdFinEquiv.symm ⟨i, h⟩).2 := Fin.ext rfl
    rw [hc, Prod.mk.eta, Equiv.apply_symm_apply]
  · exact absurd (finProdFinEquiv.symm ⟨i, h⟩).2.isLt h'
  · rfl

theorem history_natView {m k : ℕ} (G : Fin m → Fin k → Fin D → ℝ) (c : C) (q : Fin (m * s c)) :
    history S c (natView S hle m G) q = flatHistory (S := S.cdc s hD hs hle) G c q := by
  funext t
  unfold history natView natVec flatHistory CDC.Spec.history
  rw [cdc_outputClass]
  by_cases hc : S.outputClass t = c
  · subst hc
    rw [ite_eq_left rfl, ite_eq_left rfl, dite_eq_left q.isLt]
  · rw [ite_eq_right hc, ite_eq_right hc]

theorem moments_natView {m a : ℕ} (G : Fin m → Fin a → Fin D → ℝ) (b : ℕ) :
    moments S (fun c => m * s c) (natView S hle m G) b = bmom (S.cdc s hD hs hle).blocks m G b := by
  induction b using Nat.strong_induction_on with
  | h b ih =>
    unfold moments bmom
    split_ifs with hb
    · have hμ : (fun t : Fin b => moments S (fun c => m * s c) (natView S hle m G) t) =
          fun t : Fin b => bmom (S.cdc s hD hs hle).blocks m G t := funext fun t => ih t t.isLt
      rw [hμ]
      change _ = (∑ j, CDC.Spec.moment (S.cdc s hD hs hle) b _ (fun t => G j (Fin.castLE hb t))) / m
      rw [sum_moment]
      have hh := history_natView S hD hs hle (fun j t => G j (Fin.castLE hb t)) (S.momentClass b)
      have hv : (fun t => natView S hle m G (Fin.castLE hb t)) =
          natView S hle m (fun j t => G j (Fin.castLE hb t)) := rfl
      rw [hv]
      simp_rw [hh]
      rw [Nat.cast_mul, div_div, mul_comm (m : ℝ)]
    · rfl

theorem input_natView {m k : ℕ} (G : Fin m → Fin k → Fin D → ℝ) {c : C} (hc : S.inputClass k = c)
    (q : Fin (m * s c)) :
    input S (fun c => m * s c) (natView S hle m G) q =
      flatIn m (s c) (binp (S.cdc s hD hs hle).blocks m G) q := by
  subst hc
  refine Eq.trans ?_ (flat_binp (S := S.cdc s hD hs hle) G q).symm
  unfold input
  simp only [moments_natView S hD hs hle, history_natView S hD hs hle]
  rfl

theorem next_natView {m k : ℕ} (W : DIdx (S.cdc s hD hs hle).blocks m → ℝ)
    (G : Fin m → Fin k → Fin D → ℝ) :
    next S (fun c => m * s c) W (natView S hle m G) =
      natVec hle m (S.outputClass k) (bnext (S.cdc s hD hs hle).blocks m W G) := by
  unfold next bnext
  by_cases htr : S.tr k
  · have hin : S.inputClass k = S.target (S.mat k) := by simp [Spec.inputClass, htr]
    have hout : S.outputClass k = S.source (S.mat k) := by simp [Spec.outputClass, htr]
    have hx := funext (input_natView S hD hs hle G hin)
    simp only [htr, ite_true]
    rw [hout, extend_eq_natVec hle, ← hx]
    rfl
  · have hin : S.inputClass k = S.source (S.mat k) := by simp [Spec.inputClass, htr]
    have hout : S.outputClass k = S.target (S.mat k) := by simp [Spec.outputClass, htr]
    have hx := funext (input_natView S hD hs hle G hin)
    simp only [htr, ite_false, Bool.false_eq_true]
    rw [hout, extend_eq_natVec hle, ← hx]
    rfl

/-- **Profile ↔ Blocks.** At widths m * s(c) the engine execution is the dense CDC block execution. -/
theorem execute_eq_natView (m : ℕ) (W : DIdx (S.cdc s hD hs hle).blocks m → ℝ) :
    ∀ k, execute S (fun c => m * s c) W k = natView S hle m (bvars (S.cdc s hD hs hle).blocks m W k)
  | 0 => funext fun t => t.elim0
  | k + 1 => by
    funext t
    refine Fin.lastCases ?_ (fun t => ?_) t
    · change Fin.snoc (α := fun _ => ℕ → ℝ) (execute S (fun c => m * s c) W k) (next S (fun c => m * s c) W (execute S (fun c => m * s c) W k)) (Fin.last k) = _
      rw [Fin.snoc_last, execute_eq_natView m W k, next_natView]
      unfold natView
      simp only [bvars, Fin.snoc_last, Fin.val_last]
    · change Fin.snoc (α := fun _ => ℕ → ℝ) (execute S (fun c => m * s c) W k) (next S (fun c => m * s c) W (execute S (fun c => m * s c) W k)) t.castSucc = _
      rw [Fin.snoc_castSucc, execute_eq_natView m W k]
      unfold natView
      simp only [bvars, Fin.snoc_castSucc, Fin.val_castSucc]

/-- The CDC class rows are the executed class histories. -/
theorem classRows_eq_history (m K : ℕ) (c : C) (W : DIdx (S.cdc s hD hs hle).blocks m → ℝ)
    (q : Fin (m * s c)) :
    classRows (S.cdc s hD hs hle) m K c W q = history S c (execute S (fun c => m * s c) W K) q := by
  rw [execute_eq_natView S hD hs hle m W K, history_natView S hD hs hle]
  rfl

end TensorEngine.VardimReal
