/- Row functionals of frozen programs, shared by the MLP Adam limits (`AdamMlp`, `NormAdamExec`, `AdamBatch`):
   `GenPL` (q is pseudo-Lipschitz in v whenever the row and the events are) and its calculus; the frozen moments
   are the stored limit moments (`eg_momStar`); and the LLN for row functionals of the rows of a frozen program whose
   events are pseudo-Lipschitz functions of the row (`frozen_rows_lln`). -/
import TensorEngine.Proofs.Programs.Degenerate.Frozen
import TensorEngine.Proofs.Programs.InProb.Prob

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

/-- q is pseudo-Lipschitz in v whenever the row and the events are. -/
def GenPL (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : Prop :=
  ∀ (m : ℕ) (U Zs : (Fin m → ℝ) → ℕ → ℝ), (∀ b, Plx fun v => U v b) → (∀ e, Plx fun v => Zs v e) →
    Plx fun v => q (U v) (Zs v)

lemma genPL_col (s : ℕ) : GenPL fun u _ => u s := fun _ _ _ hU _ => hU s
lemma genPL_ev (e : ℕ) : GenPL fun _ z => z e := fun _ _ _ _ hZ => hZ e
lemma genPL_const (a : ℝ) : GenPL fun _ _ => a := fun _ _ _ _ _ => plx_const a
lemma genPL_mul {q q' : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPL q) (hq' : GenPL q') :
    GenPL fun u z => q u z * q' u z := fun _ _ _ hU hZ => (hq _ _ _ hU hZ).mul (hq' _ _ _ hU hZ)
lemma genPL_comp {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPL q) {g : ℝ → ℝ} (hg : Lip g) :
    GenPL fun u z => g (q u z) := fun _ _ _ hU hZ => (hq _ _ _ hU hZ).comp hg

namespace GenPL

lemma sub {q q' : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPL q) (hq' : GenPL q') : GenPL fun u z => q u z - q' u z :=
  fun _ _ _ hU hZ => (hq _ _ _ hU hZ).sub (hq' _ _ _ hU hZ)

lemma fsum {ι : Type*} (s : Finset ι) {Q : ι → (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (h : ∀ i ∈ s, GenPL (Q i)) :
    GenPL fun u z => ∑ i ∈ s, Q i u z :=
  fun _ U Zs hU hZ => LocPL.finset_sum s (F := fun i _ v => Q i (U v) (Zs v)) fun i hi => h i hi _ U Zs hU hZ

/-- A pseudo-Lipschitz map of row functionals. -/
lemma vec {t : ℕ} {Q : Fin t → (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (h : ∀ r, GenPL (Q r)) {ψ : (Fin t → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz ψ L p) : GenPL fun u z => ψ fun r => Q r u z :=
  fun _ U Zs hU hZ => LocPL.comp_pl hψ (F := fun r _ v => Q r (U v) (Zs v)) fun r => h r _ U Zs hU hZ

/-- A row functional reading the events with entry E overwritten by c is pseudo-Lipschitz. -/
lemma update {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPL q) (E : ℕ) (c : ℝ) :
    GenPL fun u z => q u (Function.update z E c) :=
  fun _ _ _ hU hZ => hq _ _ _ hU fun e => by
    by_cases he : e = E
    · subst he
      simpa using plx_const c
    · simpa [he] using hZ e

end GenPL

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- The frozen moments are the stored limit moments. -/
lemma eg_momStar {K k b : ℕ} (hk : k ≤ K) (hb : b < k) :
    eg (fun b' : Fin k => momStar mat tr σ φ ψ K b') b = pg (thetaStarG mat tr σ φ ψ K K) 4 b b := by
  simp only [eg, dif_pos hb]
  exact (pg_star4_eq mat tr σ φ ψ (lt_of_lt_of_le hb hk)).symm

/-- The input map φ_k(m; u) = Φ_k(u, Ev(u, m)) of a row functional Φ_k of the row and its events Ev(u, m), the row
    and the moments extended by 0. -/
abbrev rowPhi (Φ : ℕ → (ℕ → ℝ) → (ℕ → ℝ) → ℝ) (Ev : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ) :
    (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u => Φ k (eg u) (Ev (eg u) (eg m))

/-- The inputs of the frozen program of `rowPhi Φ Ev` are Φ_k of its rows and their events at the limit moments m*,
    when Φ_k(u, Ev(u, m)) reads only the row and the moments below k. -/
lemma xin_frozen_rowPhi (Φ : ℕ → (ℕ → ℝ) → (ℕ → ℝ) → ℝ) (Ev : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ) {K k : ℕ} (hk : k < K)
    {mS : ℕ → ℝ} (hm : ∀ b < K, mS b = pg (thetaStarG mat tr σ (rowPhi Φ Ev) ψ K K) 4 b b)
    (hc : ∀ u u' m m' : ℕ → ℝ, (∀ b < k, u b = u' b) → (∀ b < k, m b = m' b) → Φ k u (Ev u m) = Φ k u' (Ev u' m'))
    {n : ℕ} (Ws : Idx M n → ℝ) (j : Fin n) :
    xin (xM σ (phiFrozen mat tr σ (rowPhi Φ Ev) ψ K) ψ)
        (gvarsT mat tr (xM σ (phiFrozen mat tr σ (rowPhi Φ Ev) ψ K) ψ) n k Ws) k j
      = σ k * Φ k (eg (gvarsT mat tr (xM σ (phiFrozen mat tr σ (rowPhi Φ Ev) ψ K) ψ) n K Ws j))
          (Ev (eg (gvarsT mat tr (xM σ (phiFrozen mat tr σ (rowPhi Φ Ev) ψ K) ψ) n K Ws j)) mS) := by
  rw [xin_xM_gvarsT mat tr Ws _ _ _ hk.le j]
  simp only [phiFrozen, hk, ↓reduceIte]
  congr 1
  refine hc _ _ _ _ (fun b hb => ?_) fun b hb => (eg_momStar mat tr σ _ ψ hk.le hb).trans (hm b (hb.trans hk)).symm
  simp only [eg, hb, hb.trans hk, ↓reduceDIte]
  rfl

variable {φ ψ}

/-- The coordinates of the limit row map of a jointly pseudo-Lipschitz program are pseudo-Lipschitz. -/
lemma plx_eg_zG (hφ : JointPL φ) {K : ℕ} (θ : ParG K) (b : ℕ) : Plx fun ξ => eg (zG mat tr σ φ K θ ξ) b := by
  by_cases hK : b < K
  · simp only [eg, dif_pos hK]
    obtain ⟨L, p, hpl⟩ := LocPL.pl_at (locPL_comp_zGM mat tr σ φ hφ θ (Programs.pseudoLipschitz_coord ⟨b, hK⟩))
    exact LocPL.of_pl hpl
  · simp only [eg, dif_neg hK]
    exact plx_const 0

/-- **LLN for row functionals of a frozen program's rows**: if the events Z are pseudo-Lipschitz in the row, then for
    `GenPL` functionals q_e and pseudo-Lipschitz f, (1/n) Σ_i f(q(row i, Z(row i))) → E f(q(limit row, Z(limit row))),
    with no rank hypothesis (the frozen program is moment-free). -/
theorem frozen_rows_lln (hφ : JointPL φ) (hψ : JointPL ψ) {K D : ℕ} (Z : (ℕ → ℝ) → ℕ → ℝ)
    (hZ : ∀ U : (Fin K → ℝ) → ℕ → ℝ, (∀ b, Plx fun v => U v b) → ∀ e, Plx fun v => Z (U v) e)
    (q : Fin D → (ℕ → ℝ) → (ℕ → ℝ) → ℝ) (hq : ∀ e, GenPL (q e))
    (f : (Fin D → ℝ) → ℝ) {Lf : ℝ} {pf : ℕ} (hf : PseudoLipschitz f Lf pf) :
    InProb.ToConst (M := M) (fun n Ws => (∑ i, f fun e =>
        q e (eg (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n K Ws i))
          (Z (eg (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n K Ws i)))) / n)
      (∫ ξ, f (fun e => q e (eg (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ))
        (Z (eg (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ)))) ∂(stdPi K)) := by
  have hU : ∀ b, Plx fun v : Fin K → ℝ => eg v b := fun b => by
    by_cases hb : b < K
    · simp only [eg, dif_pos hb]
      exact plx_coord _
    · simp only [eg, dif_neg hb]
      exact plx_const 0
  have hH : Plx fun v : Fin K → ℝ => f fun e => q e (eg v) (Z (eg v)) :=
    LocPL.comp_pl hf (F := fun e _ v => q e (eg v) (Z (eg v))) fun e => hq e _ _ _ hU (hZ _ hU)
  obtain ⟨L, p, hpl⟩ := hH.pl
  have h := (good_frozen_of_jointPL mat tr σ hψ (jointPL_phiFrozen_of mat tr σ hφ) (le_refl K)).2 _ L p hpl
  exact h

end TensorEngine.Programs.GenX
