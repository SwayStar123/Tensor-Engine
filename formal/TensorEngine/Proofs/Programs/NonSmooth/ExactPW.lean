/- Rank stability of moment-free programs with piecewise nonlinearities, part 2: the executed rows are values of the
   limit row map at Gaussian rows that avoid null sets (round 6).

   Row i of the resampled program (law of the executed G-vars, `resampleGen_law`) is the limit row map at the
   Gaussian row ξ_i (`preRow`) built column by column (`colRow`): coordinate k solves the affine equation of the limit
   coordinate k (nonzero limit pivot: `newCoord` = base + L*_kk ξ_k), or is the fresh Gaussian entry (zero limit pivot:
   then both coordinates are the combination Σ β_s of earlier ones, at the executed rows by exactness and at the limit
   by `limit_grel_pw`, off a null set). Off the bad event `badPW` every resampled row is a limit-row-map value at its
   ξ_i (`zG_preRow`). The new coordinate of the resampled program is affine in the fresh column with slope
   L̂_kk (1 − mass of row i in the opposite-class directions) (`newCoord_update`), so ξ_i has an absolutely
   continuous law on the good event (`colRow_null`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.NonSmooth.ColAC
import TensorEngine.Proofs.Programs.NonSmooth.RankPW
import TensorEngine.Proofs.Programs.NonSmooth.RowCol

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (eφ eψ : (a : ℕ) → PExpr (a + a)) (K : ℕ) {n : ℕ}

/-- The limit pivot of instruction k: the slope of the limit row map's coordinate k in the Gaussian coordinate k. -/
def lsl (k : ℕ) : ℝ := pg (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K (k + 1)) 0 k k

/-- Coordinate k of the stage-(k+1) limit row map at the Gaussian row (y, 0). -/
def lbase (k : ℕ) (y : Fin k → ℝ) : ℝ :=
  zG mat tr σ (pwFun eφ) (k + 1) (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K (k + 1))
    (Fin.snoc (α := fun _ => ℝ) y 0) (Fin.last k)

/-- Coordinate k of the Gaussian row ξ_i that the limit row map sends to row i of the resampled program, from the
    first k columns E, the earlier coordinates y and the fresh column c. -/
def preF (i : Fin n) (k : ℕ) (E : Fin n → Fin k → ℝ) (y : Fin k → ℝ) (c : Fin n → ℝ) : ℝ :=
  if lsl mat tr σ eφ eψ K k = 0 then c i
  else (newCoord mat tr σ (pwFun eφ) (pwFun eψ) k i E c - lbase mat tr σ eφ eψ K k y) / lsl mat tr σ eφ eψ K k

/-- The good event of stage k at row i: k < K, and for a nonzero limit pivot the resampled coordinate k of row i
    moves with its fresh Gaussian entry. -/
def goodPW (i : Fin n) (k : ℕ) : Set (Fin n → Fin k → ℝ) :=
  {E | k < K ∧ (lsl mat tr σ eφ eψ K k ≠ 0 →
    newCoord mat tr σ (pwFun eφ) (pwFun eψ) k i E (Function.update 0 i 1)
      - newCoord mat tr σ (pwFun eφ) (pwFun eψ) k i E (Function.update 0 i 0) ≠ 0)}

/-- Coordinate k of g is Σ_s β_ks g_s over the earlier uses s of its class. -/
def RelAt (β : ℕ → ℕ → ℝ) (k : ℕ) {m : ℕ} (g : Fin m → ℝ) : Prop :=
  eg g k = ∑ s : Fin k, if cls mat tr s = cls mat tr k then β k s * eg g s else 0

/-- The Gaussian rows of stage k + 1 at which a zero-pivot coordinate k of the limit row map breaks its relation. -/
def nullPW (β : ℕ → ℕ → ℝ) : (k : ℕ) → Set (Fin k → ℝ)
  | 0 => ∅
  | k + 1 => {ξ | lsl mat tr σ eφ eψ K k = 0 ∧
      ¬ RelAt mat tr β k (zG mat tr σ (pwFun eφ) (k + 1) (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K (k + 1)) ξ)}

/-- The bad event of stage k: at some stage c < k and some row, the good event fails, the resampled row breaks the
    relation of a zero-pivot coordinate c, or the Gaussian row ξ_i hits the null set of stage c + 1. -/
def badPW (β : ℕ → ℕ → ℝ) : (k : ℕ) → Set (Fin n → Fin k → ℝ)
  | 0 => ∅
  | k + 1 => {E | initCol E ∈ badPW β k ∨ ∃ i, initCol E ∉ goodPW mat tr σ eφ eψ K i k ∨
      (lsl mat tr σ eφ eψ K k = 0 ∧ ¬ RelAt mat tr β k (resGen mat tr (xM σ (pwFun eφ) (pwFun eψ)) (k + 1) E i)) ∨
      colRow (preF mat tr σ eφ eψ K i) (k + 1) E ∈ nullPW mat tr σ eφ eψ K β (k + 1)}

variable {mat tr σ eφ eψ K}

lemma allGood_of_not_badPW {β : ℕ → ℕ → ℝ} (i : Fin n) :
    ∀ k (E : Fin n → Fin k → ℝ), E ∉ badPW mat tr σ eφ eψ K β k → E ∈ allGood (goodPW mat tr σ eφ eψ K i) k
  | 0, _, _ => Set.mem_univ _
  | k + 1, E, hE => by
      simp only [badPW, Set.mem_ofPred_eq, not_or, not_exists] at hE
      exact ⟨allGood_of_not_badPW i k _ hE.1, not_not.1 (hE.2 i).1⟩

lemma snocCol_initCol {k : ℕ} (E : Fin n → Fin (k + 1) → ℝ) : snocCol (initCol E, fun i => E i (Fin.last k)) = E := by
  funext i
  exact Fin.snoc_init_self (α := fun _ => ℝ) (E i)

lemma eg_snoc_last {k : ℕ} (y : Fin k → ℝ) (x : ℝ) : eg (Fin.snoc (α := fun _ => ℝ) y x : Fin (k + 1) → ℝ) k = x := by
  rw [eg_last, Fin.snoc_last]

lemma eg_snoc_lt {k : ℕ} (y : Fin k → ℝ) (x : ℝ) (s : Fin k) :
    eg (Fin.snoc (α := fun _ => ℝ) y x : Fin (k + 1) → ℝ) s = y s := by
  rw [show ((s : ℕ)) = ((Fin.castSucc s : Fin (k + 1)) : ℕ) from rfl, eg_of_lt, Fin.snoc_castSucc]

/-- The relation at a snoc row reads the new entry and the earlier ones. -/
lemma relAt_snoc {β : ℕ → ℕ → ℝ} {k : ℕ} (y : Fin k → ℝ) (x : ℝ) :
    RelAt mat tr β k (Fin.snoc (α := fun _ => ℝ) y x : Fin (k + 1) → ℝ)
      ↔ x = ∑ s : Fin k, if cls mat tr s = cls mat tr k then β k s * y s else 0 := by
  unfold RelAt
  rw [eg_snoc_last]
  simp only [eg_snoc_lt]

/-- The limit row map at stage k + 1 on (y, x): the stage-k row map on y, then base + L*_kk x. -/
lemma zG_snoc (k : ℕ) (y : Fin k → ℝ) (x : ℝ) :
    zG mat tr σ (pwFun eφ) (k + 1) (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K (k + 1)) (Fin.snoc (α := fun _ => ℝ) y x)
      = Fin.snoc (α := fun _ => ℝ) (zG mat tr σ (pwFun eφ) k (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k) y)
          (lbase mat tr σ eφ eψ K k y + lsl mat tr σ eφ eψ K k * x) := by
  set θ := thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K (k + 1)
  have hr : restP θ = thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k := restP_growP _ _
  funext c
  refine Fin.lastCases ?_ (fun c => ?_) c
  · rw [Fin.snoc_last]
    have h := zG_update_self mat tr σ (pwFun eφ) θ (Fin.snoc (α := fun _ => ℝ) y 0) (Fin.last k) x
    rw [Fin.update_snoc_last, Fin.snoc_last, sub_zero] at h
    exact h
  · rw [Fin.snoc_castSucc, ← hr]
    have h := congrFun (init_zGM mat tr σ (pwFun eφ) θ (Fin.snoc (α := fun _ => ℝ) y x)) c
    rw [Fin.init_snoc] at h
    exact h

variable (σ)

/-- The first k coordinates of a resampled row are the resampled row of the first k columns. -/
lemma init_resGen {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {k : ℕ} (hk : k + 1 ≤ K)
    (E : Fin n → Fin (k + 1) → ℝ) (i : Fin n) :
    Fin.init (resGen mat tr (xM σ φ ψ) (k + 1) E i) = resGen mat tr (xM σ φ ψ) k (initCol E) i := by
  rw [(rowInv_all mat tr σ φ ψ (K := K) (k + 1) hk E).1, (rowInv_all mat tr σ φ ψ (K := K) k (Nat.le_of_succ_le hk) _).1]
  show Fin.init (zG mat tr σ φ (k + 1) (growP (thetaHatG mat tr σ φ ψ K k (initCol E)) _) (E i)) = _
  rw [init_zGM, restP_growP]
  rfl

/-- A resampled row is the resampled row of the first k columns, then the new coordinate. -/
lemma resGen_snoc {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {k : ℕ} (hk : k + 1 ≤ K)
    (E : Fin n → Fin (k + 1) → ℝ) (i : Fin n) :
    resGen mat tr (xM σ φ ψ) (k + 1) E i = Fin.snoc (α := fun _ => ℝ) (resGen mat tr (xM σ φ ψ) k (initCol E) i)
      (newCoord mat tr σ φ ψ k i (initCol E) fun j => E j (Fin.last k)) := by
  rw [← init_resGen (K := K) σ hk E i]
  unfold newCoord
  rw [snocCol_initCol, Fin.snoc_init_self]

variable {σ}

/-- **Off the bad event every resampled row is a value of the limit row map**, at the Gaussian row built by
    `preF`. -/
theorem zG_preRow {β : ℕ → ℕ → ℝ} : ∀ k, k ≤ K → ∀ (E : Fin n → Fin k → ℝ), E ∉ badPW mat tr σ eφ eψ K β k →
    ∀ i, zG mat tr σ (pwFun eφ) k (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k)
      (colRow (preF mat tr σ eφ eψ K i) k E) = resGen mat tr (xM σ (pwFun eφ) (pwFun eψ)) k E i
  | 0, _, _, _, _ => funext fun c => c.elim0
  | k + 1, hk, E, hE, i => by
      simp only [badPW, Set.mem_ofPred_eq, not_or, not_exists] at hE
      obtain ⟨hE0, hEi⟩ := hE
      obtain ⟨-, hrel, hnull⟩ := hEi i
      have ih := zG_preRow k (Nat.le_of_succ_le hk) (initCol E) hE0 i
      set y := colRow (preF mat tr σ eφ eψ K i) k (initCol E)
      set c : Fin n → ℝ := fun j => E j (Fin.last k)
      have hcol : colRow (preF mat tr σ eφ eψ K i) (k + 1) E
          = Fin.snoc (α := fun _ => ℝ) y (preF mat tr σ eφ eψ K i k (initCol E) y c) := rfl
      rw [hcol, zG_snoc, ih, resGen_snoc σ hk E i]
      congr 1
      by_cases h0 : lsl mat tr σ eφ eψ K k = 0
      · have hn : ¬ (lsl mat tr σ eφ eψ K k = 0 ∧ ¬ RelAt mat tr β k
            (zG mat tr σ (pwFun eφ) (k + 1) (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K (k + 1))
              (Fin.snoc (α := fun _ => ℝ) y (preF mat tr σ eφ eψ K i k (initCol E) y c)))) := by
          rw [← hcol]
          exact hnull
        have hl := not_not.1 (not_and.1 hn h0)
        rw [zG_snoc, ih, relAt_snoc] at hl
        have hr := not_not.1 (not_and.1 hrel h0)
        rw [resGen_snoc σ hk E i, relAt_snoc] at hr
        rw [hl, ← hr]
      · simp only [preF, h0, ↓reduceIte]
        field_simp
        ring

end TensorEngine.Programs.GenX.NonSmooth
