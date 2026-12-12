/- The resampled program's new coordinate is affine in its fresh Gaussian column (round 6, area NonSmooth).

   In the resampled program (`resGen`, the row map at the empirical parameters, `rowInv_all`) the G-var of
   instruction k at row i depends on the fresh column c (column k of the driving array) only through
   L̂_kk (c_i − Σ_t ĥ_kt D_ti), ĥ_kt = (1/n) Σ_j D_tj c_j the answer to the earlier uses t of the opposite class
   (D their empirical directions). So it is affine in c_i with slope L̂_kk (1 − (1/n) Σ_t D_ti²) (`newCoord_update`):
   the fresh column keeps a density at row i unless the pivot is zero or row i carries all the mass of the
   opposite-class directions. Holds for any nonlinearities. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.X.MRowBase

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  {n : ℕ}

/-- The G-var of instruction k at row i of the resampled program, from the first k columns E and the fresh column c. -/
def newCoord (k : ℕ) (i : Fin n) (E : Fin n → Fin k → ℝ) (c : Fin n → ℝ) : ℝ :=
  resGen mat tr (xM σ φ ψ) (k + 1) (snocCol (E, c)) i (Fin.last k)

/-- The empirical pivot of instruction k from the first k columns. -/
def pivHat (K k : ℕ) (E : Fin n → Fin k → ℝ) : ℝ :=
  cholRec (cls mat tr) (empGramM σ φ (thetaHatG mat tr σ φ ψ K k E)
    (fun j => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E j))) k k

/-- The empirical direction of use t at row j, from the first k columns. -/
def dirHat (K k : ℕ) (E : Fin n → Fin k → ℝ) (t : ℕ) (j : Fin n) : ℝ :=
  sg (stG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E j)) 1 t

/-- (1/n) Σ_t D_ti² over the earlier uses t of the class opposite to k: the mass of row i in their directions. -/
def oppMass (K k : ℕ) (E : Fin n → Fin k → ℝ) (i : Fin n) : ℝ :=
  ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then dirHat mat tr σ φ ψ K k E t i ^ 2 / n else 0

lemma newG_growP {k : ℕ} (θ : ParG k) (r : Fin (k + 1) → Fin 5 → ℝ) (S : Fin k → Fin 2 → ℝ) (e : ℕ → ℝ) :
    newG mat tr (growP θ r) S e = (∑ s : Fin k, if cls mat tr s = cls mat tr k then
        r (Fin.castSucc s) 0 * gamRow mat tr θ S e s else 0)
      + r (Fin.last k) 0 * (e k - ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
          r (Fin.castSucc t) 1 * sg S 1 t else 0)
      + ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then r (Fin.castSucc t) 2 * sg S 1 t else 0 := by
  have hnew : ∀ (q : Fin 5) (t : Fin (k + 1)), pg (growP θ r) q k t = r t q := fun q t =>
    pg_growP_new θ r q t.isLt
  have hs : ∀ (q : Fin 5) (s : Fin k), pg (growP θ r) q k s = r (Fin.castSucc s) q := fun q s =>
    hnew q (Fin.castSucc s)
  unfold newG aRow
  congr 1
  congr 1
  · refine sum_congr rfl fun s _ => ?_
    split_ifs
    · rw [hs 0 s]
      congr 1
      exact gamRow_congr mat tr (fun t ht q => pg_growP_old θ r q s.isLt (lt_of_le_of_lt ht s.isLt))
        (fun _ _ => rfl) rfl
    · rfl
  · rw [show pg (growP θ r) 0 k k = r (Fin.last k) 0 from hnew 0 (Fin.last k)]
    congr 2
    refine sum_congr rfl fun t _ => ?_
    split_ifs
    · rw [hs 1 t]
    · rfl
  · refine sum_congr rfl fun t _ => ?_
    split_ifs
    · rw [hs 2 t]
    · rfl

/-- The new coordinate as an affine function of the fresh column: the part not involving c, plus
    L̂_kk (c_i − Σ_t ĥ_kt D_ti). -/
lemma newCoord_eq {K k : ℕ} (hk : k < K) (i : Fin n) (E : Fin n → Fin k → ℝ) (c : Fin n → ℝ) :
    newCoord mat tr σ φ ψ k i E c
      = ((∑ s : Fin k, if cls mat tr s = cls mat tr k then
            cholRec (cls mat tr) (empGramM σ φ (thetaHatG mat tr σ φ ψ K k E)
              (fun j => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E j))) k s
            * gamRow mat tr (thetaHatG mat tr σ φ ψ K k E) (stG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i))
              (eg (E i)) s else 0)
        + ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
            (newRowHat mat tr σ φ ψ K k (thetaHatG mat tr σ φ ψ K k E) (snocCol (E, 0)) (Fin.castSucc t) 2)
              * dirHat mat tr σ φ ψ K k E t i else 0)
        + pivHat mat tr σ φ ψ K k E * (c i - ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
            ((∑ j, dirHat mat tr σ φ ψ K k E t j * c j) / n) * dirHat mat tr σ φ ψ K k E t i else 0) := by
  set θ := thetaHatG mat tr σ φ ψ K k E with hθ
  have hinv := congrFun (rowInv_all mat tr σ φ ψ (K := K) (k + 1) hk (snocCol (E, c))).1 i
  have hθc : thetaHatG mat tr σ φ ψ K (k + 1) (snocCol (E, c))
      = growP θ (newRowHat mat tr σ φ ψ K k θ (snocCol (E, c))) := by
    have he : (fun i' => Fin.init (snocCol (E, c) i')) = E := initCol_snocCol E c
    show growP (thetaHatG mat tr σ φ ψ K k (fun i' => Fin.init (snocCol (E, c) i'))) _ = _
    rw [he]
  have hinit : (Fin.init (snocCol (E, c) i) : Fin k → ℝ) = E i := congrFun (initCol_snocCol E c) i
  have hlast : snocCol (E, c) i (Fin.last k) = c i := by simp [snocCol]
  have hz : ∀ (θ0 : ParG (k + 1)) (e' : Fin (k + 1) → ℝ), zG mat tr σ φ (k + 1) θ0 e' (Fin.last k)
      = newG mat tr θ0 (stG mat tr σ φ k (restP θ0) (Fin.init e')) (eg e') := fun θ0 e' => by
    simp only [zG, stG, Fin.snoc_last]
    rfl
  unfold newCoord
  rw [hinv, hθc, hz, restP_growP, hinit, newG_growP]
  have hgam : ∀ s : Fin k, gamRow mat tr θ (stG mat tr σ φ k θ (E i)) (eg (snocCol (E, c) i)) s
      = gamRow mat tr θ (stG mat tr σ φ k θ (E i)) (eg (E i)) s := fun s =>
    gamRow_congr mat tr (fun _ _ _ => rfl) (fun _ _ => rfl) (by rw [← hinit, eg_init _ s.isLt])
  simp only [hgam, eg_last, hlast]
  have he : ∀ j, (Fin.init (snocCol (E, c) j) : Fin k → ℝ) = E j := fun j => congrFun (initCol_snocCol E c) j
  set r := newRowHat mat tr σ φ ψ K k θ (snocCol (E, c)) with hr
  have hr0 : ∀ t, r t 0 = cholRec (cls mat tr) (empGramM σ φ θ (fun j => zG mat tr σ φ k θ (E j))) k t := by
    intro t
    show cholRec (cls mat tr) (empGramM σ φ θ (fun j => zG mat tr σ φ k θ (Fin.init (snocCol (E, c) j)))) k t = _
    simp only [he]
  have hr1 : ∀ t : Fin k, cls mat tr t = oppClass mat tr k →
      r (Fin.castSucc t) 1 = (∑ j, dirHat mat tr σ φ ψ K k E t j * c j) / n := by
    intro t ht
    show (if cls mat tr (Fin.castSucc t) = oppClass mat tr k then
      (∑ j, sg (stG mat tr σ φ k θ (Fin.init (snocCol (E, c) j))) 1 (Fin.castSucc t)
        * snocCol (E, c) j (Fin.last k)) / n else 0) = _
    simp only [Fin.val_castSucc, ht, ↓reduceIte, he]
    congr 1
    refine sum_congr rfl fun j _ => ?_
    simp [snocCol, dirHat, hθ]
  rw [hr0 (Fin.last k)]
  simp only [hr0]
  have hsum : (∑ t : Fin k, if cls mat tr t = oppClass mat tr k then r (Fin.castSucc t) 1
        * sg (stG mat tr σ φ k θ (E i)) 1 t else 0)
      = ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
          (∑ j, dirHat mat tr σ φ ψ K k E t j * c j) / n * dirHat mat tr σ φ ψ K k E t i else 0 := by
    refine sum_congr rfl fun t _ => ?_
    split_ifs with ht
    · rw [hr1 t ht]
      rfl
    · rfl
  have he0 : ∀ j, (Fin.init (snocCol (E, (0 : Fin n → ℝ)) j) : Fin k → ℝ) = E j := fun j =>
    congrFun (initCol_snocCol E 0) j
  have hr2 : ∀ t, r t 2 = newRowHat mat tr σ φ ψ K k θ (snocCol (E, 0)) t 2 := fun t => by
    simp only [hr, newRowHat, he, he0, Matrix.cons_val_two, Matrix.tail_cons, Matrix.head_cons]
  rw [hsum]
  simp only [hr2]
  unfold pivHat dirHat
  simp only [← hθ, Fin.val_castSucc, Fin.val_last]
  ring

lemma sum_mul_update {a c : Fin n → ℝ} (i : Fin n) (x : ℝ) :
    ∑ j, a j * Function.update c i x j = ∑ j, a j * Function.update c i 0 j + a i * x := by
  have h : ∀ j, a j * Function.update c i x j = a j * Function.update c i 0 j + if j = i then a i * x else 0 := by
    intro j
    by_cases hj : j = i
    · subst hj
      simp
    · simp [hj]
  rw [sum_congr rfl fun j _ => h j, sum_add_distrib, sum_ite_eq']
  simp

/-- **The new coordinate is affine in c_i** with slope L̂_kk (1 − (1/n) Σ_t D_ti²) (t: earlier uses of the class
    opposite to k). -/
lemma newCoord_update {K k : ℕ} (hk : k < K) (i : Fin n) (E : Fin n → Fin k → ℝ) (c : Fin n → ℝ) (x : ℝ) :
    newCoord mat tr σ φ ψ k i E (Function.update c i x) = newCoord mat tr σ φ ψ k i E (Function.update c i 0)
      + pivHat mat tr σ φ ψ K k E * (1 - oppMass mat tr σ φ ψ K k E i) * x := by
  rw [newCoord_eq mat tr σ φ ψ hk, newCoord_eq mat tr σ φ ψ hk]
  simp only [sum_mul_update i x, Function.update_self]
  unfold oppMass
  have hterm : ∀ t : Fin k, (if cls mat tr t = oppClass mat tr k then
        ((∑ j, dirHat mat tr σ φ ψ K k E t j * Function.update c i 0 j + dirHat mat tr σ φ ψ K k E t i * x) / n)
          * dirHat mat tr σ φ ψ K k E t i else 0)
      = (if cls mat tr t = oppClass mat tr k then
          ((∑ j, dirHat mat tr σ φ ψ K k E t j * Function.update c i 0 j) / n) * dirHat mat tr σ φ ψ K k E t i
        else 0)
        + x * (if cls mat tr t = oppClass mat tr k then dirHat mat tr σ φ ψ K k E t i ^ 2 / n else 0) := by
    intro t
    split_ifs
    · ring
    · ring
  simp only [hterm, sum_add_distrib, ← mul_sum]
  ring

/-- Coordinate k of g is Σ_s β_ks g_s over the earlier uses s of its class. -/
def RelAt (β : ℕ → ℕ → ℝ) (k : ℕ) {m : ℕ} (g : Fin m → ℝ) : Prop :=
  eg g k = ∑ s : Fin k, if cls mat tr s = cls mat tr k then β k s * eg g s else 0

variable {mat tr} {K : ℕ}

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

end TensorEngine.Programs.GenX.NonSmooth
