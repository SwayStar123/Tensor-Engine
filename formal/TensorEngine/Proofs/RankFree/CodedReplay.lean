import TensorEngine.Proofs.Programs.ClipMom.Seed
import TensorEngine.Proofs.RankFree.Program
import TensorEngine.Proofs.StableDegree.Moments.GVar

open Finset
open scoped Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

/-- A fresh orientation with a constant-one input has residual and pivot one. -/
lemma fresh_const_residual {m n k : ℕ} (c : ℕ → Fin m) (x : ℕ → Row n) (hn : n ≠ 0)
    (hcls : ∀ j < k, c j ≠ c k) (hx : x k = fun _ => 1) :
    gsRes c x k = (fun _ => 1) ∧ gsNrm c x k = 1 ∧ gsDir c x k = fun _ => 1 := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn
  have hr : gsRes c x k = fun _ => 1 := by
    unfold gsRes
    rw [hx]
    rw [sum_eq_zero (fun j hj => by rw [gsCoef_of_ne c x (hcls j (mem_range.mp hj)), zero_smul]), sub_zero]
  have hp : gsNrm c x k = 1 := by simp [gsNrm, hr, ip, nsmul_eq_mul, hn']
  exact ⟨hr, hp, by simp [gsDir_eq, hp, hr]⟩

/-- A fresh class has no same-class drift, and with no opposite class the answer is unprojected. -/
lemma fresh_const_answer {M n k : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap)
    (hn : n ≠ 0) (G : Fin n → Row k) (hcls : ∀ j < k, cls mat tr j ≠ cls mat tr k)
    (hopp : ∀ j < k, cls mat tr j ≠ oppClass mat tr k) (hx : X k G = fun _ => 1)
    (e : Row n) :
    GenX.ansStepS mat tr X G e = e ∧ ∀ a, GenX.newCoord mat tr X G a = a k := by
  let x := GenX.xin X G
  let c := cls mat tr
  have hx' : x k = fun _ => 1 := (ClipMom.xin_self _ _).trans hx
  have hp : gsNrm c x k = 1 := (fresh_const_residual c x hn hcls hx').2.1
  have hπ : GenX.projOut mat tr X G (oppClass mat tr k) k e = e := by
    unfold GenX.projOut
    rw [sum_eq_zero (fun (j : Fin k) _ => if_neg (hopp j j.isLt)), sub_zero]
  constructor
  · unfold GenX.ansStepS
    rw [show gsNrm (cls mat tr) (GenX.xin X G) k = 1 from hp, if_neg one_ne_zero, hπ]
  · intro a
    unfold GenX.newCoord
    rw [Fin.sum_univ_castSucc]
    change (∑ j : Fin k, cholRec c (GenX.empGram X G) k j • GenX.gam mat tr X G a j) +
        cholRec c (GenX.empGram X G) k k • GenX.gam mat tr X G a k = _
    have hzero (j : Fin k) : cholRec c (GenX.empGram X G) k j = 0 :=
      cholRec_lt_ne _ _ j.isLt (hcls j j.isLt)
    have hdiag : cholRec c (GenX.empGram X G) k k = 1 := (gs_chol c x k).2.symm.trans hp
    rw [sum_eq_zero (fun j _ => by rw [hzero j, zero_smul]), hdiag, zero_add, one_smul]
    unfold GenX.gam
    rw [sum_eq_zero (fun (j : Fin k) _ => if_neg (hopp j j.isLt)), add_zero]

/-- For an initial segment of distinct matrices with constant-one gates,
resampling returns the Gaussian seed array itself. -/
lemma resGen_all_fresh {M n k : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap)
    (hn : n ≠ 0) (hcls : ∀ s < k, ∀ j < s, cls mat tr j ≠ cls mat tr s)
    (hopp : ∀ s < k, ∀ j < s, cls mat tr j ≠ oppClass mat tr s)
    (hx : ∀ s < k, ∀ (G : Fin n → Row s), X s G = fun _ => 1)
    (E : Fin n → Row k) :
    GenX.resGen mat tr X k E = E ∧ GenX.ansS mat tr X k E = E := by
  induction k with
  | zero =>
    constructor <;> funext i j <;> exact Fin.elim0 j
  | succ k ih =>
    let G := GenX.resGen mat tr X k (initCol E)
    let ξ := lastCol E
    have hr := ih (fun s hs => hcls s hs.step) (fun s hs => hopp s hs.step)
      (fun s hs => hx s hs.step) (initCol E)
    have hu := fresh_const_answer mat tr X hn G (hcls k (Nat.lt_succ_self k))
      (hopp k (Nat.lt_succ_self k)) (hx k (Nat.lt_succ_self k) G) ξ
    have hA : GenX.ansS mat tr X (k+1) E = E := by
      change (fun i => Fin.snoc (α := fun _ => ℝ) (GenX.ansS mat tr X k (initCol E) i)
        (GenX.ansStepS mat tr X G ξ i)) = E
      rw [hr.2, hu.1]
      funext i
      exact Fin.snoc_init_self (E i)
    refine ⟨?_, hA⟩
    rw [StableDeg.resGen_succ]
    change (fun i => Fin.snoc (α := fun _ => ℝ) (G i)
        (GenX.newCoord mat tr X G (GenX.colOf (GenX.ansS mat tr X (k+1) E)) i)) = E
    rw [hu.2, hA]
    have he : GenX.colOf E k = ξ := by
      funext i
      simp [GenX.colOf, ξ, lastCol]
      rfl
    rw [he, show G = initCol E from hr.1]
    funext i
    exact Fin.snoc_init_self (E i)


private lemma mean_ip_one {n : ℕ} (x : Row n) : ip x (fun _ => 1) = avg x := by
  simp [ip, avg]

/-- The last class repeats once. The residual is exactly the centered input. -/
lemma last_repeat_residual {m n k : ℕ} (c : ℕ → Fin m) (x : ℕ → Row n) (hn : n ≠ 0)
    (hc : c k = c (k+1)) (hf : ∀ j < k, c j ≠ c k)
    (hx : x k = fun _ => 1) :
    let w := x (k+1)
    let r : Row n := fun i => w i - avg w
    gsCoef c x (k+1) k = avg w ∧ gsRes c x (k+1) = r := by
  dsimp only
  have hd := (fresh_const_residual c x hn hf hx).2.2
  have hc' : gsCoef c x (k+1) k = avg (x (k+1)) := by
    rw [gsCoef_of_lt c x (Nat.lt_succ_self k) hc, hd, mean_ip_one]
  refine ⟨hc', ?_⟩
  unfold gsRes
  rw [sum_range_succ, sum_eq_zero (fun j hj => by
    rw [gsCoef_of_ne c x (fun h => hf j (mem_range.mp hj) (h.trans hc.symm)), zero_smul]),
    zero_add, hc', hd]
  funext i
  simp [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]

/-- The second query of the last matrix is a mean multiple of the first
Gaussian and a fresh innovation times its centered rms. -/
lemma replay_repeat_last {M n k : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap)
    (hn : n ≠ 0)
    (hc : cls mat tr k = cls mat tr (k+1))
    (hf : ∀ j < k, cls mat tr j ≠ cls mat tr k)
    (hop₀ : ∀ j < k, cls mat tr j ≠ oppClass mat tr k)
    (hop₁ : ∀ j < k+1, cls mat tr j ≠ oppClass mat tr (k+1))
    (hx : ∀ G : Fin n → Row k, X k G = fun _ => 1)
    (E : Fin n → Row (k+2))
    (hF : GenX.resGen mat tr X (k+1) (initCol E) = initCol E ∧
      GenX.ansS mat tr X (k+1) (initCol E) = initCol E) :
    let w := X (k+1) (initCol E)
    let r : Row n := fun i => w i - avg w
    let π := √(ip r r)
    GenX.colOf (GenX.resGen mat tr X (k+2) E) (k+1) =
      avg w • lastCol (initCol E) + π • lastCol E ∧
    GenX.ansS mat tr X (k+2) E = fun i =>
      Fin.snoc (α := fun _ => ℝ) (initCol E i) ((if π = 0 then 0 else lastCol E) i) := by
  dsimp only
  let G := initCol E
  let c := cls mat tr
  let x := GenX.xin X G
  let w := X (k+1) G
  let r : Row n := fun i => w i - avg w
  let π := √(ip r r)
  have hx₁ : x (k+1) = w := ClipMom.xin_self _ _
  have hx₀ : x k = fun _ => 1 := by
    unfold x GenX.xin
    rw [dite_eq_left (Nat.le_succ k)]
    exact hx _
  obtain ⟨hcoef, hr⟩ := last_repeat_residual c x hn hc hf hx₀
  rw [hx₁] at hcoef hr
  have hπ : gsNrm c x (k+1) = π := by rw [gsNrm, hr]
  have hdiag : cholRec c (GenX.empGram X G) (k+1) (k+1) = π :=
    (gs_chol c x _).2.symm.trans hπ
  have hprev : cholRec c (GenX.empGram X G) (k+1) k = avg w :=
    ((gs_chol c x _).1 k (Nat.lt_succ_self k)).symm.trans hcoef
  have hA : GenX.ansS mat tr X (k+2) E = fun i =>
      Fin.snoc (α := fun _ => ℝ) (G i) ((if π = 0 then 0 else lastCol E) i) := by
    change (fun i => Fin.snoc (α := fun _ => ℝ) (GenX.ansS mat tr X (k+1) (initCol E) i)
      (GenX.ansStepS mat tr X (GenX.resGen mat tr X (k+1) (initCol E)) (lastCol E) i)) = _
    rw [hF.1, hF.2]
    have hAns : GenX.ansStepS mat tr X G (lastCol E) = if π = 0 then 0 else lastCol E := by
      unfold GenX.ansStepS
      rw [show gsNrm (cls mat tr) (GenX.xin X G) (k+1) = π from hπ]
      unfold GenX.projOut
      rw [sum_eq_zero (fun (j : Fin (k+1)) _ => if_neg (hop₁ j j.isLt)), sub_zero]
    rw [hAns]
  refine ⟨?_, hA⟩
  rw [StableDeg.resGen_succ, GenX.colOf_snoc_last, hF.1]
  let a := GenX.colOf (GenX.ansS mat tr X (k+2) E)
  change GenX.newCoord mat tr X G a = _
  unfold GenX.newCoord
  rw [Fin.sum_univ_castSucc, Fin.sum_univ_castSucc]
  change ((∑ j : Fin k, cholRec c (GenX.empGram X G) (k+1) j • GenX.gam mat tr X G a j) +
      cholRec c (GenX.empGram X G) (k+1) k • GenX.gam mat tr X G a k) +
    cholRec c (GenX.empGram X G) (k+1) (k+1) • GenX.gam mat tr X G a (k+1) = _
  have hzero (j : Fin k) : cholRec c (GenX.empGram X G) (k+1) j = 0 :=
    cholRec_lt_ne _ _ j.isLt.step (fun h => hf j j.isLt (h.trans hc.symm))
  rw [sum_eq_zero (fun j _ => by rw [hzero j, zero_smul]), zero_add, hprev, hdiag]
  have hg₀ : GenX.gam mat tr X G a k = a k := by
    unfold GenX.gam
    rw [sum_eq_zero (fun (j : Fin k) _ => if_neg (hop₀ j j.isLt)), add_zero]
  have hg₁ : GenX.gam mat tr X G a (k+1) = a (k+1) := by
    unfold GenX.gam
    rw [sum_eq_zero (fun (j : Fin (k+1)) _ => if_neg (hop₁ j j.isLt)), add_zero]
  have ha₀ : a k = lastCol G := by
    unfold a
    rw [hA, GenX.colOf_snoc_lt _ _ (Nat.lt_succ_self k)]
    funext i
    simp [GenX.colOf, lastCol]
    rfl
  have ha₁ : a (k+1) = if π = 0 then 0 else lastCol E := by
    unfold a
    rw [hA, GenX.colOf_snoc_last]
  rw [hg₀, hg₁, ha₀, ha₁]
  change avg w • lastCol G + π • (if π = 0 then 0 else lastCol E) =
    avg w • lastCol G + π • lastCol E
  by_cases h : π = 0 <;> simp [h]


private lemma sum_two_tail {β : Type*} [AddCommMonoid β] {k : ℕ} (f : Fin (k+2) → β)
    (h : ∀ i : Fin k, f (Fin.castLE (by omega : k ≤ k+2) i) = 0) :
    ∑ i, f i = f ⟨k, by omega⟩ + f ⟨k+1, by omega⟩ := by
  rw [Fin.sum_univ_castSucc, Fin.sum_univ_castSucc]
  change (∑ i : Fin k, f (Fin.castLE (by omega : k ≤ k+2) i)) +
      f ⟨k, by omega⟩ + f ⟨k+1, by omega⟩ = _
  simp [h]

/-- A transposed query after two forward queries of its matrix, permitting an
earlier prefix of other matrices. -/
lemma replay_flip_last_two {M n k : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap)
    (E : Fin n → Row (k+3)) (z a q : Row n)
    (hSame : ∀ j < k+2, cls mat tr j ≠ cls mat tr (k+2))
    (hOther : ∀ j < k, cls mat tr j ≠ oppClass mat tr (k+2))
    (h₀ : cls mat tr k = oppClass mat tr (k+2))
    (h₁ : cls mat tr (k+1) = oppClass mat tr (k+2))
    (hA₀ : GenX.colOf (GenX.ansS mat tr X (k+2) (initCol E)) k = z)
    (hA₁ : GenX.colOf (GenX.ansS mat tr X (k+2) (initCol E)) (k+1) = a) :
    let G := GenX.resGen mat tr X (k+2) (initCol E)
    let x := GenX.xin X G
    let c := cls mat tr
    let ξ := lastCol E
    let Y := X (k+2) G
    let β := √(ip Y Y)
    gsDir c x k = (fun _ => 1) → gsDir c x (k+1) = q → 0 < β →
    GenX.colOf (GenX.resGen mat tr X (k+3) E) (k+2) =
      fun i => ip z Y + (ip a Y - β * ip q ξ) * q i + β * (ξ i - avg ξ) := by
  dsimp only
  let G := GenX.resGen mat tr X (k+2) (initCol E)
  let x := GenX.xin X G
  let c := cls mat tr
  let ξ := lastCol E
  let Y := X (k+2) G
  let β := √(ip Y Y)
  change gsDir c x k = (fun _ => 1) → gsDir c x (k+1) = q → 0 < β → _
  intro hd₀ hd₁ hβ
  have hx : x (k+2) = Y := ClipMom.xin_self _ _
  have hr : gsRes c x (k+2) = Y := by
    unfold gsRes
    rw [hx, sum_eq_zero (fun j hj => by rw [gsCoef_of_ne c x (hSame j (mem_range.mp hj)), zero_smul]),
      sub_zero]
  have hp : gsNrm c x (k+2) = β := by rw [gsNrm, hr]
  have hdir : gsDir c x (k+2) = β⁻¹ • Y := by rw [gsDir_eq, hp, hr]
  let A := GenX.colOf (GenX.ansS mat tr X (k+3) E)
  have hAns : GenX.ansS mat tr X (k+3) E = fun i =>
      Fin.snoc (α := fun _ => ℝ) (GenX.ansS mat tr X (k+2) (initCol E) i)
        (GenX.ansStepS mat tr X G ξ i) := rfl
  have ha₀ : A k = z := by
    unfold A
    rw [hAns, GenX.colOf_snoc_lt _ _ (by omega : k < k+2), hA₀]
  have ha₁ : A (k+1) = a := by
    unfold A
    rw [hAns, GenX.colOf_snoc_lt _ _ (by omega : k+1 < k+2), hA₁]
  have ha₂ (i : Fin n) : A (k+2) i = ξ i - (avg ξ + ip q ξ * q i) := by
    unfold A
    rw [hAns, GenX.colOf_snoc_last, GenX.ansStepS, show gsNrm (cls mat tr) (GenX.xin X G) (k+2) = β from hp,
      if_neg hβ.ne', GenX.projOut_apply]
    let L (j : Fin (k+2)) :=
      if c j = oppClass mat tr (k+2) then ip (gsDir c x j) ξ * gsDir c x j i else 0
    change ξ i - (∑ j, L j) = _
    rw [sum_two_tail L (fun j => if_neg (hOther j j.isLt))]
    change ξ i - ((if c k = oppClass mat tr (k+2) then ip (gsDir c x k) ξ * gsDir c x k i else 0) +
      (if c (k+1) = oppClass mat tr (k+2) then ip (gsDir c x (k+1)) ξ * gsDir c x (k+1) i else 0)) = _
    rw [if_pos h₀, if_pos h₁, hd₀, hd₁]
    simp [ip, avg]
  rw [StableDeg.resGen_succ, GenX.colOf_snoc_last]
  change GenX.newCoord mat tr X G A = _
  funext i
  rw [GenX.newCoord_apply, Fin.sum_univ_castSucc]
  have hzero (j : Fin (k+2)) : cholRec c (GenX.empGram X G) (k+2) j = 0 :=
    cholRec_lt_ne _ _ j.isLt (hSame j j.isLt)
  have hDiag : cholRec c (GenX.empGram X G) (k+2) (k+2) = β := (gs_chol c x _).2.symm.trans hp
  change (∑ j : Fin (k+2), cholRec c (GenX.empGram X G) (k+2) j * _) +
    cholRec c (GenX.empGram X G) (k+2) (k+2) * _ = _
  rw [sum_eq_zero (fun j _ => by rw [hzero j, zero_mul]), zero_add, hDiag]
  let L (j : Fin (k+2)) :=
    if c j = oppClass mat tr (k+2) then ip (A j) (gsDir c x (k+2)) * gsDir c x j i else 0
  change β * (A (k+2) i + ∑ j, L j) = _
  rw [sum_two_tail L (fun j => if_neg (hOther j j.isLt))]
  change β * (A (k+2) i + (
    (if c k = oppClass mat tr (k+2) then ip (A k) (gsDir c x (k+2)) * gsDir c x k i else 0) +
    (if c (k+1) = oppClass mat tr (k+2) then ip (A (k+1)) (gsDir c x (k+2)) * gsDir c x (k+1) i else 0))) = _
  rw [if_pos h₀, if_pos h₁, ha₂, ha₀, ha₁, hd₀, hd₁, hdir, ip_smul_right, ip_smul_right]
  simp only [mul_one]
  field_simp [hβ.ne']
  ring

end TensorEngine.Programs.RankFree
