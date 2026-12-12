import TensorEngine.Proofs.RankFree.Program
import TensorEngine.Proofs.Programs.ClipMom.Seed
import TensorEngine.Proofs.Programs.General.X.MRowBasic
import TensorEngine.Proofs.StableDegree.Moments.GVar

noncomputable section

namespace TensorEngine.Programs.RankFree

open Finset

private lemma ip_one_right {n : ℕ} (x : Row n) : ip x (fun _ => 1) = avg x := by
  simp [ip, avg]

lemma replay_dir_zero {c n : ℕ} (cls : ℕ → Fin c) (x : ℕ → Row n)
    (hn : n ≠ 0) (h : x 0 = fun _ => 1) :
    gsNrm cls x 0 = 1 ∧ gsDir cls x 0 = fun _ => 1 := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn
  have hr : gsRes cls x 0 = fun _ => 1 := by simp [gsRes, h]
  have hp : gsNrm cls x 0 = 1 := by simp [gsNrm, hr, ip, nsmul_eq_mul, hn']
  exact ⟨hp, by simp [gsDir_eq, hp, hr]⟩

lemma replay_one {M n : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap)
    (hn : n ≠ 0) (hx : X 0 (fun _ : Fin n => (Fin.elim0 : Row 0)) = fun _ => 1)
    (E : Fin n → Row 1) :
    GenX.resGen mat tr X 1 E = fun i _ => E i 0 := by
  let G : Fin n → Row 0 := fun _ => Fin.elim0
  let x := GenX.xin X G
  have hx₀ : x 0 = fun _ => 1 := (ClipMom.xin_self X G).trans hx
  have hp := (replay_dir_zero (cls mat tr) x hn hx₀).1
  have hL : cholRec (cls mat tr) (GenX.empGram X G) 0 0 = 1 :=
    (gs_chol (cls mat tr) x 0).2.symm.trans hp
  have hA : GenX.colOf (GenX.ansS mat tr X 1 E) 0 = fun i => E i 0 := by
    have hs : GenX.ansS mat tr X 1 E = fun i =>
        Fin.snoc (α := fun _ => ℝ) (Fin.elim0 : Row 0)
          (GenX.ansStepS mat tr X G (fun j => E j (Fin.last 0)) i) := rfl
    rw [hs, GenX.colOf_snoc_last]
    unfold GenX.ansStepS
    rw [show gsNrm (cls mat tr) (GenX.xin X G) 0 = 1 from hp,
      ite_eq_right one_ne_zero]
    simp [GenX.projOut, show Fin.last 0 = 0 by rfl]
  have hnew : GenX.newCoord mat tr X G (GenX.colOf (GenX.ansS mat tr X 1 E)) =
      fun i => E i 0 := by
    simp [GenX.newCoord, GenX.gam, hA, hL, Fin.sum_univ_one]
  rw [StableDeg.resGen_succ]
  change (fun i => Fin.snoc (α := fun _ => ℝ) (G i)
    (GenX.newCoord mat tr X G (GenX.colOf (GenX.ansS mat tr X 1 E)) i)) = _
  rw [hnew]
  funext i j
  rw [show j = Fin.last 0 from Fin.eq_of_val_eq (by omega), Fin.snoc_last]

lemma replay_two_same {M n : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)
    (X : GenX.InMap) (hn : n ≠ 0) (hcls : cls mat tr 0 = cls mat tr 1)
    (hopp : cls mat tr 0 ≠ oppClass mat tr 1)
    (hx : X 0 (fun _ : Fin n => (Fin.elim0 : Row 0)) = fun _ => 1)
    (E : Fin n → Row 2) :
    let g : Row n := fun i => E i 0
    let w := X 1 (fun i _ => g i)
    let m := avg w
    let q : Row n := fun i => w i - m
    let π := √(ip q q)
    GenX.colOf (GenX.resGen mat tr X 2 E) 1 =
      m • g + π • (fun i => E i 1) ∧
    GenX.colOf (GenX.ansS mat tr X 2 E) 0 = g ∧
    GenX.colOf (GenX.ansS mat tr X 2 E) 1 = (if π = 0 then 0 else lastCol E) := by
  dsimp only
  let g : Row n := fun i => E i 0
  let G : Fin n → Row 1 := fun i _ => g i
  let w := X 1 G
  let m := avg w
  let q : Row n := fun i => w i - m
  let π := √(ip q q)
  let x := GenX.xin X G
  have hG : GenX.resGen mat tr X 1 (initCol E) = G :=
    replay_one mat tr X hn hx (initCol E)
  have hx₀ : x 0 = fun _ => 1 := by
    unfold x GenX.xin
    rw [dite_eq_left (by decide : 0 ≤ 1)]
    have hG₀ : (fun i b => G i (Fin.castLE (by decide : 0 ≤ 1) b)) = (fun _ : Fin n => (Fin.elim0 : Row 0)) := by
      funext i j
      exact Fin.elim0 j
    rw [hG₀]
    exact hx
  have hx₁ : x 1 = w := ClipMom.xin_self X G
  obtain ⟨hp₀, hd₀⟩ := replay_dir_zero (cls mat tr) x hn hx₀
  have hL₀ : cholRec (cls mat tr) (GenX.empGram X G) 0 0 = 1 :=
    (gs_chol (cls mat tr) x 0).2.symm.trans hp₀
  have hL₁₀ : cholRec (cls mat tr) (GenX.empGram X G) 1 0 = m := by
    rw [cholRec_lt_same _ _ (by decide : 0 < 1) hcls, hL₀]
    simp only [Fin.sum_univ_zero, sub_zero]
    change ip (x 1) (x 0) / 1 = m
    rw [hx₀, hx₁, div_one, ip_one_right]
  have hr : gsRes (cls mat tr) x 1 = q := by
    funext i
    simp [gsRes, gsCoef, hcls, hd₀, hx₁, ip, q, m, avg, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  have hN : gsNrm (cls mat tr) x 1 = π := by rw [gsNrm, hr]
  have hL₁ : cholRec (cls mat tr) (GenX.empGram X G) 1 1 = π :=
    (gs_chol (cls mat tr) x 1).2.symm.trans hN
  have hAns : GenX.ansS mat tr X 2 E = fun i =>
      Fin.snoc (α := fun _ => ℝ) (GenX.ansS mat tr X 1 (initCol E) i)
        (GenX.ansStepS mat tr X G (lastCol E) i) := by
    change (fun i => Fin.snoc (α := fun _ => ℝ)
        (GenX.ansS mat tr X 1 (initCol E) i)
        (GenX.ansStepS mat tr X (GenX.resGen mat tr X 1 (initCol E)) (lastCol E) i)) = _
    rw [hG]
  have ha₀ : GenX.colOf (GenX.ansS mat tr X 2 E) 0 = g := by
    rw [hAns, GenX.colOf_snoc_lt _ _ (by decide : 0 < 1)]
    have hs : GenX.ansS mat tr X 1 (initCol E) = fun i =>
        Fin.snoc (α := fun _ => ℝ) (Fin.elim0 : Row 0)
          (GenX.ansStepS mat tr X (fun _ => Fin.elim0) (lastCol (initCol E)) i) := rfl
    rw [hs, GenX.colOf_snoc_last]
    have hp₀' : gsNrm (cls mat tr) (GenX.xin X (fun _ : Fin n => (Fin.elim0 : Row 0))) 0 = 1 :=
      (replay_dir_zero (cls mat tr) _ hn ((ClipMom.xin_self _ _).trans hx)).1
    simp [GenX.ansStepS, hp₀', GenX.projOut]
    rfl
  have ha₁ : GenX.colOf (GenX.ansS mat tr X 2 E) 1 = if π = 0 then 0 else lastCol E := by
    rw [hAns, GenX.colOf_snoc_last]
    simp [GenX.ansStepS, hN, x, GenX.projOut, Fin.sum_univ_one, hopp]
  refine ⟨?_, ha₀, ha₁⟩
  rw [StableDeg.resGen_succ, GenX.colOf_snoc_last, hG]
  unfold GenX.newCoord
  rw [Fin.sum_univ_two]
  change cholRec (cls mat tr) (GenX.empGram X G) 1 0 • _ +
    cholRec (cls mat tr) (GenX.empGram X G) 1 1 • _ = _
  rw [hL₁₀, hL₁]
  change m • (GenX.colOf (GenX.ansS mat tr X 2 E) 0 + ∑ t : Fin 0, _) +
    π • (GenX.colOf (GenX.ansS mat tr X 2 E) 1 + ∑ t : Fin 1,
      if cls mat tr t = oppClass mat tr 1 then _ else 0) = _
  rw [Fin.sum_univ_zero, Fin.sum_univ_one]
  change m • (_ + 0) + π • (_ + (if cls mat tr 0 = oppClass mat tr 1 then _ else 0)) = _
  rw [if_neg hopp, add_zero, add_zero, ha₀, ha₁]
  change m • g + π • (if π = 0 then 0 else lastCol E) = m • g + π • lastCol E
  by_cases hp₁ : π = 0 <;> simp [hp₁]

/-- A transpose after two forward uses has the two normalized-direction terms and no same-class drift. -/
lemma opposite_two_newCoord {M n : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)
    (X : GenX.InMap) (G : Fin n → Row 2) (A : ℕ → Row n)
    (h₀ : cls mat tr 0 = oppClass mat tr 2) (h₁ : cls mat tr 1 = oppClass mat tr 2)
    (h₀' : cls mat tr 0 ≠ cls mat tr 2) (h₁' : cls mat tr 1 ≠ cls mat tr 2)
    (Y : Row n) (hY : GenX.xin X G 2 = Y) (β : ℝ)
    (hβ : β = √(ip Y Y)) (hpos : 0 < β) :
    GenX.newCoord mat tr X G A =
      β • A 2 + ip (A 0) Y • gsDir (cls mat tr) (GenX.xin X G) 0 +
        ip (A 1) Y • gsDir (cls mat tr) (GenX.xin X G) 1 := by
  let c := cls mat tr
  let x := GenX.xin X G
  let Γ := GenX.empGram X G
  have hL₀ : cholRec c Γ 2 0 = 0 := cholRec_lt_ne _ _ (by decide) h₀'
  have hL₁ : cholRec c Γ 2 1 = 0 := cholRec_lt_ne _ _ (by decide) h₁'
  have hres : gsRes c x 2 = Y := by
    have hs : ∀ t ∈ Finset.range 2, c t ≠ c 2 := by
      intro t ht
      have he : t = 0 ∨ t = 1 := by simp only [mem_range] at ht; omega
      rcases he with rfl | rfl
      · exact h₀'
      · exact h₁'
    unfold gsRes
    rw [show x 2 = Y from hY]
    rw [Finset.sum_eq_zero (fun t ht => by rw [gsCoef_of_ne c x (hs t ht), zero_smul]), sub_zero]
  have hp : gsNrm c x 2 = β := by rw [gsNrm, hres, ← hβ]
  have hL : cholRec c Γ 2 2 = β := (gs_chol c x 2).2.symm.trans hp
  have hdir : gsDir c x 2 = β⁻¹ • Y := by rw [gsDir_eq, hp, hres]
  funext i
  rw [GenX.newCoord_apply, Fin.sum_univ_three]
  change cholRec c Γ 2 0 * _ + cholRec c Γ 2 1 * _ + cholRec c Γ 2 2 * _ = _
  rw [hL₀, hL₁, hL]
  simp only [zero_mul, zero_add, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  change β * (A 2 i + ∑ t : Fin 2, if c t = oppClass mat tr 2 then
        (∑ j, A t j * gsDir c x 2 j) / n * gsDir c x t i else 0) = _
  rw [Fin.sum_univ_two]
  change β * (A 2 i + ((if c 0 = oppClass mat tr 2 then _ else 0) +
    (if c 1 = oppClass mat tr 2 then _ else 0))) = _
  rw [if_pos h₀, if_pos h₁]
  have hf (s : ℕ) : (∑ j, A s j * gsDir c x 2 j) / n = β⁻¹ * ip (A s) Y := by
    rw [show (∑ j, A s j * gsDir (cls mat tr) (GenX.xin X G) 2 j) / n = ip (A s) (gsDir c x 2) from rfl,
      hdir, ip_smul_right]
  change β * (A 2 i + ((∑ j, A 0 j * gsDir c x 2 j) / n * gsDir c x 0 i +
    (∑ j, A 1 j * gsDir c x 2 j) / n * gsDir c x 1 i)) = _
  rw [hf 0, hf 1]
  field_simp [hpos.ne']
  <;> ring

/-- A normalized centered nonnegative vector has small `L1` when its mean is small. -/
private lemma centered_lone_le {n : ℕ} (hn : 0 < n) (w : Row n)
    (hw : ∀ i, 0 ≤ w i) {π : ℝ} (hπ : 0 < π) :
    avg (fun i => |(w i - avg w) / π|) ≤ 2 * avg w / π := by
  have hn' : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
  have hm : 0 ≤ avg w := div_nonneg (Finset.sum_nonneg fun i _ => hw i) hn'.le
  rw [show 2 * avg w / π = (2 * (∑ i, w i) / π) / n by unfold avg; ring]
  unfold avg
  apply div_le_div_of_nonneg_right _ hn'.le
  calc
    _ ≤ ∑ i, (w i + (∑ j, w j) / n) / π := by
      refine Finset.sum_le_sum fun i _ => ?_
      rw [abs_div, abs_of_pos hπ]
      refine div_le_div_of_nonneg_right ?_ hπ.le
      change |w i - avg w| ≤ w i + avg w
      simpa only [abs_of_nonneg (hw i), abs_of_nonneg hm] using (abs_sub (w i) (avg w))
    _ = _ := by
      simp only [← Finset.sum_div, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, nsmul_eq_mul]
      field_simp [hn'.ne', hπ.ne']
      <;> ring

/-- No conditioning is needed for the projection error when the direction has small L1. -/
private lemma ip_centered_le {n : ℕ} (hn : 0 < n) (w ξ : Row n)
    (hw : ∀ i, 0 ≤ w i) {π T : ℝ} (hπ : 0 < π) (hT : 0 ≤ T) (hξ : ∀ i, |ξ i| ≤ T) :
    |ip (fun i => (w i - avg w) / π) ξ| ≤ T * (2 * avg w / π) := by
  let q : Row n := fun i => (w i - avg w) / π
  change |ip q ξ| ≤ _
  have hn' : 0 ≤ (n : ℝ) := Nat.cast_nonneg n
  have h₁ : |ip q ξ| ≤ T * avg (fun i => |q i|) := by
    unfold ip avg
    rw [abs_div, abs_of_nonneg hn', ← mul_div_assoc]
    refine div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans ?_) hn'
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => by
      rw [abs_mul, mul_comm T]
      exact mul_le_mul_of_nonneg_left (hξ i) (abs_nonneg _)
  exact h₁.trans (mul_le_mul_of_nonneg_left (centered_lone_le hn w hw hπ) hT)

lemma active_spike_coordinate {n : ℕ} (w ξ : Row n) {π T c β b d : ℝ}
    (hn : 0 < n) (hw : ∀ i, 0 ≤ w i) (hπ : 0 < π) (hT : 0 ≤ T) (hξ : ∀ i, |ξ i| ≤ T)
    (hm : avg w ≤ 1 / 2) (hβ : 0 ≤ β)
    (hc : 0 ≤ d) (hgap : d ≤ c - β * (T * (2 * avg w / π))) (i : Fin n) (hi : w i = 1) :
    let q : Row n := fun i => (w i - avg w) / π
    d / (2 * π) - (|b| + β * (2 * T)) ≤
      |b + (c - β * ip q ξ) * q i + β * (ξ i - avg ξ)| := by
  dsimp only
  let q : Row n := fun i => (w i - avg w) / π
  have hproj := ip_centered_le hn w ξ hw hπ hT hξ
  have hd : d ≤ c - β * ip q ξ := by
    have hle := mul_le_mul_of_nonneg_left ((le_abs_self _).trans hproj) hβ
    linarith only [hgap, hle]
  have hqi : 1 / (2 * π) ≤ q i := by
    dsimp [q]
    rw [hi, one_div, mul_inv, ← div_eq_mul_inv]
    exact div_le_div_of_nonneg_right (by linarith only [hm]) hπ.le
  have hprod : d / (2 * π) ≤ (c - β * ip q ξ) * q i := by
    rw [div_eq_mul_one_div]
    exact mul_le_mul hd hqi (by positivity) (hc.trans hd)
  have hξavg : |avg ξ| ≤ T := by
    have hn' : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
    unfold avg
    rw [abs_div, abs_of_pos hn', div_le_iff₀ hn']
    exact (abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum (fun i _ => hξ i)).trans_eq
      (by simp [nsmul_eq_mul, mul_comm]))
  have hz : |ξ i - avg ξ| ≤ 2 * T := (abs_sub _ _).trans
    (by linarith only [hξ i, hξavg])
  have he : |β * (ξ i - avg ξ)| ≤ β * (2 * T) := by
    rw [abs_mul, abs_of_nonneg hβ]
    exact mul_le_mul_of_nonneg_left hz hβ
  have hb := neg_abs_le b
  have he' := (neg_le_neg he).trans (neg_abs_le _)
  have hi' := le_abs_self (b + (c - β * ip q ξ) * q i + β * (ξ i - avg ξ))
  linarith only [hprod, hb, he', hi']


/-- The centered residual is the only potentially spiky direction in two forward
uses followed by a transpose, if the initial input is constant one. -/
lemma replay_three_flip {M n : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap)
    (hn : n ≠ 0) (h₀₁ : cls mat tr 0 = cls mat tr 1)
    (h₀₁' : cls mat tr 0 ≠ oppClass mat tr 1)
    (h₀₂ : cls mat tr 0 = oppClass mat tr 2) (h₁₂ : cls mat tr 1 = oppClass mat tr 2)
    (h₀₂' : cls mat tr 0 ≠ cls mat tr 2) (h₁₂' : cls mat tr 1 ≠ cls mat tr 2)
    (hx : X 0 (fun _ : Fin n => (Fin.elim0 : Row 0)) = fun _ => 1)
    (E : Fin n → Row 3) :
    let z : Row n := fun i => E i 0
    let a : Row n := fun i => E i 1
    let ξ : Row n := fun i => E i 2
    let w : Row n := X 1 (fun i _ => z i)
    let m := avg w
    let r : Row n := fun i => w i - m
    let π := √(ip r r)
    let q : Row n := fun i => r i / π
    let Y := X 2 (GenX.resGen mat tr X 2 (initCol E))
    let β := √(ip Y Y)
    0 < π → 0 < β →
      GenX.colOf (GenX.resGen mat tr X 3 E) 2 =
        fun i => ip z Y + (ip a Y - β * ip q ξ) * q i + β * (ξ i - avg ξ) := by
  dsimp only
  let z : Row n := fun i => E i 0
  let a : Row n := fun i => E i 1
  let ξ : Row n := fun i => E i 2
  let w : Row n := X 1 (fun i _ => z i)
  let m := avg w
  let r : Row n := fun i => w i - m
  let π := √(ip r r)
  let q : Row n := fun i => r i / π
  let F := initCol E
  let G := GenX.resGen mat tr X 2 F
  let Y := X 2 G
  let β := √(ip Y Y)
  let A := GenX.colOf (GenX.ansS mat tr X 3 E)
  let c := cls mat tr
  let x := GenX.xin X G
  change 0 < π → 0 < β → GenX.colOf (GenX.resGen mat tr X 3 E) 2 = _
  intro hπ hβ
  obtain ⟨_, ha₀, ha₁⟩ := replay_two_same mat tr X hn h₀₁ h₀₁' hx F
  have hG : (fun i (j : Fin 1) => G i (Fin.castLE (by decide : 1 ≤ 2) j)) =
      fun i _ => z i := by
    have h1 := replay_one mat tr X hn hx (initCol F)
    funext i j
    have hj : j = 0 := Fin.eq_of_val_eq (by omega)
    subst j
    unfold G
    rw [StableDeg.resGen_succ]
    change Fin.snoc (α := fun _ => ℝ) (GenX.resGen mat tr X 1 (initCol F) i) _ ((0 : Fin 1).castSucc) = _
    rw [Fin.snoc_castSucc, h1]
    rfl
  have hx₀ : x 0 = fun _ => 1 := by
    unfold x GenX.xin
    rw [dite_eq_left (by decide : 0 ≤ 2)]
    have he : (fun i j => G i (Fin.castLE (by decide : 0 ≤ 2) j)) =
        (fun _ : Fin n => (Fin.elim0 : Row 0)) := by
      funext i j
      exact Fin.elim0 j
    rw [he]
    exact hx
  have hx₁ : x 1 = w := by
    unfold x GenX.xin
    rw [dite_eq_left (by decide : 1 ≤ 2), hG]
  have hx₂ : x 2 = Y := ClipMom.xin_self X G
  have hd₀ := (replay_dir_zero c x hn hx₀).2
  have hr : gsRes c x 1 = r := by
    funext i
    simp [gsRes, gsCoef, h₀₁, c, hd₀, hx₁, ip, r, m, avg,
      Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  have hd₁ : gsDir c x 1 = q := by
    rw [gsDir_eq, gsNrm, hr]
    funext i
    simp only [Pi.smul_apply, smul_eq_mul, q, π, div_eq_mul_inv, mul_comm]
  have hp₂ : gsNrm c x 2 = β := by
    unfold gsNrm
    have he : gsRes c x 2 = Y := by
      unfold gsRes
      rw [hx₂]
      have hs : ∀ t ∈ Finset.range 2, c t ≠ c 2 := by
        intro t ht
        have he : t = 0 ∨ t = 1 := by simp only [Finset.mem_range] at ht; omega
        rcases he with rfl | rfl
        · exact h₀₂'
        · exact h₁₂'
      rw [Finset.sum_eq_zero (fun t ht => by rw [gsCoef_of_ne c x (hs t ht), zero_smul]), sub_zero]
    rw [he]
  have hAns : GenX.ansS mat tr X 3 E = fun i =>
      Fin.snoc (α := fun _ => ℝ) (GenX.ansS mat tr X 2 F i)
        (GenX.ansStepS mat tr X G ξ i) := rfl
  have hA₀ : A 0 = z := by
    unfold A
    rw [hAns, GenX.colOf_snoc_lt _ _ (by decide : 0 < 2)]
    exact ha₀
  have hA₁ : A 1 = a := by
    unfold A
    rw [hAns, GenX.colOf_snoc_lt _ _ (by decide : 1 < 2)]
    have hd : GenX.colOf (GenX.ansS mat tr X 2 F) 1 = if π = 0 then 0 else a := ha₁
    rwa [if_neg hπ.ne'] at hd
  have hA₂ (i : Fin n) : A 2 i = ξ i - (avg ξ + ip q ξ * q i) := by
    unfold A
    rw [hAns, GenX.colOf_snoc_last, GenX.ansStepS,
      show gsNrm c x 2 = β from hp₂, ite_eq_right hβ.ne',
      GenX.projOut_apply, Fin.sum_univ_two]
    change ξ i - ((if c 0 = oppClass mat tr 2 then ip (gsDir c x 0) ξ * gsDir c x 0 i else 0) +
      (if c 1 = oppClass mat tr 2 then ip (gsDir c x 1) ξ * gsDir c x 1 i else 0)) = _
    rw [if_pos h₀₂, if_pos h₁₂, hd₀, hd₁]
    simp [avg, ip]
  rw [StableDeg.resGen_succ, GenX.colOf_snoc_last]
  change GenX.newCoord mat tr X G A = _
  rw [opposite_two_newCoord mat tr X G A h₀₂ h₁₂ h₀₂' h₁₂' Y hx₂ β rfl hβ,
    hA₀, hA₁, hd₀, hd₁]
  funext i
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, hA₂]
  ring

end TensorEngine.Programs.RankFree
