import TensorEngine.Proofs.RankFree.CodedRegularity
import TensorEngine.Proofs.RankFree.CodedReplay

open MeasureTheory ProbabilityTheory Filter Finset Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

def codedData (v : Row 8) : Row 7 := fun i => v ⟨i.val+1, by omega⟩
def codedFeatures (v : Row 7) : Row 5 := fun i => v ⟨i.val, by omega⟩

def codedRamp (s z : ℝ) : ℝ := max 0 (s^2 - |z|)

def codedSpikeRms {n : ℕ} (s : ℝ) (z : Row n) : ℝ :=
  let w : Row n := fun i => codedRamp s (z i)
  let r : Row n := fun i => w i - avg w
  √(ip r r)

def codedRecover {n : ℕ} (s : ℝ) (x : Fin n → Row 7) : Row n :=
  let z : Row n := fun i => x i 5
  let m := avg (fun i => codedRamp s (z i))
  let π := codedSpikeRms s z
  fun i => (x i 6 - (1+m) * z i) / π

private lemma codedEmp_zero {n k : ℕ} {code : Row 7 → ℝ} {decode : ℝ → ℝ → ℝ}
    {tent : Row 5 → ℝ → ℝ} (hk : 1 ≤ k) (G : Fin n → Row k) :
    (codedProgram code decode tent).emp G 0 = avg (fun i => G i ⟨0, hk⟩) := by
  let P := codedProgram code decode tent
  change P.emp G 0 = _
  have hcnt : 0 < count 3 P.stage k :=
    P.lt_count_iff.mpr ⟨by decide, show P.stage 0 ≤ k from hk⟩
  rw [emp_eq_of_lt P G hcnt]
  change avg (fun i => eg (read (G i) 1) 0) = _
  rw [show (fun i => eg (read (G i) 1) 0) = (fun i => G i ⟨0,hk⟩) from funext fun i => by
    simp [read, eg, show 0 < k from hk]]

private lemma codedEmp_one {n : ℕ} {code : Row 7 → ℝ} {decode : ℝ → ℝ → ℝ}
    {tent : Row 5 → ℝ → ℝ} (G : Fin n → Row 8) :
    (codedProgram code decode tent).emp G 1 =
      (avg fun i => G i 0) * avg (fun i => code (codedData (G i))) := by
  let P := codedProgram code decode tent
  change P.emp G 1 = _
  have hcnt : 1 < count 3 P.stage 8 := by
    change 1 < count 3 (fun j => if j = 0 then 1 else 8) 8
    decide
  rw [emp_eq_of_lt P G hcnt]
  change avg (fun i => P.emp G 0 * code (fun j : Fin 7 => eg (read (G i) 8) (j.val+1))) = _
  have hRead (u : Row 8) : (fun j : Fin 7 => eg (read u 8) (j.val+1)) = codedData u := by
    funext j
    have hj : j.val+1 < 8 := by omega
    simp [codedData, read, eg, hj]
  have hEmp : P.emp G 0 = avg (fun i => G i 0) := codedEmp_zero (by decide : 1 ≤ 8) G
  simp only [hRead, avg_mul_const, hEmp]

lemma codedEmp_two {n : ℕ} {code : Row 7 → ℝ} {decode : ℝ → ℝ → ℝ}
    {tent : Row 5 → ℝ → ℝ} (G : Fin n → Row 8) :
    (codedProgram code decode tent).emp G 2 =
      decode (avg fun i => G i 0) ((avg fun i => G i 0) * avg (fun i => code (codedData (G i)))) := by
  let P := codedProgram code decode tent
  change P.emp G 2 = _
  have hcnt : 2 < count 3 P.stage 8 := by
    change 2 < count 3 (fun j => if j = 0 then 1 else 8) 8
    decide
  rw [emp_eq_of_lt P G hcnt]
  change decode (P.emp G 0) (P.emp G 1) = _
  rw [codedEmp_zero (by decide : 1 ≤ 8), codedEmp_one]
  rfl

set_option maxHeartbeats 1200000 in
lemma coded_input_meas (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ)
    (hCode : Measurable code) (hDec : Measurable (fun x : ℝ × ℝ => decode x.1 x.2))
    (hTent : Continuous (fun x : Row 5 × ℝ => tent x.1 x.2)) :
    GenX.Meas (codedProgram code decode tent).input := by
  let P := codedProgram code decode tent
  intro n k
  by_cases hk₀ : k < 7
  · change Measurable (fun G : Fin n → Row k => fun i : Fin n =>
      if k < 9 then P.φ k (G i, fun l => P.emp G l) else 0)
    simp only [if_pos (show k < 9 by omega), P, codedProgram, hk₀, if_true]
    exact measurable_const
  · by_cases hk : k < 9
    · have he : k = 7 ∨ k = 8 := by omega
      rcases he with rfl | rfl
      · have h0 : Measurable (fun G : Fin n → Row 7 => P.emp G 0) := by
          have hEmp (G : Fin n → Row 7) : P.emp G 0 = avg (fun i => G i 0) :=
            codedEmp_zero (by decide : 1 ≤ 7) G
          simp_rw [hEmp]
          unfold avg
          fun_prop
        apply measurable_pi_iff.2
        intro i
        change Measurable (fun G : Fin n → Row 7 =>
          if 7 < 9 then P.φ 7 (G i, fun l => P.emp G l) else 0)
        simp only [if_pos (by decide : 7 < 9), coded_gate7 code decode tent]
        have hm : Measurable (fun G : Fin n → Row 7 => eg (G i) 6) :=
          (Measurable.measurable_eg _ _).comp (measurable_pi_apply i)
        have hθ (G : Fin n → Row 7) : eg (fun l : Fin (count 3 P.stage 7) => P.emp G l) 0 = P.emp G 0 := by
          rfl
        change Measurable (fun G : Fin n → Row 7 => 1 + max 0 ((P.emp G 0)^2 - |eg (G i) 6|))
        exact measurable_const.add (measurable_const.max ((h0.pow_const 2).sub hm.abs))
      · have h0 : Measurable (fun G : Fin n → Row 8 => avg (fun i => G i 0)) := by
          unfold avg
          fun_prop
        have hc : Measurable (codedData : Row 8 → Row 7) :=
          measurable_pi_iff.2 fun j => measurable_pi_apply _
        have h1 : Measurable (fun G : Fin n → Row 8 => avg (fun i => code (codedData (G i)))) :=
          (Finset.measurable_sum _ fun i _ => hCode.comp (hc.comp (measurable_pi_apply i))).div_const _
        have h2 : Measurable (fun G : Fin n → Row 8 => P.emp G 2) := by
          have hp (G : Fin n → Row 8) : P.emp G 2 =
              decode (avg fun i => G i 0) ((avg fun i => G i 0) * avg (fun i => code (codedData (G i)))) :=
            codedEmp_two G
          simp_rw [hp]
          exact hDec.comp (h0.prodMk (h0.mul h1))
        apply measurable_pi_iff.2
        intro i
        change Measurable (fun G : Fin n → Row 8 =>
          if 8 < 9 then P.φ 8 (G i, fun l => P.emp G l) else 0)
        have hφ : P.φ 8 = (fun v => tent (codedFeatures (codedData v.1)) (eg v.2 2)) := by
          funext v
          simp only [P, codedProgram, show ¬ (8 : ℕ) < 7 by decide, show (8 : ℕ) ≠ 7 by decide, if_false]
          congr 1
          funext j
          have hj : j.val + 1 < 8 := by omega
          simp [codedFeatures, codedData, eg, hj]
        have hθ (G : Fin n → Row 8) : eg (fun l : Fin (count 3 P.stage 8) => P.emp G l) 2 = P.emp G 2 := by
          rfl
        simp only [if_pos (by decide : 8 < 9), hφ, hθ]
        have hfeat : Measurable (codedFeatures : Row 7 → Row 5) :=
          measurable_pi_iff.2 fun i => measurable_pi_apply _
        have hu : Measurable (fun G : Fin n → Row 8 => codedFeatures (codedData (G i))) :=
          hfeat.comp (hc.comp (measurable_pi_apply i))
        exact hTent.measurable.comp (hu.prodMk h2)
    · change Measurable (fun G : Fin n → Row k => fun i : Fin n =>
        if k < 9 then P.φ k (G i, fun l => P.emp G l) else 0)
      simp only [if_neg hk]
      exact measurable_const

/-- A unit mean contributes exactly one to the finite average. -/
private lemma avg_add_one_of_width {n : ℕ} (hn : n ≠ 0) (w : Row n) :
    avg (fun i => 1 + w i) = 1 + avg w := by
  rw [avg_add]
  congr 1
  have h : (n : ℝ) ≠ 0 := by exact_mod_cast hn
  simp [avg, nsmul_eq_mul, h]

set_option maxHeartbeats 1200000 in
lemma coded_prefix_replay (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ)
    {n : ℕ} (hn : n ≠ 0) (E : Fin n → Row 8) :
    let P := codedProgram code decode tent
    let F := initCol E
    let z := lastCol F
    let s := avg (fun i => F i 0)
    let w : Row n := fun i => codedRamp s (z i)
    let π := codedSpikeRms s z
    GenX.resGen P.mat P.tr P.input 8 E = (fun i => Fin.snoc (α := fun _ => ℝ) (F i)
      ((1+avg w) * z i + π * lastCol E i)) ∧
    GenX.ansS P.mat P.tr P.input 8 E = (fun i => Fin.snoc (α := fun _ => ℝ) (F i)
      ((if π = 0 then 0 else lastCol E) i)) := by
  dsimp only
  let P := codedProgram code decode tent
  let F := initCol E
  let z := lastCol F
  let s := avg (fun i => F i 0)
  let w : Row n := fun i => codedRamp s (z i)
  let π := codedSpikeRms s z
  have h₀ : ∀ t < 7, ∀ u < t, cls P.mat P.tr u ≠ cls P.mat P.tr t := by
    intro t ht u hu
    interval_cases t <;> interval_cases u <;> simp [P, codedProgram, cls]
  have h₁ : ∀ t < 7, ∀ u < t, cls P.mat P.tr u ≠ oppClass P.mat P.tr t := by
    intro t ht u hu
    interval_cases t <;> interval_cases u <;> simp [P, codedProgram, cls, oppClass, bClass, fClass]
  have hInput : ∀ k < 7, ∀ G : Fin n → Row k, P.input k G = fun _ => 1 := by
    intro k hk G
    funext i
    simp [Program.input, P, codedProgram, hk, show k < 9 by omega]
  have hF := resGen_all_fresh P.mat P.tr P.input hn h₀ h₁ hInput F
  have hcl : cls P.mat P.tr 6 = cls P.mat P.tr 7 := by simp [P, codedProgram, cls]
  have hop : ∀ j < 7, cls P.mat P.tr j ≠ oppClass P.mat P.tr 7 := by
    intro j hj
    interval_cases j <;> simp [P, codedProgram, cls, oppClass, bClass, fClass]
  have hAns := replay_repeat_last P.mat P.tr P.input hn hcl (h₀ 6 (by decide))
    (h₁ 6 (by decide)) hop (hInput 6 (by decide)) E hF
  have hgate : P.input 7 F = fun i => 1 + w i := by
    funext i
    change 1 + codedRamp (P.emp F 0) (F i 6) = _
    rw [codedEmp_zero (by decide : 1 ≤ 7)]
    rfl
  have hmean : avg (P.input 7 F) = 1 + avg w := by rw [hgate, avg_add_one_of_width hn]
  have hπ : √(ip (fun i => P.input 7 F i - avg (P.input 7 F))
      (fun i => P.input 7 F i - avg (P.input 7 F))) = π := by
    rw [hmean, hgate]
    simp only [add_sub_add_left_eq_sub]
    rfl
  dsimp only at hAns
  rw [hπ, hmean] at hAns
  refine ⟨?_, hAns.2⟩
  rw [StableDeg.resGen_succ, hF.1]
  change (fun i => Fin.snoc (α := fun _ => ℝ) (F i)
    (GenX.newCoord P.mat P.tr P.input F (GenX.colOf (GenX.ansS P.mat P.tr P.input 8 E)) i)) = _
  have hlast := hAns.1
  rw [StableDeg.resGen_succ, GenX.colOf_snoc_last, hF.1] at hlast
  rw [hlast]
  rfl

set_option maxHeartbeats 1200000 in
lemma coded_final_replay (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ)
    {n : ℕ} (hn : n ≠ 0) (E : Fin n → Row 9) :
    let P := codedProgram code decode tent
    let F := initCol (initCol E)
    let s := avg (fun i => F i 0)
    let z := lastCol F
    let a := lastCol (initCol E)
    let ξ := lastCol E
    let w : Row n := fun i => codedRamp s (z i)
    let π := codedSpikeRms s z
    let G := GenX.resGen P.mat P.tr P.input 8 (initCol E)
    let Y := P.input 8 G
    let β := √(ip Y Y)
    let q : Row n := fun i => (w i - avg w) / π
    0 < π →
    (∀ i, codedData (G i) 5 = z i ∧ codedRecover s (fun j => codedData (G j)) i = a i ∧
      codedFeatures (codedData (G i)) = (fun j => F i ⟨j.val+1, by omega⟩)) ∧
    (0 < β → GenX.colOf (GenX.resGen P.mat P.tr P.input 9 E) 8 =
      fun i => ip z Y + (ip a Y - β * ip q ξ) * q i + β * (ξ i - avg ξ)) := by
  dsimp only
  let P := codedProgram code decode tent
  let F := initCol (initCol E)
  let s := avg (fun i => F i 0)
  let z := lastCol F
  let a := lastCol (initCol E)
  let ξ := lastCol E
  let w : Row n := fun i => codedRamp s (z i)
  let π := codedSpikeRms s z
  let G := GenX.resGen P.mat P.tr P.input 8 (initCol E)
  let Y := P.input 8 G
  let β := √(ip Y Y)
  let q : Row n := fun i => (w i - avg w) / π
  change 0 < π → _
  intro hπ
  obtain ⟨hG,hA⟩ := coded_prefix_replay code decode tent hn (initCol E)
  have hZ (i : Fin n) : codedData (G i) 5 = z i := by
    change G i 6 = z i
    rw [show G = _ from hG]
    change Fin.snoc (α := fun _ => ℝ) (F i) _ ((6 : Fin 7).castSucc) = z i
    rw [Fin.snoc_castSucc]
    rfl
  have hLast (i : Fin n) : codedData (G i) 6 = (1+avg w)*z i + π*a i := by
    change G i (Fin.last 7) = _
    rw [show G = _ from hG]
    exact Fin.snoc_last _ _
  have hRecovered (i : Fin n) : codedRecover s (fun j => codedData (G j)) i = a i := by
    unfold codedRecover
    simp_rw [hZ, hLast]
    change ((1+avg w)*z i + π*a i - (1+avg w)*z i) / π = _
    field_simp [hπ.ne']
    ring
  have hFeat (i : Fin n) : codedFeatures (codedData (G i)) =
      (fun j => F i ⟨j.val+1, by omega⟩) := by
    funext j
    rw [show G = _ from hG]
    change Fin.snoc (α := fun _ => ℝ) (F i) _ (Fin.castSucc ⟨j.val+1, by omega⟩) = _
    exact Fin.snoc_castSucc _ _ _
  refine ⟨fun i => ⟨hZ i, hRecovered i, hFeat i⟩, ?_⟩
  intro hβ
  let c := cls P.mat P.tr
  let x := GenX.xin P.input G
  have hSame : ∀ j < 8, c j ≠ c 8 := by
    intro j hj
    interval_cases j <;> simp [c, P, codedProgram, cls]
  have hOther : ∀ j < 6, c j ≠ oppClass P.mat P.tr 8 := by
    intro j hj
    interval_cases j <;> simp [c, P, codedProgram, cls, oppClass, bClass, fClass]
  have hc₀ : c 6 = oppClass P.mat P.tr 8 := by simp [c, P, codedProgram, cls, oppClass, bClass, fClass]
  have hc₁ : c 7 = oppClass P.mat P.tr 8 := by simp [c, P, codedProgram, cls, oppClass, bClass, fClass]
  have ha₀ : GenX.colOf (GenX.ansS P.mat P.tr P.input 8 (initCol E)) 6 = z := by
    rw [hA, GenX.colOf_snoc_lt _ _ (by decide : 6 < 7)]
    rfl
  have ha₁ : GenX.colOf (GenX.ansS P.mat P.tr P.input 8 (initCol E)) 7 = a := by
    rw [hA, GenX.colOf_snoc_last, if_neg hπ.ne']
  have hx₀ : x 6 = fun _ => 1 := by
    unfold x GenX.xin
    rw [dite_eq_left (by decide : 6 ≤ 8)]
    funext i
    rfl
  have hx₁ : x 7 = fun i => 1+w i := by
    unfold x GenX.xin
    rw [dite_eq_left (by decide : 7 ≤ 8)]
    have hinit : (fun i (j : Fin 7) => G i (Fin.castLE (by decide : 7 ≤ 8) j)) = F := by
      rw [show G = _ from hG]
      funext i j
      exact Fin.snoc_castSucc _ _ j
    rw [hinit]
    funext i
    change 1 + codedRamp (P.emp F 0) (F i 6) = _
    rw [codedEmp_zero (by decide : 1 ≤ 7)]
    rfl
  have hf : ∀ j < 6, c j ≠ c 6 := by
    intro j hj
    interval_cases j <;> simp [c, P, codedProgram, cls]
  have hcls : c 6 = c 7 := by simp [c, P, codedProgram, cls]
  have hd₀ := (fresh_const_residual c x hn hf hx₀).2.2
  have hd₁ : gsDir c x 7 = q := by
    have hR := (last_repeat_residual c x hn hcls hf hx₀).2
    rw [hx₁, avg_add_one_of_width hn] at hR
    simp only [add_sub_add_left_eq_sub] at hR
    rw [gsDir_eq, gsNrm, hR]
    funext i
    change π⁻¹ * (w i-avg w) = (w i-avg w) / π
    ring
  exact replay_flip_last_two P.mat P.tr P.input E z a q hSame hOther hc₀ hc₁ ha₀ ha₁ hd₀ hd₁ hβ

end TensorEngine.Programs.RankFree
