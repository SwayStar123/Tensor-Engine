import TensorEngine.Proofs.RankFree.CodedExecution
import TensorEngine.Proofs.RankFree.CodedRegistration
import TensorEngine.Proofs.RankFree.CodedTents

open MeasureTheory ProbabilityTheory Filter Finset Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

/-- The centered energy of a bump supported on a single row. -/
private lemma single_row_centered_energy {n : ℕ} (hn : 0 < n) (i : Fin n) {B : ℝ} :
    let w : Row n := fun j => if j = i then B else 0
    let q : Row n := fun j => w j - avg w
    avg w = B / n ∧ ip q q = B ^ 2 * ((n : ℝ) - 1) / n^2 := by
  dsimp only
  let w : Row n := fun j => if j = i then B else 0
  let q : Row n := fun j => w j - avg w
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hm : avg w = B / n := by simp [avg, w]
  refine ⟨hm, ?_⟩
  change (∑ j, q j * q j) / n = _
  have he : (∑ j, q j * q j) = (B - B/n)^2 + (n-1 : ℕ) • ((B/n)^2) := by
    rw [← Finset.sum_erase_add _ _ (Finset.mem_univ i)]
    have hh : ∑ j ∈ Finset.univ.erase i, q j * q j = (n-1 : ℕ) • ((B/n)^2) := by
      calc
        _ = ∑ _j ∈ (Finset.univ : Finset (Fin n)).erase i, (B/n)^2 := by
          apply Finset.sum_congr rfl
          intro j hj
          simp [q, w, hm, (Finset.mem_erase.mp hj).1, pow_two]
        _ = _ := by simp
    rw [hh]
    simp [q, w, hm, pow_two, add_comm]
  rw [he, nsmul_eq_mul, Nat.cast_sub hn]
  push_cast
  field_simp
  ring

lemma single_row_rms {n : ℕ} (hn : 1 < n) (i : Fin n) {B : ℝ} (hB : 0 < B) :
    let w : Row n := fun j => if j = i then B else 0
    let q : Row n := fun j => w j - avg w
    √(ip q q) = B * √((n : ℝ)-1) / n := by
  dsimp only
  obtain ⟨_, h⟩ := single_row_centered_energy (by omega : 0 < n) i (B := B)
  dsimp only at h
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast (show 1 ≤ n by omega)
  rw [h, Real.sqrt_div (mul_nonneg (sq_nonneg B) (sub_nonneg.mpr hn')), Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hB.le,
    Real.sqrt_sq (Nat.cast_nonneg n)]

set_option maxHeartbeats 1200000 in
/-- A single supported ramp yields a coherent direction of order sqrt(n)
on that row while its L1 projection remains small. -/
lemma coded_spike_output_lower
    {n : ℕ} (hn : 1 < n) (i : Fin n) (z a ξ Y : Row n)
    {r d T : ℝ} (hr : 0 < r) (hd : 0 < d) (hT : 0 ≤ T)
    (hξ : ∀ j, |ξ j| ≤ T) (hz : ∀ j, |z j| ≤ T)
    (hY : ∀ j, |Y j| ≤ r) (ha : d*r ≤ ip a Y)
    (hproj : 2*T / √((n : ℝ)-1) ≤ d/2) :
    let w : Row n := fun j => if j = i then 1 else 0
    let π := √(ip (fun j => w j - avg w) (fun j => w j - avg w))
    let q : Row n := fun j => (w j - avg w)/π
    let β := √(ip Y Y)
    d*r*√((n : ℝ)-1)/4 - 3*T*r ≤
      |ip z Y + (ip a Y - β * ip q ξ) * q i + β * (ξ i - avg ξ)| := by
  dsimp only
  let w : Row n := fun j => if j = i then 1 else 0
  let π := √(ip (fun j => w j - avg w) (fun j => w j - avg w))
  let q : Row n := fun j => (w j - avg w)/π
  let β := √(ip Y Y)
  change _ ≤ |ip z Y + (ip a Y - β * ip q ξ) * q i + β * (ξ i - avg ξ)|
  have hn' : (0 : ℝ) < n := by positivity
  have hn₁ : (2 : ℝ) ≤ n := by exact_mod_cast (show 2 ≤ n by omega)
  have hm : avg w = 1 / (n : ℝ) := (single_row_centered_energy (by omega) i (B := 1)).1
  have hπ' : π = √((n : ℝ)-1) / n := by
    simpa only [one_mul] using single_row_rms hn i (show (0 : ℝ) < 1 by norm_num)
  have hS : 0 < √((n : ℝ)-1) := Real.sqrt_pos_of_pos (by linarith)
  have hπ : 0 < π := hπ'.symm ▸ div_pos hS hn'
  have hβ : β ≤ r := by
    apply Real.sqrt_le_iff.mpr
    refine ⟨hr.le, ?_⟩
    have hh (j : Fin n) : Y j * Y j ≤ r^2 := by
      rw [← pow_two, ← sq_abs]
      exact pow_le_pow_left₀ (abs_nonneg _) (hY j) 2
    change avg (fun j => Y j * Y j) ≤ _
    refine (avg_le_avg hh).trans ?_
    rw [show (fun _ : Fin n => r^2) = (fun _ => r^2*1) by simp, avg_mul_const]
    exact (mul_le_mul_of_nonneg_left avg_one_le_one (sq_nonneg r)).trans_eq (mul_one _)
  have hY' : |ip z Y| ≤ T*r := by
    unfold ip
    rw [abs_div, abs_of_pos hn', div_le_iff₀ hn']
    refine (abs_sum_le_sum_abs _ _).trans ?_
    calc
      _ ≤ ∑ _j : Fin n, T*r := sum_le_sum fun j _ => by
        rw [abs_mul]
        exact mul_le_mul (hz j) (hY j) (abs_nonneg _) hT
      _ = _ := by simp [nsmul_eq_mul, mul_comm, mul_left_comm]
  have hM : avg w ≤ 1/2 := by
    rw [hm]
    exact div_le_div_of_nonneg_left zero_le_one (by norm_num) hn₁
  have hD : d*r/2 ≤ ip a Y - β * (T * (2 * avg w / π)) := by
    have hratio : T * (2 * avg w / π) = 2*T / √((n : ℝ)-1) := by
      rw [hm, hπ']
      field_simp [hn'.ne', hS.ne'] <;> ring
    rw [hratio]
    have h := mul_le_mul hβ hproj (by positivity : 0 ≤ 2*T/√((n : ℝ)-1)) hr.le
    linarith only [h, ha]
  have hL := active_spike_coordinate w ξ (b := ip z Y) (by omega : 0 < n)
    (fun j => by
      dsimp [w]
      split_ifs <;> norm_num) hπ hT hξ hM (Real.sqrt_nonneg _)
    (show 0 ≤ d*r/2 by positivity) hD i (by simp [w])
  refine le_trans ?_ hL
  have he : d*r/2/(2*π) ≥ d*r*√((n : ℝ)-1)/4 := by
    have hp : √((n : ℝ)-1) * π ≤ 1 := by
      rw [hπ', ← mul_div_assoc, ← pow_two,
        Real.sq_sqrt (show 0 ≤ (n : ℝ)-1 by linarith)]
      exact (div_le_iff₀ hn').2 (by linarith)
    apply (le_div_iff₀ (show 0 < 2*π by positivity)).2
    have h := mul_le_mul_of_nonneg_left hp (show 0 ≤ d*r/2 by positivity)
    convert h using 1
    · ring
    · ring
  have hE := add_le_add hY' (mul_le_mul_of_nonneg_right hβ (by positivity : 0 ≤ 2*T))
  linarith only [he, hE]

set_option maxHeartbeats 1200000 in
/-- Close pairs can spoil at most that many of the positive innovation hits. -/
private lemma many_isolated_hits {n d : ℕ} (hn : 0 < n) (u : Fin n → Row d)
    (a : Row n) {b r : ℝ} (hb : 0 < b)
    (hPos : 3*b ≤ avg (fun i => if 1 ≤ a i then (1 : ℝ) else 0))
    (hClose : (avg fun i => ∑ j ∈ univ.erase i,
      if ‖u i-u j‖ ≤ 2*r then (1 : ℝ) else 0) ≤ b) :
    ∃ I : Finset (Fin n), 2*b ≤ (I.card : ℝ) / n ∧
      (∀ i ∈ I, 1 ≤ a i) ∧ (∀ i, a i ≤ 0 → ∀ j ∈ I, 2*r ≤ ‖u i-u j‖) := by
  classical
  let I := univ.filter fun i => 1 ≤ a i ∧ ∀ j ≠ i, 2*r < ‖u i-u j‖
  have hI (i : Fin n) (hi : i ∈ I) : 1 ≤ a i ∧ ∀ j ≠ i, 2*r < ‖u i-u j‖ :=
    (mem_filter.mp hi).2
  have hh (i : Fin n) : (if 1 ≤ a i then (1 : ℝ) else 0) ≤
      (if i ∈ I then 1 else 0) + ∑ j ∈ univ.erase i, if ‖u i-u j‖ ≤ 2*r then (1 : ℝ) else 0 := by
    have hnon : (0 : ℝ) ≤ ∑ j ∈ univ.erase i, if ‖u i-u j‖ ≤ 2*r then (1 : ℝ) else 0 :=
      sum_nonneg fun j _ => by split_ifs <;> norm_num
    by_cases hi : i ∈ I
    · rw [if_pos hi, if_pos (hI i hi).1]
      exact le_add_of_nonneg_right hnon
    · rw [if_neg hi, zero_add]
      by_cases hp : 1 ≤ a i
      · rw [if_pos hp]
        have hex : ∃ j, j ≠ i ∧ ‖u i-u j‖ ≤ 2*r := by
          by_contra! h
          exact hi (mem_filter.mpr ⟨mem_univ i, hp, fun j hj => h j hj⟩)
        obtain ⟨j,hj,hj'⟩ := hex
        have he := single_le_sum (s := univ.erase i)
          (f := fun j => if ‖u i-u j‖ ≤ 2*r then (1 : ℝ) else 0)
          (fun j _ => by split_ifs <;> norm_num) (mem_erase.mpr ⟨hj,mem_univ _⟩)
        simpa only [if_pos hj'] using he
      · rw [if_neg hp]
        exact hnon
  have ha := avg_le_avg hh
  rw [avg_add] at ha
  have hCard : avg (fun i : Fin n => if i ∈ I then (1 : ℝ) else 0) = I.card / n := by
    rw [avg, Finset.sum_boole]
    congr 2
    simp [Finset.filter_mem_eq_inter, Finset.univ_inter]
  rw [hCard] at ha
  refine ⟨I, by linarith only [ha, hPos, hClose], fun i hi => (hI i hi).1, ?_⟩
  intro i hi j hj
  have hne : i ≠ j := by
    intro h
    subst i
    linarith only [hi, (hI j hj).1]
  exact (hI j hj).2 i hne |>.le.trans_eq (norm_sub_rev _ _)

private def codedBasis : ℕ → Set (Row 7) :=
  Classical.choose (TopologicalSpace.exists_seq_basis (Row 7))

/-- Repeated Cantor digits record membership in each basic open set. -/
def codedWitnessCode : Row 7 → ℝ := repeatedCode codedBasis

set_option maxHeartbeats 1200000 in
/-- The scalar decoder selects a bounded Lipschitz tent aligned with isolated positive hits. -/
lemma coded_menu_functions {b c : ℝ} (hb : 0 < b) (hc : 0 < c) (hc₁ : c ≤ 1) :
    let U (n : ℕ) := ((n+1 : ℕ) : ℝ)^(-(1/5:ℝ))
    let r (n : ℕ) := c * U (n+1)
    let T (n : ℕ) := (n : ℝ)^(1/100:ℝ)
    let code := codedWitnessCode
    ∃ (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ),
      Measurable code ∧ (∀ u, |code u| ≤ 2) ∧
      Measurable (fun p : ℝ × ℝ => decode p.1 p.2) ∧
      ContinuousAt (fun p : ℝ × ℝ => decode p.1 p.2) (0,0) ∧ decode 0 0 = 0 ∧
      Continuous (fun p : Row 5 × ℝ => tent p.1 p.2) ∧
      (∀ u v s, |tent u s - tent v s| ≤ ‖u-v‖) ∧ (∀ u s, |tent u s| ≤ |s|) ∧
      ∀ n > 0, ∀ (s : ℝ) (u : Fin n → Row 7), Function.Injective (fun i => u i 0) →
        let v : Fin n → Row 5 := fun i => codedFeatures (u i)
        let a := codedRecover s u
        let p := decode s (s * avg (fun i => code (u i)))
        |p| ≤ U n ∧
        (Real.exp (-(n : ℝ)) < |s| → (∀ i, ‖v i‖ ≤ T n) →
          3*b ≤ (avg fun i => if 1 ≤ a i then (1 : ℝ) else 0) →
          (avg fun i => ∑ j ∈ univ.erase i, if ‖v i-v j‖ ≤ 2*r n then (1 : ℝ) else 0) ≤ b →
          (∀ i, 0 ≤ tent (v i) p ∧ tent (v i) p ≤ r n) ∧ b*r n ≤ ip a (fun i => tent (v i) p)) := by
  dsimp only
  classical
  let U (n : ℕ) := ((n+1 : ℕ) : ℝ)^(-(1/5:ℝ))
  let r (n : ℕ) := c * U (n+1)
  let T (n : ℕ) := (n : ℝ)^(1/100:ℝ)
  have hU₀ (n : ℕ) : 0 < U n := Real.rpow_pos_of_pos (by positivity) _
  have hr (n : ℕ) : 0 < r n := mul_pos hc (hU₀ _)
  have hUL : Tendsto U atTop (𝓝 0) := by
    have hcast : Tendsto (fun n : ℕ => ((n+1 : ℕ) : ℝ)) atTop atTop :=
      tendsto_natCast_atTop_atTop.comp (tendsto_add_atTop_nat 1)
    exact (tendsto_rpow_neg_atTop (by norm_num : 0 < (1/5:ℝ))).comp hcast
  have hUM : StrictAnti U := by
    intro m n h
    apply Real.rpow_lt_rpow_of_neg (by positivity) _ (by norm_num : -(1/5:ℝ) < 0)
    exact_mod_cast Nat.succ_lt_succ h
  choose N hN using fun n => row_finite_net (d := 5) (T n) (half_pos (hr n))
  let C (n : ℕ) := (N n).powerset
  let k (n : ℕ) := Fintype.card (C n)
  let e (n : ℕ) : Fin (k n) ≃ (C n) := (Fintype.equivFin (C n)).symm
  let f (n : ℕ) (j : Fin (k n)) : Row 5 → ℝ := positiveTent (r n) (e n j).1
  have hfB (n : ℕ) (j : Fin (k n)) (u : Row 5) : 0 ≤ f n j u ∧ f n j u ≤ U (n+1) :=
    ⟨positiveTent_nonneg _ _ _, (positiveTent_le (hr n).le _ _).trans
      (mul_le_of_le_one_left (hU₀ _).le hc₁)⟩
  obtain ⟨tent, knots, hTent, hTentLip, hTentB, hK⟩ :=
    decreasing_tent_windows k U hUM hU₀ hUL f (fun n j => positiveTent_continuous _ _)
      hfB (fun n j => positiveTent_lip _ _)
  let A := codedBasis
  have hA : TopologicalSpace.IsTopologicalBasis (Set.range A) :=
    Classical.choose_spec (TopologicalSpace.exists_seq_basis (Row 7))
  have hAm (j : ℕ) : MeasurableSet (A j) := (hA.isOpen ⟨j, rfl⟩).measurableSet
  let code := repeatedCode A
  let score (n : ℕ) (j : Fin (k n)) (p : ℝ × (Fin n → Row 7)) :=
    ip (codedRecover p.1 p.2) (fun i => f n j (codedFeatures (p.2 i)))
  let good (n : ℕ) (j : Fin (k n)) (p : ℝ × (Fin n → Row 7)) := b*r n ≤ score n j p
  have hCfeat : Continuous codedFeatures := continuous_pi (fun _ => continuous_apply _)
  have hCrec (n : ℕ) : Measurable (fun p : ℝ × (Fin n → Row 7) => codedRecover p.1 p.2) := by
    unfold codedRecover codedSpikeRms codedRamp avg ip
    fun_prop
  have hScore (n : ℕ) (j : Fin (k n)) : Measurable (score n j) := by
    unfold score ip
    apply Measurable.div_const
    apply Finset.measurable_sum
    intro i _
    have hA := (measurable_pi_apply i).comp (hCrec n)
    have hEval : Measurable (fun p : ℝ × (Fin n → Row 7) => p.2 i) :=
      (measurable_pi_apply i).comp measurable_snd
    have hF := (positiveTent_continuous (r n) (e n j).1).measurable.comp
      (hCfeat.measurable.comp hEval)
    exact hA.mul hF
  have hPerm (n : ℕ) (j : Fin (k n)) (s : ℝ) (v : Fin n → Row 7) (p : Equiv.Perm (Fin n)) :
      good n j (s,v ∘ p) ↔ good n j (s,v) := by
    have hm (z : Row n) : avg (z ∘ p) = avg z := by
      unfold avg
      rw [← Equiv.sum_comp p z]
      rfl
    have hpi (x y : Row n) : ip (x ∘ p) (y ∘ p) = ip x y := by
      unfold ip
      congr 1
      simpa [Function.comp_def] using Equiv.sum_comp p (fun i => x i * y i)
    let w : Row n := fun i => codedRamp s (v i 5)
    have hmean : (avg fun i => codedRamp s ((v ∘ p) i 5)) = avg w := hm w
    let r₀ : Row n := fun i => w i - avg w
    have he : (fun i => codedRamp s ((v ∘ p) i 5) - avg w) = r₀ ∘ p := rfl
    have hrec : codedRecover s (v ∘ p) = codedRecover s v ∘ p := by
      unfold codedRecover codedSpikeRms
      dsimp only
      rw [hmean, he, hpi r₀ r₀]
      rfl
    change b*r n ≤ ip (codedRecover s (v ∘ p)) (fun i => f n j (codedFeatures ((v ∘ p) i))) ↔
      b*r n ≤ ip (codedRecover s v) (fun i => f n j (codedFeatures (v i)))
    rw [hrec]
    exact congrArg (fun t : ℝ => b*r n ≤ t) (hpi (codedRecover s v) (fun i => f n j (codedFeatures (v i)))) |>.to_iff
  obtain ⟨decode, hDec, hDecC, hDec₀, hDecExact⟩ :=
    coded_menu_decode A hA hAm (fun v : Row 7 => v 0) (measurable_pi_apply 0)
      k good (fun n j => measurableSet_le measurable_const (hScore n j)) hPerm knots U hUL
      (fun n => (hU₀ n).le) (fun n j => by
        rw [abs_of_pos ((hU₀ _).trans (hK n j).1)]
        exact (hK n j).2.1.le)
  refine ⟨decode,tent,repeatedCode_measurable A hAm,fun u => ?_,hDec,hDecC,hDec₀,
    hTent,hTentLip,fun u s => ?_,fun n hn s u hinj => ?_⟩
  · have h := repeatedCode_bounds A u
    exact (abs_of_nonneg h.1).trans_le h.2
  · exact (abs_of_nonneg (hTentB u s).1).trans_le (hTentB u s).2
  · let p := decode s (s * avg (fun i => code (u i)))
    let v (i : Fin n) := codedFeatures (u i)
    let a := codedRecover s u
    have hd := hDecExact n hn s u hinj
    refine ⟨hd.1, fun hs hv hpos hclose => ?_⟩
    obtain ⟨I,hI,hIpos,hsep⟩ := many_isolated_hits hn v a hb hpos hclose
    obtain ⟨S,hS,hval⟩ := net_tent_alignment (hr n) (N n) v a I
      (fun i => hN n _ (hv i)) hIpos hsep
    let j : Fin (k n) := e n |>.symm ⟨S, mem_powerset.mpr hS⟩
    have he : (e n j).1 = S := congrArg Subtype.val ((e n).apply_symm_apply _)
    have hg : good n j (s,u) := by
      change b*r n ≤ ip a (fun i => positiveTent (r n) (e n j).1 (v i))
      rw [he]
      refine le_trans ?_ hval
      rw [mul_div_assoc]
      have h := mul_le_mul_of_nonneg_left hI (half_pos (hr n)).le
      linarith only [h]
    obtain ⟨j',hgood,hDec_j⟩ := hd.2 hs ⟨j,hg⟩
    have heval (i : Fin n) : tent (v i) p = f n j' (v i) := by
      change tent (v i) (decode s (s * ((∑ i, repeatedCode A (u i)) / (n : ℝ)))) = _
      rw [hDec_j, (hK n j').2.2]
    refine ⟨fun i => ?_, ?_⟩
    · change 0 ≤ tent (v i) p ∧ tent (v i) p ≤ r n
      rw [heval]
      exact ⟨positiveTent_nonneg _ _ _, positiveTent_le (hr n).le _ _⟩
    · change b*r n ≤ ip a (fun i => tent (v i) p)
      rw [show (fun i => tent (v i) p) = fun i => f n j' (v i) from funext heval]
      exact hgood

set_option maxHeartbeats 1200000 in
/-- At the one-hit rows the moving bump is positive only at the distinguished
coordinate, whose normalized direction is the standard single-row spike. -/
lemma coded_one_ramp {n : ℕ} (hn : 1 < n) (s : ℝ) (z : Row n) (i : Fin n)
    (hLo : (1/4:ℝ) < √(n:ℝ)*s) (hHi : √(n:ℝ)*s < 1/2)
    (hi : |z i| < (1:ℝ)/(32*n)) (hj : ∀ j ≠ i, (1:ℝ)/(4*n) ≤ |z j|) :
    let w : Row n := fun j => codedRamp s (z j)
    let π := codedSpikeRms s z
    let v : Row n := fun j => if j = i then 1 else 0
    let κ := √(ip (fun j => v j - avg v) (fun j => v j - avg v))
    0 < π ∧ (fun j => (w j - avg w)/π) = fun j => (v j - avg v)/κ := by
  dsimp only
  let w : Row n := fun j => codedRamp s (z j)
  let π := codedSpikeRms s z
  let v : Row n := fun j => if j = i then 1 else 0
  let κ := √(ip (fun j => v j - avg v) (fun j => v j - avg v))
  have hn' : (0 : ℝ) < n := by exact_mod_cast (show 0 < n by omega)
  have hLo' : 1/(16*(n:ℝ)) < s^2 := by
    have hp := pow_lt_pow_left₀ hLo (by norm_num : (0:ℝ) ≤ 1/4) (by norm_num : (2:ℕ) ≠ 0)
    rw [mul_pow, Real.sq_sqrt hn'.le] at hp
    apply (div_lt_iff₀ (by positivity : (0:ℝ) < 16*n)).2
    nlinarith only [hp]
  have hHi' : s^2 ≤ 1/(4*(n:ℝ)) := by
    have hp := pow_le_pow_left₀ ((by norm_num : (0:ℝ) ≤ 1/4).trans hLo.le) hHi.le 2
    rw [mul_pow, Real.sq_sqrt hn'.le] at hp
    apply (le_div_iff₀ (by positivity : (0:ℝ) < 4*n)).2
    nlinarith only [hp]
  let B := w i
  have hB : 0 < B := by
    unfold B w codedRamp
    apply lt_max_of_lt_right
    apply sub_pos.mpr
    exact hi.trans_le ((div_le_div_of_nonneg_left zero_le_one (by positivity) (by linarith)).trans hLo'.le)
  have hW : w = fun j => if j=i then B else 0 := by
    funext j
    by_cases h : j=i
    · subst j
      simp [B]
    · change max 0 (s^2 - |z j|) = _
      rw [max_eq_left (sub_nonpos.mpr (hHi'.trans (hj j h))), if_neg h]
  have hW' : w = fun j => B * v j := by
    rw [hW]
    funext j
    by_cases h : j=i <;> simp [v,h]
  have hκ : κ = √((n:ℝ)-1) / n := by
    simpa only [one_mul] using single_row_rms hn i (show (0:ℝ) < 1 by norm_num)
  have hπ' : π = B * κ := by
    unfold π codedSpikeRms
    change √(ip (fun j => w j-avg w) (fun j => w j-avg w)) = _
    rw [hW, single_row_rms hn i hB, hκ]
    ring
  have hκ' : 0 < κ := by
    rw [hκ]
    have hcast : (1 : ℝ) < n := by exact_mod_cast hn
    exact div_pos (Real.sqrt_pos_of_pos (sub_pos.mpr hcast)) hn'
  have hπ : 0 < π := hπ'.symm ▸ mul_pos hB hκ'
  refine ⟨hπ, ?_⟩
  funext j
  change (w j - avg w)/π = (v j - avg v)/κ
  rw [hπ', hW', avg_mul_const]
  field_simp [hB.ne', hκ'.ne']
  <;> ring

end TensorEngine.Programs.RankFree
