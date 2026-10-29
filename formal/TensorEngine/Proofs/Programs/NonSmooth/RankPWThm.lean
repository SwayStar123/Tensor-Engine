/- Rank stability of moment-free programs with piecewise nonlinearities, part 3: the theorem (round 6).

   Strong induction over the uses, as `Degenerate/Rank.lean` for jointly pseudo-Lipschitz programs, with "exact at
   every width" replaced by "exact with probability → 1" (`ExactInProb`):
   1. the earlier zero-pivot uses are exact in probability, so their empirical pivots vanish with probability → 1
      (`PivotsOK … K u`): the parameters converge and the master theorem holds up to stage u;
   2. the bad event of `ExactPW.lean` has probability → 0 (`badPW_tendsto`): the empirical pivots of the
      nonzero-pivot uses are nonzero, no row carries all the mass of the opposite-class directions (a fourth moment
      average converges), the resampled rows obey the earlier exact relations (transferred from the executed
      program), and the Gaussian rows ξ_i avoid the null sets of the limit relations (`colRow_null`);
   3. off it every resampled row is a limit-row-map value at a ξ_i avoiding the null set where the a.e. limit relation
      of u (`limit_span_pw`) fails, so (moment-free inputs) the relation holds exactly at every row.
   Hence `RankStableG` (`rankStableG_pw`), so the piecewise master theorem holds with no pivot hypothesis; `KinksOK`
   (no atom at the kinks in the limit) is the only condition besides well-formedness and moment-free degenerate
   inputs. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.NonSmooth.ExactPW
import TensorEngine.Proofs.Programs.NonSmooth.RankPW

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Limits (PseudoLipschitz)

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {eφ eψ : (a : ℕ) → PExpr (a + a)} {K : ℕ} {n : ℕ}

/-! ### Measurability and the affine structure of the Gaussian row -/

section Meas

variable (hφ : PWF eφ) (hψ : PWF eψ)
include hφ hψ

lemma measurable_newCoord (k : ℕ) (i : Fin n) :
    Measurable fun p : (Fin n → Fin k → ℝ) × (Fin n → ℝ) => newCoord mat tr σ (pwFun eφ) (pwFun eψ) k i p.1 p.2 :=
  (measurable_pi_apply _).comp ((measurable_pi_apply i).comp
    ((measurable_resGen mat tr _ (meas_xM_pw σ hφ hψ) (k + 1)).comp (measurable_snocCol n k)))

lemma measurable_preF (i : Fin n) (k : ℕ) :
    Measurable fun p : (Fin n → Fin k → ℝ) × (Fin k → ℝ) × (Fin n → ℝ) =>
      preF mat tr σ eφ eψ K i k p.1 p.2.1 p.2.2 := by
  unfold preF
  by_cases h0 : lsl mat tr σ eφ eψ K k = 0
  · simp only [h0, ↓reduceIte]
    exact (measurable_pi_apply i).comp (measurable_snd.comp measurable_snd)
  · simp only [h0, ↓reduceIte]
    have hb : Measurable fun y : Fin k → ℝ => lbase mat tr σ eφ eψ K k y :=
      (measurable_stG mat tr σ (pwFun eφ) (measurable_pwFun hφ) (k + 1) _ (Fin.last k) 0).comp
        (continuous_id.finSnoc continuous_const).measurable
    exact (((measurable_newCoord hφ hψ k i).comp (measurable_fst.prodMk (measurable_snd.comp measurable_snd))).sub
      (hb.comp (measurable_fst.comp measurable_snd))).div_const _

lemma measurable_newCoord_left (k : ℕ) (i : Fin n) (c : Fin n → ℝ) :
    Measurable fun E : Fin n → Fin k → ℝ => newCoord mat tr σ (pwFun eφ) (pwFun eψ) k i E c :=
  Measurable.comp (g := fun p : (Fin n → Fin k → ℝ) × (Fin n → ℝ) =>
      newCoord mat tr σ (pwFun eφ) (pwFun eψ) k i p.1 p.2) (f := fun E => (E, c))
    (measurable_newCoord hφ hψ k i) (measurable_id.prodMk measurable_const)

lemma measurableSet_goodPW (i : Fin n) (k : ℕ) : MeasurableSet (goodPW mat tr σ eφ eψ K i k) := by
  have hf : Measurable fun E : Fin n → Fin k → ℝ =>
      newCoord mat tr σ (pwFun eφ) (pwFun eψ) k i E (Function.update 0 i 1)
        - newCoord mat tr σ (pwFun eφ) (pwFun eψ) k i E (Function.update 0 i 0) :=
    (measurable_newCoord_left hφ hψ k i _).sub (measurable_newCoord_left hφ hψ k i _)
  have he : goodPW mat tr σ eφ eψ K i k = {_E | k < K} ∩ ({_E | ¬ lsl mat tr σ eφ eψ K k ≠ 0}
      ∪ (fun E : Fin n → Fin k → ℝ => newCoord mat tr σ (pwFun eφ) (pwFun eψ) k i E (Function.update 0 i 1)
        - newCoord mat tr σ (pwFun eφ) (pwFun eψ) k i E (Function.update 0 i 0)) ⁻¹' {0}ᶜ) := by
    ext E
    simp only [goodPW, Set.mem_inter_iff, Set.mem_union, Set.mem_ofPred_eq, Set.mem_preimage, Set.mem_compl_iff,
      Set.mem_singleton_iff, imp_iff_not_or]
  rw [he]
  exact (MeasurableSet.const _).inter ((MeasurableSet.const _).union ((measurableSet_singleton 0).compl.preimage hf))

end Meas

/-- On the good event, coordinate k of the Gaussian row is affine with nonzero slope in entry i of the fresh column. -/
lemma preF_affine (i : Fin n) (k : ℕ) (E : Fin n → Fin k → ℝ) (hE : E ∈ goodPW mat tr σ eφ eψ K i k)
    (y : Fin k → ℝ) : ∃ j : Fin n, ∀ c : Fin n → ℝ, ∃ a b : ℝ, a ≠ 0 ∧
      ∀ x, preF mat tr σ eφ eψ K i k E y (Function.update c j x) = a * x + b := by
  refine ⟨i, fun c => ?_⟩
  obtain ⟨hk, hs⟩ := hE
  unfold preF
  by_cases h0 : lsl mat tr σ eφ eψ K k = 0
  · exact ⟨1, 0, one_ne_zero, fun x => by simp [h0]⟩
  · have hu := fun c x => newCoord_update mat tr σ (pwFun eφ) (pwFun eψ) hk i E c x
    set a := pivHat mat tr σ (pwFun eφ) (pwFun eψ) K k E * (1 - oppMass mat tr σ (pwFun eφ) (pwFun eψ) K k E i)
    have ha : a ≠ 0 := by
      have h1 := hu 0 1
      have h := hs h0
      rw [h1] at h
      simpa using h
    refine ⟨a / lsl mat tr σ eφ eψ K k,
      (newCoord mat tr σ (pwFun eφ) (pwFun eψ) k i E (Function.update c i 0) - lbase mat tr σ eφ eψ K k y)
        / lsl mat tr σ eφ eψ K k, div_ne_zero ha h0, fun x => ?_⟩
    simp only [h0, ↓reduceIte, hu c x]
    ring

/-! ### The null sets -/

variable (hφ : PWF eφ) (hψ : PWF eψ) (hKO : KinksOK mat tr σ eφ eψ K)
include hφ hψ hKO

lemma nullPW_null {β : ℕ → ℕ → ℝ} {u : ℕ} (huK : u ≤ K) (hOK : PivotsOK mat tr σ (pwFun eφ) (pwFun eψ) K u)
    (hB : ∀ k < u, lsl mat tr σ eφ eψ K k = 0 → ExactInProb mat tr σ (pwFun eφ) (pwFun eψ) k (β k)) :
    ∀ k ≤ u, MeasurableSet (nullPW mat tr σ eφ eψ K β k) ∧ stdPi k (nullPW mat tr σ eφ eψ K β k) = 0
  | 0, _ => ⟨MeasurableSet.empty, measure_empty⟩
  | k + 1, hk => by
      have hz : ∀ c, Measurable fun ξ : Fin (k + 1) → ℝ => eg (zG mat tr σ (pwFun eφ) (k + 1)
          (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K (k + 1)) ξ) c := fun c => by
        unfold eg
        by_cases hc : c < k + 1
        · simp only [hc, ↓reduceDIte]
          exact measurable_stG mat tr σ (pwFun eφ) (measurable_pwFun hφ) (k + 1) _ _ 0
        · simp only [hc, ↓reduceDIte]
          exact measurable_const
      have hm : MeasurableSet {ξ : Fin (k + 1) → ℝ | ¬ RelAt mat tr β k (zG mat tr σ (pwFun eφ) (k + 1)
          (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K (k + 1)) ξ)} :=
        (measurableSet_eq_fun (hz k) (Finset.measurable_sum _ fun s _ => by
          split_ifs
          · exact measurable_const.mul (hz s)
          · exact measurable_const)).compl
      by_cases h0 : lsl mat tr σ eφ eψ K k = 0
      · have he : nullPW mat tr σ eφ eψ K β (k + 1) = {ξ | ¬ RelAt mat tr β k (zG mat tr σ (pwFun eφ) (k + 1)
            (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K (k + 1)) ξ)} := by
          ext ξ
          simp [nullPW, h0]
        rw [he]
        refine ⟨hm, ?_⟩
        have hOK' : PivotsOK mat tr σ (pwFun eφ) (pwFun eψ) K (k + 1) := fun a j haj hjK ha hm =>
          hOK a j haj hjK (lt_of_lt_of_le ha hk) hm
        have h := limit_grel_pw mat tr σ hφ hψ (Nat.lt_succ_self k) (hk.trans huK) hOK' hKO
          (hB k (Nat.lt_of_succ_le hk) h0)
        rw [ae_iff] at h
        exact h
      · have he : nullPW mat tr σ eφ eψ K β (k + 1) = ∅ := by
          ext ξ
          simp [nullPW, h0]
        rw [he]
        exact ⟨MeasurableSet.empty, measure_empty⟩

omit hψ hKO in
/-- The limit pivot of instruction k read from stage k + 1 is the limit pivot of the stage-k Gram matrix. -/
lemma lsl_eq {k : ℕ} :
    lsl mat tr σ eφ eψ K k
      = cholRec (cls mat tr) (gramG mat tr σ (pwFun eφ) k (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k)) k k := by
  unfold lsl
  rw [pg_star_chol_pw mat tr σ hφ (Nat.lt_succ_self k) le_rfl]
  exact cholRec_congr (cls mat tr) k (fun c d hc hd => gramPW_stage mat tr σ hφ (Nat.le_succ k) hc hd) k

omit hφ hψ hKO in
/-- The empirical pivot of instruction k is the last diagonal parameter of stage k + 1. -/
lemma pivHat_eq {k : ℕ} (E : Fin n → Fin (k + 1) → ℝ) :
    pivHat mat tr σ (pwFun eφ) (pwFun eψ) K k (initCol E)
      = thetaHatG mat tr σ (pwFun eφ) (pwFun eψ) K (k + 1) E (Fin.last k) (Fin.last k) 0 := by
  show _ = growP _ _ (Fin.last k) (Fin.last k) 0
  rw [growP_lastM]
  rfl

omit hφ hψ hKO in
lemma measurable_eg_row {m : ℕ} (i : Fin n) (s : ℕ) : Measurable fun G : Fin n → Fin m → ℝ => eg (G i) s := by
  unfold eg
  by_cases hs : s < m
  · simp only [hs, ↓reduceDIte]
    exact (measurable_pi_apply _).comp (measurable_pi_apply i)
  · simp only [hs, ↓reduceDIte]
    exact measurable_const

/-- **The bad event has probability → 0** up to stage u, when the earlier zero-pivot uses are exact in probability. -/
theorem badPW_tendsto {β : ℕ → ℕ → ℝ} {u : ℕ} (huK : u ≤ K) (hOK : PivotsOK mat tr σ (pwFun eφ) (pwFun eψ) K u)
    (hB : ∀ k < u, lsl mat tr σ eφ eψ K k = 0 → ExactInProb mat tr σ (pwFun eφ) (pwFun eψ) k (β k)) :
    ∀ k ≤ u, Tendsto (fun n => Limits.weightLaw n k (badPW mat tr σ eφ eψ K (n := n) β k)) atTop (𝓝 0)
  | 0, _ => by simp [badPW]
  | k + 1, hk => by
      have hkK : k < K := lt_of_lt_of_le (Nat.lt_of_succ_le hk) huK
      have ih := badPW_tendsto huK hOK hB k (Nat.le_of_succ_le hk)
      have hX := meas_xM_pw σ hφ hψ
      -- the four parts of the bad event
      set A1 : (n : ℕ) → Set (Fin n → Fin (k + 1) → ℝ) := fun n => initCol ⁻¹' badPW mat tr σ eφ eψ K β k
      set A2 : (n : ℕ) → Set (Fin n → Fin (k + 1) → ℝ) := fun n =>
        {E | ∃ i, initCol E ∉ goodPW mat tr σ eφ eψ K i k}
      set A3 : (n : ℕ) → Set (Fin n → Fin (k + 1) → ℝ) := fun n =>
        {E | lsl mat tr σ eφ eψ K k = 0 ∧ ∃ i, ¬ RelAt mat tr β k (resGen mat tr (xM σ (pwFun eφ) (pwFun eψ)) (k + 1) E i)}
      set A4 : (n : ℕ) → Set (Fin n → Fin (k + 1) → ℝ) := fun n => ⋃ i, {E | E ∈ allGood
        (goodPW mat tr σ eφ eψ K i) (k + 1) ∧ colRow (preF mat tr σ eφ eψ K i) (k + 1) E
          ∈ nullPW mat tr σ eφ eψ K β (k + 1)}
      have hsub : ∀ n, badPW mat tr σ eφ eψ K (n := n) β (k + 1) ⊆ A1 n ∪ A2 n ∪ A3 n ∪ A4 n := by
        intro n E hE
        simp only [badPW, Set.mem_ofPred_eq] at hE
        by_cases h1 : initCol E ∈ badPW mat tr σ eφ eψ K β k
        · exact Or.inl (Or.inl (Or.inl h1))
        by_cases h2 : ∃ i, initCol E ∉ goodPW mat tr σ eφ eψ K i k
        · exact Or.inl (Or.inl (Or.inr h2))
        push Not at h2
        obtain ⟨i, hi⟩ := hE.resolve_left h1
        rcases hi with hi | hi | hi
        · exact absurd (h2 i) hi
        · exact Or.inl (Or.inr ⟨hi.1, i, hi.2⟩)
        · exact Or.inr (Set.mem_iUnion.2 ⟨i, ⟨allGood_of_not_badPW i k _ h1, h2 i⟩, hi⟩)
      -- A1: the earlier stages
      have h1 : Tendsto (fun n => Limits.weightLaw n (k + 1) (A1 n)) atTop (𝓝 0) := by
        refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds ih (fun _ => zero_le) fun n => ?_
        have h := Measure.le_map_apply (μ := Limits.weightLaw n (k + 1)) (measurable_initCol n k).aemeasurable
          (badPW mat tr σ eφ eψ K β k)
        rwa [weightLaw_map_initCol] at h
      -- A2: the good event of stage k
      have h2 : Tendsto (fun n => Limits.weightLaw n (k + 1) (A2 n)) atTop (𝓝 0) := by
        by_cases h0 : lsl mat tr σ eφ eψ K k = 0
        · have he : ∀ n, A2 n = ∅ := fun n => Set.eq_empty_of_forall_notMem fun E hE => by
            obtain ⟨i, hi⟩ := hE
            exact hi ⟨hkK, fun h => absurd h0 h⟩
          simp [he]
        -- the empirical pivot converges to the nonzero limit pivot
        have hθ := thetaHatPW_cvp mat tr σ hφ hψ hOK hKO (k + 1) (Nat.succ_le_of_lt hkK) hk (Fin.last k)
          (Fin.last k) 0
        have hθ0 : thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K (k + 1) (Fin.last k) (Fin.last k) 0
            = lsl mat tr σ eφ eψ K k := by
          unfold lsl pg
          simp only [Nat.lt_succ_self, ↓reduceDIte]
          rfl
        rw [hθ0] at hθ
        have hP := hθ _ (abs_pos.2 h0)
        -- no row carries all the mass of the opposite-class directions: a fourth-moment average converges
        set Q : ParG k → (Fin k → ℝ) → ℝ := fun θ e => (∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
          sg (stG mat tr σ (pwFun eφ) k θ e) 1 t ^ 2 else 0) ^ 2
        have hK := kinkAt_star mat tr σ hφ hKO hkK.le
        have hS := locReg_stGM mat tr σ hφ k _ hK
        have hQ : LocReg Q (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k) := by
          have hs : LocReg (fun θ e => ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
              sg (stG mat tr σ (pwFun eφ) k θ e) 1 t ^ 2 else 0) (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k) :=
            LocReg.finset_sum _ fun t _ => LocReg.ite_const _ (by
              simpa only [sq] using (locReg_sg hS 1 t).mul (locReg_sg hS 1 t))
          exact LocReg.congr (fun θ e => (sq _).symm) (hs.mul hs)
        have hL := lln_param_reg hQ (fun n E => thetaHatG mat tr σ (pwFun eφ) (pwFun eψ) K k E)
          (cvp_norm_parGM (thetaHatPW_cvp mat tr σ hφ hψ hOK hKO k hkK.le (Nat.le_of_succ_le hk)))
        set I := ∫ ξ, Q (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k) ξ ∂(stdPi k)
        have hmass : ∀ n (E' : Fin n → Fin k → ℝ) (i : Fin n),
            oppMass mat tr σ (pwFun eφ) (pwFun eψ) K k E' i = 1 →
              (n : ℝ) ≤ (∑ j, Q (thetaHatG mat tr σ (pwFun eφ) (pwFun eψ) K k E') (E' j)) / n := by
          intro n E' i hi
          have hn : (0 : ℝ) < n := Nat.cast_pos.2 (Fin.pos i)
          set Sm : Fin n → ℝ := fun j => ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
            sg (stG mat tr σ (pwFun eφ) k (thetaHatG mat tr σ (pwFun eφ) (pwFun eψ) K k E') (E' j)) 1 t ^ 2 else 0
          have hSi : Sm i = n := by
            have h' : oppMass mat tr σ (pwFun eφ) (pwFun eψ) K k E' i = Sm i / n := by
              unfold oppMass dirHat
              rw [Finset.sum_div]
              refine Finset.sum_congr rfl fun t _ => ?_
              split_ifs <;> simp
            rw [h', div_eq_one_iff_eq hn.ne'] at hi
            exact hi
          have hle : Sm i ^ 2 ≤ ∑ j, Sm j ^ 2 :=
            Finset.single_le_sum (f := fun j => Sm j ^ 2) (fun j _ => sq_nonneg _) (Finset.mem_univ i)
          rw [le_div_iff₀ hn]
          calc (n : ℝ) * n = Sm i ^ 2 := by rw [hSi]; ring
            _ ≤ ∑ j, Sm j ^ 2 := hle
        have hM : Tendsto (fun n => Limits.weightLaw n k {E' : Fin n → Fin k → ℝ |
            ∃ i, oppMass mat tr σ (pwFun eφ) (pwFun eψ) K k E' i = 1}) atTop (𝓝 0) := by
          refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (hL 1 one_pos)
            (Eventually.of_forall fun _ => zero_le) ?_
          filter_upwards [eventually_ge_atTop ⌈I + 1⌉₊] with n hn
          refine measure_mono fun E' hE' => ?_
          obtain ⟨i, hi⟩ := hE'
          have h := hmass n E' i hi
          have hI : I + 1 ≤ (n : ℝ) := (Nat.le_ceil _).trans (by exact_mod_cast hn)
          show 1 ≤ |_ - I|
          rw [abs_of_nonneg (by linarith)]
          linarith
        have hM' : Tendsto (fun n => Limits.weightLaw n (k + 1) (initCol ⁻¹' {E' : Fin n → Fin k → ℝ |
            ∃ i, oppMass mat tr σ (pwFun eφ) (pwFun eψ) K k E' i = 1})) atTop (𝓝 0) := by
          refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hM (fun _ => zero_le) fun n => ?_
          have h := Measure.le_map_apply (μ := Limits.weightLaw n (k + 1)) (measurable_initCol n k).aemeasurable
            {E' : Fin n → Fin k → ℝ | ∃ i, oppMass mat tr σ (pwFun eφ) (pwFun eψ) K k E' i = 1}
          rwa [weightLaw_map_initCol] at h
        refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (by simpa using hP.add hM')
          (fun _ => zero_le) fun n => (measure_mono fun E hE => ?_).trans (measure_union_le _ _)
        obtain ⟨i, hi⟩ := hE
        have hs : newCoord mat tr σ (pwFun eφ) (pwFun eψ) k i (initCol E) (Function.update 0 i 1)
            - newCoord mat tr σ (pwFun eφ) (pwFun eψ) k i (initCol E) (Function.update 0 i 0) = 0 := by
          by_contra hne
          exact hi ⟨hkK, fun _ => hne⟩
        rw [newCoord_update mat tr σ (pwFun eφ) (pwFun eψ) hkK i (initCol E) 0 1] at hs
        have hs' : pivHat mat tr σ (pwFun eφ) (pwFun eψ) K k (initCol E)
            * (1 - oppMass mat tr σ (pwFun eφ) (pwFun eψ) K k (initCol E) i) = 0 := by linarith
        rcases mul_eq_zero.1 hs' with hp | hp
        · left
          show |lsl mat tr σ eφ eψ K k| ≤ |_ - lsl mat tr σ eφ eψ K k|
          rw [← pivHat_eq, hp, zero_sub, abs_neg]
        · right
          exact ⟨i, by linarith⟩
      -- A3: the resampled rows obey the earlier exact relations
      have h3 : Tendsto (fun n => Limits.weightLaw n (k + 1) (A3 n)) atTop (𝓝 0) := by
        by_cases h0 : lsl mat tr σ eφ eψ K k = 0
        · set S : (n : ℕ) → Set (Fin n → Fin (k + 1) → ℝ) := fun n => {G | ∃ i, ¬ RelAt mat tr β k (G i)}
          have hSm : ∀ n, MeasurableSet (S n) := fun n => by
            have he : S n = ⋃ i, {G : Fin n → Fin (k + 1) → ℝ | eg (G i) k = ∑ s : Fin k,
                if cls mat tr s = cls mat tr k then β k s * eg (G i) s else 0}ᶜ := by
              ext G
              simp [S, RelAt]
            rw [he]
            refine MeasurableSet.iUnion fun i => (measurableSet_eq_fun (measurable_eg_row i k)
              (Finset.measurable_sum _ fun s _ => ?_)).compl
            by_cases hc : cls mat tr s = cls mat tr k
            · simp only [hc, ↓reduceIte]
              exact measurable_const.mul (measurable_eg_row i s)
            · simp only [hc, ↓reduceIte]
              exact measurable_const
          have he : ∀ n, Limits.weightLaw n (k + 1) (A3 n)
              = matsLaw M n (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n (k + 1) ⁻¹' S n) := fun n => by
            have hA : A3 n = resGen mat tr (xM σ (pwFun eφ) (pwFun eψ)) (k + 1) ⁻¹' S n := by
              ext E
              simp [A3, S, h0]
            rw [hA, ← Measure.map_apply (measurable_resGen mat tr _ hX (k + 1)) (hSm n),
              ← resampleGen_law mat tr _ hX (k + 1), Measure.map_apply (measurable_gvarsTM mat tr σ hX (k + 1)) (hSm n)]
          simp only [he]
          refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (hB k (Nat.lt_of_succ_le hk) h0)
            (fun _ => zero_le) fun n => measure_mono fun Ws hWs => ?_
          obtain ⟨i, hi⟩ := hWs
          intro hrel
          exact hi (gvar_rel_of_input_rel mat tr (xM σ (pwFun eφ) (pwFun eψ)) (Nat.lt_succ_self k) Ws (β k) hrel i)
        · have he : ∀ n, A3 n = ∅ := fun n => Set.eq_empty_of_forall_notMem fun E hE => h0 hE.1
          simp [he]
      -- A4: the Gaussian rows avoid the null sets
      have h4 : ∀ n, Limits.weightLaw n (k + 1) (A4 n) = 0 := fun n => by
        obtain ⟨hNm, hN0⟩ := nullPW_null hφ hψ hKO huK hOK hB (k + 1) hk
        exact measure_iUnion_null fun i => colRow_null (measurable_preF hφ hψ i) (measurableSet_goodPW hφ hψ i)
          (fun k E hE y => preF_affine i k E hE y) (k + 1) _ hNm hN0
      have hsum := ((h1.add h2).add h3).add (tendsto_const_nhds (x := (0 : ENNReal)))
      simp only [add_zero] at hsum
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hsum (fun _ => zero_le) fun n => ?_
      refine (measure_mono (hsub n)).trans ((measure_union_le _ _).trans ?_)
      rw [h4 n, add_zero]
      exact (measure_union_le _ _).trans (add_le_add (measure_union_le _ _) le_rfl)

/-- **Zero limit pivots are exact in probability.** In a program with piecewise nonlinearities whose degenerate uses
    do not read the moments, every use u < K with a zero limit pivot has an executed input that is a fixed linear
    combination of the inputs of the earlier uses of its class, at every coordinate, with probability → 1. -/
theorem exactInProb_pw (hMF : DegMomentFree mat tr σ (pwFun eφ) (pwFun eψ) K) :
    ∀ u < K, cholRec (cls mat tr) (gramG mat tr σ (pwFun eφ) u (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K u)) u u = 0 →
      ∃ β : ℕ → ℝ, ExactInProb mat tr σ (pwFun eφ) (pwFun eψ) u β := by
  intro u
  induction u using Nat.strong_induction_on with
  | _ u ih =>
  intro hu h0
  have hX := meas_xM_pw σ hφ hψ
  -- 1. the earlier zero pivots vanish at finite width with probability → 1
  have hOK : PivotsOK mat tr σ (pwFun eφ) (pwFun eψ) K u := by
    intro u' j _ _ hu' _
    by_cases hp : cholRec (cls mat tr) (gramG mat tr σ (pwFun eφ) u'
        (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K u')) u' u' = 0
    · right
      obtain ⟨β, hβ⟩ := ih u' hu' (hu'.trans hu) hp
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hβ (fun _ => zero_le)
        fun n => measure_mono fun Ws hWs hrel => hWs (empPivot_eq_zero_of_rel mat tr σ _ _ Ws β hrel)
    · exact Or.inl hp
  -- 2. their coefficients
  classical
  have hex : ∀ k (h : k < u ∧ lsl mat tr σ eφ eψ K k = 0), ∃ β : ℕ → ℝ,
      ExactInProb mat tr σ (pwFun eφ) (pwFun eψ) k β := fun k h =>
    ih k h.1 (h.1.trans hu) ((lsl_eq hφ).symm.trans h.2)
  set B : ℕ → ℕ → ℝ := fun k => if h : k < u ∧ lsl mat tr σ eφ eψ K k = 0 then (hex k h).choose else 0
  have hB : ∀ k < u, lsl mat tr σ eφ eψ K k = 0 → ExactInProb mat tr σ (pwFun eφ) (pwFun eψ) k (B k) :=
    fun k hk hk0 => by
      simp only [B, hk, hk0, and_self, ↓reduceDIte]
      exact (hex k ⟨hk, hk0⟩).choose_spec
  have hbad := badPW_tendsto hφ hψ hKO hu.le hOK hB u le_rfl
  -- 3. the almost-everywhere limit relation of u
  set θ := thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K u with hθ
  obtain ⟨β, hβ⟩ := limit_span_pw mat tr σ hφ hu h0
  set Nf : Set (Fin u → ℝ) := {ξ | ¬ inpM σ (pwFun eφ) θ u u (zG mat tr σ (pwFun eφ) u θ ξ)
    = ∑ s : Fin u, if cls mat tr s = cls mat tr u then
        β s * inpM σ (pwFun eφ) θ u s (zG mat tr σ (pwFun eφ) u θ ξ) else 0} with hNf
  have hzm : Measurable (zG mat tr σ (pwFun eφ) u θ) := measurable_pi_iff.2 fun c =>
    measurable_stG mat tr σ (pwFun eφ) (measurable_pwFun hφ) u θ c 0
  have hinm : ∀ a, Measurable fun ξ => inpM σ (pwFun eφ) θ u a (zG mat tr σ (pwFun eφ) u θ ξ) := fun a =>
    (measurable_inp_zG mat tr σ hφ θ a)
  have hNfm : MeasurableSet Nf := (measurableSet_eq_fun (hinm u) (Finset.measurable_sum _ fun s _ => by
    by_cases hc : cls mat tr s = cls mat tr u
    · simp only [hc, ↓reduceIte]
      exact measurable_const.mul (hinm s)
    · simp only [hc, ↓reduceIte]
      exact measurable_const)).compl
  have hNf0 : stdPi u Nf = 0 := by
    rw [ae_iff] at hβ
    exact hβ
  refine ⟨β, ?_⟩
  -- 4. transfer to the resampled program, where off the bad event every row is a limit-row-map value
  set S : (n : ℕ) → Set (Fin n → Fin u → ℝ) := fun n => {G | ¬ ∀ j, xin (xM σ (pwFun eφ) (pwFun eψ)) G u j
    = ∑ s : Fin u, if cls mat tr s = cls mat tr u then β s * xin (xM σ (pwFun eφ) (pwFun eψ)) G s j else 0}
  have hSm : ∀ n, MeasurableSet (S n) := fun n => by
    have hx : ∀ a (j : Fin n), Measurable fun G : Fin n → Fin u → ℝ => xin (xM σ (pwFun eφ) (pwFun eψ)) G a j :=
      fun a j => (measurable_pi_apply j).comp (measurable_xin_of hX measurable_id a)
    have he : S n = (⋂ j, {G : Fin n → Fin u → ℝ | xin (xM σ (pwFun eφ) (pwFun eψ)) G u j
        = ∑ s : Fin u, if cls mat tr s = cls mat tr u then
          β s * xin (xM σ (pwFun eφ) (pwFun eψ)) G s j else 0})ᶜ := by
      ext G
      simp [S]
    rw [he]
    refine (MeasurableSet.iInter fun j => measurableSet_eq_fun (hx u j) (Finset.measurable_sum _ fun s _ => ?_)).compl
    by_cases hc : cls mat tr s = cls mat tr u
    · simp only [hc, ↓reduceIte]
      exact measurable_const.mul (hx s j)
    · simp only [hc, ↓reduceIte]
      exact measurable_const
  have he : ∀ n, matsLaw M n {Ws | ¬ ∀ j, xin (xM σ (pwFun eφ) (pwFun eψ))
        (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n u Ws) u j
      = ∑ s : Fin u, if cls mat tr s = cls mat tr u then
          β s * xin (xM σ (pwFun eφ) (pwFun eψ)) (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n u Ws) s j else 0}
      = Limits.weightLaw n u (resGen mat tr (xM σ (pwFun eφ) (pwFun eψ)) u ⁻¹' S n) := fun n => by
    rw [← Measure.map_apply (measurable_resGen mat tr _ hX u) (hSm n), ← resampleGen_law mat tr _ hX u,
      Measure.map_apply (measurable_gvarsTM mat tr σ hX u) (hSm n)]
    rfl
  -- the inputs of u and of its class do not read the moments
  obtain ⟨hMFu, hMFs⟩ := hMF u hu h0
  have hin : ∀ {n} (G : Fin n → Fin u → ℝ) (j : Fin n) (a : ℕ), a ≤ u → MomentFreeAt (pwFun eφ) a →
      xin (xM σ (pwFun eφ) (pwFun eψ)) G a j = inpM σ (pwFun eφ) θ u a (G j) := by
    intro n G j a ha hfa
    rw [xin_xM σ _ _ G ha j]
    unfold inpM
    simp only [ha, ↓reduceDIte]
    congr 1
    exact hfa _ _ _
  have hsub : ∀ n, resGen mat tr (xM σ (pwFun eφ) (pwFun eψ)) u ⁻¹' S n ⊆ badPW mat tr σ eφ eψ K B u
      ∪ ⋃ i, {E | E ∈ allGood (goodPW mat tr σ eφ eψ K i) u ∧ colRow (preF mat tr σ eφ eψ K i) u E ∈ Nf} := by
    intro n E hE
    by_contra hc
    simp only [Set.mem_union, Set.mem_iUnion, Set.mem_ofPred_eq, not_or, not_exists, not_and] at hc
    obtain ⟨hnb, hgood⟩ := hc
    apply hE
    intro j
    have hrow := zG_preRow u hu.le E hnb j
    have hj := hgood j (allGood_of_not_badPW j u E hnb)
    simp only [hNf, Set.mem_ofPred_eq, not_not] at hj
    rw [hin _ j u le_rfl hMFu, ← hrow, hj]
    refine Finset.sum_congr rfl fun s _ => ?_
    split_ifs with hc
    · rw [hin _ j s s.isLt.le (hMFs s s.isLt hc), ← hrow]
    · rfl
  unfold ExactInProb
  simp only [he]
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hbad (fun _ => zero_le)
    fun n => (measure_mono (hsub n)).trans ((measure_union_le _ _).trans ?_)
  rw [measure_iUnion_null fun i => colRow_null (measurable_preF hφ hψ i) (measurableSet_goodPW hφ hψ i)
    (fun k E hE y => preF_affine i k E hE y) u Nf hNfm hNf0, add_zero]

/-- **Programs with piecewise nonlinearities whose degenerate uses do not read the moments are rank stable**
    (under the no-atom condition `KinksOK`): no nondegeneracy hypothesis. -/
theorem rankStableG_pw (hMF : DegMomentFree mat tr σ (pwFun eφ) (pwFun eψ) K) :
    RankStableG mat tr σ (pwFun eφ) (pwFun eψ) K := by
  intro u j huj hjK _ h0
  obtain ⟨β, hβ⟩ := exactInProb_pw hφ hψ hKO hMF u (huj.trans hjK) h0
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hβ (fun _ => zero_le)
    fun n => measure_mono fun Ws hWs hrel => hWs (empPivot_eq_zero_of_rel mat tr σ _ _ Ws β hrel)

end TensorEngine.Programs.GenX.NonSmooth
