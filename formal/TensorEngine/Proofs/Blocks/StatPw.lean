/- Piecewise statistics that read moments (round 4, T10): the block average of a piecewise expression Fh of the joint
   vector (moments, block rows), evaluated at executed moments that converge in probability, converges to the Gaussian
   expectation at the limit moments, provided the kinks of Fh have no atom at (limit moments, limit rows). The kinks may
   depend on the moments (a top-k selection of logits that were moved by a moment-dependent training step, a threshold
   given by an empirical quantile, ...).

   Proof: by exact resampling the executed embedded rows have the law of zG(θ̂(E), E_i) with E iid N(0, 1); the
   statistic is then F'(θ'(E), E_i) with the joint parameter θ' = (θ̂, moments), F' is locally regular at
   θ'* = (θ*, μ*) (`NonSmooth.LocReg.eval`: the row map is locally regular, `locReg_stGM`, the moments enter as
   1-Lipschitz parameters), θ' → θ'* in probability (`thetaHatPW_cvp` and the hypothesis on the moments, transported by
   the same resampling), and the LLN with a random parameter (`NonSmooth.lln_param_reg`) concludes. -/
import TensorEngine.Proofs.Programs.NonSmooth.Master
import TensorEngine.Proofs.Programs.NonSmooth.RegLLN
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Blocks.PwBlock
import TensorEngine.Proofs.Blocks.Stat

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX Programs.GenX.NonSmooth
open Limits (PseudoLipschitz)

variable {D : ℕ} (S : Spec D)

/-- The resampled embedded rows: zG(θ̂(E), E_i). -/
def rowsE {m : ℕ} (K : ℕ) (E : Fin m → Fin (K * (D * D)) → ℝ) : Fin m → Fin (K * (D * D)) → ℝ := fun i =>
  zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D))
    (thetaHatG (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D)) (K * (D * D)) E) (E i)

variable {S}

/-- **Law transfer**: a deviation event of a measurable function of the executed block rows has the probability of the
    same event for the assembled resampled rows. -/
lemma dense_rows_law (hX : Meas (xM (eσ S) (eφ S) (eψ S))) {m K : ℕ}
    (H : (Fin m → Fin K → Fin D → ℝ) → ℝ) (hH : Measurable H) (c ε : ℝ) :
    denseLaw S m {W | ε ≤ |H (bvars S m W K) - c|}
      = Limits.weightLaw m (K * (D * D)) {E | ε ≤ |H (asmArr (rowsE S K E) K) - c|} := by
  have hS : MeasurableSet {G : Fin m → Fin (K * (D * D)) → ℝ | ε ≤ |H (asmArr G K) - c|} :=
    measurableSet_le measurable_const (((hH.comp (measurable_asmArr K)).sub_const _).abs)
  rw [dense_event S (fun W => H (bvars S m W K)) (fun Ws => H (asmArr (emb S m Ws K) K))
    (fun Ws => by rw [emb_eq_dense]) (hH.comp (measurable_bvars S hX m K)) c ε]
  have h1 : matsLaw S.Mp m {Ws | ε ≤ |H (asmArr (emb S m Ws K) K) - c|}
      = (matsLaw S.Mp m).map (gvarsT (eMat S) (eTr S) (xM (eσ S) (eφ S) (eψ S)) m (K * (D * D)))
          {G | ε ≤ |H (asmArr G K) - c|} :=
    (Measure.map_apply (measurable_gvarsTM (eMat S) (eTr S) (eσ S) hX _) hS).symm
  rw [h1, resampleGen_law (eMat S) (eTr S) _ hX, Measure.map_apply (measurable_resGen (eMat S) (eTr S) _ hX _) hS]
  congr 1
  ext E
  simp only [Set.mem_preimage, Set.mem_setOf_eq]
  have : resGen (eMat S) (eTr S) (xM (eσ S) (eφ S) (eψ S)) (K * (D * D)) E = rowsE S K E := by
    funext i
    exact resGenM_eq_rowmap (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) _ E i
  rw [this]

lemma norm_fst_le {A B : Type*} [SeminormedAddCommGroup A] [SeminormedAddCommGroup B] (a b : A × B) :
    ‖a.1 - b.1‖ ≤ ‖a - b‖ := by
  rw [Prod.norm_def]
  exact le_max_left _ _

lemma norm_snd_le {A B : Type*} [SeminormedAddCommGroup A] [SeminormedAddCommGroup B] (a b : A × B) :
    ‖a.2 - b.2‖ ≤ ‖a - b‖ := by
  rw [Prod.norm_def]
  exact le_max_right _ _

lemma measurable_joint {N K : ℕ} :
    Measurable (fun p : (Fin N → ℝ) × (Fin K → Fin D → ℝ) => joint p.1 p.2) := by
  refine measurable_pi_iff.2 fun i => ?_
  refine Fin.addCases (fun j => ?_) (fun q => ?_) i
  · simp only [joint, Fin.append_left]
    exact (measurable_pi_apply j).comp measurable_fst
  · simp only [joint, Fin.append_right, rowsFlat]
    exact (measurable_pi_apply _).comp ((measurable_pi_apply _).comp measurable_snd)

variable (S)

/-- **Piecewise statistics that read moments.** Block program with piecewise nonlinearities (`BlockPW`), rank stable,
    block-level kinks without atoms; moments given as measurable functions of the block rows, converging in
    probability to μ*; a well-formed piecewise statistic Fh of the joint vector (moments, rows) whose kinks have no
    atom at (μ*, blockZ). Then the block average of Fh at the executed moments converges to E Fh(μ*, blockZ). -/
theorem block_master_stat_pw (P : BlockPW S) (K N : ℕ)
    (hRS : RankStableG (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D))) (hKO : BlockKinksOK P K)
    (Fh : PExpr (N + K * D)) (hF : Fh.WF) (μs : Fin N → ℝ)
    (hFk : Fh.NoKinkAtom (stdPi (K * (D * D))) (fun ξ => joint μs (blockZ S K ξ)))
    (Mm : ∀ m, (Fin m → Fin K → Fin D → ℝ) → Fin N → ℝ) (hMm : ∀ m, Measurable (Mm m))
    (hμ : ∀ i, BCvP S (fun m W => Mm m (bvars S m W K) i) (μs i)) :
    BCvP S (fun m W => (∑ j, Fh.eval (joint (Mm m (bvars S m W K)) (bvars S m W K j))) / m)
      (∫ ξ, Fh.eval (joint μs (blockZ S K ξ)) ∂(stdPi (K * (D * D)))) := by
  have hφ := pwf_eE P
  have hψ := pwf_eEψ P
  have he := pwFun_eE P
  have heψ := pwFun_eEψ P
  have hX : Meas (xM (eσ S) (eφ S) (eψ S)) := by
    have := meas_xM_pw (eσ S) hφ hψ
    rwa [he, heψ] at this
  set K' := K * (D * D) with hK'
  -- the parameter and its limit
  have hθ := thetaHatPW_cvp (eMat S) (eTr S) (eσ S) hφ hψ
    (pivotsOK_of_rankStable (eMat S) (eTr S) (eσ S) (by rw [he, heψ]; exact hRS) K') (kinksOK_of_block P hKO)
    K' le_rfl le_rfl
  rw [he, heψ] at hθ
  have hK := kinkAt_star (eMat S) (eTr S) (eσ S) hφ (kinksOK_of_block P hKO) (le_refl K')
  have hst : ∀ (s : Fin K') (q : Fin 2), LocReg (fun θ e => stG (eMat S) (eTr S) (eσ S) (eφ S) K' θ e s q)
      (thetaB S K) := by
    intro s q
    have := locReg_stGM (eMat S) (eTr S) (eσ S) hφ K' _ hK s q
    rw [he, heψ] at this
    exact this
  let Θ := GenX.ParG K' × (Fin N → ℝ)
  let θs : Θ := (thetaB S K, μs)
  let θn : ∀ m, (Fin m → Fin K' → ℝ) → Θ := fun m E =>
    (thetaHatG (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) K' K' E, Mm m (asmArr (rowsE S K E) K))
  let u : Fin (N + K * D) → Θ → (Fin K' → ℝ) → ℝ := fun i θ e =>
    joint θ.2 (fun t c => asmRow D (zG (eMat S) (eTr S) (eσ S) (eφ S) K' θ.1 e) t c) i
  have hu : ∀ i, LocReg (u i) θs := by
    intro i
    refine Fin.addCases (fun j => ?_) (fun q => ?_) i
    · simp only [u, joint_castAdd]
      exact LocReg.param (f := fun θ : Θ => θ.2 j) fun θ θ' => by
        have := norm_le_pi_norm (θ.2 - θ'.2) j
        simp only [Pi.sub_apply, Real.norm_eq_abs] at this
        exact this.trans (norm_snd_le θ θ')
    · have e : u (Fin.natAdd N q) = fun θ e => asmRow D (zG (eMat S) (eTr S) (eσ S) (eφ S) K' θ.1 e)
          (finProdFinEquiv.symm q).1 (finProdFinEquiv.symm q).2 := by
        funext θ e
        simp only [u, joint, rowsFlat, Fin.append_right]
      rw [e]
      unfold asmRow
      refine LocReg.finset_sum _ fun b _ => ?_
      unfold rd
      by_cases hb : ((finProdFinEquiv.symm q).1 : ℕ) * (D * D) + ((b : ℕ) + D * ((finProdFinEquiv.symm q).2 : ℕ)) < K'
      · simp only [dif_pos hb]
        exact (hst ⟨_, hb⟩ 0).comp_map (g := Prod.fst) rfl norm_fst_le (r := id) measurable_id (fun a => le_rfl)
          Measure.map_id
      · simp only [dif_neg hb]
        exact LocReg.const 0
  have hFk' : Fh.NoKinkAtom (stdPi K') (fun e i => u i θs e) := by
    convert hFk using 2
    funext i
    rfl
  have hreg : LocReg (fun θ e => Fh.eval (fun i => u i θ e)) θs := LocReg.eval hu Fh hF hFk'
  -- the parameter converges in probability
  have hnorm : ∀ δ > 0, Tendsto (fun m => Limits.weightLaw m K' {E | δ ≤ ‖θn m E - θs‖}) atTop (𝓝 0) := by
    intro δ hδ
    have h1 := Rate.cvI_norm_parGM Rate.rateIdeal_probRate hθ δ hδ
    have h2 : ∀ i, Tendsto (fun m => Limits.weightLaw m K' {E | δ ≤ |Mm m (asmArr (rowsE S K E) K) i - μs i|})
        atTop (𝓝 0) := by
      intro i
      refine (hμ i δ hδ).congr fun m => ?_
      exact dense_rows_law hX (fun G => Mm m G i) ((measurable_pi_apply i).comp (hMm m)) (μs i) δ
    have hu' := (h1.add (tendsto_finset_sum (Finset.univ : Finset (Fin N)) fun i _ => h2 i))
    rw [Finset.sum_const_zero, add_zero] at hu'
    refine tendsto_of_le_zero hu' fun m => ?_
    refine (measure_mono ?_).trans ((measure_union_le _ _).trans (add_le_add le_rfl (measure_iUnion_fintype_le _ _)))
    intro E hE
    simp only [Set.mem_setOf_eq] at hE
    simp only [Set.mem_union, Set.mem_setOf_eq, Set.mem_iUnion]
    by_contra hcon
    push Not at hcon
    obtain ⟨hc1, hc2⟩ := hcon
    have : ‖θn m E - θs‖ < δ := by
      rw [Prod.norm_def, max_lt_iff]
      refine ⟨hc1, ?_⟩
      refine (pi_norm_lt_iff hδ).2 fun i => ?_
      have e : (θn m E - θs).2 i = Mm m (asmArr (rowsE S K E) K) i - μs i := rfl
      rw [Real.norm_eq_abs, e]
      exact hc2 i
    linarith
  have hlln := lln_param_reg hreg θn hnorm
  -- back to the executed rows
  have hmeasH : ∀ m, Measurable fun G : Fin m → Fin K → Fin D → ℝ => (∑ j, Fh.eval (joint (Mm m G) (G j))) / m := by
    intro m
    refine (Finset.measurable_sum _ fun j _ => ?_).div_const _
    exact (PExpr.measurable_eval Fh hF).comp (measurable_joint.comp ((hMm m).prodMk (measurable_pi_apply j)))
  intro ε hε
  refine (hlln ε hε).congr fun m => ?_
  rw [dense_rows_law hX _ (hmeasH m)]
  rfl

end TensorEngine.Blocks
