/- Part (I), the induction: measurability of the program maps, the fibre step (rank-one conditioning given
   the past), and the exact resampling law `resample_law` at every width n. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.Programs.Resample

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs

section Measurability

variable {n : ℕ}

lemma measurable_vec_smul {Ω : Type*} [MeasurableSpace Ω] {c : Ω → ℝ} {u : Ω → Fin n → ℝ}
    (hc : Measurable c) (hu : Measurable u) : Measurable fun ω => c ω • u ω := by
  rw [measurable_pi_iff]
  intro j
  simp only [Pi.smul_apply, smul_eq_mul]
  exact hc.mul ((measurable_pi_apply j).comp hu)

lemma measurable_vec_sub {Ω : Type*} [MeasurableSpace Ω] {u v : Ω → Fin n → ℝ}
    (hu : Measurable u) (hv : Measurable v) : Measurable fun ω => u ω - v ω := by
  rw [measurable_pi_iff]
  intro j
  simp only [Pi.sub_apply]
  exact ((measurable_pi_apply j).comp hu).sub ((measurable_pi_apply j).comp hv)

lemma measurable_vec_sum {Ω ι : Type*} [MeasurableSpace Ω] (S : Finset ι) {f : ι → Ω → Fin n → ℝ}
    (hf : ∀ i ∈ S, Measurable (f i)) : Measurable fun ω => ∑ i ∈ S, f i ω := by
  rw [measurable_pi_iff]
  intro j
  simp only [Finset.sum_apply]
  exact Finset.measurable_sum (f := fun i ω => f i ω j) _ fun i hi => (measurable_pi_apply j).comp (hf i hi)

lemma measurable_ip {Ω : Type*} [MeasurableSpace Ω] {f g : Ω → Fin n → ℝ} (hf : Measurable f)
    (hg : Measurable g) : Measurable fun ω => ip (f ω) (g ω) := by
  unfold ip
  exact (Finset.measurable_sum (f := fun i ω => f ω i * g ω i) _ fun i _ =>
    ((measurable_pi_apply i).comp hf).mul ((measurable_pi_apply i).comp hg)).div_const _

variable {M : ℕ} (mat : ℕ → Fin M)

lemma measurable_gsDirs {Ω : Type*} [MeasurableSpace Ω] {x : Ω → ℕ → Fin n → ℝ}
    (hx : ∀ a, Measurable fun ω => x ω a) : ∀ t s, Measurable fun ω => gsDirs mat (x ω) t s
  | 0, _ => measurable_const
  | t + 1, s => by
      have ih := measurable_gsDirs hx t
      simp only [gsDirs, Function.update_apply]
      by_cases hs : s = t
      · simp only [hs, ite_true]
        unfold gsStep
        have hu : Measurable fun ω => x ω t - ∑ s ∈ range t,
            (if mat s = mat t then ip (x ω t) (gsDirs mat (x ω) t s) else 0) • gsDirs mat (x ω) t s := by
          refine measurable_vec_sub (hx t) (measurable_vec_sum _ fun s _ => ?_)
          refine measurable_vec_smul ?_ (ih s)
          by_cases hm : mat s = mat t
          · simp only [hm, ite_true]
            exact measurable_ip (hx t) (ih s)
          · simp only [hm, ite_false]
            exact measurable_const
        exact measurable_vec_smul (measurable_ip hu hu).sqrt.inv hu
      · simp only [hs, ite_false]
        exact ih s

lemma measurable_gsDir {Ω : Type*} [MeasurableSpace Ω] {x : Ω → ℕ → Fin n → ℝ}
    (hx : ∀ a, Measurable fun ω => x ω a) (t : ℕ) : Measurable fun ω => gsDir mat (x ω) t :=
  measurable_gsDirs mat hx (t + 1) t

variable (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} (hφ : ∀ k, Measurable (φ k))
include hφ

lemma measurable_inp (k a : ℕ) : Measurable (inp σ φ k a) := by
  by_cases h : a ≤ k
  · have : inp σ φ k a = fun u => σ a * φ a (fun i => u (Fin.castLE h i)) := by
      funext u
      simp only [inp, dif_pos h]
    rw [this]
    exact measurable_const.mul ((hφ a).comp (measurable_pi_iff.2 fun i => measurable_pi_apply _))
  · have : inp σ φ k a = fun _ => 0 := by
      funext u
      simp only [inp, dif_neg h]
    rw [this]
    exact measurable_const

lemma measurable_resG : ∀ k, Measurable (resG mat σ φ n k)
  | 0 => measurable_const
  | k + 1 => by
      have ih := measurable_resG k
      have hG : Measurable fun E : Fin n → Fin (k + 1) → ℝ => resG mat σ φ n k (initCol E) :=
        ih.comp (measurable_initCol n k)
      have hΓ : ∀ a b, Measurable fun E : Fin n → Fin (k + 1) → ℝ =>
          empGram σ φ (resG mat σ φ n k (initCol E)) a b := by
        intro a b
        unfold empGram
        exact (Finset.measurable_sum (f := fun i E => inp σ φ k a (resG mat σ φ n k (initCol E) i)
            * inp σ φ k b (resG mat σ φ n k (initCol E) i)) _ fun i _ =>
          ((measurable_inp σ hφ k a).comp ((measurable_pi_apply i).comp hG)).mul
            ((measurable_inp σ hφ k b).comp ((measurable_pi_apply i).comp hG))).div_const _
      have hL := measurable_cholRec mat hΓ
      rw [measurable_pi_iff]
      intro i
      have hsum : Measurable fun E : Fin n → Fin (k + 1) → ℝ =>
          ∑ t : Fin (k + 1), cholRec mat (empGram σ φ (resG mat σ φ n k (initCol E))) k t * E i t :=
        Finset.measurable_sum (f := fun (t : Fin (k + 1)) (E : Fin n → Fin (k + 1) → ℝ) =>
          cholRec mat (empGram σ φ (resG mat σ φ n k (initCol E))) k t * E i t) _ fun t _ => (hL k t).mul ((measurable_pi_apply t).comp (measurable_pi_apply i))
      have hfst : Measurable fun E : Fin n → Fin (k + 1) → ℝ => resG mat σ φ n k (initCol E) i :=
        (measurable_pi_apply i).comp hG
      exact (Continuous.finSnoc (A := fun _ => ℝ) continuous_fst continuous_snd).measurable.comp
        (hfst.prodMk hsum)

lemma measurable_qd (k s : ℕ) :
    Measurable fun E : Fin n → Fin k → ℝ => qd mat σ φ (resG mat σ φ n k E) s := by
  unfold qd
  refine measurable_vec_smul measurable_const ?_
  refine measurable_gsDir mat (x := fun E => xin σ φ (resG mat σ φ n k E)) (fun a => ?_) s
  rw [measurable_pi_iff]
  intro j
  exact (measurable_inp σ hφ k a).comp ((measurable_pi_apply j).comp (measurable_resG mat σ hφ k))

lemma measurable_piPerp (k : ℕ) (w : Fin M) (l j : Fin n) :
    Measurable fun E : Fin n → Fin k → ℝ => piPerp mat σ φ (resG mat σ φ n k E) w l j := by
  unfold piPerp
  refine measurable_const.sub (Finset.measurable_sum (f := fun (s : Fin k) E => if mat s = w then
    qd mat σ φ (resG mat σ φ n k E) s l * qd mat σ φ (resG mat σ φ n k E) s j else 0) _ fun s _ => ?_)
  by_cases hm : mat (s : ℕ) = w
  · simp only [hm, ite_true]
    exact ((measurable_pi_apply l).comp (measurable_qd mat σ hφ k s)).mul
      ((measurable_pi_apply j).comp (measurable_qd mat σ hφ k s))
  · simp only [hm, ite_false]
    exact measurable_const

lemma measurable_recon (k : ℕ) :
    Measurable fun p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ) => recon mat σ φ k p.1 p.2 := by
  rw [measurable_pi_iff]
  intro c
  obtain ⟨w, i, j⟩ := c
  simp only [recon, reconWith]
  refine (Finset.measurable_sum (f := fun (s : Fin k) (p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ)) =>
      if mat s = w then p.1 i s * qd mat σ φ (resG mat σ φ n k p.1) s j else 0) _ fun s _ => ?_).add
    (Finset.measurable_sum (f := fun l (p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ)) =>
      p.2 (w, i, l) * piPerp mat σ φ (resG mat σ φ n k p.1) w l j) _ fun l _ => ?_)
  · by_cases hm : mat (s : ℕ) = w
    · simp only [hm, ite_true]
      have h1 : Measurable fun p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ) => p.1 i s :=
        (measurable_pi_apply s).comp ((measurable_pi_apply i).comp measurable_fst)
      have h2 : Measurable fun p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ) =>
          qd mat σ φ (resG mat σ φ n k p.1) s j :=
        ((measurable_pi_apply j).comp (measurable_qd mat σ hφ k s)).comp measurable_fst
      exact h1.mul h2
    · simp only [hm, ite_false]
      exact measurable_const
  · have h1 : Measurable fun p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ) => p.2 (w, i, l) :=
      (measurable_pi_apply _).comp measurable_snd
    have h2 : Measurable fun p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ) =>
        piPerp mat σ φ (resG mat σ φ n k p.1) w l j :=
      (measurable_piPerp mat σ hφ k w l j).comp measurable_fst
    exact h1.mul h2

lemma measurable_gvarsR : ∀ k, Measurable (gvarsR mat σ φ n k)
  | 0 => measurable_const
  | k + 1 => by
      have ih := measurable_gvarsR k
      rw [measurable_pi_iff]
      intro i
      have hlin : Measurable fun W : Idx M n → ℝ =>
          Ops.linear (σ k / Real.sqrt n) (blk W (mat k)) (fun j => φ k (gvarsR mat σ φ n k W j)) i := by
        simp only [Ops.linear_apply, blk]
        exact (Finset.measurable_sum (f := fun j (W : Idx M n → ℝ) => W (mat k, i, j)
          * φ k (gvarsR mat σ φ n k W j)) _ fun j _ => (measurable_pi_apply _).mul
            ((hφ k).comp ((measurable_pi_apply j).comp ih))).mul_const _
      have hfst : Measurable fun W : Idx M n → ℝ => gvarsR mat σ φ n k W i := (measurable_pi_apply i).comp ih
      exact (Continuous.finSnoc (A := fun _ => ℝ) continuous_fst continuous_snd).measurable.comp
        (hfst.prodMk hlin)

lemma measurable_stepT (k : ℕ) : Measurable (stepT mat σ φ (M := M) n k) := by
  unfold stepT
  refine Measurable.prodMk ?_ measurable_snd
  rw [measurable_pi_iff]
  intro i
  have hlin : Measurable fun p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ) =>
      Ops.linear (σ k / Real.sqrt n) (blk p.2 (mat k)) (fun j => φ k (p.1 j)) i := by
    simp only [Ops.linear_apply, blk]
    exact (Finset.measurable_sum (f := fun j (p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ)) =>
      p.2 (mat k, i, j) * φ k (p.1 j)) _ fun j _ => ((measurable_pi_apply _).comp measurable_snd).mul
        ((hφ k).comp ((measurable_pi_apply j).comp measurable_fst))).mul_const _
  have hfst : Measurable fun p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ) => p.1 i :=
    (measurable_pi_apply i).comp measurable_fst
  exact (Continuous.finSnoc (A := fun _ => ℝ) continuous_fst continuous_snd).measurable.comp
    (hfst.prodMk hlin)

omit hφ in
lemma measurable_splitRecon {k : ℕ} (G E : Fin n → Fin k → ℝ) :
    Measurable fun q : (Fin n → ℝ) × (Idx M n → ℝ) => splitRecon mat σ φ G E q.1 q.2 := by
  rw [measurable_pi_iff]
  intro c
  obtain ⟨w, i, j⟩ := c
  simp only [splitRecon]
  refine (measurable_const.add ?_).add (Finset.measurable_sum (f := fun l (q : (Fin n → ℝ) × (Idx M n → ℝ)) =>
    q.2 (w, i, l) * piPerp mat σ φ G w l j) _ fun l _ =>
    ((measurable_pi_apply _).comp measurable_snd).mul measurable_const)
  by_cases hw : w = mat k
  · simp only [hw, ite_true]
    exact ((measurable_pi_apply i).comp measurable_fst).mul measurable_const
  · simp only [hw, ite_false]
    exact measurable_const

end Measurability

section Law

variable {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {n : ℕ}

lemma prod_map_left {α α' β : Type*} [MeasurableSpace α] [MeasurableSpace α'] [MeasurableSpace β]
    (μ : Measure α) (ν : Measure β) [SFinite μ] [SFinite ν] {f : α → α'} (hf : Measurable f) :
    (μ.map f).prod ν = (μ.prod ν).map (Prod.map f id) := by
  rw [← Measure.map_prod_map μ ν hf measurable_id, Measure.map_id]

lemma restMap_zero {M n : ℕ} (w0 : Fin M) (W : Idx M n → ℝ) : restMap w0 (0 : Fin n → ℝ) W = W := by
  funext c
  obtain ⟨w, i, j⟩ := c
  simp only [restMap, LinearMap.coe_mk, AddHom.coe_mk, projPerp, Pi.zero_apply, mul_zero, sub_zero]
  split_ifs with h
  · subst h
    simp [mul_ite]
  · rfl

/-- The fibre step: given the past E, the next instruction on the reconstructed matrices has the law of the
    resampled instruction with a fresh column. Rank-one conditioning when the residual is nonzero;
    otherwise the fresh column is not used. -/
theorem fibre (k : ℕ) (E : Fin n → Fin k → ℝ) :
    (matsLaw M n).map (fun W => stepT mat σ φ n k (resG mat σ φ n k E, recon mat σ φ k E W))
      = ((stdPi n).prod (matsLaw M n)).map (fun q => (resG mat σ φ n (k + 1) (snocCol (E, q.1)),
          recon mat σ φ (k + 1) (snocCol (E, q.1)) q.2)) := by
  set G := resG mat σ φ n k E with hGdef
  set L := cholRec mat (empGram σ φ G) with hLdef
  set v := qd mat σ φ G k with hvdef
  set H : (Fin n → ℝ) × (Idx M n → ℝ) → (Fin n → Fin (k + 1) → ℝ) × (Idx M n → ℝ) := fun q =>
    (fun i => Fin.snoc (α := fun _ => ℝ) (G i) ((∑ s : Fin k, L k s * E i s) + L k k * q.1 i),
      splitRecon mat σ φ G E q.1 q.2) with hHdef
  have hH : Measurable H := by
    refine Measurable.prodMk ?_ (measurable_splitRecon mat σ G E)
    rw [measurable_pi_iff]
    intro i
    exact (Continuous.finSnoc (A := fun _ => ℝ) continuous_const
      (continuous_const.add (continuous_const.mul ((continuous_apply i).comp continuous_fst)))).measurable
  have hrow : Measurable (rowMap (M := M) (mat k) v) := (LinearMap.continuous_of_finiteDimensional _).measurable
  have hrest : Measurable (restMap (M := M) (mat k) v) :=
    (LinearMap.continuous_of_finiteDimensional _).measurable
  have hLHS : (fun W => stepT mat σ φ n k (G, recon mat σ φ k E W))
      = H ∘ fun W => (rowMap (mat k) v W, restMap (mat k) v W) := by
    funext W
    simp only [stepT, Function.comp_apply, hHdef]
    refine Prod.ext ?_ ?_
    · funext i
      simp only
      rw [linear_recon]
    · exact reconWith_eq_split mat σ φ G E W
  have hRHS : (fun q : (Fin n → ℝ) × (Idx M n → ℝ) => (resG mat σ φ n (k + 1) (snocCol (E, q.1)),
      recon mat σ φ (k + 1) (snocCol (E, q.1)) q.2)) = H ∘ Prod.map id (restMap (mat k) v) := by
    funext q
    simp only [Function.comp_apply, Prod.map, hHdef]
    rw [resG_snocCol, recon_snocCol]
    rfl
  rw [hLHS, hRHS, ← Measure.map_map hH (hrow.prodMk hrest), ← Measure.map_map hH (measurable_id.prodMap hrest)]
  have hch := gs_chol mat (xin σ φ G) k
  rw [← empGram_eq_ip] at hch
  by_cases h0 : gsNrm mat (xin σ φ G) k = 0
  · -- degenerate: the residual of the input is zero, q_k = 0 and L k k = 0
    have hv0 : v = 0 := by
      rw [hvdef, qd, gsDir_of_nrm_zero mat _ h0, smul_zero]
    have hL0 : L k k = 0 := by rw [hLdef, ← hch.2, h0]
    have hHa : ∀ a b, H (a, b) = H (0, b) := by
      intro a b
      simp only [hHdef, hL0, zero_mul]
      refine Prod.ext rfl ?_
      funext c
      simp [splitRecon, ← hvdef, hv0]
    have e1 : (fun W => (rowMap (mat k) v W, restMap (mat k) v W)) = fun W => (rowMap (mat k) v W, W) := by
      funext W
      rw [hv0, restMap_zero]
    have e2 : Prod.map (id : (Fin n → ℝ) → (Fin n → ℝ)) (restMap (M := M) (mat k) v) = id := by
      funext q
      rw [hv0]
      exact Prod.ext rfl (restMap_zero _ _)
    have hrid : Measurable fun W : Idx M n → ℝ => (rowMap (mat k) v W, W) := hrow.prodMk measurable_id
    rw [e1, e2, Measure.map_id, Measure.map_map hH hrid]
    have e3 : H ∘ (fun W => (rowMap (mat k) v W, W)) = (fun W => H (0, W)) := by
      funext W
      exact hHa _ _
    have e4 : H = (fun W => H (0, W)) ∘ Prod.snd := by
      funext q
      exact hHa q.1 q.2
    have hH0 : Measurable fun W => H (0, W) := hH.comp (measurable_const.prodMk measurable_id)
    rw [e3]
    conv_rhs => rw [e4, ← Measure.map_map hH0 measurable_snd, Measure.map_snd_prod, measure_univ, one_smul]
  · -- nondegenerate: q_k is a unit vector; rank-one conditioning
    have hv : ∑ j, v j ^ 2 = 1 := by
      have h1 := sum_smul_mul_smul (gsDir mat (xin σ φ G) k) (gsDir mat (xin σ φ G) k)
      rw [ip_dir_self, if_neg h0] at h1
      rw [← h1]
      exact sum_congr rfl fun j _ => by rw [hvdef, qd, sq]
    rw [rank_one (mat k) v hv, ← Measure.map_prod_map (stdPi n) (matsLaw M n) measurable_id hrest,
      Measure.map_id]

set_option maxHeartbeats 400000 in
/-- **Exact resampling (joint form).** For every width n and every number of instructions k, the joint law of
    (G-vars, matrices) of the executed program equals that of (resampled G-vars, reconstructed matrices). -/
theorem resample_joint (hφ : ∀ k, Measurable (φ k)) : ∀ k,
    (matsLaw M n).map (fun W => (gvarsR mat σ φ n k W, W))
      = ((Limits.weightLaw n k).prod (matsLaw M n)).map
          (fun p => (resG mat σ φ n k p.1, recon mat σ φ k p.1 p.2))
  | 0 => by
      have hrec : ∀ (E : Fin n → Fin 0 → ℝ) (W : Idx M n → ℝ), recon mat σ φ 0 E W = W := by
        intro E W
        funext c
        obtain ⟨w, i, j⟩ := c
        simp [recon, reconWith, piPerp, mul_ite]
      have h1 : (fun p : (Fin n → Fin 0 → ℝ) × (Idx M n → ℝ) =>
          (resG mat σ φ n 0 p.1, recon mat σ φ 0 p.1 p.2)) = (fun W => (gvarsR mat σ φ n 0 W, W)) ∘ Prod.snd := by
        funext p
        simp only [Function.comp_apply, hrec]
        refine Prod.ext ?_ rfl
        funext i j
        exact j.elim0
      have hg : Measurable fun W : Idx M n → ℝ => (gvarsR mat σ φ n 0 W, W) :=
        (measurable_gvarsR mat σ hφ 0).prodMk measurable_id
      rw [h1, ← Measure.map_map hg measurable_snd, Measure.map_snd_prod, measure_univ, one_smul]
  | k + 1 => by
      have ih := resample_joint hφ k
      have hT := measurable_stepT mat σ hφ (M := M) (n := n) k
      have e1 : (fun W => (gvarsR mat σ φ n (k + 1) W, W))
          = stepT mat σ φ n k ∘ (fun W => (gvarsR mat σ φ n k W, W)) := rfl
      have hres := measurable_resG mat σ hφ (n := n)
      have hrec := measurable_recon mat σ hφ (M := M) (n := n)
      have hg : Measurable fun W : Idx M n → ℝ => (gvarsR mat σ φ n k W, W) :=
        (measurable_gvarsR mat σ hφ k).prodMk measurable_id
      have hp : Measurable fun p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ) =>
          (resG mat σ φ n k p.1, recon mat σ φ k p.1 p.2) := ((hres k).comp measurable_fst).prodMk (hrec k)
      have hp1 : Measurable fun p : (Fin n → Fin (k + 1) → ℝ) × (Idx M n → ℝ) =>
          (resG mat σ φ n (k + 1) p.1, recon mat σ φ (k + 1) p.1 p.2) :=
        ((hres (k + 1)).comp measurable_fst).prodMk (hrec (k + 1))
      rw [e1, ← Measure.map_map hT hg, ih, Measure.map_map hT hp]
      -- the right-hand side at k + 1: split off the last column and reassociate
      have hS : Measurable fun p : (Fin n → Fin k → ℝ) × ((Fin n → ℝ) × (Idx M n → ℝ)) =>
          (snocCol (p.1, p.2.1), p.2.2) :=
        ((measurable_snocCol n k).comp (measurable_fst.prodMk (measurable_fst.comp measurable_snd))).prodMk
          (measurable_snd.comp measurable_snd)
      have hF' := hp1.comp hS
      have hR : ((Limits.weightLaw n (k + 1)).prod (matsLaw M n)).map
            (fun p => (resG mat σ φ n (k + 1) p.1, recon mat σ φ (k + 1) p.1 p.2))
          = ((Limits.weightLaw n k).prod ((stdPi n).prod (matsLaw M n))).map
            ((fun p : (Fin n → Fin (k + 1) → ℝ) × (Idx M n → ℝ) =>
              (resG mat σ φ n (k + 1) p.1, recon mat σ φ (k + 1) p.1 p.2)) ∘
              (fun p : (Fin n → Fin k → ℝ) × ((Fin n → ℝ) × (Idx M n → ℝ)) => (snocCol (p.1, p.2.1), p.2.2))) := by
        rw [weightLaw_eq_snocCol, prod_map_left _ _ (measurable_snocCol n k),
          Measure.map_map hp1 ((measurable_snocCol n k).prodMap measurable_id),
          ← Measure.prodAssoc_prod, Measure.map_map hF' MeasurableEquiv.prodAssoc.measurable]
        congr 1
      rw [hR]
      exact map_prod_congr _ _ _ (hT.comp hp) hF' (fun E => fibre mat σ k E)

/-- **Exact resampling.** The law of the G-vars of the executed program (matrices reused) equals the law of
    the resampled program driven by an iid N(0, 1) array. -/
theorem resample_law (hφ : ∀ k, Measurable (φ k)) (k : ℕ) :
    (matsLaw M n).map (gvarsR mat σ φ n k) = (Limits.weightLaw n k).map (resG mat σ φ n k) := by
  have h := congrArg (Measure.map Prod.fst) (resample_joint mat σ hφ (n := n) k)
  have hg : Measurable fun W : Idx M n → ℝ => (gvarsR mat σ φ n k W, W) :=
    (measurable_gvarsR mat σ hφ k).prodMk measurable_id
  have hp : Measurable fun p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ) =>
      (resG mat σ φ n k p.1, recon mat σ φ k p.1 p.2) :=
    ((measurable_resG mat σ hφ k).comp measurable_fst).prodMk (measurable_recon mat σ hφ k)
  rw [Measure.map_map measurable_fst hg, Measure.map_map measurable_fst hp] at h
  have e : (Prod.fst ∘ fun p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ) =>
      (resG mat σ φ n k p.1, recon mat σ φ k p.1 p.2)) = resG mat σ φ n k ∘ Prod.fst := rfl
  rw [e, ← Measure.map_map (measurable_resG mat σ hφ k) measurable_fst, Measure.map_fst_prod, measure_univ,
    one_smul] at h
  exact h

end Law

end TensorEngine.Programs
