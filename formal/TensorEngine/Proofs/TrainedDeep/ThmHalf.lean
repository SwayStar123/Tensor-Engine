/- alpha = 1/2: the engine's exponents bound the trained pre-norm stack under ONE extra hypothesis on the trained
   network, HDEPTH: the depth sums of the INIT-MAP parts dbW_l = k W0_B,l dh_l of the blocks' propagated changes db_l,P
   = dbW_l + dbG_l (`db_two`) are at most κ times the sum of their mean squares (aggregate cross terms ≤ (κ - 1) ×
   diagonal; κ = 1: orthogonal), plus the base point's forward orthogonality HORTH of each block's branch to the stream
   it is added to (true at initialisation: the sign symmetry of the block's last init matrix). The grown-map parts dbG_l
   are summed coherently (Cauchy-Schwarz, gain tB = O(1/L)), as the engine reads them. The expected change recursion a_j
   ≤ A0 + 4 k² 2 (κ gB + L tB) Gc Σ_{l<j} a_l closes with k² = O(1/L) (`agg_bound_of`). Without HDEPTH only the coherent
   bound holds, whose Gronwall factor exp(O(L)) is not uniform in depth (`prenorm_prop_alpha`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedDeep.Meas
import TensorEngine.Proofs.TrainedDeep.ThmOne

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 1000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m d3 : ℝ → ℕ} {A : Finset String} {r : String → ℝ}

/-- The normalised inner product Σ u_i w_i / n. -/
noncomputable def crossN {n : ℕ} (u w : Fin n → ℝ) : ℝ := (∑ i, u i * w i) / n

theorem ms_add_smul (n : ℕ) (k : ℝ) (x b : Fin n → ℝ) :
    ms n (fun i => x i + k * b i) = ms n x + k ^ 2 * ms n b + 2 * k * crossN x b := by
  have h1 := ms_add_eq n x (fun i => k * b i)
  have h2 := ms_smul n k b
  have h3 : ∑ i, x i * (k * b i) = k * ∑ i, x i * b i := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
  simp only [ms] at h2 ⊢
  rw [h1, h2, h3]; unfold crossN; ring

theorem abs_crossN_le {n : ℕ} (u w : Fin n → ℝ) : |crossN u w| ≤ ms n u + ms n w := by
  have h := dot_div_sq_le n u w
  have hu := ms_nonneg n u
  have hw := ms_nonneg n w
  have : crossN u w ^ 2 ≤ (ms n u + ms n w) ^ 2 := by
    unfold crossN; simp only [ms] at *; nlinarith
  exact abs_le_of_sq_le_sq' this (by positivity) |> fun h => abs_le.2 h

/-- An indicator of an a.e.-strongly measurable function bounded on the (measurable) event is integrable. -/
theorem integrable_ind {α : Type} [MeasureSpace α] [IsProbabilityMeasure (volume : Measure α)] {E : Set α}
    (hE : MeasurableSet E) {f : α → ℝ} (hf : AEStronglyMeasurable f volume) (B : ℝ) (hB : 0 ≤ B)
    (h : ∀ ω ∈ E, |f ω| ≤ B) : Integrable (E.indicator f) :=
  (integrable_const B).mono' (hf.indicator hE) (ae_of_all _ fun ω => by
    by_cases hω : ω ∈ E
    · rw [Set.indicator_of_mem hω, Real.norm_eq_abs]; exact h ω hω
    · rw [Set.indicator_of_notMem hω, norm_zero]; exact hB)

theorem aesm_ms {α : Type} [MeasureSpace α] {k : ℕ} {Y : α → Fin k → ℝ} (h : AEStronglyMeasurable Y volume) :
    AEStronglyMeasurable (fun ω => ms k (Y ω)) volume :=
  cont_ms.comp_aestronglyMeasurable h

/-! ### the init-map part and the grown part of a block's propagated change -/

namespace PNNet

variable (M : PNNet Ω d0 n m d3)

/-- The part of block l's propagated change through the INIT matrix of its second layer. -/
noncomputable def dbW (N : ℝ) (ω : Ω N) (l : ℕ) : Fin (n N) → ℝ :=
  Ops.linear ((M.Wb l).kf N) ((M.Wb l).W0' N ω) (M.dh N ω l 2)

/-- The part of block l's propagated change through the grown part of its second layer. -/
noncomputable def dbG (N : ℝ) (ω : Ω N) (l : ℕ) : Fin (n N) → ℝ :=
  Ops.linear ((M.Wb l).kf N) ((M.Wb l).G N ω) (M.dh N ω l 2)

theorem db_two (N : ℝ) (ω : Ω N) (l : ℕ) : M.db N ω l 2 = fun i => M.dbW N ω l i + M.dbG N ω l i := by
  funext i
  simp only [PNNet.db, PNNet.bdb, PNNet.chgAt, linChg, PNNet.dbW, PNNet.dbG, PNNet.dh, add_zero]

end PNNet

/-- The propagated (prop-channel) relu change of a block, as a function of its matrices, the stream and its change. -/
noncomputable def blkDhP {n m : ℕ} (kA eps : ℝ) (p : BMats n m × (Fin n → ℝ) × (Fin n → ℝ)) : Fin m → ℝ :=
  reluChg (Ops.linear kA p.1.1.1 (Ops.rmsnorm eps p.2.1))
    (linChg kA p.1.1.1 p.1.1.2.1 p.1.1.2.2 (Ops.rmsnorm eps p.2.1) (normChg eps p.2.1 (inProp p.2.2))) 2

noncomputable def blkPW {n m : ℕ} (kA kB eps : ℝ) (p : BMats n m × (Fin n → ℝ) × (Fin n → ℝ)) : Fin n → ℝ :=
  Ops.linear kB p.1.2.1 (blkDhP kA eps p)

theorem cont_blkDhP {n m : ℕ} (kA : ℝ) {eps : ℝ} (heps : 0 < eps) : Continuous (blkDhP (n := n) (m := m) kA eps) := by
  unfold blkDhP
  have hu : Continuous fun p : BMats n m × (Fin n → ℝ) × (Fin n → ℝ) => Ops.rmsnorm eps p.2.1 :=
    (cont_rmsnorm heps).comp (continuous_fst.comp continuous_snd)
  have hA0 : Continuous fun p : BMats n m × (Fin n → ℝ) × (Fin n → ℝ) => p.1.1.1 :=
    continuous_fst.comp (continuous_fst.comp continuous_fst)
  have ha := cont_linear kA hA0 hu
  exact (continuous_apply 2).comp (cont_reluChg ha (cont_linChg kA hA0
    (continuous_fst.comp (continuous_snd.comp (continuous_fst.comp continuous_fst)))
    (continuous_snd.comp (continuous_snd.comp (continuous_fst.comp continuous_fst))) hu
    (cont_normChg heps (continuous_fst.comp continuous_snd) (cont_inProp (continuous_snd.comp continuous_snd)))))

theorem cont_blkPW {n m : ℕ} (kA kB : ℝ) {eps : ℝ} (heps : 0 < eps) :
    Continuous (blkPW (n := n) (m := m) kA kB eps) := by
  unfold blkPW
  exact cont_linear kB (continuous_fst.comp (continuous_snd.comp continuous_fst)) (cont_blkDhP kA heps)

namespace PNNet

variable (M : PNNet Ω d0 n m d3)

theorem dbW_eq (N : ℝ) (ω : Ω N) (l : ℕ) :
    M.dbW N ω l = blkPW ((M.Wa l).kf N) ((M.Wb l).kf N) M.eps (M.mats l N ω, M.xs N ω l, M.ss N ω l) := rfl

theorem aesm_dbW (H : PNMeas M) (heps : 0 < M.eps) (N : ℝ) (l : ℕ) :
    AEStronglyMeasurable (fun ω => M.dbW N ω l) volume :=
  ((cont_blkPW ((M.Wa l).kf N) ((M.Wb l).kf N) heps).comp_aestronglyMeasurable (M.aesm_blk H heps N l)).congr
    (ae_of_all _ fun ω => (M.dbW_eq N ω l).symm)

theorem dbW_le (heps : 0 < M.eps) {N : ℝ} {ω : Ω N} {l : ℕ} {gA sA tA gB sB tB : ℝ}
    (hg : M.BlockGains N ω l gA sA tA gB sB tB) (hgB : 0 ≤ gB) :
    ms (n N) (M.dbW N ω l) ≤ gB * (3 * (gA + tA) * (4 / M.eps) * ms (n N) (M.ss N ω l)) := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, h, -, -, -⟩ := M.blk_at heps hg
  exact (hg.2.g0 (M.dh N ω l 2)).trans (mul_le_mul_of_nonneg_left h hgB)

theorem dbG_le (heps : 0 < M.eps) {N : ℝ} {ω : Ω N} {l : ℕ} {gA sA tA gB sB tB : ℝ}
    (hg : M.BlockGains N ω l gA sA tA gB sB tB) (htB : 0 ≤ tB) :
    ms (n N) (M.dbG N ω l) ≤ tB * (3 * (gA + tA) * (4 / M.eps) * ms (n N) (M.ss N ω l)) := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, h, -, -, -⟩ := M.blk_at heps hg
  exact (hg.2.gt (M.dh N ω l 2)).trans (mul_le_mul_of_nonneg_left h htB)

end PNNet

/-- **The depth sum of the propagated changes** (at one width): if the init-map parts' depth sum is at most κ times
    their diagonal, the propagated changes' depth sum is at most 2 (κ gB + L tB) Gc times the sum of the stream-change
    mean squares it reads, Gc = 3 (gA + tA) (4/eps): the grown parts are summed coherently (Cauchy-Schwarz). -/
theorem agg_bound_of {M : PNNet Ω d0 n m d3} {E : ∀ N, Set (Ω N)} (H : PNMeas M) (hEm : ∀ N, MeasurableSet (E N))
    (heps : 0 < M.eps) (N : ℝ) {L : ℕ} {gA sA tA gB sB tB Bs κ : ℝ}
    (hg : ∀ ω ∈ E N, ∀ l < L, M.BlockGains N ω l gA sA tA gB sB tB)
    (hgA : 0 ≤ gA) (htA : 0 ≤ tA) (hgB : 0 ≤ gB) (htB : 0 ≤ tB) (hBs0 : 0 ≤ Bs) (hκ : 0 ≤ κ)
    (hBs : ∀ ω ∈ E N, ∀ l ≤ L, ms (n N) (M.ss N ω l) ≤ Bs)
    (iss : ∀ l ≤ L, Integrable ((E N).indicator fun ω => ms (n N) (M.ss N ω l))) {j : ℕ} (hj : j ≤ L)
    (hW : ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.dbW N ω l i)) ω
      ≤ κ * ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.dbW N ω l)) ω) :
    ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i)) ω
      ≤ 2 * (κ * gB + L * tB) * (3 * (gA + tA) * (4 / M.eps)) *
        ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω l)) ω := by
  set Gc : ℝ := 3 * (gA + tA) * (4 / M.eps) with hGc
  have hGc0 : 0 ≤ Gc := by rw [hGc]; positivity
  have hL0 : (0 : ℝ) ≤ L := Nat.cast_nonneg _
  have hjL : (j : ℝ) ≤ L := by exact_mod_cast hj
  have hj0 : (0 : ℝ) ≤ j := Nat.cast_nonneg _
  have hW' : ∀ ω ∈ E N, ∀ l < L, ms (n N) (M.dbW N ω l) ≤ gB * (Gc * ms (n N) (M.ss N ω l)) := fun ω hω l hl =>
    M.dbW_le heps (hg ω hω l hl) hgB
  have hG : ∀ ω ∈ E N, ∀ l < L, ms (n N) (M.dbG N ω l) ≤ tB * (Gc * ms (n N) (M.ss N ω l)) := fun ω hω l hl =>
    M.dbG_le heps (hg ω hω l hl) htB
  -- the init-map parts' depth sum is integrable (bounded on E)
  have iSw : Integrable ((E N).indicator fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.dbW N ω l i)) := by
    have hSm : AEStronglyMeasurable (fun ω => fun i => ∑ l ∈ range j, M.dbW N ω l i) volume := by
      have := Finset.aestronglyMeasurable_sum (range j) (f := fun l ω => M.dbW N ω l)
        (fun l _ => M.aesm_dbW H heps N l)
      refine this.congr (ae_of_all _ fun ω => ?_)
      funext i
      simp [Finset.sum_apply]
    refine integrable_ind (hEm N) (aesm_ms hSm) (L * (L * (gB * (Gc * Bs)))) (by positivity) fun ω hω => ?_
    rw [abs_of_nonneg (ms_nonneg _ _)]
    have h2 : ∑ l ∈ range j, ms (n N) (M.dbW N ω l) ≤ j * (gB * (Gc * Bs)) := by
      calc _ ≤ ∑ _l ∈ range j, gB * (Gc * Bs) := Finset.sum_le_sum fun l hl => by
            have hl' : l < L := by have := Finset.mem_range.1 hl; omega
            exact (hW' ω hω l hl').trans (mul_le_mul_of_nonneg_left
              (mul_le_mul_of_nonneg_left (hBs ω hω l hl'.le) hGc0) hgB)
        _ = j * (gB * (Gc * Bs)) := by simp
    have hB : 0 ≤ gB * (Gc * Bs) := by positivity
    calc _ ≤ (j : ℝ) * ∑ l ∈ range j, ms (n N) (M.dbW N ω l) := ms_sum_range_le (n N) j (fun l => M.dbW N ω l)
      _ ≤ (j : ℝ) * (j * (gB * (Gc * Bs))) := mul_le_mul_of_nonneg_left h2 hj0
      _ ≤ L * (L * (gB * (Gc * Bs))) := by
          have : (j : ℝ) * j ≤ L * L := by nlinarith
          nlinarith
  -- the grown parts, coherently
  have hSg : ∀ ω ∈ E N, ms (n N) (fun i => ∑ l ∈ range j, M.dbG N ω l i)
      ≤ (L * (tB * Gc)) * ∑ l ∈ range j, ms (n N) (M.ss N ω l) := fun ω hω => by
    have h1 := ms_sum_range_le (n N) j (fun l => M.dbG N ω l)
    have h2 : ∑ l ∈ range j, ms (n N) (M.dbG N ω l) ≤ (tB * Gc) * ∑ l ∈ range j, ms (n N) (M.ss N ω l) := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun l hl => ?_
      have := hG ω hω l (by have := Finset.mem_range.1 hl; omega)
      linarith
    have h3 : 0 ≤ ∑ l ∈ range j, ms (n N) (M.dbG N ω l) := Finset.sum_nonneg fun _ _ => ms_nonneg _ _
    calc _ ≤ (j : ℝ) * ∑ l ∈ range j, ms (n N) (M.dbG N ω l) := h1
      _ ≤ (L : ℝ) * ∑ l ∈ range j, ms (n N) (M.dbG N ω l) := mul_le_mul_of_nonneg_right hjL h3
      _ ≤ (L : ℝ) * ((tB * Gc) * ∑ l ∈ range j, ms (n N) (M.ss N ω l)) := mul_le_mul_of_nonneg_left h2 hL0
      _ = _ := by ring
  -- the upper function
  set Fup : Ω N → ℝ := fun ω => 2 * (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.dbW N ω l i)) ω
      + 2 * (L * (tB * Gc)) * ∑ l ∈ range j, (E N).indicator (fun ω => ms (n N) (M.ss N ω l)) ω with hFup
  have iFup : Integrable Fup := by
    refine (iSw.const_mul 2).add ?_
    have := integrable_finset_sum (range j) fun l hl =>
      iss l (by have := Finset.mem_range.1 hl; omega)
    exact this.const_mul _
  have hpt : ∀ ω, (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i)) ω ≤ Fup ω := by
    intro ω
    by_cases hω : ω ∈ E N
    · simp only [Set.indicator_of_mem hω, hFup]
      have e : (fun i => ∑ l ∈ range j, M.db N ω l 2 i)
          = fun i => (∑ l ∈ range j, M.dbW N ω l i) + ∑ l ∈ range j, M.dbG N ω l i := by
        funext i
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun l _ => ?_
        exact congrFun (M.db_two N ω l) i
      rw [e]
      have h1 := ms_add2 (n N) (fun i => ∑ l ∈ range j, M.dbW N ω l i) (fun i => ∑ l ∈ range j, M.dbG N ω l i)
      have h2 := hSg ω hω
      beta_reduce at h1
      nlinarith
    · simp only [Set.indicator_of_notMem hω, hFup]
      simp
  have hmono := integral_mono_of_nonneg (ae_of_all _ fun ω => Set.indicator_nonneg (fun _ _ => ms_nonneg _ _) ω)
    iFup (ae_of_all _ hpt)
  refine hmono.trans ?_
  have hFint : ∫ ω, Fup ω
      = 2 * (∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.dbW N ω l i)) ω)
        + 2 * (L * (tB * Gc)) * ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω l)) ω := by
    simp only [hFup]
    rw [integral_add (iSw.const_mul 2) ((integrable_finset_sum (range j) fun l hl =>
      iss l (by have := Finset.mem_range.1 hl; omega)).const_mul _), integral_const_mul, integral_const_mul,
      integral_finset_sum _ fun l hl => iss l (by have := Finset.mem_range.1 hl; omega)]
  rw [hFint]
  have hsum : ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.dbW N ω l)) ω
      ≤ gB * Gc * ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω l)) ω := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun l hl => ?_
    have hl' : l < L := by have := Finset.mem_range.1 hl; omega
    rw [← integral_const_mul]
    refine integral_mono_of_nonneg (ae_of_all _ fun ω => Set.indicator_nonneg (fun _ _ => ms_nonneg _ _) ω)
      ((iss l hl'.le).const_mul _) (ae_of_all _ fun ω => ?_)
    by_cases hω : ω ∈ E N
    · simp only [Set.indicator_of_mem hω]
      have := hW' ω hω l hl'
      linarith [mul_assoc gB Gc (ms (n N) (M.ss N ω l))]
    · simp only [Set.indicator_of_notMem hω, mul_zero]
      exact le_rfl
  have hk := mul_le_mul_of_nonneg_left hsum hκ
  nlinarith [hW, hk]

/-- The alpha = 1/2 hypotheses on top of `PNBase`, without the measurability of the event: the measurability of the
    network's matrices and input, the base point's forward orthogonality HORTH, and the depth-sum hypothesis HDEPTH on
    the blocks' init-map parts (the grown-map parts are bounded coherently, `agg_bound_of`). -/
structure PNHalf0 (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N)) : Prop where
  meas : PNMeas M
  /-- Base point (initialisation): each block's branch is orthogonal on E to the stream it is added to. -/
  horth : ∀ N, ∀ l < Lb N, ∫ ω, (E N).indicator (fun ω => crossN (M.xs N ω l) (M.b N ω l)) ω = 0
  /-- Trained network: the depth sums of the init-map parts of the blocks' propagated changes, with aggregate cross
      terms at most (κ - 1) times the diagonal. -/
  hdepth : ∃ κ : ℝ, 0 ≤ κ ∧ ∀ N : ℝ, 1 ≤ N → ∀ j ≤ Lb N,
    ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.dbW N ω l i)) ω
      ≤ κ * ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.dbW N ω l)) ω

/-- The alpha = 1/2 hypotheses on top of `PNBase`. -/
structure PNHalf (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N)) : Prop extends PNHalf0 M Lb E where
  hEm : ∀ N, MeasurableSet (E N)

/-- The stream's change is bounded on E at every width (the pointwise coherent bound `ss_bound`). -/
theorem ss_bdd {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    {uS : ℝ} {gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ} (hX : ∃ Cx, ∀ N ω, ms (d0 N) (M.X0 N ω) ≤ Cx)
    (heps : 0 < M.eps) (G : Gs M Lb E uS gE sE tE gA sA tA gB sB tB gO sO tO) (N : ℝ) :
    ∃ B, 0 ≤ B ∧ ∀ ω ∈ E N, ∀ j ≤ Lb N, ms (n N) (M.ss N ω j) ≤ B := by
  obtain ⟨Cx, hCx⟩ := hX
  obtain ⟨_, _, _⟩ := G.nA N
  obtain ⟨_, _, _⟩ := G.nB N
  have nU : 0 ≤ blkU0 (gA N) (sA N) (tA N) (gB N) (sB N) (tB N) + blkU1 (gA N) (sA N) (tA N) (gB N) (sB N) (tB N) := by
    unfold blkU0 blkU1; positivity
  have nG : 0 ≤ blkG M.eps (gA N) (sA N) (tA N) (gB N) (sB N) (tB N) := by unfold blkG; positivity
  have hc : (1 : ℝ) ≤ 1 + 4 * M.kres N ^ 2 * (Lb N : ℝ) * blkG M.eps (gA N) (sA N) (tA N) (gB N) (sB N) (tB N) := by
    have : 0 ≤ 4 * M.kres N ^ 2 * (Lb N : ℝ) * blkG M.eps (gA N) (sA N) (tA N) (gB N) (sB N) (tB N) := by positivity
    linarith
  have nA : 0 ≤ 4 * |9 * (sE N * Cx)| + 4 * (M.kres N ^ 2 * ((Lb N : ℝ) ^ 2 *
      (blkU0 (gA N) (sA N) (tA N) (gB N) (sB N) (tB N) + blkU1 (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)))) := by
    positivity
  refine ⟨_, mul_nonneg nA (pow_nonneg (zero_le_one.trans hc) (Lb N)), fun ω hω j hj => ?_⟩
  have h := M.ss_bound heps (fun l hl => G.gb N ω hω l hl) (by unfold blkU0; positivity) (by unfold blkU1; positivity)
    nG hj
  have h0 := M.ss0_bound (G.ge N ω hω) (hCx N ω)
  refine h.trans (mul_le_mul ?_ (pow_le_pow_right₀ hc hj) (pow_nonneg (zero_le_one.trans hc) _) nA)
  have := le_abs_self (9 * (sE N * Cx))
  linarith

/-- **alpha = 1/2, the stream controls**, under the depth-sum hypothesis, for any optimizer supplying the gains `Gs`
    (of the base hypotheses only the bounded input, eps > 0 and L > 0 are read). -/
theorem stream_half {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    {uS : ℝ} {gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ} (hX : ∃ Cx, ∀ N ω, ms (d0 N) (M.X0 N ω) ≤ Cx)
    (heps : 0 < M.eps) (hL : ∀ N, 0 < Lb N)
    (G : Gs M Lb E uS gE sE tE gA sA tA gB sB tB gO sO tO) (huS0 : uS ≤ 0) (Hh : PNHalf M Lb E)
    (hk : UB (fun N => M.kres N ^ 2 * (Lb N : ℝ)) 0)
    (hLU : UB (fun N => (Lb N : ℝ) * (sA N + tA N + sB N + tB N)) 0) :
    ∃ S Xs : ℝ → ℝ, UB S 0 ∧ UB Xs 0 ∧ StreamCtrl M E Lb S ∧
      ∀ N : ℝ, 1 ≤ N → ∀ l ≤ Lb N, EQT E (fun N ω => M.xs N ω l) N ≤ Xs N := by
  have hss := ss_bdd hX heps G
  obtain ⟨Cx0, hCx0⟩ := hX
  set Cx := max Cx0 0
  have hCx : ∀ N ω, ms (d0 N) (M.X0 N ω) ≤ Cx := fun N ω => (hCx0 N ω).trans (le_max_left _ _)
  have hCxn : 0 ≤ Cx := le_max_right _ _
  obtain ⟨κ, hκ, hdep⟩ := Hh.hdepth
  set U0 := fun N => blkU0 (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)
  set U1 := fun N => blkU1 (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)
  set GG := fun N => blkG M.eps (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)
  have nU0 : ∀ N, 0 ≤ U0 N := fun N => by
    simp only [U0]; unfold blkU0; obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity
  have nU1 : ∀ N, 0 ≤ U1 N := fun N => by
    simp only [U1]; unfold blkU1; obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity
  have nG : ∀ N, 0 ≤ GG N := fun N => by
    simp only [GG]; unfold blkG; obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity
  set kk := fun N => M.kres N ^ 2
  have nkk : ∀ N, 0 ≤ kk N := fun N => sq_nonneg _
  set A0 := fun N => 4 * (9 * (sE N * Cx)) + 4 * (kk N * ((Lb N : ℝ) ^ 2 * (U0 N + U1 N)))
  have nA0 : ∀ N, 0 ≤ A0 N := fun N =>
    add_nonneg (mul_nonneg (by norm_num) (mul_nonneg (by norm_num) (mul_nonneg (G.nE N).2.1 hCxn)))
      (mul_nonneg (by norm_num) (mul_nonneg (nkk N) (mul_nonneg (by positivity) (add_nonneg (nU0 N) (nU1 N)))))
  set GP : ℝ → ℝ := fun N => 2 * (κ * gB N + (Lb N : ℝ) * tB N) * (3 * (gA N + tA N) * (4 / M.eps)) with hGPdef
  have nGP : ∀ N, 0 ≤ GP N := fun N => by
    simp only [GP]
    obtain ⟨_, _, _⟩ := G.nA N
    obtain ⟨_, _, _⟩ := G.nB N
    have : (0 : ℝ) < 4 / M.eps := by positivity
    positivity
  set S := fun N => A0 N * Real.exp (4 * (kk N * (Lb N : ℝ) * GP N))
  -- the expected change recursion at one width
  have key : ∀ N : ℝ, 1 ≤ N → ∀ j ≤ Lb N, Integrable ((E N).indicator fun ω => ms (n N) (M.ss N ω j)) ∧
      ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω j)) ω ≤ S N := by
    intro N hN
    have hLpos : (0 : ℝ) < Lb N := by exact_mod_cast hL N
    set L := Lb N
    have hg := fun ω (hω : ω ∈ E N) l (hl : l < L) => G.gb N ω hω l hl
    -- pointwise bounds on E
    obtain ⟨Bpt, nBpt, p1⟩ := hss N
    have p2 : ∀ ω ∈ E N, ∀ j ≤ L, ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i) ≤ L * (L * (GG N * Bpt)) := by
      intro ω hω j hj
      have h1 := ms_sum_range_le (n N) j (fun l => M.db N ω l 2)
      have h2 : ∑ l ∈ range j, ms (n N) (M.db N ω l 2) ≤ L * (GG N * Bpt) := by
        calc _ ≤ ∑ _l ∈ range j, GG N * Bpt := Finset.sum_le_sum fun l hl => by
              have hl' : l < L := by have := Finset.mem_range.1 hl; omega
              exact (M.db_bounds heps (hg ω hω l hl')).2.2.trans
                (mul_le_mul_of_nonneg_left (p1 ω hω l hl'.le) (nG N))
          _ = j * (GG N * Bpt) := by simp
          _ ≤ L * (GG N * Bpt) := mul_le_mul_of_nonneg_right (by exact_mod_cast hj) (mul_nonneg (nG N) nBpt)
      have hj' : (j : ℝ) ≤ L := by exact_mod_cast hj
      have h20 : 0 ≤ ∑ l ∈ range j, ms (n N) (M.db N ω l 2) := Finset.sum_nonneg fun _ _ => ms_nonneg _ _
      calc _ ≤ (j : ℝ) * ∑ l ∈ range j, ms (n N) (M.db N ω l 2) := h1
        _ ≤ (L : ℝ) * ∑ l ∈ range j, ms (n N) (M.db N ω l 2) := mul_le_mul_of_nonneg_right hj' h20
        _ ≤ _ := mul_le_mul_of_nonneg_left h2 hLpos.le
    have p3 : ∀ ω ∈ E N, ∀ j ≤ L, ms (n N) (M.ss N ω j)
        ≤ A0 N + 4 * kk N * ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i) := by
      intro ω hω j hj
      have hjL : (j : ℝ) ≤ L := by exact_mod_cast hj
      have hj0 : (0 : ℝ) ≤ j := Nat.cast_nonneg _
      have hjj : (j : ℝ) * j ≤ (L : ℝ) ^ 2 := by nlinarith
      have hb : ∀ l ∈ range j, l < L := fun l hl => by have := Finset.mem_range.1 hl; omega
      have hS : ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 0 i) ≤ (L : ℝ) ^ 2 * U0 N := by
        have h1 := ms_sum_range_le (n N) j (fun l => M.db N ω l 0)
        have h2 : ∑ l ∈ range j, ms (n N) (M.db N ω l 0) ≤ j * U0 N := by
          calc _ ≤ ∑ _l ∈ range j, U0 N :=
                Finset.sum_le_sum fun l hl => (M.db_bounds heps (hg ω hω l (hb l hl))).1
            _ = _ := by simp
        have := nU0 N
        calc _ ≤ (j : ℝ) * (j * U0 N) := h1.trans (mul_le_mul_of_nonneg_left h2 hj0)
          _ ≤ (L : ℝ) ^ 2 * U0 N := by nlinarith
      have hLc : ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 1 i) ≤ (L : ℝ) ^ 2 * U1 N := by
        have h1 := ms_sum_range_le (n N) j (fun l => M.db N ω l 1)
        have h2 : ∑ l ∈ range j, ms (n N) (M.db N ω l 1) ≤ j * U1 N := by
          calc _ ≤ ∑ _l ∈ range j, U1 N :=
                Finset.sum_le_sum fun l hl => (M.db_bounds heps (hg ω hω l (hb l hl))).2.1
            _ = _ := by simp
        have := nU1 N
        calc _ ≤ (j : ℝ) * (j * U1 N) := h1.trans (mul_le_mul_of_nonneg_left h2 hj0)
          _ ≤ (L : ℝ) ^ 2 * U1 N := by nlinarith
      have hsplit := M.ss_split N ω j
      have h0 := M.ss0_bound (G.ge N ω hω) (hCx N ω)
      have hk := nkk N
      have e1 := mul_le_mul_of_nonneg_left hS hk
      have e2 := mul_le_mul_of_nonneg_left hLc hk
      simp only [A0, kk] at *
      nlinarith
    -- integrability
    have iss : ∀ j ≤ L, Integrable ((E N).indicator fun ω => ms (n N) (M.ss N ω j)) := fun j hj =>
      integrable_ind (Hh.hEm N) (aesm_ms (M.aesm_ss Hh.meas heps N j)) Bpt nBpt fun ω hω => by
        rw [abs_of_nonneg (ms_nonneg _ _)]; exact p1 ω hω j hj
    have isum : ∀ j ≤ L, Integrable ((E N).indicator fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i)) :=
      fun j hj => by
        have hm : AEStronglyMeasurable (fun ω => fun i => ∑ l ∈ range j, M.db N ω l 2 i) volume := by
          have := Finset.aestronglyMeasurable_sum (range j) (f := fun l ω => M.db N ω l 2)
            (fun l _ => (continuous_apply (2 : Fin 3)).comp_aestronglyMeasurable (M.aesm_db Hh.meas heps N l))
          refine this.congr (ae_of_all _ fun ω => ?_)
          funext i; simp [Finset.sum_apply]
        exact integrable_ind (Hh.hEm N) (aesm_ms hm) ((L : ℝ) * (L * (GG N * Bpt)))
          (mul_nonneg hLpos.le (mul_nonneg hLpos.le (mul_nonneg (nG N) nBpt))) fun ω hω => by
          rw [abs_of_nonneg (ms_nonneg _ _)]; exact p2 ω hω j hj
    -- the recursion
    have hrec : ∀ j ≤ L, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω j)) ω
        ≤ A0 N + 4 * kk N * GP N * ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω l)) ω := by
      intro j hj
      have step1 : ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω j)) ω
          ≤ ∫ ω, (A0 N + 4 * kk N * (E N).indicator
              (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i)) ω) := by
        refine integral_mono_of_nonneg (ae_of_all _ fun ω => Set.indicator_nonneg (fun _ _ => ms_nonneg _ _) ω)
          ((integrable_const _).add ((isum j hj).const_mul _)) (ae_of_all _ fun ω => ?_)
        by_cases hω : ω ∈ E N
        · simp only [Set.indicator_of_mem hω]; exact p3 ω hω j hj
        · simp only [Set.indicator_of_notMem hω]
          have := nA0 N; have := nkk N; nlinarith
      rw [integral_add (integrable_const _) ((isum j hj).const_mul _), integral_const_mul, integral_const,
        probReal_univ, one_smul] at step1
      have step2 : ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i)) ω
          ≤ GP N * ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω l)) ω :=
        agg_bound_of Hh.meas Hh.hEm heps N (fun ω hω l hl => G.gb N ω hω l hl) (G.nA N).1 (G.nA N).2.2 (G.nB N).1
          (G.nB N).2.2 nBpt hκ p1 iss hj (hdep N hN j hj)
      have hk4 : 0 ≤ 4 * kk N := by have := nkk N; positivity
      calc _ ≤ A0 N + 4 * kk N * ∫ ω, (E N).indicator
              (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i)) ω := step1
        _ ≤ A0 N + 4 * kk N * (GP N * ∑ l ∈ range j,
              ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω l)) ω) := by
            nlinarith [mul_le_mul_of_nonneg_left step2 hk4]
        _ = _ := by ring
    have gw := gronwall_sum (a := fun j => ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω j)) ω)
      (by have := nkk N; have := nGP N; positivity) L hrec
    intro j hj
    refine ⟨iss j hj, ?_⟩
    calc _ ≤ A0 N * (1 + 4 * kk N * GP N) ^ j := gw j hj
      _ ≤ A0 N * Real.exp (4 * (kk N * (L : ℝ) * GP N)) := by
          refine mul_le_mul_of_nonneg_left ?_ (nA0 N)
          have e : 4 * kk N * GP N = 4 * (kk N * (L : ℝ) * GP N) / L := by field_simp
          rw [e]
          exact one_add_pow_le_exp (by have := nkk N; have := nGP N; positivity) hLpos (by exact_mod_cast hj)
  set Xs := fun N => gE N * Cx + kk N * ((Lb N : ℝ) * (gB N * gA N))
  refine ⟨S, Xs, ?_, ?_, ?_, ?_⟩
  · -- S is O(1): k² L = O(1), L (U0 + U1) = O(1), L tB = O(1), G = O(1)
    have hK : UB (fun N => 3 * gA N + 9 * (sB N + tB N) + 9 * gB N) 0 :=
      UB.add (UB.add (UB.const_mul 3 (by norm_num) G.uA.1)
        (UB.const_mul 9 (by norm_num) (UB.add (G.uB.2.1.mono huS0) (G.uB.2.2.mono huS0))))
        (UB.const_mul 9 (by norm_num) G.uB.1)
    have hLU' : UB (fun N => (Lb N : ℝ) * (U0 N + U1 N)) 0 := by
      have h := ub_prod (w := 0) hK hLU
        (fun N => by obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity)
        (fun N _ => by obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity) (by norm_num)
      refine h.of_le fun N _ => ?_
      obtain ⟨a1, a2, a3⟩ := G.nA N
      obtain ⟨b1, b2, b3⟩ := G.nB N
      have hL0 : (0 : ℝ) ≤ Lb N := Nat.cast_nonneg _
      simp only [U0, U1]; unfold blkU0 blkU1
      have : 3 * (sB N * gA N) + 9 * ((sB N + tB N) * sA N) + 9 * (gB N * sA N)
          ≤ (3 * gA N + 9 * (sB N + tB N) + 9 * gB N) * (sA N + tA N + sB N + tB N) := by
        nlinarith [mul_nonneg a1 a2, mul_nonneg a1 a3, mul_nonneg a1 b2, mul_nonneg a1 b3, mul_nonneg b2 a2,
          mul_nonneg b2 a3, mul_nonneg b2 b2, mul_nonneg b2 b3, mul_nonneg b3 a2, mul_nonneg b3 a3, mul_nonneg b3 b2,
          mul_nonneg b3 b3, mul_nonneg b1 a2, mul_nonneg b1 a3, mul_nonneg b1 b2, mul_nonneg b1 b3]
      calc (Lb N : ℝ) * (3 * (sB N * gA N) + 9 * ((sB N + tB N) * sA N) + 9 * (gB N * sA N))
          ≤ (Lb N : ℝ) * ((3 * gA N + 9 * (sB N + tB N) + 9 * gB N) * (sA N + tA N + sB N + tB N)) :=
            mul_le_mul_of_nonneg_left this hL0
        _ = _ := by ring
    have hA0 : UB A0 0 := by
      refine UB.add (UB.const_mul 4 (by norm_num) (UB.const_mul 9 (by norm_num)
        (ub_prod (w := 0) G.uE.2.1 (UB.const Cx le_rfl) (fun N => (G.nE N).2.1) (fun _ _ => hCxn) (by norm_num))))
        (UB.const_mul 4 (by norm_num) ?_)
      refine (ub_prod (w := 0) hk hLU' (fun N => by positivity)
        (fun N _ => mul_nonneg (Nat.cast_nonneg _) (add_nonneg (nU0 N) (nU1 N))) (by norm_num)).of_le fun N _ => ?_
      simp only [kk]; exact le_of_eq (by ring)
    have hc3 : UB (fun N => 3 * (gA N + tA N) * (4 / M.eps)) 0 := by
      have h := UB.const_mul (3 * (4 / M.eps)) (by positivity) (UB.add G.uA.1 (G.uA.2.2.mono huS0))
      exact h.of_le fun N _ => le_of_eq (by ring)
    have hLtB : UB (fun N => (Lb N : ℝ) * tB N) 0 := hLU.of_le fun N _ => by
      obtain ⟨a1, a2, a3⟩ := G.nA N
      obtain ⟨b1, b2, b3⟩ := G.nB N
      have h0 : (0 : ℝ) ≤ Lb N := Nat.cast_nonneg _
      nlinarith [mul_nonneg h0 a2, mul_nonneg h0 a3, mul_nonneg h0 b2]
    have hGP1 : UB (fun N => kk N * (Lb N : ℝ) * (κ * gB N)) 0 :=
      ub_prod (w := 0) hk (UB.const_mul κ hκ G.uB.1) (fun N => by positivity)
        (fun N _ => mul_nonneg hκ (G.nB N).1) (by norm_num)
    have hGP2 : UB (fun N => kk N * (Lb N : ℝ) * ((Lb N : ℝ) * tB N)) 0 :=
      ub_prod (w := 0) hk hLtB (fun N => by positivity)
        (fun N _ => mul_nonneg (Nat.cast_nonneg _) (G.nB N).2.2) (by norm_num)
    have hGPub : UB (fun N => kk N * (Lb N : ℝ) * GP N) 0 := by
      have h := ub_prod (w := 0) (UB.const_mul 2 (by norm_num) (UB.add hGP1 hGP2)) hc3
        (fun N => by
          have := (G.nB N).1; have := (G.nB N).2.2
          have h0 : (0 : ℝ) ≤ kk N * (Lb N : ℝ) := mul_nonneg (nkk N) (Nat.cast_nonneg _)
          have h1 : 0 ≤ (Lb N : ℝ) * tB N := mul_nonneg (Nat.cast_nonneg _) (G.nB N).2.2
          positivity)
        (fun N _ => by
          have := (G.nA N).1; have := (G.nA N).2.2
          have : (0 : ℝ) < 4 / M.eps := by positivity
          positivity) (by norm_num)
      refine h.of_le fun N _ => le_of_eq ?_
      simp only [GP]
      ring
    have hex : UB (fun N => Real.exp (4 * (kk N * (Lb N : ℝ) * GP N))) 0 :=
      UB.exp_of (UB.const_mul 4 (by norm_num) hGPub)
    exact ub_prod (w := 0) hA0 hex nA0 (fun N _ => (Real.exp_pos _).le) (by norm_num)
  · exact UB.add (ub_prod (w := 0) G.uE.1 (UB.const Cx le_rfl) (fun N => (G.nE N).1) (fun _ _ => hCxn) (by norm_num))
      ((ub_prod (w := 0) hk (ub_prod (w := 0) G.uB.1 G.uA.1 (fun N => (G.nB N).1) (fun N _ => (G.nA N).1)
        (by norm_num)) (fun N => by positivity) (fun N _ => mul_nonneg (G.nB N).1 (G.nA N).1) (by norm_num)).of_le
        fun N _ => le_of_eq (by simp only [kk]; ring))
  · intro N hN l hl k Y c hc hY
    obtain ⟨hint, hle⟩ := key N hN l hl
    calc ∫ ω, (E N).indicator (fun ω => ms k (Y ω)) ω
        ≤ ∫ ω, c * (E N).indicator (fun ω => ms (n N) (M.ss N ω l)) ω := by
          refine integral_mono_of_nonneg (ae_of_all _ fun ω => Set.indicator_nonneg (fun _ _ => ms_nonneg _ _) ω)
            (hint.const_mul c) (ae_of_all _ fun ω => ?_)
          by_cases hω : ω ∈ E N
          · simp only [Set.indicator_of_mem hω]; exact hY ω hω
          · simp only [Set.indicator_of_notMem hω, mul_zero]; exact le_rfl
      _ = c * ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω l)) ω := integral_const_mul _ _
      _ ≤ c * S N := mul_le_mul_of_nonneg_left hle hc
  · intro N hN
    set L := Lb N
    have hg := fun ω (hω : ω ∈ E N) l (hl : l < L) => G.gb N ω hω l hl
    have hb : ∀ ω ∈ E N, ∀ l < L, ms (n N) (M.b N ω l) ≤ gB N * gA N := fun ω hω l hl =>
      (M.blk_at heps (hg ω hω l hl)).2.2.2.1
    set Bx := 2 * (gE N * Cx) + 2 * (M.kres N ^ 2 * ((L : ℝ) ^ 2 * (gB N * gA N)))
    have nBx : 0 ≤ Bx := add_nonneg (mul_nonneg (by norm_num) (mul_nonneg (G.nE N).1 hCxn))
      (mul_nonneg (by norm_num) (mul_nonneg (sq_nonneg _) (mul_nonneg (by positivity)
        (mul_nonneg (G.nB N).1 (G.nA N).1))))
    have hx : ∀ ω ∈ E N, ∀ l ≤ L, ms (n N) (M.xs N ω l) ≤ Bx := fun ω hω l hl => by
      have h := M.xs_bound heps (hg ω hω) (G.nA N).1 (G.nB N).1 hl
      have h0 : ms (n N) (M.xs N ω 0) ≤ gE N * Cx :=
        ((G.ge N ω hω).g0 _).trans (mul_le_mul_of_nonneg_left (hCx N ω) (G.nE N).1)
      linarith
    have hgb : 0 ≤ gB N * gA N := mul_nonneg (G.nB N).1 (G.nA N).1
    have ixs : ∀ l ≤ L, Integrable ((E N).indicator fun ω => ms (n N) (M.xs N ω l)) := fun l hl =>
      integrable_ind (Hh.hEm N) (aesm_ms (M.aesm_xs Hh.meas heps N l)) Bx nBx fun ω hω => by
        rw [abs_of_nonneg (ms_nonneg _ _)]; exact hx ω hω l hl
    have ibs : ∀ l < L, Integrable ((E N).indicator fun ω => ms (n N) (M.b N ω l)) := fun l hl =>
      integrable_ind (Hh.hEm N) (aesm_ms (M.aesm_b Hh.meas heps N l)) _ hgb fun ω hω => by
        rw [abs_of_nonneg (ms_nonneg _ _)]; exact hb ω hω l hl
    have hcont : Continuous fun p : (Fin (n N) → ℝ) × (Fin (n N) → ℝ) => crossN p.1 p.2 := by
      unfold crossN; fun_prop
    have ics : ∀ l < L, Integrable ((E N).indicator fun ω => crossN (M.xs N ω l) (M.b N ω l)) := fun l hl =>
      integrable_ind (Hh.hEm N) (hcont.comp_aestronglyMeasurable
        ((M.aesm_xs Hh.meas heps N l).prodMk (M.aesm_b Hh.meas heps N l))) (Bx + gB N * gA N)
        (add_nonneg nBx hgb) fun ω hω =>
          (abs_crossN_le _ _).trans (add_le_add (hx ω hω l hl.le) (hb ω hω l hl))
    have ind : ∀ j ≤ L, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.xs N ω j)) ω
        ≤ gE N * Cx + kk N * (j * (gB N * gA N)) := by
      intro j
      induction j with
      | zero =>
        intro _
        simp only [Nat.cast_zero, zero_mul, mul_zero, add_zero]
        refine EQT_le E (fun N ω => M.xs N ω 0) N _ (mul_nonneg (G.nE N).1 hCxn) fun ω hω => ?_
        exact ((G.ge N ω hω).g0 _).trans (mul_le_mul_of_nonneg_left (hCx N ω) (G.nE N).1)
      | succ j ih =>
        intro hj
        have hjL : j < L := by omega
        have e : (E N).indicator (fun ω => ms (n N) (M.xs N ω (j + 1))) = fun ω =>
            (E N).indicator (fun ω => ms (n N) (M.xs N ω j)) ω
              + kk N * (E N).indicator (fun ω => ms (n N) (M.b N ω j)) ω
              + 2 * M.kres N * (E N).indicator (fun ω => crossN (M.xs N ω j) (M.b N ω j)) ω := by
          funext ω
          by_cases hω : ω ∈ E N
          · simp only [Set.indicator_of_mem hω, M.xs_succ N ω j, kk]; exact ms_add_smul _ _ _ _
          · simp only [Set.indicator_of_notMem hω]; ring
        have i1 : Integrable (fun ω => (E N).indicator (fun ω => ms (n N) (M.xs N ω j)) ω) := ixs j hjL.le
        have i2 : Integrable (fun ω => kk N * (E N).indicator (fun ω => ms (n N) (M.b N ω j)) ω) :=
          (ibs j hjL).const_mul _
        have i3 : Integrable (fun ω => 2 * M.kres N * (E N).indicator
            (fun ω => crossN (M.xs N ω j) (M.b N ω j)) ω) := (ics j hjL).const_mul _
        have i12 : Integrable (fun ω => (E N).indicator (fun ω => ms (n N) (M.xs N ω j)) ω
            + kk N * (E N).indicator (fun ω => ms (n N) (M.b N ω j)) ω) := i1.add i2
        have hint : ∫ ω, (E N).indicator (fun ω => ms (n N) (M.xs N ω (j + 1))) ω
            = (∫ ω, (E N).indicator (fun ω => ms (n N) (M.xs N ω j)) ω)
              + kk N * (∫ ω, (E N).indicator (fun ω => ms (n N) (M.b N ω j)) ω)
              + 2 * M.kres N * (∫ ω, (E N).indicator (fun ω => crossN (M.xs N ω j) (M.b N ω j)) ω) := by
          rw [e]
          beta_reduce
          rw [integral_add i12 i3, integral_add i1 i2, integral_const_mul, integral_const_mul]
        rw [hint, Hh.horth N j hjL]
        have h1 := ih hjL.le
        have h2 := EQT_le E (fun N ω => M.b N ω j) N _ hgb fun ω hω => hb ω hω j hjL
        have h3 := mul_le_mul_of_nonneg_left h2 (nkk N)
        simp only [EQT] at h3
        push_cast
        nlinarith
    intro l hl
    have h := ind l hl
    have hl' : (l : ℝ) ≤ L := by exact_mod_cast hl
    show EQT E (fun N ω => M.xs N ω l) N ≤ gE N * Cx + kk N * ((L : ℝ) * (gB N * gA N))
    have h4 := mul_le_mul_of_nonneg_right hl' hgb
    have h5 := mul_le_mul_of_nonneg_left h4 (nkk N)
    unfold EQT; linarith

/-- The blocks' learning-rate scale at alpha = 1/2 (`PreNorm.opsHalf`): depth^-1/2 width^-1. -/
def muHalf : Exp := [("depth", -1/2), ("width", -1)]

/-- **alpha = 1/2: the engine's exponents bound the trained pre-norm stack under the depth-sum hypothesis.** For every
    network of the shape whose base hypotheses `PNBase` hold with the engine's alpha = 1/2 scales (blocks' learning
    rate depth^-1/2 width^-1, branch multiplier depth^-1/2) and whose blocks' propagated changes satisfy the
    depth-sum hypothesis `PNHalf`, every tensor's and channel change's truncated expected mean square is at most a
    constant times N^(2 e) for the exponent e the kernel computes (`PreNorm.valsHalf`). -/
theorem prenorm_trained_half (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    (H : PNBase M Lb E A r muHalf (PreNorm.depth (-1/2))) (Hh : PNHalf M Lb E) :
    ∀ i (hi : i < PreNorm.valsHalf.length), ChangeR A r (M.q E Lb i) PreNorm.valsHalf[i] := by
  obtain ⟨gE, sE, tE, gA, sA, tA, gB, sB, tB, gO, sO, tO, G⟩ := gs_of_base hr H
  have hvm : val A r muHalf = -1/2 * val A r (PreNorm.depth 1) + -1 * val A r (PreNorm.width 1) := by
    unfold muHalf
    have := val_pair (A := A) (r := r) "depth" "width" (by decide) (-1/2) (-1)
    push_cast at this
    exact this
  have hvd : val A r (PreNorm.depth (-1/2)) = -1/2 * val A r (PreNorm.depth 1) := by
    rw [val_depth]; push_cast; ring
  have hu : 2 * val A r muHalf + 2 * val A r (PreNorm.width 1) = 2 * val A r (PreNorm.depth (-1/2)) := by
    rw [hvm, hvd]; ring
  rw [hu] at G
  have hnd : 0 ≤ val A r (PreNorm.depth 1) := val_nonneg_single hr "depth"
  have huS0 : 2 * val A r (PreNorm.depth (-1/2)) ≤ 0 := by rw [hvd]; linarith
  have hk : UB (fun N => M.kres N ^ 2 * (Lb N : ℝ)) 0 := by
    have a := ub_of_upper H.kres
    have b := ub_size H.hL
    exact (UB.mul a b (fun N _ => sq_nonneg _) (fun N _ => Nat.cast_nonneg _)).mono (by rw [hvd]; linarith)
  have hLU : UB (fun N => (Lb N : ℝ) * (sA N + tA N + sB N + tB N)) 0 := by
    have s1 : UB (fun N => sA N + tA N + sB N + tB N) (2 * val A r (PreNorm.depth (-1/2))) :=
      ((G.uA.2.1.add G.uA.2.2).add G.uB.2.1).add G.uB.2.2
    have := UB.mul (ub_size H.hL) s1 (fun N _ => Nat.cast_nonneg _) (fun N _ => by
      obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity)
    exact this.mono (by rw [hvd]; linarith)
  obtain ⟨S, Xs, hS, hX, hSc, hXc⟩ := stream_half H.hX H.heps (fun N => (H.pos N).2.2.2.2) G huS0 Hh hk hLU
  rw [valsHalf_eq]
  exact core_bounds hr H G rfl huS0 hS hX hSc hXc

end TensorEngine.Rules.TrainedDeep
