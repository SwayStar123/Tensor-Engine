/- The iid network law for the batch SGD program (`BatchLimit`, inputs in ℝ^d, B > 1 allowed): the output and
   trained-average limits of `batch_mlp_t_steps_executed_free` and `batch_mlp_trained_averages` hold when U (n × d),
   W (n × n), v (n) have iid N(0, 1) entries (`netLawD`), not only when they are read from the program's arrays.

   * `matsLaw_map_blockNetworkD`: the d + 1 Gaussian columns of distinct blocks (normalised row sums) and a further
     block are exactly iid N(0, 1) (`Blocks.map_sel_sum_var` on disjoint coordinate sets);
   * the program's initial G-vars are those columns (`Cfg.tRw_init`), so its initial state is `blockNetworkD`;
   * the executed run from any weights (`Cfg.netRun`) is measurable and is the program's `tState` from its arrays. -/
import TensorEngine.Proofs.BatchLimit.Dedup
import TensorEngine.Proofs.BatchLimit.Relu
import TensorEngine.Proofs.BatchLimit.Trained
import TensorEngine.Proofs.Blocks.Iid
import TensorEngine.Proofs.NetLaw.Lemmas

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.GenX

/-- The iid network law with input dimension d: U (n × d), W (n × n) and v (n) independent, all entries
    iid N(0, 1). -/
def netLawD (d n : ℕ) : Measure ((Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) :=
  (Limits.weightLaw n d).prod ((Limits.weightLaw n n).prod (stdPi n))

/-- The network read from distinct blocks: U's column j from block `wU j`, W = block w₀, v from block wv. -/
def blockNetworkD {M n d : ℕ} (Ws : Idx M n → ℝ) (w₀ wv : Fin M) (wU : Fin d → Fin M) :
    (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) :=
  (fun i j => gaussianColumn Ws (wU j) i, blk Ws w₀, gaussianColumn Ws wv)

section Law

variable {M n d : ℕ} (w₀ wv : Fin M) (wU : Fin d → Fin M)

lemma measurable_blockNetworkD : Measurable fun Ws : Idx M n → ℝ => blockNetworkD Ws w₀ wv wU :=
  (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun _ => (measurable_pi_apply i).comp
    (measurable_gaussianColumn _)).prodMk ((measurable_blk w₀).prodMk (measurable_gaussianColumn wv))

/-- The coordinates of the array that each network entry sums. -/
def selD : (Fin n × Fin d) ⊕ ((Fin n × Fin n) ⊕ Fin n) → Finset (Idx M n)
  | .inl (i, j) => univ.map ⟨fun l => (wU j, i, l), fun _ _ h => (Prod.mk.inj (Prod.mk.inj h).2).2⟩
  | .inr (.inl (i, j)) => {(w₀, i, j)}
  | .inr (.inr i) => univ.map ⟨fun l => (wv, i, l), fun _ _ h => (Prod.mk.inj (Prod.mk.inj h).2).2⟩

/-- Membership in `selD`. -/
def selP (k : (Fin n × Fin d) ⊕ ((Fin n × Fin n) ⊕ Fin n)) (a : Idx M n) : Prop :=
  match k with
  | .inl (i, j) => a.1 = wU j ∧ a.2.1 = i
  | .inr (.inl (i, j)) => a = (w₀, i, j)
  | .inr (.inr i) => a.1 = wv ∧ a.2.1 = i

lemma mem_selD (k : (Fin n × Fin d) ⊕ ((Fin n × Fin n) ⊕ Fin n)) (a : Idx M n) :
    a ∈ selD w₀ wv wU k ↔ selP w₀ wv wU k a := by
  obtain ⟨a1, a2, a3⟩ := a
  rcases k with ⟨i, j⟩ | ⟨i, j⟩ | i
  · simp only [selD, selP, Finset.mem_map, Finset.mem_univ, true_and]
    exact ⟨fun ⟨_, h⟩ => by cases h; exact ⟨rfl, rfl⟩, fun ⟨h1, h2⟩ => ⟨a3, by subst h1 h2; rfl⟩⟩
  · simp [selD, selP]
  · simp only [selD, selP, Finset.mem_map, Finset.mem_univ, true_and]
    exact ⟨fun ⟨_, h⟩ => by cases h; exact ⟨rfl, rfl⟩, fun ⟨h1, h2⟩ => ⟨a3, by subst h1 h2; rfl⟩⟩

/-- Reshape the entries into the network's weights. -/
def shapeD (y : (Fin n × Fin d) ⊕ ((Fin n × Fin n) ⊕ Fin n) → ℝ) :
    (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) :=
  (fun i j => y (.inl (i, j)), fun i j => y (.inr (.inl (i, j))), fun i => y (.inr (.inr i)))

lemma stdG_map_shapeD : (stdG ((Fin n × Fin d) ⊕ ((Fin n × Fin n) ⊕ Fin n))).map shapeD = netLawD d n := by
  have hU : MeasurePreserving (fun (x : Fin n × Fin d → ℝ) (i : Fin n) (j : Fin d) => x (i, j))
      (stdG (Fin n × Fin d)) (Limits.weightLaw n d) := ⟨by fun_prop, Blocks.stdG_nested n d⟩
  have hW : MeasurePreserving (fun (x : Fin n × Fin n → ℝ) (i : Fin n) (j : Fin n) => x (i, j))
      (stdG (Fin n × Fin n)) (Limits.weightLaw n n) := ⟨by fun_prop, Blocks.stdG_nested n n⟩
  have h2 := (measurePreserving_sumPiEquivProdPi (X := fun _ : (Fin n × Fin n) ⊕ Fin n => ℝ)
    fun _ => gaussianReal 0 1)
  have h1 := (measurePreserving_sumPiEquivProdPi
    (X := fun _ : (Fin n × Fin d) ⊕ ((Fin n × Fin n) ⊕ Fin n) => ℝ) fun _ => gaussianReal 0 1)
  have h := (hU.prod ((hW.prod (MeasurePreserving.id (stdPi n))).comp h2)).comp h1
  exact h.map_eq

variable {w₀ wv wU}

lemma selD_card (hn : 0 < n) (k : (Fin n × Fin d) ⊕ ((Fin n × Fin n) ⊕ Fin n)) : 0 < (selD w₀ wv wU k).card := by
  rcases k with ⟨i, j⟩ | ⟨i, j⟩ | i <;> simp [selD, hn]

lemma selD_disjoint (hU : Function.Injective wU) (h0 : ∀ j, wU j ≠ w₀) (hv : ∀ j, wU j ≠ wv) (h0v : w₀ ≠ wv)
    (k k' : (Fin n × Fin d) ⊕ ((Fin n × Fin n) ⊕ Fin n)) (hk : k ≠ k') :
    Disjoint (selD (n := n) w₀ wv wU k) (selD w₀ wv wU k') := by
  rw [Finset.disjoint_left]
  rintro ⟨a1, a2, a3⟩ h h'
  rw [mem_selD] at h h'
  rcases k with ⟨i, j⟩ | ⟨i, j⟩ | i <;> rcases k' with ⟨i', j'⟩ | ⟨i', j'⟩ | i' <;>
    simp only [selP, Prod.mk.injEq] at h h'
  · exact hk (by rw [← h.2, ← h'.2, hU (h.1.symm.trans h'.1)])
  · exact h0 j (h.1.symm.trans h'.1)
  · exact hv j (h.1.symm.trans h'.1)
  · exact h0 j' (h'.1.symm.trans h.1)
  · exact hk (by rw [← h.2.1, ← h.2.2, ← h'.2.1, ← h'.2.2])
  · exact h0v (h.1.symm.trans h'.1)
  · exact hv j' (h'.1.symm.trans h.1)
  · exact h0v (h'.1.symm.trans h.1)
  · exact hk (by rw [← h.2, ← h'.2])

/-- **Distinct blocks give the iid network law**: U's d columns, v (normalised row sums of their blocks) and W. -/
theorem matsLaw_map_blockNetworkD (hU : Function.Injective wU) (h0 : ∀ j, wU j ≠ w₀) (hv : ∀ j, wU j ≠ wv)
    (h0v : w₀ ≠ wv) : (matsLaw M n).map (fun Ws => blockNetworkD Ws w₀ wv wU) = netLawD d n := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · have : IsProbabilityMeasure ((matsLaw M 0).map (fun Ws => blockNetworkD Ws w₀ wv wU)) :=
      inferInstance
    have : IsProbabilityMeasure (netLawD d 0) := by unfold netLawD Limits.weightLaw; infer_instance
    ext s -
    rcases s.eq_empty_or_nonempty with rfl | hs
    · simp
    · rw [Subsingleton.eq_univ_of_nonempty hs, measure_univ, measure_univ]
  have hsum := Blocks.map_sel_sum_var (selD w₀ wv wU) (selD_card hn) (selD_disjoint hU h0 hv h0v)
  have e : (fun Ws => blockNetworkD Ws w₀ wv wU) =
      shapeD ∘ fun (x : Idx M n → ℝ) k => (∑ a ∈ selD w₀ wv wU k, x a) / Real.sqrt (selD w₀ wv wU k).card := by
    funext Ws
    refine Prod.ext (funext fun i => funext fun j => ?_) (Prod.ext (funext fun i => funext fun j => ?_)
      (funext fun i => ?_)) <;>
      simp [blockNetworkD, shapeD, selD, gaussianColumn, blk, div_eq_mul_inv] <;> exact Or.inl rfl
  rw [e, ← Measure.map_map (by unfold shapeD; fun_prop) (by fun_prop), ← stdG_idx, hsum, stdG_map_shapeD]

/-- **Transfer to the iid network law**: convergence in probability of a measurable observable of the network read
    from distinct blocks holds under `netLawD`. -/
theorem netLawD_tendsto (hU : Function.Injective wU) (h0 : ∀ j, wU j ≠ w₀) (hv : ∀ j, wU j ≠ wv) (h0v : w₀ ≠ wv)
    (F : ∀ n, (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) → ℝ) (hF : ∀ n, Measurable (F n)) {L : ℝ}
    (h : ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw M n {Ws | ε ≤ |F n (blockNetworkD Ws w₀ wv wU) - L|}) atTop
      (𝓝 0)) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawD d n {θ | ε ≤ |F n θ - L|}) atTop (𝓝 0) := by
  intro ε hε
  refine (h ε hε).congr' (Eventually.of_forall fun n => ?_)
  dsimp only
  rw [← matsLaw_map_blockNetworkD hU h0 hv h0v,
    Measure.map_apply (measurable_blockNetworkD w₀ wv wU)
      (measurableSet_le measurable_const (((hF n).sub_const _).abs))]
  rfl

/-- The standard read-off: W = block 0, U's column j = block j + 1, v = block d + 1. -/
noncomputable def stdNetworkD (hM : d + 1 < M) (Ws : Idx M n → ℝ) :
    (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) :=
  blockNetworkD Ws ⟨0, by omega⟩ ⟨d + 1, hM⟩ fun j => ⟨j + 1, by omega⟩

/-- `netLawD_tendsto` for the standard read-off. -/
theorem netLawD_tendsto_std (hM : d + 1 < M)
    (F : ∀ n, (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) → ℝ) (hF : ∀ n, Measurable (F n)) {L : ℝ}
    (h : ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw M n {Ws | ε ≤ |F n (stdNetworkD hM Ws) - L|}) atTop (𝓝 0)) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawD d n {θ | ε ≤ |F n θ - L|}) atTop (𝓝 0) :=
  netLawD_tendsto (fun j j' h => Fin.ext (by simpa using h)) (fun j h => by simp [Fin.ext_iff] at h)
    (fun j h => by simp [Fin.ext_iff] at h; omega) (by simp [Fin.ext_iff]) F hF h

end Law

end TensorEngine.Programs.GenX

namespace TensorEngine.BatchLimit.Cfg

open TensorEngine.Programs

variable (c : Cfg)

/-- T batch SGD steps from any weights (`stepU/W/V`). -/
def netRun {n : ℕ} :
    ((Fin n → Fin c.d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) → ℕ →
      (Fin n → Fin c.d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)
  | θ, 0 => θ
  | θ, t + 1 => (c.stepU (netRun θ t).2.1 (netRun θ t).1 (netRun θ t).2.2,
      c.stepW (netRun θ t).2.1 (netRun θ t).1 (netRun θ t).2.2,
      c.stepV (netRun θ t).2.1 (netRun θ t).1 (netRun θ t).2.2)

lemma tState_eq_netRun {n : ℕ} (Ws : Idx (c.K + 1) n → ℝ) (t : ℕ) :
    c.tState Ws t = c.netRun (c.tState Ws 0) t := by
  induction t with
  | zero => rfl
  | succ t ih => simp only [tState, netRun, ih]

lemma measurable_netRun (ha : Measurable c.act) (hd : Measurable c.dact) (hl : ∀ b, Measurable (c.dl b)) {n : ℕ}
    (t : ℕ) : Measurable fun θ : (Fin n → Fin c.d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => c.netRun θ t := by
  induction t with
  | zero => exact measurable_id
  | succ t ih =>
    simp only [netRun]
    unfold stepU stepW stepV
    simp only [netGradU, netGradW, netGradV, netDx1, netDelta2, netOut, netH2, netH1,
      Ops.linear, Ops.linearT, Ops.dot, Ops.sumFin_eq_sum]
    fun_prop

lemma o_lt_K : c.d + 1 < c.K + 1 := by unfold K o; omega

/-- The program's initial state is the network read from blocks 0 (W), 1, ..., d (U's columns), d + 1 (v). -/
lemma tState_zero {n : ℕ} (Ws : Idx (c.K + 1) n → ℝ) :
    c.tState Ws 0 = GenX.stdNetworkD c.o_lt_K Ws := by
  simp only [tState, GenX.stdNetworkD, GenX.blockNetworkD]
  refine Prod.ext (funext fun i => funext fun j => ?_) (Prod.ext rfl (funext fun i => ?_))
  · simp [c.tRw_init Ws j.isLt.le, GenX.gaussianColumn, blk]
  · simp [c.tRw_init Ws le_rfl, GenX.gaussianColumn, blk]

/-- A convergence in probability of an observable of the run from the program's arrays holds for the run from iid
    N(0, 1) weights. -/
theorem netRun_netLawD {t : ℕ}
    (F : ∀ n, (Fin n → Fin c.d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) → ℝ)
    (hF : ∀ n, Measurable fun θ => F n (c.netRun θ t)) {L : ℝ}
    (h : ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |F n (c.tState Ws t) - L|}) atTop (𝓝 0)) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => GenX.netLawD c.d n {θ | ε ≤ |F n (c.netRun θ t) - L|}) atTop (𝓝 0) :=
  GenX.netLawD_tendsto_std c.o_lt_K (fun n θ => F n (c.netRun θ t)) hF
    (by simpa only [← c.tState_zero, ← c.tState_eq_netRun] using h)

section Limits

variable {c} (ha : GenX.Lip c.act) (hd : GenX.Lip c.dact) {B : ℝ} (hB : ∀ x, |c.dact x| ≤ B)
  (hl : ∀ b, GenX.Lip (c.dl b)) {t : ℕ} (ht : t ≤ c.T) {b : ℕ} (hb : b < c.P)
include ha hd hB hl ht hb

/-- **iid network law: the executed outputs of T batch SGD steps converge in probability** to the limit moments, on
    every batch and evaluation input, from iid N(0, 1) weights (`netLawD`). -/
theorem out_limit_netLawD : ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n => GenX.netLawD c.d n {θ | ε ≤ |netOut c.act (c.netRun θ t).2.1 (c.netRun θ t).1 (c.netRun θ t).2.2
      (c.inp b) - c.momLim (c.outIdx (t * c.P + b))|}) atTop (𝓝 0) := by
  refine c.netRun_netLawD (fun n θ => netOut c.act θ.2.1 θ.1 θ.2.2 (c.inp b)) (fun n => ?_)
    (c.exec_out_limit_free ha hd hB hl ht hb)
  have hr := c.measurable_netRun ha.continuous.measurable hd.continuous.measurable
    (fun b => (hl b).continuous.measurable) (n := n) t
  have hact := ha.continuous.measurable
  simp only [netOut, netH2, netH1, Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
  fun_prop

/-- **iid network law: Lipschitz averages of the trained first layer, second layer and readout weights converge in
    probability** (`trained_avg_limit_free` from iid N(0, 1) weights). -/
theorem avg_limit_netLawD {φ : ℝ → ℝ} (hφ : GenX.Lip φ) :
    (∀ ε : ℝ, 0 < ε → Tendsto (fun n => GenX.netLawD c.d n {θ | ε ≤ |(∑ i, φ (netH1 (c.netRun θ t).1 (c.inp b) i)) / n
      - ∫ ξ, φ (c.h1F (eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(stdPi c.K)|}) atTop (𝓝 0)) ∧
    (∀ ε : ℝ, 0 < ε → Tendsto (fun n => GenX.netLawD c.d n {θ | ε ≤ |(∑ i, φ (netH2 c.act (c.netRun θ t).2.1
        (c.netRun θ t).1 (c.inp b) i)) / n
      - ∫ ξ, φ (c.h2F (eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(stdPi c.K)|}) atTop (𝓝 0)) ∧
    (∀ ε : ℝ, 0 < ε → Tendsto (fun n => GenX.netLawD c.d n {θ | ε ≤ |(∑ i, φ ((c.netRun θ t).2.2 i)) / n
      - ∫ ξ, φ (c.vF (eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(stdPi c.K)|}) atTop (𝓝 0)) := by
  obtain ⟨h1, h2, h3⟩ := c.trained_avg_limit_free ha hd hB hl ht hb hφ
  have hr := fun n => c.measurable_netRun ha.continuous.measurable hd.continuous.measurable
    (fun b => (hl b).continuous.measurable) (n := n) t
  have hact := ha.continuous.measurable
  have hp := hφ.continuous.measurable
  refine ⟨c.netRun_netLawD (fun n θ => (∑ i, φ (netH1 θ.1 (c.inp b) i)) / n) (fun n => ?_) h1,
    c.netRun_netLawD (fun n θ => (∑ i, φ (netH2 c.act θ.2.1 θ.1 (c.inp b) i)) / n) (fun n => ?_) h2,
    c.netRun_netLawD (fun n θ => (∑ i, φ (θ.2.2 i)) / n) (fun n => ?_) h3⟩ <;>
    have := hr n <;> (try simp only [netH2, netH1, Ops.linear, Ops.dot, Ops.sumFin_eq_sum]) <;> fun_prop

end Limits

open GenX.NonSmooth (KinksOK heav measurable_heav) in
/-- **iid network law for relu batch SGD** (`batch_relu_mlp_t_steps`, under its nondegeneracy and no-atom
    hypotheses): the executed outputs on every batch and evaluation input converge from iid N(0, 1) weights. -/
theorem relu_out_limit_netLawD {c : Cfg} (hact : c.act = Ops.relu) (hdact : c.dact = heav)
    (hl : ∀ b, GenX.Lip (c.dl b))
    (hND : GenX.NonDegenerateG c.tMat c.tTr (fun _ => 1) c.tPhi c.tPsi c.K)
    (hKO : KinksOK c.tMat c.tTr (fun _ => 1) c.tPhiE c.tPsiE c.K) {t : ℕ} (ht : t ≤ c.T) {b : ℕ} (hb : b < c.P) :
    ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n => GenX.netLawD c.d n {θ | ε ≤ |netOut c.act (c.netRun θ t).2.1 (c.netRun θ t).1 (c.netRun θ t).2.2
      (c.inp b) - c.momLim (c.outIdx (t * c.P + b))|}) atTop (𝓝 0) := by
  have ha : Measurable c.act := by rw [hact]; unfold Ops.relu; fun_prop
  refine c.netRun_netLawD (fun n θ => netOut c.act θ.2.1 θ.1 θ.2.2 (c.inp b)) (fun n => ?_)
    ((c.relu_limit_of_pivots hact hdact hl hND hKO).2.2 t ht b hb)
  have hr := c.measurable_netRun ha (by rw [hdact]; exact measurable_heav) (fun b => (hl b).continuous.measurable)
    (n := n) t
  simp only [netOut, netH2, netH1, Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
  fun_prop

end TensorEngine.BatchLimit.Cfg
