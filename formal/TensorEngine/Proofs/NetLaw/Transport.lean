/- Measure transport from program arrays to the iid network law `netLawD` (U (n × d), W (n × n), v (n), all entries
   iid N(0, 1)): an observable of the network weights that converges in probability when the weights are read from
   distinct Gaussian blocks of the program's array (`blockNetworkD`) converges in probability under `netLawD`, since
   the read-off pushes the array law forward to `netLawD` exactly (`matsLaw_map_blockNetworkD`: normalised row sums
   of disjoint coordinate sets, `Blocks.map_sel_sum_var`) and a pushforward transports such limits
   (`tendsto_of_map_eq`, for any source law P of the array). `netLawMu μ` is the same network law with hidden matrix
   iid μ; a source whose standard read-off has this law (`ReadsNet`) transports to it. -/
import TensorEngine.Proofs.Blocks.Iid
import TensorEngine.Proofs.NetLaw.Lemmas
import TensorEngine.Proofs.Programs.InProb.Prob

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.GenX

/-- The iid network law with input dimension d: U (n × d), W (n × n) and v (n) independent, all entries
    iid N(0, 1). -/
def netLawD (d n : ℕ) : Measure ((Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) :=
  (Limits.weightLaw n d).prod ((Limits.weightLaw n n).prod (stdPi n))

instance (d n : ℕ) : IsProbabilityMeasure (netLawD d n) := by
  unfold netLawD
  infer_instance

/-- The network law with hidden matrix W iid μ, and U (n × d) and v iid N(0, 1). -/
def netLawMu (μ : Measure ℝ) (d n : ℕ) :
    Measure ((Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) :=
  (Limits.weightLaw n d).prod ((Measure.pi fun _ : Fin n => Measure.pi fun _ : Fin n => μ).prod (stdPi n))

instance (μ : Measure ℝ) [IsProbabilityMeasure μ] (d n : ℕ) : IsProbabilityMeasure (netLawMu μ d n) := by
  unfold netLawMu
  infer_instance

/-- A Gaussian hidden matrix gives `netLawD`. -/
theorem netLawMu_gaussian (d n : ℕ) : netLawMu (gaussianReal 0 1) d n = netLawD d n := rfl

/-- The network read from distinct blocks: U's column j from block `wU j`, W = block w₀, v from block wv. -/
def blockNetworkD {M n d : ℕ} (Ws : Idx M n → ℝ) (w₀ wv : Fin M) (wU : Fin d → Fin M) :
    (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) :=
  (fun i j => gaussianColumn Ws (wU j) i, blk Ws w₀, gaussianColumn Ws wv)

/-- Two probability measures on a subsingleton space agree (the width-0 case of the read-off laws). -/
lemma probMeasure_eq_of_subsingleton {α : Type*} [MeasurableSpace α] [Subsingleton α] (μ ν : Measure α)
    [IsProbabilityMeasure μ] [IsProbabilityMeasure ν] : μ = ν := by
  ext s -
  rcases s.eq_empty_or_nonempty with rfl | hs
  · simp
  · rw [Subsingleton.eq_univ_of_nonempty hs, measure_univ, measure_univ]

/-- **Transport of convergence in probability**: along a measurable read-off R of the program's array that pushes
    the array law P forward to μ, a limit of a measurable observable of R holds under μ. -/
theorem tendsto_of_map_eq {M : ℕ} {α : ℕ → Type*} [∀ n, MeasurableSpace (α n)]
    {P : (n : ℕ) → Measure (Idx M n → ℝ)} {μ : ∀ n, Measure (α n)} {R : ∀ n, (Idx M n → ℝ) → α n}
    (hR : ∀ n, Measurable (R n)) (hmap : ∀ n, (P n).map (R n) = μ n) (F : ∀ n, α n → ℝ)
    (hF : ∀ n, Measurable (F n)) {L : ℝ}
    (h : ∀ ε : ℝ, 0 < ε → Tendsto (fun n => P n {Ws | ε ≤ |F n (R n Ws) - L|}) atTop (𝓝 0)) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => μ n {θ | ε ≤ |F n θ - L|}) atTop (𝓝 0) := by
  intro ε hε
  refine (h ε hε).congr' (Eventually.of_forall fun n => ?_)
  dsimp only
  rw [← hmap n, Measure.map_apply (hR n) (measurableSet_le measurable_const (((hF n).sub_const _).abs))]
  rfl

/-- Row i of block b of the array. -/
def rowSel {M n : ℕ} (b : Fin M) (i : Fin n) : Finset (Idx M n) :=
  univ.map ⟨fun l => (b, i, l), fun _ _ h => (Prod.mk.inj (Prod.mk.inj h).2).2⟩

lemma mem_rowSel {M n : ℕ} {b : Fin M} {i : Fin n} {x : Idx M n} : x ∈ rowSel b i ↔ x.1 = b ∧ x.2.1 = i := by
  obtain ⟨x1, x2, x3⟩ := x
  simp only [rowSel, Finset.mem_map, Finset.mem_univ, true_and]
  constructor
  · rintro ⟨_, h⟩
    cases h
    exact ⟨rfl, rfl⟩
  · rintro ⟨h1, h2⟩
    subst h1 h2
    exact ⟨x3, rfl⟩

lemma card_rowSel {M n : ℕ} (b : Fin M) (i : Fin n) : (rowSel b i).card = n := by
  simp [rowSel]

/-- **Reading the network off the array.** A read-off that reshapes (`shape`) the normalised sums of the array over
    disjoint coordinate sets `sel k` pushes the array law forward to the law ν of the network, when `shape` pushes
    the iid law of the entries to ν (at width 0 the network space is a point). -/
theorem map_matsLaw_sel {κ α : Type*} [Fintype κ] [DecidableEq κ] [MeasurableSpace α] {M n : ℕ}
    (sel : κ → Finset (Idx M n)) (hcard : 0 < n → ∀ k, 0 < (sel k).card)
    (hdisj : ∀ k k', k ≠ k' → Disjoint (sel k) (sel k')) {shape : (κ → ℝ) → α} (hshape : Measurable shape)
    {ν : Measure α} [IsProbabilityMeasure ν] (hν : (stdG κ).map shape = ν) (h0 : n = 0 → Subsingleton α)
    {R : (Idx M n → ℝ) → α} (hR : ∀ Ws, R Ws = shape fun k => (∑ a ∈ sel k, Ws a) / Real.sqrt (sel k).card) :
    (matsLaw M n).map R = ν := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · have := h0 rfl
    exact probMeasure_eq_of_subsingleton _ _
  have e : R = shape ∘ fun (x : Idx M n → ℝ) k => (∑ a ∈ sel k, x a) / Real.sqrt (sel k).card := funext hR
  have hm : Measurable fun (x : Idx M n → ℝ) k => (∑ a ∈ sel k, x a) / Real.sqrt (sel k).card :=
    measurable_pi_iff.2 fun k => (Finset.measurable_sum _ fun a _ => measurable_pi_apply a).div_const _
  rw [e, ← Measure.map_map hshape hm, ← stdG_idx, Blocks.map_sel_sum_var sel (hcard hn) hdisj, hν]

section Law

variable {M n d : ℕ} (w₀ wv : Fin M) (wU : Fin d → Fin M)

lemma measurable_blockNetworkD : Measurable fun Ws : Idx M n → ℝ => blockNetworkD Ws w₀ wv wU :=
  (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun _ => (measurable_pi_apply i).comp
    (measurable_gaussianColumn _)).prodMk ((measurable_blk w₀).prodMk (measurable_gaussianColumn wv))

/-- The coordinates of the array that each network entry sums. -/
def selD : (Fin n × Fin d) ⊕ ((Fin n × Fin n) ⊕ Fin n) → Finset (Idx M n)
  | .inl (i, j) => rowSel (wU j) i
  | .inr (.inl (i, j)) => {(w₀, i, j)}
  | .inr (.inr i) => rowSel wv i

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
  rcases k with ⟨i, j⟩ | ⟨i, j⟩ | i <;> simp [selD, card_rowSel, hn]

lemma selD_disjoint (hU : Function.Injective wU) (h0 : ∀ j, wU j ≠ w₀) (hv : ∀ j, wU j ≠ wv) (h0v : w₀ ≠ wv)
    (k k' : (Fin n × Fin d) ⊕ ((Fin n × Fin n) ⊕ Fin n)) (hk : k ≠ k') :
    Disjoint (selD (n := n) w₀ wv wU k) (selD w₀ wv wU k') := by
  rw [Finset.disjoint_left]
  rintro ⟨a1, a2, a3⟩ h h'
  rcases k with ⟨i, j⟩ | ⟨i, j⟩ | i <;> rcases k' with ⟨i', j'⟩ | ⟨i', j'⟩ | i' <;>
    simp only [selD, mem_rowSel, Finset.mem_singleton, Prod.mk.injEq] at h h'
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
  refine map_matsLaw_sel (selD w₀ wv wU) (fun hn => selD_card hn) (selD_disjoint hU h0 hv h0v)
    (by unfold shapeD; fun_prop) stdG_map_shapeD (fun h => by subst h; infer_instance) fun Ws => ?_
  refine Prod.ext (funext fun i => funext fun j => ?_) (Prod.ext (funext fun i => funext fun j => ?_)
    (funext fun i => ?_)) <;>
    simp [blockNetworkD, shapeD, selD, rowSel, gaussianColumn, blk, div_eq_mul_inv] <;> exact Or.inl rfl

/-- The standard read-off: W = block 0, U's column j = block j + 1, v = block d + 1. -/
noncomputable def stdNetworkD (hM : d + 1 < M) (Ws : Idx M n → ℝ) :
    (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) :=
  blockNetworkD Ws ⟨0, by omega⟩ ⟨d + 1, hM⟩ fun j => ⟨j + 1, by omega⟩

/-- **Transfer to the iid network law**: convergence in probability of a measurable observable of the network read
    from the standard blocks holds under `netLawD`. -/
theorem netLawD_tendsto_std (hM : d + 1 < M)
    (F : ∀ n, (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) → ℝ) (hF : ∀ n, Measurable (F n)) {L : ℝ}
    (h : ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw M n {Ws | ε ≤ |F n (stdNetworkD hM Ws) - L|}) atTop (𝓝 0)) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawD d n {θ | ε ≤ |F n θ - L|}) atTop (𝓝 0) :=
  tendsto_of_map_eq (fun _ => measurable_blockNetworkD _ _ _)
    (fun _ => matsLaw_map_blockNetworkD (fun j j' h => Fin.ext (by simpa using h)) (fun j h => by simp [Fin.ext_iff] at h)
      (fun j h => by simp [Fin.ext_iff] at h; omega) (by simp [Fin.ext_iff])) F hF h

end Law

/-- Block k < 4 of an array with more than three blocks. -/
def blkI {M : ℕ} (hM : 3 < M) (k : ℕ) (hk : k < 4 := by omega) : Fin M := ⟨k, by omega⟩

/-- The array law P reads the network off its first four blocks (U's columns = block 1 and block 3 columns, W = block 0,
    v = block 2 column) with the hidden-matrix law μ. -/
def ReadsNet {M : ℕ} (hM : 3 < M) (P : (n : ℕ) → Measure (Idx M n → ℝ)) (μ : Measure ℝ) : Prop :=
  ∀ n, (P n).map (fun Ws => blockNetworkD Ws (blkI hM 0) (blkI hM 2) ![blkI hM 1, blkI hM 3]) = netLawMu μ 2 n

/-- The four blocks of `ReadsNet` are distinct: U's columns are injective and differ from W's and v's blocks. -/
theorem blkI_distinct {M : ℕ} (hM : 3 < M) : Function.Injective ![blkI hM 1, blkI hM 3] ∧
    (∀ j, ![blkI hM 1, blkI hM 3] j ≠ blkI hM 0) ∧ (∀ j, ![blkI hM 1, blkI hM 3] j ≠ blkI hM 2) ∧
    blkI hM 0 ≠ blkI hM 2 :=
  ⟨fun a b h => by fin_cases a <;> fin_cases b <;> simp [blkI, Fin.ext_iff] at h ⊢,
    fun j => by fin_cases j <;> simp [blkI, Fin.ext_iff], fun j => by fin_cases j <;> simp [blkI, Fin.ext_iff],
    by simp [blkI, Fin.ext_iff]⟩

/-- The Gaussian array reads the Gaussian network. -/
theorem matsLaw_readsNet {M : ℕ} (hM : 3 < M) : ReadsNet hM (fun n => matsLaw M n) (gaussianReal 0 1) := fun n =>
  (matsLaw_map_blockNetworkD (blkI_distinct hM).1 (blkI_distinct hM).2.1 (blkI_distinct hM).2.2.1
    (blkI_distinct hM).2.2.2).trans (netLawMu_gaussian 2 n).symm

/-- **Transfer for programs whose network ignores U's second column** (input x0 = (1, 0)): a limit under P of an
    observable of the network read as U = [block 1 column, 0], W = block 0, v = block 2 column holds under
    `netLawMu μ 2`, when the observable does not read U's second column and P reads the network law μ. -/
theorem netLaw_tendsto_unused {M : ℕ} (hM : 3 < M) {P : (n : ℕ) → Measure (Idx M n → ℝ)} {μ : Measure ℝ}
    (hP : ReadsNet hM P μ)
    (G : ∀ n, (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) → ℝ) (hG : ∀ n, Measurable (G n))
    (hinv : ∀ n θ z, G n (replaceSecond θ.1 z, θ.2) = G n θ) {L : ℝ}
    (h : InProb.ToConst (M := M) (fun n Ws => G n ((fun i => ![gaussianColumn Ws (blkI hM 1) i, 0]),
      blk Ws (blkI hM 0), gaussianColumn Ws (blkI hM 2))) L P) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawMu μ 2 n {θ | ε ≤ |G n θ - L|}) atTop (𝓝 0) := by
  have hB : ∀ n Ws, G n (blockNetworkD Ws (blkI hM 0) (blkI hM 2) ![blkI hM 1, blkI hM 3]) =
      G n ((fun i => ![gaussianColumn Ws (blkI hM 1) i, 0]), blk Ws (blkI hM 0), gaussianColumn Ws (blkI hM 2)) := by
    intro n Ws
    rw [← hinv n ((fun i => ![gaussianColumn Ws (blkI hM 1) i, 0]), blk Ws (blkI hM 0), gaussianColumn Ws (blkI hM 2))
      (gaussianColumn Ws (blkI hM 3))]
    refine congrArg (G n) (Prod.ext (funext fun i => funext fun j => ?_) rfl)
    fin_cases j <;> simp [blockNetworkD, replaceSecond]
  refine tendsto_of_map_eq (fun _ => measurable_blockNetworkD _ _ _) hP G hG ?_
  simpa only [hB] using fun ε hε => h ε hε

/-- **Transfer for programs whose network is read from their first two G-vars** g_0, g_1 (U = [g_0, 0], W = block 0,
    v = g_1, the G-vars being the Gaussian columns of blocks 1 and 2): a limit under P of an observable that does not
    read U's second column holds under `netLawMu μ 2`. -/
theorem netLaw_tendsto_cols {M : ℕ} (hM : 3 < M) {P : (n : ℕ) → Measure (Idx M n → ℝ)} {μ : Measure ℝ}
    (hP : ReadsNet hM P μ)
    (G : ∀ n, (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) → ℝ) (hG : ∀ n, Measurable (G n))
    (hinv : ∀ n θ z, G n (replaceSecond θ.1 z, θ.2) = G n θ) (g : ∀ n, (Idx M n → ℝ) → Fin n → ℕ → ℝ)
    (hg0 : ∀ n Ws, (fun i => g n Ws i 0) = gaussianColumn Ws (blkI hM 1))
    (hg1 : ∀ n Ws, (fun i => g n Ws i 1) = gaussianColumn Ws (blkI hM 2)) {L : ℝ}
    (h : InProb.ToConst (M := M) (fun n Ws => G n ((fun i => ![g n Ws i 0, 0]), blk Ws (blkI hM 0),
      fun i => g n Ws i 1)) L P) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawMu μ 2 n {θ | ε ≤ |G n θ - L|}) atTop (𝓝 0) := by
  refine netLaw_tendsto_unused hM hP G hG hinv ?_
  have e : ∀ n (Ws : Idx M n → ℝ), ((fun i => ![g n Ws i 0, 0]), blk Ws (blkI hM 0), fun i => g n Ws i 1) =
      ((fun i => ![gaussianColumn Ws (blkI hM 1) i, 0]), blk Ws (blkI hM 0), gaussianColumn Ws (blkI hM 2)) := by
    intro n Ws
    rw [← hg0, ← hg1]
  simpa only [e] using h

/-- `netLaw_tendsto_cols` for the average of a continuous f of D per-coordinate quantities Q. -/
theorem netLaw_tendsto_avg_cols {M D : ℕ} (hM : 3 < M) {P : (n : ℕ) → Measure (Idx M n → ℝ)} {μ : Measure ℝ}
    (hP : ReadsNet hM P μ)
    (Q : ∀ n, (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) → Fin D → Fin n → ℝ)
    (hQ : ∀ n d i, Measurable fun θ => Q n θ d i) (hinv : ∀ n θ z, Q n (replaceSecond θ.1 z, θ.2) = Q n θ)
    {f : (Fin D → ℝ) → ℝ} (hf : Continuous f) (g : ∀ n, (Idx M n → ℝ) → Fin n → ℕ → ℝ)
    (hg0 : ∀ n Ws, (fun i => g n Ws i 0) = gaussianColumn Ws (blkI hM 1))
    (hg1 : ∀ n Ws, (fun i => g n Ws i 1) = gaussianColumn Ws (blkI hM 2)) {L : ℝ}
    (h : InProb.ToConst (M := M) (fun n Ws => (∑ i, f fun d => Q n ((fun i => ![g n Ws i 0, 0]),
      blk Ws (blkI hM 0), fun i => g n Ws i 1) d i) / n) L P) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawMu μ 2 n {θ | ε ≤ |(∑ i, f fun d => Q n θ d i) / n - L|}) atTop
      (𝓝 0) :=
  netLaw_tendsto_cols hM hP (fun n θ => (∑ i, f fun d => Q n θ d i) / n)
    (fun n => (Finset.measurable_sum _ fun i _ => hf.measurable.comp (measurable_pi_iff.2 fun d => hQ n d i)).div_const _)
    (fun n θ z => by simp only [hinv]) g hg0 hg1 h

section Reindex

variable {M₁ M₂ : ℕ} {ι : Fin M₁ → Fin M₂}

/-- The M₂-array read through an injective re-indexing ι has the law of the M₁-array. -/
lemma matsLaw_map_reindex (hι : Function.Injective ι) (n : ℕ) :
    (matsLaw M₂ n).map (fun (Ws : Idx M₂ n → ℝ) (x : Idx M₁ n) => Ws (ι x.1, x.2.1, x.2.2)) = matsLaw M₁ n := by
  set j : Idx M₁ n → Idx M₂ n := fun x => (ι x.1, x.2.1, x.2.2)
  have hj : Function.Injective j := fun x y h => by
    simp only [j, Prod.mk.injEq] at h
    exact Prod.ext (hι h.1) (Prod.ext h.2.1 h.2.2)
  have hind : iIndepFun (fun (k : Idx M₂ n) (Ws : Idx M₂ n → ℝ) => Ws k) (matsLaw M₂ n) :=
    iIndepFun_pi (X := fun _ => id) (fun _ => aemeasurable_id)
  have hmeas : ∀ i : Idx M₁ n, AEMeasurable (fun Ws : Idx M₂ n → ℝ => Ws (j i)) (matsLaw M₂ n) :=
    fun i => (measurable_pi_apply _).aemeasurable
  show (matsLaw M₂ n).map (fun Ws x => Ws (j x)) = _
  rw [(iIndepFun_iff_map_fun_eq_pi_map hmeas).1 (hind.precomp hj)]
  exact congrArg Measure.pi (funext fun i => (measurePreserving_eval (fun _ : Idx M₂ n => gaussianReal 0 1) (j i)).map_eq)

/-- **Transport along a re-indexing**: a variable of the small array that reads the big one through an injective ι
    has the big one's limit in probability. -/
theorem toConst_reindex (hι : Function.Injective ι) {X₁ : InProb.RV M₁} {X₂ : InProb.RV M₂} {L : ℝ}
    (hX : ∀ n (Ws : Idx M₂ n → ℝ), X₁ n (fun x => Ws (ι x.1, x.2.1, x.2.2)) = X₂ n Ws)
    (hX₂ : ∀ n, Measurable (X₂ n)) (h : InProb.ToConst X₂ L) : InProb.ToConst X₁ L := by
  classical
  -- extend by 0 outside the image of ι
  let ext (n : ℕ) (Ws : Idx M₁ n → ℝ) : Idx M₂ n → ℝ :=
    fun x => if h : ∃ w, ι w = x.1 then Ws (h.choose, x.2.1, x.2.2) else 0
  have hext : ∀ n, Measurable (ext n) := fun n => measurable_pi_iff.2 fun x => by
    by_cases hx : ∃ w, ι w = x.1 <;> simp only [ext, hx, dite_true, dite_false]
    exacts [measurable_pi_apply _, measurable_const]
  have hre : ∀ n Ws, (fun x : Idx M₁ n => ext n Ws (ι x.1, x.2.1, x.2.2)) = Ws := fun n Ws => funext fun x => by
    have hx : ∃ w, ι w = ι x.1 := ⟨x.1, rfl⟩
    simp only [ext, hx, dite_true, hι hx.choose_spec]
  have hX₁ : ∀ n Ws, X₁ n Ws = X₂ n (ext n Ws) := fun n Ws => by rw [← hX, hre]
  have hm : ∀ n, Measurable (X₁ n) := fun n => by
    rw [funext (hX₁ n)]
    exact (hX₂ n).comp (hext n)
  have hR : ∀ n, Measurable fun (Ws : Idx M₂ n → ℝ) (x : Idx M₁ n) => Ws (ι x.1, x.2.1, x.2.2) :=
    fun n => measurable_pi_iff.2 fun _ => measurable_pi_apply _
  exact tendsto_of_map_eq hR (matsLaw_map_reindex hι) X₁ hm (fun ε hε => by simpa only [hX] using h ε hε)

end Reindex

end TensorEngine.Programs.GenX
