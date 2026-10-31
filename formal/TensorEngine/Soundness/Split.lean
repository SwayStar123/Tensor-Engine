/- Conditioning the init layer by layer: the product law splits around one hidden weight (`hidSplit`) and around the
   readout (`outAsm`) into independent blocks, and what the init forward and backward passes read of a block is
   isolated (`hidG`: the block enters the layers above only through W_m φ(h_m)). -/
import TensorEngine.Soundness.Blocks
import TensorEngine.Soundness.GradBasic

open MeasureTheory ProbabilityTheory Filter

noncomputable section

namespace TensorEngine.Soundness

open Programs (stdG)

variable {k d n : ℕ}

/-! ### What the passes read -/

section Generic

variable (S : Setup k d)

/-- If h_{j₀} and the hidden weights from j₀ on agree, so do the pre-activations from j₀ on. -/
lemma pre_congr_above {θ θ' : Par k d n → ℝ} {j₀ : ℕ}
    (h2 : ∀ (m : Fin (k - 1)) i l, j₀ ≤ m.val → θ (.inr (.inl (m, i, l))) = θ' (.inr (.inl (m, i, l))))
    (h0 : S.pre θ θ j₀ = S.pre θ' θ' j₀) {j : ℕ} (hj : j₀ ≤ j) : S.pre θ θ j = S.pre θ' θ' j := by
  induction j, hj using Nat.le_induction with
  | base => exact h0
  | succ j hj ih =>
    funext i
    by_cases h : j < k - 1
    · simp only [Setup.pre, h, ↓reduceDIte, Ops.linear_apply, ih, h2 ⟨j, h⟩ _ _ hj]
    · simp [Setup.pre, h]

/-- The backprop vector at layers from j₀ on reads only the pre-activations and the weights from j₀ on. -/
lemma bp_congr {θ θ' : Par k d n → ℝ} {j₀ : ℕ} (hj₀ : j₀ ≤ k - 1)
    (h2 : ∀ (m : Fin (k - 1)) i l, j₀ ≤ m.val → θ (.inr (.inl (m, i, l))) = θ' (.inr (.inl (m, i, l))))
    (hout : ∀ j, θ (.inr (.inr j)) = θ' (.inr (.inr j)))
    (hp : ∀ j, j₀ ≤ j → S.pre θ θ j = S.pre θ' θ' j) {j : ℕ} (hj : j₀ ≤ j) :
    S.bp θ j = S.bp θ' j := by
  have key : ∀ r, j₀ ≤ k - 1 - r → S.bpR θ r = S.bpR θ' r := by
    intro r
    induction r with
    | zero =>
      intro _
      funext i
      simp only [Setup.bpR, hout, hp (k - 1) (by omega)]
    | succ r ih =>
      intro hr
      funext i
      by_cases h : r + 1 < k
      · simp only [Setup.bpR, h, ↓reduceDIte]
        rw [hp (k - 2 - r) (by omega), ih (by omega)]
        simp only [h2 ⟨k - 2 - r, by omega⟩ _ _ (by
          simp only
          omega)]
      · simp [Setup.bpR, h]
  exact key _ (by omega)

/-- The init pre-activations are measurable in the draw. -/
lemma measurable_hInit (hφ : Continuous S.φ) (p : Coord k → ℝ) (j : ℕ) (i : Fin n) :
    Measurable fun z : Par k d n → ℝ => S.hInit p z j i := by
  have hθ : Measurable (S.init p : (Par k d n → ℝ) → Par k d n → ℝ) :=
    measurable_pi_iff.2 fun e => by
      simp only [Setup.init]
      fun_prop
  exact (measurable_pre S hφ j i).comp hθ

/-- The backprop vector is measurable in the weights. -/
lemma measurable_bp (hS : Hyp S) (j : ℕ) (i : Fin n) : Measurable fun θ : Par k d n → ℝ => S.bp θ j i := by
  have hφ' : Continuous (deriv S.φ) := hS.smooth.continuous_deriv le_rfl
  have key : ∀ r i, Measurable fun θ : Par k d n → ℝ => S.bpR θ r i := by
    intro r
    induction r with
    | zero =>
      intro i
      exact (measurable_pi_apply _).mul (hφ'.measurable.comp (measurable_pre S hS.smooth.continuous _ i))
    | succ r ih =>
      intro i
      by_cases h : r + 1 < k
      · simp only [Setup.bpR, h, ↓reduceDIte]
        exact (hφ'.measurable.comp (measurable_pre S hS.smooth.continuous _ i)).mul
          (Finset.measurable_sum _ fun j _ => (measurable_pi_apply _).mul (ih j))
      · simp [Setup.bpR, h]
  exact key _ i

end Generic

/-! ### Splitting the law around hidden weight m -/

section Hidden

variable (m : Fin (k - 1))

private lemma layer_out_ne' (m : Fin (k - 1)) {j : Fin n} : ¬ layer (.inr (.inr j) : Par k d n) = hidL m := by
  simp only [layer, hidL, Fin.ext_iff, Fin.val_last]
  have := m.isLt
  omega

/-- The entries of hidden weight m, indexed by the matrix position. -/
private def blkEquiv (m : Fin (k - 1)) : {e : Par k d n // layer e = hidL m} ≃ Fin n × Fin n where
  toFun e := match e with
    | ⟨.inr (.inl (_, i, j)), _⟩ => (i, j)
    | ⟨.inl _, h⟩ => absurd h (by simp [layer, hidL, Fin.ext_iff])
    | ⟨.inr (.inr _), h⟩ => absurd h (layer_out_ne' m)
  invFun ij := ⟨.inr (.inl (m, ij.1, ij.2)), rfl⟩
  left_inv := by
    rintro ⟨e, he⟩
    rcases e with a | ⟨m', i, j⟩ | j
    · exact absurd he (by simp [layer, hidL, Fin.ext_iff])
    · have : m' = m := Fin.ext (by simpa [layer, hidL, Fin.ext_iff] using he)
      subst this
      rfl
    · exact absurd he (layer_out_ne' m)
  right_inv _ := rfl

/-- The entries outside hidden weight m. -/
abbrev HidRest (k d n : ℕ) (m : Fin (k - 1)) : Type := {e : Par k d n // ¬ layer e = hidL m}

/-- A draw as (the entries outside hidden weight m, the matrix of weight m). -/
def hidSplit (m : Fin (k - 1)) :
    (Par k d n → ℝ) ≃ᵐ (HidRest k d n m → ℝ) × (Fin n × Fin n → ℝ) :=
  (MeasurableEquiv.piEquivPiSubtypeProd (fun _ => ℝ) (fun e : Par k d n => layer e = hidL m)).trans
    ((MeasurableEquiv.prodCongr (MeasurableEquiv.piCongrLeft (fun _ => ℝ) (blkEquiv m))
      (MeasurableEquiv.refl _)).trans MeasurableEquiv.prodComm)

/-- The draw with the entries outside weight m `r` and weight m's matrix `b`. -/
def hidAsm (r : HidRest k d n m → ℝ) (b : Fin n × Fin n → ℝ) : Par k d n → ℝ :=
  (hidSplit m).symm (r, b)

/-- The entries outside weight m and weight m are independent standard Gaussian draws. -/
lemma mp_hidSplit (n : ℕ) : MeasurePreserving (hidSplit (d := d) (n := n) m) (law k d n)
    ((stdG (HidRest k d n m)).prod (stdG (Fin n × Fin n))) :=
  ((Measure.measurePreserving_swap (μ := stdG (Fin n × Fin n))
      (ν := stdG (HidRest k d n m))).comp
    ((measurePreserving_piCongrLeft (α := fun _ : Fin n × Fin n => ℝ) (fun _ => gaussianReal 0 1)
        (blkEquiv m)).prod (MeasurePreserving.id (stdG (HidRest k d n m))))).comp
    (measurePreserving_piEquivPiSubtypeProd (α := fun _ : Par k d n => ℝ) (fun _ => gaussianReal 0 1)
      (fun e => layer e = hidL m))

/-- `hidSplit` reads the entries off the draw. -/
lemma hidSplit_apply (z : Par k d n → ℝ) :
    hidSplit m z = (fun e => z e.1, fun ij => z (.inr (.inl (m, ij.1, ij.2)))) :=
  Prod.ext rfl rfl

/-- The entries outside weight m of `hidAsm` are `r`. -/
lemma hidAsm_ne (r : HidRest k d n m → ℝ) (b : Fin n × Fin n → ℝ) {e : Par k d n}
    (he : ¬ layer e = hidL m) : hidAsm m r b e = r ⟨e, he⟩ := by
  have := congrFun (congrArg Prod.fst ((hidSplit m).apply_symm_apply (r, b))) ⟨e, he⟩
  rw [hidSplit_apply] at this
  exact this

/-- Weight m of `hidAsm` is `b`. -/
lemma hidAsm_blk (r : HidRest k d n m → ℝ) (b : Fin n × Fin n → ℝ) (i j : Fin n) :
    hidAsm m r b (.inr (.inl (m, i, j))) = b (i, j) := by
  have := congrFun (congrArg Prod.snd ((hidSplit m).apply_symm_apply (r, b))) (i, j)
  rw [hidSplit_apply] at this
  exact this

/-- A hidden weight other than `m` is not in layer `m`. -/
lemma layer_hid_ne {m' : Fin (k - 1)} (h : m' ≠ m) (i l : Fin n) :
    ¬ layer (.inr (.inl (m', i, l)) : Par k d n) = hidL m := fun h' =>
  h (Fin.ext (by simpa [layer, hidL, Fin.ext_iff] using h'))

private lemma layer_inl_ne (a : Fin n × Fin d) : ¬ layer (.inl a : Par k d n) = hidL m := by
  simp [layer, hidL, Fin.ext_iff]

variable (S : Setup k d) (p : Coord k → ℝ)

private lemma init_hidAsm_ne (r : HidRest k d n m → ℝ) (b b' : Fin n × Fin n → ℝ)
    {e : Par k d n} (he : ¬ layer e = hidL m) : S.init p (hidAsm m r b) e = S.init p (hidAsm m r b') e := by
  simp [Setup.init, hidAsm_ne m r b he, hidAsm_ne m r b' he]

/-- h_j for j ≤ m reads the draw only outside weight m. -/
lemma hInit_hidAsm_le (r : HidRest k d n m → ℝ) (b b' : Fin n × Fin n → ℝ) {j : ℕ}
    (hj : j ≤ m) : S.hInit p (hidAsm m r b) j = S.hInit p (hidAsm m r b') j :=
  pre_congr S (fun a => init_hidAsm_ne m S p r b b' (layer_inl_ne m a))
    (fun m' i l hm' => init_hidAsm_ne m S p r b b' (layer_hid_ne m (Fin.ne_of_val_ne (by omega)) i l))

/-- The activation feeding weight m: a function of the draw outside weight m. -/
def hidIn (r : HidRest k d n m → ℝ) : Fin n → ℝ :=
  fun j => S.φ (S.hInit p (hidAsm m r 0) m j)

section

variable {S}

lemma measurable_hidAsm_left (b : Fin n × Fin n → ℝ) :
    Measurable fun r : HidRest k d n m → ℝ => hidAsm m r b :=
  (hidSplit m).symm.measurable.comp (measurable_id.prodMk measurable_const)

lemma measurable_hidIn_apply (hφ : Continuous S.φ) (j : Fin n) :
    Measurable fun r : HidRest k d n m → ℝ => hidIn m S p r j :=
  hφ.measurable.comp ((measurable_hInit S hφ p m j).comp (measurable_hidAsm_left m 0))

end

/-- What weight m's matrix `b` contributes above it: g = b · φ(h_m). -/
def hidG (r : HidRest k d n m → ℝ) (b : Fin n × Fin n → ℝ) : Fin n → ℝ :=
  fun i => ∑ j, b (i, j) * hidIn m S p r j

/-- h_{m+1} is the weight's scale times g. -/
lemma hInit_hidAsm_succ (r : HidRest k d n m → ℝ) (b : Fin n × Fin n → ℝ) (i : Fin n) :
    S.hInit p (hidAsm m r b) (m + 1) i =
      S.c (hidL m, .sigma) * (n : ℝ) ^ p (hidL m, .sigma) * hidG m S p r b i := by
  simp only [Setup.hInit, Setup.pre, m.isLt, ↓reduceDIte, Ops.linear_apply, mul_one, hidG, Finset.mul_sum,
    Function.comp_apply]
  refine Finset.sum_congr rfl fun j _ => ?_
  have h := hInit_hidAsm_le m S p r b 0 (j := m) le_rfl
  have h' : S.pre (S.init p (hidAsm m r b)) (S.init p (hidAsm m r b)) m j = S.hInit p (hidAsm m r 0) m j :=
    congrFun h j
  rw [h', hidIn]
  simp [Setup.init, hidAsm_blk, layer, hidL]
  ring

/-- Given g, every init pre-activation is determined. -/
lemma hInit_hidAsm_congr (r : HidRest k d n m → ℝ) (b b' : Fin n × Fin n → ℝ)
    (hg : hidG m S p r b = hidG m S p r b') (j : ℕ) :
    S.hInit p (hidAsm m r b) j = S.hInit p (hidAsm m r b') j := by
  rcases le_or_gt j m with hj | hj
  · exact hInit_hidAsm_le m S p r b b' hj
  · refine pre_congr_above S (j₀ := m + 1) (fun m' i l hm' =>
      init_hidAsm_ne m S p r b b' (layer_hid_ne m (Fin.ne_of_val_ne (by omega)) i l)) ?_ hj
    funext i
    show S.hInit p (hidAsm m r b) (m + 1) i = S.hInit p (hidAsm m r b') (m + 1) i
    rw [hInit_hidAsm_succ, hInit_hidAsm_succ, hg]

/-- Given g, the backprop vector above weight m is determined. -/
lemma bp_hidAsm_congr (r : HidRest k d n m → ℝ) (b b' : Fin n × Fin n → ℝ)
    (hg : hidG m S p r b = hidG m S p r b') {j : ℕ} (hj : m < j) :
    S.bp (S.init p (hidAsm m r b)) j = S.bp (S.init p (hidAsm m r b')) j :=
  bp_congr S (j₀ := m + 1) m.isLt
    (fun m' i l hm' => init_hidAsm_ne m S p r b b' (layer_hid_ne m (Fin.ne_of_val_ne (by omega)) i l))
    (fun j => init_hidAsm_ne m S p r b b' (layer_out_ne' m))
    (fun j _ => hInit_hidAsm_congr m S p r b b' hg j) hj

/-- Given g, the output at init is determined. -/
lemma f0_hidAsm_congr (r : HidRest k d n m → ℝ) (b b' : Fin n × Fin n → ℝ)
    (hg : hidG m S p r b = hidG m S p r b') : S.f0 p (hidAsm m r b) = S.f0 p (hidAsm m r b') := by
  have h := hInit_hidAsm_congr m S p r b b' hg (k - 1)
  simp only [Setup.f0, Setup.out, Ops.linear_apply, mul_one]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [init_hidAsm_ne m S p r b b' (layer_out_ne' m)]
  exact congrArg _ (congrArg S.φ (congrFun h j))

/-- Given g, the gradient direction of weight m and every weight above it is determined. -/
lemma gradDir_hidAsm_congr (r : HidRest k d n m → ℝ) (b b' : Fin n × Fin n → ℝ)
    (hg : hidG m S p r b = hidG m S p r b') {e : Par k d n} (he : hidL m ≤ layer e) :
    S.gradDir (S.init p (hidAsm m r b)) e = S.gradDir (S.init p (hidAsm m r b')) e := by
  have h := hInit_hidAsm_congr m S p r b b' hg
  rcases e with a | ⟨m', i, j⟩ | j
  · have h0 := Fin.le_def.1 he
    simp [layer, hidL] at h0
  · have hm' : m.val ≤ m'.val := by
      have := Fin.le_def.1 he
      simp only [layer, hidL] at this
      omega
    simp only [Setup.gradDir]
    have hj := congrFun (h m'.val) j
    simp only [Setup.hInit] at hj
    rw [bp_hidAsm_congr m S p r b b' hg (j := m'.val + 1) (by omega), hj]
  · simp only [Setup.gradDir]
    exact congrArg S.φ (congrFun (h (k - 1)) j)

/-- Given g, the loss gradient of weight m and every weight above it is determined. -/
lemma grad_hidAsm_congr (hS : Hyp S) (r : HidRest k d n m → ℝ) (b b' : Fin n × Fin n → ℝ)
    (hg : hidG m S p r b = hidG m S p r b') {e : Par k d n} (he : hidL m ≤ layer e) :
    S.grad (S.init p (hidAsm m r b)) e = S.grad (S.init p (hidAsm m r b')) e := by
  have hf := f0_hidAsm_congr m S p r b b' hg
  unfold Setup.f0 at hf
  rw [S.grad_eq hS, S.grad_eq hS, gradDir_hidAsm_congr m S p r b b' hg he, hf]

/-- Given g, the RMS of the loss gradient of every weight from m on is determined. -/
lemma layerRms_grad_hidAsm_congr (hS : Hyp S) (r : HidRest k d n m → ℝ)
    (b b' : Fin n × Fin n → ℝ) (hg : hidG m S p r b = hidG m S p r b') {l : Fin (k + 1)} (hl : hidL m ≤ l) :
    layerRms (S.grad (S.init p (hidAsm m r b))) l = layerRms (S.grad (S.init p (hidAsm m r b'))) l := by
  refine congrArg (fun x => Real.sqrt (x / _)) (Finset.sum_congr rfl fun e he => ?_)
  have hel : layer e = l := (Finset.mem_filter.1 he).2
  rw [grad_hidAsm_congr m S p hS r b b' hg (e := e) (by
    rw [hel]
    exact hl)]

end Hidden

/-- The reassembly of the entries outside weight m and weight m, measure preserving: the draw is `hidAsm` of
    independent Gaussian blocks. -/
lemma mp_hidAsm (m : Fin (k - 1)) (n : ℕ) :
    MeasurePreserving (fun w : (HidRest k d n m → ℝ) × (Fin n × Fin n → ℝ) => hidAsm m w.1 w.2)
      ((stdG (HidRest k d n m)).prod (stdG (Fin n × Fin n))) (law k d n) :=
  (mp_hidSplit m n).symm (hidSplit m)

/-- A draw is `hidAsm` of its split. -/
lemma hidAsm_hidSplit (m : Fin (k - 1)) (z : Par k d n → ℝ) :
    hidAsm m (hidSplit m z).1 (hidSplit m z).2 = z :=
  (hidSplit m).symm_apply_apply z

section HidIn

variable (S : Setup k d) (m : Fin (k - 1)) (p : Coord k → ℝ)

/-- h_m of a draw is h_m of its split with the weight set to 0. -/
lemma hInit_hidSplit (z : Par k d n → ℝ) : S.hInit p z m = S.hInit p (hidAsm m (hidSplit m z).1 0) m := by
  conv_lhs => rw [← hidAsm_hidSplit m z]
  exact hInit_hidAsm_le m S p _ _ _ le_rfl

/-- The activation feeding weight m, read off a split draw. -/
lemma hidIn_split (z : Par k d n → ℝ) : hidIn m S p (hidSplit m z).1 = S.φ ∘ S.hInit p z m := by
  funext j
  simp only [hidIn, Function.comp_apply, hInit_hidSplit S m p z]

end HidIn

/-! ### Splitting off the readout -/

section Readout

variable (S : Setup k d) (p : Coord k → ℝ)

/-- The draw with the entries before the readout `r` and the readout `o`. -/
def outAsm (r : Rest k d n → ℝ) (o : Fin n → ℝ) : Par k d n → ℝ := (splitOut k d n).symm (r, o)

/-- The entries before the readout and the readout are independent standard Gaussian draws. -/
lemma mp_outAsm (n : ℕ) : MeasurePreserving (fun w : (Rest k d n → ℝ) × (Fin n → ℝ) => outAsm w.1 w.2)
    ((Measure.pi fun _ : Rest k d n => gaussianReal 0 1).prod (stdG (Fin n))) (law k d n) :=
  (mp_splitOut n).symm (splitOut k d n)

/-- `outAsm` on W_in. -/
lemma outAsm_inl (r : Rest k d n → ℝ) (o : Fin n → ℝ) (a : Fin n × Fin d) :
    outAsm r o (.inl a) = r (.inl a) := by
  have := congrFun (congrArg Prod.fst ((splitOut k d n).apply_symm_apply (r, o))) (.inl a)
  rw [splitOut_apply] at this
  exact this

/-- `outAsm` on the hidden weights. -/
lemma outAsm_hid (r : Rest k d n → ℝ) (o : Fin n → ℝ) (b : Fin (k - 1) × Fin n × Fin n) :
    outAsm r o (.inr (.inl b)) = r (.inr b) := by
  have := congrFun (congrArg Prod.fst ((splitOut k d n).apply_symm_apply (r, o))) (.inr b)
  rw [splitOut_apply] at this
  exact this

/-- `outAsm` on the readout. -/
lemma outAsm_out (r : Rest k d n → ℝ) (o : Fin n → ℝ) (j : Fin n) : outAsm r o (.inr (.inr j)) = o j := by
  have := congrFun (congrArg Prod.snd ((splitOut k d n).apply_symm_apply (r, o))) j
  rw [splitOut_apply] at this
  exact this

/-- Every init pre-activation reads only the entries before the readout. -/
lemma hInit_outAsm (r : Rest k d n → ℝ) (o o' : Fin n → ℝ) (j : ℕ) :
    S.hInit p (outAsm r o) j = S.hInit p (outAsm r o') j :=
  pre_congr S (fun a => by simp [Setup.init, outAsm_inl]) (fun m i l _ => by simp [Setup.init, outAsm_hid])

/-- The backprop entry at the last hidden layer is the readout's entry times φ'(h_{k-1}). -/
lemma bp_outAsm_last (r : Rest k d n → ℝ) (o : Fin n → ℝ) (i : Fin n) :
    S.bp (S.init p (outAsm r o)) (k - 1) i =
      S.c (Fin.last k, .sigma) * (n : ℝ) ^ p (Fin.last k, .sigma) * o i *
        deriv S.φ (S.hInit p (outAsm r 0) (k - 1) i) := by
  rw [← hInit_outAsm S p r o 0]
  simp [Setup.bp, Setup.bpR, Setup.init, outAsm_out, Setup.hInit, layer]

/-- The output at init is the readout's scale times the readout dotted into φ(h_{k-1}). -/
lemma f0_outAsm (r : Rest k d n → ℝ) (o : Fin n → ℝ) :
    S.f0 p (outAsm r o) = S.c (Fin.last k, .sigma) * (n : ℝ) ^ p (Fin.last k, .sigma) *
      ∑ j, o j * S.φ (S.hInit p (outAsm r 0) (k - 1) j) := by
  rw [Finset.mul_sum]
  simp only [Setup.f0, Setup.out, Ops.linear_apply, mul_one]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [← hInit_outAsm S p r o 0]
  simp [Setup.init, outAsm_out, Setup.hInit, layer]
  ring

end Readout


end TensorEngine.Soundness
