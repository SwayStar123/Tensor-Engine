/- Init-transport item 1 (moving frame) of `docs/research/normalized_stream.md` on an equivariant block model: if
   the weight law is invariant under `O(E)` and the block map, a map J (not required to be its derivative) and the
   frame rotation are `O(E)`-equivariant, the moving-frame maps are i.i.d. with a reflection-invariant law, so Doob
   over intervals holds for the transports. -/
import TensorEngine.Proofs.StreamTransport.MovingFrame
import TensorEngine.Proofs.StreamTransport.FrameLaw

open MeasureTheory ProbabilityTheory ContinuousLinearMap

namespace TensorEngine.StreamTransport

variable {E 𝒲 : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
  (act : (E →L[ℝ] E) → 𝒲 → 𝒲) (F : E → 𝒲 → E) (J : E → 𝒲 → E →L[ℝ] E) (R : E → E → E →L[ℝ] E)

/-- One block on (state, frame): `h' = F h w`, `O' = R(h, h') O`. -/
noncomputable def blockStep (p : E × (E →L[ℝ] E)) (w : 𝒲) : E × (E →L[ℝ] E) := (F p.1 w, R p.1 (F p.1 w) * p.2)

/-- The block's weights seen from the frame `O`: `O^† · w`. -/
noncomputable def reframe (p : E × (E →L[ℝ] E)) (w : 𝒲) : 𝒲 := act (star p.2) w

/-- The full-space frame map of a block with weights `w` at the reference state `hs`: `R(hs, F hs w)^† J(hs, w)`. -/
noncomputable def refMap (hs : E) (w : 𝒲) : E →L[ℝ] E := star (R hs (F hs w)) * J hs w

variable {act F J R}

lemma star_apply_apply_of_mem_unitary {U : E →L[ℝ] E} (hU : U ∈ unitary (E →L[ℝ] E)) (x : E) : star U (U x) = x := by
  have h := DFunLike.congr_fun (Unitary.star_mul_self_of_mem hU) x
  rwa [mul_def, comp_apply, one_def, id_apply] at h

lemma apply_star_apply_of_mem_unitary {U : E →L[ℝ] E} (hU : U ∈ unitary (E →L[ℝ] E)) (x : E) : U (star U x) = x := by
  have h := DFunLike.congr_fun (Unitary.mul_star_self_of_mem hU) x
  rwa [mul_def, comp_apply, one_def, id_apply] at h

section Equivariant

variable (hF : ∀ U ∈ unitary (E →L[ℝ] E), ∀ h w, F (U h) (act U w) = U (F h w))
  (hJ : ∀ U ∈ unitary (E →L[ℝ] E), ∀ h w, J (U h) (act U w) = U * J h w * star U)
  (hR : ∀ U ∈ unitary (E →L[ℝ] E), ∀ h h', R (U h) (U h') = U * R h h' * star U)
include hF hJ hR

/-- In the frame `O` (`O^† h = hs`), a block's full frame map is the reference map of its reframed weights. -/
lemma frame_conj_eq_refMap {h hs : E} {O : E →L[ℝ] E} (hO : O ∈ unitary (E →L[ℝ] E)) (hOh : star O h = hs)
    (w : 𝒲) : star (R h (F h w) * O) * J h w * O = refMap F J R hs (act (star O) w) := by
  have hO' := Unitary.star_mem hO
  have h2 := hF _ hO' h w
  have h1 := hJ _ hO' h w
  have h3 := hR _ hO' h (F h w)
  rw [hOh] at h1 h2 h3
  rw [refMap, h2, h3, h1]
  simp only [star_mul, star_star, mul_assoc]
  rw [← mul_assoc O (star O), Unitary.mul_star_self_of_mem hO, one_mul]

/-- The reference map is equivariant under the orthogonal maps fixing `hs`. -/
lemma refMap_act {hs : E} {U : E →L[ℝ] E} (hU : U ∈ unitary (E →L[ℝ] E)) (hUs : U hs = hs) (w : 𝒲) :
    refMap F J R hs (act U w) = U * refMap F J R hs w * star U := by
  have h2 := hF U hU hs w
  have h1 := hJ U hU hs w
  have h3 := hR U hU hs (F hs w)
  rw [hUs] at h1 h2 h3
  rw [refMap, refMap, h2, h3, h1]
  simp only [star_mul, star_star, mul_assoc]
  rw [← mul_assoc (star U) U, Unitary.star_mul_self_of_mem hU, one_mul]

end Equivariant

section Complement

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] [CompleteSpace V] {e : E} {ι : V →L[ℝ] E}
  (hι : adjoint ι ∘L ι = 1) (hιe : ∀ x, inner ℝ e (ι x) = 0)
include hι hιe

variable (e ι) in
/-- The orthogonal map of `E` fixing `e` that acts on `e^⊥ = ι V` as the reflection through the line of `ι v`. -/
noncomputable def fixReflection (v : V) : unitary (E →L[ℝ] E) :=
  -(Unitary.linearIsometryEquiv.symm (ℝ ∙ ι v).reflection * Unitary.linearIsometryEquiv.symm (ℝ ∙ e).reflection)

omit hι [CompleteSpace V] in
lemma fixReflection_apply_smul (v : V) (r : ℝ) : (fixReflection e ι v : E →L[ℝ] E) (r • e) = r • e := by
  have hv : inner ℝ (ι v) e = 0 := by
    rw [real_inner_comm]
    exact hιe v
  have h1 : (ℝ ∙ e).reflection e = e := Submodule.reflection_mem_subspace_eq_self (Submodule.mem_span_singleton_self e)
  have h2 : (ℝ ∙ ι v).reflection e = -e := by simp [Submodule.reflection_singleton_apply, hv]
  simp [fixReflection, Unitary.coe_neg, Submonoid.coe_mul, h1, h2]

lemma fixReflection_apply (v x : V) :
    (fixReflection e ι v : E →L[ℝ] E) (ι x) = ι ((ℝ ∙ v).reflection x) := by
  have hinner := (ι.inner_map_map_iff_adjoint_comp_self).2 hι
  have hnorm : ‖ι v‖ = ‖v‖ := by
    rw [norm_eq_sqrt_real_inner, hinner, ← norm_eq_sqrt_real_inner]
  simp [fixReflection, Unitary.coe_neg, Submonoid.coe_mul, Submodule.reflection_singleton_apply, hιe, hinner, hnorm]
  module

/-- On `ι V`, conjugation by `fixReflection e ι v` is conjugation by the reflection through `v`. -/
lemma restrict_conj_fixReflection (v : V) (X : E →L[ℝ] E) :
    adjoint ι ∘L ((fixReflection e ι v : E →L[ℝ] E) * X * star (fixReflection e ι v : E →L[ℝ] E)) ∘L ι =
      ((ℝ ∙ v).reflection : V →L[ℝ] V) ∘L (adjoint ι ∘L X ∘L ι) ∘L ((ℝ ∙ v).reflection : V →L[ℝ] V) := by
  set U := (fixReflection e ι v : E →L[ℝ] E)
  set ρ := ((ℝ ∙ v).reflection : V →L[ℝ] V)
  have hρρ : ∀ x, ρ (ρ x) = x := Submodule.reflection_reflection _
  have hUι : ∀ x, U (ι x) = ι (ρ x) := fixReflection_apply hι hιe v
  have hsU := star_apply_apply_of_mem_unitary (fixReflection e ι v).2
  have hsUι : star U ∘L ι = ι ∘L ρ := by
    ext x
    simp only [comp_apply]
    rw [← hsU (ι (ρ x)), hUι, hρρ]
  have hadj : adjoint ι ∘L U = ρ ∘L adjoint ι := by
    have h := congrArg adjoint hsUι
    rwa [adjoint_comp, adjoint_comp, ← star_eq_adjoint, star_star, LinearIsometryEquiv.adjoint_eq_symm,
      Submodule.reflection_symm] at h
  ext x
  have a1 : ∀ y, adjoint ι (U y) = ρ (adjoint ι y) := fun y => DFunLike.congr_fun hadj y
  have a2 : star U (ι x) = ι (ρ x) := DFunLike.congr_fun hsUι x
  simp only [comp_apply, mul_def, a1, a2]

end Complement

variable (F R) in
/-- The (state, frame) chain of the block model from `(h_0, O_0)`. -/
noncomputable abbrev blockState {Ω : Type*} [MeasurableSpace 𝒲] (h0 : E) (O0 : E →L[ℝ] E) (W : ℕ → Ω → 𝒲) :
    ℕ → Ω → E × (E →L[ℝ] E) :=
  chainState (h0, O0) (blockStep F R) W

/-- **Moving frame on an equivariant block model (init-transport item 1, with item 2).** Weights `W_j` i.i.d. with an
`O(E)`-invariant law; block map `F`, a map `J` (`h ⊥ x → F h w ⊥ J h w x`; not required to be `F`'s derivative) and
frame rotation `R` (orthogonal, `R h (F h w) h = F h w` on the sphere `‖h‖ = ‖r e‖`, `r ≠ 0`) all
`O(E)`-equivariant; states `h_(j+1) = F h_j W_j`, frames `O_(j+1) = R(h_j, h_(j+1)) O_j` from an orthogonal `O_0` with `O_0^† h_0 = r e`; `Q_j = O_j ι` with `ι` an
isometry of `V` onto `e^⊥`; `J(r e, W_0)` integrable. Then the frame maps `Ã_j = Q_(j+1)^† A_j Q_j`
(`A_j = J h_j W_j`) are i.i.d. with mean `λ 1`, and if `λ ≠ 0`, for every `p > 1`,
`E sup_(l<=m<=L) (|λ|^-(m-l) ‖T_(m<-l) Q_l‖)^p <= (p/(p-1))^(2p) E (|λ|^-L ‖T_(L<-0) Q_0‖)^p`. -/
theorem lintegral_sup_interval_block_transport_le {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    [CompleteSpace V] [MeasurableSpace 𝒲] [MeasurableSpace E] [MeasurableSpace (E →L[ℝ] E)] [BorelSpace (E →L[ℝ] E)]
    [SecondCountableTopology (E →L[ℝ] E)] [MeasurableSpace (V →L[ℝ] V)] [BorelSpace (V →L[ℝ] V)]
    [SecondCountableTopology (V →L[ℝ] V)] {e : E} {ι : V →L[ℝ] E} (hι : adjoint ι ∘L ι = 1)
    (hιe : ∀ x, inner ℝ e (ι x) = 0) (hιr : ∀ y, inner ℝ e y = 0 → ι (adjoint ι y) = y)
    (hF : ∀ U ∈ unitary (E →L[ℝ] E), ∀ h w, F (U h) (act U w) = U (F h w))
    (hJ : ∀ U ∈ unitary (E →L[ℝ] E), ∀ h w, J (U h) (act U w) = U * J h w * star U)
    (hR : ∀ U ∈ unitary (E →L[ℝ] E), ∀ h h', R (U h) (U h') = U * R h h' * star U)
    (hRu : ∀ h h', R h h' ∈ unitary (E →L[ℝ] E)) {r : ℝ} (hr : r ≠ 0)
    (hRF : ∀ h w, ‖h‖ = ‖r • e‖ → R h (F h w) h = F h w)
    (hJt : ∀ h w x, inner ℝ h x = 0 → inner ℝ (F h w) (J h w x) = 0)
    (hact : Measurable (Function.uncurry act)) (hFm : Measurable (Function.uncurry F))
    (hJm : Measurable (Function.uncurry J)) (hRm : Measurable (Function.uncurry R))
    {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ] {W : ℕ → Ω → 𝒲}
    (hW : ∀ j, Measurable (W j)) (hind : iIndepFun W μ) (hid : ∀ j, IdentDistrib (W j) (W 0) μ μ)
    (hinv : ∀ U ∈ unitary (E →L[ℝ] E), (μ.map (W 0)).map (act U) = μ.map (W 0))
    (hint : Integrable (fun ω => J (r • e) (W 0 ω)) μ)
    {h0 : E} {O0 : E →L[ℝ] E} (hO0 : O0 ∈ unitary (E →L[ℝ] E)) (hO0h : star O0 h0 = r • e) :
    ∃ lam : ℝ, iIndepFun (fun j ω => frameMap (fun i => J (blockState F R h0 O0 W i ω).1 (W i ω))
        (fun i => (blockState F R h0 O0 W i ω).2 ∘L ι) j) μ ∧
      (∀ j, IdentDistrib (fun ω => frameMap (fun i => J (blockState F R h0 O0 W i ω).1 (W i ω))
        (fun i => (blockState F R h0 O0 W i ω).2 ∘L ι) j) (fun ω => frameMap
          (fun i => J (blockState F R h0 O0 W i ω).1 (W i ω)) (fun i => (blockState F R h0 O0 W i ω).2 ∘L ι) 0) μ μ) ∧
      (∀ j, ∫ ω, frameMap (fun i => J (blockState F R h0 O0 W i ω).1 (W i ω))
        (fun i => (blockState F R h0 O0 W i ω).2 ∘L ι) j ∂μ = lam • 1) ∧
      (lam ≠ 0 → ∀ p : ℝ, 1 < p → ∀ L : ℕ,
        ∫⁻ ω, ⨆ l, ⨆ m, ⨆ (_ : l ≤ m ∧ m ≤ L), ENNReal.ofReal (((|lam| ^ (m - l))⁻¹ *
          ‖seg (fun i => J (blockState F R h0 O0 W i ω).1 (W i ω)) l (m - l) ∘L
            ((blockState F R h0 O0 W l ω).2 ∘L ι)‖) ^ p) ∂μ ≤
        ENNReal.ofReal ((p / (p - 1)) ^ (2 * p)) * ∫⁻ ω, ENNReal.ofReal (((|lam| ^ L)⁻¹ *
          ‖seg (fun i => J (blockState F R h0 O0 W i ω).1 (W i ω)) 0 L ∘L
            ((blockState F R h0 O0 W 0 ω).2 ∘L ι)‖) ^ p) ∂μ) := by
  set st := blockState F R h0 O0 W
  set hs := r • e
  let T : Set (E × (E →L[ℝ] E)) := {p | p.2 ∈ unitary (E →L[ℝ] E) ∧ star p.2 p.1 = hs}
  have hTstep : ∀ p ∈ T, ∀ w, blockStep F R p w ∈ T := by
    rintro ⟨h, O⟩ ⟨hO, hOh⟩ w
    have hnorm : ‖h‖ = ‖hs‖ := by
      rw [← hOh, norm_map_of_mem_unitary (Unitary.star_mem hO)]
    have hRh := hRF h w hnorm
    refine ⟨Submonoid.mul_mem _ (hRu h (F h w)) hO, ?_⟩
    show star (R h (F h w) * O) (F h w) = hs
    have hback := star_apply_apply_of_mem_unitary (hRu h (F h w)) h
    rw [hRh] at hback
    rw [star_mul, mul_def, comp_apply, hback, hOh]
  have hT : ∀ j ω, st j ω ∈ T := by
    intro j
    induction j with
    | zero => exact fun _ => ⟨hO0, hO0h⟩
    | succ j ih => exact fun ω => hTstep _ (ih ω) _
  have hτm : Measurable (Function.uncurry (blockStep F R)) := by
    have hF' : Measurable fun q : (E × (E →L[ℝ] E)) × 𝒲 => F q.1.1 q.2 :=
      hFm.comp ((measurable_fst.comp measurable_fst).prodMk measurable_snd)
    exact hF'.prodMk ((hRm.comp ((measurable_fst.comp measurable_fst).prodMk hF')).mul
      (measurable_snd.comp measurable_fst))
  have hΦm : Measurable (Function.uncurry (reframe act)) :=
    hact.comp ((continuous_star.measurable.comp (measurable_snd.comp measurable_fst)).prodMk measurable_snd)
  have hs0 : ((h0, O0) : E × (E →L[ℝ] E)) ∈ T := ⟨hO0, hO0h⟩
  have hinvT : ∀ p ∈ T, (μ.map (W 0)).map (reframe act p) = μ.map (W 0) := fun p hp =>
    hinv _ (Unitary.star_mem hp.1)
  obtain ⟨hind', hlaw'⟩ := iIndepFun_reframe (s0 := ((h0, O0) : E × (E →L[ℝ] E))) (τ := blockStep F R)
    (Φ := reframe act) hW hind hid hτm hΦm hs0 hTstep hinvT
  let W' := fun j ω => reframe act (st j ω) (W j ω)
  have hstm : ∀ j, Measurable (st j) := fun j =>
    (measurable_chainState (s0 := ((h0, O0) : E × (E →L[ℝ] E))) hτm j).mono (window_le hW 0 j) le_rfl
  have hW'm : ∀ j, Measurable (W' j) := fun j =>
    hΦm.comp (f := fun ω => (st j ω, W j ω)) ((hstm j).prodMk (hW j))
  have hιx : ∀ x, adjoint ι (ι x) = x := fun x => by simpa using DFunLike.congr_fun hι x
  let Ψ : 𝒲 → (V →L[ℝ] V) := fun w => adjoint ι ∘L refMap F J R hs w ∘L ι
  have hΨ : Measurable Ψ := by
    have hRw : Measurable fun w => R hs (F hs w) :=
      hRm.comp (measurable_const.prodMk (hFm.comp (measurable_const.prodMk measurable_id)))
    have href : Measurable (refMap F J R hs) :=
      (continuous_star.measurable.comp hRw).mul (hJm.comp (measurable_const.prodMk measurable_id))
    exact (continuous_const.clm_comp (continuous_id.clm_comp continuous_const)).measurable.comp href
  have hB : ∀ j ω, frameMap (fun i => J (st i ω).1 (W i ω)) (fun i => (st i ω).2 ∘L ι) j = Ψ (W' j ω) := by
    intro j ω
    obtain ⟨hO, hOh⟩ := hT j ω
    show _ = adjoint ι ∘L refMap F J R hs (act (star (st j ω).2) (W j ω)) ∘L ι
    rw [← frame_conj_eq_refMap hF hJ hR hO hOh]
    ext x
    simp [frameMap, st, blockState, chainState, blockStep, adjoint_comp, ← star_eq_adjoint, mul_def]
  have hΨW : ∀ j, IdentDistrib (fun ω => Ψ (W' j ω)) (fun ω => Ψ (W 0 ω)) μ μ := fun j => (hlaw' j).comp hΨ
  have hnorm1 : ∀ {U : E →L[ℝ] E}, U ∈ unitary (E →L[ℝ] E) → ‖star U‖ ≤ 1 := fun hU => by
    rw [star_eq_adjoint]
    exact norm_adjoint_le_one_of_isometry (by rw [← star_eq_adjoint, ← mul_def]; exact Unitary.star_mul_self_of_mem hU)
  have hιn : ‖ι‖ ≤ 1 := norm_le_one_of_isometry hι
  have hιa := norm_adjoint_le_one_of_isometry hι
  have hΨle : ∀ w, ‖Ψ w‖ ≤ ‖J hs w‖ := fun w => by
    have h1 := hnorm1 (hRu hs (F hs w))
    calc ‖Ψ w‖ ≤ ‖adjoint ι‖ * (‖star (R hs (F hs w))‖ * ‖J hs w‖ * ‖ι‖) :=
          (opNorm_comp_le _ _).trans (mul_le_mul_of_nonneg_left ((opNorm_comp_le _ _).trans
            (mul_le_mul_of_nonneg_right (norm_mul_le _ _) (norm_nonneg _))) (norm_nonneg _))
      _ ≤ 1 * (1 * ‖J hs w‖ * 1) := by gcongr
      _ = ‖J hs w‖ := by ring
  have hΨint : Integrable (fun ω => Ψ (W' 0 ω)) μ :=
    (hΨW 0).integrable_iff.2 (hint.mono (hΨ.comp (hW 0)).aestronglyMeasurable
      (ae_of_all _ fun ω => hΨle (W 0 ω)))
  have hQ : ∀ j ω, adjoint ((st j ω).2 ∘L ι) ∘L ((st j ω).2 ∘L ι) = 1 := fun j ω => by
    ext x
    simp [adjoint_comp, ← star_eq_adjoint, star_apply_apply_of_mem_unitary (hT j ω).1, hιx]
  have hAQ : ∀ j ω, (st (j + 1) ω).2 ∘L ι ∘L adjoint ((st (j + 1) ω).2 ∘L ι) ∘L J (st j ω).1 (W j ω) ∘L
      (st j ω).2 ∘L ι = J (st j ω).1 (W j ω) ∘L (st j ω).2 ∘L ι := fun j ω => by
    obtain ⟨hO, hOh⟩ := hT j ω
    obtain ⟨hO', hO'h⟩ := hT (j + 1) ω
    set O' := (st (j + 1) ω).2
    have hh' : (st (j + 1) ω).1 = F (st j ω).1 (W j ω) := rfl
    ext x
    have htan : inner ℝ (st j ω).1 ((st j ω).2 (ι x)) = 0 := by
      rw [← adjoint_inner_left, ← star_eq_adjoint, hOh, show hs = r • e from rfl, real_inner_smul_left, hιe,
        mul_zero]
    have hperp : inner ℝ e (star O' (J (st j ω).1 (W j ω) ((st j ω).2 (ι x)))) = 0 := by
      have h := hJt _ (W j ω) _ htan
      rw [← hh', ← apply_star_apply_of_mem_unitary hO' (st (j + 1) ω).1, hO'h, ← adjoint_inner_right,
        show hs = r • e from rfl, real_inner_smul_left, ← star_eq_adjoint] at h
      exact (mul_eq_zero.1 h).resolve_left hr
    simp only [comp_apply, adjoint_comp, ← star_eq_adjoint]
    rw [hιr _ hperp, apply_star_apply_of_mem_unitary hO']
  obtain ⟨lam, hmean, hdoob⟩ := lintegral_sup_interval_transport_le (V := V) (μ := μ)
    (A := fun i ω => J (st i ω).1 (W i ω)) (Q := fun i ω => (st i ω).2 ∘L ι) hQ hAQ
    (by simp only [hB]; exact fun j => hΨ.comp (hW'm j))
    (by simp only [hB]; exact hind'.comp (fun _ => Ψ) fun _ => hΨ)
    (by simp only [hB]; exact hΨint)
    (by simp only [hB]; exact fun j => (hΨW j).trans (hΨW 0).symm)
    (by
      intro v
      simp only [hB]
      have hU := (fixReflection e ι v).2
      have hUs : (fixReflection e ι v : E →L[ℝ] E) hs = hs := fixReflection_apply_smul hιe v r
      have hconj : ∀ w, ((ℝ ∙ v).reflection : V →L[ℝ] V) ∘L Ψ w ∘L ((ℝ ∙ v).reflection : V →L[ℝ] V) =
          Ψ (act (fixReflection e ι v) w) := fun w => by
        show _ = adjoint ι ∘L refMap F J R hs (act (fixReflection e ι v) w) ∘L ι
        rw [refMap_act hF hJ hR hU hUs, restrict_conj_fixReflection hι hιe]
      simp only [hconj]
      have hactU : Measurable (act (fixReflection e ι v)) := hact.comp (measurable_const.prodMk measurable_id)
      refine IdentDistrib.comp ⟨(hW'm 0).aemeasurable, (hactU.comp (hW'm 0)).aemeasurable, ?_⟩ hΨ
      rw [← Measure.map_map hactU (hW'm 0), (hlaw' 0).map_eq, hinv _ hU])
  have hBf : (fun j ω => frameMap (fun i => J (st i ω).1 (W i ω)) (fun i => (st i ω).2 ∘L ι) j) =
      fun j ω => Ψ (W' j ω) := funext fun j => funext fun ω => hB j ω
  refine ⟨lam, ?_, fun j => ?_, hmean, hdoob⟩
  · rw [hBf]
    exact hind'.comp (fun _ => Ψ) fun _ => hΨ
  · simp only [hB]
    exact (hΨW j).trans (hΨW 0).symm

end TensorEngine.StreamTransport
