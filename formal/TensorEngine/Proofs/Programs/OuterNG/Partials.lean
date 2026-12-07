import TensorEngine.Proofs.Programs.OuterAS.Copy
import TensorEngine.Proofs.Programs.OuterNG.Setup
import TensorEngine.Proofs.Programs.Univ.Apriori.Newcoord
import TensorEngine.Proofs.Programs.Univ.Backprop.Adjoint

open MeasureTheory
open scoped ContDiff

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS Univ

abbrev ScalarFamily (M d : ℕ) (ι : ℕ → Type) :=
  (n : ℕ) → ι n → (Fin d → ℝ) → (Idx M n → ℝ) → ℝ

/-- Differentiate deterministic scalar arguments, leaving the primitive draw fixed. -/
def scalarPartial {d : ℕ} : List (Fin d) → ((Fin d → ℝ) → ℝ) → (Fin d → ℝ) → ℝ
  | [], f => f
  | a :: l, f => scalarPartial l (pdv f a)

/-- Univ.Tame with polynomial bounds in the external parameters, including their mixed partials. -/
structure ParamTame {M d : ℕ} {ι : ℕ → Type} (m : ℕ → ℝ) (F : ScalarFamily M d ι) : Prop where
  smooth : ∀ n i, ContDiff ℝ ∞ (fun z : (Fin d → ℝ) × (Idx M n → ℝ) => F n i z.1 z.2)
  moments : ∀ (l : List (Fin d)) (R q : ℕ), ∃ (C : ℝ) (D : ℕ), ∀ n i c (ν : Idx M n → Measure ℝ),
    (∀ e, InClass m (ν e)) → ∀ es : List (Idx M n), es.length ≤ R →
      MomLe (prodLaw ν) (spd es (fun W => scalarPartial l (fun u => F n i u W) c)) q
        (C * (1 + ‖c‖) ^ D)

/-- Restricting a joint derivative to a scalar direction preserves smoothness. -/
private theorem smooth_scalar_pdv {d : ℕ} {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] {g : (Fin d → ℝ) × E → ℝ} (hg : ContDiff ℝ ∞ g) (a : Fin d) :
    ContDiff ℝ ∞ (fun z : (Fin d → ℝ) × E => pdv (fun u => g (u, z.2)) a z.1) := by
  have he : (fun z : (Fin d → ℝ) × E => pdv (fun u => g (u, z.2)) a z.1) =
      fun z => fderiv ℝ g z (Pi.single a 1, 0) := by
    funext z
    have hpair := (hasFDerivAt_id (𝕜 := ℝ) z.1).prodMk
      (hasFDerivAt_const (𝕜 := ℝ) z.2 z.1)
    have hder := ((hg.differentiable (by simp) z).hasFDerivAt.comp z.1 hpair).fderiv
    exact congrArg (fun L : (Fin d → ℝ) →L[ℝ] ℝ => L (Pi.single a 1)) hder
  rw [he]
  exact (hg.fderiv_right le_rfl).clm_apply contDiff_const

/-- Taking scalar jets prepends their labels to the existing moment bound. -/
private theorem paramTame_scalarPartial {M d : ℕ} {ι : ℕ → Type} {m : ℕ → ℝ}
    {F : ScalarFamily M d ι} (h : ParamTame m F) (l : List (Fin d)) :
    ParamTame m (fun n i c W => scalarPartial l (fun u => F n i u W) c) := by
  induction l generalizing F with
  | nil => exact h
  | cons a l ih =>
    exact ih (F := fun n i c W => pdv (fun u => F n i u W) a c)
      ⟨fun n i => smooth_scalar_pdv (h.smooth n i) a, fun l' R q => h.moments (a :: l') R q⟩

/-- The chain rule treats the values and their directional derivatives as separate arguments. -/
private def chainKernel {j : ℕ} (f : (Fin j → ℝ) → ℝ) (z : Fin (j + j) → ℝ) : ℝ :=
  ∑ a, pdv f a (restr (Nat.le_add_right j j) z) * z (Fin.natAdd j a)

/-- The chain rule kernel is polynomially smooth. -/
private theorem polySmooth_chainKernel {j : ℕ} {f : (Fin j → ℝ) → ℝ} (hf : PolySmooth f) :
    PolySmooth (chainKernel f) :=
  PolySmooth.sum Finset.univ fun a _ =>
    ((hf.pdv a).comp_restr (Nat.le_add_right j j)).mul (polySmooth_coord (Fin.natAdd j a))

/-- A concatenated tuple supplies the values and derivative slots. -/
private theorem chainKernel_append {j : ℕ} (f : (Fin j → ℝ) → ℝ) (u v : Fin j → ℝ) :
    chainKernel f (Fin.append u v) = ∑ a, pdv f a u * v a := by
  have he : restr (Nat.le_add_right j j) (Fin.append u v) = u := by
    funext a
    exact Fin.append_left u v a
  simp only [chainKernel, he, Fin.append_right]

/-- Expand the chain rule in one scalar direction. -/
private theorem scalar_pdv_comp {d j : ℕ} {f : (Fin j → ℝ) → ℝ} (hf : ContDiff ℝ ∞ f)
    {u : Fin j → (Fin d → ℝ) → ℝ} (hu : ∀ b, ContDiff ℝ ∞ (u b)) (a : Fin d) :
    pdv (fun c => f (fun b => u b c)) a =
      fun c => ∑ b, pdv f b (fun k => u k c) * pdv (u b) a c := by
  funext c
  have hU : HasFDerivAt (fun c b => u b c) (ContinuousLinearMap.pi fun b => fderiv ℝ (u b) c) c :=
    hasFDerivAt_pi'.2 fun b => ((hu b).differentiable (by simp) c).hasFDerivAt
  have hder := ((hf.differentiable (by simp) (fun b => u b c)).hasFDerivAt.comp c hU).fderiv
  let v : Fin d → ℝ := Pi.single a 1
  have hv : (ContinuousLinearMap.pi fun b => fderiv ℝ (u b) c) v =
      ∑ b, fderiv ℝ (u b) c v • Pi.single b 1 := by
    ext b
    simp [Finset.sum_apply, Pi.single_apply]
  change fderiv ℝ (f ∘ fun c b => u b c) c v = _
  rw [hder, ContinuousLinearMap.comp_apply, hv, map_sum]
  refine Finset.sum_congr rfl fun b _ => ?_
  simp only [pdv, v, map_smul, smul_eq_mul]
  ring

/-- Bounds at a fixed entry derivative order and moment order. -/
private def EntryBoundsAt {M d : ℕ} {ι : ℕ → Type} (m : ℕ → ℝ) (R q : ℕ)
    (F : ScalarFamily M d ι) : Prop :=
  ∃ (C : ℝ) (D : ℕ), ∀ n i c (ν : Idx M n → Measure ℝ), (∀ e, InClass m (ν e)) →
    ∀ es : List (Idx M n), es.length ≤ R →
      MomLe (prodLaw ν) (spd es (F n i c)) q (C * (1 + ‖c‖) ^ D)

/-- Increasing either the coefficient or the degree enlarges the moment envelope. -/
theorem scalarEnvelope_mono {d : ℕ} (c : Fin d → ℝ) {C C' : ℝ} {D D' : ℕ}
    (hC : C ≤ C') (hC' : 0 ≤ C') (hD : D ≤ D') :
    C * (1 + ‖c‖) ^ D ≤ C' * (1 + ‖c‖) ^ D' :=
  (mul_le_mul_of_nonneg_right hC (by positivity)).trans
    (mul_le_mul_of_nonneg_left
      (pow_le_pow_right₀ (by linarith [norm_nonneg c]) hD) hC')

/-- Polynomial growth controls the undifferentiated composite. -/
private theorem entryBounds_comp_zero {M d j : ℕ} {ι : ℕ → Type} {m : ℕ → ℝ}
    {f : (Fin j → ℝ) → ℝ} (F : Fin j → ScalarFamily M d ι)
    (hF : ∀ n i c a, ContDiff ℝ ∞ (F a n i c))
    (hB : ∀ q, EntryBoundsAt m 0 q (fun n (p : ι n × Fin j) => F p.2 n p.1))
    (hf : PolySmooth f) (q : ℕ) :
    EntryBoundsAt m 0 q (fun n i c W => f (fun a => F a n i c W)) := by
  obtain ⟨N, K₁, K₂, -, hmom⟩ := hf.momLe_comp (M := M) q
  obtain ⟨C, D, hC⟩ := hB N
  refine ⟨|K₁| + K₂ * |C|, D, fun n i c ν hν es hes => ?_⟩
  obtain rfl : es = [] := List.length_eq_zero_iff.1 (Nat.le_zero.1 hes)
  have := isProbabilityMeasure_prodLaw hν
  have hcoord : ∀ a, MomLe (prodLaw ν) (F a n i c) N (|C| * (1 + ‖c‖) ^ D) :=
    fun a => (hC n (i, a) c ν hν [] le_rfl).mono
      (scalarEnvelope_mono c (le_abs_self C) (abs_nonneg C) le_rfl)
  refine (hmom (prodLaw ν) (fun a => F a n i c) (fun a => (hF n i c a).continuous)
    _ hcoord).mono ?_
  have hK : K₁ ≤ |K₁| * (1 + ‖c‖) ^ D := by
    simpa only [pow_zero, mul_one] using
      scalarEnvelope_mono c (le_abs_self K₁) (abs_nonneg K₁) (Nat.zero_le D)
  calc K₁ + K₂ * (|C| * (1 + ‖c‖) ^ D)
      ≤ |K₁| * (1 + ‖c‖) ^ D + K₂ * (|C| * (1 + ‖c‖) ^ D) := by gcongr
    _ = _ := by ring

/-- Peeling an entry direction doubles the tuple and lowers the remaining jet order. -/
private theorem entryBounds_comp {M d : ℕ} {m : ℕ → ℝ} :
    ∀ (R : ℕ) {j : ℕ} {ι : ℕ → Type} {f : (Fin j → ℝ) → ℝ}
      (F : Fin j → ScalarFamily M d ι), (∀ n i c a, ContDiff ℝ ∞ (F a n i c)) →
      (∀ S q, EntryBoundsAt m S q (fun n (p : ι n × Fin j) => F p.2 n p.1)) →
      PolySmooth f → ∀ q, EntryBoundsAt m R q (fun n i c W => f (fun a => F a n i c W)) := by
  intro R
  induction R with
  | zero => exact fun F hF hB hf q => entryBounds_comp_zero F hF (hB 0) hf q
  | succ R ih =>
    intro j ι f F hF hB hf q
    let G : Fin (j + j) → ScalarFamily M d (fun n => ι n × Idx M n) :=
      fun b n p c W => Fin.append (fun a => F a n p.1 c W) (fun a => dir p.2 (F a n p.1 c) W) b
    have hG : ∀ n p c b, ContDiff ℝ ∞ (G b n p c) := by
      intro n p c b
      induction b using Fin.addCases with
      | left a => simpa only [G, Fin.append_left] using hF n p.1 c a
      | right a => simpa only [G, Fin.append_right] using (hF n p.1 c a).dir p.2
    have hGB : ∀ S q', EntryBoundsAt m S q'
        (fun n (p : (ι n × Idx M n) × Fin (j + j)) => G p.2 n p.1) := by
      intro S q'
      obtain ⟨C, D, hC⟩ := hB (S + 1) q'
      refine ⟨C, D, fun n p c ν hν es hes => ?_⟩
      rcases p with ⟨p, b⟩
      induction b using Fin.addCases with
      | left a => simpa only [G, Fin.append_left] using hC n (p.1, a) c ν hν es (hes.trans S.le_succ)
      | right a =>
        simpa only [G, Fin.append_right, spd] using
          hC n (p.1, a) c ν hν (p.2 :: es) (by simpa using Nat.succ_le_succ hes)
    obtain ⟨C₀, D₀, h₀⟩ := entryBounds_comp_zero F hF (hB 0) hf q
    obtain ⟨C₁, D₁, h₁⟩ := ih G hG hGB (polySmooth_chainKernel hf) q
    let C := max |C₀| |C₁|
    have hC : 0 ≤ C := (abs_nonneg C₀).trans (le_max_left _ _)
    refine ⟨C, max D₀ D₁, fun n i c ν hν es hes => ?_⟩
    cases es with
    | nil =>
      exact (h₀ n i c ν hν [] le_rfl).mono
        (scalarEnvelope_mono c ((le_abs_self C₀).trans (le_max_left _ _)) hC (le_max_left _ _))
    | cons κ es =>
      have he : dir κ (fun W => f (fun a => F a n i c W)) =
          fun W => chainKernel f (fun b => G b n (i, κ) c W) := by
        rw [dir_comp hf.1 (hF n i c) κ]
        funext W
        exact (chainKernel_append f (fun a => F a n i c W) (fun a => dir κ (F a n i c) W)).symm
      have hlen : es.length ≤ R := by simpa using hes
      have hm := (h₁ n (i, κ) c ν hν es hlen).mono
        (scalarEnvelope_mono c ((le_abs_self C₁).trans (le_max_right _ _)) hC (le_max_right D₀ D₁))
      simpa only [spd, he] using hm

/-- A finite smooth composition keeps the same parameter field and primitive matrices. -/
theorem paramTame_comp {M d j : ℕ} {ι : ℕ → Type} {m : ℕ → ℝ} {f : (Fin j → ℝ) → ℝ}
    (hf : PolySmooth f) (F : Fin j → ScalarFamily M d ι) (h : ∀ a, ParamTame m (F a)) :
    ParamTame m (fun n i c W => f (fun a => F a n i c W)) := by
  refine ⟨fun n i => hf.1.comp (contDiff_pi.2 fun a => (h a).smooth n i), ?_⟩
  intro l
  revert j
  induction l with
  | nil =>
    intro j f hf F h R q
    have hB : ∀ S p, EntryBoundsAt m S p (fun n (x : ι n × Fin j) => F x.2 n x.1) := by
      intro S p
      choose C D hC using fun a => (h a).moments [] S p
      refine ⟨∑ a, |C a|, ∑ a, D a, fun n x c ν hν es hes => ?_⟩
      refine (hC x.2 n x.1 c ν hν es hes).mono (scalarEnvelope_mono c ?_ ?_ ?_)
      · exact (le_abs_self _).trans
          (Finset.single_le_sum (f := fun a => |C a|) (fun a _ => abs_nonneg (C a)) (Finset.mem_univ x.2))
      · exact Finset.sum_nonneg fun a _ => abs_nonneg (C a)
      · exact Finset.single_le_sum (f := D) (fun a _ => Nat.zero_le (D a)) (Finset.mem_univ x.2)
    exact entryBounds_comp R F
      (fun n i c a => (h a).smooth n i |>.comp (contDiff_const.prodMk contDiff_id)) hB hf q
  | cons a l ih =>
    intro j f hf F h R q
    let G : Fin (j + j) → ScalarFamily M d ι :=
      fun b n i c W => Fin.append (fun k => F k n i c W)
        (fun k => pdv (fun u => F k n i u W) a c) b
    have hG : ∀ b, ParamTame m (G b) := by
      intro b
      induction b using Fin.addCases with
      | left k => simpa only [G, Fin.append_left] using h k
      | right k => simpa only [G, Fin.append_right, scalarPartial] using paramTame_scalarPartial (h k) [a]
    have he : ∀ n i W, pdv (fun c => f (fun b => F b n i c W)) a =
        fun c => chainKernel f (fun b => G b n i c W) := by
      intro n i W
      rw [scalar_pdv_comp (u := fun b c => F b n i c W) hf.1 (fun b => (h b).smooth n i |>.comp (contDiff_id.prodMk contDiff_const)) a]
      funext c
      exact (chainKernel_append f (fun b => F b n i c W)
        (fun b => pdv (fun u => F b n i u W) a c)).symm
    obtain ⟨C, D, hC⟩ := ih (j := j + j) (f := chainKernel f) (polySmooth_chainKernel hf) G hG R q
    exact ⟨C, D, fun n i c ν hν es hes => by
      simpa only [scalarPartial, he] using hC n i c ν hν es hes⟩

/-- Scalar differentiation commutes with a finite sum whose weights are fixed. -/
private theorem scalarPartial_weighted_sum {d : ℕ} {β : Type} [Fintype β] (l : List (Fin d))
    (A : β → ℝ) (G : β → (Fin d → ℝ) → ℝ) (hG : ∀ t, ContDiff ℝ ∞ (G t)) :
    scalarPartial l (fun c => ∑ t, A t * G t c) =
      fun c => ∑ t, A t * scalarPartial l (G t) c := by
  induction l generalizing G with
  | nil => rfl
  | cons a l ih =>
    have he : pdv (fun c => ∑ t, A t * G t c) a =
        fun c => ∑ t, A t * pdv (G t) a c := by
      funext c
      have hd (t : β) : DifferentiableAt ℝ (fun u => A t * G t u) c :=
        (contDiff_const.mul (hG t)).differentiable (by simp) c
      have hp (t : β) :
          fderiv ℝ (fun u => A t * G t u) c = A t • fderiv ℝ (G t) c :=
        fderiv_const_mul ((hG t).differentiable (by simp) c) (A t)
      rw [pdv, fderiv_fun_sum (fun t _ => hd t)]
      simp only [hp, ContinuousLinearMap.sum_apply, smul_apply, smul_eq_mul, pdv]
    change scalarPartial l (pdv (fun c => ∑ t, A t * G t c) a) = _
    rw [he]
    exact ih (fun t => pdv (G t) a) (fun t => ((hG t).fderiv_right le_rfl).clm_apply contDiff_const)

/-- Jensen's inequality for the normalized counting measure, including empty sums. -/
private theorem momLe_average {M n : ℕ} {P : Measure (Idx M n → ℝ)} [IsProbabilityMeasure P]
    {β : Type} [Fintype β] {F : β → (Idx M n → ℝ) → ℝ} {q : ℕ} {B : ℝ}
    (hB : 1 ≤ B) (hF : ∀ t, Continuous (F t)) (h : ∀ t, MomLe P (F t) q B) :
    MomLe P (fun W => (∑ t, F t W) / Fintype.card β) q B := by
  cases q with
  | zero =>
    refine ⟨by simpa only [pow_zero] using integrable_const (μ := P) (1 : ℝ), ?_⟩
    simpa only [pow_zero, integral_const, probReal_univ, smul_eq_mul, one_mul] using hB
  | succ q =>
    by_cases hcard : Fintype.card β = 0
    · have hz : MomLe P (fun _ => 0) (q + 1) B := by
        refine ⟨by simpa only [pow_succ, abs_zero, mul_zero] using integrable_const (μ := P) (0 : ℝ), ?_⟩
        simpa [pow_succ] using (zero_le_one.trans hB : 0 ≤ B)
      simpa only [hcard, Nat.cast_zero, div_zero] using hz
    let k : ℝ := Fintype.card β
    have hk : 0 < k := by
      change (0 : ℝ) < (Fintype.card β : ℝ)
      exact_mod_cast Nat.pos_of_ne_zero hcard
    have hi : Integrable (fun W => ∑ t, |F t W| ^ (q + 1)) P :=
      integrable_finsetSum _ fun t _ => (h t).1
    refine MomLe.of_le (g := fun W => (∑ t, |F t W| ^ (q + 1)) / k)
      ((continuous_finsetSum _ fun t _ => hF t).div_const _) (hi.div_const k) (fun W => ?_) ?_
    · have hp : |∑ t, F t W| ^ (q + 1) ≤ k ^ q * ∑ t, |F t W| ^ (q + 1) := by
        calc |∑ t, F t W| ^ (q + 1) ≤ (∑ t, |F t W|) ^ (q + 1) :=
              pow_le_pow_left₀ (abs_nonneg _) (Finset.abs_sum_le_sum_abs _ _) _
          _ ≤ _ := by
            simpa only [Finset.card_univ, k] using
              pow_sum_le_card_mul_sum_pow (s := Finset.univ) (f := fun t => |F t W|)
                (fun t _ => abs_nonneg (F t W)) q
      change |(∑ t, F t W) / k| ^ (q + 1) ≤ _
      rw [abs_div, abs_of_pos hk, div_pow]
      apply (div_le_div_iff₀ (pow_pos hk _) hk).2
      calc |∑ t, F t W| ^ (q + 1) * k ≤ (k ^ q * ∑ t, |F t W| ^ (q + 1)) * k :=
            mul_le_mul_of_nonneg_right hp hk.le
        _ = _ := by
          rw [pow_succ k q]
          ring
    · rw [integral_div, integral_finsetSum _ fun t _ => (h t).1]
      apply (div_le_iff₀ hk).2
      calc ∑ t, ∫ W, |F t W| ^ (q + 1) ∂P ≤ ∑ _ : β, B :=
            Finset.sum_le_sum fun t _ => (h t).2
        _ = B * k := by
          rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
          exact mul_comm _ _

/-- The cardinality in the normalized sum cancels before taking the uniform moment bound. -/
theorem paramTame_average {M d : ℕ} {ι β : ℕ → Type} [∀ n, Fintype (β n)] {m : ℕ → ℝ}
    (F : ScalarFamily M d (fun n => ι n × β n)) (h : ParamTame m F) :
    ParamTame m (fun n i c W => (∑ t, F n (i, t) c W) / Fintype.card (β n)) := by
  refine ⟨fun n i => (ContDiff.sum fun t _ => h.smooth n (i, t)).div_const _, ?_⟩
  intro l R q
  obtain ⟨C, D, hC⟩ := h.moments l R q
  refine ⟨max C 1, D, fun n i c ν hν es hes => ?_⟩
  have := isProbabilityMeasure_prodLaw hν
  let k : ℝ := Fintype.card (β n)
  let G : β n → (Idx M n → ℝ) → ℝ := fun t W => scalarPartial l (fun u => F n (i, t) u W) c
  have hG : ∀ t, ContDiff ℝ ∞ (G t) := fun t =>
    ((paramTame_scalarPartial h l).smooth n (i, t)).comp (contDiff_const.prodMk contDiff_id)
  have he : (fun W => scalarPartial l (fun u => (∑ t, F n (i, t) u W) / k) c) =
      fun W => k⁻¹ * ∑ t, G t W := by
    funext W
    simp only [div_eq_inv_mul, Finset.mul_sum]
    exact congrFun (scalarPartial_weighted_sum l (fun _ : β n => k⁻¹)
      (fun t u => F n (i, t) u W) (fun t =>
        (h.smooth n (i, t)).comp (contDiff_id.prodMk contDiff_const))) c
  change MomLe (prodLaw ν) (spd es (fun W => scalarPartial l (fun u => (∑ t, F n (i, t) u W) / k) c))
    q (max C 1 * (1 + ‖c‖) ^ D)
  rw [he, spd_const_mul _ (ContDiff.sum fun t _ => hG t) es, spd_sum _ (fun t _ => hG t) es]
  have hC₀ : 0 ≤ max C 1 := zero_le_one.trans (le_max_right _ _)
  have hB : 1 ≤ max C 1 * (1 + ‖c‖) ^ D := by
    simpa only [pow_zero, mul_one] using scalarEnvelope_mono c (le_max_right C 1) hC₀ (Nat.zero_le D)
  simpa only [div_eq_inv_mul, k] using
    momLe_average (P := prodLaw ν) (F := fun t => spd es (G t)) hB
      (fun t => ((hG t).spd es).continuous) (fun t =>
        (hC n (i, t) c ν hν es hes).mono (scalarEnvelope_mono c (le_max_left _ _) hC₀ le_rfl))

/-- A finite product of coordinate projections is polynomially smooth. -/
private theorem polySmooth_prod_coords (Q : ℕ) :
    PolySmooth (fun u : Fin Q → ℝ => ∏ a, u a) := by
  classical
  suffices h : ∀ s : Finset (Fin Q), PolySmooth (fun u : Fin Q → ℝ => ∏ a ∈ s, u a) from h Finset.univ
  intro s
  induction s using Finset.induction_on with
  | empty => simpa only [Finset.prod_empty] using (polySmooth_const (k := Q) 1)
  | insert a s ha ih => simpa only [Finset.prod_insert ha] using (polySmooth_coord a).mul ih

/-- The injective entry count in Univ.newcoord_tame works for any tame input row. -/
theorem paramTame_matvec {M d : ℕ} {m : ℕ → ℝ} (w : Fin M) (tr : Bool)
    (F : ScalarFamily M d Fin) (h : ParamTame m F) :
    ParamTame m (fun n i c W => (∑ j, (if tr then W (w, j, i) else W (w, i, j)) *
      F n j c W) / Real.sqrt n) := by
  let entry (n : ℕ) (i j : Fin n) : Idx M n := if tr then (w, j, i) else (w, i, j)
  have heval (n : ℕ) (i j : Fin n) (W : Idx M n → ℝ) :
      (if tr then W (w, j, i) else W (w, i, j)) = W (entry n i j) := by
    cases tr <;> rfl
  have hinj (n : ℕ) (i : Fin n) : Function.Injective (entry n i) := by
    intro a b hab
    cases tr
    · exact congrArg (fun e : Idx M n => e.2.2) hab
    · exact congrArg (fun e : Idx M n => e.2.1) hab
  simp only [heval]
  refine ⟨fun n i => (ContDiff.sum fun j _ =>
    ((contDiff_apply ℝ ℝ (entry n i j)).comp contDiff_snd).mul (h.smooth n j)).div_const _, ?_⟩
  intro l R q
  let X : ScalarFamily M d Fin := fun n j c W => scalarPartial l (fun u => F n j u W) c
  have hX : ParamTame m X := paramTame_scalarPartial h l
  have hs : ∀ n j c, ContDiff ℝ ∞ (X n j c) := fun n j c =>
    (hX.smooth n j).comp (contDiff_const.prodMk contDiff_id)
  let Q := 2 * q
  let G : Fin Q → ScalarFamily M d
      (fun n => (Fin Q → Fin n) × {es : List (Idx M n) // es.length ≤ R}) :=
    fun a n p c => spd p.2.1 (X n (p.1 a) c)
  have hG : ∀ S p, EntryBoundsAt m S p (fun n
      (x : ((Fin Q → Fin n) × {es : List (Idx M n) // es.length ≤ R}) × Fin Q) => G x.2 n x.1) := by
    intro S p
    obtain ⟨C, D, hC⟩ := hX.moments [] (R + S) p
    refine ⟨C, D, fun n x c ν hν es hes => ?_⟩
    have hlen : (x.1.2.1 ++ es).length ≤ R + S := by
      rw [List.length_append]
      exact add_le_add x.1.2.2 hes
    simpa only [G, spd_append, scalarPartial] using hC n (x.1.1 x.2) c ν hν _ hlen
  obtain ⟨BZ, DZ, hBZ⟩ := entryBounds_comp Q G
    (fun n p c a => (hs n (p.1 a) c).spd p.2.1) hG (polySmooth_prod_coords Q) 2
  obtain ⟨BX, DX, hBX⟩ := hX.moments [] R q
  let L : ℝ := (momC m Q + |BZ|) / 2 * Q.factorial
  let H : ℝ := ((R : ℝ) + 1) ^ q * (1 + R * (|BX| + 1))
  refine ⟨3 ^ q * (1 + ((1 + L) + H)), DX + DZ, fun n i c ν hν es hes => ?_⟩
  have := isProbabilityMeasure_prodLaw hν
  let b : ℝ := (1 + ‖c‖) ^ (DX + DZ)
  have hb : 1 ≤ b := by
    simpa only [pow_zero, b] using
      pow_le_pow_right₀ (by linarith [norm_nonneg c] : 1 ≤ 1 + ‖c‖) (Nat.zero_le (DX + DZ))
  let κ := entry n i
  have hscalar : (fun W => scalarPartial l
        (fun u => (∑ j, W (κ j) * F n j u W) / Real.sqrt n) c) =
      fun W => 1 / Real.sqrt n * ∑ j, W (κ j) * X n j c W := by
    funext W
    have he : (fun u => (∑ j, W (κ j) * F n j u W) / Real.sqrt n) =
        fun u => ∑ j, (1 / Real.sqrt n * W (κ j)) * F n j u W := by
      funext u
      rw [Finset.sum_div]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [he, scalarPartial_weighted_sum (G := fun j u => F n j u W) l _ (fun j =>
      (h.smooth n j).comp (contDiff_id.prodMk contDiff_const))]
    simp only [X, Finset.mul_sum, mul_assoc]
  change MomLe (prodLaw ν) (spd es (fun W => scalarPartial l
    (fun u => (∑ j, W (κ j) * F n j u W) / Real.sqrt n) c)) q
    (3 ^ q * (1 + ((1 + L) + H)) * b)
  rw [hscalar, spd_newcoord i.pos (fun j => hs n j c) κ 1 es]
  simp only [one_mul]
  let U : (Idx M n → ℝ) → ℝ := fun W =>
    ∑ j, 1 / Real.sqrt n * W (κ j) * spd es (X n j c) W
  let V : Fin es.length → (Idx M n → ℝ) → ℝ := fun a W =>
    ∑ j, if es.get a = κ j then spd (es.eraseIdx a) (X n j c) W else 0
  have hU : Continuous U := continuous_finsetSum _ fun j _ =>
    (continuous_const.mul (continuous_apply (κ j))).mul ((hs n j c).spd es).continuous
  have hV : ∀ a, Continuous (V a) := fun a => continuous_finsetSum _ fun j _ => by
    split_ifs
    · exact ((hs n j c).spd _).continuous
    · exact continuous_const
  have hZ (f : Fin Q → Fin n) (ν' : Idx M n → Measure ℝ) (hν' : ∀ e, InClass m (ν' e))
      (es' : List (Idx M n)) (hes' : es'.length ≤ Q) :
      MomLe (prodLaw ν') (spd es' fun W => ∏ a, spd es (X n (f a) c) W) 2 (|BZ| * b) :=
    (hBZ n (f, ⟨es, hes⟩) c ν' hν' es' hes').mono
      (scalarEnvelope_mono c (le_abs_self BZ) (abs_nonneg BZ) (Nat.le_add_left DZ DX))
  obtain ⟨hi, hle⟩ := integrable_integral_sum_newcoord (m := m) i.pos (hinj n i) 1 Q
    (show 0 ≤ |BZ| * b from mul_nonneg (abs_nonneg _) (zero_le_one.trans hb))
    (fun j => (hs n j c).spd es) hZ hν
  change Integrable (fun W => U W ^ Q) (prodLaw ν) at hi
  have hmain : MomLe (prodLaw ν) U q ((1 + L) * b) := by
    refine MomLe.of_le (g := fun W => 1 + U W ^ Q) hU ((integrable_const _).add hi)
      (fun W => abs_pow_le_one_add _ q) ?_
    rw [integral_add (integrable_const _) hi]
    simp only [integral_const, probReal_univ, smul_eq_mul, one_mul]
    have hmc : 0 ≤ momC m Q := by unfold momC; positivity
    have hcb : momC m Q ≤ momC m Q * b := by
      simpa only [mul_one] using mul_le_mul_of_nonneg_left hb hmc
    have hle' : ∫ W, U W ^ Q ∂prodLaw ν ≤ (momC m Q + |BZ| * b) / 2 * Q.factorial := by
      simpa only [abs_one, one_pow, one_mul] using hle
    calc 1 + ∫ W, U W ^ Q ∂prodLaw ν
        ≤ b + (momC m Q + |BZ| * b) / 2 * Q.factorial := add_le_add hb hle'
      _ ≤ b + (momC m Q * b + |BZ| * b) / 2 * Q.factorial := by gcongr
      _ = _ := by
        dsimp only [L]
        ring
  have hrem : MomLe (prodLaw ν) (fun W => ∑ a, V a W) q (H * b) := by
    have hm (a : Fin es.length) : MomLe (prodLaw ν) (V a) q ((|BX| + 1) * b) := by
      have ht := momLe_sum_ite (P := prodLaw ν) (B := |BX| * b) (hinj n i) (es.get a)
        (Y := fun j => spd (es.eraseIdx a) (X n j c)) (q := q) (fun j =>
          (hBX n j c ν hν _ ((List.length_eraseIdx_le es _).trans hes)).mono
            (scalarEnvelope_mono c (le_abs_self BX) (abs_nonneg BX) (Nat.le_add_right DX DZ)))
      refine ht.mono (max_le ?_ ?_)
      · exact mul_le_mul_of_nonneg_right (le_add_of_nonneg_right zero_le_one) (zero_le_one.trans hb)
      · simpa only [add_mul, one_mul] using
          hb.trans (le_add_of_nonneg_left (mul_nonneg (abs_nonneg BX) (zero_le_one.trans hb)))
    refine (MomLe.sum hV hm).mono ?_
    have hl : (es.length : ℝ) ≤ R := by exact_mod_cast hes
    simp only [Fintype.card_fin, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    have hcount : (es.length : ℝ) * ((|BX| + 1) * b) ≤ R * ((|BX| + 1) * b) :=
      mul_le_mul_of_nonneg_right hl (by positivity)
    have hpow : ((es.length : ℝ) + 1) ^ q ≤ ((R : ℝ) + 1) ^ q :=
      pow_le_pow_left₀ (by positivity) (by linarith) q
    calc ((es.length : ℝ) + 1) ^ q * (1 + es.length * ((|BX| + 1) * b))
        ≤ ((R : ℝ) + 1) ^ q * (b + R * ((|BX| + 1) * b)) :=
          mul_le_mul hpow (add_le_add hb hcount) (by positivity) (by positivity)
      _ = H * b := by
        dsimp only [H]
        ring
  change MomLe (prodLaw ν) (fun W => U W + ∑ a, V a W) q (3 ^ q * (1 + ((1 + L) + H)) * b)
  refine (MomLe.add hU (continuous_finsetSum _ fun a _ => hV a) hmain hrem).mono ?_
  calc 3 ^ q * (1 + ((1 + L) * b + H * b)) ≤ 3 ^ q * (b + ((1 + L) * b + H * b)) :=
        mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    _ = _ := by ring

/-- An arbitrary tame cotangent absorbs the transpose Jacobian without a width factor. -/
structure RowRegular {M d : ℕ} (m : ℕ → ℝ) (F : ScalarFamily M d Fin) : Prop where
  values : ParamTame m F
  pull : ∀ A : ScalarFamily M d Fin, ParamTame m A →
    ParamTame m (fun n (e : Idx M n) c W => ∑ i, A n i c W * dir e (F n i c) W)

/-- Changing row labels leaves the bounds uniform. -/
theorem ParamTame.reindex {M d : ℕ} {ι ι' : ℕ → Type} {m : ℕ → ℝ}
    {F : ScalarFamily M d ι} (h : ParamTame m F) (g : ∀ n, ι' n → ι n) :
    ParamTame m (fun n i c W => F n (g n i) c W) := by
  refine ⟨fun n i => h.smooth n (g n i), fun l R q => ?_⟩
  obtain ⟨C, D, hb⟩ := h.moments l R q
  exact ⟨C, D, fun n i c ν hν es hes => hb n (g n i) c ν hν es hes⟩

/-- Pairing two fields permits any polynomially smooth binary operation. -/
private theorem paramTame_pair {M d : ℕ} {ι : ℕ → Type} {m : ℕ → ℝ}
    {F G : ScalarFamily M d ι} (hF : ParamTame m F) (hG : ParamTame m G)
    {f : (Fin 2 → ℝ) → ℝ} (hf : PolySmooth f) :
    ParamTame m (fun n i c W => f (Fin.cases (F n i c W) (fun _ => G n i c W))) := by
  let H : Fin 2 → ScalarFamily M d ι := Fin.cases F (fun _ => G)
  have hH : ∀ j, ParamTame m (H j) := Fin.cases (motive := fun j => ParamTame m (H j)) hF (fun _ => hG)
  have heq : (fun n i c W => f (fun j => H j n i c W)) =
      fun n i c W => f (Fin.cases (F n i c W) (fun _ => G n i c W)) := by
    funext n i c W
    congr 1
    funext j
    exact Fin.cases rfl (fun _ => rfl) j
  rw [← heq]
  exact paramTame_comp hf H hH

/-- Pointwise products preserve the weighted moment bounds. -/
theorem ParamTame.mul {M d : ℕ} {ι : ℕ → Type} {m : ℕ → ℝ}
    {F G : ScalarFamily M d ι} (hF : ParamTame m F) (hG : ParamTame m G) :
    ParamTame m (fun n i c W => F n i c W * G n i c W) :=
  paramTame_pair hF hG ((polySmooth_coord (0 : Fin 2)).mul (polySmooth_coord 1))

/-- A field independent of the draw only needs bounds on its scalar jets. -/
private theorem paramTame_fixed {M d : ℕ} {ι : ℕ → Type} {m : ℕ → ℝ}
    (g : ∀ n, ι n → (Fin d → ℝ) → ℝ) (hs : ∀ n i, ContDiff ℝ ∞ (g n i))
    (hb : ∀ l, ∃ (C : ℝ) (D : ℕ), ∀ n i c, |scalarPartial l (g n i) c| ≤ C * (1 + ‖c‖) ^ D) :
    ParamTame (M := M) m (fun n i c _ => g n i c) := by
  refine ⟨fun n i => (hs n i).comp contDiff_fst, fun l R q => ?_⟩
  obtain ⟨C, D, hC⟩ := hb l
  refine ⟨C ^ q, D * q, fun n i c ν hν es _ => ?_⟩
  let a : ℝ := scalarPartial l (g n i) c
  let b : ℝ := |a| ^ q
  letI := isProbabilityMeasure_prodLaw hν
  have hc (v : ℝ) (e : Idx M n) : dir e (fun _ => v) = fun _ => 0 := by
    funext W
    simp [dir]
  have hz (es' : List (Idx M n)) : spd es' (fun _ => 0) = fun _ => 0 := by
    induction es' with
    | nil => rfl
    | cons e es' ih => rw [spd, hc, ih]
  change MomLe (prodLaw ν) (spd es (fun _ => a)) q (C ^ q * (1 + ‖c‖) ^ (D * q))
  have hsmooth : ContDiff ℝ ∞ (fun _ : Idx M n → ℝ => a) := contDiff_const
  refine MomLe.of_le (hsmooth.spd es).continuous (integrable_const b) (fun W => ?_) ?_
  · cases es with
    | nil => exact le_rfl
    | cons e es =>
      rw [spd, hc, hz]
      exact pow_le_pow_left₀ (abs_nonneg _) (by simpa only [abs_zero] using abs_nonneg a) q
  · calc
      (∫ _ : Idx M n → ℝ, b ∂prodLaw ν) = b := by simp
      _ ≤ C ^ q * (1 + ‖c‖) ^ (D * q) := by
        rw [pow_mul, ← mul_pow]
        exact pow_le_pow_left₀ (abs_nonneg _) (hC n i c) q

/-- A nonempty scalar jet vanishes on a constant. -/
private theorem scalarPartial_const_cons {d : ℕ} (x : ℝ) (j : Fin d) (l : List (Fin d)) :
    scalarPartial (j :: l) (fun _ => x) = fun _ => 0 := by
  have hp (x : ℝ) (j : Fin d) : pdv (fun _ => x) j = fun _ => 0 := by
    funext c
    simp [pdv]
  have hz (l : List (Fin d)) : scalarPartial l (fun _ => 0) = fun _ => 0 := by
    induction l with
    | nil => rfl
    | cons j l ih => rw [scalarPartial, hp, ih]
  rw [scalarPartial, hp, hz]

/-- Bounded labels can multiply a field without changing its dependence on the draw. -/
theorem paramTame_const {M d : ℕ} {ι : ℕ → Type} {m : ℕ → ℝ}
    (v : ∀ n, ι n → ℝ) {C : ℝ} (hC : 0 ≤ C) (hv : ∀ n i, |v n i| ≤ C) :
    ParamTame (M := M) (d := d) m (fun n i _ _ => v n i) := by
  apply paramTame_fixed (fun n i _ => v n i) (fun _ _ => contDiff_const)
  intro l
  refine ⟨C, 0, fun n i c => ?_⟩
  cases l with
  | nil => simpa only [scalarPartial, pow_zero, mul_one] using hv n i
  | cons j l => simpa only [scalarPartial_const_cons, abs_zero, pow_zero, mul_one] using hC

/-- A fixed scale is a smooth function of one input field. -/
private theorem ParamTame.scale {M d : ℕ} {ι : ℕ → Type} {m : ℕ → ℝ}
    {F : ScalarFamily M d ι} (h : ParamTame m F) (s : ℝ) :
    ParamTame m (fun n i c W => s * F n i c W) :=
  paramTame_comp ((polySmooth_const s).mul (polySmooth_coord (0 : Fin 1))) (fun _ => F) (fun _ => h)

/-- Backpropagating a MatMul uses its opposite orientation and one direct entry term. -/
theorem regular_matvec {M d : ℕ} {m : ℕ → ℝ} (w : Fin M) (tr : Bool) (s : ℝ)
    (F : ScalarFamily M d Fin) (h : RowRegular m F) :
    RowRegular m (fun n i c W => s * (∑ j, (if tr then W (w, j, i) else W (w, i, j)) *
      F n j c W) / Real.sqrt n) := by
  classical
  let entry (n : ℕ) (i j : Fin n) : Idx M n := if tr then (w, j, i) else (w, i, j)
  let G : ScalarFamily M d Fin := fun n i c W =>
    s / Real.sqrt n * ∑ j, W (entry n i j) * F n j c W
  have hG : G = (fun n i c W => s * (∑ j, (if tr then W (w, j, i) else W (w, i, j)) *
      F n j c W) / Real.sqrt n) := by
    funext n i c W
    cases tr <;> simp only [G, entry, Bool.false_eq_true, ↓reduceIte, div_eq_mul_inv] <;> ring
  rw [← hG]
  refine ⟨?_, fun A hA => ?_⟩
  · have hmat := (paramTame_matvec w tr F h.values).scale s
    rw [hG]
    simpa only [div_eq_mul_inv, mul_assoc] using hmat
  let T : ScalarFamily M d Fin := fun n j c W =>
    (∑ i, W (entry n i j) * A n i c W) / Real.sqrt n
  have hT : ParamTame m T := by
    cases tr
    · exact paramTame_matvec w true A hA
    · exact paramTame_matvec w false A hA
  let D : ScalarFamily M d (Idx M) := fun n e c W =>
    (if w = e.1 then s else 0) * A n (if tr then e.2.2 else e.2.1) c W *
      F n (if tr then e.2.1 else e.2.2) c W
  have hmask : ParamTame (M := M) (d := d) m
      (fun n (e : Idx M n) _ _ => if w = e.1 then s else 0) :=
    paramTame_const _ (abs_nonneg s) (fun n e => by
      by_cases he : w = e.1 <;> simp [he])
  have hD : ParamTame m D := (hmask.mul (hA.reindex fun _ e => if tr then e.2.2 else e.2.1)).mul
    (h.values.reindex fun _ e => if tr then e.2.1 else e.2.2)
  have hP := (h.pull T hT).scale s
  have hsum := paramTame_pair hD hP ((polySmooth_coord (0 : Fin 2)).add (polySmooth_coord 1))
  suffices heq : (fun n (e : Idx M n) c W => ∑ i, A n i c W * dir e (G n i c) W) =
      (fun n e c W => D n e c W + s * ∑ j, T n j c W * dir e (F n j c) W) by
    rw [heq]
    exact hsum
  funext n e c W
  have hF (j : Fin n) : ContDiff ℝ ∞ (F n j c) := (h.values.smooth n j).comp
    (contDiff_const.prodMk contDiff_id)
  have hterm (i j : Fin n) : ContDiff ℝ ∞ (fun V => V (entry n i j) * F n j c V) :=
    (contDiff_apply ℝ ℝ _).mul (hF j)
  have hprod (i j : Fin n) : dir e (fun V => V (entry n i j) * F n j c V) W =
      (if e = entry n i j then Real.sqrt n * F n j c W else 0) +
        W (entry n i j) * dir e (F n j c) W := by
    rw [dir_mul (contDiff_apply ℝ ℝ _) (hF j), dir_coord]
    by_cases he : e = entry n i j <;> simp [he]
  have hdir (i : Fin n) : dir e (G n i c) W =
      s * (∑ j, if e = entry n i j then F n j c W else 0) +
        s / Real.sqrt n * ∑ j, W (entry n i j) * dir e (F n j c) W := by
    change dir e (fun V => s / Real.sqrt n * ∑ j, V (entry n i j) * F n j c V) W = _
    rw [dir_const_mul _ (ContDiff.sum fun j _ => hterm i j), dir_sum _ (fun j _ => hterm i j) e]
    simp only [hprod, Finset.sum_add_distrib, mul_add]
    congr 1
    rw [Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    have hn : Real.sqrt (n : ℝ) ≠ 0 := (Real.sqrt_pos.2 (Nat.cast_pos.2 (Fin.pos i))).ne'
    by_cases he : e = entry n i j
    · simp only [he, ↓reduceIte]
      field_simp [hn] <;> ring
    · simp [he]
  have hforce : (∑ i, A n i c W * (s * ∑ j, if e = entry n i j then F n j c W else 0)) = D n e c W := by
    change _ = (if w = e.1 then s else 0) * _ * _
    rw [sum_use w tr s (fun i => A n i c W) (fun j => F n j c W) e]
    by_cases he : w = e.1 <;> cases tr <;> simp [he, mul_assoc]
  have htrans : (∑ i, A n i c W * (s / Real.sqrt n * ∑ j, W (entry n i j) * dir e (F n j c) W)) =
      s * ∑ j, T n j c W * dir e (F n j c) W := by
    calc
      _ = ∑ i, ∑ j, A n i c W * (s / Real.sqrt n * (W (entry n i j) * dir e (F n j c) W)) := by
        simp only [Finset.mul_sum]
      _ = ∑ j, ∑ i, A n i c W * (s / Real.sqrt n * (W (entry n i j) * dir e (F n j c) W)) :=
        Finset.sum_comm
      _ = _ := by
        simp only [T, div_eq_mul_inv, Finset.sum_mul, Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by ring
  simp only [hdir, mul_add, Finset.sum_add_distrib, hforce, htrans]

/-- An external coordinate has bounded first jets and vanishing higher jets. -/
theorem paramTame_coord {M d : ℕ} {ι : ℕ → Type} {m : ℕ → ℝ} (a : Fin d) :
    ParamTame (M := M) (ι := ι) m (fun _ _ c _ => c a) := by
  apply paramTame_fixed (fun _ _ c => c a) (fun _ _ => contDiff_apply ℝ ℝ a)
  have hp (j : Fin d) : pdv (fun c => c a) j = fun _ => (Pi.single j (1 : ℝ) : Fin d → ℝ) a := by
    funext c
    rw [pdv, (hasFDerivAt_apply (𝕜 := ℝ) a c).fderiv] <;> rfl
  intro l
  cases l with
  | nil =>
    refine ⟨1, 1, fun _ _ c => ?_⟩
    simpa only [scalarPartial, one_mul, pow_one, Real.norm_eq_abs] using
      (norm_le_pi_norm c a).trans (le_add_of_nonneg_left zero_le_one)
  | cons j l =>
    cases l with
    | nil =>
      refine ⟨1, 0, fun _ _ c => ?_⟩
      simp only [scalarPartial, hp, pow_zero, mul_one]
      by_cases h : a = j
      · subst j
        simp [Pi.single_apply]
      · simp [Pi.single_apply, h, Ne.symm h]
    | cons b l =>
      refine ⟨0, 0, fun _ _ c => ?_⟩
      rw [scalarPartial, hp, scalarPartial_const_cons]
      simp

/-- Draw-dependent scalar inputs: tame, and every scaled entry derivative gains 1/n (Lemma 4.9.3's induction form). -/
structure ScalarInputs {M d₀ d : ℕ} (m : ℕ → ℝ) (S : Fin d → ScalarFamily M d₀ (fun _ => Unit)) : Prop where
  values : ∀ a, ParamTame m (S a)
  gain : ∀ a, ParamTame m (fun n (e : Idx M n) c W => (n : ℝ) * dir e (S a n () c) W)

/-- External scalars read directly do not depend on the draw. -/
theorem scalarInputs_coord {M d : ℕ} (m : ℕ → ℝ) :
    ScalarInputs (M := M) m (fun (a : Fin d) _ _ c _ => c a) := by
  refine ⟨fun a => paramTame_coord a, fun a => ?_⟩
  convert paramTame_const (M := M) (d := d) (ι := Idx M) (m := m) (fun _ _ => (0 : ℝ)) le_rfl
    (fun _ _ => by simp) using 1
  funext n e c W
  simp [dir]

/-- The number of summands is fixed independently of width. -/
private theorem paramTame_sum {M d : ℕ} {ι : ℕ → Type} {m : ℕ → ℝ} {J : Type} [Fintype J]
    (F : J → ScalarFamily M d ι) (h : ∀ j, ParamTame m (F j)) :
    ParamTame m (fun n i c W => ∑ j, F j n i c W) := by
  let e := Fintype.equivFin J
  have hs : PolySmooth (fun u : Fin (Fintype.card J) → ℝ => ∑ a, u a) :=
    PolySmooth.sum Finset.univ (fun a _ => polySmooth_coord a)
  have heq : (fun n i c W => ∑ j, F j n i c W) = (fun n i c W => ∑ a, F (e.symm a) n i c W) := by
    funext n i c W
    exact (e.symm.sum_comp (fun j => F j n i c W)).symm
  rw [heq]
  exact paramTame_comp hs (fun a => F (e.symm a)) (fun a => h (e.symm a))

/-- Move the fixed row from the anchor to the differentiated slot. -/
private def fixedSlot {n r : ℕ} (t : Option (Fin r)) :
    (Fin n × (Fin r → Fin n)) ≃ (Option (Fin r) → Fin n) :=
  (Equiv.piOptionEquivProd (β := fun _ : Option (Fin r) => Fin n)).symm.trans
    ((Equiv.swap none t).arrowCongr (Equiv.refl (Fin n)))

/-- The covector can be pulled outside the sum over the remaining slots. -/
private theorem sum_fixedSlot {n r : ℕ} (t : Option (Fin r)) (B : (Option (Fin r) → Fin n) → ℝ)
    (D : Fin n → ℝ) (z : ℝ) :
    let E := (Equiv.piOptionEquivProd (β := fun _ : Option (Fin r) => Fin n)).symm
    (∑ i : Fin n, ∑ β : Fin r → Fin n,
      B (E (i, β)) * D (E (i, β) t)) / z =
      ∑ i : Fin n, ((∑ β : Fin r → Fin n, B (fixedSlot t (i, β))) / z) * D i := by
  dsimp only
  let f (p : Option (Fin r) → Fin n) := B p * D (p t)
  let E := (Equiv.piOptionEquivProd (β := fun _ : Option (Fin r) => Fin n)).symm
  have ht (i : Fin n) (β : Fin r → Fin n) : fixedSlot t (i, β) t = i := by
    change Option.casesOn ((Equiv.swap none t).symm t) i β = i
    have hswap : (Equiv.swap none t).symm t = none := by
      apply (Equiv.swap none t).injective
      rw [Equiv.apply_symm_apply, Equiv.swap_apply_left]
    rw [hswap]
  calc
    _ = (∑ p : Fin n × (Fin r → Fin n), f (E p)) / z :=
      congrArg (· / z) (Fintype.sum_prod_type (fun p => f (E p))).symm
    _ = (∑ p : Fin n × (Fin r → Fin n), f (fixedSlot t p)) / z :=
      congrArg (· / z) ((E.sum_comp f).trans ((fixedSlot t).sum_comp f).symm)
    _ = _ := by
      rw [Fintype.sum_prod_type]
      simp only [f, ht, div_eq_mul_inv, Finset.sum_mul]
      exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun β _ => by ring

/-- Fixing any differentiated slot leaves exactly r free indices [TP4b:1037-1040]; draw-dependent scalar slots add
    a pull term, an average times their gain. -/
theorem regular_outer {M d₀ d k : ℕ} {m : ℕ → ℝ} (P : ScalarKernels d)
    (hs : PolySmooth (flatKernel P k)) {S : Fin d → ScalarFamily M d₀ (fun _ => Unit)} (hS : ScalarInputs m S)
    (F : Fin (k + k) → ScalarFamily M d₀ Fin) (h : ∀ j, RowRegular m (F j)) :
    RowRegular m (fun n i c W => (∑ β : Fin (P.order k) → Fin n,
      P.kernel (fun a => S a n () c W) k (fun j => F j n i c W) (fun t j => F j n (β t) c W)) /
        (n : ℝ) ^ P.order k) := by
  classical
  let r := P.order k
  let J := Option (Fin r) × Fin (k + k)
  let e := Fintype.equivFin (KernelIndex d k r)
  let E (n : ℕ) := (Equiv.piOptionEquivProd (β := fun _ : Option (Fin r) => Fin n)).symm
  let input : KernelIndex d k r → ScalarFamily M d₀ (fun n => Option (Fin r) → Fin n) := fun a => match a with
    | .inl a => fun n _ c W => S a n () c W
    | .inr a => fun n p c W => F a.2 n (p a.1) c W
  have hinput (a : KernelIndex d k r) : ParamTame m (input a) := by
    cases a with
    | inl a => exact (hS.values a).reindex (fun _ _ => ())
    | inr a => exact (h a.2).values.reindex (fun n (p : Option (Fin r) → Fin n) => p a.1)
  let X : Fin (Fintype.card (KernelIndex d k r)) → ScalarFamily M d₀ (fun n => Option (Fin r) → Fin n) :=
    fun a => input (e.symm a)
  let Y : ScalarFamily M d₀ (fun n => Fin n × (Fin r → Fin n)) :=
    fun n p c W => flatKernel P k (fun a => X a n (E n p) c W)
  have hY : ParamTame m Y := (paramTame_comp hs X (fun a => hinput (e.symm a))).reindex fun n p => E n p
  have hY_eq (n : ℕ) (i : Fin n) (β : Fin r → Fin n) (c : Fin d₀ → ℝ) (W : Idx M n → ℝ) :
      Y n (i, β) c W =
        P.kernel (fun a => S a n () c W) k (fun j => F j n i c W) (fun t j => F j n (β t) c W) := by
    simp [Y, flatKernel, unflatten, X, e, input, E, Equiv.piOptionEquivProd, r]
  have hcard (n : ℕ) : (Fintype.card (Fin r → Fin n) : ℝ) = (n : ℝ) ^ r := by
    simp only [Fintype.card_fun, Fintype.card_fin, Nat.cast_pow]
  let G : ScalarFamily M d₀ Fin := fun n i c W => (∑ β, Y n (i, β) c W) / (n : ℝ) ^ r
  have hG : G = (fun n i c W => (∑ β : Fin (P.order k) → Fin n,
      P.kernel (fun a => S a n () c W) k (fun j => F j n i c W) (fun t j => F j n (β t) c W)) /
        (n : ℝ) ^ P.order k) := by
    funext n i c W
    simp only [G, hY_eq, r]
  rw [← hG]
  refine ⟨?_, fun A hA => ?_⟩
  · have hy := paramTame_average Y hY
    simpa only [G, hcard] using hy
  -- Row slots: the transpose Jacobian of each differentiated row.
  let B (a : J) : ScalarFamily M d₀ (fun n => Option (Fin r) → Fin n) := fun n p c W =>
    A n (p none) c W * pdv (flatKernel P k) (e (.inr a)) (fun b => X b n p c W)
  have hB (a : J) : ParamTame m (B a) :=
    (hA.reindex fun _ p => p none).mul (paramTame_comp (hs.pdv (e (.inr a))) X (fun b => hinput (e.symm b)))
  let Q (a : J) : ScalarFamily M d₀ Fin := fun n i c W =>
    (∑ β, B a n (fixedSlot a.1 (i, β)) c W) / (n : ℝ) ^ r
  have hQ (a : J) : ParamTame m (Q a) := by
    have h := paramTame_average (β := fun n => Fin r → Fin n)
      (fun n p c W => B a n (fixedSlot a.1 p) c W) ((hB a).reindex fun _ p => fixedSlot a.1 p)
    simpa only [Q, hcard] using h
  let L (a : J) : ScalarFamily M d₀ (Idx M) := fun n u c W =>
    ∑ i, Q a n i c W * dir u (F a.2 n i c) W
  -- Scalar slots: one average over every row and summed tuple, times the slot's gain.
  let Bs (a : Fin d) : ScalarFamily M d₀ (fun n => Option (Fin r) → Fin n) := fun n p c W =>
    A n (p none) c W * pdv (flatKernel P k) (e (.inl a)) (fun b => X b n p c W)
  have hBs (a : Fin d) : ParamTame m (Bs a) :=
    (hA.reindex fun _ p => p none).mul (paramTame_comp (hs.pdv (e (.inl a))) X (fun b => hinput (e.symm b)))
  let Qs (a : Fin d) : ScalarFamily M d₀ Fin := fun n i c W => (∑ β, Bs a n (E n (i, β)) c W) / (n : ℝ) ^ r
  have hQs (a : Fin d) : ParamTame m (Qs a) := by
    have h := paramTame_average (β := fun n => Fin r → Fin n)
      (fun n p c W => Bs a n (E n p) c W) ((hBs a).reindex fun n p => E n p)
    simpa only [Qs, hcard] using h
  let Ms (a : Fin d) : ScalarFamily M d₀ (fun _ => Unit) := fun n _ c W => (∑ i, Qs a n i c W) / n
  have hMs (a : Fin d) : ParamTame m (Ms a) := by
    have h := paramTame_average (ι := fun _ => Unit) (β := Fin)
      (fun n (p : Unit × Fin n) c W => Qs a n p.2 c W) ((hQs a).reindex fun n (p : Unit × Fin n) => p.2)
    simpa only [Ms, Fintype.card_fin] using h
  let Ls (a : Fin d) : ScalarFamily M d₀ (Idx M) := fun n u c W =>
    Ms a n () c W * ((n : ℝ) * dir u (S a n () c) W)
  have hL := paramTame_sum (Sum.elim L Ls) fun a => by
    cases a with
    | inl a => exact (h a.2).pull (Q a) (hQ a)
    | inr a => exact ((hMs a).reindex fun _ _ => ()).mul (hS.gain a)
  suffices heq : (fun n (u : Idx M n) c W => ∑ i, A n i c W * dir u (G n i c) W) =
      (fun n u c W => ∑ a, Sum.elim L Ls a n u c W) by
    rw [heq]
    exact hL
  funext n u c W
  let z : ℝ := (n : ℝ) ^ r
  let weight (a : J) (p : Option (Fin r) → Fin n) :=
    pdv (flatKernel P k) (e (.inr a)) (fun b => X b n p c W)
  let sweight (a : Fin d) (p : Option (Fin r) → Fin n) :=
    pdv (flatKernel P k) (e (.inl a)) (fun b => X b n p c W)
  let D (a : J) (i : Fin n) := dir u (F a.2 n i c) W
  let dS (a : Fin d) := dir u (S a n () c) W
  have hX (p : Option (Fin r) → Fin n) (a : Fin (Fintype.card (KernelIndex d k r))) :
      ContDiff ℝ ∞ (X a n p c) := ((hinput (e.symm a)).smooth n p).comp
        (contDiff_const.prodMk contDiff_id)
  have hYd (i : Fin n) (β : Fin r → Fin n) : dir u (Y n (i, β) c) W =
      ∑ a : Fin d, sweight a (E n (i, β)) * dS a +
        ∑ a : J, weight a (E n (i, β)) * D a (E n (i, β) a.1) := by
    let p := E n (i, β)
    calc
      _ = ∑ a, pdv (flatKernel P k) a (fun b => X b n p c W) * dir u (X a n p c) W :=
        congrFun (dir_comp hs.1 (hX p) u) W
      _ = ∑ a : KernelIndex d k r,
          pdv (flatKernel P k) (e a) (fun b => X b n p c W) * dir u (input a n p c) W := by
        refine Fintype.sum_equiv e.symm _ _ fun a => ?_
        simp only [Equiv.apply_symm_apply, X]
      _ = _ := by
        rw [Fintype.sum_sum_type]
  have hGd (i : Fin n) : dir u (G n i c) W =
      (∑ β, ∑ a : J, weight a (E n (i, β)) * D a (E n (i, β) a.1)) / z +
        ∑ a : Fin d, (∑ β, sweight a (E n (i, β))) / z * dS a := by
    have hy (β : Fin r → Fin n) : ContDiff ℝ ∞ (Y n (i, β) c) :=
      (hY.smooth n (i, β)).comp (contDiff_const.prodMk contDiff_id)
    have hg : G n i c = fun V => z⁻¹ * ∑ β, Y n (i, β) c V := by
      funext V
      exact div_eq_inv_mul _ _
    rw [hg, dir_const_mul _ (ContDiff.sum fun β _ => hy β), dir_sum _ (fun β _ => hy β) u]
    simp only [hYd, Finset.sum_add_distrib, mul_add, div_eq_inv_mul, Finset.mul_sum, Finset.sum_mul]
    rw [add_comm, Finset.sum_comm (s := Finset.univ) (t := Finset.univ)
      (f := fun β (a : Fin d) => z⁻¹ * (sweight a (E n (i, β)) * dS a))]
    congr 1
    exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun β _ => by ring
  let term (i : Fin n) (β : Fin r → Fin n) (a : J) := B a n (E n (i, β)) c W * D a (E n (i, β) a.1)
  have hanchor (i : Fin n) (β : Fin r → Fin n) : E n (i, β) none = i := rfl
  have hn : (n : ℝ) ≠ 0 := (Nat.cast_pos.2 (Nat.zero_lt_of_lt u.2.1.isLt)).ne'
  rw [Fintype.sum_sum_type]
  change (∑ i, A n i c W * dir u (G n i c) W) =
    (∑ a : J, ∑ i, Q a n i c W * D a i) + ∑ a : Fin d, Ms a n () c W * ((n : ℝ) * dS a)
  simp only [hGd, mul_add, Finset.sum_add_distrib]
  congr 1
  · calc
      _ = (∑ i, ∑ β, ∑ a : J, term i β a) / z := by
        simp only [term, B, weight, hanchor, div_eq_mul_inv, Finset.mul_sum, Finset.sum_mul]
        exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun β _ =>
          Finset.sum_congr rfl fun a _ => by ring
      _ = (∑ a : J, ∑ i, ∑ β, term i β a) / z := by
        congr 1
        calc
          _ = ∑ i, ∑ a : J, ∑ β, term i β a := Finset.sum_congr rfl fun i _ => Finset.sum_comm
          _ = _ := Finset.sum_comm
      _ = _ := by
        rw [Finset.sum_div]
        exact Finset.sum_congr rfl fun a _ => sum_fixedSlot a.1 (fun p => B a n p c W) (D a) z
  · have hcancel (x y : ℝ) : x / n * ((n : ℝ) * y) = x * y := by
      field_simp
    simp only [Ms, Qs, Bs, sweight, hanchor, hcancel, Finset.mul_sum, Finset.sum_div, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun i _ =>
      Finset.sum_congr rfl fun β _ => by ring

/-- The encoded rows have uniform jets for each fixed smooth prefix [TP4b:5460-5475]. -/
theorem regular_prefix {M d₀ d : ℕ} (P : ScalarProgram M d) (K : ℕ) (hs : SmoothPrefix P K)
    {m : ℕ → ℝ} {S : Fin d → ScalarFamily M d₀ (fun _ => Unit)} (hS : ScalarInputs m S) (j : Fin (K + K)) :
    RowRegular m (fun n i c W => P.rows K (fun a => S a n () c W) n W i j) := by
  induction K with
  | zero => exact Fin.elim0 j
  | succ K ih =>
    let σ (n : ℕ) (c : Fin d₀ → ℝ) (W : Idx M n → ℝ) : Fin d → ℝ := fun a => S a n () c W
    let R (a : Fin (K + K)) : ScalarFamily M d₀ Fin := fun n i c W => P.rows K (σ n c W) n W i a
    have hR (a : Fin (K + K)) : RowRegular m (R a) :=
      ih (fun k hk => hs k (Nat.lt_succ_of_lt hk)) a
    let G (n : ℕ) (c : Fin d₀ → ℝ) (W : Idx M n → ℝ) :=
      Outer.exG P.mat P.tr P.scale P.order (P.kernel (σ n c W)) n K W
    let H : ScalarFamily M d₀ Fin := fun n i c W => Outer.reg P.order (P.kernel (σ n c W)) (G n c W) K i
    have hH : RowRegular m H := by
      have heq : H = (fun n i c W => (∑ β : Fin (P.order K) → Fin n,
          P.kernel (σ n c W) K (fun a => R a n i c W) (fun t a => R a n (β t) c W)) / (n : ℝ) ^ P.order K) := by
        funext n i c W
        exact Outer.reg_of_le P.order (P.kernel (σ n c W)) (G n c W) le_rfl i
      rw [heq]
      exact regular_outer P.toScalarKernels (hs K (Nat.lt_succ_self K)) hS R hR
    let Z : ScalarFamily M d₀ Fin := fun n i c W =>
      P.scale K * (∑ j, (if P.tr K then W (P.mat K, j, i) else W (P.mat K, i, j)) * H n j c W) / Real.sqrt n
    have hZ : RowRegular m Z := regular_matvec (P.mat K) (P.tr K) (P.scale K) H hH
    have hop (n : ℕ) (i : Fin n) (c : Fin d₀ → ℝ) (W : Idx M n → ℝ) :
        (if P.tr K then Ops.linearT (1 / Real.sqrt n) (blk W (P.mat K)) (fun j => P.scale K * H n j c W)
          else Ops.linear (1 / Real.sqrt n) (blk W (P.mat K)) (fun j => P.scale K * H n j c W)) i =
          Z n i c W := by
      cases ht : P.tr K <;>
        simp only [ht, Bool.false_eq_true, ↓reduceIte, Ops.linear_apply, Ops.linearT_apply, blk,
          Z, div_eq_mul_inv, one_mul, Finset.mul_sum, Finset.sum_mul] <;>
        exact Finset.sum_congr rfl fun j _ => by ring
    have hG (n : ℕ) (c : Fin d₀ → ℝ) (W : Idx M n → ℝ) :
        Outer.exG P.mat P.tr P.scale P.order (P.kernel (σ n c W)) n (K + 1) W =
          fun i => Fin.snoc (α := fun _ => ℝ) (G n c W i) (Z n i c W) := by
      change (fun i => Fin.snoc (α := fun _ => ℝ) (G n c W i)
        ((if P.tr K then Ops.linearT (1 / Real.sqrt n) (blk W (P.mat K))
            (GenX.xin (Outer.xO P.order (P.kernel (σ n c W)) P.scale) (G n c W) K)
          else Ops.linear (1 / Real.sqrt n) (blk W (P.mat K))
            (GenX.xin (Outer.xO P.order (P.kernel (σ n c W)) P.scale) (G n c W) K)) i)) = _
      rw [Outer.xin_xO P.scale (G n c W) le_rfl]
      exact funext fun i => congrArg (Fin.snoc (α := fun _ => ℝ) (G n c W i)) (hop n i c W)
    have hreg (n : ℕ) (c : Fin d₀ → ℝ) (W : Idx M n → ℝ) (b : ℕ) (hb : b ≤ K) :
        Outer.reg P.order (P.kernel (σ n c W))
            (Outer.exG P.mat P.tr P.scale P.order (P.kernel (σ n c W)) n (K + 1) W) b =
          Outer.reg P.order (P.kernel (σ n c W)) (G n c W) b := by
      rw [hG]
      exact Outer.reg_snoc (G n c W) (fun i => Z n i c W) b hb
    have hrow (n : ℕ) (i : Fin n) (c : Fin d₀ → ℝ) (W : Idx M n → ℝ) :
        P.rows (K + 1) (σ n c W) n W i = Fin.append
          (Fin.snoc (α := fun _ => ℝ) (fun b : Fin K => R (Fin.castAdd K b) n i c W) (Z n i c W))
          (Fin.snoc (α := fun _ => ℝ) (fun b : Fin K => R (Fin.natAdd K b) n i c W) (H n i c W)) := by
      funext b
      refine Fin.addCases (fun a => ?_) (fun a => ?_) b
      · simp only [R, ScalarProgram.rows, Outer.exRows, Outer.row, Fin.append_left, Fin.castLE_rfl, id_eq, hG, G]
      · simp only [R, ScalarProgram.rows, Outer.exRows, Outer.row, Fin.append_right]
        rcases Fin.eq_castSucc_or_eq_last a with ⟨a, rfl⟩ | rfl
        · rw [Fin.snoc_castSucc]
          exact congrFun (hreg n c W a a.isLt.le) i
        · rw [Fin.snoc_last]
          exact congrFun (hreg n c W K le_rfl) i
    change RowRegular m (fun n i c W => P.rows (K + 1) (σ n c W) n W i j)
    simp only [hrow]
    refine Fin.addCases (fun a => ?_) (fun a => ?_) j
    · rcases Fin.eq_castSucc_or_eq_last a with ⟨a, rfl⟩ | rfl
      · simpa only [Fin.append_left, Fin.snoc_castSucc] using hR (Fin.castAdd K a)
      · simpa only [Fin.append_left, Fin.snoc_last] using hZ
    · rcases Fin.eq_castSucc_or_eq_last a with ⟨a, rfl⟩ | rfl
      · simpa only [Fin.append_right, Fin.snoc_castSucc] using hR (Fin.natAdd K a)
      · simpa only [Fin.append_right, Fin.snoc_last] using hH

/-- An Avg of scalar inputs with the gain is again one: tame, and every nonempty scaled entry derivative gains 1/n,
    total derivative through the inputs included [TP4b:5484-5495]. -/
theorem readout_partials {M d₀ d K : ℕ} (P : ScalarProgram M d) (hs : SmoothPrefix P K)
    {f : (Fin (K + K) → ℝ) → ℝ} (hf : PolySmooth f) {m : ℕ → ℝ}
    {S : Fin d → ScalarFamily M d₀ (fun _ => Unit)} (hS : ScalarInputs m S) :
    ParamTame m (fun n (_ : Unit) c W => P.avg f (fun a => S a n () c W) n W) ∧
    ParamTame m (fun n (e : Idx M n) c W =>
      (n : ℝ) * dir e (fun V => P.avg f (fun a => S a n () c V) n V) W) := by
  let row : Fin (K + K) → ScalarFamily M d₀ Fin := fun j n i c W => P.rows K (fun a => S a n () c W) n W i j
  have hrow (j : Fin (K + K)) : RowRegular m (row j) := regular_prefix P K hs hS j
  let test : ScalarFamily M d₀ Fin := fun n i c W => f (fun j => row j n i c W)
  have htest : ParamTame m test := paramTame_comp hf row (fun j => (hrow j).values)
  constructor
  · let terms : ScalarFamily M d₀ (fun n => Unit × Fin n) := fun n i => test n i.2
    have hterms : ParamTame m terms := by
      refine ⟨fun n i => htest.smooth n i.2, ?_⟩
      intro l R q
      obtain ⟨C, D, hC⟩ := htest.moments l R q
      exact ⟨C, D, fun n i => hC n i.2⟩
    simpa only [terms, test, row, ScalarProgram.avg, Fintype.card_fin] using
      paramTame_average (ι := fun _ => Unit) (β := Fin) terms hterms
  · let cotangent (j : Fin (K + K)) : ScalarFamily M d₀ Fin :=
      fun n i c W => pdv f j (fun a => row a n i c W)
    have hcotangent (j : Fin (K + K)) : ParamTame m (cotangent j) :=
      paramTame_comp (hf.pdv j) row (fun a => (hrow a).values)
    let pullback (j : Fin (K + K)) : ScalarFamily M d₀ (Idx M) :=
      fun n e c W => ∑ i, cotangent j n i c W * dir e (row j n i c) W
    have hpullback (j : Fin (K + K)) : ParamTame m (pullback j) :=
      (hrow j).pull (cotangent j) (hcotangent j)
    have hsum : PolySmooth (fun v : Fin (K + K) → ℝ => ∑ j, v j) :=
      PolySmooth.sum Finset.univ (fun j _ => polySmooth_coord j)
    have hscaled : (fun n (e : Idx M n) c W =>
        (n : ℝ) * dir e (fun V => P.avg f (fun a => S a n () c V) n V) W) =
        (fun n e c W => ∑ j, pullback j n e c W) := by
      funext n e c W
      have hn : (0 : ℝ) < n := Nat.cast_pos.2 (Nat.zero_lt_of_lt e.2.1.isLt)
      have hfix : ContDiff ℝ ∞ (fun B : Idx M n → ℝ => (c, B)) :=
        contDiff_const.prodMk contDiff_id
      have hrow_fixed (i : Fin n) (j : Fin (K + K)) : ContDiff ℝ ∞ (row j n i c) :=
        ((hrow j).values.smooth n i).comp hfix
      have htest_fixed (i : Fin n) : ContDiff ℝ ∞ (test n i c) :=
        (htest.smooth n i).comp hfix
      have havg : (fun V => P.avg f (fun a => S a n () c V) n V) = fun B => (n : ℝ)⁻¹ * ∑ i, test n i c B := by
        funext B
        simp only [ScalarProgram.avg, test, row, div_eq_inv_mul]
      calc
        (n : ℝ) * dir e (fun V => P.avg f (fun a => S a n () c V) n V) W = ∑ i, dir e (test n i c) W := by
          rw [havg, dir_const_mul _ (ContDiff.sum fun i _ => htest_fixed i) e,
            dir_sum _ (fun i _ => htest_fixed i) e, ← mul_assoc, mul_inv_cancel₀ hn.ne', one_mul]
        _ = ∑ i, ∑ j, cotangent j n i c W * dir e (row j n i c) W := by
          refine Finset.sum_congr rfl (fun i _ => ?_)
          exact congrFun (dir_comp hf.1 (hrow_fixed i) e) W
        _ = ∑ j, pullback j n e c W := Finset.sum_comm
    rw [hscaled]
    exact paramTame_comp hsum pullback hpullback

/-- Broadcast and average one scaled matrix entry supplied as the initial scalar. -/
def copiedEntry {n : ℕ} (s : ℝ) (e : Idx 1 n) (B : Idx 1 n → ℝ) : ℝ :=
  (copyProgram 1 0 (0 : Fin 1)).avg (K := 1) copyTest (fun _ => s * B e) ((fun _ => Fin.elim0), B)

/-- The program returns its input, so differentiating through it differentiates the entry. -/
private theorem dir_copiedEntry {n : ℕ} (hn : 0 < n) (s : ℝ) (e : Idx 1 n) :
    dir e (copiedEntry s e) = fun _ => s * Real.sqrt n := by
  have hcopy : copiedEntry s e = (fun B => s * B e) := by
    funext B
    exact (copy_values 1 0 (0 : Fin 1) _).1 n hn _
  rw [hcopy, dir_const_mul _ (contDiff_apply ℝ ℝ e), dir_coord]
  simp

/-- Every Rademacher entry is ±1 almost surely. -/
private theorem rademacher_abs_entry {n : ℕ} (e : Idx 1 n) :
    ∀ᵐ B ∂prodLaw ((rademacherEntries 1).law n), |B e| = 1 := by
  have hdirac (a : ℝ) (ha : |a| = 1) : ∀ᵐ x ∂Measure.dirac a, |x| = 1 := by
    rw [ae_dirac_eq]
    exact Filter.eventually_pure.2 ha
  have hsign : ∀ᵐ x ∂rademacher, |x| = 1 :=
    ae_add_measure_iff.2 ⟨Measure.ae_smul_measure (hdirac 1 abs_one) _,
      Measure.ae_smul_measure (hdirac (-1) (by norm_num)) _⟩
  change ∀ᵐ B ∂Measure.pi (fun _ : Idx 1 n => rademacher), _
  filter_upwards [Measure.tendsto_eval_ae_ae.eventually hsign] with B hB
  exact hB

-- [TP4b:5486,5490] "and any scalar $c$ of the program," and "\EV \left|\partial^\PP c \right|^p = O(n^{-p})".
/-- The supplied input is ±1/√n a.s., yet differentiating through it gives first absolute derivative moment one. -/
theorem copied_entry_partial {n : ℕ} (hn : 0 < n) (e : Idx 1 n) :
    (∀ᵐ B ∂prodLaw ((rademacherEntries 1).law n), |(Real.sqrt n)⁻¹ * B e| = (Real.sqrt n)⁻¹) ∧
      dir e (copiedEntry (Real.sqrt n)⁻¹ e) = (fun _ => 1) ∧
      (∫ B, |dir e (copiedEntry (Real.sqrt n)⁻¹ e) B| ∂prodLaw ((rademacherEntries 1).law n)) = 1 := by
  have hdir : dir e (copiedEntry (Real.sqrt n)⁻¹ e) = fun _ => 1 := by
    rw [dir_copiedEntry hn]
    simp [(Real.sqrt_pos.2 (Nat.cast_pos.2 hn)).ne']
  refine ⟨?_, hdir, ?_⟩
  · filter_upwards [rademacher_abs_entry e] with B hB
    rw [abs_mul, hB, mul_one, abs_of_nonneg (inv_nonneg.2 (Real.sqrt_nonneg _))]
  rw [hdir]
  change (∫ _ : Idx 1 n → ℝ, |(1 : ℝ)| ∂iidLaw rademacher 1 n) = 1
  simp

-- [TP4b:5464] "\sup_{\aalpha \in [n]^r} \EV \left|\partial^\PP \psi(\gb_{\alpha_1}; \cdots; \gb_{\alpha_r}; \cc)\right|^p
--   = O(1)".
/-- Lemma 4.9.2's O(1) breaks under the same input read: the raw entry (±1 a.s.) as the supplied scalar gives first
    absolute derivative moment √n. -/
theorem copied_raw_entry_partial {n : ℕ} (hn : 0 < n) (e : Idx 1 n) :
    (∀ᵐ B ∂prodLaw ((rademacherEntries 1).law n), |B e| = 1) ∧
      (∫ B, |dir e (copiedEntry 1 e) B| ∂prodLaw ((rademacherEntries 1).law n)) = Real.sqrt n := by
  refine ⟨rademacher_abs_entry e, ?_⟩
  rw [dir_copiedEntry hn, one_mul]
  change (∫ _ : Idx 1 n → ℝ, |Real.sqrt n| ∂iidLaw rademacher 1 n) = Real.sqrt n
  simp

end TensorEngine.Programs.OuterNG
