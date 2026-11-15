/- Degenerate NETSOR⊤+ programs, part 3: rank stability of moment-free programs (the induction of `Exact.lean`'s
   header), and the master theorem without any nondegeneracy hypothesis for them. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Degenerate.Exact
import TensorEngine.Proofs.Programs.Rate.Master

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
  (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- **A zero limit pivot is an L² linear relation, at every Gaussian row.** If the limit pivot of u < K is zero, the
    limit input of u is a fixed linear combination of the limit inputs of the earlier uses of its class, at every
    row ξ of the stage-u limit row map (Gram-Schmidt in L² with zero pivots: the residual has zero mean square and
    is continuous; the limit directions are combinations of the limit inputs). -/
theorem limit_span_of_pivot_zero (hφ : JointPL φ) {K u : ℕ} (hu : u < K)
    (h0 : cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u = 0) :
    ∃ β : ℕ → ℝ, ∀ ξ : Fin u → ℝ,
      inpM σ φ (thetaStarG mat tr σ φ ψ K u) u u (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ)
        = ∑ s : Fin u, if cls mat tr s = cls mat tr u then
            β s * inpM σ φ (thetaStarG mat tr σ φ ψ K u) u s (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ)
          else 0 := by
  set θ := thetaStarG mat tr σ φ ψ K u with hθ
  have hXpl : ∀ a, Plx fun ξ => inpM σ φ θ u a (zG mat tr σ φ u θ ξ) := fun a => by
    obtain ⟨L, p, h⟩ := (locPL_inp_zGM mat tr σ φ hφ θ a).pl_at
    exact LocPL.of_pl h
  have hDpl : ∀ s, Plx fun ξ => sg (stG mat tr σ φ u θ ξ) 1 s := fun s => by
    obtain ⟨L, p, h⟩ := (locPL_sg (locPL_stGM mat tr σ φ hφ u θ) 1 s).pl_at
    exact LocPL.of_pl h
  let X : ℕ → plSub u := fun a => ⟨fun ξ => inpM σ φ θ u a (zG mat tr σ φ u θ ξ), hXpl a⟩
  let D : ℕ → plSub u := fun s => ⟨fun ξ => sg (stG mat tr σ φ u θ ξ) 1 s, hDpl s⟩
  have hΓ : gramB (l2Form u) X = gramG mat tr σ φ u θ := rfl
  have hD : ∀ s < u, cls mat tr s = cls mat tr u → D s = (cholRec (cls mat tr) (gramB (l2Form u) X) s s)⁻¹ •
      (X s - ∑ t : Fin s, if cls mat tr t = cls mat tr u then
        cholRec (cls mat tr) (gramB (l2Form u) X) s t • D t else 0) := by
    intro s hs hc
    rw [hΓ]
    apply Subtype.ext
    funext ξ
    simp only [X, D, Submodule.coe_smul, Submodule.coe_sub, Submodule.coe_sum, Pi.smul_apply, Pi.sub_apply,
      Finset.sum_apply, smul_eq_mul]
    rw [sg_dir_rec mat tr σ φ hs θ ξ, pg_star_inv mat tr σ ψ hφ hs hu ((cls_eq_iff mat tr).1 hc).1.symm]
    congr 2
    refine Finset.sum_congr rfl fun t _ => ?_
    rw [hc]
    split_ifs with htc
    · rw [pg_star_chol mat tr σ ψ hφ hs t.isLt.le]
      simp [hθ]
    · simp
  have hsymm : ∀ f g, l2Form u f g = l2Form u g f := fun f g => by
    simp only [l2Form_apply]
    congr 1
    funext ξ
    ring
  have hpos : ∀ f, 0 ≤ l2Form u f f := fun f => by
    rw [l2Form_apply]
    exact integral_nonneg fun ξ => mul_self_nonneg _
  obtain ⟨-, -, hR, -⟩ := gs_bilin0 (l2Form u) (cls mat tr) X hsymm hpos D hD
  have hRu := hR u le_rfl rfl
  set L := cholRec (cls mat tr) (gramB (l2Form u) X) with hL
  have hLuu : L u u = 0 := by rw [hL, hΓ]; exact h0
  rw [hLuu] at hRu
  set res : plSub u := X u - ∑ t : Fin u, if cls mat tr t = cls mat tr u then L u t • D t else 0 with hres
  have hint : ∫ ξ, (res : (Fin u → ℝ) → ℝ) ξ * (res : (Fin u → ℝ) → ℝ) ξ ∂(stdPi u) = 0 := by
    rw [← l2Form_apply, hRu]
    ring
  have hres0 : ∀ ξ, (res : (Fin u → ℝ) → ℝ) ξ = 0 := by
    obtain ⟨Lr, p, hpl⟩ := res.2.pl
    by_contra hne
    obtain ⟨y, hy⟩ := not_forall.1 hne
    have := isOpenPosMeasure_stdPi u
    have hp := integral_pos_of_integrable_nonneg_nonzero (μ := stdPi u) (x := y)
      (hpl.continuous.mul hpl.continuous) (integrable_sq_of_pl hpl) (fun ξ => mul_self_nonneg _) (mul_ne_zero hy hy)
    simp only [Pi.mul_apply] at hp
    linarith
  have hXu : X u = ∑ t : Fin u, if cls mat tr t = cls mat tr u then L u t • D t else 0 :=
    sub_eq_zero.1 (Subtype.ext (funext hres0))
  have hmem := dir_mem_span (c := cls mat tr) X L (fun s => (L s s)⁻¹) D hD
  have hXmem : X u ∈ Submodule.span ℝ (Set.range fun t : Fin u => if cls mat tr t = cls mat tr u then X t else 0) := by
    rw [hXu]
    refine Submodule.sum_mem _ fun t _ => ?_
    split_ifs with htc
    · exact Submodule.smul_mem _ _ (hmem t t.isLt htc)
    · exact Submodule.zero_mem _
  obtain ⟨f, hf⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).1 hXmem
  refine ⟨fun s => if h : s < u then f ⟨s, h⟩ else 0, fun ξ => ?_⟩
  have hev := congrArg (fun F : plSub u => (F : (Fin u → ℝ) → ℝ) ξ) hf
  simp only [Submodule.coe_sum, Submodule.coe_smul, Finset.sum_apply, Pi.smul_apply, smul_eq_mul] at hev
  show (X u : (Fin u → ℝ) → ℝ) ξ = _
  rw [← hev]
  refine Finset.sum_congr rfl fun t _ => ?_
  simp only [Fin.is_lt, dif_pos, Fin.eta]
  split_ifs with htc
  · rfl
  · simp

/-- **A fixed combination of earlier inputs of the class has a zero limit pivot** (at any stage u, any parameters):
    the converse of `limit_span_of_pivot_zero`, from `pivot_zero_of_span` in L². -/
theorem pivot_zero_of_comb (hφ : JointPL φ) {u a m : ℕ} (θ : ParG u) (F : Fin m → ℕ) (hF : ∀ i, F i < a)
    (hc : ∀ i, cls mat tr (F i) = cls mat tr a) (γ : Fin m → ℝ)
    (h : ∀ ξ, inpM σ φ θ u a (zG mat tr σ φ u θ ξ) = ∑ i, γ i * inpM σ φ θ u (F i) (zG mat tr σ φ u θ ξ)) :
    cholRec (cls mat tr) (gramG mat tr σ φ u θ) a a = 0 := by
  have hXpl : ∀ b, Plx fun ξ => inpM σ φ θ u b (zG mat tr σ φ u θ ξ) := fun b => by
    obtain ⟨L, p, h⟩ := (locPL_inp_zGM mat tr σ φ hφ θ b).pl_at
    exact LocPL.of_pl h
  let X : ℕ → plSub u := fun b => ⟨fun ξ => inpM σ φ θ u b (zG mat tr σ φ u θ ξ), hXpl b⟩
  have hsymm : ∀ f g, l2Form u f g = l2Form u g f := fun f g => by
    simp only [l2Form_apply]
    congr 1
    funext ξ
    ring
  have hpos : ∀ f, 0 ≤ l2Form u f f := fun f => by
    rw [l2Form_apply]
    exact integral_nonneg fun ξ => mul_self_nonneg _
  refine pivot_zero_of_span (l2Form u) (cls mat tr) X hsymm hpos (fun s => ∑ i, if F i = s then γ i else 0) ?_
  apply Subtype.ext
  funext ξ
  simp only [X, Submodule.coe_sum, Finset.sum_apply, apply_ite (fun f : plSub u => (f : (Fin u → ℝ) → ℝ) ξ),
    Submodule.coe_smul, Pi.smul_apply, smul_eq_mul, ZeroMemClass.coe_zero, Pi.zero_apply, h ξ, sum_mul]
  have hx : ∀ x : Fin a, (if cls mat tr x = cls mat tr a then
      ∑ i, (if F i = x then γ i else 0) * inpM σ φ θ u x (zG mat tr σ φ u θ ξ) else 0)
      = ∑ i, if (⟨F i, hF i⟩ : Fin a) = x then γ i * inpM σ φ θ u (F i) (zG mat tr σ φ u θ ξ) else 0 := by
    intro x
    split_ifs with hcx
    · refine sum_congr rfl fun i _ => ?_
      by_cases hi : F i = x
      · simp only [hi, ↓reduceIte]
      · simp only [hi, ↓reduceIte, show ¬ (⟨F i, hF i⟩ : Fin a) = x from fun h' => hi (congrArg Fin.val h'),
          zero_mul]
    · refine (sum_eq_zero fun i _ => ?_).symm
      simp only [show ¬ (⟨F i, hF i⟩ : Fin a) = x from fun h' => hcx (h' ▸ hc i), ↓reduceIte]
  rw [sum_congr rfl fun x _ => hx x, sum_comm]
  simp only [sum_ite_eq, mem_univ, ↓reduceIte]

variable {ψ}

/-- **A nonnegative test with vanishing averages vanishes on the limit rows** (stage u ≤ K, under `PivotsOK K u`):
    if f ≥ 0 is pseudo-Lipschitz and its average over the executed rows tends to 0 in probability, then E f(Z) = 0
    (master theorem), so f vanishes at every value of the limit row map (f ∘ zG is continuous). -/
theorem limit_zero_of_avg (hφ : JointPL φ) (hψ : JointPL ψ) {K u : ℕ} (hu : u ≤ K) (hOK : PivotsOK mat tr σ φ ψ K u)
    {f : (Fin u → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) (h0 : ∀ x, 0 ≤ f x)
    (havg : ∀ ε > 0, Tendsto (fun n => matsLaw M n
      {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n u Ws i)) / n|}) atTop (𝓝 0))
    (ξ : Fin u → ℝ) : f (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ) = 0 := by
  set θ := thetaStarG mat tr σ φ ψ K u
  set c := ∫ ξ, f (zG mat tr σ φ u θ ξ) ∂(stdPi u) with hc
  have hm := netsorGenM_master_deg mat tr σ hφ hψ hu hOK f L p hf
  have hI : c = 0 := by
    by_contra hne
    have hε : 0 < |c| / 2 := by positivity
    have hsum := (hm _ hε).add (havg _ hε)
    rw [add_zero] at hsum
    refine one_ne_zero (le_antisymm (ge_of_tendsto' hsum fun n => ?_) zero_le_one)
    rw [← measure_univ (μ := matsLaw M n)]
    refine (measure_mono fun Ws _ => ?_).trans (measure_union_le _ _)
    by_contra hWs
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hWs
    obtain ⟨h1, h2⟩ := hWs
    have h1' : |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n u Ws i)) / n - c| < |c| / 2 := h1
    have h3 := abs_sub_abs_le_abs_sub c ((∑ i, f (gvarsT mat tr (xM σ φ ψ) n u Ws i)) / n)
    rw [abs_sub_comm] at h3
    linarith
  obtain ⟨Lz, pz, hz⟩ := (locPL_comp_zGM mat tr σ φ hφ θ hf).pl_at
  have := isOpenPosMeasure_stdPi u
  have hint : Integrable (fun ξ => f (zG mat tr σ φ u θ ξ)) (stdPi u) :=
    Programs.integrable_stdPi_of_growth hz.continuous.aestronglyMeasurable fun ξ => hz.growth ξ
  have hae := (integral_eq_zero_iff_of_nonneg (fun ξ => h0 _) hint).1 hI
  exact congrFun ((Continuous.ae_eq_iff_eq (stdPi u) hz.continuous continuous_const).1 hae) ξ

/-- **Every executed row is a value of the limit row map** (stage u ≤ K), if every earlier zero-pivot use is exact:
    the master theorem holds at stage u, an exact use's G-var relation holds at every limit row (`limit_zero_of_avg`
    on the squared residual), then `rowmap_surj`. -/
theorem rows_mem_range_stage (hφ : JointPL φ) (hψ : JointPL ψ) {K u : ℕ} (hu : u ≤ K)
    (ih : ∀ k < u, cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k = 0 →
      ∃ β : ℕ → ℝ, ∀ n (Ws : Idx M n → ℝ) (j : Fin n),
        xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n k Ws) k j
          = ∑ s : Fin k, if cls mat tr s = cls mat tr k then
              β s * xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n k Ws) s j else 0)
    (n : ℕ) (Ws : Idx M n → ℝ) (j : Fin n) :
    ∃ ξ, zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ = gvarsT mat tr (xM σ φ ψ) n u Ws j := by
  set θ := thetaStarG mat tr σ φ ψ K u with hθ
  -- 1. the earlier zero pivots are exact, so the master theorem holds at stage u
  have hOK : PivotsOK mat tr σ φ ψ K u := by
    intro u' j _ _ hu' _
    by_cases hp : cholRec (cls mat tr) (gramG mat tr σ φ u' (thetaStarG mat tr σ φ ψ K u')) u' u' = 0
    · right
      obtain ⟨β, hβ⟩ := ih u' hu' hp
      have he : ∀ n, {Ws : Idx M n → ℝ | empPivot mat tr σ φ ψ n u' Ws ≠ 0} = ∅ := fun n => by
        ext Ws
        simp only [Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false, not_not]
        exact empPivot_eq_zero_of_rel mat tr σ φ ψ Ws β (hβ n Ws)
      simp_rw [he, measure_empty]
      exact tendsto_const_nhds
    · exact Or.inl hp
  have hpg : ∀ k < u, pg θ 0 k k
      = cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k := by
    intro k hk
    rw [hθ, pg_star_chol mat tr σ ψ hφ hk le_rfl]
    exact cholRec_congr (cls mat tr) k (fun c d hc hd => gramGM_stage mat tr σ hφ hk.le hc hd) k
  -- 2. an exact earlier use: the same linear relation for the executed G-vars and for the limit row map
  have hβ : ∀ k < u, pg θ 0 k k = 0 → ∃ β : ℕ → ℝ,
      (∀ ξ, eg (zG mat tr σ φ u θ ξ) k
        = ∑ s : Fin k, if cls mat tr s = cls mat tr k then β s * eg (zG mat tr σ φ u θ ξ) s else 0) ∧
      (∀ n (Ws : Idx M n → ℝ) (j : Fin n), eg (gvarsT mat tr (xM σ φ ψ) n u Ws j) k
        = ∑ s : Fin k, if cls mat tr s = cls mat tr k then
            β s * eg (gvarsT mat tr (xM σ φ ψ) n u Ws j) s else 0) := by
    intro k hk hk0
    rw [hpg k hk] at hk0
    obtain ⟨β, hβk⟩ := ih k hk hk0
    have hG : ∀ n (Ws : Idx M n → ℝ) (j : Fin n), eg (gvarsT mat tr (xM σ φ ψ) n u Ws j) k
        = ∑ s : Fin k, if cls mat tr s = cls mat tr k then
            β s * eg (gvarsT mat tr (xM σ φ ψ) n u Ws j) s else 0 := fun n Ws j =>
      gvar_rel_of_input_rel mat tr (xM σ φ ψ) hk Ws β (hβk n Ws) j
    refine ⟨β, ?_, hG⟩
    set ℓ : (Fin u → ℝ) → ℝ := fun z => eg z k
      - ∑ s : Fin k, if cls mat tr s = cls mat tr k then β s * eg z s else 0 with hℓdef
    have hℓ : Plx ℓ := by
      refine LocPL.sub (locPL_eg k) (LocPL.finset_sum (F := fun (s : Fin k) (_ : ℝ) (z : Fin u → ℝ) =>
        if cls mat tr s = cls mat tr k then β s * eg z s else 0) _ fun s _ => ?_)
      by_cases hc : cls mat tr s = cls mat tr k
      · simp only [hc, ite_true]
        exact LocPL.mul (LocPL.const (β s)) (locPL_eg s)
      · simp only [hc, ite_false]
        exact LocPL.const 0
    obtain ⟨Lf, pf, hf⟩ := (hℓ.mul hℓ).pl
    have hzero : ∀ n (Ws : Idx M n → ℝ) (i : Fin n), ℓ (gvarsT mat tr (xM σ φ ψ) n u Ws i) = 0 :=
      fun n Ws i => sub_eq_zero.2 (hG n Ws i)
    have havg : ∀ ε > 0, Tendsto (fun n => matsLaw M n
        {Ws | ε ≤ |(∑ i, ℓ (gvarsT mat tr (xM σ φ ψ) n u Ws i) * ℓ (gvarsT mat tr (xM σ φ ψ) n u Ws i)) / n|})
        atTop (𝓝 0) := fun ε hε => by
      have he : ∀ n, {Ws : Idx M n → ℝ | ε ≤ |(∑ i, ℓ (gvarsT mat tr (xM σ φ ψ) n u Ws i)
          * ℓ (gvarsT mat tr (xM σ φ ψ) n u Ws i)) / n|} = ∅ := fun n => by
        ext Ws
        simp [hzero n Ws, hε.not_ge]
      simp_rw [he, measure_empty]
      exact tendsto_const_nhds
    intro ξ
    exact sub_eq_zero.1 (mul_self_eq_zero.1
      (limit_zero_of_avg mat tr σ hφ hψ hu hOK hf (fun z => mul_self_nonneg (ℓ z)) havg ξ))
  -- 3. every executed row is a value of the limit row map
  classical
  let B : ℕ → ℕ → ℝ := fun k => if h : k < u ∧ pg θ 0 k k = 0 then (hβ k h.1 h.2).choose else fun _ => 0
  have hB : ∀ k (h : k < u ∧ pg θ 0 k k = 0), B k = (hβ k h.1 h.2).choose := fun k h => by
    simp only [B, dif_pos h]
  exact rowmap_surj mat tr σ φ θ B
    (fun k hk hk0 ξ => by rw [hB k ⟨hk, hk0⟩]; exact (hβ k hk hk0).choose_spec.1 ξ)
    (gvarsT mat tr (xM σ φ ψ) n u Ws j)
    (fun k hk hk0 => by rw [hB k ⟨hk, hk0⟩]; exact (hβ k hk hk0).choose_spec.2 n Ws j)

/-- **Exactness of zero-pivot uses in moment-free programs.** If the inputs do not read the moments, every use u < K
    with a zero limit pivot has an input that is EXACTLY a fixed linear combination of the inputs of the earlier uses
    of its class, at every width and for every draw of the matrices. -/
theorem exact_of_momentFree (hφ : JointPL φ) (hψ : JointPL ψ) {K : ℕ} (hMF : DegMomentFree mat tr σ φ ψ K) :
    ∀ u < K, cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u = 0 →
      ∃ β : ℕ → ℝ, ∀ n (Ws : Idx M n → ℝ) (j : Fin n),
        xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n u Ws) u j
          = ∑ s : Fin u, if cls mat tr s = cls mat tr u then
              β s * xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n u Ws) s j else 0 := by
  intro u
  induction u using Nat.strong_induction_on with
  | _ u ih =>
  intro hu h0
  set θ := thetaStarG mat tr σ φ ψ K u
  have hsurj := rows_mem_range_stage mat tr σ hφ hψ hu.le fun k hk => ih k hk (hk.trans hu)
  -- 4. the limit relation of u, 5. at the executed rows
  obtain ⟨β, hβu⟩ := limit_span_of_pivot_zero mat tr σ ψ hφ hu h0
  refine ⟨β, fun n Ws j => ?_⟩
  obtain ⟨ξ, hξ⟩ := hsurj n Ws j
  have hin : ∀ a ≤ u, MomentFreeAt φ a → xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n u Ws) a j
      = inpM σ φ θ u a (zG mat tr σ φ u θ ξ) := by
    intro a ha hfa
    rw [xin_xM σ φ ψ _ ha j, ← hξ]
    unfold inpM
    rw [dif_pos ha]
    congr 1
    exact hfa _ _ _
  obtain ⟨hMFu, hMFs⟩ := hMF u hu h0
  rw [hin u le_rfl hMFu, hβu ξ]
  refine Finset.sum_congr rfl fun s _ => ?_
  split_ifs with hc
  · rw [hin s s.isLt.le (hMFs s s.isLt hc)]
  · rfl

/-- **Programs whose degenerate uses do not read the moments are rank stable**: a use whose limit pivot is zero has a
    zero empirical pivot at every width (so `RankStableG` holds, with probability 1 rather than → 1). -/
theorem rankStableG_of_degMomentFree (hφ : JointPL φ) (hψ : JointPL ψ) (K : ℕ) (hMF : DegMomentFree mat tr σ φ ψ K) :
    RankStableG mat tr σ φ ψ K := by
  intro u j huj hjK _ h0
  obtain ⟨β, hβ⟩ := exact_of_momentFree mat tr σ hφ hψ hMF u (huj.trans hjK) h0
  have he : ∀ n, {Ws : Idx M n → ℝ | empPivot mat tr σ φ ψ n u Ws ≠ 0} = ∅ := fun n => by
    ext Ws
    simp only [Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false, not_not]
    exact empPivot_eq_zero_of_rel mat tr σ φ ψ Ws β (hβ n Ws)
  simp_rw [he, measure_empty]
  exact tendsto_const_nhds

/-- **Moment-free programs are rank stable** (general NETSOR⊤). -/
theorem rankStableG_of_momentFree (hφ : JointPL φ) (hψ : JointPL ψ) (hMF : MomentFree φ) (K : ℕ) :
    RankStableG mat tr σ φ ψ K :=
  rankStableG_of_degMomentFree mat tr σ hφ hψ K (degMomentFree_of_momentFree mat tr σ φ ψ hMF K)

end TensorEngine.Programs.GenX
