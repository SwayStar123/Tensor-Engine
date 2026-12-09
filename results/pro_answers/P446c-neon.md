Filled all four proofs in [RankStability.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/RankStability.lean) and [GramStability.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/GramStability.lean) (only these two files were edited; all four theorem statements and imports are unchanged, with no `sorry`, no `;`-chained tactics, and all added lines ≤ 120 characters).

### Final contents of [RankStability.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/RankStability.lean)

```lean
/- TP3's zero and rank stability (`lemma:zerofunStability`, `thm:rankstabilitymain`) for Borel polynomially bounded
   nonlinearities and any transposes (P446 Theorem 2.1; gap G5). On the prefix event Ω, whose failure is O(n⁻ˢ) for
   every s (`PrefixEvent` of `prefixInvariant_all` on the square design), P76's restricted absolute continuity (5.2)
   keeps every row out of a fixed μ_K-null Borel set, a.s., so the bound does not depend on the test. -/
import TensorEngine.Proofs.Programs.Measurable.Master
import TensorEngine.Proofs.ProgramsAS.Coupling

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

/-- **Zero stability, uniform over tests**: for every s one C bounds P(∃ i, f(g_i) ≠ 0) by C/nˢ for every f
    vanishing μ_K-a.e. -/
theorem netsor_measurable_zero_stability (hφm : ∀ a, Measurable (φ a)) (hφ : ∀ a, PolyBounded (φ a)) (K s : ℕ) :
    ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ f : (Fin K → ℝ) → ℝ, f =ᵐ[limLaw mat tr σ φ 1 K] 0 →
      ∀ n : ℕ, 1 ≤ n → matsLaw M n {Ws | ∃ i, f (gvarsT mat tr σ φ n K Ws i) ≠ 0} ≤ C / (n : ENNReal) ^ s := by
  obtain ⟨Ω, _, hrate, hac⟩ :=
    (prefixInvariant_all (squareDesign (mat := mat) (tr := tr) (σ := σ) hφm) hφm (polyClass hφm hφ) K).event
  obtain ⟨C, hC, h⟩ := hrate s
  refine ⟨C, hC, fun f hf n hn => ?_⟩
  set B : Set (Fin K → ℝ) := toMeasurable (limLaw mat tr σ φ 1 K) {u | f u ≠ 0}
  have hBm : MeasurableSet B := measurableSet_toMeasurable _ _
  have hB0 : limLaw mat tr σ φ 1 K B = 0 := (measure_toMeasurable _).trans (ae_iff.1 hf)
  set S : Set (Fin n → Fin K → ℝ) := ⋃ i : Fin n, (fun G : Fin n → Fin K → ℝ => G i) ⁻¹' B
  have hSm : MeasurableSet S := MeasurableSet.iUnion fun i => (measurable_pi_apply i) hBm
  have hsub : {Ws | ∃ i, f (gvarsT mat tr σ φ n K Ws i) ≠ 0} ⊆ gvarsT mat tr σ φ n K ⁻¹' S := by
    intro Ws ⟨i, hi⟩
    exact Set.mem_iUnion.2 ⟨i, subset_toMeasurable (limLaw mat tr σ φ 1 K) {u | f u ≠ 0} hi⟩
  have hzero : Limits.weightLaw n K (Ω ⟨n, hn⟩ ∩ GenX.resGen mat tr (rowX σ φ) K ⁻¹' S) = 0 := by
    have heq : Ω ⟨n, hn⟩ ∩ GenX.resGen mat tr (rowX σ φ) K ⁻¹' S
        = ⋃ i : Fin n, Ω ⟨n, hn⟩ ∩ (fun E => GenX.resGen mat tr (rowX σ φ) K E i) ⁻¹' B := by
      ext E
      simp only [S, Set.mem_inter_iff, Set.mem_preimage, Set.mem_iUnion]
      exact ⟨fun ⟨h1, i, h2⟩ => ⟨i, h1, h2⟩, fun ⟨i, h1, h2⟩ => ⟨h1, i, h2⟩⟩
    rw [heq, measure_iUnion_null_iff]
    exact fun i => hac ⟨n, hn⟩ B hBm hB0 i
  have hsplit : GenX.resGen mat tr (rowX σ φ) K ⁻¹' S
      ⊆ (Ω ⟨n, hn⟩ ∩ GenX.resGen mat tr (rowX σ φ) K ⁻¹' S) ∪ (Ω ⟨n, hn⟩)ᶜ := by
    intro E hE
    by_cases hEΩ : E ∈ Ω ⟨n, hn⟩
    · exact Or.inl ⟨hEΩ, hE⟩
    · exact Or.inr hEΩ
  calc matsLaw M n {Ws | ∃ i, f (gvarsT mat tr σ φ n K Ws i) ≠ 0}
      ≤ matsLaw M n (gvarsT mat tr σ φ n K ⁻¹' S) := measure_mono hsub
    _ = Limits.weightLaw n K (GenX.resGen mat tr (rowX σ φ) K ⁻¹' S) := by
        rw [← Measure.map_apply (measurable_gvarsT hφm K) hSm, gvarsT_eq_rowX,
          GenX.resampleGen_law mat tr (rowX σ φ) (meas_rowX hφm) K,
          Measure.map_apply (GenX.measurable_resGen mat tr _ (meas_rowX hφm) K) hSm]
    _ ≤ Limits.weightLaw n K (Ω ⟨n, hn⟩ ∩ GenX.resGen mat tr (rowX σ φ) K ⁻¹' S)
          + Limits.weightLaw n K (Ω ⟨n, hn⟩)ᶜ :=
        (measure_mono hsplit).trans (measure_union_le _ _)
    _ ≤ C / (n : ENNReal) ^ s := by
        rw [hzero, zero_add]
        exact Filter.eventually_top.1 h ⟨n, hn⟩

/-- **Rank stability**: f vanishing μ_K-a.e. (e.g. y − Σ_j b_j f_j) vanishes at every row for all large n, a.s.
    under any coupling of the widths. -/
theorem netsor_measurable_rank_stability (hφm : ∀ a, Measurable (φ a)) (hφ : ∀ a, PolyBounded (φ a)) {K : ℕ}
    {f : (Fin K → ℝ) → ℝ} (hf : f =ᵐ[limLaw mat tr σ φ 1 K] 0)
    {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ) (hW : ∀ n, Measurable (W n))
    (hlaw : ∀ n, P.map (W n) = matsLaw M n) :
    ∀ᵐ ω ∂P, ∀ᶠ n in Filter.atTop, ∀ i : Fin n, f (gvarsT mat tr σ φ n K (W n ω) i) = 0 := by
  have hrate : Rate.InvSqRate fun n => matsLaw M n {Ws | ∃ i, f (gvarsT mat tr σ φ n K Ws i) ≠ 0} := by
    obtain ⟨C, hC, h⟩ := netsor_measurable_zero_stability (mat := mat) (tr := tr) (σ := σ) hφm hφ K 2
    exact ⟨C, hC, h f hf⟩
  have hsum : ∑' n, matsLaw M n {Ws | ∃ i, f (gvarsT mat tr σ φ n K Ws i) ≠ 0} ≠ ⊤ :=
    Rate.invSq_summable (fun _ => prob_le_one) hrate
  filter_upwards [ProgramsAS.ae_eventually_of_summable (μ := fun n => matsLaw M n)
    (A := fun n => {Ws | ∃ i, f (gvarsT mat tr σ φ n K Ws i) ≠ 0}) hsum P W hW hlaw] with ω hω
  filter_upwards [hω] with n hn i
  by_contra hi
  exact hn ⟨i, hi⟩

end TensorEngine.Programs.Measurable
```

### Final contents of [GramStability.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/GramStability.lean)

```lean
/- TP3's `lemma:rankStability` (1): the empirical Gram matrix of Borel polynomially bounded ψ_1..ψ_l of the G-row has
   the kernel of its limit off an event of probability O(n⁻ˢ) for every s, hence eventually a.s. under any coupling
   (P446 Theorem 2.1(3); gap G5). ker K* ⊆ ker K_n by
   zero stability of vᵀψ (`netsor_measurable_zero_stability`); ker K_n ⊆ ker K* once K_n is entrywise close to K*
   (`netsor_measurable_master_rate`) and K* is positive definite on (ker K*)^⊥. -/
import TensorEngine.Proofs.Programs.Measurable.RankStability

open MeasureTheory Matrix

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

/-- Basis vectors of an orthonormal basis of `EuclideanSpace ℝ (Fin l)` are orthonormal for `dotProduct`. -/
private lemma orthonormal_dotProduct {l : ℕ} (b : OrthonormalBasis (Fin l) ℝ (EuclideanSpace ℝ (Fin l)))
    (j k : Fin l) : WithLp.ofLp (b j) ⬝ᵥ WithLp.ofLp (b k) = if j = k then 1 else 0 := by
  have h := orthonormal_iff_ite.1 b.orthonormal j k
  simp only [PiLp.inner_apply, RCLike.inner_apply, conj_trivial] at h
  rw [dotProduct]
  exact (Finset.sum_congr rfl fun i _ => mul_comm _ _).trans h

/-- Expand a vector in `Fin l → ℝ` in an orthonormal basis of `EuclideanSpace ℝ (Fin l)`. -/
private lemma sum_repr_ofLp {l : ℕ} (b : OrthonormalBasis (Fin l) ℝ (EuclideanSpace ℝ (Fin l)))
    (x : Fin l → ℝ) : x = ∑ j : Fin l, b.repr (WithLp.toLp 2 x) j • WithLp.ofLp (b j) := by
  have h := congrArg WithLp.ofLp (b.sum_repr (WithLp.toLp 2 x))
  simp only [WithLp.ofLp_toLp, WithLp.ofLp_sum, WithLp.ofLp_smul] at h
  exact h.symm

/-- Dot product of two combinations of an orthonormal basis equals the dot product of their coordinates. -/
private lemma dotProduct_sum_orthonormal {l : ℕ} (b : OrthonormalBasis (Fin l) ℝ (EuclideanSpace ℝ (Fin l)))
    (u w : Fin l → ℝ) :
    (∑ j : Fin l, u j • WithLp.ofLp (b j)) ⬝ᵥ (∑ k : Fin l, w k • WithLp.ofLp (b k))
      = ∑ j : Fin l, u j * w j := by
  simp only [dotProduct, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_mul_sum]
  rw [Finset.sum_comm]
  calc ∑ j : Fin l, ∑ i : Fin l, ∑ k : Fin l, u j * WithLp.ofLp (b j) i * (w k * WithLp.ofLp (b k) i)
      = ∑ j : Fin l, ∑ k : Fin l, u j * w k * (WithLp.ofLp (b j) ⬝ᵥ WithLp.ofLp (b k)) := by
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun k _ => ?_
        simp only [dotProduct, Finset.mul_sum]
        exact Finset.sum_congr rfl fun i _ => by ring
    _ = ∑ j : Fin l, u j * w j := by
        refine Finset.sum_congr rfl fun j _ => ?_
        simp only [orthonormal_dotProduct, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ite_true]

/-- If every zero-eigenvalue eigenvector of Hermitian A lies in ker B, then ker A ≤ ker B. -/
private lemma ker_le_of_zero_eigenvectors {l : ℕ} {A B : Matrix (Fin l) (Fin l) ℝ} (hH : A.IsHermitian)
    (h : ∀ j : Fin l, hH.eigenvalues j = 0 → Matrix.toLin' B (WithLp.ofLp (hH.eigenvectorBasis j)) = 0) :
    LinearMap.ker (Matrix.toLin' A) ≤ LinearMap.ker (Matrix.toLin' B) := by
  classical
  set b := hH.eigenvectorBasis
  set lam := hH.eigenvalues
  set e : Fin l → Fin l → ℝ := fun j => WithLp.ofLp (b j)
  have he : ∀ j, A *ᵥ e j = lam j • e j := fun j => by simpa [e, lam] using hH.mulVec_eigenvectorBasis j
  intro x hx
  rw [LinearMap.mem_ker, Matrix.toLin'_apply] at hx
  set c : Fin l → ℝ := fun j => b.repr (WithLp.toLp 2 x) j
  have hx_eq : x = ∑ j : Fin l, c j • e j := sum_repr_ofLp b x
  have hAx : A *ᵥ x = ∑ k : Fin l, (c k * lam k) • e k := by
    rw [← Matrix.toLin'_apply, hx_eq, map_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [map_smul, Matrix.toLin'_apply, he k, smul_smul]
  have hc0 : ∀ j : Fin l, lam j ≠ 0 → c j = 0 := by
    intro j hj
    have hdot0 : (∑ k : Fin l, (if j = k then (1 : ℝ) else 0) • e k) ⬝ᵥ (A *ᵥ x) = 0 := by
      rw [hx]
      simp [dotProduct]
    have hdot1 : (∑ k : Fin l, (if j = k then (1 : ℝ) else 0) • e k) ⬝ᵥ (A *ᵥ x) = c j * lam j := by
      rw [hAx]
      refine (dotProduct_sum_orthonormal b (fun k => if j = k then (1 : ℝ) else 0) (fun k => c k * lam k)).trans ?_
      simp only [ite_mul, one_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
    exact (mul_eq_zero.1 (hdot1.symm.trans hdot0)).resolve_right hj
  rw [LinearMap.mem_ker, hx_eq, map_sum]
  refine Finset.sum_eq_zero fun j _ => ?_
  rw [map_smul]
  by_cases hj : lam j = 0
  · rw [show Matrix.toLin' B (e j) = 0 from h j hj, smul_zero]
  · rw [hc0 j hj, zero_smul]

/-- For PSD symmetric A, any matrix B with ker A ≤ ker B entrywise close enough to A has ker B = ker A. -/
private lemma gram_ker_eq_of_close {l : ℕ} {A : Matrix (Fin l) (Fin l) ℝ} (hA : A.PosSemidef) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ B : Matrix (Fin l) (Fin l) ℝ,
      LinearMap.ker (Matrix.toLin' A) ≤ LinearMap.ker (Matrix.toLin' B) →
      (∀ a b, |B a b - A a b| < δ) →
      LinearMap.ker (Matrix.toLin' B) = LinearMap.ker (Matrix.toLin' A) := by
  classical
  have hH : A.IsHermitian := hA.isHermitian
  set b := hH.eigenvectorBasis
  set lam := hH.eigenvalues
  set e : Fin l → Fin l → ℝ := fun j => WithLp.ofLp (b j)
  have he : ∀ j, A *ᵥ e j = lam j • e j := fun j => by simpa [e, lam] using hH.mulVec_eigenvectorBasis j
  have hlam : ∀ j, 0 ≤ lam j := fun j => by
    have h1 : 0 ≤ e j ⬝ᵥ (A *ᵥ e j) := by simpa using hA.dotProduct_mulVec_nonneg (e j)
    have hjj : e j ⬝ᵥ e j = 1 := by simpa [e] using orthonormal_dotProduct b j j
    rw [he j, dotProduct_smul, hjj, smul_eq_mul, mul_one] at h1
    exact h1
  have hpos_min : ∀ S : Finset (Fin l), ∃ μ : ℝ, 0 < μ ∧ ∀ j ∈ S, 0 < lam j → μ ≤ lam j := by
    intro S
    induction S using Finset.induction_on with
    | empty => exact ⟨1, one_pos, by simp⟩
    | insert a S _ ih =>
      obtain ⟨μ, hμ, hle⟩ := ih
      by_cases ha : 0 < lam a
      · refine ⟨min μ (lam a), lt_min hμ ha, fun j hj hlamj => ?_⟩
        rcases Finset.mem_insert.1 hj with rfl | hjS
        · exact min_le_right _ _
        · exact (min_le_left _ _).trans (hle j hjS hlamj)
      · refine ⟨μ, hμ, fun j hj hlamj => ?_⟩
        rcases Finset.mem_insert.1 hj with rfl | hjS
        · exact absurd hlamj ha
        · exact hle j hjS hlamj
  obtain ⟨μ, hμ, hμle⟩ := hpos_min Finset.univ
  set δ : ℝ := μ / ((l : ℝ) + 1)
  have hδ : 0 < δ := div_pos hμ (by positivity)
  refine ⟨δ, hδ, fun B hker hclose => le_antisymm ?_ hker⟩
  intro x hxB
  rw [LinearMap.mem_ker, Matrix.toLin'_apply] at hxB ⊢
  set c : Fin l → ℝ := fun j => b.repr (WithLp.toLp 2 x) j
  have hx_eq : x = ∑ j : Fin l, c j • e j := sum_repr_ofLp b x
  set d : Fin l → ℝ := fun j => if lam j = 0 then 0 else c j
  set a : Fin l → ℝ := ∑ j : Fin l, (if lam j = 0 then c j else 0) • e j
  set v : Fin l → ℝ := ∑ j : Fin l, d j • e j
  have hxv : x = a + v := by
    rw [hx_eq]
    simp only [a, v, d, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    by_cases hj : lam j = 0
    · simp [hj]
    · simp [hj]
  have ha_ker : a ∈ LinearMap.ker (Matrix.toLin' A) := by
    rw [LinearMap.mem_ker]
    simp only [a, map_sum, map_smul, Matrix.toLin'_apply]
    refine Finset.sum_eq_zero fun j _ => ?_
    by_cases hj : lam j = 0
    · rw [if_pos hj, he j, hj, zero_smul, smul_zero]
    · rw [if_neg hj, zero_smul]
  have hBa : B *ᵥ a = 0 := by
    have h := hker ha_ker
    rwa [LinearMap.mem_ker, Matrix.toLin'_apply] at h
  have hBv : B *ᵥ v = 0 := by
    have h : Matrix.toLin' B x = Matrix.toLin' B a + Matrix.toLin' B v := by
      rw [hxv, map_add]
    rw [Matrix.toLin'_apply, Matrix.toLin'_apply, Matrix.toLin'_apply, hxB, hBa, zero_add] at h
    exact h.symm
  have hAv : A *ᵥ v = ∑ j : Fin l, (lam j * d j) • e j := by
    rw [← Matrix.toLin'_apply]
    simp only [v, map_sum, map_smul, Matrix.toLin'_apply]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [he j, smul_smul, mul_comm]
  have hvv : v ⬝ᵥ v = ∑ j : Fin l, d j ^ 2 :=
    (dotProduct_sum_orthonormal b d d).trans (Finset.sum_congr rfl fun j _ => by ring)
  have hvAv : v ⬝ᵥ (A *ᵥ v) = ∑ j : Fin l, lam j * d j ^ 2 := by
    rw [hAv]
    exact (dotProduct_sum_orthonormal b d fun j => lam j * d j).trans (Finset.sum_congr rfl fun j _ => by ring)
  have hlower : μ * (v ⬝ᵥ v) ≤ v ⬝ᵥ (A *ᵥ v) := by
    rw [hvv, hvAv, Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    by_cases hj : lam j = 0
    · simp [d, hj]
    · have hpos : 0 < lam j := lt_of_le_of_ne (hlam j) (Ne.symm hj)
      exact mul_le_mul_of_nonneg_right (hμle j (Finset.mem_univ j) hpos) (sq_nonneg _)
  have hdiff : v ⬝ᵥ (A *ᵥ v) = ∑ p : Fin l, ∑ q : Fin l, v p * ((A p q - B p q) * v q) := by
    have h0 : v ⬝ᵥ (B *ᵥ v) = 0 := by simp [dotProduct, hBv]
    have hsub : v ⬝ᵥ (A *ᵥ v) = v ⬝ᵥ (A *ᵥ v) - v ⬝ᵥ (B *ᵥ v) := by linarith
    rw [hsub]
    simp only [dotProduct, Matrix.mulVec, Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => by ring
  have hsum_le : v ⬝ᵥ (A *ᵥ v) ≤ δ * (∑ p : Fin l, |v p|) ^ 2 := by
    rw [hdiff, sq, Finset.sum_mul_sum, Finset.mul_sum]
    refine Finset.sum_le_sum fun p _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun q _ => ?_
    have hab : |A p q - B p q| ≤ δ := by
      rw [abs_sub_comm]
      exact (hclose p q).le
    calc v p * ((A p q - B p q) * v q)
        ≤ |v p * ((A p q - B p q) * v q)| := le_abs_self _
      _ = |v p| * (|A p q - B p q| * |v q|) := by rw [abs_mul, abs_mul]
      _ ≤ |v p| * (δ * |v q|) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hab (abs_nonneg _)) (abs_nonneg _)
      _ = δ * (|v p| * |v q|) := by ring
  have hcs : (∑ p : Fin l, |v p|) ^ 2 ≤ (l : ℝ) * (v ⬝ᵥ v) := by
    have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun _ : Fin l => (1 : ℝ)) (fun p => |v p|)
    have h1 : (∑ p : Fin l, (1 : ℝ) * |v p|) = ∑ p : Fin l, |v p| := by simp
    have h2 : (∑ _ : Fin l, (1 : ℝ) ^ 2) = (l : ℝ) := by simp
    have h3 : (∑ p : Fin l, |v p| ^ 2) = v ⬝ᵥ v := by simp only [sq_abs, dotProduct, sq]
    rw [h1, h2, h3] at h
    exact h
  have hv_nonneg : 0 ≤ v ⬝ᵥ v := Finset.sum_nonneg fun p _ => mul_self_nonneg (v p)
  have hdl : δ * (l : ℝ) < μ := by
    have hl1 : (0 : ℝ) < (l : ℝ) + 1 := by positivity
    rw [show δ = μ / ((l : ℝ) + 1) from rfl, div_mul_eq_mul_div, div_lt_iff₀ hl1]
    nlinarith
  have hupper : v ⬝ᵥ (A *ᵥ v) ≤ δ * (l : ℝ) * (v ⬝ᵥ v) := by
    calc v ⬝ᵥ (A *ᵥ v) ≤ δ * (∑ p : Fin l, |v p|) ^ 2 := hsum_le
      _ ≤ δ * ((l : ℝ) * (v ⬝ᵥ v)) := mul_le_mul_of_nonneg_left hcs hδ.le
      _ = δ * (l : ℝ) * (v ⬝ᵥ v) := by ring
  have hvv0 : v ⬝ᵥ v = 0 := by nlinarith
  have hv0 : v = 0 := by
    funext p
    have hp := (Finset.sum_eq_zero_iff_of_nonneg fun q _ => mul_self_nonneg (v q)).1 hvv0 p (Finset.mem_univ p)
    exact mul_self_eq_zero.1 hp
  rw [hxv, hv0, add_zero, ← Matrix.toLin'_apply]
  exact LinearMap.mem_ker.1 ha_ker

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

/-- **Gram rank stability at rate n⁻ˢ**: P(ker K_n ≠ ker K*) ≤ C/nˢ, K_n = (1/n) Σ_i ψ(g_i)ψ(g_i)ᵀ, K* = E_μ_K ψψᵀ. -/
theorem netsor_measurable_gram_rank_stability_rate (hφm : ∀ a, Measurable (φ a)) (hφ : ∀ a, PolyBounded (φ a))
    {K l : ℕ} {ψ : Fin l → (Fin K → ℝ) → ℝ} (hψm : ∀ a, Measurable (ψ a)) (hψ : ∀ a, PolyBounded (ψ a)) (s : ℕ) :
    ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ n : ℕ, 1 ≤ n → matsLaw M n {Ws |
      LinearMap.ker (Matrix.toLin' (Matrix.of fun a b : Fin l =>
          (∑ i, ψ a (gvarsT mat tr σ φ n K Ws i) * ψ b (gvarsT mat tr σ φ n K Ws i)) / n))
        ≠ LinearMap.ker (Matrix.toLin' (Matrix.of fun a b : Fin l =>
          ∫ u, ψ a u * ψ b u ∂(limLaw mat tr σ φ 1 K)))} ≤ C / (n : ENNReal) ^ s := by
  classical
  set μ := limLaw mat tr σ φ 1 K
  set Kstar : Matrix (Fin l) (Fin l) ℝ := Matrix.of fun a b => ∫ u, ψ a u * ψ b u ∂μ
  set Kn : ∀ n, (Idx M n → ℝ) → Matrix (Fin l) (Fin l) ℝ := fun n Ws =>
    Matrix.of fun a b => (∑ i, ψ a (gvarsT mat tr σ φ n K Ws i) * ψ b (gvarsT mat tr σ φ n K Ws i)) / n
  have hint : ∀ a b : Fin l, Integrable (fun u => ψ a u * ψ b u) μ := fun a b =>
    (polyClass (mat := mat) (tr := tr) (σ := σ) (θ := 1) hφm hφ).integrable
      ((hψm a).mul (hψm b)) ((hψ a).mul (hψ b))
  have hquad : ∀ x : Fin l → ℝ, x ⬝ᵥ (Kstar *ᵥ x) = ∫ u, (∑ a, x a * ψ a u) ^ 2 ∂μ := fun x => by
    have hexp : ∀ u : Fin K → ℝ,
        (∑ a, x a * ψ a u) ^ 2 = ∑ a, ∑ b, (x a * x b) * (ψ a u * ψ b u) := fun u => by
      rw [sq, Finset.sum_mul_sum]
      exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring
    simp_rw [hexp]
    rw [integral_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ => (hint a b).const_mul _]
    simp only [dotProduct, Matrix.mulVec, Kstar, Matrix.of_apply, Finset.mul_sum]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [integral_finsetSum _ fun b _ => (hint a b).const_mul _]
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [integral_const_mul]
    ring
  have hKstar_psd : Kstar.PosSemidef := by
    refine Matrix.posSemidef_iff_dotProduct_mulVec.2 ⟨?_, fun x => ?_⟩
    · ext a b
      simp only [Matrix.conjTranspose_apply, Kstar, Matrix.of_apply, star_trivial]
      exact integral_congr_ae (Filter.Eventually.of_forall fun u => mul_comm (ψ b u) (ψ a u))
    · rw [star_trivial, hquad x]
      exact integral_nonneg fun _ => sq_nonneg _
  have hH : Kstar.IsHermitian := hKstar_psd.isHermitian
  set b := hH.eigenvectorBasis
  set lam := hH.eigenvalues
  set e : Fin l → Fin l → ℝ := fun j => WithLp.ofLp (b j)
  have he : ∀ j, Kstar *ᵥ e j = lam j • e j := fun j => by simpa [e, lam] using hH.mulVec_eigenvectorBasis j
  set f : (Fin K → ℝ) → ℝ := fun u =>
    ∑ j : Fin l, if lam j = 0 then (∑ a : Fin l, e j a * ψ a u) ^ 2 else 0
  have hf_nonneg : ∀ u, 0 ≤ f u := fun u => by
    dsimp only [f]
    refine Finset.sum_nonneg fun j _ => ?_
    split_ifs
    · exact sq_nonneg _
    · exact le_rfl
  have hterm_int : ∀ j : Fin l, Integrable (fun u => if lam j = 0 then (∑ a, e j a * ψ a u) ^ 2 else 0) μ := by
    intro j
    by_cases hj : lam j = 0
    · simp only [if_pos hj]
      have hexp : (fun u => (∑ a, e j a * ψ a u) ^ 2)
          = fun u => ∑ a, ∑ b, (e j a * e j b) * (ψ a u * ψ b u) := by
        funext u
        rw [sq, Finset.sum_mul_sum]
        exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring
      rw [hexp]
      exact integrable_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ => (hint a b).const_mul _
    · simp only [if_neg hj]
      exact integrable_zero _ _ _
  have hf_int0 : ∫ u, f u ∂μ = 0 := by
    rw [show ∫ u, f u ∂μ = ∑ j : Fin l, ∫ u, (if lam j = 0 then (∑ a, e j a * ψ a u) ^ 2 else 0) ∂μ from
      integral_finsetSum _ fun j _ => hterm_int j]
    refine Finset.sum_eq_zero fun j _ => ?_
    by_cases hj : lam j = 0
    · simp only [if_pos hj]
      rw [← hquad (e j), he j, hj, zero_smul]
      simp [dotProduct]
    · simp only [if_neg hj, integral_zero]
  have hf_ae : f =ᵐ[μ] 0 :=
    (integral_eq_zero_iff_of_nonneg hf_nonneg (integrable_finsetSum _ fun j _ => hterm_int j)).1 hf_int0
  have he_ker : ∀ (n : ℕ) (Ws : Idx M n → ℝ), (∀ i : Fin n, f (gvarsT mat tr σ φ n K Ws i) = 0) →
      ∀ j : Fin l, lam j = 0 → Matrix.toLin' (Kn n Ws) (e j) = 0 := by
    intro n Ws hzero j hj
    set g := gvarsT mat tr σ φ n K Ws
    have hvan : ∀ i : Fin n, ∑ b' : Fin l, e j b' * ψ b' (g i) = 0 := fun i => by
      have hterm0 : (if lam j = 0 then (∑ b' : Fin l, e j b' * ψ b' (g i)) ^ 2 else 0) = 0 := by
        refine (Finset.sum_eq_zero_iff_of_nonneg (f := fun k =>
          if lam k = 0 then (∑ b' : Fin l, e k b' * ψ b' (g i)) ^ 2 else 0) fun k _ => ?_).1
            (hzero i) j (Finset.mem_univ j)
        split_ifs
        · exact sq_nonneg _
        · exact le_rfl
      rw [if_pos hj] at hterm0
      exact (pow_eq_zero_iff two_ne_zero).1 hterm0
    rw [Matrix.toLin'_apply]
    funext a
    simp only [Matrix.mulVec, dotProduct, Kn, Matrix.of_apply, Pi.zero_apply]
    change ∑ b' : Fin l, (∑ i : Fin n, ψ a (g i) * ψ b' (g i)) / n * e j b' = 0
    calc ∑ b' : Fin l, (∑ i : Fin n, ψ a (g i) * ψ b' (g i)) / n * e j b'
        = (∑ i : Fin n, ψ a (g i) * ∑ b' : Fin l, e j b' * ψ b' (g i)) / n := by
          simp only [div_mul_eq_mul_div, ← Finset.sum_div]
          congr 1
          simp only [Finset.sum_mul, Finset.mul_sum]
          rw [Finset.sum_comm]
          exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun b' _ => by ring
      _ = 0 := by simp [hvan]
  obtain ⟨δ, hδ, hclose⟩ := gram_ker_eq_of_close hKstar_psd
  set bad0 : ∀ n, Set (Idx M n → ℝ) := fun n => {Ws | ∃ i : Fin n, f (gvarsT mat tr σ φ n K Ws i) ≠ 0}
  set badE : Fin l × Fin l → ∀ n, Set (Idx M n → ℝ) := fun p n =>
    {Ws | δ ≤ |(∑ i, ψ p.1 (gvarsT mat tr σ φ n K Ws i) * ψ p.2 (gvarsT mat tr σ φ n K Ws i)) / n
      - ∫ u, ψ p.1 u * ψ p.2 u ∂μ|}
  set bad : ∀ n, Set (Idx M n → ℝ) := fun n =>
    {Ws | LinearMap.ker (Matrix.toLin' (Kn n Ws)) ≠ LinearMap.ker (Matrix.toLin' Kstar)}
  have hsub : ∀ n, bad n ⊆ bad0 n ∪ ⋃ p ∈ (Finset.univ : Finset (Fin l × Fin l)), badE p n := by
    intro n Ws hWs
    by_cases h0 : Ws ∈ bad0 n
    · exact Or.inl h0
    · by_cases h1 : ∃ p : Fin l × Fin l, Ws ∈ badE p n
      · obtain ⟨p, hp⟩ := h1
        exact Or.inr (Set.mem_iUnion₂.2 ⟨p, Finset.mem_univ p, hp⟩)
      · exfalso
        have hzero : ∀ i : Fin n, f (gvarsT mat tr σ φ n K Ws i) = 0 := fun i => by
          by_contra hi
          exact h0 ⟨i, hi⟩
        have hker : LinearMap.ker (Matrix.toLin' Kstar) ≤ LinearMap.ker (Matrix.toLin' (Kn n Ws)) :=
          ker_le_of_zero_eigenvectors hH fun j hj => he_ker n Ws hzero j hj
        have hlt : ∀ a b' : Fin l, |Kn n Ws a b' - Kstar a b'| < δ := fun a b' => by
          by_contra hge
          exact h1 ⟨(a, b'), by simpa [badE, Kn, Kstar] using not_lt.1 hge⟩
        exact hWs (hclose (Kn n Ws) hker hlt)
  have hmeas_le : ∀ n, matsLaw M n (bad n)
      ≤ matsLaw M n (bad0 n) + ∑ p : Fin l × Fin l, matsLaw M n (badE p n) := fun n =>
    (measure_mono (hsub n)).trans ((measure_union_le _ _).trans
      (add_le_add le_rfl (measure_biUnion_finset_le Finset.univ fun p => badE p n)))
  have hrate0 : Rate.FastRate fun n => matsLaw M n (bad0 n) := fun r => by
    obtain ⟨C, hC, h⟩ := netsor_measurable_zero_stability (mat := mat) (tr := tr) (σ := σ) hφm hφ K r
    exact ⟨C, hC, h f hf_ae⟩
  have hrateE : ∀ p : Fin l × Fin l, Rate.FastRate fun n => matsLaw M n (badE p n) := fun p =>
    netsor_measurable_master_rate (mat := mat) (tr := tr) (σ := σ) hφm hφ
      ((hψm p.1).mul (hψm p.2)) ((hψ p.1).mul (hψ p.2)) hδ
  have hrate : Rate.FastRate fun n => matsLaw M n (bad n) :=
    Rate.FastRate.mono (fun n _ => hmeas_le n)
      (hrate0.add (Rate.FastRate.finset_sum Finset.univ fun p _ => hrateE p))
  exact hrate s

/-- **Gram rank stability, a.s.**: under any coupling, ker K_n = ker K* for all large n. -/
theorem netsor_measurable_gram_rank_stability (hφm : ∀ a, Measurable (φ a)) (hφ : ∀ a, PolyBounded (φ a))
    {K l : ℕ} {ψ : Fin l → (Fin K → ℝ) → ℝ} (hψm : ∀ a, Measurable (ψ a)) (hψ : ∀ a, PolyBounded (ψ a))
    {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ) (hW : ∀ n, Measurable (W n))
    (hlaw : ∀ n, P.map (W n) = matsLaw M n) :
    ∀ᵐ ω ∂P, ∀ᶠ n in Filter.atTop,
      LinearMap.ker (Matrix.toLin' (Matrix.of fun a b : Fin l =>
          (∑ i, ψ a (gvarsT mat tr σ φ n K (W n ω) i) * ψ b (gvarsT mat tr σ φ n K (W n ω) i)) / n))
        = LinearMap.ker (Matrix.toLin' (Matrix.of fun a b : Fin l =>
          ∫ u, ψ a u * ψ b u ∂(limLaw mat tr σ φ 1 K))) := by
  set bad : ∀ n, Set (Idx M n → ℝ) := fun n => {Ws |
    LinearMap.ker (Matrix.toLin' (Matrix.of fun a b : Fin l =>
        (∑ i, ψ a (gvarsT mat tr σ φ n K Ws i) * ψ b (gvarsT mat tr σ φ n K Ws i)) / n))
      ≠ LinearMap.ker (Matrix.toLin' (Matrix.of fun a b : Fin l =>
        ∫ u, ψ a u * ψ b u ∂(limLaw mat tr σ φ 1 K)))}
  have hrate : Rate.InvSqRate fun n => matsLaw M n (bad n) :=
    netsor_measurable_gram_rank_stability_rate (mat := mat) (tr := tr) (σ := σ) hφm hφ hψm hψ 2
  have hsum : ∑' n, matsLaw M n (bad n) ≠ ⊤ := Rate.invSq_summable (fun _ => prob_le_one) hrate
  filter_upwards [ProgramsAS.ae_eventually_of_summable (μ := fun n => matsLaw M n) (A := bad) hsum P W hW hlaw]
    with ω hω
  filter_upwards [hω] with n hn
  by_contra hne
  exact hn hne

end TensorEngine.Programs.Measurable
```

### External lemmas used and where verified

#### Repo lemmas
- `prefixInvariant_all` — [RateSucc.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/RateSucc.lean#L169)
- `PrefixInvariant.event`, `PrefixEvent` — [Invariant.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/Invariant.lean#L30-L38)
- `RestrictedAC` — [ZeroInnovation.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/ZeroInnovation.lean#L24-L25)
- `squareDesign`, `Design.Rate`, `Design.RateAt` — [Design.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/Design.lean#L101-L150)
- `polyClass` — [PolyClass.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/PolyClass.lean#L36)
- `TestClass.integrable` — [TestClass.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/TestClass.lean#L69)
- `PolyBounded.mul` — [Moments.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/Moments.lean#L46)
- `rowX`, `meas_rowX`, `limLaw` — [Limit.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/Limit.lean#L25-L92)
- `gvarsT_eq_rowX`, `netsor_measurable_master_rate` — [Master.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/Master.lean#L27-L60)
- `measurable_gvarsT` — [ResampleTLaw.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Transpose/ResampleTLaw.lean#L188) (also used in [Master.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/Master.lean#L49))
- `GenX.resampleGen_law`, `GenX.measurable_resGen` — [LawG.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/General/X/LawG.lean#L310-L462)
- `Limits.weightLaw` — [Defs.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Limits/Defs.lean#L21)
- `IsProbabilityMeasure (matsLaw M n)` — [Gauss.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Gauss.lean#L29)
- `Rate.FastRate`, `Rate.FastRate.mono`, `Rate.FastRate.add`, `Rate.FastRate.finset_sum` — [Fast.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Rate/Fast.lean#L14-L33)
- `Rate.InvSqRate` — [Defs.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Rate/Defs.lean#L39)
- `Rate.invSq_summable` — [Ideal.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Rate/Ideal.lean#L155) (used in [ProgramsMeasurable.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/ProgramsMeasurable.lean#L24))
- `ProgramsAS.ae_eventually_of_summable` — [Coupling.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/ProgramsAS/Coupling.lean#L24)
- `netsor_measurable_zero_stability` — [RankStability.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/RankStability.lean#L20)

#### Mathlib lemmas (verified against compiling repo files)
- `toMeasurable`, `measurableSet_toMeasurable`, `measure_toMeasurable`, `subset_toMeasurable` — [OuterNG/Master.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/OuterNG/Master.lean#L468-L489), [Standard.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/TP4Class/Analytic/Standard.lean#L226-L234)
- `ae_iff`, `measure_iUnion_null_iff`, `Set.mem_inter_iff`, `Set.mem_preimage`, `Set.mem_iUnion` — [ZeroInnovation.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/ZeroInnovation.lean#L33-L37)
- `MeasurableSet.iUnion`, `measurable_pi_apply` — [Jacobian.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/TPCor/RMT/Jacobian.lean#L371), [EventSucc.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/EventSucc.lean#L154)
- `Measurable.mul` — [Limit.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/Limit.lean#L34)
- `Measure.map_apply`, `Filter.eventually_top` — [Master.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/Master.lean#L40-L51)
- `measure_mono`, `measure_union_le`, `add_le_add` — [RateSucc.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/RateSucc.lean#L109-L112)
- `measure_biUnion_finset_le` — [RectOpNorm.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Composition3/RectOpNorm.lean#L202)
- `Set.mem_iUnion₂` — [Coupling.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/ProgramsAS/Coupling.lean#L66)
- `prob_le_one` — [ProgramsMeasurable.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/ProgramsMeasurable.lean#L24)
- `Filter.Eventually.of_forall`, `integral_nonneg` — [Invariant.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/Invariant.lean#L47-L77)
- `integral_finsetSum`, `integrable_finsetSum`, `Integrable.const_mul`, `integral_const_mul`, `Finset.sum_mul_sum` — [Ref.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Univ/Layered/Ref.lean#L36-L43), [BPLike.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Initial/BPLike.lean#L267-L270)
- `integrable_zero` — [SupportGram.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/AdamNet/SupportGram.lean#L264)
- `integral_eq_zero_iff_of_nonneg`, `integral_congr_ae`, `integral_zero`, `pow_eq_zero_iff`, `two_ne_zero` — [ACZero.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/ACZero.lean#L28-L38)
- `Matrix.posSemidef_iff_dotProduct_mulVec`, `Matrix.conjTranspose_apply`, `Matrix.of_apply`, `Matrix.mulVec` — [NetsorCLT.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/CLT/NetsorCLT.lean#L137-L143), [GramPositive.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/CLT/GramPositive.lean#L20)
- `Matrix.PosSemidef.isHermitian`, `Matrix.PosSemidef.dotProduct_mulVec_nonneg` — [GramPositive.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/CLT/GramPositive.lean#L23), [FlowSign.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/FlowSign.lean#L20)
- `Matrix.IsHermitian.eigenvectorBasis`, `Matrix.IsHermitian.eigenvalues`, `Matrix.IsHermitian.mulVec_eigenvectorBasis`, `OrthonormalBasis.repr`, `OrthonormalBasis.orthonormal` — [ProjLaw.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/TransposeBounds/ProjLaw.lean#L72-L98), [AdamStep.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Training/AdamStep.lean#L199-L226), [Sqrt.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/RatesPair/Sqrt.lean#L66-L68)
- `OrthonormalBasis.sum_repr` — [IdentifyLemmas.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/VardimReal/IdentifyLemmas.lean#L205)
- `orthonormal_iff_ite` — [Orth.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Univ/Haar/Orth.lean#L97)
- `PiLp.inner_apply`, `RCLike.inner_apply`, `conj_trivial` — [SmoothStar.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/SmoothStar.lean#L45-L46)
- `WithLp.ofLp_toLp`, `WithLp.ofLp_sum`, `WithLp.ofLp_smul` — [Haar/Coupling.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Univ/Haar/Coupling.lean#L65), [GramStep.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/CLT/GramStep.lean#L379-L380)
- `LinearMap.mem_ker`, `Matrix.toLin'_apply`, `map_sum`, `map_smul`, `map_add` — [IdentifyLemmas.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/VardimReal/IdentifyLemmas.lean#L64-L70), [GaussRows.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Blocks/GaussRows.lean#L60), [Gauss.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Gauss.lean#L85-L87)
- `dotProduct`, `dotProduct_smul`, `star_trivial`, `smul_eq_mul`, `smul_smul`, `zero_smul`, `smul_zero` — [Sqrt.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/RatesPair/Sqrt.lean#L92-L95), [FlowSign.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/FlowSign.lean#L21)
- `Finset.sum_mul_sq_le_sq_mul_sq` — [AdamSde.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/AdamSde.lean#L282)
- `Finset.sum_eq_zero_iff_of_nonneg`, `mul_self_nonneg`, `mul_self_eq_zero` — [PivotVanish.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/AttentionAdam/PivotVanish.lean#L66)
- `Finset.sum_ite_eq`, `Finset.sum_div`, `Finset.sum_mul`, `Finset.mul_sum`, `Finset.sum_comm`, `Finset.sum_add_distrib`, `Finset.sum_sub_distrib`, `Finset.sum_congr`, `Finset.sum_eq_zero`, `Finset.sum_le_sum`, `Finset.sum_nonneg`, `Finset.sum_apply`, `Finset.induction_on`, `Finset.mem_insert`, `Finset.mem_univ` — [Kernel.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Kernel.lean#L59-L65), [Design.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/Design.lean#L35-L52), [Exec.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/AttentionAdam/Exec.lean#L88)
- `div_mul_eq_mul_div`, `div_lt_iff₀`, `abs_sub_comm`, `abs_mul`, `le_abs_self`, `abs_nonneg`, `sq`, `sq_abs`, `sq_nonneg`, `div_pos`, `lt_min`, `min_le_left`, `min_le_right`, `lt_of_le_of_ne`, `mul_le_mul_of_nonneg_left`, `mul_le_mul_of_nonneg_right`, `le_antisymm`, `mul_eq_zero`, `not_lt`, `if_pos`, `if_neg`, `mul_ite`, `ite_mul`, `one_mul`, `zero_mul`, `ite_true`, `one_pos`, `zero_add`, `add_zero`, `mul_one`, `mul_comm` — [Elementwise.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Elementwise.lean#L434-L908), [Design.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/Design.lean), [Moments.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/Moments.lean).

### Steps to watch when compiling with Lake
1. [GramStability.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/GramStability.lean#L19-L22) (`orthonormal_dotProduct`): `simp only [PiLp.inner_apply, RCLike.inner_apply, conj_trivial] at h` leaves `b k i * b j i` (via `DFunLike`/coercion) whereas `rw [dotProduct]` leaves `WithLp.ofLp (b j) i * WithLp.ofLp (b k) i`; these are definitionally equal, so `.trans h` should succeed, though `simpa [dotProduct, PiLp.inner_apply, RCLike.inner_apply, conj_trivial, mul_comm]` is an easy fallback if needed.
2. [GramStability.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/GramStability.lean#L25-L29) (`sum_repr_ofLp`): relies on `WithLp.ofLp_toLp`, `WithLp.ofLp_sum`, `WithLp.ofLp_smul` rewriting `congrArg WithLp.ofLp (b.sum_repr (WithLp.toLp 2 x))` in one `simp only`; all three lemmas are verified in `Programs/Univ/Haar/Coupling.lean` and `CLT/GramStep.lean`.
3. [GramStability.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/GramStability.lean#L298-L301) (`he_ker`): `change ∑ b' : Fin l, (∑ i : Fin n, ψ a (g i) * ψ b' (g i)) / n * e j b' = 0` assumes `simp only [Matrix.mulVec, dotProduct, Kn, Matrix.of_apply, Pi.zero_apply]` expands `(Kn n Ws *ᵥ e j) a = 0` into that exact shape (and `Kn` contains `gvarsT ...` which is defeq to `g`).
4. [RankStability.lean](file:///C:/Users/ASUS/.ccpool/worktrees/1d891bf9/formal/TensorEngine/Proofs/Programs/Measurable/RankStability.lean#L29) (`hB0`): `(measure_toMeasurable _).trans (ae_iff.1 hf)` relies on `B` unfolding definitionally to `toMeasurable _ {u | f u ≠ 0}` and `ae_iff.1 hf` matching `{u | f u ≠ 0}` (as in `ZeroInnovation.lean:37`).
