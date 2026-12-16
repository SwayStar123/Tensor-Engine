/- A repeated use of a class (one earlier use `s`, e.g. a matrix's G-var at the next SGD step): with a zero limit pivot
   its input is a.e. a multiple of the earlier use's, so is its limit G-var at every later stage (the Ż coefficients
   cancel), and its G-var has a positive mean square whenever its input does. At T = 2 (`Prog.train`) a step-1 G-var's
   class has exactly this shape: its frozen term is positive iff its step-1 input's mean square is. -/
import TensorEngine.Proofs.Core.NetsorRowGrowth

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Finset

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {K : ℕ}

/-- An input read from the limit row at a stage before the horizon has polynomial growth. -/
theorem pb_inp_star (hφ : PhiPB mat tr σ φ ψ K) {k : ℕ} (hk : k < K) (a : ℕ) :
    PB fun ξ => inpM σ φ (thetaStarG mat tr σ φ ψ K k) k a (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ) := by
  unfold inpM
  by_cases ha : a ≤ k
  · simp only [dif_pos ha]
    have hm : (fun b : Fin a => pg (thetaStarG mat tr σ φ ψ K k) 4 b b) =
        fun b : Fin a => momStar mat tr σ φ ψ K b :=
      funext fun b => pg_star4_eq mat tr σ φ ψ (b.isLt.trans_le ha)
    rw [hm]
    exact (PB.const _).mul (PB.comp_pb (hφ a (ha.trans_lt hk)) fun c =>
      pb_stG_star mat tr σ φ ψ hφ k hk.le (Fin.castLE ha c) 0)
  · simp only [dif_neg ha]
    exact PB.const 0

/-- The second moment of `f - c g` from the three moments of `f` and `g`. -/
theorem integral_sub_sq {a : ℕ} {f g : (Fin a → ℝ) → ℝ} (hf : PB f) (hg : PB g) (c : ℝ) :
    ∫ ξ, (f ξ - c * g ξ) * (f ξ - c * g ξ) ∂(stdPi a) =
      ∫ ξ, f ξ * f ξ ∂(stdPi a) - 2 * c * ∫ ξ, f ξ * g ξ ∂(stdPi a) + c ^ 2 * ∫ ξ, g ξ * g ξ ∂(stdPi a) := by
  have e : (fun ξ => (f ξ - c * g ξ) * (f ξ - c * g ξ)) =
      fun ξ => f ξ * f ξ - (2 * c) * (f ξ * g ξ) + c ^ 2 * (g ξ * g ξ) := by
    funext ξ
    ring
  rw [e, integral_add (f := fun ξ => f ξ * f ξ - 2 * c * (f ξ * g ξ)) (g := fun ξ => c ^ 2 * (g ξ * g ξ))
    ((hf.integrable_mul hf).sub ((hf.integrable_mul hg).const_mul _)) ((hg.integrable_mul hg).const_mul _),
    integral_sub (f := fun ξ => f ξ * f ξ) (g := fun ξ => 2 * c * (f ξ * g ξ)) (hf.integrable_mul hf)
      ((hf.integrable_mul hg).const_mul _), integral_const_mul, integral_const_mul]

variable {mat tr σ φ ψ}

/-- **A repeated use with a zero pivot repeats the earlier use.** Instruction `k`'s class has exactly one earlier use
    `s`, whose limit pivot is nonzero; if `k`'s limit pivot is zero, then at every later stage its limit G-var is a fixed
    multiple of `s`'s (`c = Γ_ks / Γ_ss`): its input is a.e. that multiple of `s`'s, and the Ż coefficients cancel. -/
theorem zG_repeat (hφ : PhiPB mat tr σ φ ψ K) {s k m : ℕ} (hsk : s < k) (hkm : k < m) (hmK : m ≤ K)
    (hcls : cls mat tr s = cls mat tr k) (hone : ∀ t < k, cls mat tr t = cls mat tr k → t = s)
    (hs : cholRec (cls mat tr) (gramG mat tr σ φ s (thetaStarG mat tr σ φ ψ K s)) s s ≠ 0)
    (hk0 : cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k = 0) :
    ∃ c : ℝ, gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) k k ≤
        c * gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) k s ∧
      c * gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) s s = gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) k s ∧
      ∀ ξ, zG mat tr σ φ m (thetaStarG mat tr σ φ ψ K m) ξ ⟨k, hkm⟩ =
        c * zG mat tr σ φ m (thetaStarG mat tr σ φ ψ K m) ξ ⟨s, hsk.trans hkm⟩ := by
  have hkK : k < K := hkm.trans_le hmK
  set θk := thetaStarG mat tr σ φ ψ K k with hθk
  set θm := thetaStarG mat tr σ φ ψ K m with hθm
  set Γ := gramG mat tr σ φ k θk with hΓ
  set x : ℕ → (Fin k → ℝ) → ℝ := fun a ξ => inpM σ φ θk k a (zG mat tr σ φ k θk ξ) with hx
  have hxpb : ∀ a, PB (x a) := fun a => pb_inp_star mat tr σ φ ψ hφ hkK a
  have hΓx : ∀ a b, Γ a b = ∫ ξ, x a ξ * x b ξ ∂(stdPi k) := fun a b => rfl
  -- the earlier use is its class's first: its pivot is the root of its Gram entry, the same at stage k and stage s
  have hfirst : ∀ t < s, cls mat tr t ≠ cls mat tr s := fun t ht h =>
    absurd (hone t (ht.trans hsk) (h.trans hcls)) ht.ne
  have hΓs : Γ s s = gramG mat tr σ φ s (thetaStarG mat tr σ φ ψ K s) s s :=
    gramGM_stage_of_meas mat tr σ hsk.le le_rfl le_rfl fun i hi =>
      ((pb_inp_star mat tr σ φ ψ hφ (hi.trans hkK) s).mul (pb_inp_star mat tr σ φ ψ hφ (hi.trans hkK) s)).1
  have hπs : cholRec (cls mat tr) Γ s s = cholRec (cls mat tr) (gramG mat tr σ φ s (thetaStarG mat tr σ φ ψ K s)) s s
      := by
    rw [cholRec_first _ _ hfirst, cholRec_first _ _ hfirst, hΓs]
  set π := cholRec (cls mat tr) Γ s s with hπ
  have hπ0 : π ≠ 0 := hπs ▸ hs
  have hπsq : π ^ 2 = Γ s s := by
    rw [hπ, cholRec_first _ _ hfirst, Real.sq_sqrt]
    by_contra hneg
    exact hπ0 (by rw [hπ, cholRec_first _ _ hfirst, Real.sqrt_eq_zero'.2 (le_of_lt (not_le.1 hneg))])
  set L := cholRec (cls mat tr) Γ k s with hL
  have hLeq : L = Γ k s / π := by
    rw [hL, cholRec_lt_same _ _ hsk hcls]
    rw [Finset.sum_eq_zero fun (t : Fin s) _ => if_neg fun h => hfirst t t.isLt (h.trans hcls.symm), sub_zero]
  have hkk : Γ k k - L ^ 2 ≤ 0 := by
    have h := hk0
    rw [cholRec_diag] at h
    have hsum : (∑ t : Fin k, if cls mat tr t = cls mat tr k then cholRec (cls mat tr) Γ k t ^ 2 else 0) = L ^ 2 := by
      rw [Finset.sum_eq_single ⟨s, hsk⟩ (fun t _ ht => if_neg fun h => ht (Fin.ext (hone t t.isLt h)))
        (fun h => absurd (Finset.mem_univ _) h), if_pos hcls]
    rw [hsum] at h
    exact Real.sqrt_eq_zero'.1 h
  -- the input of k is a.e. c times the input of s
  set c := Γ k s / Γ s s with hc
  have hcL : L / π = c := by
    rw [hLeq, hc, ← hπsq]
    field_simp
  have hae : x k =ᵐ[stdPi k] fun ξ => c * x s ξ := by
    have hint : ∫ ξ, (x k ξ - c * x s ξ) * (x k ξ - c * x s ξ) ∂(stdPi k) = 0 := by
      refine le_antisymm ?_ (integral_nonneg fun ξ => mul_self_nonneg _)
      rw [integral_sub_sq (hxpb k) (hxpb s), ← hΓx, ← hΓx, ← hΓx]
      have hL2 : L ^ 2 = Γ k s ^ 2 / Γ s s := by
        rw [hLeq, div_pow, hπsq]
      have : Γ k k - 2 * c * Γ k s + c ^ 2 * Γ s s = Γ k k - L ^ 2 := by
        rw [hL2, hc, ← hπsq]
        field_simp
        ring
      linarith
    have h0 := (integral_eq_zero_iff_of_nonneg (fun ξ => mul_self_nonneg (x k ξ - c * x s ξ))
      (((hxpb k).sub ((PB.const c).mul (hxpb s))).integrable_mul ((hxpb k).sub ((PB.const c).mul (hxpb s))))).1 hint
    filter_upwards [h0] with ξ hξ
    exact sub_eq_zero.1 (mul_self_eq_zero.1 hξ)
  -- the Ż coefficients of k vanish
  have hlam : pg θk 3 s s = π⁻¹ := by
    rw [pg_star_own_inv mat tr σ ψ hsk ⟨k, Finset.mem_Ioo.2 ⟨hsk, hkK⟩, ((cls_eq_iff mat tr).1 hcls).1.symm⟩, hπs]
  have hdir : ∀ ξ, sg (stG mat tr σ φ k θk ξ) 1 s = π⁻¹ * x s ξ := fun ξ => by
    rw [sg_dir_rec mat tr σ φ hsk θk ξ, hlam,
      Finset.sum_eq_zero fun (t : Fin s) _ => if_neg (hfirst t t.isLt), sub_zero]
  have hcoef : ∀ t < k, pg θm 2 k t = 0 := by
    intro t htk
    rw [pg_star_new mat tr σ ψ hkm (htk.trans (Nat.lt_succ_self k))]
    show (if cls mat tr t = oppClass mat tr k then _ else 0) = 0
    split_ifs
    · rw [Finset.sum_eq_single ⟨s, hsk⟩ (fun u _ hu => if_neg fun h => hu (Fin.ext (hone u u.isLt h)))
        (fun h => absurd (Finset.mem_univ _) h), if_pos hcls]
      set a : (Fin k → ℝ) → ℝ := fun ξ => aRow mat tr θk (stG mat tr σ φ k θk ξ) (eg ξ) t
      have h1 : ∫ ξ, a ξ * inpM σ φ θk k k (zG mat tr σ φ k θk ξ) ∂(stdPi k) =
          c * ∫ ξ, a ξ * x s ξ ∂(stdPi k) := by
        rw [← integral_const_mul]
        refine integral_congr_ae ?_
        filter_upwards [hae] with ξ hξ
        show a ξ * x k ξ = _
        rw [hξ]
        ring
      have h2 : ∫ ξ, a ξ * sg (stG mat tr σ φ k θk ξ) 1 s ∂(stdPi k) = π⁻¹ * ∫ ξ, a ξ * x s ξ ∂(stdPi k) := by
        rw [← integral_const_mul]
        refine integral_congr_ae (ae_of_all _ fun ξ => ?_)
        simp only [hdir ξ]
        ring
      rw [h1, h2, ← hΓ, ← hL, ← hcL]
      field_simp
      ring
    · rfl
  -- so k's G-var is L λ_s times the revealed column of s, which is s's G-var
  have hrow : ∀ ξ, zG mat tr σ φ m θm ξ ⟨k, hkm⟩ = c * zG mat tr σ φ m θm ξ ⟨s, hsk.trans hkm⟩ := by
    intro ξ
    have hLm : pg θm 0 k s = L := pg_star_own_chol mat tr σ ψ hkm hsk.le
    have hkm0 : pg θm 0 k k = 0 := (pg_star_own_chol mat tr σ ψ hkm le_rfl).trans hk0
    have hlm : pg θm 3 s s = π⁻¹ := by
      rw [pg_star_own_inv mat tr σ ψ (hsk.trans hkm) ⟨k, Finset.mem_Ioo.2 ⟨hsk, hkK⟩,
        ((cls_eq_iff mat tr).1 hcls).1.symm⟩, hπs]
    rw [zG_rec mat tr σ φ hkm θm ξ, zG_rec mat tr σ φ (hsk.trans hkm) θm ξ,
      Finset.sum_eq_single ⟨s, hsk⟩ (fun u _ hu => if_neg fun h => hu (Fin.ext (hone u u.isLt h)))
        (fun h => absurd (Finset.mem_univ _) h), if_pos hcls,
      Finset.sum_eq_zero fun t _ => by rw [hcoef t t.isLt, zero_mul, ite_self],
      Finset.sum_eq_zero fun (u : Fin s) _ => if_neg (hfirst u u.isLt), hkm0, hLm]
    simp only [gamRow, hlm, zero_mul, add_zero, zero_add]
    rw [← hcL]
    have hopp : oppClass mat tr s = oppClass mat tr k := by
      simp only [oppClass, ((cls_eq_iff mat tr).1 hcls).1, ((cls_eq_iff mat tr).1 hcls).2]
    simp only [hopp]
    field_simp
  refine ⟨c, ?_, by rw [hc, div_mul_cancel₀ _ (hπsq ▸ pow_ne_zero 2 hπ0)], hrow⟩
  have : c * Γ k s = L ^ 2 := by
    rw [hLeq, div_pow, hπsq, hc]
    ring
  rw [this]
  linarith

/-- **A repeated use's G-var has a positive mean square whenever its input does**, at every later stage: a nonzero
    pivot leads in its own coordinate, a zero one repeats the earlier use with a nonzero factor. -/
theorem zG_repeat_sq_pos (hφ : PhiPB mat tr σ φ ψ K) {s k m : ℕ} (hsk : s < k) (hkm : k < m)
    (hmK : m ≤ K) (hcls : cls mat tr s = cls mat tr k) (hone : ∀ t < k, cls mat tr t = cls mat tr k → t = s)
    (hs : cholRec (cls mat tr) (gramG mat tr σ φ s (thetaStarG mat tr σ φ ψ K s)) s s ≠ 0)
    (hx : 0 < gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) k k) {c : ℝ} (hc : c ≠ 0) :
    0 < ∫ ξ, (c * zG mat tr σ φ m (thetaStarG mat tr σ φ ψ K m) ξ ⟨k, hkm⟩) *
      (c * zG mat tr σ φ m (thetaStarG mat tr σ φ ψ K m) ξ ⟨k, hkm⟩) ∂(stdPi m) := by
  by_cases hk0 : cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k = 0
  · obtain ⟨c', hle, -, hrow⟩ := zG_repeat hφ hsk hkm hmK hcls hone hs hk0
    have hc' : c' ≠ 0 := by
      rintro rfl
      linarith
    have hl := zG_lead mat tr σ φ ψ hφ hmK ⟨s, hsk.trans hkm⟩
      ((pg_star_own_chol mat tr σ ψ (hsk.trans hkm) le_rfl).trans_ne hs)
    have := TensorEngine.Core.Netsor.Lead.sq_pos hl (mul_ne_zero hc hc')
    simpa only [hrow, mul_assoc] using this
  · exact TensorEngine.Core.Netsor.Lead.sq_pos (zG_lead mat tr σ φ ψ hφ hmK ⟨k, hkm⟩
      ((pg_star_own_chol mat tr σ ψ hkm le_rfl).trans_ne hk0)) hc


/-- **A repeated use whose input is no multiple of its class's earlier use's has a nonzero pivot** (the contrapositive
    of `zG_repeat` on inputs). -/
theorem pivot_ne_of_indep (hφ : PhiPB mat tr σ φ ψ K) {s k : ℕ} (hsk : s < k) (hkK : k < K)
    (hcls : cls mat tr s = cls mat tr k) (hone : ∀ t < k, cls mat tr t = cls mat tr k → t = s)
    (hs : cholRec (cls mat tr) (gramG mat tr σ φ s (thetaStarG mat tr σ φ ψ K s)) s s ≠ 0)
    (hx : ∀ c : ℝ, ¬ (fun ξ => inpM σ φ (thetaStarG mat tr σ φ ψ K k) k k
      (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ)) =ᵐ[stdPi k]
        fun ξ => c * inpM σ φ (thetaStarG mat tr σ φ ψ K k) k s (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ)) :
    cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k ≠ 0 := by
  intro hk0
  obtain ⟨c, hle, hcs, -⟩ := zG_repeat hφ hsk hkK le_rfl hcls hone hs hk0
  refine hx c ?_
  set x : ℕ → (Fin k → ℝ) → ℝ := fun a ξ => inpM σ φ (thetaStarG mat tr σ φ ψ K k) k a
    (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ) with hxd
  have hxpb : ∀ a, PB (x a) := fun a => pb_inp_star mat tr σ φ ψ hφ hkK a
  have hint : ∫ ξ, (x k ξ - c * x s ξ) * (x k ξ - c * x s ξ) ∂(stdPi k) = 0 := by
    refine le_antisymm ?_ (integral_nonneg fun ξ => mul_self_nonneg _)
    rw [integral_sub_sq (hxpb k) (hxpb s)]
    have h2 : c ^ 2 * gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) s s =
        c * gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) k s := by
      rw [← hcs]
      ring
    change gramG mat tr σ φ k _ k k - 2 * c * gramG mat tr σ φ k _ k s + c ^ 2 * gramG mat tr σ φ k _ s s ≤ 0
    linarith
  have h0 := (integral_eq_zero_iff_of_nonneg (fun ξ => mul_self_nonneg (x k ξ - c * x s ξ))
    (((hxpb k).sub ((PB.const c).mul (hxpb s))).integrable_mul ((hxpb k).sub ((PB.const c).mul (hxpb s))))).1 hint
  filter_upwards [h0] with ξ hξ
  exact sub_eq_zero.1 (mul_self_eq_zero.1 hξ)

end TensorEngine.Programs.GenX.NonSmooth
