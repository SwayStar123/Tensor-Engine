/- The kernel jet is measurable and absolutely continuous along every axis: differentiation under the integral. -/
import TensorEngine.Proofs.DyckTracking.HermiteShift
import TensorEngine.Proofs.DyckTracking.KerJet

open MeasureTheory Set Filter Real

noncomputable section

namespace TensorEngine.DyckTracking

variable {p : ℕ}

/-- Measurability of the kernel jet in the family and the parameter. -/
theorem kerJ_meas {Ω : Type} [MeasurableSpace Ω] (n : ℕ) {G : Ω → ℝ → Jet p} {M S : Ω → Jet p}
    (hG : JM fun w : Ω × ℝ => G w.1 w.2) (hM : JM M) (hS : JM S) :
    JM fun w => kerJ n (G w) (M w) (S w) := by
  induction p generalizing Ω n with
  | zero =>
    intro a
    change Measurable fun z : Ω × Param 0 => ∫ y, G z.1 y a z.2 * hn n (M z.1 a z.2) (S z.1 a z.2) y
    have h1 : Measurable fun z : (Ω × Param 0) × ℝ => G z.1.1 z.2 a z.1.2 :=
      (hG a).comp (((measurable_fst.comp measurable_fst).prodMk measurable_snd).prodMk
        (measurable_snd.comp measurable_fst))
    have h2 : Measurable fun z : (Ω × Param 0) × ℝ => M z.1.1 a z.1.2 := (hM a).comp measurable_fst
    have h3 : Measurable fun z : (Ω × Param 0) × ℝ => S z.1.1 a z.1.2 := (hS a).comp measurable_fst
    exact (StronglyMeasurable.integral_prod_right' (f := fun z : (Ω × Param 0) × ℝ =>
      G z.1.1 z.2 a z.1.2 * hn n (M z.1.1 a z.1.2) (S z.1.1 a z.1.2) z.2)
      (h1.mul ((measurable_hn n).comp (h2.prodMk (h3.prodMk measurable_snd)))).stronglyMeasurable).measurable
  | succ p ih =>
    refine JM.of_slice fun b => ?_
    have hGc (c : Bool) : JM fun v : (Ω × ℝ) × ℝ => slice (G v.1.1 v.2) c v.1.2 :=
      (JM.toSlice hG c).comp (φ := fun v : (Ω × ℝ) × ℝ => ((v.1.1, v.2), v.1.2))
        (((measurable_fst.comp measurable_fst).prodMk measurable_snd).prodMk (measurable_snd.comp measurable_fst))
    cases b
    · simp only [slice_kerJ_false]
      exact ih n (hGc false) (JM.toSlice hM false) (JM.toSlice hS false)
    · simp only [slice_kerJ_true]
      exact ((ih n (hGc true) (JM.toSlice hM false) (JM.toSlice hS false)).add
        (JM.mulJ (JM.toSlice hM true) (ih (n+1) (hGc false) (JM.toSlice hM false) (JM.toSlice hS false)))).add
        (JM.mulJ (JM.toSlice hS true) (JM.mulJ (JM.toSlice hS false)
          (ih (n+2) (hGc false) (JM.toSlice hM false) (JM.toSlice hS false))))

lemma envC_nonneg {B l : ℝ} (n : ℕ) (hB : 0 ≤ B) (hl : 0 < l) : 0 ≤ envC n B l := by
  have := hc_nonneg n
  unfold envC
  positivity

lemma abs_hn_poly {B l S m s : ℝ} (hl : 0 < l) (hm : |m| ≤ B) (hs : l ≤ s) (hS : s ≤ S) {j k : ℕ} (hjk : j ≤ k)
    (y : ℝ) : |hn j m s y| ≤ envC j B l * ((1 + |y|)^k * exp (-(1 / (4 * S^2)) * y^2)) :=
  (abs_hn_le hl hm hs hS j y).trans (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right
    (pow_le_pow_right₀ (by linarith [abs_nonneg y]) hjk) (exp_pos _).le)
    (envC_nonneg j ((abs_nonneg _).trans hm) hl))

lemma poly_split {R : ℝ} (hR : 0 ≤ R) (q : ℕ) (y : ℝ) : (1 + R + |y|)^q ≤ (1 + R)^q * (1 + |y|)^q := by
  rw [← mul_pow]
  exact pow_le_pow_left₀ (by positivity) (by nlinarith [abs_nonneg y]) q

lemma bound_H' {g g' h0 h1 h2 m' s s' Q E e0 e1 e2 V S : ℝ} (hg : |g| ≤ Q) (hg' : |g'| ≤ Q)
    (h0b : |h0| ≤ e0 * E) (h1b : |h1| ≤ e1 * E) (h2b : |h2| ≤ e2 * E) (hm' : |m'| ≤ V) (hs : |s| ≤ S)
    (hs' : |s'| ≤ S) (hQ : 0 ≤ Q) (hE : 0 ≤ E) (he1 : 0 ≤ e1) (he2 : 0 ≤ e2) (hS : 0 ≤ S) : |g' * h0 + g * (h1 * m' + (s
      * h2) * s')| ≤ Q * (e0 + V * e1 + S * S * e2) * E := by
  have hgn := abs_nonneg g
  have hg'n := abs_nonneg g'
  calc |g' * h0 + g * (h1 * m' + (s * h2) * s')|
      ≤ |g'| * |h0| + |g| * (|h1| * |m'| + |s| * |h2| * |s'|) := by
        have h := abs_add_le (g' * h0) (g * (h1 * m' + (s * h2) * s'))
        have h' : |g * (h1 * m' + (s * h2) * s')| ≤ |g| * (|h1| * |m'| + |s| * |h2| * |s'|) := by
          rw [abs_mul g]
          gcongr
          refine (abs_add_le _ _).trans (le_of_eq ?_)
          rw [abs_mul, abs_mul, abs_mul]
        rw [abs_mul g' h0] at h
        linarith
    _ ≤ Q * (e0 * E) + Q * ((e1 * E) * V + S * (e2 * E) * S) := by gcongr
    _ = Q * (e0 + V * e1 + S * S * e2) * E := by ring

/-- Differentiation under the integral along the first axis, at the base mask. -/
theorem kerJ_ac {C R V S l : ℝ} {q n : ℕ} {G : ℝ → Jet (p+1)} {M Sj : Jet (p+1)}
    (hG : Tst (fun _ => C) R q G) (hc : Chan V S l M Sj) {x : Param p} (hx : inside x) :
    acPair (fun t => slice (kerJ n G M Sj) false t (base p) x)
      (fun t => slice (kerJ n G M Sj) true t (base p) x) := by
  have hl := hc.low_pos
  have hC : 0 ≤ C := hG.nonneg (base _)
  have hR := hG.radius
  have hlS : l ≤ S := (hc.low 0 inside_zero).trans ((le_abs_self _).trans (hc.stdBd _ _ inside_zero))
  have hS0 : 0 < S := hl.trans_le hlS
  have hV : 0 ≤ V := (abs_nonneg _).trans (hc.meanBd (base _) 0 inside_zero)
  let m : ℝ → ℝ := fun t => M (front false (base p)) (front t x)
  let m' : ℝ → ℝ := fun t => M (front true (base p)) (front t x)
  let s : ℝ → ℝ := fun t => Sj (front false (base p)) (front t x)
  let s' : ℝ → ℝ := fun t => Sj (front true (base p)) (front t x)
  let g : ℝ → ℝ → ℝ := fun y t => G y (front false (base p)) (front t x)
  let g' : ℝ → ℝ → ℝ := fun y t => G y (front true (base p)) (front t x)
  have hm : acPair m m' := hc.regM.1 x hx
  have hs : acPair s s' := hc.regS.1 x hx
  have hmt {t} (ht : t ∈ Icc (0 : ℝ) 1) : |m t| ≤ V := hc.meanBd _ _ (inside_front ht hx)
  have hmt' {t} (ht : t ∈ Icc (0 : ℝ) 1) : |m' t| ≤ V := hc.meanBd _ _ (inside_front ht hx)
  have hst {t} (ht : t ∈ Icc (0 : ℝ) 1) : l ≤ s t := by
    show l ≤ Sj (front false (base p)) (front t x)
    rw [front_base]
    exact hc.low _ (inside_front ht hx)
  have hst2 {t} (ht : t ∈ Icc (0 : ℝ) 1) : s t ≤ S := (le_abs_self _).trans (hc.stdBd _ _ (inside_front ht hx))
  have hsa {t} (ht : t ∈ Icc (0 : ℝ) 1) : |s t| ≤ S := hc.stdBd _ _ (inside_front ht hx)
  have hsa' {t} (ht : t ∈ Icc (0 : ℝ) 1) : |s' t| ≤ S := hc.stdBd _ _ (inside_front ht hx)
  have hh (y : ℝ) : acPair (fun t => hn n (m t) (s t) y)
      (fun t => hn (n+1) (m t) (s t) y * m' t + (s t * hn (n+2) (m t) (s t) y) * s' t) := by
    refine acPair.comp2 (Φ := fun z : ℝ × ℝ => hn n z.1 z.2 y) (Φ₁ := fun z => hn (n+1) z.1 z.2 y)
      (Φ₂ := fun z => z.2 * hn (n+2) z.1 z.2 y) (O := {z | 0 < z.2}) (K := Icc (-V) V ×ˢ Icc l S)
      (isOpen_lt continuous_const continuous_snd) (contDiffOn_hn n y)
      (fun z hz => hasDerivAt_hn_m hz n z.1 y) (fun z hz => hasDerivAt_hn_s hz n z.1 y)
      (isCompact_Icc.prod isCompact_Icc) ((convex_Icc _ _).prod (convex_Icc _ _)) ?_ ?_ hm hs
    · rintro ⟨a, b⟩ ⟨_, hb⟩
      exact hl.trans_le hb.1
    · intro t ht
      exact ⟨abs_le.mp (hmt ht), hst ht, hst2 ht⟩
  let H : ℝ → ℝ → ℝ := fun y t => g y t * hn n (m t) (s t) y
  let H' : ℝ → ℝ → ℝ := fun y t => g' y t * hn n (m t) (s t) y +
    g y t * (hn (n+1) (m t) (s t) y * m' t + (s t * hn (n+2) (m t) (s t) y) * s' t)
  have ha (y : ℝ) : acPair (H y) (H' y) := ((hG.reg y).1 x hx).mul (hh y)
  let en0 := envC n V l
  let en1 := envC (n+1) V l
  let en2 := envC (n+2) V l
  let K0 := C * (1 + R)^q * (en0 + V * en1 + S * S * en2)
  let E : ℝ → ℝ := fun y => K0 * ((1 + |y|)^(q + (n+2)) * exp (-(1 / (4 * S^2)) * y^2))
  have hE : Integrable E :=
    (integrable_poly_gauss (q + (n+2)) (b := 1 / (4 * S^2)) (by positivity)).const_mul K0
  have hbound {y t} (ht : t ∈ Icc (0 : ℝ) 1) :
      |H y t| ≤ E y ∧ |H' y t| ≤ E y := by
    have e0 := abs_hn_poly hl (hmt ht) (hst ht) (hst2 ht) (j := n) (k := n+2) (by omega) y
    have e1 := abs_hn_poly hl (hmt ht) (hst ht) (hst2 ht) (j := n+1) (k := n+2) (by omega) y
    have e2 := abs_hn_poly hl (hmt ht) (hst ht) (hst2 ht) (j := n+2) (k := n+2) le_rfl y
    have hg (a : Mask (p+1)) : |G y a (front t x)| ≤ C * (1 + R)^q * (1 + |y|)^q :=
      ((hG.bound y a _ (inside_front ht hx)).trans (mul_le_mul_of_nonneg_left (poly_split hR q y) hC)).trans_eq
        (by ring)
    have hE1 : 0 ≤ (1 + |y|)^(n+2) * exp (-(1 / (4 * S^2)) * y^2) := by positivity
    have hQ : 0 ≤ C * (1 + R)^q * (1 + |y|)^q := by positivity
    have he1 : 0 ≤ en1 := envC_nonneg _ hV hl
    have he2 : 0 ≤ en2 := envC_nonneg _ hV hl
    have hEeq : E y = C * (1 + R)^q * (1 + |y|)^q * (en0 + V * en1 + S * S * en2) *
        ((1 + |y|)^(n+2) * exp (-(1 / (4 * S^2)) * y^2)) := by
      simp only [E, K0, pow_add]
      ring
    have h2 := bound_H' (hg (front false (base p))) (hg (front true (base p))) e0 e1 e2 (hmt' ht) (hsa ht) (hsa' ht)
      hQ hE1 he1 he2 hS0.le
    refine ⟨?_, hEeq ▸ h2⟩
    have h1 : |H y t| ≤ C * (1 + R)^q * (1 + |y|)^q * (en0 * ((1 + |y|)^(n+2) * exp (-(1 / (4 * S^2)) * y^2))) := by
      show |g y t * hn n (m t) (s t) y| ≤ _
      rw [abs_mul]
      exact mul_le_mul (hg _) e0 (abs_nonneg _) hQ
    have h3 : 0 ≤ C * (1 + R)^q * (1 + |y|)^q * (V * en1 + S * S * en2) *
        ((1 + |y|)^(n+2) * exp (-(1 / (4 * S^2)) * y^2)) := by positivity
    rw [hEeq]
    nlinarith [h1, h3]
  have hmeas_hn (j : ℕ) : Measurable fun z : ℝ × ℝ => hn j (m z.2) (s z.2) z.1 :=
    (measurable_hn j).comp (((hc.measM _).comp (measurable_front measurable_snd measurable_const)).prodMk
      (((hc.measS _).comp (measurable_front measurable_snd measurable_const)).prodMk measurable_fst))
  have hmeas_g (a : Mask (p+1)) : Measurable fun z : ℝ × ℝ => G z.1 a (front z.2 x) :=
    (hG.meas a).comp (measurable_fst.prodMk (measurable_front measurable_snd measurable_const))
  have hmeas_m (a : Mask (p+1)) : Measurable fun z : ℝ × ℝ => M a (front z.2 x) :=
    (hc.measM a).comp (measurable_front measurable_snd measurable_const)
  have hmeas_s (a : Mask (p+1)) : Measurable fun z : ℝ × ℝ => Sj a (front z.2 x) :=
    (hc.measS a).comp (measurable_front measurable_snd measurable_const)
  have hAC := acPair.integral (H := H) (H' := H') (E := E)
    ((hmeas_g _).mul (hmeas_hn n))
    (((hmeas_g _).mul (hmeas_hn n)).add ((hmeas_g _).mul
      ((((hmeas_hn (n+1)).mul (hmeas_m _))).add (((hmeas_s _).mul (hmeas_hn (n+2))).mul (hmeas_s _)))))
    ha hE (fun y t ht => (hbound ht).1) (fun y t ht => (hbound ht).2)
  have e : (fun t => slice (kerJ n G M Sj) false t (base p) x) = fun t => ∫ y, H y t :=
    funext fun t => kerJ_val_false n G M Sj t x
  rw [e]
  refine ⟨hAC.1, ?_⟩
  filter_upwards [hAC.2, ae_restrict_mem measurableSet_Ioc] with t h2 h3
  refine Eq.trans ?_ h2
  have ht : t ∈ Icc (0 : ℝ) 1 := Ioc_subset_Icc_self h3
  have hs0 : 0 < s t := hl.trans_le (hst ht)
  have hgr (b : Bool) : ∀ y, |G y (front b (base p)) (front t x)| ≤ C * (1 + R + |y|)^q := fun y =>
    (hG.bound y _ _ (inside_front ht hx)).trans_eq rfl
  have hgm (b : Bool) : Measurable fun y => G y (front b (base p)) (front t x) :=
    (hmeas_g _).comp (measurable_id.prodMk measurable_const)
  have i0 := integrable_mul_hn (hgm true) (hgr true) hC hR hs0 n (m t)
  have i1 := integrable_mul_hn (hgm false) (hgr false) hC hR hs0 (n+1) (m t)
  have i2 := integrable_mul_hn (hgm false) (hgr false) hC hR hs0 (n+2) (m t)
  rw [kerJ_val_true]
  show _ = ∫ y, H' y t
  rw [show (fun y => H' y t) = fun y => g' y t * hn n (m t) (s t) y +
      m' t * (g y t * hn (n+1) (m t) (s t) y) + s' t * (s t * (g y t * hn (n+2) (m t) (s t) y)) from
    funext fun y => by simp only [H']; ring]
  rw [integral_add (i0.fun_add (i1.const_mul _)) ((i2.const_mul _).const_mul _), integral_add i0 (i1.const_mul _),
    integral_const_mul, integral_const_mul, integral_const_mul]

/-- The kernel jet is regular in every parameter, given regular tests and channel. -/
theorem kerJ_reg {C R V S l : ℝ} {q : ℕ} {G : ℝ → Jet p} {M Sj : Jet p} (n : ℕ)
    (hG : Tst (fun _ => C) R q G) (hc : Chan V S l M Sj) : JReg (kerJ n G M Sj) := by
  induction p generalizing n with
  | zero => trivial
  | succ p ih =>
    refine ⟨fun x hx => kerJ_ac hG hc hx, fun b t ht => ?_⟩
    have hF := hc.slice_false ht
    cases b
    · rw [slice_kerJ_false]
      exact ih n (hG.slice false ht) hF
    · rw [slice_kerJ_true]
      exact ((ih n (hG.slice true ht) hF).add (JReg.mulJ (hc.regM.2 true t ht)
        (ih (n+1) (hG.slice false ht) hF))).add (JReg.mulJ (hc.regS.2 true t ht)
          (JReg.mulJ (hc.regS.2 false t ht) (ih (n+2) (hG.slice false ht) hF)))

end TensorEngine.DyckTracking
