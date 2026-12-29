import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.SpecialFunctions.ContinuousFunctionalCalculus.Rpow.Measurable
import Mathlib.MeasureTheory.Function.ConvergenceInDistribution
import Mathlib.Probability.ProductMeasure
import Mathlib.MeasureTheory.Integral.Prod
import TensorEngine.Proofs.Blocks.GaussRows
import TensorEngine.Proofs.Blocks.TrainExec
import TensorEngine.Proofs.CLT.GaussianMatrix
import TensorEngine.Proofs.Programs.OuterAS.Master
import TensorEngine.Proofs.ProgramsAS.InitialBP
import TensorEngine.Proofs.TP4bLimits.NT.Kets

open MeasureTheory ProbabilityTheory Filter Topology Matrix
open scoped BigOperators MeasureTheory ProbabilityTheory MatrixOrder

noncomputable section
namespace TensorEngine.TP4bLimits

open Programs.OuterAS

variable {H d B : ℕ}

/-- A finite scalar observable and its ket are two readings of one primitive program. -/
structure Readout (H d : ℕ) where
  program : PrimitiveProgram H (d+1) 0
  K : ℕ
  test : Rows (K+K) → ℝ
  regular : Blocks.PLx test

def Readout.eval (A : Readout H d) {n : ℕ} (z : Draw H d n) : ℝ := A.program.avg A.test 0 z

def Readout.ket (A : Readout H d) : ℝ := A.program.encoded.ketAvg A.test 0

/-- Given-space readout of the MLP program [thm:MasterTheorem], with scalars that may read the
    draws. -/
theorem Readout.ae (A : Readout H d) {S : Type*} [MeasurableSpace S] {μ : Measure S}
    (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => A.eval (Z n ω)) atTop (𝓝 A.ket) := by
  obtain ⟨C,p,h⟩ := A.regular
  have ha := nexort_ae_readout A.program A.K hZ (θ := fun _ _ => 0) (c₀ := 0)
    (ae_of_all μ fun _ => tendsto_const_nhds)
  exact ha.mono fun _ hw => hw A.test C p h

namespace NT

def countExponent (l : Layer H) : ℝ :=
  if l.val = 0 ∨ l = Fin.last (H+1) then 1/2 else 1

/-- Physical Jacobian in the gradient units seen by Q [eqn:faithful_init]. -/
def baseTangent {n T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (z : Draw H d n) (e : Edge H d n) (i : Site T B) : ℝ :=
  let p := AbcdParam.ntp (H+1)
  let W := fun b => ρ ^ i.1.val * initial p z b
  (n : ℝ) ^ (p.d e.layer - p.a e.layer) * jacobian φ ξ W i.2 e

/-- The two-index empirical contraction retains every diagonal collision [eqn:KQ, eqn:outernonlin]. -/
def contraction {n T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B) (ρ : ℝ)
    (s : ℕ) (χ : Fin (s+1) → Rows B) (i : Site T B) (l : Layer H) (z : Draw H d n) : ℝ :=
  layerSum (fun e => baseTangent φ ξ ρ z e i *
    response R.Q l s χ (baseTangent (T := T) φ ξ ρ z e)) l / (n : ℝ) ^ (2 * countExponent l)

def SitePL {T B : ℕ} (F : SiteValues T B → ℝ) : Prop :=
  ∃ C p, Limits.PLn F C p

/-- The derivative's polynomial growth bounds the slope on any segment. -/
private theorem activation_pl {φ : ℝ → ℝ} {R : Routine H B} (hs : Smooth φ R) :
    Blocks.PLx (fun u : Rows 1 => φ (u 0)) := by
  obtain ⟨L, p, h⟩ := hs.derivative
  have hd : Limits.PLn (fun u : Rows 1 => deriv φ (u 0)) L p := h
  refine ⟨|deriv φ 0| + |L|, p + 1, fun u v => ?_⟩
  let lo := min (u 0) (v 0)
  let hi := max (u 0) (v 0)
  have hu : |u 0| ≤ ‖u‖ := by
    simpa only [Real.norm_eq_abs] using norm_le_pi_norm u (0 : Fin 1)
  have hv : |v 0| ≤ ‖v‖ := by
    simpa only [Real.norm_eq_abs] using norm_le_pi_norm v (0 : Fin 1)
  have hbound (x : ℝ) (hx : x ∈ Set.Icc lo hi) :
      ‖deriv φ x‖ ≤ (|deriv φ 0| + |L|) * (1 + ‖u‖ + ‖v‖) ^ (p + 1) := by
    have hlo : -(‖u‖ + ‖v‖) ≤ lo :=
      le_min (by linarith [neg_abs_le (u 0), norm_nonneg v])
        (by linarith [neg_abs_le (v 0), norm_nonneg u])
    have hhi : hi ≤ ‖u‖ + ‖v‖ :=
      max_le (by linarith [le_abs_self (u 0), norm_nonneg v])
        (by linarith [le_abs_self (v 0), norm_nonneg u])
    have hx' : |x| ≤ ‖u‖ + ‖v‖ := abs_le.mpr ⟨hlo.trans hx.1, hx.2.trans hhi⟩
    let w : Rows 1 := fun _ => x
    have hw : ‖w‖ ≤ |x| := (pi_norm_le_iff_of_nonneg (abs_nonneg x)).2 fun _ =>
      (Real.norm_eq_abs x).le
    rw [Real.norm_eq_abs]
    exact (hd.growth w).trans
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith) _) (by positivity))
  have hsl := (convex_Icc lo hi).norm_image_sub_le_of_norm_deriv_le
    (fun x _ => hs.diff x) hbound
    (show v 0 ∈ Set.Icc lo hi from ⟨min_le_right _ _, le_max_right _ _⟩)
    (show u 0 ∈ Set.Icc lo hi from ⟨min_le_left _ _, le_max_left _ _⟩)
  rw [Real.norm_eq_abs, Real.norm_eq_abs] at hsl
  exact hsl.trans (mul_le_mul_of_nonneg_left
    (by simpa only [Pi.sub_apply, Real.norm_eq_abs] using norm_le_pi_norm (u - v) (0 : Fin 1))
    (by positivity))

/-- Flatten the sites to apply the finite pseudo-Lipschitz composition rule. -/
private theorem site_test_pl {T k : ℕ} {F : SiteValues T B → ℝ} (hF : SitePL F)
    {g : Rows k → SiteValues T B} (hg : ∀ a, Blocks.PLx (fun w => g w a)) :
    Blocks.PLx (fun w => F (g w)) := by
  let e : Site T B ≃ Fin ((T + 1) * B) := finProdFinEquiv
  let unflatten : Rows ((T + 1) * B) →+ SiteValues T B :=
    { toFun := fun w a => w (e a)
      map_zero' := rfl
      map_add' := fun _ _ => rfl }
  have hnorm (w : Rows ((T + 1) * B)) : ‖unflatten w‖ ≤ ‖w‖ :=
    (pi_norm_le_iff_of_nonneg (norm_nonneg w)).2 fun a => norm_le_pi_norm w (e a)
  obtain ⟨C, p, hp⟩ := hF
  have hf : Blocks.PLx (fun w => F (unflatten w)) := ⟨|C|, p, hp.comp_hom unflatten hnorm⟩
  have he (w : Rows k) : unflatten (fun j => g w (e.symm j)) = g w := by
    funext a
    change g w (e.symm (e a)) = g w a
    rw [e.symm_apply_apply]
  simpa only [he] using (Blocks.PLx.comp_pl hf fun j => hg (e.symm j))

/-- A PL test of the normalized initial Jacobian is one finite outer readout [eqn:outernonlin]. -/
theorem jacobian_readout {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (l : Layer H) (F : SiteValues T B → ℝ) (hF : SitePL F) :
    ∃ A : Readout H d, ∀ n, 0 < n → ∀ z : Draw H d n, A.eval z =
      layerSum (fun e => F (baseTangent φ ξ ρ z e)) l / (n : ℝ) ^ (2 * countExponent l) := by
  classical
  -- The input vectors precede a forward and a transpose pass for each site.
  let J := ((T + 1) * B) * (2 * H)
  let K := d + 1 + J
  let layout : (Site T B × Fin (2 * H)) ≃ Fin J :=
    (Equiv.prodCongr finProdFinEquiv (Equiv.refl _)).trans finProdFinEquiv
  let start (a : Site T B) := d + 1 + (2 * H) * (finProdFinEquiv a).val
  let decode (k : ℕ) (_ : d + 1 ≤ k) (hk : k < K) :=
    layout.symm ⟨k - (d + 1), by
      dsimp [K] at hk
      omega⟩
  have hslot (a : Site T B) (j : Fin (2 * H)) :
      start a + j.val = d + 1 + (layout (a, j)).val := by
    change d + 1 + (2 * H) * (finProdFinEquiv a).val + j.val =
      d + 1 + (j.val + (2 * H) * (finProdFinEquiv a).val)
    omega
  have hstart (a : Site T B) (j : ℕ) : d + 1 ≤ start a + j := by
    have ha : d + 1 ≤ start a := Nat.le_add_right _ _
    exact ha.trans (Nat.le_add_right _ _)
  have hdecode (a : Site T B) (j : Fin (2 * H)) :
      ∃ h : start a + j.val < K, decode (start a + j.val) (hstart a j.val) h = (a, j) := by
    have hk : start a + j.val < K := by
      rw [hslot]
      exact Nat.add_lt_add_left (layout (a, j)).isLt _
    refine ⟨hk, ?_⟩
    have he : start a + j.val - (d + 1) = (layout (a, j)).val := by
      rw [hslot]
      omega
    exact (congrArg layout.symm (Fin.ext he)).trans (layout.symm_apply_apply _)
  let pre (a : Site T B) (j : ℕ) (g : ℕ → ℝ) :=
    if j = 0 then ρ ^ a.1.val * ∑ b : Fin d, g b.val * ξ a.2 b
    else g (start a + (j - 1))
  let up (a : Site T B) (j : ℕ) (g : ℕ → ℝ) :=
    if j = 0 then ρ ^ a.1.val * g d else g (start a + H + (j - 1))
  let sens (a : Site T B) (j : ℕ) (g : ℕ → ℝ) :=
    up a (H - j) g * deriv φ (pre a j g)
  let test (g c : ℕ → ℝ) :=
    if l.val = 0 then ∑ j : Fin d, F (fun a => sens a 0 g * ξ a.2 j)
    else if l = Fin.last (H + 1) then F (fun a => φ (pre a H g))
    else F (fun a => sens a l.val g * φ (pre a (l.val - 1) c))
  let instr (k : ℕ) : PrimitiveStep H (d + 1) × ((ℕ → ℝ) → (ℕ → ℝ) → ℝ) :=
    if hi : k < d + 1 then (.input ⟨k, hi⟩, fun _ _ => 0)
    else if hk : k < K then
      let (a, q) := decode k (by omega) hk
      if hf : q.val < H then
        (.matMul ⟨q.val, hf⟩ false (ρ ^ a.1.val), fun g _ => φ (pre a q.val g))
      else
        (.matMul ⟨H - 1 - (q.val - H), by
          have := q.isLt
          omega⟩ true (ρ ^ a.1.val),
          fun g _ => sens a (H - (q.val - H)) g)
    else (.register, test)
  let getG (k : ℕ) (u : Rows (k + k)) (j : ℕ) :=
    if hj : j < k then u (Fin.castAdd k ⟨j, hj⟩) else 0
  have hinstr {m : ℕ} (g c : Rows m → ℕ → ℝ)
      (hg : ∀ j, Blocks.PLx (fun w => g w j)) (hc : ∀ j, Blocks.PLx (fun w => c w j)) (k : ℕ) :
      Blocks.PLx (fun w => (instr k).2 (g w) (c w)) := by
    have hpre (f : Rows m → ℕ → ℝ) (hf : ∀ j, Blocks.PLx (fun w => f w j))
        (a : Site T B) (j : ℕ) : Blocks.PLx (fun w => pre a j (f w)) := by
      by_cases h : j = 0
      · simp only [pre, if_pos h]
        exact Blocks.PLx.const_mul _ (Blocks.PLx.sum Finset.univ fun b _ => (hf b.val).mul_const _)
      · simpa only [pre, if_neg h] using hf (start a + (j - 1))
    have hup (a : Site T B) (j : ℕ) : Blocks.PLx (fun w => up a j (g w)) := by
      by_cases h : j = 0
      · simpa only [up, if_pos h] using Blocks.PLx.const_mul (ρ ^ a.1.val) (hg d)
      · simpa only [up, if_neg h] using hg (start a + H + (j - 1))
    have hsens (a : Site T B) (j : ℕ) : Blocks.PLx (fun w => sens a j (g w)) :=
      (hup a (H - j)).mul (Blocks.PLx.comp_pl hs.derivative (s := fun _ w => pre a j (g w)) fun _ => hpre g hg a j)
    have hact (f : Rows m → ℕ → ℝ) (hf : ∀ j, Blocks.PLx (fun w => f w j))
        (a : Site T B) (j : ℕ) : Blocks.PLx (fun w => φ (pre a j (f w))) :=
      Blocks.PLx.comp_pl (activation_pl hs) (s := fun _ w => pre a j (f w)) fun _ => hpre f hf a j
    by_cases hi : k < d + 1
    · simpa only [instr, dif_pos hi] using (Blocks.PLx.const (n := m) 0)
    by_cases hk : k < K
    · rcases hd : decode k (by omega) hk with ⟨a, q⟩
      by_cases hf : q.val < H
      · simpa only [instr, dif_neg hi, dif_pos hk, hd, dif_pos hf] using hact g hg a q.val
      · simpa only [instr, dif_neg hi, dif_pos hk, hd, dif_neg hf] using hsens a (H - (q.val - H))
    simp only [instr, dif_neg hi, dif_neg hk, test]
    by_cases h0 : l.val = 0
    · simp only [if_pos h0]
      exact Blocks.PLx.sum Finset.univ fun j _ =>
        site_test_pl hF fun a => (hsens a 0).mul_const (ξ a.2 j)
    by_cases ho : l = Fin.last (H + 1)
    · simp only [if_neg h0, if_pos ho]
      exact site_test_pl hF fun a => hact g hg a H
    · simp only [if_neg h0, if_neg ho]
      exact site_test_pl hF fun a => (hsens a l.val).mul (hact c hc a (l.val - 1))
  let P : PrimitiveProgram H (d + 1) 0 :=
    { step := fun k => (instr k).1
      order := fun _ => 1
      kernel := fun _ k u v => (instr k).2 (getG k u) (getG k (v 0))
      regular := by
        intro k
        let A : (Rows 0 × Slots k 1) →+ Rows ((k + k) + (k + k)) :=
          { toFun := fun x => Fin.append x.2.1 (x.2.2 0)
            map_zero' := by
              funext j
              exact Fin.addCases (fun a => by simp)
                (fun a => (Fin.append_right _ _ a).trans rfl) j
            map_add' := fun x y => by
              funext j
              exact Fin.addCases (fun a => by simp)
                (fun a => by simp only [Fin.append_right, Prod.snd_add, Pi.add_apply]) j }
        have hA (x : Rows 0 × Slots k 1) : ‖A x‖ ≤ ‖x‖ := by
          apply (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2
          intro j
          refine Fin.addCases (fun a => ?_) (fun a => ?_) j
          · change ‖Fin.append x.2.1 (x.2.2 0) (Fin.castAdd (k + k) a)‖ ≤ ‖x‖
            rw [Fin.append_left]
            exact (norm_le_pi_norm x.2.1 a).trans ((norm_fst_le x.2).trans (norm_snd_le x))
          · change ‖Fin.append x.2.1 (x.2.2 0) (Fin.natAdd (k + k) a)‖ ≤ ‖x‖
            rw [Fin.append_right]
            exact (norm_le_pi_norm (x.2.2 0) a).trans
              ((norm_le_pi_norm x.2.2 0).trans ((norm_snd_le x.2).trans (norm_snd_le x)))
        let g (w : Rows ((k + k) + (k + k))) := getG k (fun a => w (Fin.castAdd (k + k) a))
        let c (w : Rows ((k + k) + (k + k))) := getG k (fun a => w (Fin.natAdd (k + k) a))
        have hg (j : ℕ) : Blocks.PLx (fun w => g w j) := by
          by_cases hj : j < k
          · simpa only [g, getG, dif_pos hj] using
              Blocks.PLx.coord (Fin.castAdd (k + k) (Fin.castAdd k ⟨j, hj⟩))
          · simpa only [g, getG, dif_neg hj] using Blocks.PLx.const 0
        have hc (j : ℕ) : Blocks.PLx (fun w => c w j) := by
          by_cases hj : j < k
          · simpa only [c, getG, dif_pos hj] using
              Blocks.PLx.coord (Fin.natAdd (k + k) (Fin.castAdd k ⟨j, hj⟩))
          · simpa only [c, getG, dif_neg hj] using Blocks.PLx.const 0
        obtain ⟨L, p, h⟩ := hinstr g c hg hc k
        have hpl : Limits.PLn (fun w => (instr k).2 (g w) (c w)) L p := h
        have hleft (x : Rows 0 × Slots k 1) :
            (fun a => A x (Fin.castAdd (k + k) a)) = x.2.1 :=
          funext fun a => Fin.append_left x.2.1 (x.2.2 0) a
        have hright (x : Rows 0 × Slots k 1) :
            (fun a => A x (Fin.natAdd (k + k) a)) = x.2.2 0 :=
          funext fun a => Fin.append_right x.2.1 (x.2.2 0) a
        exact ⟨|L|, p, by simpa only [g, c, hleft, hright] using hpl.comp_hom A hA⟩ }
  let col : Fin ((K + 1) + (K + 1)) := Fin.natAdd (K + 1) (Fin.last K)
  refine ⟨⟨P, K + 1, fun w => w col, Blocks.PLx.coord col⟩, ?_⟩
  intro n hn z
  have hnR : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hsqrt : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 hnR).ne'
  have hradius : (n : ℝ) ^ (-(1 / 2 : ℝ)) = 1 / Real.sqrt n := by
    rw [Real.rpow_neg hnR.le, ← Real.sqrt_eq_rpow, one_div]
  let W (a : Site T B) : Weights H d n := fun e =>
    ρ ^ a.1.val * initial (AbcdParam.ntp (H + 1)) z e
  let V (a : Site T B) (j : ℕ) := preact φ ξ (W a) j a.2
  let U (a : Site T B) (j : ℕ) (i : Fin n) := Real.sqrt n * upstream φ ξ (W a) j a.2 i
  have hzero : (0 : Layer H) ≠ Fin.last (H + 1) := by
    intro h
    have he := congrArg Fin.val h
    simp only [Fin.val_zero, Fin.val_last] at he
    omega
  have hlast (k : Fin H) : k.succ.castSucc ≠ Fin.last (H + 1) := by
    intro h
    have hk := k.isLt
    have he := congrArg Fin.val h
    simp only [Fin.val_succ, Fin.val_castSucc, Fin.val_last] at he
    omega
  have hWi (a : Site T B) (i : Fin n) (j : Fin d) : W a (.input i j) = ρ ^ a.1.val * z.1 i j.castSucc := by
    have he : -((AbcdParam.ntp (H + 1)).a (0 : Layer H) +
        (AbcdParam.ntp (H + 1)).b 0) = 0 := by
      norm_num [AbcdParam.ntp, AbcdParam.uniform, hzero]
    simp only [W, initial, Edge.layer, he, Real.rpow_zero, one_mul, Edge.noise]
  have hWm (a : Site T B) (k : Fin H) (i j : Fin n) :
      W a (.middle k i j) = ρ ^ a.1.val * ((1 / Real.sqrt n) * z.2 (k, i, j)) := by
    have hne : k.succ.castSucc.val ≠ 0 := by simp
    have he : -((AbcdParam.ntp (H + 1)).a k.succ.castSucc +
        (AbcdParam.ntp (H + 1)).b k.succ.castSucc) = -(1 / 2 : ℝ) := by
      norm_num [AbcdParam.ntp, AbcdParam.uniform, hlast k, hne]
    simp only [W, initial, Edge.layer, he, hradius, Edge.noise]
  have hWo (a : Site T B) (i : Fin n) :
      W a (.output i) = ρ ^ a.1.val * ((1 / Real.sqrt n) * z.1 i (Fin.last d)) := by
    have he : -((AbcdParam.ntp (H + 1)).a (Fin.last (H + 1)) +
        (AbcdParam.ntp (H + 1)).b (Fin.last (H + 1))) = -(1 / 2 : ℝ) := by
      norm_num [AbcdParam.ntp, AbcdParam.uniform]
    simp only [W, initial, Edge.layer, he, hradius, Edge.noise]
  let G (k : ℕ) (i : Fin n) :=
    if hi : k < d + 1 then z.1 i ⟨k, hi⟩
    else if hk : k < K then
      let (a, q) := decode k (by omega) hk
      if q.val < H then V a (q.val + 1) i else U a (q.val - H + 1) i
    else 0
  have hGslot (a : Site T B) (q : Fin (2 * H)) (i : Fin n) :
      G (start a + q.val) i = if q.val < H then V a (q.val + 1) i else U a (q.val - H + 1) i := by
    obtain ⟨hk, hd⟩ := hdecode a q
    simp only [G, dif_neg (not_lt_of_ge (hstart a q.val)), dif_pos hk, hd]
  have hGet {k m : ℕ} (hkm : k ≤ m)
      (h : P.gvars 0 z m = fun i j => G j.val i) (i : Fin n) {j : ℕ} (hj : j < k) :
      getG k (Programs.Outer.row P.order (P.lineKernel 0) (P.gvars 0 z m) k hkm i) j = G j i := by
    simp only [getG, dif_pos hj, Programs.Outer.row, Fin.append_left, h, Fin.val_castLE]
  have hPre (a : Site T B) (j : ℕ) (hj : j ≤ H) (g : ℕ → ℝ) (i : Fin n)
      (hg : ∀ k < start a + j, g k = G k i) : pre a j g = V a j i := by
    by_cases h : j = 0
    · subst j
      simp only [pre, if_pos rfl, V, preact, Ops.linear_apply, hWi, mul_one, Finset.mul_sum]
      refine Finset.sum_congr rfl fun b _ => ?_
      have hb : b.val < d + 1 := b.isLt.trans (Nat.lt_succ_self d)
      rw [hg b.val (hb.trans_le (hstart a 0))]
      simp only [G, dif_pos hb]
      rw [show (⟨b.val, hb⟩ : Fin (d + 1)) = b.castSucc from rfl]
      ring
    · have hj' : j - 1 < 2 * H := by omega
      simp only [pre, if_neg h]
      rw [hg _ (by omega), hGslot a ⟨j - 1, hj'⟩ i, if_pos (by simp only []; omega)]
      change V a (j - 1 + 1) i = V a j i
      rw [show j - 1 + 1 = j by omega]
  have hUp (a : Site T B) (j : ℕ) (hj : j ≤ H) (g : ℕ → ℝ) (i : Fin n)
      (hg : ∀ k < start a + H + j, g k = G k i) : up a j g = U a j i := by
    by_cases h : j = 0
    · subst j
      have hd : d < start a + H + 0 := (Nat.lt_succ_self d).trans_le (hstart a H)
      simp only [up, if_pos rfl]
      rw [hg d hd]
      simp only [G, dif_pos (Nat.lt_succ_self d)]
      rw [show (⟨d, Nat.lt_succ_self d⟩ : Fin (d + 1)) = Fin.last d from rfl]
      simp only [U, upstream, hWo]
      field_simp [hsqrt] <;> ring
    · have hj' : H + (j - 1) < 2 * H := by omega
      simp only [up, if_neg h]
      rw [hg _ (by omega)]
      rw [show start a + H + (j - 1) = start a + (⟨H + (j - 1), hj'⟩ : Fin (2 * H)).val by
        change _ = start a + (H + (j - 1))
        omega]
      rw [hGslot, if_neg (by simp only []; omega)]
      change U a (H + (j - 1) - H + 1) i = U a j i
      rw [show H + (j - 1) - H + 1 = j by omega]
  have hG (k : ℕ) : P.gvars 0 z k = fun i j => G j.val i := by
    induction k with
    | zero =>
      funext i j
      exact Fin.elim0 j
    | succ k ih =>
      funext i j
      refine Fin.lastCases ?_ (fun c => ?_) j
      · rw [PrimitiveProgram.gvars]
        simp only [Fin.snoc_last]
        by_cases hin : k < d + 1
        · simp only [stepValue, P, instr, dif_pos hin, G, Fin.val_last]
        by_cases hk : k < K
        · rcases hd : decode k (by omega) hk with ⟨a, q⟩
          have hkEq : k = start a + q.val := by
            have he := congrArg layout hd
            change layout (layout.symm ⟨k - (d + 1), _⟩) = layout (a, q) at he
            rw [layout.apply_symm_apply] at he
            have hval := congrArg Fin.val he
            rw [hslot]
            change k - (d + 1) = (layout (a, q)).val at hval
            omega
          let row (i : Fin n) := Programs.Outer.row P.order (P.lineKernel 0) (P.gvars 0 z k) k le_rfl i
          have hget (i : Fin n) (j : ℕ) (hj : j < k) : getG k (row i) j = G j i :=
            hGet le_rfl ih i hj
          by_cases hf : q.val < H
          · have hstep : P.step k = .matMul ⟨q.val, hf⟩ false (ρ ^ a.1.val) := by
              simp only [P, instr, dif_neg hin, dif_pos hk, hd, dif_pos hf]
            have hK (u : Rows (k + k)) (v : Fin 1 → Rows (k + k)) :
                P.lineKernel 0 k u v = φ (pre a q.val (getG k u)) := by
              simp only [PrimitiveProgram.lineKernel, stepKernel, P, instr, dif_neg hin, dif_pos hk, hd, dif_pos hf]
            have hreg (i : Fin n) :
                Programs.Outer.reg P.order (P.lineKernel 0) (P.gvars 0 z k) k i = φ (V a q.val i) := by
              rw [Programs.Outer.reg_of_le _ _ _ le_rfl]
              change (∑ b : Fin 1 → Fin n, P.lineKernel 0 k (row i) (fun j => row (b j))) / (n : ℝ) ^ 1 = _
              have hp := hPre a q.val hf.le (getG k (row i)) i (fun j hj => hget i j (by omega))
              simp only [hK, hp, Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_fin,
                pow_one, nsmul_eq_mul, mul_div_cancel_left₀ _ hnR.ne']
            rw [hstep]
            simp only [stepValue, Bool.false_eq_true, if_false, hreg, G, Fin.val_last, dif_neg hin, dif_pos hk, hd,
              if_pos hf, V, preact, dif_pos hf, Ops.linear_apply, hWm, mul_one, Programs.blk]
            rw [Finset.sum_mul]
            exact Finset.sum_congr rfl fun _ _ => by ring
          · let b := q.val - H
            have hb : b < H := by
              have := q.isLt
              dsimp [b]
              omega
            have hqb : q.val = H + b := by
              dsimp [b]
              omega
            have hsub : H - (H - b) = b := by omega
            have hstep : P.step k = .matMul ⟨H - 1 - b, by omega⟩ true (ρ ^ a.1.val) := by
              simp only [P, instr, dif_neg hin, dif_pos hk, hd, dif_neg hf, b]
            have hK (u : Rows (k + k)) (v : Fin 1 → Rows (k + k)) :
                P.lineKernel 0 k u v = sens a (H - b) (getG k u) := by
              simp only [PrimitiveProgram.lineKernel, stepKernel, P, instr, dif_neg hin, dif_pos hk, hd, dif_neg hf, b]
            have hreg (i : Fin n) :
                Programs.Outer.reg P.order (P.lineKernel 0) (P.gvars 0 z k) k i =
                  U a b i * deriv φ (V a (H - b) i) := by
              have hS : sens a (H - b) (getG k (row i)) =
                  U a b i * deriv φ (V a (H - b) i) := by
                change up a (H - (H - b)) _ * deriv φ (pre a (H - b) _) = _
                rw [hsub, hUp a b hb.le _ i (fun j hj => hget i j (by omega)),
                  hPre a (H - b) (by omega) _ i (fun j hj => hget i j (by omega))]
              rw [Programs.Outer.reg_of_le _ _ _ le_rfl]
              change (∑ v : Fin 1 → Fin n, P.lineKernel 0 k (row i) (fun j => row (v j))) / (n : ℝ) ^ 1 = _
              simp only [hK, hS, Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_fin,
                pow_one, nsmul_eq_mul, mul_div_cancel_left₀ _ hnR.ne']
            rw [hstep]
            simp only [stepValue, ite_true, hreg, G, Fin.val_last, dif_neg hin, dif_pos hk, hd, if_neg hf,
              show q.val - H = b from rfl, U, upstream, dif_pos hb, Ops.linearT_apply, hWm,
              mul_one, Programs.blk]
            rw [Finset.sum_mul, Finset.mul_sum]
            exact Finset.sum_congr rfl fun _ _ => by ring
        · simp only [stepValue, P, instr, dif_neg hin, dif_neg hk, G, Fin.val_last, Pi.zero_apply]
      · simp only [PrimitiveProgram.gvars, Fin.snoc_castSucc, ih, Fin.val_castSucc]
  let row (i : Fin n) := Programs.Outer.row P.order (P.lineKernel 0) (P.gvars 0 z (K + 1)) K
    (Nat.le_succ K) i
  let read (i : Fin n) := getG K (row i)
  have hbnd (a : Site T B) : start a + 2 * H ≤ K := by
    let j := finProdFinEquiv a
    calc
      start a + 2 * H = d + 1 + (2 * H) * (j.val + 1) := by
        simp only [start, j, Nat.mul_add, Nat.mul_one, Nat.add_assoc]
      _ ≤ d + 1 + (2 * H) * ((T + 1) * B) :=
        Nat.add_le_add_left (Nat.mul_le_mul_left _ j.isLt) _
      _ = K := by
        dsimp [K, J]
        rw [Nat.mul_comm (2 * H)]
  have hpreFinal (a : Site T B) (j : ℕ) (hj : j ≤ H) (i : Fin n) :
      pre a j (read i) = V a j i := by
    have hh := hbnd a
    exact hPre a j hj _ i fun t ht => hGet (Nat.le_succ K) (hG (K + 1)) i (by omega)
  have hsensFinal (a : Site T B) (j : ℕ) (hj : j ≤ H) (i : Fin n) :
      sens a j (read i) = Real.sqrt n * sensitivity φ ξ (W a) j a.2 i := by
    change up a (H - j) (read i) * deriv φ (pre a j (read i)) = _
    have hu := hUp a (H - j) (by omega) (read i) i fun t ht => by
      have h := hbnd a
      exact hGet (Nat.le_succ K) (hG (K + 1)) i (by omega)
    rw [hpreFinal a j hj i, hu]
    unfold U V sensitivity
    ring
  have hhidden (e : Edge H d n) (he : e.layer ≠ Fin.last (H + 1)) :
      (n : ℝ) ^ ((AbcdParam.ntp (H + 1)).d e.layer - (AbcdParam.ntp (H + 1)).a e.layer) =
        Real.sqrt n := by
    rw [Real.sqrt_eq_rpow]
    congr 1
    simp only [AbcdParam.ntp, AbcdParam.uniform, if_neg he]
    ring
  have hTin (i : Fin n) (j : Fin d) (a : Site T B) :
      sens a 0 (read i) * ξ a.2 j = baseTangent φ ξ ρ z (.input i j) a := by
    rw [hsensFinal a 0 (Nat.zero_le H) i, baseTangent, hhidden (.input i j) hzero]
    change _ = Real.sqrt n * (sensitivity φ ξ (W a) 0 a.2 i * ξ a.2 j)
    ring
  have hTout (i : Fin n) (a : Site T B) :
      φ (pre a H (read i)) = baseTangent φ ξ ρ z (.output i) a := by
    rw [hpreFinal a H le_rfl i]
    simp only [baseTangent, Edge.layer, AbcdParam.ntp, AbcdParam.uniform, ↓reduceIte,
      sub_self, Real.rpow_zero, one_mul, jacobian, V, W]
  have hTmid (k : Fin H) (i j : Fin n) (a : Site T B) :
      sens a (k.val + 1) (read i) * φ (pre a k.val (read j)) =
        baseTangent φ ξ ρ z (.middle k i j) a := by
    rw [hsensFinal a _ k.isLt i, hpreFinal a _ k.isLt.le j, baseTangent, hhidden (.middle k i j) (hlast k)]
    change _ = Real.sqrt n * (sensitivity φ ξ (W a) (k.val + 1) a.2 i * φ (V a k.val j))
    ring
  -- The final register includes the full inner sum, including the anchor row.
  have hiK : ¬ K < d + 1 := not_lt_of_ge (Nat.le_add_right _ _)
  have hreg (i : Fin n) : P.rows (K + 1) 0 z i col = (∑ j, test (read i) (read j)) / n := by
    change Programs.Outer.row P.order (P.lineKernel 0) (P.gvars 0 z (K + 1)) (K + 1) le_rfl i
      (Fin.natAdd (K + 1) (Fin.last K)) = _
    rw [Programs.Outer.row, Fin.append_right]
    change Programs.Outer.reg P.order (P.lineKernel 0) (P.gvars 0 z (K + 1)) K i = _
    rw [Programs.Outer.reg_of_le _ _ _ (Nat.le_succ K)]
    change (∑ b : Fin 1 → Fin n, P.lineKernel 0 K (row i) (fun j => row (b j))) / (n : ℝ) ^ 1 = _
    simp only [PrimitiveProgram.lineKernel, stepKernel, P, instr, dif_neg hiK, dif_neg (Nat.lt_irrefl K), pow_one]
    exact congrArg (fun x : ℝ => x / n) (Fintype.sum_equiv
      (Equiv.funUnique (Fin 1) (Fin n)) _ _ fun _ => rfl)
  change (∑ i, P.rows (K + 1) 0 z i col) / (n : ℝ) = _
  simp only [hreg]
  by_cases hi : l.val = 0
  · have hexp : 2 * countExponent l = 1 := by norm_num [countExponent, hi]
    have htest (i j : Fin n) : test (read i) (read j) = ∑ b : Fin d,
        F (baseTangent φ ξ ρ z (.input i b)) := by simp only [test, if_pos hi, hTin]
    simp only [layerSum, dif_pos hi, hexp, Real.rpow_one, htest, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul, mul_div_cancel_left₀ _ hnR.ne']
  · by_cases ho : l = Fin.last (H + 1)
    · subst l
      have hout : ¬ (Fin.last (H + 1)).val ≤ H := by
        change ¬ H + 1 ≤ H
        omega
      have hexp : 2 * countExponent (Fin.last (H + 1) : Layer H) = 1 := by norm_num [countExponent]
      have htest (i j : Fin n) : test (read i) (read j) =
          F (baseTangent φ ξ ρ z (.output i)) := by simp only [test, if_neg hi, ↓reduceIte, hTout]
      simp only [layerSum, dif_neg hi, dif_neg hout, htest, hexp, Real.rpow_one, Finset.sum_const,
        Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_div_cancel_left₀ _ hnR.ne']
    · have hmid : l.val ≤ H := by
        have hl := l.isLt
        by_contra h
        apply ho
        apply Fin.ext
        rw [Fin.val_last]
        omega
      let k : Fin H := ⟨l.val - 1, by omega⟩
      have hk : k.val + 1 = l.val := by
        change l.val - 1 + 1 = l.val
        omega
      have hexp : 2 * countExponent l = (2 : ℝ) := by norm_num [countExponent, hi, ho]
      have htest (i j : Fin n) : test (read i) (read j) =
          F (baseTangent φ ξ ρ z (.middle k i j)) := by
        simp only [test, if_neg hi, if_neg ho]
        rw [← hk]
        simp only [Nat.add_sub_cancel, hTmid]
      simp only [layerSum, dif_neg hi, dif_pos hmid, htest, hexp]
      have hn2 : (n : ℝ) ^ (2 : ℝ) = (n : ℝ) ^ (2 : ℕ) := by
        simpa only [Nat.cast_ofNat] using Real.rpow_natCast (n : ℝ) 2
      rw [← Finset.sum_div, div_div, ← pow_two, hn2]

private abbrev PassRow (T B : ℕ) := Rows (((T+1)*B) + ((T+1)*B))

/-- Store the reverse and forward fields of one neuron in a single row. -/
private def packPass {T : ℕ} (g x : SiteValues T B) : PassRow T B :=
  Fin.append (g ∘ finProdFinEquiv.symm) (x ∘ finProdFinEquiv.symm)

private def passLeft {T : ℕ} (w : PassRow T B) (a : Site T B) : ℝ :=
  w (Fin.castAdd ((T+1)*B) (finProdFinEquiv a))

private def passRight {T : ℕ} (w : PassRow T B) (a : Site T B) : ℝ :=
  w (Fin.natAdd ((T+1)*B) (finProdFinEquiv a))

/-- Both fields retain the same time and data indices after packing. -/
private theorem unpackPass {T : ℕ} (g x : SiteValues T B) :
    passLeft (packPass g x) = g ∧ passRight (packPass g x) = x := by
  constructor <;> funext a <;>
    simp only [passLeft, passRight, packPass, Fin.append_left, Fin.append_right,
      Function.comp_apply, Equiv.symm_apply_apply]

/-- Reverse depth r counts from the readout, while forward depth k counts from the input. -/
private def passRows {T n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ) (r k : ℕ)
    (z : Draw H d n) (i : Fin n) : PassRow T B :=
  let W := fun (a : Site T B) e => ρ ^ a.1.val * initial (AbcdParam.ntp (H+1)) z e
  packPass (fun a => Real.sqrt n * sensitivity φ ξ (W a) (H-r) a.2 i)
    (fun a => φ (preact φ ξ (W a) k a.2 i))

private def gate {T : ℕ} (φ : ℝ → ℝ) (z : SiteValues T B × SiteValues T B) : SiteValues T B :=
  fun a => deriv φ (z.1 a) * z.2 a

private abbrev FieldIndex (H T B : ℕ) := (Fin (H+1) ⊕ Fin (H+1)) × Site T B

/-- Distinct layers and orientations use disjoint blocks of standard coordinates. -/
private def fieldSlot {T : ℕ} (j : Fin (H+1) ⊕ Fin (H+1)) (a : Site T B) :=
  Fintype.equivFin (FieldIndex H T B) (j, a)

/-- The first forward and reverse covariances come from the input and readout weights. -/
private def fieldCov {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (j : Fin (H+1) ⊕ Fin (H+1)) : Matrix (Site T B) (Site T B) ℝ :=
  match j with
  | .inl k => match k.val with
    | 0 => decayCov ρ fun a b => ∑ i, ξ a.2 i * ξ b.2 i
    | t+1 => decayCov ρ (second (pushActivation φ (preLaw T φ ξ ρ t)))
  | .inr r => match r.val with
    | 0 => decayCov ρ fun _ _ => 1
    | t+1 => decayCov ρ (second (backLaw H T φ ξ ρ t))

/-- Sample a possibly singular site covariance from its own block of standard normals. -/
private def fieldGaussian {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (j : Fin (H+1) ⊕ Fin (H+1)) :
    C(Rows (Fintype.card (FieldIndex H T B)), SiteValues T B) :=
  ⟨fun z => CFC.sqrt (fieldCov φ ξ ρ j) *ᵥ (fun a => z (fieldSlot j a)),
    (Matrix.mulVecLin (CFC.sqrt (fieldCov (T := T) φ ξ ρ j))).continuous_of_finiteDimensional.comp
      (continuous_pi_iff.2 fun a => continuous_apply (fieldSlot j a))⟩

/-- The covariance square root realizes the Gaussian even when some pivots vanish. -/
private theorem sample_normal {T : ℕ} (K : Matrix (Site T B) (Site T B) ℝ) :
    MeasurePreserving (fun z => CFC.sqrt K *ᵥ z) (Programs.stdG (Site T B)) (normal K) := by
  refine ⟨Blocks.measurable_mulVec _, ?_⟩
  have hg : multivariateGaussian 0 K = (Programs.stdG (Site T B)).map
      (fun z => WithLp.toLp 2 (CFC.sqrt K *ᵥ z)) := by
    rw [multivariateGaussian, ← Blocks.stdG_map_toLp,
      Measure.map_map (by fun_prop) (by fun_prop)]
    congr 1
    ext z
    simp
  rw [normal, hg, Measure.map_map (g := WithLp.ofLp)
    (f := fun z => WithLp.toLp 2 (CFC.sqrt K *ᵥ z)) (by fun_prop)
    ((WithLp.measurable_toLp 2 _).comp (Blocks.measurable_mulVec _))]
  rfl

/-- Opposite orientations use disjoint blocks of the standard row. -/
private theorem fieldGaussian_pair {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (ρ : ℝ) (k r : Fin (H+1)) :
    MeasurePreserving (fun z =>
      (fieldGaussian (T := T) φ ξ ρ (.inl k) z, fieldGaussian (T := T) φ ξ ρ (.inr r) z))
      (Programs.stdPi (Fintype.card (FieldIndex H T B)))
      ((normal (fieldCov (T := T) φ ξ ρ (.inl k))).prod (normal (fieldCov φ ξ ρ (.inr r)))) := by
  let sel : Site T B ⊕ Site T B → Fin (Fintype.card (FieldIndex H T B)) :=
    Sum.elim (fieldSlot (.inl k)) (fieldSlot (.inr r))
  have hs : Function.Injective sel := by
    intro x y h
    cases x <;> cases y <;> simpa [sel, fieldSlot] using h
  have hsel : MeasurePreserving (fun z i => z (sel i)) (Programs.stdPi _)
      (Programs.stdG (Site T B ⊕ Site T B)) :=
    ⟨measurable_pi_iff.2 fun i => measurable_pi_apply _, Programs.stdG_map_comp hs⟩
  have hsplit := measurePreserving_sumPiEquivProdPi
    (fun _ : Site T B ⊕ Site T B => gaussianReal 0 1)
  exact ((sample_normal (fieldCov φ ξ ρ (.inl k))).prod
    (sample_normal (fieldCov φ ξ ρ (.inr r)))).comp (hsplit.comp hsel)

/-- The row Gram determines the law of a rectangular Gaussian image at every rank. -/
private theorem normal_of_rows {T m : ℕ} (A : Matrix (Site T B) (Fin m) ℝ) :
    MeasurePreserving (fun z => A *ᵥ z) (Programs.stdPi m) (normal (A * Aᵀ)) :=
  ⟨Blocks.measurable_mulVec _, (Blocks.map_rows_eq A (CFC.sqrt (A * Aᵀ))
    (CLT.sqrt_mul_transpose (Blocks.posSemidef_mul_transpose A)).symm).trans
    (sample_normal (A * Aᵀ)).map_eq⟩

/-- Orthogonal coefficient rows let the two fields use independent Gaussian draws. -/
private theorem orthogonal_field_pair {T m : ℕ} (F U : Matrix (Site T B) (Fin m) ℝ)
    (hFU : F * Uᵀ = 0) :
    MeasurePreserving (fun z => (F *ᵥ z, U *ᵥ z)) (Programs.stdPi m)
      ((normal (F * Fᵀ)).prod (normal (U * Uᵀ))) := by
  classical
  let O : Matrix (Site T B) (Fin m) ℝ := 0
  let P := Matrix.fromRows F U
  let D := Matrix.fromRows (Matrix.fromCols F O) (Matrix.fromCols O U)
  have hUF : U * Fᵀ = 0 := by
    simpa only [Matrix.transpose_mul,Matrix.transpose_transpose,Matrix.transpose_zero] using
      congrArg Matrix.transpose hFU
  have hgram : P * Pᵀ = D * Dᵀ := by
    simp only [P,D,O,Matrix.transpose_fromRows,Matrix.transpose_fromCols,Matrix.fromRows_mul_fromCols,
      Matrix.fromCols_mul_fromRows,Matrix.transpose_zero,Matrix.mul_zero,Matrix.zero_mul,
      add_zero,zero_add,hFU,hUF]
  let split (z : (Site T B ⊕ Site T B) → ℝ) := (z ∘ Sum.inl,z ∘ Sum.inr)
  have hm : Measurable split := (measurable_pi_iff.2 fun a => measurable_pi_apply (Sum.inl a)).prodMk
    (measurable_pi_iff.2 fun a => measurable_pi_apply (Sum.inr a))
  have hd (z : (Fin m ⊕ Fin m) → ℝ) : split (D *ᵥ z) = (F *ᵥ (z ∘ Sum.inl),U *ᵥ (z ∘ Sum.inr)) := by
    refine Prod.ext ?_ ?_
    · ext a
      simp [split,D,O,Matrix.mulVec,dotProduct,Fintype.sum_sum_type]
    · ext a
      simp [split,D,O,Matrix.mulVec,dotProduct,Fintype.sum_sum_type]
  have hsplit := measurePreserving_sumPiEquivProdPi (fun _ : Fin m ⊕ Fin m => gaussianReal 0 1)
  have hsep := ((normal_of_rows F).prod (normal_of_rows U)).comp hsplit
  refine ⟨(Blocks.measurable_mulVec _).prodMk (Blocks.measurable_mulVec _), ?_⟩
  calc
    _ = ((Programs.stdPi m).map (fun z => P *ᵥ z)).map split := by
      rw [Measure.map_map hm (Blocks.measurable_mulVec _)] <;> rfl
    _ = ((Programs.stdG (Fin m ⊕ Fin m)).map (fun z => D *ᵥ z)).map split := by
      exact congrArg (Measure.map split) (Blocks.map_rows_eq P D hgram)
    _ = _ := by
      rw [Measure.map_map hm (Blocks.measurable_mulVec _)]
      have hfun : (split ∘ fun z => D *ᵥ z) = (Prod.map (fun z => F *ᵥ z) (fun z => U *ᵥ z)) ∘
          (MeasurableEquiv.sumPiEquivProdPi fun _ : Fin m ⊕ Fin m => ℝ) := funext fun z => hd z
      rw [hfun]
      exact hsep.map_eq

/-- The input dot products and the independent readout realize both boundary covariance blocks. -/
private theorem boundary_field_pair {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ) :
    MeasurePreserving (fun z : Rows (d+1) =>
      ((fun a : Site T B => ρ ^ a.1.val * ∑ j, z j.castSucc * ξ a.2 j),
       (fun a : Site T B => ρ ^ a.1.val * z (Fin.last d))))
      (Programs.stdPi (d+1))
      ((normal (fieldCov (H := H) φ ξ ρ (.inl 0))).prod
        (normal (fieldCov (H := H) φ ξ ρ (.inr 0)))) := by
  classical
  let F : Matrix (Site T B) (Fin d) ℝ := fun a j => ρ ^ a.1.val * ξ a.2 j
  let V : Matrix (Site T B) (Fin 1) ℝ := fun a _ => ρ ^ a.1.val
  have hf : F * Fᵀ = fieldCov (H := H) φ ξ ρ (.inl 0) := by
    ext a b
    change (∑ j, (ρ ^ a.1.val * ξ a.2 j) * (ρ ^ b.1.val * ξ b.2 j)) =
      ρ ^ (a.1.val + b.1.val) * ∑ j, ξ a.2 j * ξ b.2 j
    rw [pow_add, Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by ring
  have hv : V * Vᵀ = fieldCov (H := H) φ ξ ρ (.inr 0) := by
    ext a b
    change (∑ _ : Fin 1, ρ ^ a.1.val * ρ ^ b.1.val) = ρ ^ (a.1.val + b.1.val) * 1
    simp [pow_add]
  let sel : Fin d ⊕ Fin 1 → Fin (d+1) := Sum.elim Fin.castSucc (fun _ => Fin.last d)
  have hi : Function.Injective sel := by
    rintro (i | i) (j | j) h
    · exact congrArg Sum.inl (Fin.castSucc_injective d h)
    · exact (i.castSucc_ne_last h).elim
    · exact (j.castSucc_ne_last h.symm).elim
    · exact congrArg Sum.inr (Subsingleton.elim i j)
  have hsel : MeasurePreserving (fun z i => z (sel i)) (Programs.stdPi (d+1))
      (Programs.stdG (Fin d ⊕ Fin 1)) :=
    ⟨measurable_pi_iff.2 fun i => measurable_pi_apply _, Programs.stdG_map_comp hi⟩
  have hsplit := measurePreserving_sumPiEquivProdPi (fun _ : Fin d ⊕ Fin 1 => gaussianReal 0 1)
  have h := ((normal_of_rows F).prod (normal_of_rows V)).comp (hsplit.comp hsel)
  rw [hf,hv] at h
  convert h using 1
  funext z
  apply Prod.ext
  · funext a
    change ρ ^ a.1.val * (∑ j, z j.castSucc * ξ a.2 j) =
      ∑ j, (ρ ^ a.1.val * ξ a.2 j) * z j.castSucc
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by ring
  · funext a
    change ρ ^ a.1.val * z (Fin.last d) = ∑ _ : Fin 1, ρ ^ a.1.val * z (Fin.last d)
    simp

/-- A linear realization of the block Gram matrix has the prescribed joint field law. -/
private theorem fieldGram_map {T m : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (A : Matrix (Fin (Fintype.card (FieldIndex H T B))) (Fin m) ℝ)
    (hA : ∀ (j k : Fin (H+1) ⊕ Fin (H+1)) (a b : Site T B), (A * Aᵀ) (fieldSlot j a) (fieldSlot k b) =
      if j = k then fieldCov φ ξ ρ j a b else 0) :
    let idx := (Fintype.equivFin (FieldIndex H T B)).symm
    (Programs.stdPi m).map (fun z => A *ᵥ z) =
      (Programs.stdPi (Fintype.card (FieldIndex H T B))).map
        (fun z c => fieldGaussian φ ξ ρ (idx c).1 z (idx c).2) := by
  classical
  let e := Fintype.equivFin (FieldIndex H T B)
  let K (j : Fin (H+1) ⊕ Fin (H+1)) := fieldCov (T := T) φ ξ ρ j
  let L (j : Fin (H+1) ⊕ Fin (H+1)) := CFC.sqrt (K j)
  have hroot (j : Fin (H+1) ⊕ Fin (H+1)) : L j * (L j)ᵀ = K j := by
    let S : Matrix (Site T B) (Fin m) ℝ := fun a => A (fieldSlot j a)
    have hS : S * Sᵀ = K j := by
      ext a b
      have h := hA j j a b
      rw [if_pos rfl] at h
      exact h
    exact CLT.sqrt_mul_transpose (hS ▸ Blocks.posSemidef_mul_transpose S)
  let D : Matrix (Fin (Fintype.card (FieldIndex H T B))) (Fin (Fintype.card (FieldIndex H T B))) ℝ :=
    fun u v => if (e.symm u).1 = (e.symm v).1 then L (e.symm u).1 (e.symm u).2 (e.symm v).2 else 0
  have hD j a k b : D (e (j,a)) (e (k,b)) = if j = k then L j a b else 0 := by
    simp only [D,Equiv.symm_apply_apply]
  have hgram : A * Aᵀ = D * Dᵀ := by
    ext u v
    obtain ⟨⟨j,a⟩,rfl⟩ := e.surjective u
    obtain ⟨⟨k,b⟩,rfl⟩ := e.surjective v
    change (A * Aᵀ) (fieldSlot j a) (fieldSlot k b) = ∑ t, D (e (j,a)) t * D (e (k,b)) t
    rw [hA, ← e.sum_comp (fun t => D (e (j,a)) t * D (e (k,b)) t), Fintype.sum_prod_type]
    simp only [hD]
    rw [Finset.sum_eq_single j]
    · by_cases hjk : j = k
      · subst k
        simp only [if_pos rfl]
        exact (congrFun (congrFun (hroot j) a) b).symm
      · simp [hjk, Ne.symm hjk]
    · intro t _ ht
      simp only [if_neg ht.symm, zero_mul, Finset.sum_const_zero]
    · simp
  have hmul (z : Rows (Fintype.card (FieldIndex H T B))) (u : Fin (Fintype.card (FieldIndex H T B))) :
      (D *ᵥ z) u = fieldGaussian φ ξ ρ (e.symm u).1 z (e.symm u).2 := by
    obtain ⟨⟨j,a⟩,rfl⟩ := e.surjective u
    simp only [Equiv.symm_apply_apply]
    change (∑ t, D (e (j,a)) t * z t) = ∑ b, L j a b * z (e (j,b))
    rw [← e.sum_comp (fun t => D (e (j,a)) t * z t), Fintype.sum_prod_type]
    simp only [hD]
    rw [Finset.sum_eq_single j]
    · simp
    · intro t _ ht
      simp only [if_neg ht.symm, zero_mul, Finset.sum_const_zero]
    · simp
  exact (Blocks.map_rows_eq A D hgram).trans
    (congrArg (Measure.map · (Programs.stdPi _)) (funext fun z => funext (hmul z)))

/-- Ungated fields share a single coordinate at each time, datum, layer and orientation. -/
private def fieldRows {T n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (z : Draw H d n) (i : Fin n) (c : Fin (Fintype.card (FieldIndex H T B))) :=
  let (j,a) := (Fintype.equivFin (FieldIndex H T B)).symm c
  let W := fun e => ρ ^ a.1.val * initial (AbcdParam.ntp (H+1)) z e
  j.elim (fun k : Fin (H+1) => preact φ ξ W k.val a.2 i)
    (fun r : Fin (H+1) => Real.sqrt n * upstream φ ξ W r.val a.2 i)

private abbrev FieldRate {k m : ℕ} (I : (ℕ → ENNReal) → Prop)
    (row : ∀ n, Draw H d n → Fin n → Rows k) (G : Rows m → Rows k) :=
  ∀ (f : Rows k → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p →
    Rate.CvI I (primitiveLaw H (d+1)) (fun n z => (∑ i, f (row n z i)) / n)
      (∫ v, f (G v) ∂(Programs.stdPi m))

set_option maxHeartbeats 3000000 in
/-- The BP covariance recursion retains the complete-deviation bounds of the register program. -/
private theorem bp_field_rate {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) (ρ : ℝ) {I : (ℕ → ENNReal) → Prop} {s : ℕ} (hI : Rate.RateIdeal I s) :
    let idx := (Fintype.equivFin (FieldIndex H T B)).symm
    FieldRate I (fun _ => fieldRows (T := T) φ ξ ρ)
      (fun z c => fieldGaussian φ ξ ρ (idx c).1 z (idx c).2) := by
  classical
  dsimp only
  by_cases hdepth : H = 0
  · subst H
    have hk : ∀ k : Fin (0+1), k = 0 := fun k => Fin.ext (by have := k.isLt; omega)
    let q := Fintype.card (FieldIndex 0 T B)
    let idx := (Fintype.equivFin (FieldIndex 0 T B)).symm
    let pack (x : SiteValues T B × SiteValues T B) (c : Fin q) :=
      (idx c).1.elim (fun _ => x.1 (idx c).2) (fun _ => x.2 (idx c).2)
    let entry (v : Rows (d+1)) : SiteValues T B × SiteValues T B :=
      (fun a => ρ ^ a.1.val * ∑ j, v j.castSucc * ξ a.2 j,
       fun a => ρ ^ a.1.val * v (Fin.last d))
    let fields (z : Rows q) := (fieldGaussian (H := 0) (T := T) φ ξ ρ (.inl 0) z,
      fieldGaussian (H := 0) (T := T) φ ξ ρ (.inr 0) z)
    have hE := boundary_field_pair (H := 0) (T := T) φ ξ ρ
    have hG := fieldGaussian_pair (H := 0) (T := T) φ ξ ρ 0 0
    intro f L p hf
    let F := fun x => f (pack x)
    have hF : Measurable F := hf.continuous.measurable.comp (measurable_pi_iff.2 fun c => by
      cases h : (idx c).1 <;> simp only [pack,h,Sum.elim_inl,Sum.elim_inr]
      · exact (measurable_pi_apply _).comp measurable_fst
      · exact (measurable_pi_apply _).comp measurable_snd)
    have hpl : Blocks.PLx (fun v => F (entry v)) := by
      apply Blocks.PLx.comp_pl (show Blocks.PLx f from ⟨L,p,hf⟩) (s := fun c v => pack (entry v) c)
      intro c
      cases h : (idx c).1 <;> simp only [pack,entry,h,Sum.elim_inl,Sum.elim_inr]
      · exact Blocks.PLx.const_mul _ (Blocks.PLx.sum Finset.univ fun j _ => (Blocks.PLx.coord _).mul_const _)
      · exact Blocks.PLx.const_mul _ (Blocks.PLx.coord _)
    obtain ⟨A,m,hm⟩ := hpl
    have hmean := Rate.lln_rows_I hI hm
    have hfst (n : ℕ) : MeasurePreserving (fun z : Draw 0 d n => z.1)
        (primitiveLaw 0 (d+1) n) (Measure.pi fun _ : Fin n => Programs.stdPi (d+1)) :=
      measurePreserving_fst
    have hlim := Rate.CvI.transport hI (fun n => (hfst n).measurable) (fun n => (hfst n).map_eq) hmean
    have hint : (∫ v, F (entry v) ∂(Programs.stdPi (d+1))) = ∫ z, F (fields z) ∂(Programs.stdPi q) := by
      calc
        _ = ∫ x, F x ∂((Programs.stdPi (d+1)).map entry) :=
          (integral_map hE.measurable.aemeasurable hF.aestronglyMeasurable).symm
        _ = ∫ x, F x ∂((Programs.stdPi q).map fields) := by rw [hE.map_eq, hG.map_eq]
        _ = _ := integral_map hG.measurable.aemeasurable hF.aestronglyMeasurable
    have hg (z : Rows q) (c : Fin q) : pack (fields z) c = fieldGaussian φ ξ ρ (idx c).1 z (idx c).2 := by
      cases h : (idx c).1 with
      | inl k => simp only [pack,fields,h,hk k,Sum.elim_inl]
      | inr k => simp only [pack,fields,h,hk k,Sum.elim_inr]
    have hzero : (0 : Layer 0) ≠ Fin.last 1 := by
      intro h
      have := congrArg Fin.val h
      simp at this
    have hproj (z : Rows q) : pack (fields z) =
        fun c => fieldGaussian φ ξ ρ (idx c).1 z (idx c).2 := funext (hg z)
    refine Rate.CvI.congr_lim ?_ (hint.trans (by
      simp only [F,hproj]
      rfl))
    refine Rate.CvI.congr ?_ hlim
    intro n z
    apply congrArg (fun y : ℝ => y / n)
    refine Finset.sum_congr rfl fun i _ => congrArg f (funext fun c => ?_)
    have hn : (0 : ℝ) < n := Nat.cast_pos.mpr (Nat.zero_lt_of_lt i.isLt)
    have hin (j : Fin d) : initial (AbcdParam.ntp (0+1)) z (.input i j) = z.1 i j.castSucc := by
      norm_num [initial, Edge.layer, Edge.noise, AbcdParam.ntp, AbcdParam.uniform, hzero]
    have hout : initial (AbcdParam.ntp (0+1)) z (.output i) = (Real.sqrt n)⁻¹ * z.1 i (Fin.last d) := by
      have hexp : -((AbcdParam.ntp (0+1)).a (Fin.last 1) + (AbcdParam.ntp (0+1)).b (Fin.last 1)) =
          -(1/2 : ℝ) := by norm_num [AbcdParam.ntp, AbcdParam.uniform]
      simp only [initial, Edge.layer, Edge.noise, hexp, Real.rpow_neg hn.le, ← Real.sqrt_eq_rpow]
    rcases hc : idx c with ⟨j,a⟩
    cases j with
    | inl k =>
      simp only [pack,entry,idx,fieldRows] at hc ⊢
      simp only [hc,Sum.elim_inl,hk k,Fin.val_zero,preact,
        Ops.linear_apply,mul_one,hin,Finset.mul_sum,mul_assoc]
    | inr k =>
      simp only [pack,entry,idx,fieldRows] at hc ⊢
      simp only [hc,Sum.elim_inr,hk k,Fin.val_zero,upstream,hout]
      field_simp [(Real.sqrt_pos.2 hn).ne'] <;> ring
  -- The remaining network has at least one shared square matrix.
  let q := Fintype.card (FieldIndex H T B)
  let idx := (Fintype.equivFin (FieldIndex H T B)).symm
  let row := fun n (z : Draw H d n) => fieldRows (T := T) φ ξ ρ z
  suffices hbp : ∃ (m : ℕ) (A : Matrix (Fin q) (Fin m) ℝ),
      FieldRate I row (fun z => A *ᵥ z) ∧
      ∀ (j k : Fin (H+1) ⊕ Fin (H+1)) (a b : Site T B), (A * Aᵀ) (fieldSlot j a) (fieldSlot k b) =
        if j = k then fieldCov φ ξ ρ j a b else 0 by
    obtain ⟨m,A,hrow,hcov⟩ := hbp
    intro f L p hf
    refine Rate.CvI.congr_lim (hrow f L p hf) ?_
    let G := fun (z : Rows q) c => fieldGaussian φ ξ ρ (idx c).1 z (idx c).2
    have hm : Measurable G := measurable_pi_iff.2 fun c =>
      (measurable_pi_apply (idx c).2).comp (fieldGaussian φ ξ ρ (idx c).1).continuous.measurable
    calc
      _ = ∫ x, f x ∂((Programs.stdPi m).map (fun z => A *ᵥ z)) :=
        (integral_map (Blocks.measurable_mulVec A).aemeasurable hf.continuous.aestronglyMeasurable).symm
      _ = ∫ x, f x ∂((Programs.stdPi q).map G) := by rw [fieldGram_map φ ξ ρ A hcov]
      _ = _ := integral_map hm.aemeasurable hf.continuous.aestronglyMeasurable
  let N := ((T+1)*B)*(2*H)
  let layout : Site T B × Fin (2*H) ≃ Fin N :=
    (Equiv.prodCongr finProdFinEquiv (Equiv.refl _)).trans finProdFinEquiv
  let slot (a : Site T B) (j : ℕ) := j + (2*H)*(finProdFinEquiv a).val
  let decode (t : ℕ) := if ht : t < N then some (layout.symm ⟨t,ht⟩) else none
  have hslot (a : Site T B) (j : Fin (2*H)) : decode (slot a j.val) = some (a,j) := by
    change (if ht : (layout (a,j)).val < N then some (layout.symm ⟨_,ht⟩) else none) = _
    rw [dif_pos (layout (a,j)).isLt]
    exact congrArg some (layout.symm_apply_apply _)
  let mat (t : ℕ) : Fin H := match decode t with
    | none => ⟨0,Nat.pos_of_ne_zero hdepth⟩
    | some (_,j) => if hj : j.val < H then ⟨j.val,hj⟩ else ⟨H-1-(j.val-H),by omega⟩
  let tr (t : ℕ) := match decode t with
    | none => false
    | some (_,j) => decide (H ≤ j.val)
  let σ (t : ℕ) := match decode t with
    | none => 0
    | some (a,_) => ρ ^ a.1.val
  let pre {k : ℕ} (a : Site T B) (j : ℕ) (w : Rows k) :=
    if j = 0 then ρ ^ a.1.val * ∑ b : Fin d, Programs.eg w b.val * ξ a.2 b
    else Programs.eg w ((d+1) + slot a (j-1))
  let up {k : ℕ} (a : Site T B) (r : ℕ) (w : Rows k) :=
    if r = 0 then ρ ^ a.1.val * Programs.eg w d
    else Programs.eg w ((d+1) + slot a (H+(r-1)))
  let operand (t : ℕ) (w : Rows ((d+1)+t)) := match decode t with
    | none => 0
    | some (a,j) => if j.val < H then φ (pre a j.val w)
      else up a (j.val-H) w * deriv φ (pre a (H-(j.val-H)) w)
  have hget {k : ℕ} (j : ℕ) : Blocks.PLx (fun w : Rows k => Programs.eg w j) := by
    by_cases hj : j < k
    · simpa only [Programs.eg,dif_pos hj] using Blocks.PLx.coord (⟨j,hj⟩ : Fin k)
    · simpa only [Programs.eg,dif_neg hj] using Blocks.PLx.const (n := k) 0
  have hpre {k : ℕ} (a : Site T B) (j : ℕ) : Blocks.PLx (fun w : Rows k => pre a j w) := by
    by_cases hj : j = 0
    · simp only [pre,if_pos hj]
      exact Blocks.PLx.const_mul _ (Blocks.PLx.sum Finset.univ fun b _ => (hget b.val).mul_const _)
    · simpa only [pre,if_neg hj] using hget (k := k) ((d+1) + slot a (j-1))
  have hup {k : ℕ} (a : Site T B) (r : ℕ) : Blocks.PLx (fun w : Rows k => up a r w) := by
    by_cases hr : r = 0
    · simpa only [up,if_pos hr] using Blocks.PLx.const_mul (ρ ^ a.1.val) (hget (k := k) d)
    · simpa only [up,if_neg hr] using hget (k := k) ((d+1) + slot a (H+(r-1)))
  have hop (t : ℕ) : Blocks.PLx (operand t) := by
    cases ht : decode t with
    | none => simpa only [operand,ht] using Blocks.PLx.const (n := (d+1)+t) 0
    | some aj =>
      obtain ⟨a,j⟩ := aj
      by_cases hj : j.val < H
      · simp only [operand,ht,if_pos hj]
        exact Blocks.PLx.comp_pl (activation_pl hs) (s := fun _ w => pre a j.val w) fun _ => hpre a j.val
      · simp only [operand,ht,if_neg hj]
        exact (hup a (j.val-H)).mul (Blocks.PLx.comp_pl hs.derivative
          (s := fun _ w => pre a (H-(j.val-H)) w) fun _ => hpre a _)
  let ro (i : Fin (d+1)) := decide (i.val = d)
  let odd := Programs.IV.oddV ro tr
  have rawSign (b : Fin d) : odd b.val = false := by
    simp only [odd,Programs.IV.oddV,dif_pos (show b.val < d+1 by omega),ro,decide_eq_false_iff_not]
    exact b.isLt.ne
  have readoutSign : odd d = true := by simp [odd,Programs.IV.oddV,ro]
  have lineSign (a : Site T B) (j : ℕ) (hj : j < 2*H) :
      odd ((d+1)+slot a j) = decide (H ≤ j) := by
    have ht := hslot a ⟨j,hj⟩
    simp only [odd,Programs.IV.oddV,dif_neg (show ¬ (d+1)+slot a j < d+1 by omega),
      Nat.add_sub_cancel_left,tr,ht]
  have preEven {k : ℕ} (w : Rows k) (a : Site T B) (j : ℕ) (hj : j ≤ H) :
      pre a j (Programs.flipB odd w) = pre a j w := by
    by_cases h : j = 0
    · simp only [pre,if_pos h,Programs.eg_flipB,rawSign,Programs.pm,Bool.false_eq_true,if_false,one_mul]
    · have hsign : odd ((d+1)+slot a (j-1)) = false := by
        rw [lineSign a _ (by omega)]
        exact decide_eq_false (by omega)
      simp only [pre,if_neg h,Programs.eg_flipB,hsign,Programs.pm,Bool.false_eq_true,if_false,one_mul]
  have upOdd {k : ℕ} (w : Rows k) (a : Site T B) (r : ℕ) (hr : r ≤ H) :
      up a r (Programs.flipB odd w) = - up a r w := by
    by_cases h : r = 0
    · simp [up,h,Programs.eg_flipB,readoutSign,Programs.pm]
    · have hsign : odd ((d+1)+slot a (H+(r-1))) = true := by
        rw [lineSign a _ (by omega)]
        exact decide_eq_true (by omega)
      simp [up,h,Programs.eg_flipB,hsign,Programs.pm]
  have hparity : Programs.IV.BPLikeV tr operand ro N := by
    intro t ht w
    cases hd : decode t with
    | none => simp [operand,tr,hd]
    | some aj =>
      obtain ⟨a,j⟩ := aj
      by_cases hj : j.val < H
      · simpa [operand,tr,hd,hj,not_le.mpr hj,odd] using congrArg φ (preEven w a j.val hj.le)
      · have hr : j.val-H ≤ H := by
          have := j.isLt
          omega
        change operand t (Programs.flipB odd w) = _
        simp only [operand,tr,hd,if_neg hj,decide_eq_true (Nat.le_of_not_lt hj),if_pos rfl,if_true,
          upOdd w a _ hr,preEven w a _ (Nat.sub_le H _),neg_mul]
  have hBP := ProgramsAS.bplike_inputs.{0} s mat tr σ operand 0 1 ro N hop Matrix.PosSemidef.one
    (fun _ _ => rfl) (fun i j hij => by
      have hne : i ≠ j := fun e => hij (congrArg ro e)
      simp [Matrix.one_apply,hne]) hparity
  obtain ⟨⟨G,hG⟩,hinput,hcross,huses,htests,_⟩ := hBP
  let m := (d+1)+N
  let Z := Programs.IV.zBP mat tr σ operand 0 (CFC.sqrt 1) N
  let reg (n : ℕ) (z : Draw H d n) (i : Fin n) := Fin.append (z.1 i)
    (Programs.IV.gvarsV mat tr σ (Programs.IV.liftV operand) Programs.IV.zeroV n z.1 N z.2 i)
  let project (w : Rows m) (c : Fin q) := (idx c).1.elim
    (fun k => pre (idx c).2 k.val w) (fun r => up (idx c).2 r.val w)
  have hproject (c : Fin q) : Blocks.PLx (fun w => project w c) := by
    cases h : (idx c).1 with
    | inl k => simpa only [project,h,Sum.elim_inl] using hpre (k := m) (idx c).2 k.val
    | inr r => simpa only [project,h,Sum.elim_inr] using hup (k := m) (idx c).2 r.val
  have hlaw (n : ℕ) : Programs.IV.ivLaw H n (0 : Rows (d+1)) 1 = primitiveLaw H (d+1) n := by
    have hrow : Programs.IV.ivRow (0 : Rows (d+1)) 1 = Programs.stdPi (d+1) := by
      rw [Programs.IV.ivRow_eq]
      simp
    simp only [Programs.IV.ivLaw,hrow,primitiveLaw]
  suffices hfit :
      (∀ n (z : Draw H d n) i, project (reg n z i) = row n z i) ∧
      ∃ A : Matrix (Fin q) (Fin m) ℝ, (∀ z, project (Z z) = A *ᵥ z) ∧
        ∀ (j k : Fin (H+1) ⊕ Fin (H+1)) (a b : Site T B), (A * Aᵀ) (fieldSlot j a) (fieldSlot k b) =
          if j = k then fieldCov φ ξ ρ j a b else 0 by
    obtain ⟨hexec,A,hlimit,hgram⟩ := hfit
    refine ⟨m,A,?_,hgram⟩
    intro f L p hf
    obtain ⟨L',p',hf'⟩ := Blocks.PLx.comp_pl (show Blocks.PLx f from ⟨L,p,hf⟩)
      (s := fun c w => project w c) hproject
    have h := htests I hI (fun w => f (project w)) L' p' hf'
    intro ε hε
    have h' := h ε hε
    change I (fun n => Programs.IV.ivLaw H n (0 : Rows (d+1)) 1
      {z | ε ≤ |(∑ i, f (project (reg n z i))) / n - ∫ u, f (project (Z u)) ∂(Programs.stdPi m)|}) at h'
    simpa only [hlaw,hexec,hlimit] using h'
  constructor
  · intro n z i
    have hn : (0 : ℝ) < n := Nat.cast_pos.mpr (Nat.zero_lt_of_lt i.isLt)
    have hroot : (n : ℝ)^(-(1/2) : ℝ) = 1 / Real.sqrt n := by
      rw [Real.rpow_neg hn.le, ← Real.sqrt_eq_rpow,one_div]
    let W (a : Site T B) (e : Edge H d n) := ρ ^ a.1.val * initial (AbcdParam.ntp (H+1)) z e
    let h (a : Site T B) (j : ℕ) := preact φ ξ (W a) j a.2
    let u (a : Site T B) (r : ℕ) (i : Fin n) := Real.sqrt n * upstream φ ξ (W a) r a.2 i
    have h0 : (0 : Layer H) ≠ Fin.last (H+1) := by
      intro he
      have := congrArg Fin.val he
      simp at this
    have wi (a : Site T B) (i : Fin n) (b : Fin d) :
        W a (.input i b) = ρ ^ a.1.val * z.1 i b.castSucc := by
      norm_num [W,initial,Edge.layer,Edge.noise,AbcdParam.ntp,AbcdParam.uniform,h0]
    have wm (a : Site T B) (k : Fin H) (i j : Fin n) :
        W a (.middle k i j) = ρ ^ a.1.val * ((1 / Real.sqrt n) * z.2 (k,i,j)) := by
      have hk : k.succ.castSucc.val ≠ 0 := Nat.succ_ne_zero _
      have hscl : -((AbcdParam.ntp (H+1)).a k.succ.castSucc +
          (AbcdParam.ntp (H+1)).b k.succ.castSucc) = -(1/2 : ℝ) := by
        norm_num [AbcdParam.ntp,AbcdParam.uniform,Fin.castSucc_ne_last,hk]
      simp only [W,initial,Edge.layer,Edge.noise,hscl,hroot]
    have wo (a : Site T B) (i : Fin n) :
        W a (.output i) = ρ ^ a.1.val * ((1 / Real.sqrt n) * z.1 i (Fin.last d)) := by
      have hscl : -((AbcdParam.ntp (H+1)).a (Fin.last (H+1)) +
          (AbcdParam.ntp (H+1)).b (Fin.last (H+1))) = -(1/2 : ℝ) := by
        norm_num [AbcdParam.ntp,AbcdParam.uniform]
      simp only [W,initial,Edge.layer,Edge.noise,hscl,hroot]
    let value (t : ℕ) (i : Fin n) := match decode t with
      | none => 0
      | some (a,j) => if j.val < H then h a (j.val+1) i else u a (j.val-H+1) i
    let finitePrefix (t : ℕ) (i : Fin n) := Fin.append (z.1 i) (fun j : Fin t => value j.val i)
    have raw (t : ℕ) (i : Fin n) (b : Fin (d+1)) : Programs.eg (finitePrefix t i) b.val = z.1 i b :=
      (Programs.eg_of_lt (finitePrefix t i) (Fin.castAdd t b)).trans (Fin.append_left _ _ b)
    have lookup (t : ℕ) (i : Fin n) (j : ℕ) (hj : j < t) :
        Programs.eg (finitePrefix t i) ((d+1)+j) = value j i :=
      (Programs.eg_of_lt (finitePrefix t i) (Fin.natAdd (d+1) ⟨j,hj⟩)).trans (Fin.append_right _ _ _)
    have preVal (t : ℕ) (a : Site T B) (j : ℕ) (hj : j ≤ H) (i : Fin n)
        (hr : j ≠ 0 → slot a (j-1) < t) : pre a j (finitePrefix t i) = h a j i := by
      by_cases hz : j = 0
      · subst j
        simp only [pre,if_pos rfl,h,preact,Ops.linear_apply,mul_one,wi,Finset.mul_sum]
        refine Finset.sum_congr rfl fun b _ => ?_
        rw [show Programs.eg (finitePrefix t i) b.val = _ from raw t i b.castSucc]
        ring
      · rw [show pre a j (finitePrefix t i) = _ from if_neg hz, lookup t i _ (hr hz)]
        have hj' : j-1 < H := by omega
        have hd := hslot a (⟨j-1,by omega⟩ : Fin (2*H))
        simp only [value,hd,if_pos hj',show j-1+1 = j by omega]
    have upVal (t : ℕ) (a : Site T B) (r : ℕ) (hr : r ≤ H) (i : Fin n)
        (hpast : r ≠ 0 → slot a (H+(r-1)) < t) : up a r (finitePrefix t i) = u a r i := by
      by_cases hz : r = 0
      · subst r
        simp only [up,if_pos rfl,u,upstream,wo]
        rw [show Programs.eg (finitePrefix t i) d = _ from raw t i (Fin.last d)]
        field_simp [(Real.sqrt_pos.2 hn).ne'] <;> ring
      · rw [show up a r (finitePrefix t i) = _ from if_neg hz,lookup t i _ (hpast hz)]
        have hd := hslot a (⟨H+(r-1),by omega⟩ : Fin (2*H))
        simp only [value,hd,if_neg (show ¬ H+(r-1) < H by omega),
          show H+(r-1)-H+1 = r by omega]
    have finiteRegisters (t : ℕ) (ht : t ≤ N) : Programs.IV.gvarsV mat tr σ (Programs.IV.liftV operand)
        Programs.IV.zeroV n z.1 t z.2 = fun i j => value j.val i := by
      induction t with
      | zero =>
        funext i j
        exact Fin.elim0 j
      | succ t ih =>
        have hlt : t < N := ht
        have ih' := ih hlt.le
        funext i j
        refine Fin.lastCases ?_ (fun b => ?_) j
        · obtain ⟨⟨a,j⟩,he⟩ := layout.surjective (⟨t,hlt⟩ : Fin N)
          have heq : slot a j.val = t := congrArg Fin.val he
          have hd : decode t = some (a,j) := heq ▸ hslot a j
          have hprev (v : ℕ) (hv : v < j.val) : slot a v < t := by
            rw [← heq]
            exact Nat.add_lt_add_right hv _
          have hprefix (b : Fin n) : Fin.append (z.1 b) (fun c : Fin t => value c.val b) = finitePrefix t b := rfl
          rw [Programs.IV.gvarsV]
          simp only [Fin.snoc_last,Fin.val_last,ih']
          by_cases hj : j.val < H
          · have hin (i : Fin n) : operand t (finitePrefix t i) = φ (h a j.val i) := by
              simp only [operand,hd,if_pos hj]
              rw [preVal t a j.val hj.le i (fun hz => hprev _ (by omega))]
            simp only [mat,tr,σ,hd,dif_pos hj,decide_eq_false (not_le.mpr hj),Bool.false_eq_true,
              if_false,Ops.linear_apply,Programs.IV.inpV,Programs.IV.liftV]
            have hop (x : Fin n) : operand t (Fin.append (z.1 x) fun c : Fin t => value c.val x) =
                φ (h a j.val x) := hin x
            simp only [hop]
            simp only [value,hd,if_pos hj,h,preact,dif_pos hj,Ops.linear_apply,Programs.blk,wm,mul_one,
              Finset.sum_mul]
            exact Finset.sum_congr rfl fun _ _ => by ring
          · let r := j.val-H
            have hr : r < H := by
              have := j.isLt
              dsimp [r]
              omega
            have hin (i : Fin n) : operand t (finitePrefix t i) =
                u a r i * deriv φ (h a (H-r) i) := by
              simp only [operand,hd,if_neg hj]
              change up a r (finitePrefix t i) * deriv φ (pre a (H-r) (finitePrefix t i)) = _
              have hpos : r ≠ 0 → H+(r-1) < j.val := by
                dsimp only [r]
                omega
              rw [upVal t a r hr.le i (fun hr0 => hprev _ (hpos hr0)),
                preVal t a (H-r) (Nat.sub_le H r) i (fun _ => hprev _ (by omega))]
            simp only [mat,tr,σ,hd,dif_neg hj,decide_eq_true (Nat.le_of_not_lt hj),if_pos rfl,
              if_true,Ops.linearT_apply,Programs.IV.inpV,Programs.IV.liftV]
            have hop (x : Fin n) : operand t (Fin.append (z.1 x) fun c : Fin t => value c.val x) =
                u a r x * deriv φ (h a (H-r) x) := hin x
            simp only [hop]
            simp only [value,hd,if_neg hj,show j.val-H = r from rfl,u,upstream,dif_pos hr,
              Ops.linearT_apply,wm,Programs.blk,mul_one,Finset.sum_mul,Finset.mul_sum,h]
            exact Finset.sum_congr rfl fun _ _ => by ring
        · simp only [Programs.IV.gvarsV,Fin.snoc_castSucc,ih',Fin.val_castSucc]
    have ready (a : Site T B) (b : ℕ) (hb : b < 2*H) : slot a b < N :=
      (layout (a,⟨b,hb⟩)).isLt
    have hreg : reg n z i = finitePrefix N i := by simp only [reg,finiteRegisters N le_rfl,finitePrefix]
    funext c
    rcases hc : idx c with ⟨j,a⟩
    cases j with
    | inl k =>
      simp only [project,row,fieldRows,idx] at hc ⊢
      simp only [hc,Sum.elim_inl,hreg]
      exact preVal N a k.val (Nat.le_of_lt_succ k.isLt) i
        (fun _ => ready a _ (by omega))
    | inr r =>
      simp only [project,row,fieldRows,idx] at hc ⊢
      simp only [hc,Sum.elim_inr,hreg]
      exact upVal N a r.val (Nat.le_of_lt_succ r.isLt) i
        (fun _ => ready a _ (by omega))
  let A : Matrix (Fin q) (Fin m) ℝ := fun c t => project (fun b => G b t) c
  have hz (v : Rows m) : Z v = Programs.mv G v := by
    have he : Fin.append (0 : Rows (d+1)) (0 : Rows N) = (0 : Rows m) := by
      funext c
      exact Fin.addCases (fun b => Fin.append_left _ _ b) (fun b => Fin.append_right _ _ b) c
    exact (hG v).trans (by rw [he,zero_add])
  have hlin (v : Rows m) (b : ℕ) : Programs.eg (Z v) b =
      ∑ t, Programs.eg (fun j => G j t) b * v t := by
    by_cases hb : b < m <;> simp [hz,Programs.mv,Programs.eg,hb]
  have hpreLin (a : Site T B) (k : ℕ) (v : Rows m) : pre a k (Z v) =
      ∑ t, pre a k (fun j => G j t) * v t := by
    by_cases hk : k = 0
    · simp only [pre,if_pos hk,hlin,Finset.sum_mul,Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun t _ => Finset.sum_congr rfl fun b _ => ?_
      ring
    · simpa only [pre,if_neg hk] using hlin v ((d+1)+slot a (k-1))
  have hupLin (a : Site T B) (r : ℕ) (v : Rows m) : up a r (Z v) =
      ∑ t, up a r (fun j => G j t) * v t := by
    by_cases hr : r = 0
    · simp only [up,if_pos hr,hlin,Finset.mul_sum,mul_assoc]
    · simpa only [up,if_neg hr] using hlin v ((d+1)+slot a (H+(r-1)))
  refine ⟨A,?_,?_⟩
  · intro v
    funext c
    cases h : (idx c).1 with
    | inl k => simpa only [A,project,h,Sum.elim_inl,Matrix.mulVec,dotProduct] using hpreLin (idx c).2 k.val v
    | inr r => simpa only [A,project,h,Sum.elim_inr,Matrix.mulVec,dotProduct] using hupLin (idx c).2 r.val v
  let F (k : Fin (H+1)) : Matrix (Site T B) (Fin m) ℝ := fun a => A (fieldSlot (.inl k) a)
  let U (r : Fin (H+1)) : Matrix (Site T B) (Fin m) ℝ := fun a => A (fieldSlot (.inr r) a)
  let raw (i : Fin (d+1)) := G (Fin.castAdd N i)
  let useRow (a : Site T B) (j : Fin (2*H)) := G (Fin.natAdd (d+1) (layout (a,j)))
  let cut (t : Fin N) (v : Rows m) (c : Fin ((d+1)+t.val)) :=
    Z v (Fin.castLE (Nat.add_le_add_left t.isLt.le (d+1)) c)
  let arg (a : Site T B) (j : Fin (2*H)) (v : Rows m) :=
    operand (layout (a,j)).val (cut (layout (a,j)) v)
  let scale (a : Site T B) := ρ ^ a.1.val
  let fidx (k : Fin H) : Fin (2*H) := ⟨k.val,by omega⟩
  let uidx (r : Fin H) : Fin (2*H) := ⟨H+r.val,by omega⟩
  have primal (k : Fin (H+1)) (a : Site T B) (s : Fin m) :
      F k a s = pre a k.val (fun i => G i s) := by
      simp [F,A,project,fieldSlot,idx]
      rfl
  have reverse (r : Fin (H+1)) (a : Site T B) (s : Fin m) :
      U r a s = up a r.val (fun i => G i s) := by
      simp [U,A,project,fieldSlot,idx]
      rfl
  have fval (k : Fin (H+1)) (a : Site T B) (v : Rows m) :
      pre a k.val (Z v) = (F k *ᵥ v) a := by
    simpa only [Matrix.mulVec,dotProduct,primal] using hpreLin a k.val v
  have uval (r : Fin (H+1)) (a : Site T B) (v : Rows m) :
      up a r.val (Z v) = (U r *ᵥ v) a := by
    simpa only [Matrix.mulVec,dotProduct,reverse] using hupLin a r.val v
  have fzero (a : Site T B) : F 0 a = scale a • ∑ i : Fin d, ξ a.2 i • raw i.castSucc := by
    funext s
    simp only [primal,Fin.val_zero,pre,if_pos rfl,Pi.smul_apply,Finset.sum_apply,smul_eq_mul,scale]
    apply congrArg (_ * ·)
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [show Programs.eg (fun j => G j s) i.val = raw i.castSucc s from
      Programs.eg_of_lt _ (Fin.castAdd N i.castSucc)]
    exact mul_comm _ _
  have uzero (a : Site T B) : U 0 a = scale a • raw (Fin.last d) := by
    funext s
    simp only [reverse,Fin.val_zero,up,if_pos rfl,Pi.smul_apply,smul_eq_mul,scale]
    exact congrArg (_ * ·) (Programs.eg_of_lt (fun i => G i s) (Fin.castAdd N (Fin.last d)))
  have fsucc (k : Fin H) (a : Site T B) : F k.succ a = useRow a (fidx k) := by
    funext s
    simp only [primal,pre,Fin.val_succ,Nat.succ_ne_zero,if_false,Nat.add_sub_cancel]
    exact Programs.eg_of_lt (fun i => G i s) (Fin.natAdd (d+1) (layout (a,fidx k)))
  have usucc (r : Fin H) (a : Site T B) : U r.succ a = useRow a (uidx r) := by
    funext s
    simp only [reverse,up,Fin.val_succ,Nat.succ_ne_zero,if_false,Nat.add_sub_cancel]
    exact Programs.eg_of_lt (fun i => G i s) (Fin.natAdd (d+1) (layout (a,uidx r)))
  have zgram (i j : Fin m) : G i ⬝ᵥ G j =
      ∫ v, Z v i * Z v j ∂(Programs.stdPi m) := by
    simpa only [hz,dotProduct] using (Programs.integral_mv_mul G i j).symm
  have iraw (i j : Fin (d+1)) : raw i ⬝ᵥ raw j = if i = j then 1 else 0 := by
    change G (Fin.castAdd N i) ⬝ᵥ G (Fin.castAdd N j) = _
    rw [zgram]
    simpa only [Pi.zero_apply,sub_zero,Matrix.one_apply] using hinput i j
  have icross (i : Fin (d+1)) (a : Site T B) (j : Fin (2*H)) : raw i ⬝ᵥ useRow a j = 0 := by
    change G _ ⬝ᵥ G _ = 0
    rw [zgram]
    simpa only [Pi.zero_apply,sub_zero] using hcross i (layout (a,j))
  have decodeAt (a : Site T B) (j : Fin (2*H)) : decode (layout (a,j)).val = some (a,j) := hslot a j
  have layoutVal (a : Site T B) (j : Fin (2*H)) : (layout (a,j)).val = slot a j.val := rfl
  have classes (a b : Site T B) (i j : Fin (2*H)) :
      (mat (layout (a,i)) = mat (layout (b,j)) ∧ tr (layout (a,i)) = tr (layout (b,j))) ↔ i = j := by
    by_cases he : i = j
    · subst j
      simp [mat,tr,decodeAt]
    · refine iff_of_false ?_ he
      rintro ⟨hm,ht⟩
      have hv := congrArg Fin.val hm
      simp only [mat,decodeAt] at hv
      simp only [tr,decodeAt] at ht
      apply he
      apply Fin.ext
      by_cases hi : i.val < H <;> by_cases hj : j.val < H
      · simpa only [dif_pos hi,dif_pos hj] using hv
      · simp [hi,hj,not_le.mpr hi,Nat.le_of_not_lt hj] at ht
      · simp [hi,hj,Nat.le_of_not_lt hi,not_le.mpr hj] at ht
      · simp only [dif_neg hi,dif_neg hj] at hv
        omega
  have iuse (a b : Site T B) (i j : Fin (2*H)) : useRow a i ⬝ᵥ useRow b j =
      if i = j then scale a * scale b * ∫ v, arg a i v * arg b j v ∂(Programs.stdPi m) else 0 := by
    change G _ ⬝ᵥ G _ = _
    rw [zgram]
    simpa only [classes,σ,decodeAt,scale,arg,cut] using huses (layout (a,i)) (layout (b,j))
  have getCut (t : Fin N) (v : Rows m) (j : ℕ) (hj : j < (d+1)+t.val) :
      Programs.eg (cut t v) j = Programs.eg (Z v) j := by
    have hj' : j < m := hj.trans_le (Nat.add_le_add_left t.isLt.le _)
    have hj'' : j < d+1+N := hj'
    simp only [Programs.eg,dif_pos hj,dif_pos hj'',cut]
    rfl
  have preCut (a : Site T B) (t : Fin N) (v : Rows m) (j : ℕ)
      (hj : j ≠ 0 → slot a (j-1) < t.val) : pre a j (cut t v) = pre a j (Z v) := by
    by_cases hz' : j = 0
    · simp only [pre,if_pos hz']
      apply congrArg (_ * ·)
      refine Finset.sum_congr rfl fun b _ => ?_
      rw [getCut t v b.val (by omega)]
    · simpa only [pre,if_neg hz'] using getCut t v ((d+1)+slot a (j-1))
        (Nat.add_lt_add_left (hj hz') _)
  have upCut (a : Site T B) (t : Fin N) (v : Rows m) (r : ℕ)
      (hr : r ≠ 0 → slot a (H+(r-1)) < t.val) : up a r (cut t v) = up a r (Z v) := by
    by_cases hz' : r = 0
    · simp only [up,if_pos hz',getCut t v d (by omega)]
    · simpa only [up,if_neg hz'] using getCut t v ((d+1)+slot a (H+(r-1)))
        (Nat.add_lt_add_left (hr hz') _)
  have farg (a : Site T B) (k : Fin H) (v : Rows m) :
      arg a (fidx k) v = φ ((F k.castSucc *ᵥ v) a) := by
    simp only [arg,operand,decodeAt,fidx,if_pos k.isLt]
    rw [preCut,← fval k.castSucc]
    · rfl
    · intro hk
      simp only [layoutVal,slot,fidx]
      omega
  let partner (r : Fin (H+1)) : Fin (H+1) := ⟨H-r.val,Nat.lt_succ_of_le (Nat.sub_le _ _)⟩
  let gated (r : Fin (H+1)) (v : Rows m) := gate φ (F (partner r) *ᵥ v,U r *ᵥ v)
  have uarg (a : Site T B) (r : Fin H) (v : Rows m) :
      arg a (uidx r) v = gated r.castSucc v a := by
    have hnr : ¬ H+r.val < H := by omega
    simp only [arg,operand,decodeAt,uidx,if_neg hnr,Nat.add_sub_cancel_left,gated,gate]
    have hprecede : H-r.val ≠ 0 → slot a (H-r.val-1) < (layout (a,uidx r)).val := by
      intro h0
      simp only [layoutVal,slot,uidx]
      omega
    have hprior : r.val ≠ 0 → slot a (H+(r.val-1)) < (layout (a,uidx r)).val := by
      intro hr
      simp only [layoutVal,slot,uidx]
      omega
    rw [upCut a _ v r.val hprior,preCut a _ v (H-r.val) hprecede,← uval r.castSucc,← fval (partner r.castSucc)]
    exact mul_comm _ _
  have rawF (i : Fin d) (a : Site T B) : raw i.castSucc ⬝ᵥ F 0 a = scale a * ξ a.2 i := by
    simp [fzero,dotProduct_smul,dotProduct_sum,iraw,smul_eq_mul,mul_ite]
  have FF₀ : F 0 * (F 0)ᵀ = fieldCov (H := H) φ ξ ρ (.inl 0) := by
    ext a b
    change F 0 a ⬝ᵥ F 0 b = ρ ^ (a.1.val+b.1.val) * ∑ i, ξ a.2 i * ξ b.2 i
    rw [fzero a,smul_dotProduct,sum_dotProduct]
    simp only [smul_dotProduct,rawF,smul_eq_mul,pow_add,scale,Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by ring
  have UU₀ : U 0 * (U 0)ᵀ = fieldCov (H := H) φ ξ ρ (.inr 0) := by
    ext a b
    change U 0 a ⬝ᵥ U 0 b = ρ ^ (a.1.val+b.1.val) * 1
    simp [uzero,smul_dotProduct,dotProduct_smul,iraw,pow_add,scale]
    ring
  have FU₀ (a b : Site T B) : F 0 a ⬝ᵥ U 0 b = 0 := by
    simp [fzero,uzero,smul_dotProduct,dotProduct_smul,sum_dotProduct,iraw,Fin.castSucc_ne_last]
  have F₀useRow (a b : Site T B) (j : Fin (2*H)) : F 0 a ⬝ᵥ useRow b j = 0 := by
    simp [fzero,smul_dotProduct,sum_dotProduct,icross]
  have U₀useRow (a b : Site T B) (j : Fin (2*H)) : U 0 a ⬝ᵥ useRow b j = 0 := by
    simp [uzero,smul_dotProduct,icross]
  have orth (k r : Fin (H+1)) : F k * (U r)ᵀ = 0 := by
    ext a b
    change F k a ⬝ᵥ U r b = 0
    cases k using Fin.cases with
    | zero =>
      cases r using Fin.cases with
      | zero => exact FU₀ a b
      | succ r => simpa only [usucc] using F₀useRow a b (uidx r)
    | succ k =>
      cases r using Fin.cases with
      | zero => rw [dotProduct_comm,fsucc,U₀useRow]
      | succ r =>
        have hne : fidx k ≠ uidx r := by
          intro he
          have hv := congrArg Fin.val he
          change k.val = H+r.val at hv
          have := k.isLt
          omega
        simp only [fsucc,usucc,iuse,if_neg hne]
  let γ := Programs.stdPi m
  have secondMap (X : Rows m → SiteValues T B) (hX : Measurable X) (a b : Site T B) :
      second (γ.map X) a b = ∫ v, X v a * X v b ∂γ :=
    integral_map hX.aemeasurable ((measurable_pi_apply a).mul (measurable_pi_apply b)).aestronglyMeasurable
  have hpreLaw (k : Fin (H+1)) : normal (fieldCov (T := T) φ ξ ρ (.inl k)) =
      preLaw T φ ξ ρ k.val := by
    obtain ⟨k,hk⟩ := k
    cases k <;> rfl
  have Fgram (k : Fin (H+1)) : F k * (F k)ᵀ = fieldCov φ ξ ρ (.inl k) := by
    induction k using Fin.induction with
    | zero => exact FF₀
    | succ k ih =>
      let X (v : Rows m) (a : Site T B) := φ ((F k.castSucc *ᵥ v) a)
      have hpush : Measurable (fun w : SiteValues T B => fun a => φ (w a)) :=
        measurable_pi_iff.2 fun a => hs.diff.continuous.measurable.comp (measurable_pi_apply a)
      have hX : Measurable X := hpush.comp (Blocks.measurable_mulVec _)
      have hx : γ.map X = pushActivation φ (preLaw T φ ξ ρ k.val) := by
        change γ.map ((fun w : SiteValues T B => fun a => φ (w a)) ∘ (fun v => F k.castSucc *ᵥ v)) = _
        rw [← Measure.map_map hpush (Blocks.measurable_mulVec _),(normal_of_rows _).map_eq,ih,hpreLaw] <;> rfl
      ext a b
      change F k.succ a ⬝ᵥ F k.succ b =
        ρ ^ (a.1.val+b.1.val) * second (pushActivation φ (preLaw T φ ξ ρ k.val)) a b
      simp only [fsucc,iuse,if_pos rfl,if_true,farg,← hx,secondMap X hX,scale,pow_add]
      rfl
  obtain ⟨Ld,pd,hd⟩ := hs.derivative
  have hcont : Continuous (deriv φ) := hd.continuous.comp
    (continuous_pi_iff.2 fun _ : Fin 1 => (continuous_id : Continuous (fun x : ℝ => x)))
  have hgate : Measurable (gate (T := T) (B := B) φ) := measurable_pi_iff.2 fun a =>
    (hcont.measurable.comp ((measurable_pi_apply a).comp measurable_fst)).mul
      ((measurable_pi_apply a).comp measurable_snd)
  have joint (r : Fin (H+1)) := orthogonal_field_pair (F (partner r)) (U r) (orth (partner r) r)
  have gateLaw (r : Fin (H+1)) (hr : U r * (U r)ᵀ = fieldCov φ ξ ρ (.inr r)) :
      γ.map (gated r) = backLaw H T φ ξ ρ r.val := by
    change γ.map (gate φ ∘ (fun v => (F (partner r) *ᵥ v,U r *ᵥ v))) = _
    rw [← Measure.map_map hgate (joint r).measurable,(joint r).map_eq,Fgram,hpreLaw,hr]
    obtain ⟨r,hr'⟩ := r
    cases r <;> rfl
  have Ugram (r : Fin (H+1)) : U r * (U r)ᵀ = fieldCov φ ξ ρ (.inr r) := by
    induction r using Fin.induction with
    | zero => exact UU₀
    | succ r ih =>
      ext a b
      change U r.succ a ⬝ᵥ U r.succ b =
        ρ ^ (a.1.val+b.1.val) * second (backLaw H T φ ξ ρ r.val) a b
      have hgate' : Measurable (gated r.castSucc) := hgate.comp (joint r.castSucc).measurable
      have hy : γ.map (gated r.castSucc) = backLaw H T φ ξ ρ r.val := gateLaw r.castSucc ih
      simp only [usucc,iuse,if_pos rfl,if_true,uarg,← hy,secondMap _ hgate',scale,pow_add]
      rfl
  have separate (P : Fin (H+1) → Matrix (Site T B) (Fin m) ℝ) (w : Fin H → Fin (2*H))
      (hi : Function.Injective w) (hp : ∀ k a, P k.succ a = useRow a (w k))
      (h₀ : ∀ a b j, P 0 a ⬝ᵥ useRow b j = 0) (i j : Fin (H+1)) (hne : i ≠ j) (a b : Site T B) :
      P i a ⬝ᵥ P j b = 0 := by
    cases i using Fin.cases with
    | zero =>
      cases j using Fin.cases with
      | zero => exact (hne rfl).elim
      | succ j => rw [hp,h₀]
    | succ i =>
      cases j using Fin.cases with
      | zero => rw [hp,dotProduct_comm,h₀]
      | succ j =>
        have hne' : w i ≠ w j := fun e => hne (congrArg Fin.succ (hi e))
        simp only [hp,iuse,if_neg hne']
  have hfidx : Function.Injective fidx := fun _ _ h => Fin.ext (by simpa [fidx] using congrArg Fin.val h)
  have huidx : Function.Injective uidx := by
    intro i j h
    exact Fin.ext (Nat.add_left_cancel (show H+i.val = H+j.val from congrArg Fin.val h))
  intro j l a b
  cases j with
  | inl k =>
    cases l with
    | inl k' =>
      by_cases he : k = k'
      · subst k'
        rw [if_pos rfl]
        exact congrFun (congrFun (Fgram k) a) b
      · have hne : (Sum.inl k : Fin (H+1) ⊕ Fin (H+1)) ≠ Sum.inl k' := fun h => he (Sum.inl.inj h)
        rw [if_neg hne]
        exact separate F fidx hfidx fsucc F₀useRow k k' he a b
    | inr r =>
      simp only [Sum.inl_ne_inr,if_false]
      exact congrFun (congrFun (orth k r) a) b
  | inr r =>
    cases l with
    | inl k =>
      simp only [Sum.inr_ne_inl,if_false]
      change U r a ⬝ᵥ F k b = 0
      exact (dotProduct_comm _ _).trans (congrFun (congrFun (orth k r) b) a)
    | inr r' =>
      by_cases he : r = r'
      · subst r'
        rw [if_pos rfl]
        exact congrFun (congrFun (Ugram r) a) b
      · have hne : (Sum.inr r : Fin (H+1) ⊕ Fin (H+1)) ≠ Sum.inr r' := fun h => he (Sum.inr.inj h)
        rw [if_neg hne]
        exact separate U uidx huidx usucc U₀useRow r r' he a b

/-- Joint ungated BP rows for all forward and transposed matrix uses [TP4b:755–780]. -/
private theorem bp_field_law {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) (ρ : ℝ) :
    let idx := (Fintype.equivFin (FieldIndex H T B)).symm
    let row := fun n (z : Draw H d n) (i : Fin n) c =>
      let (j, a) := idx c
      let W := fun e => ρ ^ a.1.val * initial (AbcdParam.ntp (H+1)) z e
      j.elim (fun k => preact φ ξ W k.val a.2 i)
        (fun r => Real.sqrt n * upstream φ ξ W r.val a.2 i)
    Programs.Outer.LawConv (primitiveLaw H (d+1)) row
      (fun z c => fieldGaussian φ ξ ρ (idx c).1 z (idx c).2) := by
  exact bp_field_rate (T := T) φ ξ R hs ρ Rate.rateIdeal_probRate

/-- The BP-like Gaussian row before marginal identification [TP4b:755–780, eqn:hatketcovar]. -/
private theorem frozen_bp_row {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) (ρ : ℝ) :
    ∃ (q : ℕ) (h u : ℕ → C(Rows q, SiteValues T B)),
      let γ := Programs.stdPi q
      let x := fun k z a => φ (h k z a)
      let g := fun r z => gate φ (h (H-r) z, u r z)
      γ.map (h 0) = preLaw T φ ξ ρ 0 ∧
      (∀ k < H, γ.map (h (k+1)) = normal (decayCov ρ (second (γ.map (x k))))) ∧
      (∀ r ≤ H, γ.map (fun z => (h (H-r) z, u r z)) = (γ.map (h (H-r))).prod
        (if r = 0 then normal (decayCov ρ (fun _ _ => 1))
         else normal (decayCov ρ (second (γ.map (g (r-1))))))) ∧
      ∀ r ≤ H, ∀ k ≤ H,
        let Φ := fun z => packPass (g r z) (x k z)
        Programs.Outer.CoordPL Φ ∧ Programs.Outer.LawConv (primitiveLaw H (d+1))
          (fun _ => passRows (T := T) φ ξ ρ r k) Φ := by
  classical
  let q := Fintype.card (FieldIndex H T B)
  let γ := Programs.stdPi q
  let depth (k : ℕ) : Fin (H+1) := ⟨min k H, Nat.lt_succ_of_le (min_le_right _ _)⟩
  let h (k : ℕ) := fieldGaussian (T := T) φ ξ ρ (.inl (depth k))
  let u (r : ℕ) := fieldGaussian (T := T) φ ξ ρ (.inr (depth r))
  let x (k : ℕ) (z : Rows q) (a : Site T B) := φ (h k z a)
  let g (r : ℕ) (z : Rows q) := gate φ (h (H-r) z, u r z)
  have forwardCov (j : Fin (H+1)) : normal (fieldCov (T := T) φ ξ ρ (.inl j)) =
      preLaw T φ ξ ρ j.val := by
    obtain ⟨j,hj⟩ := j
    cases j <;> rfl
  have hmap (k : ℕ) (hk : k ≤ H) : γ.map (h k) = preLaw T φ ξ ρ k := by
    let j : Fin (H+1) ⊕ Fin (H+1) := .inl (depth k)
    have hsel : MeasurePreserving (fun z a => z (fieldSlot j a)) γ (Programs.stdG (Site T B)) :=
      ⟨measurable_pi_iff.2 fun _ => measurable_pi_apply _, Programs.stdG_map_comp (g := fieldSlot j)
        (fun a b hab => (Prod.mk.inj ((Fintype.equivFin _).injective hab)).2)⟩
    have hm := ((sample_normal (fieldCov φ ξ ρ j)).comp hsel).map_eq
    change γ.map (h k) = normal (fieldCov φ ξ ρ j) at hm
    exact hm.trans (by simpa only [j, depth, min_eq_left hk] using forwardCov (depth k))
  have hx (k : ℕ) (hk : k ≤ H) : γ.map (x k) = pushActivation φ (preLaw T φ ξ ρ k) := by
    rw [← hmap k hk]
    exact (Measure.map_map
      (measurable_pi_iff.2 fun a => hs.diff.continuous.measurable.comp (measurable_pi_apply a))
      (h k).continuous.measurable).symm
  have hj (r : ℕ) : γ.map (fun z => (h (H-r) z, u r z)) =
      (preLaw T φ ξ ρ (H-r)).prod (normal (fieldCov φ ξ ρ (.inr (depth r)))) := by
    rw [(fieldGaussian_pair (T := T) φ ξ ρ (depth (H-r)) (depth r)).map_eq]
    rw [forwardCov]
    simp only [depth, min_eq_left (Nat.sub_le H r)]
  obtain ⟨L,p,hd⟩ := hs.derivative
  have hd' : Continuous (deriv φ) := hd.continuous.comp
    (continuous_pi_iff.2 fun _ : Fin 1 => (continuous_id : Continuous (fun z : ℝ => z)))
  have hmGate : Measurable (gate (T := T) (B := B) φ) := measurable_pi_iff.2 fun a =>
    (hd'.measurable.comp ((measurable_pi_apply a).comp measurable_fst)).mul
      ((measurable_pi_apply a).comp measurable_snd)
  have hg (r : ℕ) (hr : r ≤ H) : γ.map (g r) = backLaw H T φ ξ ρ r := by
    rw [show γ.map (g r) = (γ.map (fun z => (h (H-r) z, u r z))).map (gate φ) from
      (Measure.map_map hmGate ((h _).continuous.measurable.prodMk (u _).continuous.measurable)).symm,
      hj r]
    cases r <;> simp [backLaw, fieldCov, depth, min_eq_left hr] <;> rfl
  refine ⟨q, h, u, hmap 0 (Nat.zero_le _), ?_, ?_, ?_⟩
  · intro k hk
    change γ.map (h (k+1)) = normal (decayCov ρ (second (γ.map (x k))))
    rw [hmap (k+1) hk, hx k hk.le, preLaw]
  · intro r hr
    change γ.map (fun z => (h (H-r) z, u r z)) = (γ.map (h (H-r))).prod
      (if r = 0 then _ else normal (decayCov ρ (second (γ.map (g (r-1))))))
    rw [hj r, hmap _ (Nat.sub_le _ _)]
    cases r with
    | zero => simp [fieldCov, depth]
    | succ r =>
      simp only [Nat.succ_ne_zero, if_false, Nat.add_sub_cancel, hg r (by omega)]
      simp [fieldCov, depth, min_eq_left hr]
  · intro r hr k hk
    let idx := (Fintype.equivFin (FieldIndex H T B)).symm
    let G (z : Rows q) (c : Fin q) := fieldGaussian φ ξ ρ (idx c).1 z (idx c).2
    let project (w : Rows q) := packPass
      (fun a => deriv φ (w (fieldSlot (.inl (depth (H-r))) a)) * w (fieldSlot (.inr (depth r)) a))
      (fun a => φ (w (fieldSlot (.inl (depth k)) a)))
    have hproj : Programs.Outer.CoordPL project := by
      intro c
      refine Fin.addCases (fun b => ?_) (fun b => ?_) c
      · simp only [project, packPass, Fin.append_left, Function.comp_apply]
        exact (Blocks.PLx.comp_pl hs.derivative (s := fun _ w =>
          w (fieldSlot (.inl (depth (H-r))) (finProdFinEquiv.symm b))) fun _ =>
            Blocks.PLx.coord _).mul (Blocks.PLx.coord _)
      · simp only [project, packPass, Fin.append_right, Function.comp_apply]
        exact Blocks.PLx.comp_pl (activation_pl hs) (s := fun _ w =>
          w (fieldSlot (.inl (depth k)) (finProdFinEquiv.symm b))) fun _ => Blocks.PLx.coord _
    have hG : Programs.Outer.CoordPL G := by
      intro c
      change Blocks.PLx (fun z : Rows q => ∑ b : Site T B,
        CFC.sqrt (fieldCov φ ξ ρ (idx c).1) (idx c).2 b * z (fieldSlot (idx c).1 b))
      exact Blocks.PLx.sum Finset.univ fun b _ => Blocks.PLx.const_mul _ (Blocks.PLx.coord _)
    have hket (z : Rows q) : project (G z) = packPass (g r z) (x k z) := by
      simp [project, G, idx, fieldSlot, g, x, h, u]
      rfl
    change Programs.Outer.CoordPL (fun z => packPass (g r z) (x k z)) ∧ _
    refine ⟨?_, ?_⟩
    · simpa only [hket] using hproj.comp hG
    · intro f C p hf
      obtain ⟨A,m,hm⟩ := Blocks.PLx.comp_pl (show Blocks.PLx f from ⟨C,p,hf⟩)
        (s := fun c w => project w c) hproj
      have hc := bp_field_law (T := T) φ ξ R hs ρ (fun w => f (project w)) A m hm
      have he (n : ℕ) (z : Draw H d n) (i : Fin n) :
          project (fun c =>
            let (j,a) := idx c
            let W := fun e => ρ ^ a.1.val * initial (AbcdParam.ntp (H+1)) z e
            j.elim (fun b => preact φ ξ W b.val a.2 i)
              (fun b => Real.sqrt n * upstream φ ξ W b.val a.2 i)) =
            passRows (T := T) φ ξ ρ r k z i := by
        simp only [project, passRows]
        congr 1 <;> funext a
        · simp only [idx, fieldSlot, Equiv.symm_apply_apply, Sum.elim_inl, Sum.elim_inr, depth,
            sensitivity, min_eq_left hr, min_eq_left (Nat.sub_le H r), show H-(H-r) = r by omega]
          ring
        · simp only [idx, fieldSlot, Equiv.symm_apply_apply, Sum.elim_inl, depth, min_eq_left hk]
      change Programs.CvP _ _ (∫ z, f (packPass (g r z) (x k z)) ∂γ)
      simp only [← hket]
      apply hc.congr
      intro n z
      exact congrArg (fun v : ℝ => v / n) (Finset.sum_congr rfl fun i _ => congrArg f (he n z i))

/-- Push the Gaussian row recursions through the activation and the reverse derivative gate. -/
private theorem pass_marginals {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) (ρ : ℝ) {r k : ℕ} (hr : r ≤ H) (hk : k ≤ H) :
    ∃ (q : ℕ) (Φ : Rows q → PassRow T B), Programs.Outer.CoordPL Φ ∧
      Programs.Outer.LawConv (primitiveLaw H (d+1)) (fun _ => passRows φ ξ ρ r k) Φ ∧
      MeasurePreserving (fun z => passLeft (Φ z)) (Programs.stdPi q) (backLaw H T φ ξ ρ r) ∧
      MeasurePreserving (fun z => passRight (Φ z)) (Programs.stdPi q)
        (pushActivation φ (preLaw T φ ξ ρ k)) := by
  obtain ⟨q,h,u,h₀,hstep,hjoint,hrows⟩ := frozen_bp_row (T := T) φ ξ R hs ρ
  let γ := Programs.stdPi q
  let act := fun v : SiteValues T B => fun a => φ (v a)
  let x := fun j z => act (h j z)
  let pair := fun j (z : Rows q) => (h (H-j) z, u j z)
  let g := fun j z => gate φ (pair j z)
  have hmact : Measurable act := measurable_pi_iff.2 fun a =>
    hs.diff.continuous.measurable.comp (measurable_pi_apply a)
  obtain ⟨L,p,hd⟩ := hs.derivative
  have hd' : Continuous (deriv φ) := hd.continuous.comp
    (continuous_pi_iff.2 (fun _ : Fin 1 => (continuous_id : Continuous (fun z : ℝ => z))))
  have hgate : Measurable (gate (T := T) (B := B) φ) := measurable_pi_iff.2 fun a =>
    (hd'.measurable.comp ((measurable_pi_apply a).comp measurable_fst)).mul
      ((measurable_pi_apply a).comp measurable_snd)
  have hmPair (j : ℕ) : Measurable (pair j) := (h _).continuous.measurable.prodMk (u j).continuous.measurable
  have hxmap (j : ℕ) : γ.map (x j) = pushActivation φ (γ.map (h j)) :=
    (Measure.map_map hmact (h j).continuous.measurable).symm
  have hstep' (j : ℕ) (hj : j < H) : γ.map (h (j+1)) =
      normal (decayCov ρ (second (γ.map (x j)))) := hstep j hj
  have hpre : ∀ j ≤ H, γ.map (h j) = preLaw T φ ξ ρ j := by
    intro j
    induction j with
    | zero => exact fun _ => h₀
    | succ j ih =>
      intro hj
      rw [hstep' j hj, hxmap, ih (by omega), preLaw]
  have hJ (j : ℕ) (hj : j ≤ H) : γ.map (pair j) = (γ.map (h (H-j))).prod
      (if j = 0 then normal (decayCov ρ (fun _ _ => 1))
       else normal (decayCov ρ (second (γ.map (g (j-1)))))) := hjoint j hj
  have hmap (j : ℕ) : γ.map (g j) = (γ.map (pair j)).map (gate φ) :=
    (Measure.map_map hgate (hmPair j)).symm
  have hback : ∀ j ≤ H, γ.map (g j) = backLaw H T φ ξ ρ j := by
    intro j
    induction j with
    | zero =>
      intro _
      rw [hmap, hJ 0 (Nat.zero_le H), if_pos rfl, Nat.sub_zero, hpre H le_rfl]
      rfl
    | succ j ih =>
      intro hj
      rw [hmap, hJ (j+1) hj, if_neg (Nat.succ_ne_zero j), Nat.add_sub_cancel, ih (by omega : j ≤ H),
        hpre _ (Nat.sub_le _ _)]
      rfl
  let Φ := fun z => packPass (g r z) (x k z)
  obtain ⟨hΦ,hR⟩ := hrows r hr k hk
  refine ⟨q, Φ, hΦ, hR, ?_, ?_⟩
  · have he : (fun z => passLeft (Φ z)) = g r := funext fun z => (unpackPass _ _).1
    rw [he]
    exact ⟨hgate.comp (hmPair r), hback r hr⟩
  · have he : (fun z => passRight (Φ z)) = x k := funext fun z => (unpackPass _ _).2
    rw [he]
    exact ⟨hmact.comp (h k).continuous.measurable, (hxmap k).trans (by rw [hpre k hk])⟩

private def appendPair (k : ℕ) : Rows k × Rows k →+ Rows (k+k) :=
  { toFun := fun z => Fin.append z.1 z.2
    map_zero' := by
      funext i
      refine Fin.addCases (fun j => ?_) (fun j => ?_) i <;>
        simp only [Fin.append_left, Fin.append_right, Prod.fst_zero, Prod.snd_zero, Pi.zero_apply]
    map_add' := by
      intro x y
      funext i
      refine Fin.addCases (fun j => ?_) (fun j => ?_) i <;>
        simp only [Fin.append_left, Fin.append_right, Prod.fst_add, Prod.snd_add, Pi.add_apply] }

/-- Peeling the two indices of the full square average gives two independent ket rows. -/
private theorem pair_average {k q : ℕ} {X : (n : ℕ) → Draw H d n → Fin n → Rows k}
    {Φ : Rows q → Rows k} (hΦ : Programs.Outer.CoordPL Φ)
    (hX : Programs.Outer.LawConv (primitiveLaw H (d+1)) X Φ)
    {f : Rows (k+k) → ℝ} (hf : Blocks.PLx f) :
    Programs.CvP (primitiveLaw H (d+1))
      (fun n z => (∑ i, ∑ j, f (Fin.append (X n z i) (X n z j))) / (n : ℝ)^2)
      (∫ x, ∫ y, f (Fin.append (Φ x) (Φ y)) ∂Programs.stdPi q ∂Programs.stdPi q) := by
  let pair : ℝ × (Fin 2 → Rows k) →+ Rows k × Rows k :=
    { toFun := fun z => (z.2 0, z.2 1)
      map_zero' := rfl
      map_add' := fun _ _ => rfl }
  have hpair (z) : ‖pair z‖ ≤ ‖z‖ := max_le
    ((norm_le_pi_norm z.2 0).trans (norm_snd_le z)) ((norm_le_pi_norm z.2 1).trans (norm_snd_le z))
  let pack := (appendPair k).comp pair
  have hnorm (z) : ‖pack z‖ ≤ ‖z‖ :=
    (Programs.Univ.norm_append_le (pair z).1 (pair z).2).trans (hpair z)
  obtain ⟨L,p,hp⟩ := hf
  have hp' : Limits.PLn f L p := hp
  let K := fun z : ℝ × (Fin 2 → Rows k) => f (pack z)
  have hc : Programs.CvP (primitiveLaw H (d+1))
      (fun n z => Programs.Outer.vstat (fun w => K (0,w)) (X n z))
      (Programs.Outer.vlim Φ 2 (fun w => K (0,w))) := by
    intro ε hε
    exact (Programs.Outer.unif_vstat hΦ hX 2 (hp'.comp_hom pack hnorm) 0 ε hε).mono
      (fun n z hz => ⟨(0 : ℝ), norm_zero.le, hz⟩)
  apply hc.congr
  intro n z
  simp only [Programs.Outer.vstat_succ, Programs.Outer.vstat_zero]
  change (∑ i, (∑ j, f (Fin.append (X n z i) (X n z j))) / (n : ℝ)) / n = _
  rw [← Finset.sum_div, div_div, pow_two]

/-- The product moment envelope justifies Fubini for an unbounded PL test. -/
private theorem integral_pair_test {k q : ℕ} {Φ : Rows q → Rows k} (hΦ : Programs.Outer.CoordPL Φ)
    {f : Rows (k+k) → ℝ} (hf : Blocks.PLx f) :
    (∫ x, ∫ y, f (Fin.append (Φ x) (Φ y)) ∂Programs.stdPi q ∂Programs.stdPi q) =
      ∫ z, f (Fin.append (Φ z.1) (Φ z.2)) ∂(Programs.stdPi q).prod (Programs.stdPi q) := by
  obtain ⟨L,p,h⟩ := hf
  have hp : Limits.PLn f L p := h
  have hpair := hp.comp_hom (appendPair k) (fun z => Programs.Univ.norm_append_le z.1 z.2)
  let C := |f (appendPair k 0)| + abs (abs L)
  have hC : 0 ≤ C := by
    dsimp [C]
    positivity
  symm
  apply integral_prod
  refine (((hΦ.integrable_pow (p+1)).mul_prod (hΦ.integrable_pow (p+1))).const_mul C).mono' ?_ ?_
  · exact (hpair.continuous.comp ((hΦ.continuous.comp continuous_fst).prodMk
      (hΦ.continuous.comp continuous_snd))).aestronglyMeasurable
  · apply ae_of_all
    intro z
    rw [Real.norm_eq_abs]
    refine (hpair.growth (Φ z.1, Φ z.2)).trans ?_
    change C * (1 + ‖(Φ z.1, Φ z.2)‖) ^ (p+1) ≤
      C * ((1 + ‖Φ z.1‖) ^ (p+1) * (1 + ‖Φ z.2‖) ^ (p+1))
    rw [← mul_pow]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (Programs.Outer.one_add_norm_prod_le _ _) _) hC

/-- Identify a readout from any positive-width presentation with a known probability limit. -/
private theorem ket_of_cvp (A : Readout H d) {Y : (n : ℕ) → Draw H d n → ℝ} {c : ℝ}
    (hY : ∀ n, 0 < n → ∀ z, A.eval z = Y n z) (hc : Programs.CvP (primitiveLaw H (d+1)) Y c) :
    A.ket = c := by
  obtain ⟨L,p,hp⟩ := A.regular
  have h : Programs.CvP (primitiveLaw H (d+1)) (fun _ z => A.eval z) A.ket :=
    nexort_in_probability A.program hp (X := fun _ z => z) (θ := fun _ _ => 0) (c₀ := 0)
      (fun n => MeasurePreserving.id _) (fun i => i.elim0)
  apply Programs.CvP.unique h
  apply hc.congr_ae
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  exact ae_of_all _ fun z => (hY n hn z).symm

/-- Identify the ket of the same readout by the forward and backward Gaussian recursions [TP4b:755–797]. -/
theorem jacobian_readout_ket {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (l : Layer H) (F : SiteValues T B → ℝ) (hF : SitePL F)
    (A : Readout H d) (hA : ∀ n, 0 < n → ∀ z : Draw H d n, A.eval z =
      layerSum (fun e => F (baseTangent φ ξ ρ z e)) l / (n : ℝ) ^ (2 * countExponent l)) :
    A.ket = ∫ v, F v ∂tangent H T φ ξ ρ l := by
  classical
  obtain ⟨L,p,hp⟩ := hF
  have hFm := hp.continuous.measurable
  have hsite : SitePL F := ⟨L,p,hp⟩
  have hscale {n : ℕ} (e : Edge H d n) (he : e.layer ≠ Fin.last (H+1)) :
      (n : ℝ) ^ ((AbcdParam.ntp (H+1)).d e.layer - (AbcdParam.ntp (H+1)).a e.layer) =
        Real.sqrt n := by
    rw [Real.sqrt_eq_rpow]
    congr 1
    simp only [AbcdParam.ntp, AbcdParam.uniform, if_neg he]
    ring
  by_cases hi : l.val = 0
  · let X := fun (n : ℕ) (z : Draw H d n) => passRows (T := T) φ ξ ρ H 0 z
    obtain ⟨q,Φ,hΦ,hX,hg,_⟩ := pass_marginals (T := T) φ ξ R hs ρ (r := H) le_rfl (k := 0) (Nat.zero_le _)
    let m := backLaw H T φ ξ ρ H
    let col := fun (j : Fin d) (v : SiteValues T B) a => v a * ξ a.2 j
    let test := fun j (w : PassRow T B) => F (col j (passLeft w))
    have htest (j : Fin d) : Blocks.PLx (test j) := site_test_pl hsite fun a =>
      (Blocks.PLx.coord _).mul_const (ξ a.2 j)
    obtain ⟨C,b,hsum⟩ := Blocks.PLx.sum Finset.univ (fun j _ => htest j)
    have hcv := hX _ C b hsum
    have he {n : ℕ} (z : Draw H d n) (i : Fin n) (j : Fin d) :
        baseTangent (T := T) φ ξ ρ z (.input i j) = col j (passLeft (X n z i)) := by
      have hn : (Edge.input i j : Edge H d n).layer ≠ Fin.last (H+1) := by
        intro h
        have heq := congrArg Fin.val h
        change 0 = H+1 at heq
        omega
      funext a
      simp only [baseTangent, hscale _ hn, jacobian, col, X, passRows, unpackPass, Nat.sub_self]
      ring
    have hcount : 2 * countExponent l = 1 := by norm_num [countExponent, hi]
    have hket : A.ket = ∫ z, ∑ j, test j (Φ z) ∂Programs.stdPi q := by
      apply ket_of_cvp A (Y := fun n z => (∑ i, ∑ j, test j (X n z i)) / (n : ℝ)) _ hcv
      intro n hn z
      rw [hA n hn, layerSum, dif_pos hi, hcount, Real.rpow_one]
      simp only [he, test]
    have hcol (j : Fin d) : Measurable (col j) := measurable_pi_iff.2 fun a =>
      (measurable_pi_apply a).mul_const _
    have hpush (j : Fin d) : MeasurePreserving (fun z => col j (passLeft (Φ z)))
        (Programs.stdPi q) (m.map (col j)) :=
      (show MeasurePreserving (col j) m (m.map (col j)) from ⟨hcol j,rfl⟩).comp hg
    have hint (j : Fin d) : Integrable (fun z => test j (Φ z)) (Programs.stdPi q) := by
      obtain ⟨C,b,hreg⟩ := htest j
      exact Programs.StableDeg.integrable_comp_Z hΦ hreg
    have hint' (j : Fin d) : Integrable F (m.map (col j)) := by
      rw [← (hpush j).map_eq]
      exact (integrable_map_measure hFm.aestronglyMeasurable (hpush j).measurable.aemeasurable).2 (hint j)
    rw [hket, tangent, if_pos hi, integral_finsetSum Finset.univ (fun j _ => hint j),
      integral_finsetSum_measure (fun j _ => hint' j)]
    refine Finset.sum_congr rfl fun j _ => ?_
    change _ = ∫ v, F v ∂m.map (col j)
    rw [← (hpush j).map_eq]
    exact (integral_map (hpush j).measurable.aemeasurable hFm.aestronglyMeasurable).symm
  · by_cases ho : l = Fin.last (H+1)
    · let X := fun (n : ℕ) (z : Draw H d n) => passRows (T := T) φ ξ ρ 0 H z
      obtain ⟨q,Φ,hΦ,hX,_,hx⟩ := pass_marginals (T := T) φ ξ R hs ρ (r := 0) (Nat.zero_le _) (k := H) le_rfl
      have htest : Blocks.PLx (fun w : PassRow T B => F (passRight w)) :=
        site_test_pl hsite fun _ => Blocks.PLx.coord _
      obtain ⟨C,b,hreg⟩ := htest
      have hout : ¬ l.val ≤ H := by simp [ho]
      have hcount : 2 * countExponent l = 1 := by norm_num [countExponent, ho]
      have he {n : ℕ} (z : Draw H d n) (i : Fin n) :
          baseTangent (T := T) φ ξ ρ z (.output i) = passRight (X n z i) := by
        funext a
        simp only [baseTangent, Edge.layer, AbcdParam.ntp, AbcdParam.uniform, ↓reduceIte,
          sub_self, Real.rpow_zero, one_mul, jacobian, X, passRows, unpackPass]
      rw [tangent, if_neg hi, if_pos ho, ← hx.map_eq,
        integral_map hx.measurable.aemeasurable hFm.aestronglyMeasurable]
      apply ket_of_cvp A _ (hX _ C b hreg)
      intro n hn z
      simp only [hA n hn, layerSum, dif_neg hi, dif_neg hout, he, hcount, Real.rpow_one, X]
    · have hm : l.val ≤ H := by
        by_contra h
        apply ho
        apply Fin.ext
        have := l.isLt
        rw [Fin.val_last]
        omega
      let k : Fin H := ⟨l.val-1, by omega⟩
      have hk : k.val+1 = l.val := by
        dsimp [k]
        omega
      let r := H-l.val
      let X := fun (n : ℕ) (z : Draw H d n) => passRows (T := T) φ ξ ρ r k.val z
      obtain ⟨q,Φ,hΦ,hX,hg,hx⟩ := pass_marginals (T := T) φ ξ R hs ρ (r := r) (Nat.sub_le _ _) k.isLt.le
      let K := ((T+1)*B) + ((T+1)*B)
      let test (w : Rows (K+K)) := F (fun a =>
        w (Fin.castAdd K (Fin.castAdd ((T+1)*B) (finProdFinEquiv a))) *
        w (Fin.natAdd K (Fin.natAdd ((T+1)*B) (finProdFinEquiv a))))
      have htest : Blocks.PLx test :=
        site_test_pl hsite fun a => (Blocks.PLx.coord _).mul (Blocks.PLx.coord _)
      let mulRow := fun z : SiteValues T B × SiteValues T B => fun a => z.1 a * z.2 a
      have htest' (u v : PassRow T B) :
          test (Fin.append u v) = F (mulRow (passLeft u, passRight v)) := by
        simp only [test, Fin.append_left, Fin.append_right, passLeft, passRight, mulRow]
      have he {n : ℕ} (z : Draw H d n) (i j : Fin n) :
          baseTangent (T := T) φ ξ ρ z (.middle k i j) = mulRow (passLeft (X n z i), passRight (X n z j)) := by
        have hn : (Edge.middle k i j : Edge H d n).layer ≠ Fin.last (H+1) := by
          intro h
          have heq := congrArg Fin.val h
          change k.val+1 = H+1 at heq
          omega
        have hd : H-r = k.val+1 := by
          dsimp [r]
          omega
        funext a
        simp only [baseTangent, hscale _ hn, jacobian, X, passRows, unpackPass, mulRow, hd]
        ring
      have hcount : 2 * countExponent l = (2 : ℝ) := by norm_num [countExponent, hi, ho]
      have hket : A.ket = ∫ u, ∫ v, test (Fin.append (Φ u) (Φ v)) ∂Programs.stdPi q ∂Programs.stdPi q := by
        apply ket_of_cvp A _ (pair_average hΦ hX htest)
        intro n hn z
        have hn2 : (n : ℝ) ^ (2 : ℝ) = (n : ℝ)^2 := by
          simpa only [Nat.cast_ofNat] using Real.rpow_natCast (n : ℝ) 2
        rw [hA n hn, layerSum, dif_neg hi, dif_pos hm, hcount, hn2]
        simp only [htest', X]
        congr 1
        exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => congrArg F (he z i j)
      let m := backLaw H T φ ξ ρ r
      let ν := pushActivation φ (preLaw T φ ξ ρ k.val)
      have hmul : Measurable mulRow := measurable_pi_iff.2 fun a =>
        ((measurable_pi_apply a).comp measurable_fst).mul ((measurable_pi_apply a).comp measurable_snd)
      have hprod := hg.prod hx
      rw [hket, integral_pair_test hΦ htest, tangent, if_neg hi, if_neg ho]
      change _ = ∫ v, F v ∂(m.prod ν).map mulRow
      rw [integral_map hmul.aemeasurable hFm.aestronglyMeasurable, ← hprod.map_eq]
      change _ = ∫ x, (F ∘ mulRow) x ∂_
      rw [integral_map hprod.measurable.aemeasurable (hFm.comp hmul).aestronglyMeasurable]
      exact integral_congr_ae (ae_of_all _ fun z => htest' _ _)

/-- Frozen observables can use a silent routine because they read only the activation. -/
private theorem exists_smooth_routine (H B : ℕ) (φ : ℝ → ℝ) (hφ : Differentiable ℝ φ)
    (hφ' : Blocks.PLx (fun z : Rows 1 => deriv φ (z 0))) :
    ∃ R : Routine H B, Smooth φ R :=
  ⟨⟨0, fun _ _ _ => 0, fun _ _ _ => 0⟩, hφ, hφ',
    fun _ _ => Blocks.PLx.const 0, fun _ _ => Blocks.PLx.const 0⟩

/-- Frozen layer sums converge on every coupling of the Gaussian width marginals [TP4b:755–797]. -/
theorem jacobian_ket {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (hφ : Differentiable ℝ φ)
    (hφ' : Blocks.PLx (fun z : Rows 1 => deriv φ (z 0))) (ρ : ℝ) (l : Layer H)
    (F : SiteValues T B → ℝ) (hF : SitePL F)
    {S : Type*} [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => layerSum (fun e => F (baseTangent φ ξ ρ (Z n ω) e)) l /
      (n : ℝ) ^ (2 * countExponent l)) atTop (𝓝 (∫ v, F v ∂tangent H T φ ξ ρ l)) := by
  obtain ⟨R, hs⟩ := exists_smooth_routine H B φ hφ hφ'
  obtain ⟨A, hA⟩ := jacobian_readout φ ξ R hs ρ l F hF
  rw [← jacobian_readout_ket φ ξ R hs ρ l F hF A hA]
  filter_upwards [A.ae Z hZ] with ω hw
  apply hw.congr'
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  exact hA n hn (Z n ω)

/-- The readout and squared norm use PL tests of the same Jacobian history [eqn:KQ, TP4b:2513–2520]. -/
theorem response_tests {T : ℕ} (R : Routine H B) (l : Layer H) (s : ℕ)
    (hq : Blocks.PLx (R.Q l s)) (χ : Fin (s+1) → Rows B) :
    (∀ i : Site T B, SitePL (fun v => v i * response R.Q l s χ v)) ∧
      SitePL (fun v : SiteValues T B => response R.Q l s χ v ^ 2) := by
  let e : Fin ((T + 1) * B) ≃ Site T B := finProdFinEquiv.symm
  let field (w : Rows ((T + 1) * B)) : SiteValues T B := w ∘ e.symm
  let flatten : SiteValues T B →+ Rows ((T + 1) * B) :=
    { toFun := fun v j => v (e j)
      map_zero' := rfl
      map_add' := fun _ _ => rfl }
  have hnorm (v : SiteValues T B) : ‖flatten v‖ ≤ ‖v‖ :=
    (pi_norm_le_iff_of_nonneg (norm_nonneg v)).2 fun j => norm_le_pi_norm v (e j)
  have hfield (v : SiteValues T B) : field (flatten v) = v := by
    funext i
    change v (e (e.symm i)) = v i
    rw [e.apply_symm_apply]
  have hlift (F : SiteValues T B → ℝ) (h : Blocks.PLx (fun w => F (field w))) : SitePL F := by
    obtain ⟨C, p, hp⟩ := h
    have hpl : Limits.PLn (fun w => F (field w)) C p := hp
    exact ⟨|C|, p, by simpa only [hfield] using hpl.comp_hom flatten hnorm⟩
  have hr : Blocks.PLx (fun w => response R.Q l s χ (field w)) :=
    Blocks.PLx.comp_pl hq fun u =>
      Blocks.PLx.sum Finset.univ fun a _ =>
        (Blocks.PLx.coord (e.symm (timeIndex T u.val, a))).const_mul (χ u a)
  refine ⟨fun i => hlift _ ((Blocks.PLx.coord (e.symm i)).mul hr), hlift _ ?_⟩
  simpa only [pow_two] using hr.mul hr

/-- Compile the frozen forward/backward contraction on the supplied Gaussian draws [lemma:dh|delh]. -/
theorem contraction_readout {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (s : ℕ) (χ : Fin (s+1) → Rows B) (i : Site T B) (l : Layer H) :
    ∃ A : Readout H d,
      (∀ n, 0 < n → ∀ z : Draw H d n, A.eval z = contraction φ ξ R ρ s χ i l z) ∧
      A.ket = operator (tangent H T φ ξ ρ) R.Q s χ i l := by
  have hf := (response_tests R l s (hs.optimizer l s) χ).1 i
  obtain ⟨A,hA⟩ := jacobian_readout φ ξ R hs ρ l _ hf
  exact ⟨A,hA,jacobian_readout_ket φ ξ R hs ρ l _ hf A hA⟩

/-- Read the frozen tangent contraction on the original network draws [thm:MasterTheorem, eqn:KQ]. -/
theorem contraction_ae {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (s : ℕ) (χ : Fin (s+1) → Rows B) (i : Site T B) (l : Layer H)
    {S : Type*} [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => contraction φ ξ R ρ s χ i l (Z n ω)) atTop
      (𝓝 (operator (tangent H T φ ξ ρ) R.Q s χ i l)) := by
  obtain ⟨A,hA,hket⟩ := contraction_readout φ ξ R hs ρ s χ i l
  rw [← hket]
  filter_upwards [A.ae Z hZ] with ω hw
  apply hw.congr'
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  exact hA n hn (Z n ω)

def output (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (t : ℕ) {n : ℕ} (z : Draw H d n) : Rows B :=
  logits φ ξ (trained (AbcdParam.ntp (H+1)) φ ξ R 0 (plain H d) t z)

abbrev Coupled (H d B T : ℕ) := ((n : ℕ) → Draw H d n) × EuclideanSpace ℝ (Site T B)

/-- The logits from evolving the initialization by decay alone. -/
private def baselineReadout {n T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (z : Draw H d n) : SiteValues T B :=
  fun i => logits φ ξ (fun e => ρ ^ i.1.val * initial (AbcdParam.ntp (H+1)) z e) i.2

/-- Each decayed weight is a scaled primitive coordinate. -/
private theorem measurable_baseline_weight {n : ℕ} (c : ℝ) (e : Edge H d n) :
    Measurable (fun z : Draw H d n => c * initial (AbcdParam.ntp (H+1)) z e) := by
  have hn : Measurable (fun z : Draw H d n => e.noise z) := by
    cases e with
    | input j l =>
      exact (measurable_pi_apply l.castSucc).comp ((measurable_pi_apply j).comp measurable_fst)
    | middle k j l =>
      exact (measurable_pi_apply (k,j,l)).comp measurable_snd
    | output j =>
      exact (measurable_pi_apply (Fin.last d)).comp ((measurable_pi_apply j).comp measurable_fst)
  exact (hn.const_mul _).const_mul _

/-- The forward layer recursion is measurable in the primitive coordinates. -/
private theorem measurable_baseline_preact {n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (hφ : Measurable φ) (c : ℝ) (a : Fin B) (k : ℕ) (j : Fin n) :
    Measurable (fun z : Draw H d n =>
      preact φ ξ (fun e => c * initial (AbcdParam.ntp (H+1)) z e) k a j) := by
  induction k generalizing j with
  | zero =>
    simp only [preact, Ops.linear_apply, mul_one]
    exact Finset.measurable_sum _ fun l _ => (measurable_baseline_weight c (.input j l)).mul_const _
  | succ k ih =>
    by_cases hk : k < H
    · simp only [preact, dif_pos hk, Ops.linear_apply, mul_one]
      exact Finset.measurable_sum _ fun l _ =>
        (measurable_baseline_weight c (.middle ⟨k,hk⟩ j l)).mul (hφ.comp (ih l))
    · simp only [preact, dif_neg hk, Pi.zero_apply]
      exact measurable_const

/-- The finite decay-only path is Borel in its primitive draws. -/
private theorem measurable_baseline (T : ℕ) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (hφ : Measurable φ) (ρ : ℝ) (n : ℕ) :
    Measurable (baselineReadout (H := H) (T := T) (n := n) φ ξ ρ) := by
  refine measurable_pi_iff.2 fun i => ?_
  simp only [baselineReadout, logits, Ops.linear_apply, mul_one]
  exact Finset.measurable_sum _ fun j _ =>
    (measurable_baseline_weight (ρ ^ i.1.val) (.output j)).mul
      (hφ.comp (measurable_baseline_preact φ ξ hφ (ρ ^ i.1.val) i.2 H j))

/-- Hidden activations of the decay-only copies at the final hidden layer. -/
private def baselineFeatures {n T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (z : Draw H d n) (j : Fin n) (i : Site T B) : ℝ :=
  φ (preact φ ξ (fun e => ρ ^ i.1.val * initial (AbcdParam.ntp (H+1)) z e) H i.2 j)

/-- The final linear design includes the decay of the readout weights. -/
private def baselineDesign {n T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (z : Draw H d n) : Matrix (Site T B) (Fin n) ℝ :=
  Matrix.of fun i j => ρ ^ i.1.val * (n : ℝ) ^ (-(1/2 : ℝ)) * baselineFeatures φ ξ ρ z j i

/-- Products of two site coordinates are pseudo-Lipschitz. -/
private theorem site_product_pl {T : ℕ} (a b : Site T B) :
    SitePL (fun v : SiteValues T B => v a * v b) := by
  refine ⟨1, 1, fun x y => ?_⟩
  have ha : |x a - y a| ≤ ‖x - y‖ := by
    simpa only [Pi.sub_apply, Real.norm_eq_abs] using norm_le_pi_norm (x - y) a
  have hb : |x b - y b| ≤ ‖x - y‖ := by
    simpa only [Pi.sub_apply, Real.norm_eq_abs] using norm_le_pi_norm (x - y) b
  have hx : |x b| ≤ ‖x‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm x b
  have hy : |y a| ≤ ‖y‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm y a
  calc
    |x a * x b - y a * y b| = |(x a - y a) * x b + y a * (x b - y b)| := by
      congr 1
      ring
    _ ≤ |x a - y a| * |x b| + |y a| * |x b - y b| := by
      simpa only [abs_mul] using abs_add_le ((x a - y a) * x b) (y a * (x b - y b))
    _ ≤ ‖x - y‖ * ‖x‖ + ‖y‖ * ‖x - y‖ := by gcongr
    _ ≤ 1 * (1 + ‖x‖ + ‖y‖) ^ 1 * ‖x - y‖ := by
      rw [one_mul, pow_one]
      nlinarith [norm_nonneg (x - y)]

/-- At the readout, the frozen physical Jacobian is the final hidden feature. -/
private theorem output_tangent_eq_feature {n T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (ρ : ℝ) (z : Draw H d n) (j : Fin n) (i : Site T B) :
    baseTangent φ ξ ρ z (.output j) i = baselineFeatures φ ξ ρ z j i := by
  simp only [baseTangent, baselineFeatures, Edge.layer, AbcdParam.ntp, AbcdParam.uniform,
    ↓reduceIte, sub_self, Real.rpow_zero, one_mul, jacobian]

/-- The empirical Gram of the decay-only readout has the forward ket covariance. -/
private theorem baseline_gram_ae {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) (ρ : ℝ) {S : Type*} [MeasurableSpace S]
    {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) :
    ∀ᵐ ω ∂μ, Tendsto (fun n =>
      baselineDesign (T := T) φ ξ ρ (Z n ω) * (baselineDesign φ ξ ρ (Z n ω)).transpose)
      atTop (𝓝 (baseCov H T φ ξ ρ)) := by
  let l : Layer H := Fin.last (H+1)
  have hl₀ : l.val ≠ 0 := by simp [l]
  have hlH : ¬ l.val ≤ H := by simp [l]
  have hlout : l = Fin.last (H+1) := rfl
  have hcount : 2 * countExponent l = 1 := by
    rw [countExponent, if_pos (Or.inr hlout)]
    norm_num
  have hentry (a b : Site T B) : ∀ᵐ ω ∂μ, Tendsto (fun n =>
      (baselineDesign φ ξ ρ (Z n ω) * (baselineDesign φ ξ ρ (Z n ω)).transpose) a b)
      atTop (𝓝 (baseCov H T φ ξ ρ a b)) := by
    obtain ⟨A, hA⟩ := jacobian_readout φ ξ R hs ρ l _ (site_product_pl a b)
    have hk := jacobian_readout_ket φ ξ R hs ρ l _ (site_product_pl a b) A hA
    have hk' : A.ket = second (pushActivation φ (preLaw T φ ξ ρ H)) a b := by
      rw [tangent, if_neg hl₀, if_pos hlout] at hk
      exact hk
    filter_upwards [A.ae Z hZ] with ω hw
    rw [hk'] at hw
    change Tendsto _ atTop (𝓝 (ρ ^ (a.1.val + b.1.val) *
      second (pushActivation φ (preLaw T φ ξ ρ H)) a b))
    apply (hw.const_mul (ρ ^ (a.1.val + b.1.val))).congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    rw [hA n hn]
    simp only [layerSum, dif_neg hl₀, dif_neg hlH, output_tangent_eq_feature, hcount,
      Real.rpow_one, Matrix.mul_apply, Matrix.transpose_apply, baselineDesign, Matrix.of_apply, pow_add]
    have hc : ((n : ℝ) ^ (-(1/2 : ℝ))) ^ 2 = (n : ℝ)⁻¹ := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul (Nat.cast_nonneg n)]
      norm_num [Real.rpow_neg_one]
    simp only [div_eq_mul_inv, Finset.sum_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [← hc]
    ring
  have hentries := ae_all_iff.2 (fun a : Site T B => ae_all_iff.2 (hentry a))
  filter_upwards [hentries] with ω hω
  exact tendsto_pi_nhds.2 fun a => tendsto_pi_nhds.2 (hω a)

/-- The forward coordinates and a fresh last column reconstruct a primitive draw. -/
private def appendReadout {n : ℕ} (p : PrimitiveDraw H d n × Rows n) : Draw H d n :=
  (Programs.snocCol (p.1.1, p.2), p.1.2)

/-- The independent readout column has the primitive product law. -/
private theorem measurePreserving_appendReadout (H d n : ℕ) :
    MeasurePreserving (appendReadout (H := H) (d := d) (n := n))
      ((primitiveLaw H d n).prod (Programs.stdPi n)) (primitiveLaw H (d+1) n) := by
  let A := Limits.weightLaw n d
  let M := Programs.matsLaw H n
  let G := Programs.stdPi n
  have h := ((Programs.measurePreserving_snocCol n d).prod (MeasurePreserving.id M)).comp
    ((measurePreserving_prodAssoc A G M).symm.comp
      (((MeasurePreserving.id A).prod (Measure.measurePreserving_swap (μ := M) (ν := G))).comp
        (measurePreserving_prodAssoc A M G)))
  first
  | exact h
  | convert h using 1
    funext p
    obtain ⟨⟨a, m⟩, w⟩ := p
    rfl

/-- The hidden recursion reads only the forward coordinates of the draw. -/
private theorem baselineDesign_appendReadout {n T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (ρ : ℝ) (x : PrimitiveDraw H d n) (w : Rows n) :
    baselineDesign (T := T) φ ξ ρ (appendReadout (x,w)) =
      baselineDesign φ ξ ρ (appendReadout (x,0)) := by
  ext i j
  have hp (k : ℕ) (l : Fin n) :
      preact φ ξ (fun e => ρ ^ i.1.val * initial (AbcdParam.ntp (H+1)) (appendReadout (x,w)) e) k i.2 l =
      preact φ ξ (fun e => ρ ^ i.1.val * initial (AbcdParam.ntp (H+1)) (appendReadout (x,0)) e) k i.2 l := by
    induction k generalizing l with
    | zero => simp only [preact, initial, Edge.noise, appendReadout, Programs.snocCol, Fin.snoc_castSucc]
    | succ k ih =>
      by_cases hk : k < H
      · simp only [preact, dif_pos hk, Ops.linear_apply, mul_one]
        refine Finset.sum_congr rfl fun m _ => ?_
        rw [ih m]
        simp only [initial, Edge.noise, appendReadout]
      · simp only [preact, dif_neg hk]
  simp only [baselineDesign, Matrix.of_apply, baselineFeatures, hp H j]

/-- The finite logit path is linear in the independent readout column. -/
private theorem baselineReadout_appendReadout {n T : ℕ} (φ : ℝ → ℝ)
    (ξ : Fin B → Fin d → ℝ) (ρ : ℝ) (x : PrimitiveDraw H d n) (w : Rows n) :
    baselineReadout (T := T) φ ξ ρ (appendReadout (x,w)) =
      (baselineDesign φ ξ ρ (appendReadout (x,0))) *ᵥ w := by
  rw [← baselineDesign_appendReadout (T := T) φ ξ ρ x w]
  funext i
  have hscale : (AbcdParam.ntp (H+1)).a (Fin.last (H+1)) +
      (AbcdParam.ntp (H+1)).b (Fin.last (H+1)) = 1/2 := by
    norm_num [AbcdParam.ntp, AbcdParam.uniform]
  simp only [baselineReadout, logits, Ops.linear_apply, mul_one, baselineDesign,
    Matrix.mulVec, dotProduct, Matrix.of_apply, baselineFeatures, initial, Edge.layer,
    Edge.noise, appendReadout, Programs.snocCol, Fin.snoc_last, hscale]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- The Gram map is measurable in the hidden features. -/
private theorem measurable_baseline_gram {T n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (hφ : Measurable φ) (ρ : ℝ) :
    Measurable (fun z : Draw H d n =>
      baselineDesign (T := T) φ ξ ρ z * (baselineDesign (T := T) φ ξ ρ z).transpose) := by
  have hD (i : Site T B) (j : Fin n) :
      Measurable (fun z : Draw H d n => baselineDesign φ ξ ρ z i j) :=
    (hφ.comp (measurable_baseline_preact φ ξ hφ (ρ ^ i.1.val) i.2 H j)).const_mul _
  refine measurable_pi_iff.2 fun a => measurable_pi_iff.2 fun b => ?_
  simp only [Matrix.mul_apply, Matrix.transpose_apply]
  exact Finset.measurable_sum _ fun j _ => (hD a j).mul (hD b j)

/-- The covariance square root acts measurably on a fresh standard vector. -/
private theorem measurable_baseline_sqrt {I : Type*} [Fintype I] [DecidableEq I] :
    Measurable (fun p : Matrix I I ℝ × (I → ℝ) => CFC.sqrt p.1 *ᵥ p.2) := by
  have hs : Measurable (CFC.sqrt : Matrix I I ℝ → Matrix I I ℝ) := by
    open scoped Matrix.Norms.L2Operator in exact CFC.measurable_sqrt
  refine measurable_pi_iff.2 fun a => ?_
  simp only [Matrix.mulVec, dotProduct]
  exact Finset.measurable_sum _ fun b _ =>
    ((measurable_pi_apply b).comp ((measurable_pi_apply a).comp (hs.comp measurable_fst))).mul
      ((measurable_pi_apply b).comp measurable_snd)

/-- Integrating the finite readout over its independent Gaussian column gives the Gram-square-root law. -/
private theorem baseline_readout_law {T n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (hφ : Measurable φ) (ρ : ℝ) :
    ((primitiveLaw H (d+1) n).prod (Programs.stdG (Site T B))).map
      (fun p : Draw H d n × SiteValues T B =>
        CFC.sqrt (baselineDesign (T := T) φ ξ ρ p.1 * (baselineDesign (T := T) φ ξ ρ p.1).transpose) *ᵥ p.2) =
      (primitiveLaw H (d+1) n).map (baselineReadout φ ξ ρ) := by
  let P := primitiveLaw H d n
  let G := Programs.stdG (Site T B)
  let W := Programs.stdPi n
  let f (p : Draw H d n × SiteValues T B) :=
    CFC.sqrt (baselineDesign (T := T) φ ξ ρ p.1 * (baselineDesign (T := T) φ ξ ρ p.1).transpose) *ᵥ p.2
  have hf : Measurable f := measurable_baseline_sqrt.comp
    (((measurable_baseline_gram φ ξ hφ ρ).comp measurable_fst).prodMk measurable_snd)
  let F (p : PrimitiveDraw H d n × SiteValues T B) := f (appendReadout (p.1,0), p.2)
  have hJ := measurePreserving_appendReadout H d n
  have hF : Measurable F := hf.comp
    ((hJ.measurable.comp (measurable_fst.prodMk measurable_const)).prodMk measurable_snd)
  have hsplit := hJ.prod (MeasurePreserving.id G)
  have hdrop : MeasurePreserving (fun p : (PrimitiveDraw H d n × Rows n) × SiteValues T B => (p.1.1, p.2))
      ((P.prod W).prod G) (P.prod G) :=
    (measurePreserving_fst (μ := P) (ν := W)).prod (MeasurePreserving.id G)
  have hsep : (fun p : (PrimitiveDraw H d n × Rows n) × SiteValues T B => f (appendReadout p.1, p.2)) =
      F ∘ (fun p => (p.1.1, p.2)) := by
    funext p
    simp only [F, f, Function.comp_apply, baselineDesign_appendReadout (T := T) φ ξ ρ p.1.1 p.1.2]
  change ((primitiveLaw H (d+1) n).prod G).map f =
    (primitiveLaw H (d+1) n).map (baselineReadout φ ξ ρ)
  rw [← hsplit.map_eq, Measure.map_map hf hsplit.measurable]
  change ((P.prod W).prod G).map (fun p => f (appendReadout p.1, p.2)) = _
  rw [hsep, ← Measure.map_map hF hdrop.measurable, hdrop.map_eq, ← hJ.map_eq,
    Measure.map_map (measurable_baseline T φ ξ hφ ρ n) hJ.measurable]
  apply Programs.map_prod_congr P G W hF ((measurable_baseline T φ ξ hφ ρ n).comp hJ.measurable)
  intro x
  let D := baselineDesign (T := T) φ ξ ρ (appendReadout (x,0))
  have hD : (D * D.transpose).PosSemidef := Blocks.posSemidef_mul_transpose D
  simp only [Function.comp_apply, baselineReadout_appendReadout]
  exact (Blocks.map_rows_eq D (CFC.sqrt (D * D.transpose)) (CLT.sqrt_mul_transpose hD).symm).symm

/-- Conditional draws at countably many widths can use independent kernels. -/
private def readoutProductKernel {S : Type*} {X : ℕ → Type*}
    [MeasurableSpace S] [∀ n, MeasurableSpace (X n)]
    (κ : (n : ℕ) → Kernel S (X n)) [∀ n, IsMarkovKernel (κ n)] :
    Kernel S ((n : ℕ) → X n) where
  toFun x := Measure.infinitePi (fun n => κ n x)
  measurable' := by
    letI : ∀ x : S, ∀ n, IsProbabilityMeasure (κ n x) := fun _ _ => inferInstance
    apply Measure.measurable_of_measurable_coe
    refine MeasurableSpace.induction_on_inter
      (C := fun s _ => Measurable (fun x : S => Measure.infinitePi (fun n => κ n x) s))
      (s := squareCylinders fun n => {t : Set (X n) | MeasurableSet t})
      generateFrom_squareCylinders.symm
      (isPiSystem_squareCylinders (fun _ => MeasurableSpace.isPiSystem_measurableSet) (fun _ => MeasurableSet.univ))
      (by simp) ?_ ?_ ?_
    · rintro _ ⟨s, t, ht, rfl⟩
      have hm (n : ℕ) : MeasurableSet (t n) := ht n (Set.mem_univ n)
      simp_rw [Measure.infinitePi_pi _ (fun n _ => hm n)]
      exact Finset.measurable_prod _ fun n _ => Kernel.measurable_coe _ (hm n)
    · intro s hm hs
      simpa [measure_compl hm (measure_ne_top _ _)] using Measurable.const_sub hs 1
    · intro f hd hm hf
      simpa [measure_iUnion hd hm] using Measurable.tsum hf

/-- Disintegrating over the logits lifts their coupling to the primitive draws. -/
private theorem lift_readout_coupling {S E : Type*} {X : ℕ → Type*}
    [MeasurableSpace S] [MeasurableSpace E] [MeasurableEq E]
    [∀ n, MeasurableSpace (X n)] [∀ n, StandardBorelSpace (X n)] [∀ n, Nonempty (X n)]
    (ν : Measure S) [IsProbabilityMeasure ν] (π : (n : ℕ) → Measure (X n))
    [∀ n, IsProbabilityMeasure (π n)]
    (Y : (n : ℕ) → X n → E) (hY : ∀ n, Measurable (Y n))
    (U : ℕ → S → E) (hU : ∀ n, Measurable (U n))
    (hLaw : ∀ n, ν.map (U n) = (π n).map (Y n)) :
    ∃ Λ₀ : Measure (S × ((n : ℕ) → X n)), MeasurePreserving Prod.fst Λ₀ ν ∧
      (∀ n, MeasurePreserving (fun p => p.2 n) Λ₀ (π n)) ∧
      ∀ᵐ p ∂Λ₀, ∀ n, Y n (p.2 n) = U n p.1 := by
  have hpair (n : ℕ) : Measurable (fun z : X n => (Y n z, z)) := (hY n).prodMk measurable_id
  let J (n : ℕ) := (π n).map (fun z => (Y n z, z))
  letI : ∀ n, IsProbabilityMeasure (J n) := fun n =>
    (Measure.isProbabilityMeasure_map_iff (hpair n).aemeasurable).2 (inferInstance : IsProbabilityMeasure (π n))
  let κ (n : ℕ) : Kernel S (X n) := (J n).condKernel.comap (U n) (hU n)
  letI : ∀ n, IsMarkovKernel (κ n) := fun n => inferInstanceAs
    (IsMarkovKernel ((J n).condKernel.comap (U n) (hU n)))
  let K := readoutProductKernel κ
  letI : IsMarkovKernel K := ⟨fun s => by
    letI : ∀ n, IsProbabilityMeasure (κ n s) := fun _ => inferInstance
    change IsProbabilityMeasure (Measure.infinitePi (fun n => κ n s))
    infer_instance⟩
  let Λ₀ := ν ⊗ₘ K
  have hjfst (n : ℕ) : (J n).fst = ν.map (U n) := by
    change ((π n).map (fun z => (Y n z, z))).map Prod.fst = _
    rw [Measure.map_map measurable_fst (hpair n)]
    exact (hLaw n).symm
  have hjoint (n : ℕ) : MeasurePreserving (fun p : S × ((n : ℕ) → X n) => (U n p.1, p.2 n)) Λ₀ (J n) := by
    have hm : Measurable (fun p : S × ((k : ℕ) → X k) => (U n p.1, p.2 n)) :=
      ((hU n).comp measurable_fst).prodMk ((measurable_pi_apply n).comp measurable_snd)
    refine ⟨hm, ?_⟩
    ext s hs
    rw [Measure.map_apply hm hs]
    simp only [Λ₀]
    rw [Measure.compProd_apply (hm hs)]
    conv_rhs =>
      rw [← (J n).disintegrate (J n).condKernel, Measure.compProd_apply hs, hjfst n,
        lintegral_map (Kernel.measurable_kernel_prodMk_left (κ := (J n).condKernel) hs) (hU n)]
    refine lintegral_congr fun x => ?_
    have hx : MeasurableSet (Prod.mk (U n x) ⁻¹' s) := measurable_prodMk_left hs
    letI : ∀ k, IsProbabilityMeasure (κ k x) := fun _ => inferInstance
    change Measure.infinitePi (fun k => κ k x)
      ((fun z : (k : ℕ) → X k => z n) ⁻¹' (Prod.mk (U n x) ⁻¹' s)) =
        κ n x (Prod.mk (U n x) ⁻¹' s)
    rw [← Measure.map_apply (measurable_pi_apply n) hx, Measure.infinitePi_map_eval]
  refine ⟨Λ₀, ⟨measurable_fst, Measure.fst_compProd ν K⟩, ?_, ae_all_iff.2 fun n => ?_⟩
  · intro n
    have hsnd : MeasurePreserving Prod.snd (J n) (π n) := by
      refine ⟨measurable_snd, ?_⟩
      change ((π n).map (fun z => (Y n z, z))).map Prod.snd = _
      rw [Measure.map_map measurable_snd (hpair n)]
      exact Measure.map_id
    exact hsnd.comp (hjoint n)
  · have hgraph : ∀ᵐ p ∂J n, Y n p.2 = p.1 := by
      apply (ae_map_iff (hpair n).aemeasurable
        (measurableSet_eq_fun ((hY n).comp measurable_snd) measurable_fst)).2
      exact ae_of_all _ fun _ => rfl
    exact (hjoint n).quasiMeasurePreserving.ae hgraph

/-- Couple the last Gaussian weight by the square root of the empirical Gram, allowing singular Grams. -/
theorem baseline_coupling (H T : ℕ) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) :
    ∃ μ : Measure (Coupled H d B T),
      (∀ n, MeasurePreserving (fun z : Coupled H d B T => z.1 n) μ (primitiveLaw H (d+1) n)) ∧
      MeasurePreserving Prod.snd μ (multivariateGaussian 0 (baseCov H T φ ξ ρ)) ∧
      ∀ᵐ z ∂μ, Tendsto (fun n (i : Site T B) =>
        logits φ ξ (fun e => ρ ^ i.1.val * initial (AbcdParam.ntp (H+1)) (z.1 n) e) i.2)
        atTop (𝓝 z.2.ofLp) := by
  let π : (n : ℕ) → Measure (Draw H d n) := primitiveLaw H (d+1)
  letI : ∀ n, IsProbabilityMeasure (π n) := fun n =>
    inferInstanceAs (IsProbabilityMeasure (primitiveLaw H (d+1) n))
  let S := ((n : ℕ) → Draw H d n) × SiteValues T B
  let γ := Programs.stdG (Site T B)
  let ν : Measure S := (Measure.infinitePi π).prod γ
  letI : IsProbabilityMeasure ν := inferInstanceAs
    (IsProbabilityMeasure ((Measure.infinitePi π).prod γ))
  let C (n : ℕ) (z : Draw H d n) : Matrix (Site T B) (Site T B) ℝ :=
    baselineDesign φ ξ ρ z * (baselineDesign φ ξ ρ z).transpose
  let U (n : ℕ) (s : S) := CFC.sqrt (C n (s.1 n)) *ᵥ s.2
  let Y (n : ℕ) := baselineReadout (H := H) (T := T) (n := n) φ ξ ρ
  have hY : ∀ n, Measurable (Y n) := measurable_baseline T φ ξ hs.diff.continuous.measurable ρ
  have hP (n : ℕ) : MeasurePreserving (fun s : S => (s.1 n, s.2)) ν ((π n).prod γ) :=
    (measurePreserving_eval_infinitePi π n).prod (MeasurePreserving.id γ)
  have hZ (n : ℕ) : MeasurePreserving (fun s : S => s.1 n) ν (π n) :=
    (measurePreserving_fst (μ := π n) (ν := γ)).comp (hP n)
  have hsample (n : ℕ) : Measurable (fun p : Draw H d n × SiteValues T B =>
      CFC.sqrt (C n p.1) *ᵥ p.2) :=
    measurable_baseline_sqrt.comp
      (((measurable_baseline_gram φ ξ hs.diff.continuous.measurable ρ).comp measurable_fst).prodMk measurable_snd)
  have hU (n : ℕ) : Measurable (U n) := by
    have h := (hsample n).comp (hP n).measurable
    simpa only [Function.comp_def, U] using h
  have hLaw (n : ℕ) : ν.map (U n) = (π n).map (Y n) := by
    calc
      _ = ((π n).prod γ).map (fun p => CFC.sqrt (C n p.1) *ᵥ p.2) := by
        rw [← (hP n).map_eq, Measure.map_map (hsample n) (hP n).measurable]
        rfl
      _ = _ := baseline_readout_law φ ξ hs.diff.continuous.measurable ρ
  have hgram : ∀ᵐ s ∂ν, Tendsto (fun n => C n (s.1 n)) atTop (𝓝 (baseCov H T φ ξ ρ)) :=
    by
    have h := baseline_gram_ae (T := T) φ ξ R hs ρ (μ := ν) (fun n (s : S) => s.1 n) hZ
    exact h
  have hC (n : ℕ) (z : Draw H d n) : (C n z).PosSemidef := Blocks.posSemidef_mul_transpose _
  let K := baseCov H T φ ξ ρ
  have hK : K.PosSemidef := by
    obtain ⟨s, h⟩ := hgram.exists
    exact CLT.isClosed_posSemidef.mem_of_tendsto h (Eventually.of_forall fun n => hC n (s.1 n))
  let g (s : S) : EuclideanSpace ℝ (Site T B) :=
    Blocks.matCLM (CFC.sqrt K) (WithLp.toLp 2 s.2)
  have hg : MeasurePreserving g ν (multivariateGaussian 0 K) := by
    have ht : MeasurePreserving (WithLp.toLp 2) γ (stdGaussian (EuclideanSpace ℝ (Site T B))) :=
      ⟨by fun_prop, Blocks.stdG_map_toLp⟩
    have hm : MeasurePreserving (Blocks.matCLM (CFC.sqrt K))
        (stdGaussian (EuclideanSpace ℝ (Site T B))) (multivariateGaussian 0 K) :=
      ⟨(Blocks.matCLM (CFC.sqrt K)).continuous.measurable,
        by rw [Blocks.rows_gauss, CLT.sqrt_mul_transpose hK]⟩
    exact hm.comp (ht.comp (measurePreserving_snd (μ := Measure.infinitePi π) (ν := γ)))
  have hlim : ∀ᵐ s ∂ν, Tendsto (fun n => U n s) atTop (𝓝 (g s).ofLp) := by
    filter_upwards [hgram] with s h
    have hc : Tendsto (fun n => C n (s.1 n)) atTop (𝓝[{A | A.PosSemidef}] K) :=
      tendsto_nhdsWithin_iff.2 ⟨h, Eventually.of_forall fun n => hC n (s.1 n)⟩
    have hm : Continuous (fun A : Matrix (Site T B) (Site T B) ℝ => A *ᵥ Prod.snd s) :=
      continuous_id.matrix_mulVec continuous_const
    exact (hm.tendsto _).comp ((CLT.continuousOn_sqrt_matrix K hK).tendsto.comp hc)
  obtain ⟨Λ₀, hfst, hdraw, hpath⟩ := lift_readout_coupling ν π Y hY U hU hLaw
  let f (p : S × ((n : ℕ) → Draw H d n)) : Coupled H d B T := (p.2, g p.1)
  have hf : Measurable f := measurable_snd.prodMk (hg.measurable.comp measurable_fst)
  refine ⟨Λ₀.map f, fun n => ?_, ?_, ?_⟩
  · have hm : Measurable (fun z : Coupled H d B T => z.1 n) :=
      (measurable_pi_apply n).comp measurable_fst
    exact ⟨hm, (Measure.map_map hm hf).trans (hdraw n).map_eq⟩
  · exact ⟨measurable_snd, (Measure.map_map measurable_snd hf).trans (hg.comp hfst).map_eq⟩
  · have hm : MeasurableSet {z : Coupled H d B T |
        Tendsto (fun n => Y n (z.1 n)) atTop (𝓝 z.2.ofLp)} :=
      measurableSet_tendsto_fun (fun n => (hY n).comp ((measurable_pi_apply n).comp measurable_fst))
        ((show Measurable (WithLp.ofLp : EuclideanSpace ℝ (Site T B) → SiteValues T B) by fun_prop).comp
          measurable_snd)
    apply (ae_map_iff hf.aemeasurable hm).2
    filter_upwards [hfst.quasiMeasurePreserving.ae hlim, hpath] with p hp heq
    exact hp.congr' (Eventually.of_forall fun n => (heq n).symm)

/-- Transport a pathwise limit through its two marginals [TP4b:843–856]. -/
theorem law_of_coupled_paths {I E : Type} [Fintype I] [DecidableEq I]
    [MetricSpace E] [SecondCountableTopology E] [MeasurableSpace E] [BorelSpace E]
    (K : Matrix I I ℝ) {S : Type} [MeasurableSpace S] (μ : Measure S)
    (Z : (n : ℕ) → S → Draw H d n) (g : S → EuclideanSpace ℝ I)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (hg : MeasurePreserving g μ (multivariateGaussian 0 K))
    (Y : (n : ℕ) → Draw H d n → E) (F : EuclideanSpace ℝ I → E)
    (hY : ∀ n, Measurable (Y n)) (hF : Measurable F)
    (ha : ∀ᵐ ω ∂μ, Tendsto (fun n => Y n (Z n ω)) atTop (𝓝 (F (g ω)))) :
    TendstoInDistribution Y atTop F (primitiveLaw H (d+1)) (multivariateGaussian 0 K) := by
  letI : IsProbabilityMeasure μ := ⟨calc
    μ Set.univ = (μ.map g) Set.univ := by
      rw [Measure.map_apply hg.measurable MeasurableSet.univ, Set.preimage_univ]
    _ = 1 := by rw [hg.map_eq, measure_univ]⟩
  have hYZ (n : ℕ) : Measurable (Y n ∘ Z n) := (hY n).comp (hZ n).measurable
  have hFg : Measurable (F ∘ g) := hF.comp hg.measurable
  have hc : TendstoInDistribution (fun n => Y n ∘ Z n) atTop (F ∘ g) (fun _ => μ) μ :=
    tendstoInDistribution_of_ae_tendsto (fun n => (hYZ n).aemeasurable) hFg.aemeasurable ha
  apply (tendstoInDistribution_iff_forall_integral_rclike_tendsto ℝ
    (fun n => (hY n).aemeasurable) hF.aemeasurable).2
  intro f
  have hYn (n : ℕ) :
      (∫ z, f (Y n z) ∂primitiveLaw H (d+1) n) = ∫ ω, f (Y n (Z n ω)) ∂μ := by
    rw [← (hZ n).map_eq]
    exact integral_map (hZ n).measurable.aemeasurable
      (f.continuous.measurable.comp (hY n)).aestronglyMeasurable
  have hFn :
      (∫ z, f (F z) ∂multivariateGaussian 0 K) = ∫ ω, f (F (g ω)) ∂μ := by
    rw [← hg.map_eq]
    exact integral_map hg.measurable.aemeasurable
      (f.continuous.measurable.comp hF).aestronglyMeasurable
  simp_rw [hYn, hFn]
  exact (tendstoInDistribution_iff_forall_integral_rclike_tendsto ℝ
    (fun n => (hYZ n).aemeasurable) hFg.aemeasurable).1 hc f

/-- Joint GP of the untrained, decayed copies, with their shared readout [TP4b:843–856,2369–2399]. -/
theorem baseline_gp (H T : ℕ) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (hφ : Differentiable ℝ φ)
    (hφ' : Blocks.PLx (fun z : Rows 1 => deriv φ (z 0))) (ρ : ℝ) :
    TendstoInDistribution (fun n (z : Draw H d n) (i : Site T B) =>
      logits φ ξ (fun e => ρ ^ i.1.val * initial (AbcdParam.ntp (H+1)) z e) i.2)
      atTop WithLp.ofLp (primitiveLaw H (d+1)) (multivariateGaussian 0 (baseCov H T φ ξ ρ)) := by
  obtain ⟨R, hs⟩ := exists_smooth_routine H B φ hφ hφ'
  obtain ⟨μ, hZ, hg, ha⟩ := baseline_coupling H T φ ξ R hs ρ
  exact law_of_coupled_paths _ μ _ _ hZ hg _ _
    (measurable_baseline T φ ξ hs.diff.continuous.measurable ρ) (by fun_prop) ha

/-- The history contraction is Lipschitz on a ball with a polynomial envelope in the frozen row. -/
private theorem response_lipschitz (R : Routine H B) (l : Layer H) (s : ℕ) {L : ℝ} {p : ℕ}
    (hq : Limits.PLn (R.Q l s) L p) (m : ℕ) (a : Fin B) (v : SiteValues 0 B)
    (x y : Fin (s+1) → Rows B) (hx : ‖x‖ ≤ m) (hy : ‖y‖ ≤ m) :
    |v (0,a) * response R.Q l s x v - v (0,a) * response R.Q l s y v| ≤
      (|L| * (1 + 2 * (B : ℝ) * m) ^ p * B * ‖x-y‖) *
        (1 + ‖fun b : Fin B => v (0,b)‖) ^ (p+2) := by
  let w : Rows B := fun b => v (0,b)
  let G (u : Fin (s+1) → Rows B) : Rows (s+1) := fun t => ∑ b, u t b * w b
  have htime (t : ℕ) : timeIndex 0 t = 0 := Fin.ext (Nat.min_zero t)
  have hr (u : Fin (s+1) → Rows B) : response R.Q l s u v = R.Q l s (G u) := by
    simp only [response, htime, G, w]
  have hG (u : Fin (s+1) → Rows B) : ‖G u‖ ≤ (B : ℝ) * ‖u‖ * ‖w‖ := by
    apply (pi_norm_le_iff_of_nonneg (by positivity)).2
    intro t
    calc
      ‖∑ b, u t b * w b‖ ≤ ∑ b, ‖u t b * w b‖ := norm_sum_le _ _
      _ ≤ ∑ _ : Fin B, ‖u‖ * ‖w‖ := Finset.sum_le_sum fun b _ => by
        rw [norm_mul]
        exact mul_le_mul ((norm_le_pi_norm (u t) b).trans (norm_le_pi_norm u t))
          (norm_le_pi_norm w b) (norm_nonneg _) (norm_nonneg _)
      _ = _ := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring
  have hsub : G x - G y = G (x-y) := by
    funext t
    simp only [G, Pi.sub_apply, sub_mul, Finset.sum_sub_distrib]
  have hbox (u : Fin (s+1) → Rows B) (hu : ‖u‖ ≤ m) :
      ‖G u‖ ≤ (B : ℝ) * m * ‖w‖ := (hG u).trans (by gcongr)
  have hscale : 1 + ‖G x‖ + ‖G y‖ ≤ (1 + 2 * (B : ℝ) * m) * (1 + ‖w‖) := by
    nlinarith only [hbox x hx, hbox y hy, norm_nonneg w, (by positivity : 0 ≤ (B : ℝ) * m)]
  have ha : |v (0,a)| ≤ 1 + ‖w‖ := by
    have h : ‖w a‖ ≤ ‖w‖ := norm_le_pi_norm w a
    simpa only [Real.norm_eq_abs] using h.trans (le_add_of_nonneg_left zero_le_one)
  simp only [hr, ← mul_sub, abs_mul]
  calc
    _ ≤ (1 + ‖w‖) * (|L| * (1 + ‖G x‖ + ‖G y‖) ^ p * ‖G x - G y‖) :=
      mul_le_mul ha (hq.abs _ _) (abs_nonneg _) (by positivity)
    _ ≤ (1 + ‖w‖) * (|L| * ((1 + 2 * (B : ℝ) * m) * (1 + ‖w‖)) ^ p *
        ((B : ℝ) * ‖x-y‖ * (1 + ‖w‖))) := by
      rw [hsub]
      gcongr
      exact (hG _).trans (by gcongr; linarith)
    _ = _ := by
      simp only [mul_pow, pow_succ, w]
      ring

/-- Sum the same pointwise error budget over the entries of any physical layer. -/
private theorem layerSum_error {n : ℕ} (l : Layer H) (u v w : Weights H d n) (c : ℝ)
    (h : ∀ e, |u e - v e| ≤ c * w e) :
    |layerSum u l - layerSum v l| ≤ c * layerSum w l := by
  have sum_le {ι : Type} [Fintype ι] (f g b : ι → ℝ) (hb : ∀ i, |f i - g i| ≤ b i) :
      |(∑ i, f i) - ∑ i, g i| ≤ ∑ i, b i := by
    rw [← Finset.sum_sub_distrib]
    exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => hb i)
  by_cases hi : l.val = 0
  · simp only [layerSum, dif_pos hi, Finset.mul_sum]
    exact sum_le _ _ _ fun i => sum_le _ _ _ fun j => h (.input i j)
  · by_cases hm : l.val ≤ H
    · simp only [layerSum, dif_neg hi, dif_pos hm, Finset.mul_sum]
      exact sum_le _ _ _ fun i => sum_le _ _ _ fun j => h (.middle _ i j)
    · simp only [layerSum, dif_neg hi, dif_neg hm, Finset.mul_sum]
      exact sum_le _ _ _ fun j => h (.output j)

/-- Frozen row moments give an eventual Lipschitz bound for the empirical operator on each ball. -/
private theorem contraction_lipschitz_ae (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) {S : Type*} [MeasurableSpace S] {μ : Measure S}
    (Z : (n : ℕ) → S → Draw H d n) (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (s : ℕ) (a : Fin B) (l : Layer H) :
    ∀ᵐ ω ∂μ, ∀ m : ℕ, ∃ C : ℝ, 0 ≤ C ∧ ∀ᶠ n in atTop,
      ∀ x y : Fin (s+1) → Rows B, ‖x‖ ≤ m → ‖y‖ ≤ m →
        dist (contraction φ ξ R 1 s x ((0 : Fin 1),a) l (Z n ω))
          (contraction φ ξ R 1 s y ((0 : Fin 1),a) l (Z n ω)) ≤ C * dist x y := by
  obtain ⟨L,p,hq⟩ := hs.optimizer l s
  let proj : SiteValues 0 B →+ Rows B :=
    { toFun := fun v b => v (0,b)
      map_zero' := rfl
      map_add' := fun _ _ => rfl }
  let F (v : SiteValues 0 B) := (1 + ‖proj v‖) ^ (p+2)
  have hw : Limits.PLn (fun w : Rows B => (1 + ‖w‖) ^ (p+2)) _ (p+1) :=
    Limits.pseudoLipschitz_one_add_norm_pow (p+1)
  have hF : SitePL F := ⟨_, _, hw.comp_hom proj fun v =>
    (pi_norm_le_iff_of_nonneg (norm_nonneg v)).2 fun b => norm_le_pi_norm v (0,b)⟩
  obtain ⟨A,hA⟩ := jacobian_readout φ ξ R hs 1 l F hF
  filter_upwards [A.ae Z hZ] with ω hω
  intro m
  let D := |L| * (1 + 2 * (B : ℝ) * m) ^ p * B
  have hD : 0 ≤ D := by
    dsimp [D]
    positivity
  refine ⟨D * (|A.ket| + 1), by positivity, ?_⟩
  have hB := hω.eventually (gt_mem_nhds (show A.ket < |A.ket| + 1 by linarith [le_abs_self A.ket]))
  filter_upwards [eventually_gt_atTop (0 : ℕ), hB] with n hn hb
  rw [hA n hn] at hb
  intro x y hx hy
  let v := baseTangent (T := 0) φ ξ 1 (Z n ω)
  have he := layerSum_error l (fun e => v e (0,a) * response R.Q l s x (v e))
    (fun e => v e (0,a) * response R.Q l s y (v e)) (fun e => F (v e)) (D * ‖x-y‖)
    (fun e => response_lipschitz R l s hq m a (v e) x y hx hy)
  rw [Real.dist_eq, dist_eq_norm x y]
  simp only [contraction, ← sub_div, abs_div, abs_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) _)]
  calc
    _ ≤ (D * ‖x-y‖) * (layerSum (fun e => F (v e)) l / (n : ℝ) ^ (2 * countExponent l)) := by
      rw [← mul_div_assoc]
      exact div_le_div_of_nonneg_right he (Real.rpow_nonneg (Nat.cast_nonneg n) _)
    _ ≤ (D * ‖x-y‖) * (|A.ket| + 1) := mul_le_mul_of_nonneg_left hb.le (by positivity)
    _ = _ := by ring

/-- A dense sequence in the graph makes pointwise limits usable at sample-dependent arguments. -/
private theorem ae_moving_argument {E S : Type*} [NormedAddCommGroup E] [SecondCountableTopology E]
    [MeasurableSpace S] {μ : Measure S} (f : ℕ → S → E → ℝ) (g : E → ℝ)
    (hp : ∀ x, ∀ᵐ ω ∂μ, Tendsto (fun n => f n ω x) atTop (𝓝 (g x)))
    (hL : ∀ᵐ ω ∂μ, ∀ m : ℕ, ∃ C : ℝ, 0 ≤ C ∧ ∀ᶠ n in atTop,
      ∀ x y : E, ‖x‖ ≤ m → ‖y‖ ≤ m → dist (f n ω x) (f n ω y) ≤ C * dist x y) :
    ∀ᵐ ω ∂μ, ∀ (u : ℕ → E) (x : E), Tendsto u atTop (𝓝 x) →
      Tendsto (fun n => f n ω (u n)) atTop (𝓝 (g x)) := by
  let G := Set.range (fun x : E => (x, g x))
  letI : Nonempty G := ⟨⟨(0, g 0), ⟨0, rfl⟩⟩⟩
  obtain ⟨q, hq⟩ := TopologicalSpace.exists_dense_seq G
  have hgraph (k : ℕ) : g (q k).val.1 = (q k).val.2 := by
    obtain ⟨x, hx⟩ := (q k).property
    exact (congrArg g (congrArg Prod.fst hx)).symm.trans (congrArg Prod.snd hx)
  filter_upwards [hL, ae_all_iff.2 (fun k => hp (q k).val.1)] with ω hLip hconv
  intro u x hu
  obtain ⟨m, hm⟩ := exists_nat_ge (‖x‖ + 1)
  obtain ⟨C, hC, hbound⟩ := hLip m
  apply Metric.tendsto_nhds.2
  intro ε hε
  let δ := min 1 (ε / (4 * (C + 1)))
  have hden : 0 < 4 * (C + 1) := by linarith
  have hδ : 0 < δ := lt_min zero_lt_one (div_pos hε hden)
  have hbudget : 4 * (C + 1) * δ ≤ ε := by
    rw [mul_comm]
    exact (le_div_iff₀ hden).1 (min_le_right _ _)
  let p : G := ⟨(x, g x), ⟨x, rfl⟩⟩
  obtain ⟨k, hk⟩ := hq.mem_nhds (Metric.ball_mem_nhds p hδ)
  have hnear : max (dist (q k).val.1 x) (dist (q k).val.2 (g x)) < δ := hk
  obtain ⟨hqx, hqg⟩ := max_lt_iff.mp hnear
  have hm' (y : E) (hy : dist y x < δ) : ‖y‖ ≤ (m : ℝ) := by
    have hd : dist y x < 1 := lt_of_lt_of_le hy (min_le_left _ _)
    have h := dist_triangle y x 0
    rw [dist_zero_right, dist_zero_right] at h
    linarith
  have hlim := hconv k
  rw [hgraph] at hlim
  filter_upwards [hbound, Metric.tendsto_nhds.1 hu δ hδ,
    Metric.tendsto_nhds.1 hlim (ε / 2) (half_pos hε)] with n hn hun hkn
  have hdist : dist (u n) (q k).val.1 ≤ 2 * δ := by
    have ht := dist_triangle (u n) x (q k).val.1
    rw [dist_comm x] at ht
    linarith
  have he := (hn (u n) (q k).val.1 (hm' _ hun) (hm' _ hqx)).trans
    (mul_le_mul_of_nonneg_left hdist hC)
  have htri := dist_triangle (f n ω (u n)) (f n ω (q k).val.1) (g x)
  have htri' := dist_triangle (f n ω (q k).val.1) (q k).val.2 (g x)
  linarith only [he, htri, htri', hkn, hqg, hbudget, hδ.le]

/-- Prefix k uses the new physical tensors strictly below k and the old ones from k on. -/
private def updatePrefix {n : ℕ} (U V : Weights H d n) (k : ℕ) : Weights H d n :=
  fun e => if e.layer.val < k then V e else U e

/-- Interpolate a single tensor while the other physical tensors stay fixed. -/
private def layerLogit {n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (U V : Weights H d n)
    (l : Layer H) (a : Fin B) (t : ℝ) : ℝ :=
  let W := updatePrefix U V l.val
  let W' := updatePrefix U V (l.val+1)
  logits φ ξ (fun e => W e + t * (W' e - W e)) a

/-- The executed forward pass is differentiable along each affine tensor segment. -/
private theorem differentiable_layerLogit {n : ℕ} (φ : ℝ → ℝ) (hφ : Differentiable ℝ φ)
    (ξ : Fin B → Fin d → ℝ) (U V : Weights H d n) (l : Layer H) (a : Fin B) :
    Differentiable ℝ (layerLogit φ ξ U V l a) := by
  let W (t : ℝ) (e : Edge H d n) := updatePrefix U V l.val e +
    t * (updatePrefix U V (l.val+1) e - updatePrefix U V l.val e)
  have hW (e : Edge H d n) : Differentiable ℝ (fun t => W t e) := by
    dsimp [W]
    fun_prop
  have hpre : ∀ k i, Differentiable ℝ (fun t => preact φ ξ (W t) k a i) := by
    intro k
    induction k with
    | zero =>
      intro i
      simp only [preact, Ops.linear_apply, mul_one]
      exact Differentiable.fun_sum fun j _ => (hW (.input i j)).mul (differentiable_const _)
    | succ k ih =>
      intro i
      by_cases hk : k < H
      · simp only [preact, dif_pos hk, Ops.linear_apply, mul_one]
        exact Differentiable.fun_sum fun j _ =>
          (hW (.middle ⟨k,hk⟩ i j)).mul (hφ.comp (ih j))
      · simpa only [preact, dif_neg hk, Pi.zero_apply] using
          (differentiable_const 0 : Differentiable ℝ (fun _ : ℝ => (0 : ℝ)))
  change Differentiable ℝ (fun t => logits φ ξ (W t) a)
  simp only [logits, Ops.linear_apply, mul_one]
  exact Differentiable.fun_sum fun i _ => (hW (.output i)).mul (hφ.comp (hpre H i))

/-- Interpolate the selected physical tensor after replacing all earlier tensors. -/
private def segmentWeights {n : ℕ} (U V : Weights H d n) (l : Layer H) (t : ℝ) : Weights H d n :=
  fun e => updatePrefix U V l.val e + t * (updatePrefix U V (l.val+1) e - updatePrefix U V l.val e)

/-- Reverse differentiation along a single tensor segment pairs only that tensor with its increment. -/
private theorem layerLogit_deriv {n : ℕ} (φ : ℝ → ℝ) (hφ : Differentiable ℝ φ)
    (ξ : Fin B → Fin d → ℝ) (U V : Weights H d n) (l : Layer H) (a : Fin B) (t : ℝ) :
    deriv (layerLogit φ ξ U V l a) t =
      layerSum (fun e => jacobian φ ξ (segmentWeights U V l t) a e * (V e - U e)) l := by
  let W := segmentWeights U V l
  let A := W t
  let D (e : Edge H d n) := updatePrefix U V (l.val+1) e - updatePrefix U V l.val e
  let J := jacobian φ ξ A a
  let v (k : ℕ) (i : Fin n) := deriv (fun x => preact φ ξ (W x) k a i) t
  let P (k : ℕ) := ∑ i, sensitivity φ ξ A k a i * v k i
  let total := layerSum (fun e => J e * (V e - U e)) l
  have hD (e : Edge H d n) : D e = if e.layer.val = l.val then V e - U e else 0 := by
    rcases lt_trichotomy e.layer.val l.val with h | h | h
    · simp only [D, updatePrefix, if_pos h, if_pos (show e.layer.val < l.val+1 by omega), sub_self,
        if_neg h.ne]
    · simp only [D, updatePrefix, if_neg (show ¬ e.layer.val < l.val by omega),
        if_pos (show e.layer.val < l.val+1 by omega), if_pos h]
    · simp only [D, updatePrefix, if_neg (show ¬ e.layer.val < l.val by omega),
        if_neg (show ¬ e.layer.val < l.val+1 by omega), sub_self, if_neg h.ne']
  have hw (e : Edge H d n) : HasDerivAt (fun x => W x e) (D e) t := by
    have h := ((hasDerivAt_id t).mul_const (D e)).const_add (updatePrefix U V l.val e)
    simp only [id_eq, one_mul] at h
    exact h
  have hv (k : ℕ) (i : Fin n) : HasDerivAt (fun x => preact φ ξ (W x) k a i) (v k i) t := by
    apply DifferentiableAt.hasDerivAt
    induction k generalizing i with
    | zero =>
      simp only [preact, Ops.linear_apply, mul_one]
      exact DifferentiableAt.fun_sum fun j _ => (hw (.input i j)).differentiableAt.mul_const _
    | succ k ih =>
      by_cases hk : k < H
      · simp only [preact, dif_pos hk, Ops.linear_apply, mul_one]
        exact DifferentiableAt.fun_sum fun j _ => (hw (.middle ⟨k,hk⟩ i j)).differentiableAt.mul
          ((hφ _).comp t (ih j))
      · simp only [preact, dif_neg hk, Pi.zero_apply]
        exact differentiableAt_const _
  have v₀ (i : Fin n) : v 0 i = ∑ j, D (.input i j) * ξ a j := by
    simpa only [v, preact, Ops.linear_apply, mul_one] using
      (HasDerivAt.fun_sum (u := Finset.univ) (fun j _ => (hw (.input i j)).mul_const (ξ a j))).deriv
  have vnext (k : Fin H) (i : Fin n) : v (k.val+1) i = ∑ j,
      (D (.middle k i j) * φ (preact φ ξ A k.val a j) +
        A (.middle k i j) * (deriv φ (preact φ ξ A k.val a j) * v k.val j)) := by
    have hd := (HasDerivAt.fun_sum (u := Finset.univ) (fun j _ => (hw (.middle k i j)).mul
        ((hφ _).hasDerivAt.comp t (hv k.val j)))).deriv
    simp only [v, preact, dif_pos k.isLt, Ops.linear_apply, mul_one, Function.comp_def]
    exact hd
  have hrev (k : Fin H) (j : Fin n) : sensitivity φ ξ A k.val a j =
      (∑ i, sensitivity φ ξ A (k.val+1) a i * A (.middle k i j)) * deriv φ (preact φ ξ A k.val a j) := by
    have hk := k.isLt
    let r := H-(k.val+1)
    have hr : r < H := by
      dsimp only [r]
      omega
    have hidx : (⟨H-1-r, by omega⟩ : Fin H) = k := by
      apply Fin.ext
      change H-1-(H-(k.val+1)) = k.val
      omega
    have hdepth : H-k.val = r+1 := by
      dsimp only [r]
      omega
    have hnext : H-r = k.val+1 := by
      dsimp only [r]
      omega
    change upstream φ ξ A (H-k.val) a j * _ =
      (∑ i, (upstream φ ξ A r a i * _) * A (.middle k i j)) * _
    rw [hdepth, upstream]
    simp only [dif_pos hr, Ops.linearT_apply, mul_one, hidx, hnext]
  have cut (k : ℕ) (hk : k ≤ H) : P k = if l.val ≤ k then total else 0 := by
    induction k with
    | zero =>
      by_cases hl : l.val = 0
      · simp only [P, v₀, hD, Edge.layer, Fin.val_zero, hl, if_true, Finset.mul_sum]
        simp [total, layerSum, hl, J, jacobian, mul_left_comm, mul_comm, mul_assoc]
      · simp [P, v₀, hD, Edge.layer, hl, Ne.symm hl]
    | succ k ih =>
      let b : Fin H := ⟨k,hk⟩
      let M := ∑ i, ∑ j, J (.middle b i j) * D (.middle b i j)
      have step : P (k+1) = M + P k := by
        let z (i j : Fin n) := sensitivity φ ξ A (k+1) a i * A (.middle b i j) *
          deriv φ (preact φ ξ A k a j) * v k j
        calc
          P (k+1) = ∑ i, ∑ j, (J (.middle b i j) * D (.middle b i j) + z i j) := by
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [show v (k+1) i = _ from vnext b i, Finset.mul_sum]
            refine Finset.sum_congr rfl fun j _ => ?_
            dsimp only [z, J, jacobian, b]
            ring
          _ = M + ∑ i, ∑ j, z i j := by simp only [M, Finset.sum_add_distrib]
          _ = M + ∑ j, ∑ i, z i j := congrArg (M + ·) Finset.sum_comm
          _ = M + P k := by
            apply congrArg (M + ·)
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [show sensitivity φ ξ A k a j = _ from hrev b j]
            simp only [z, Finset.sum_mul, b]
      rw [step, ih (by omega)]
      by_cases he : l.val = k+1
      · have h0 : l.val ≠ 0 := by omega
        have hm : l.val ≤ H := by omega
        simp [M, total, hD, Edge.layer, b, h0, hm, he, hk, layerSum]
      · have hm : M = 0 := by simp [M, hD, Edge.layer, b, Ne.symm he]
        rw [hm, zero_add]
        split_ifs <;> first | rfl | (exfalso; omega)
  have hd := (HasDerivAt.fun_sum (u := Finset.univ) (fun j _ => (hw (.output j)).mul
    ((hφ _).hasDerivAt.comp t (hv H j)))).deriv
  have hout : deriv (layerLogit φ ξ U V l a) t =
      (∑ j, J (.output j) * D (.output j)) + P H := by
    have hfun : layerLogit φ ξ U V l a =
        fun x => ∑ j, W x (.output j) * φ (preact φ ξ (W x) H a j) := by
      funext x
      simp only [layerLogit, logits, Ops.linear_apply, mul_one]
      rfl
    rw [hfun, show deriv (fun x => ∑ j, W x (.output j) * φ (preact φ ξ (W x) H a j)) t = _ from hd, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [J, jacobian, sensitivity, Nat.sub_self, upstream, A, Function.comp_apply]
    ring
  change _ = total
  rw [hout, cut H le_rfl]
  by_cases hm : l.val ≤ H
  · simp [hD, Edge.layer, show H+1 ≠ l.val by omega, hm]
  · have hlast : l.val = H+1 := by
      have := l.isLt
      omega
    have h0 : l.val ≠ 0 := by omega
    simp [hD, Edge.layer, total, layerSum, hm, h0, hlast]

/-- Each entry records its target Jacobian and the optimizer's source history before applying Q. -/
private def slopeSamples {n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (s : ℕ) (a : Fin B) (l : Layer H) (z : Draw H d n) (t : ℝ) (e : Edge H d n) : Rows ((s+1)+1) :=
  let p := AbcdParam.ntp (H+1)
  let past := history p φ ξ R 0 (plain H d) z s
  let A := segmentWeights (past (Fin.last s)) (trained p φ ξ R 0 (plain H d) (s+1) z) l t
  Fin.cons ((n : ℝ) ^ (p.d e.layer - p.a e.layer) * jacobian φ ξ A a e)
    (fun u => optimizerInput p φ ξ R u.val (past u) e)

/-- The comparison samples use the same error history on the initialization Jacobian. -/
private def baseSamples {n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (s : ℕ) (a : Fin B) (χ : Fin (s+1) → Rows B) (z : Draw H d n) (e : Edge H d n) : Rows ((s+1)+1) :=
  let J := baseTangent (T := 0) φ ξ 1 z e
  Fin.cons (J (0,a)) (fun u => ∑ b, χ u b * J (timeIndex 0 u.val,b))

private def edgeAverage {n : ℕ} (l : Layer H) : Weights H d n →ₗ[ℝ] ℝ where
  toFun f := layerSum f l / (n : ℝ)^(2*countExponent l)
  map_add' f g := by
    unfold layerSum
    split_ifs <;> simp only [Pi.add_apply,Finset.sum_add_distrib,add_div]
  map_smul' c f := by
    unfold layerSum
    split_ifs <;> simp only [RingHom.id_apply,Pi.smul_apply,smul_eq_mul,← Finset.mul_sum,mul_div_assoc]

private theorem edgeAverage_mono {n : ℕ} (l : Layer H) {f g : Weights H d n} (h : ∀ e, f e ≤ g e) :
    edgeAverage l f ≤ edgeAverage l g := by
  change layerSum f l / _ ≤ layerSum g l / _
  apply div_le_div_of_nonneg_right _ (Real.rpow_nonneg (Nat.cast_nonneg _) _)
  unfold layerSum
  split_ifs
  · exact Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => h (.input i j)
  · exact Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => h (.middle _ i j)
  · exact Finset.sum_le_sum fun i _ => h (.output i)

/-- A single frozen Jacobian moment bounds the histories for every signal in a bounded ball. -/
private theorem baseSamples_moment_ae (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) {S : Type*} [MeasurableSpace S] {μ : Measure S}
    (Z : (n : ℕ) → S → Draw H d n) (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (s : ℕ) (a : Fin B) (l : Layer H) (p : ℕ) :
    ∀ᵐ ω ∂μ, ∀ M : ℝ, ∃ K : ℝ, ∀ᶠ n in atTop, ∀ χ : Fin (s+1) → Rows B, ‖χ‖ ≤ M →
      layerSum (fun e => (1 + ‖baseSamples φ ξ s a χ (Z n ω) e‖)^p) l /
        (n : ℝ) ^ (2 * countExponent l) ≤ K := by
  let proj : SiteValues 0 B →+ Rows B :=
    { toFun := fun v b => v (0,b)
      map_zero' := rfl
      map_add' := fun _ _ => rfl }
  let F (v : SiteValues 0 B) := (1 + ‖proj v‖)^(p+1)
  have hw : Limits.PLn (fun w : Rows B => (1 + ‖w‖)^(p+1)) _ p :=
    Limits.pseudoLipschitz_one_add_norm_pow p
  have hF : SitePL F := ⟨_, _, hw.comp_hom proj fun v =>
    (pi_norm_le_iff_of_nonneg (norm_nonneg v)).2 fun b => norm_le_pi_norm v (0,b)⟩
  obtain ⟨A,hA⟩ := jacobian_readout φ ξ R hs 1 l F hF
  filter_upwards [A.ae Z hZ] with ω hω
  intro M
  let C := 1 + (B : ℝ) * |M|
  have hC : 1 ≤ C := le_add_of_nonneg_right (mul_nonneg (Nat.cast_nonneg _) (abs_nonneg _))
  refine ⟨C^p * (|A.ket| + 1), ?_⟩
  have hb := hω.eventually (gt_mem_nhds (show A.ket < |A.ket| + 1 by linarith [le_abs_self A.ket]))
  filter_upwards [eventually_gt_atTop (0 : ℕ), hb] with n hn hbound
  intro χ hχ
  let J := baseTangent (T := 0) φ ξ 1 (Z n ω)
  let Y := baseSamples φ ξ s a χ (Z n ω)
  have hy (e : Edge H d n) : ‖Y e‖ ≤ C * ‖proj (J e)‖ := by
    apply (pi_norm_le_iff_of_nonneg (mul_nonneg (by linarith only [hC]) (norm_nonneg _))).2
    refine Fin.cases ?_ (fun u => ?_)
    · change ‖J e (0,a)‖ ≤ _
      exact (norm_le_pi_norm (proj (J e)) a).trans (le_mul_of_one_le_left (norm_nonneg _) hC)
    · change ‖∑ b, χ u b * J e (timeIndex 0 u.val,b)‖ ≤ _
      have ht : timeIndex 0 u.val = 0 := Subsingleton.elim (α := Fin 1) _ _
      rw [ht]
      calc
        _ ≤ ∑ b : Fin B, ‖χ u b * J e (0,b)‖ := norm_sum_le _ _
        _ ≤ ∑ _ : Fin B, |M| * ‖proj (J e)‖ := Finset.sum_le_sum fun b _ => by
          rw [norm_mul]
          exact mul_le_mul ((norm_le_pi_norm (χ u) b).trans
            ((norm_le_pi_norm χ u).trans (hχ.trans (le_abs_self _))))
            (norm_le_pi_norm (proj (J e)) b) (norm_nonneg _) (abs_nonneg _)
        _ ≤ _ := by
          simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, C]
          nlinarith only [norm_nonneg (proj (J e))]
  have he (e : Edge H d n) : (1 + ‖Y e‖)^p ≤ C^p * F (J e) := by
    have hv := norm_nonneg (proj (J e))
    calc
      _ ≤ (C * (1 + ‖proj (J e)‖))^p := pow_le_pow_left₀ (by positivity)
        (by linarith only [hy e, hC]) _
      _ = C^p * (1 + ‖proj (J e)‖)^p := mul_pow _ _ _
      _ ≤ _ := mul_le_mul_of_nonneg_left
        (pow_le_pow_right₀ (by linarith only [hv]) (Nat.le_succ p)) (pow_nonneg (by linarith only [hC]) _)
  rw [hA n hn] at hbound
  let v : Weights H d n := fun e => F (J e)
  calc
    _ ≤ edgeAverage l (C^p • v) := edgeAverage_mono l he
    _ = C^p * edgeAverage l v := map_smul (edgeAverage l) _ _
    _ ≤ _ := mul_le_mul_of_nonneg_left hbound.le (pow_nonneg (by linarith only [hC]) _)

/-- A width-dependent envelope smaller than every positive power of the width. -/
private structure WidthBound where
  val : ℕ → ℝ
  one_le : ∀ n, 1 ≤ val n
  small : ∀ ε : ℝ, 0 < ε → ∀ᶠ n : ℕ in atTop, val n ≤ (n : ℝ)^ε

private instance : CoeFun WidthBound (fun _ => ℕ → ℝ) := ⟨WidthBound.val⟩

private def WidthBound.const (x : ℝ) : WidthBound where
  val _ := max 1 x
  one_le _ := le_max_left _ _
  small _ h := ((tendsto_rpow_atTop h).comp tendsto_natCast_atTop_atTop).eventually_ge_atTop _

private def WidthBound.add (A B : WidthBound) : WidthBound where
  val n := A n + B n
  one_le n := by linarith only [A.one_le n,B.one_le n]
  small ε hε := by
    have hg := ((tendsto_rpow_atTop (half_pos hε)).comp tendsto_natCast_atTop_atTop).eventually_ge_atTop 2
    filter_upwards [A.small _ (half_pos hε), B.small _ (half_pos hε), hg, eventually_gt_atTop 0]
      with n ha hb htwo hn
    have htwo' : 2 ≤ (n : ℝ)^(ε/2) := htwo
    rw [← add_halves ε,Real.rpow_add (Nat.cast_pos.mpr hn)]
    nlinarith only [ha,hb,mul_nonneg (sub_nonneg.mpr htwo') (Real.rpow_nonneg (Nat.cast_nonneg n) (ε/2))]

private def WidthBound.mul (A B : WidthBound) : WidthBound where
  val n := A n * B n
  one_le n := one_le_mul_of_one_le_of_one_le (A.one_le n) (B.one_le n)
  small ε hε := by
    filter_upwards [A.small _ (half_pos hε),B.small _ (half_pos hε),eventually_gt_atTop 0] with n ha hb hn
    rw [← add_halves ε,Real.rpow_add (Nat.cast_pos.mpr hn)]
    exact mul_le_mul ha hb (zero_le_one.trans (B.one_le n)) (Real.rpow_nonneg (Nat.cast_nonneg _) _)

private def WidthBound.pow (A : WidthBound) (p : ℕ) : WidthBound where
  val n := A n ^ p
  one_le n := one_le_pow₀ (A.one_le n)
  small ε hε := by
    cases p with
    | zero =>
      filter_upwards [eventually_ge_atTop (1 : ℕ)] with n hn
      simpa only [pow_zero] using Real.one_le_rpow (by exact_mod_cast hn : 1 ≤ (n : ℝ)) hε.le
    | succ p =>
      let v := ε / (p+1 : ℕ)
      have hv : 0 < v := div_pos hε (by positivity)
      filter_upwards [A.small v hv] with n hn
      calc
        _ ≤ ((n : ℝ)^v)^(p+1) := pow_le_pow_left₀ (zero_le_one.trans (A.one_le n)) hn _
        _ = (n : ℝ)^ε := by
          dsimp only [v]
          rw [← Real.rpow_mul_natCast (Nat.cast_nonneg n),div_mul_cancel₀ _ (by positivity)]

/-- Multiplying a width envelope by the inverse square root of the width gives a vanishing error. -/
private theorem WidthBound.div_sqrt (K : WidthBound) :
    Tendsto (fun n : ℕ => K n / Real.sqrt n) atTop (𝓝 0) := by
  have hlim := (tendsto_rpow_neg_atTop (by norm_num : (0 : ℝ) < 1/4)).comp tendsto_natCast_atTop_atTop
  apply squeeze_zero' (Eventually.of_forall fun n => div_nonneg (zero_le_one.trans (K.one_le n))
    (Real.sqrt_nonneg _)) _ hlim
  filter_upwards [K.small (1/4) (by norm_num),eventually_gt_atTop 0] with n hn hn'
  calc
    _ ≤ (n : ℝ)^(1/4 : ℝ) / Real.sqrt n := div_le_div_of_nonneg_right hn (Real.sqrt_nonneg _)
    _ = (n : ℝ)^(-(1/4) : ℝ) := by
      rw [Real.sqrt_eq_rpow,← Real.rpow_sub (Nat.cast_pos.mpr hn')]
      norm_num

/-- Gaussian fields and operator norms obey their width bounds on a common event of the supplied coupling. -/
private theorem frozen_width_bounds (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) {S : Type*} [MeasurableSpace S] {μ : Measure S}
    (Z : (n : ℕ) → S → Draw H d n) (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) :
    ∀ᵐ ω ∂μ, ∃ K : WidthBound, (∀ n i, ‖fieldRows (T := 0) φ ξ 1 (Z n ω) i‖ ≤ K n) ∧
      ∀ᶠ n in atTop, ∀ k : Fin H, Programs.Stab.OpNormLe
        (fun i j => (Z n ω).2 (k,i,j) / Real.sqrt n) 8 := by
  let X := fun n (z : Draw H d n) => fieldRows (T := 0) φ ξ 1 z
  have hmom (b : ℕ) : ∀ᵐ ω ∂μ, ∀ᶠ n in atTop, (∑ i, ‖X n (Z n ω) i‖^(8*(b+1))) / n ≤ n := by
    let q := 8*(b+1)-1
    have he : q+1 = 8*(b+1) := by
      dsimp [q]
      omega
    have h := bp_field_rate (T := 0) φ ξ R hs 1 Rate.rateIdeal_summableRate
      _ _ q (Limits.pseudoLipschitz_one_add_norm_pow q)
    have hh := ProgramsAS.ae_tendsto_of_summable h μ Z (fun n => (hZ n).measurable) (fun n => (hZ n).map_eq)
    filter_upwards [hh] with ω hω
    obtain ⟨M,hM⟩ : ∃ M : ℝ, ∀ᶠ n in atTop,
        (∑ i, (1+‖X n (Z n ω) i‖)^(q+1)) / n < M := ⟨_,hω.eventually_lt_const (lt_add_one _)⟩
    filter_upwards [hM,tendsto_natCast_atTop_atTop.eventually_ge_atTop M] with n hn hn'
    rw [← he]
    refine le_trans (div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n))
      (hn.le.trans hn')
    exact pow_le_pow_left₀ (norm_nonneg _) (le_add_of_nonneg_left zero_le_one) _
  have hop (k : Fin H) : ∀ᵐ ω ∂μ, ∀ᶠ n in atTop, Programs.Stab.OpNormLe
      (fun i j => (Z n ω).2 (k,i,j) / Real.sqrt n) 8 := by
    have hW (n : ℕ) : MeasurePreserving (fun ω => (Z n ω).2) μ (Programs.matsLaw H n) :=
      measurePreserving_snd.comp (hZ n)
    have h := ProgramsAS.ae_eventually_of_summable (Rate.opNorm_I Rate.rateIdeal_summableRate k) μ
      (fun n ω => (Z n ω).2) (fun n => (hW n).measurable) (fun n => (hW n).map_eq)
    simpa only [Set.mem_setOf_eq,not_not,Programs.blk] using h
  filter_upwards [ae_all_iff.2 hmom,ae_all_iff.2 hop] with ω hrow hmatrix
  let K (n : ℕ) := max 1 ‖X n (Z n ω)‖
  have hk : ∀ ε : ℝ, 0 < ε → ∀ᶠ n : ℕ in atTop, K n ≤ (n : ℝ)^ε := by
    intro ε hε
    obtain ⟨b,hb⟩ := exists_nat_one_div_lt hε
    filter_upwards [hrow b,eventually_ge_atTop 1] with n hn hn₁
    have hn' : 1 ≤ (n : ℝ) := by exact_mod_cast hn₁
    have hd : 1 / (4 * (↑(b+1 : ℕ) : ℝ)) ≤ ε := by
      have hb' : 1 / ((b : ℝ) + 1) < ε := by simpa only [Nat.cast_add,Nat.cast_one] using hb
      push_cast
      exact (one_div_le_one_div_of_le (by positivity : (0 : ℝ) < b+1)
        (by linarith [(Nat.cast_nonneg b : (0 : ℝ) ≤ b)] : (b : ℝ)+1 ≤ 4*(b+1))).trans hb'.le
    refine max_le (Real.one_le_rpow hn' hε.le) ((pi_norm_le_iff_of_nonneg
      (Real.rpow_nonneg (Nat.cast_nonneg _) _)).2 fun i => ?_)
    exact (ProgramsAS.rows_le_of_rowMom (Nat.succ_pos b) hn₁ hn i).trans
      (Real.rpow_le_rpow_of_exponent_le hn' hd)
  refine ⟨⟨K,fun n => le_max_left _ _,hk⟩,fun n i => (norm_le_pi_norm (X n (Z n ω)) i).trans
    (le_max_right _ _),Filter.eventually_all.2 hmatrix⟩

private def WidthBound.total {ι : Type} [Fintype ι] (K : ι → WidthBound) : WidthBound where
  val n := 1 + ∑ i, K i n
  one_le n := le_add_of_nonneg_right (Finset.sum_nonneg fun i _ => zero_le_one.trans ((K i).one_le n))
  small ε hε := by
    let b := ε/2
    have hb : 0 < b := half_pos hε
    have h := ((tendsto_rpow_atTop hb).comp tendsto_natCast_atTop_atTop).eventually_ge_atTop
      (1 + Fintype.card ι : ℝ)
    filter_upwards [Filter.eventually_all.2 (fun i => (K i).small b hb),h,eventually_ge_atTop 1]
      with n hk hc hn
    have hsum := Finset.sum_le_sum (s := Finset.univ) (fun i _ => hk i)
    simp only [Finset.sum_const,Finset.card_univ,nsmul_eq_mul] at hsum
    have hc' : 1 + (Fintype.card ι : ℝ) ≤ (n : ℝ)^b := hc
    have hreal : 1 ≤ (n : ℝ) := by exact_mod_cast hn
    have h1 := Real.one_le_rpow hreal hb.le
    rw [show ε = b+b from (add_halves ε).symm,Real.rpow_add (zero_lt_one.trans_le hreal)]
    nlinarith only [hsum,h1,mul_le_mul_of_nonneg_right hc' (Real.rpow_nonneg (Nat.cast_nonneg n) b)]

private theorem WidthBound.le_total {ι : Type} [Fintype ι] (K : ι → WidthBound) (i : ι) (n : ℕ) :
    K i n ≤ WidthBound.total K n :=
  (Finset.single_le_sum (f := fun j => K j n) (fun j _ => zero_le_one.trans ((K j).one_le n))
    (Finset.mem_univ i)).trans (le_add_of_nonneg_left zero_le_one)

private structure RowError {n : ℕ} (x y : Rows n) (K : ℝ) : Prop where
  left : ∀ i, |x i| ≤ K
  right : ∀ i, |y i| ≤ K
  gap : ProgramsAS.l2 (x-y) ≤ K

private def RowClose (x y : (n : ℕ) → Rows n) : Prop :=
  ∃ K : WidthBound, ∀ᶠ n in atTop, RowError (x n) (y n) (K n)

/-- A frozen maximum and an unnormalized Euclidean error control both row maxima. -/
private theorem rowClose_of_gap {x y : (n : ℕ) → Rows n} (A B : WidthBound)
    (ha : ∀ᶠ n in atTop, ∀ i, |y n i| ≤ A n) (hb : ∀ᶠ n in atTop, ProgramsAS.l2 (x n-y n) ≤ B n) :
    RowClose x y := by
  refine ⟨A.add B, ?_⟩
  filter_upwards [ha,hb] with n hn he
  refine ⟨fun i => ?_,fun i => (hn i).trans (le_add_of_nonneg_right (zero_le_one.trans (B.one_le n))),
    he.trans (le_add_of_nonneg_left (zero_le_one.trans (A.one_le n)))⟩
  have hd := (ProgramsAS.abs_le_l2 (x n-y n) i).trans he
  have ht := abs_add_le (x n i-y n i) (y n i)
  rw [sub_add_cancel] at ht
  change |x n i-y n i| ≤ B n at hd
  change _ ≤ A n+B n
  linarith only [hd,ht,hn i]

/-- A finite PL gate preserves an unnormalized Euclidean error with a subpolynomial envelope. -/
private theorem rowClose_map {k : ℕ} (f : Rows k → ℝ) (hf : Blocks.PLx f)
    {x y : Fin k → (n : ℕ) → Rows n} (h : ∀ b, RowClose (x b) (y b)) :
    RowClose (fun n i => f (fun b => x b n i)) (fun n i => f (fun b => y b n i)) := by
  obtain ⟨L,p,hp⟩ := hf
  have hpl : Limits.PLn f L p := hp
  choose K hK using h
  let M := WidthBound.total K
  let V := (WidthBound.const (|f 0| + |L|)).mul (((WidthBound.const 1).add M).pow (p+1))
  let D := (WidthBound.const |L|).mul (((WidthBound.const 1).add (M.add M)).pow p)
  let C := (WidthBound.const (k+1 : ℝ)).mul M
  have hM : ∀ᶠ n in atTop, ∀ b, RowError (x b n) (y b n) (M n) := by
    filter_upwards [Filter.eventually_all.2 hK] with n hn b
    exact ⟨fun i => ((hn b).left i).trans (WidthBound.le_total K b n),
      fun i => ((hn b).right i).trans (WidthBound.le_total K b n),
      (hn b).gap.trans (WidthBound.le_total K b n)⟩
  apply rowClose_of_gap V (D.mul C)
  · filter_upwards [hM] with n hn i
    have hb : ‖fun b => y b n i‖ ≤ M n := (pi_norm_le_iff_of_nonneg
      (zero_le_one.trans (M.one_le n))).2 fun b => by simpa only [Real.norm_eq_abs] using (hn b).right i
    change _ ≤ max 1 (|f 0|+|L|) * (max 1 (1 : ℝ)+M n)^(p+1)
    rw [max_self]
    exact (hpl.growth _).trans (mul_le_mul (le_max_right _ _)
      (pow_le_pow_left₀ (by positivity) (by linarith only [hb]) _) (by positivity)
      (zero_le_one.trans (le_max_left _ _)))
  · filter_upwards [hM] with n hn
    let X (i : Fin n) (b : Fin k) := x b n i
    let Y (i : Fin n) (b : Fin k) := y b n i
    let g (i : Fin n) := ‖X i-Y i‖
    have hd (i : Fin n) : |f (X i)-f (Y i)| ≤ D n * g i := by
      have hm := zero_le_one.trans (M.one_le n)
      have hx : ‖X i‖ ≤ M n := (pi_norm_le_iff_of_nonneg hm).2 fun b => by
        simpa only [X,Real.norm_eq_abs] using (hn b).left i
      have hy : ‖Y i‖ ≤ M n := (pi_norm_le_iff_of_nonneg hm).2 fun b => by
        simpa only [Y,Real.norm_eq_abs] using (hn b).right i
      apply (hpl.abs (X i) (Y i)).trans
      apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
      apply mul_le_mul (le_max_right _ _) _ (by positivity) (zero_le_one.trans (le_max_left _ _))
      apply pow_le_pow_left₀ (by positivity)
      change 1+‖X i‖+‖Y i‖ ≤ max 1 (1 : ℝ)+(M n+M n)
      linarith only [hx,hy,le_max_left (1 : ℝ) 1]
    have hb (b : Fin k) : (∑ i, ((x b n-y b n) i)^2) ≤ (M n)^2 := by
      have h₂ := pow_le_pow_left₀ (ProgramsAS.l2_nonneg _) (hn b).gap 2
      simpa only [ProgramsAS.l2,Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)] using h₂
    have hg : ProgramsAS.l2 g ≤ C n := by
      change Real.sqrt (∑ i, (g i)^2) ≤ C n
      apply Real.sqrt_le_iff.mpr
      refine ⟨zero_le_one.trans (C.one_le n),?_⟩
      calc
        (∑ i, (g i)^2) ≤ ∑ i, ∑ b, ((x b n-y b n) i)^2 :=
          Finset.sum_le_sum fun i _ => Programs.Stab.norm_sq_le_sum_sq (X i-Y i)
        _ = ∑ b, ∑ i, ((x b n-y b n) i)^2 := Finset.sum_comm
        _ ≤ ∑ _ : Fin k, (M n)^2 := Finset.sum_le_sum fun b _ => hb b
        _ ≤ _ := by
          simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul]
          change (k : ℝ)*M n^2 ≤ (max 1 ((k : ℝ)+1)*M n)^2
          rw [max_eq_right (by linarith [(Nat.cast_nonneg k : (0 : ℝ) ≤ k)]),mul_pow]
          apply mul_le_mul_of_nonneg_right _ (sq_nonneg _)
          nlinarith [sq_nonneg (k : ℝ),(Nat.cast_nonneg k : (0 : ℝ) ≤ k)]
    calc
      _ ≤ ProgramsAS.l2 (fun i => D n * g i) := ProgramsAS.l2_mono hd
      _ = D n * ProgramsAS.l2 g := by rw [ProgramsAS.l2_const_mul,abs_of_nonneg (zero_le_one.trans (D.one_le n))]
      _ ≤ _ := mul_le_mul_of_nonneg_left hg (zero_le_one.trans (D.one_le n))

private def weightUnit (n : ℕ) (l : Layer H) :=
  (n : ℝ)^((AbcdParam.ntp (H+1)).a l + (AbcdParam.ntp (H+1)).c l)

private def WeightsNear (W W₀ : (n : ℕ) → Weights H d n) : Prop :=
  ∃ K : WidthBound, ∀ᶠ n in atTop, ∀ e, weightUnit n e.layer * |W n e-W₀ n e| ≤ K n

private theorem nt_input_units (n : ℕ) : weightUnit n (0 : Layer H) = Real.sqrt n := by
  have h : (0 : Layer H) ≠ Fin.last (H+1) := by
    intro e
    have := congrArg Fin.val e
    simp at this
  unfold weightUnit
  rw [Real.sqrt_eq_rpow]
  congr 1
  norm_num [AbcdParam.ntp,AbcdParam.uniform,h]

private theorem nt_middle_units {n : ℕ} (hn : 0 < n) (k : Fin H) :
    weightUnit n k.succ.castSucc = (n : ℝ)*Real.sqrt n := by
  have he : (AbcdParam.ntp (H+1)).a k.succ.castSucc + (AbcdParam.ntp (H+1)).c k.succ.castSucc =
      1 + (1/2 : ℝ) := by
    norm_num [AbcdParam.ntp,AbcdParam.uniform,Fin.castSucc_ne_last]
  rw [weightUnit,he,Real.rpow_add (Nat.cast_pos.mpr hn),Real.rpow_one,Real.sqrt_eq_rpow]

private theorem nt_output_units (n : ℕ) : weightUnit n (Fin.last (H+1)) = n := by
  have he : (AbcdParam.ntp (H+1)).a (Fin.last (H+1)) + (AbcdParam.ntp (H+1)).c (Fin.last (H+1)) =
      1 := by norm_num [AbcdParam.ntp,AbcdParam.uniform]
  rw [weightUnit,he,Real.rpow_one]

/-- The initialized matrix propagates the input error, and the changed matrix acts on the actual input. -/
private theorem rowClose_square
    (A F : (n : ℕ) → Fin n → Fin n → ℝ) {x y : (n : ℕ) → Rows n} (hxy : RowClose x y)
    (W V : WidthBound) (ha : ∀ᶠ n : ℕ in atTop, ∀ i j, (n : ℝ)*Real.sqrt n*|A n i j-F n i j| ≤ W n)
    (hop : ∀ᶠ n in atTop, Programs.Stab.OpNormLe (F n) 8)
    (href : ∀ᶠ n in atTop, ∀ i, |∑ j, F n i j*y n j| ≤ V n) :
    RowClose (fun n i => ∑ j, A n i j*x n j) (fun n i => ∑ j, F n i j*y n j) := by
  obtain ⟨B,hB⟩ := hxy
  apply rowClose_of_gap V (((WidthBound.const 8).add W).mul B) href
  filter_upwards [ha,hop,hB,eventually_gt_atTop (0 : ℕ)] with n hw hF hb hn
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hroot := Real.sqrt_pos.2 hn'
  let δ (i : Fin n) := ∑ j, (A n i j-F n i j)*x n j
  let e (i : Fin n) := ∑ j, F n i j*(x n j-y n j)
  have hδ (i : Fin n) : |δ i| ≤ (W n * B n) / Real.sqrt n := by
    apply (Finset.abs_sum_le_sum_abs _ _).trans
    calc
      _ ≤ ∑ _ : Fin n, W n / ((n : ℝ)*Real.sqrt n) * B n := by
        refine Finset.sum_le_sum fun j _ => ?_
        rw [abs_mul]
        apply mul_le_mul _ (hb.left j) (abs_nonneg _)
          (div_nonneg (zero_le_one.trans (W.one_le n)) (mul_nonneg hn'.le hroot.le))
        exact (le_div_iff₀ (mul_pos hn' hroot)).2 ((mul_comm _ _).trans_le (hw i j))
      _ = _ := by
        simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul]
        field_simp [hn'.ne',hroot.ne'] <;> ring
  have hδ₂ := ProgramsAS.l2_le_of_abs_le hδ
  have he := ProgramsAS.l2_mulVec_le (by norm_num : (0 : ℝ) ≤ 8) hF (x n-y n)
  have hsplit : ((fun i => ∑ j, A n i j*x n j) - (fun i => ∑ j, F n i j*y n j)) = e+δ := by
    funext i
    simp only [e,δ,Pi.sub_apply,Pi.add_apply,← Finset.sum_sub_distrib,← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun _ _ => by ring
  change ProgramsAS.l2 _ ≤ (max 1 (8 : ℝ)+W n)*B n
  rw [hsplit,max_eq_right (by norm_num : (1 : ℝ) ≤ 8)]
  have hs : Real.sqrt n * (W n*B n / Real.sqrt n) = W n*B n := by field_simp
  have h1 : ProgramsAS.l2 e ≤ 8 * B n := he.trans (mul_le_mul_of_nonneg_left hb.gap (by norm_num))
  linarith only [ProgramsAS.l2_add_le e δ,hδ₂.trans_eq hs,h1]

/-- The forward feature and the scaled preactivation derivative are stable under NT-sized tensor increments. -/
private theorem nt_pass_errors (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (z : (n : ℕ) → Draw H d n) (K : WidthBound)
    (href : ∀ n i, ‖fieldRows (T := 0) φ ξ 1 (z n) i‖ ≤ K n)
    (hop : ∀ᶠ n in atTop, ∀ k : Fin H, Programs.Stab.OpNormLe
      (fun i j => (z n).2 (k,i,j) / Real.sqrt n) 8)
    (W : (n : ℕ) → Weights H d n) (a : Fin B) :
    let F := fun n => initial (AbcdParam.ntp (H+1)) (z n)
    WeightsNear W F → ∀ k ≤ H,
      RowClose (fun n i => φ (preact φ ξ (W n) k a i)) (fun n i => φ (preact φ ξ (F n) k a i)) ∧
      RowClose (fun n i => Real.sqrt n * sensitivity φ ξ (W n) k a i)
        (fun n i => Real.sqrt n * sensitivity φ ξ (F n) k a i) := by
  intro F hnear
  obtain ⟨L,hL⟩ := hnear
  have fref (k : Fin (H+1)) (n : ℕ) (i : Fin n) : |preact φ ξ (F n) k.val a i| ≤ K n := by
    simpa only [fieldRows,fieldSlot,Equiv.symm_apply_apply,Sum.elim_inl,one_pow,one_mul,Real.norm_eq_abs,F]
      using (norm_le_pi_norm (fieldRows (T := 0) φ ξ 1 (z n) i) (fieldSlot (.inl k) (0,a))).trans (href n i)
  have uref (r : Fin (H+1)) (n : ℕ) (i : Fin n) : |Real.sqrt n * upstream φ ξ (F n) r.val a i| ≤ K n := by
    simpa only [fieldRows,fieldSlot,Equiv.symm_apply_apply,Sum.elim_inr,one_pow,one_mul,Real.norm_eq_abs,F]
      using (norm_le_pi_norm (fieldRows (T := 0) φ ξ 1 (z n) i) (fieldSlot (.inr r) (0,a))).trans (href n i)
  have fm (n : ℕ) (k : Fin H) (i j : Fin n) : F n (.middle k i j) = (z n).2 (k,i,j) / Real.sqrt n := by
    have he : -((AbcdParam.ntp (H+1)).a k.succ.castSucc + (AbcdParam.ntp (H+1)).b k.succ.castSucc) =
        -(1/2 : ℝ) := by norm_num [AbcdParam.ntp,AbcdParam.uniform,Fin.castSucc_ne_last]
    simp only [F,initial,Edge.layer,Edge.noise,he,Real.rpow_neg (Nat.cast_nonneg n),← Real.sqrt_eq_rpow,
      div_eq_mul_inv,mul_comm]
    rw [Real.sqrt_eq_rpow,one_div,one_mul]
  have closePre : ∀ k ≤ H, RowClose (fun n => preact φ ξ (W n) k a) (fun n => preact φ ξ (F n) k a) := by
    intro k
    induction k with
    | zero =>
      intro _
      let C := WidthBound.const (∑ j, |ξ a j|)
      apply rowClose_of_gap K (L.mul C) (Eventually.of_forall (fref 0))
      filter_upwards [hL,eventually_gt_atTop (0 : ℕ)] with n hn hn'
      have hroot := Real.sqrt_pos.2 (Nat.cast_pos.mpr hn' : 0 < (n : ℝ))
      have he (i : Fin n) : |preact φ ξ (W n) 0 a i-preact φ ξ (F n) 0 a i| ≤
          L n / Real.sqrt n * ∑ j, |ξ a j| := by
        simp only [preact,Ops.linear_apply,mul_one,← Finset.sum_sub_distrib,Finset.mul_sum]
        apply (Finset.abs_sum_le_sum_abs _ _).trans
        refine Finset.sum_le_sum fun j _ => ?_
        rw [← sub_mul,abs_mul]
        apply mul_le_mul_of_nonneg_right _ (abs_nonneg _)
        apply (le_div_iff₀ hroot).2
        simpa only [Edge.layer,nt_input_units,mul_comm] using hn (.input i j)
      refine (ProgramsAS.l2_le_of_abs_le he).trans ?_
      calc
        _ = L n * ∑ j, |ξ a j| := by field_simp [hroot.ne']
        _ ≤ _ := mul_le_mul_of_nonneg_left (le_max_right _ _) (zero_le_one.trans (L.one_le n))
    | succ k ih =>
      intro hk
      let j : Fin H := ⟨k,hk⟩
      have hx := rowClose_map (fun v : Rows 1 => φ (v 0)) (activation_pl hs)
        (x := fun _ n => preact φ ξ (W n) k a) (y := fun _ n => preact φ ξ (F n) k a)
        (fun _ => ih (by omega))
      have step (n : ℕ) (P : Weights H d n) (i : Fin n) :
          preact φ ξ P (k+1) a i = ∑ b, P (.middle j i b)*φ (preact φ ξ P k a b) := by
        simp only [preact,dif_pos (show k < H from hk),Ops.linear_apply,mul_one,j]
      have h := rowClose_square (fun n i b => W n (.middle j i b)) (fun n i b => F n (.middle j i b))
        hx L K (by
          filter_upwards [hL,eventually_gt_atTop (0 : ℕ)] with n hn hn' i b
          simpa only [Edge.layer,nt_middle_units hn'] using hn (.middle j i b))
        (by simpa only [fm] using hop.mono (fun _ hn => hn j))
        (Eventually.of_forall (fun n i => (step n (F n) i) ▸ fref ⟨k+1,by omega⟩ n i))
      have hWstep : (fun n => preact φ ξ (W n) (k+1) a) =
          fun n i => ∑ b, W n (.middle j i b)*φ (preact φ ξ (W n) k a b) := funext fun n => funext (step n (W n))
      have hFstep : (fun n => preact φ ξ (F n) (k+1) a) =
          fun n i => ∑ b, F n (.middle j i b)*φ (preact φ ξ (F n) k a b) := funext fun n => funext (step n (F n))
      rwa [hWstep,hFstep]
  let V (P : (n : ℕ) → Weights H d n) (r : ℕ) (n : ℕ) (i : Fin n) := Real.sqrt n * upstream φ ξ (P n) r a i
  have gateClose (P P₀ Q Q₀ : (n : ℕ) → Rows n) (hP : RowClose P P₀) (hQ : RowClose Q Q₀) :
      RowClose (fun n i => P n i * deriv φ (Q n i)) (fun n i => P₀ n i * deriv φ (Q₀ n i)) := by
    let f := fun v : Rows 2 => v 0 * deriv φ (v 1)
    have hg : Blocks.PLx f := (Blocks.PLx.coord 0).mul (Blocks.PLx.comp_pl hs.derivative
      (s := fun _ (v : Rows 2) => v 1) fun _ => Blocks.PLx.coord 1)
    apply rowClose_map f hg (x := ![P,Q]) (y := ![P₀,Q₀])
    intro b
    fin_cases b
    · exact hP
    · exact hQ
  have closeUp : ∀ r ≤ H, RowClose (V W r) (V F r) := by
    intro r
    induction r with
    | zero =>
      intro _
      apply rowClose_of_gap K L (Eventually.of_forall (uref 0))
      filter_upwards [hL,eventually_gt_atTop (0 : ℕ)] with n hn hn'
      have hp := Real.sqrt_pos.2 (Nat.cast_pos.mpr hn' : 0 < (n : ℝ))
      have he (i : Fin n) : |(V W 0 n-V F 0 n) i| ≤ L n / Real.sqrt n := by
        apply (le_div_iff₀ hp).2
        change |Real.sqrt n*W n (.output i)-Real.sqrt n*F n (.output i)| * Real.sqrt n ≤ _
        rw [← mul_sub,abs_mul,abs_of_nonneg hp.le,mul_right_comm,Real.mul_self_sqrt (Nat.cast_nonneg n)]
        simpa only [Edge.layer,nt_output_units] using hn (.output i)
      refine (ProgramsAS.l2_le_of_abs_le he).trans_eq ?_
      field_simp [hp.ne']
    | succ r ih =>
      intro hr
      let k : Fin H := ⟨H-1-r,by omega⟩
      let x (P : (n : ℕ) → Weights H d n) (n : ℕ) (i : Fin n) :=
        V P r n i * deriv φ (preact φ ξ (P n) (H-r) a i)
      have hx : RowClose (x W) (x F) := gateClose _ _ _ _ (ih (by omega)) (closePre (H-r) (Nat.sub_le _ _))
      have step (P : (n : ℕ) → Weights H d n) (n : ℕ) (i : Fin n) :
          V P (r+1) n i = ∑ b, P n (.middle k b i) * x P n b := by
        simp only [V,upstream,dif_pos (show r < H from hr),Ops.linearT_apply,mul_one,Finset.mul_sum,k,x]
        exact Finset.sum_congr rfl fun _ _ => by ring
      have h := rowClose_square (fun n i b => W n (.middle k b i)) (fun n i b => F n (.middle k b i))
        hx L K (by
          filter_upwards [hL,eventually_gt_atTop (0 : ℕ)] with n hn hn' i b
          simpa only [Edge.layer,nt_middle_units hn'] using hn (.middle k b i))
        (hop.mono fun n hn => by simpa only [fm] using Programs.Stab.opNormLe_transpose (hn k))
        (Eventually.of_forall (fun n i => (step F n i) ▸ uref ⟨r+1,by omega⟩ n i))
      have hWstep : V W (r+1) = fun n i => ∑ b, W n (.middle k b i) * x W n b := funext fun n => funext (step W n)
      have hFstep : V F (r+1) = fun n i => ∑ b, F n (.middle k b i) * x F n b := funext fun n => funext (step F n)
      rwa [hWstep,hFstep]
  intro k hk
  constructor
  · exact rowClose_map (fun v : Rows 1 => φ (v 0)) (activation_pl hs) (x := fun _ n => preact φ ξ (W n) k a)
      (y := fun _ n => preact φ ξ (F n) k a) (fun _ => closePre k hk)
  · simpa only [sensitivity,V,mul_assoc] using gateClose _ _ _ _ (closeUp (H-k) (Nat.sub_le _ _)) (closePre k hk)

private def jacField {n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (W : Weights H d n)
    (a : Fin B) (e : Edge H d n) := (n : ℝ)^((AbcdParam.ntp (H+1)).d e.layer -
      (AbcdParam.ntp (H+1)).a e.layer) * jacobian φ ξ W a e

private structure EdgeError {n : ℕ} (x y : Weights H d n) (K : ℝ) : Prop where
  left : ∀ e, |x e| ≤ K
  right : ∀ e, |y e| ≤ K
  mean : ∀ l, layerSum (fun e => |x e-y e|) l / (n : ℝ)^(2*countExponent l) ≤ K / Real.sqrt n

private def EdgeClose (x y : (n : ℕ) → Weights H d n) : Prop :=
  ∃ K : WidthBound, ∀ᶠ n in atTop, EdgeError (x n) (y n) (K n)

/-- Summing the row errors costs only a square root of the width. -/
private theorem RowError.sum_gap {n : ℕ} {x y : Rows n} {K : ℝ} (h : RowError x y K) :
    (∑ i, |x i-y i|) ≤ Real.sqrt n*K := by
  have hc := Real.sum_mul_le_sqrt_mul_sqrt Finset.univ (fun _ : Fin n => (1 : ℝ)) (fun i => |x i-y i|)
  simp only [one_mul,one_pow,Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul,mul_one,sq_abs] at hc
  exact hc.trans (mul_le_mul_of_nonneg_left h.gap (Real.sqrt_nonneg _))

/-- Products at a square layer retain both row sums, including entries on the diagonal. -/
private theorem nt_jacobian_errors (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (a : Fin B)
    (W F : (n : ℕ) → Weights H d n)
    (h : ∀ k ≤ H,
      RowClose (fun n i => φ (preact φ ξ (W n) k a i)) (fun n i => φ (preact φ ξ (F n) k a i)) ∧
      RowClose (fun n i => Real.sqrt n*sensitivity φ ξ (W n) k a i)
        (fun n i => Real.sqrt n*sensitivity φ ξ (F n) k a i)) :
    EdgeClose (fun n => jacField φ ξ (W n) a) (fun n => jacField φ ξ (F n) a) := by
  classical
  let X (P : (n : ℕ) → Weights H d n) (k : Fin (H+1)) (n : ℕ) (i : Fin n) := φ (preact φ ξ (P n) k.val a i)
  let U (P : (n : ℕ) → Weights H d n) (k : Fin (H+1)) (n : ℕ) (i : Fin n) :=
    Real.sqrt n*sensitivity φ ξ (P n) k.val a i
  have hh (k : Fin (H+1)) := h k.val (Nat.le_of_lt_succ k.isLt)
  choose V hV using fun k => (hh k).1
  choose D hD using fun k => (hh k).2
  let M := (WidthBound.total V).add (WidthBound.total D)
  have hM : ∀ᶠ n in atTop, ∀ k, RowError (X W k n) (X F k n) (M n) ∧
      RowError (U W k n) (U F k n) (M n) := by
    filter_upwards [Filter.eventually_all.2 hV,Filter.eventually_all.2 hD] with n hx hu k
    have lift {x y : Rows n} {c : ℝ} (h : RowError x y c) (hc : c ≤ M n) : RowError x y (M n) :=
      ⟨fun i => (h.left i).trans hc,fun i => (h.right i).trans hc,h.gap.trans hc⟩
    exact ⟨lift (hx k) ((WidthBound.le_total V k n).trans (le_add_of_nonneg_right
      (zero_le_one.trans ((WidthBound.total D).one_le n)))),lift (hu k) ((WidthBound.le_total D k n).trans
        (le_add_of_nonneg_left (zero_le_one.trans ((WidthBound.total V).one_le n))))⟩
  let S := ∑ j, |ξ a j|
  let K := (WidthBound.const (2+S)).mul (M.pow 2)
  refine ⟨K,?_⟩
  filter_upwards [hM,eventually_gt_atTop (0 : ℕ)] with n he hn
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hr := Real.sqrt_pos.2 hn'
  have hs : 0 ≤ S := Finset.sum_nonneg fun _ _ => abs_nonneg _
  have hm := M.one_le n
  have hk : (2+S)*(M n)^2 ≤ K n :=
    mul_le_mul_of_nonneg_right (le_max_right _ _) (sq_nonneg _)
  have hm₂ : M n ≤ (M n)^2 := le_self_pow₀ hm (by omega)
  have h0 : (0 : Layer H) ≠ Fin.last (H+1) := by
    intro eq
    have := congrArg Fin.val eq
    simp at this
  have hidden (l : Layer H) (hl : l ≠ Fin.last (H+1)) :
      (n : ℝ)^((AbcdParam.ntp (H+1)).d l-(AbcdParam.ntp (H+1)).a l) = Real.sqrt n := by
    rw [Real.sqrt_eq_rpow]
    congr 1
    simp only [AbcdParam.ntp,AbcdParam.uniform,if_neg hl]
    ring
  have ji (P : (n : ℕ) → Weights H d n) (i j) :
      jacField φ ξ (P n) a (.input i j) = U P 0 n i * ξ a j := by
    simp only [jacField,Edge.layer,hidden _ h0,jacobian,U,Fin.val_zero,mul_assoc]
  have jm (P : (n : ℕ) → Weights H d n) (k : Fin H) (i j) :
      jacField φ ξ (P n) a (.middle k i j) = U P k.succ n i * X P k.castSucc n j := by
    simp only [jacField,Edge.layer,hidden _ (Fin.castSucc_ne_last _),jacobian,U,X,
      Fin.val_succ,Fin.val_castSucc,mul_assoc]
  have jo (P : (n : ℕ) → Weights H d n) (i) :
      jacField φ ξ (P n) a (.output i) = X P (Fin.last H) n i := by
    simp [jacField,Edge.layer,AbcdParam.ntp,AbcdParam.uniform,jacobian,X]
  have supJ (P : (n : ℕ) → Weights H d n)
      (hp : ∀ k i, |U P k n i| ≤ M n) (hx : ∀ k i, |X P k n i| ≤ M n) (e : Edge H d n) :
      |jacField φ ξ (P n) a e| ≤ K n := by
    apply le_trans _ hk
    cases e with
    | input i j =>
      rw [ji,abs_mul]
      have hξ : |ξ a j| ≤ S := Finset.single_le_sum (fun b _ => abs_nonneg (ξ a b)) (Finset.mem_univ j)
      nlinarith only [mul_le_mul (hp 0 i) hξ (abs_nonneg _) (zero_le_one.trans hm),
        mul_le_mul_of_nonneg_right hm₂ hs,sq_nonneg (M n)]
    | middle k i j =>
      rw [jm,abs_mul]
      nlinarith only [mul_le_mul (hp k.succ i) (hx k.castSucc j) (abs_nonneg _) (zero_le_one.trans hm),
        mul_nonneg hs (sq_nonneg (M n)),sq_nonneg (M n)]
    | output i =>
      rw [jo]
      nlinarith only [hx (Fin.last H) i,hm₂,sq_nonneg (M n),mul_nonneg hs (sq_nonneg (M n))]
  refine ⟨supJ W (fun k => (he k).2.left) (fun k => (he k).1.left),
    supJ F (fun k => (he k).2.right) (fun k => (he k).1.right),?_⟩
  intro l
  have divide {x c : ℝ} (hc : c ≤ K n) (hx : x ≤ Real.sqrt n*c) : x / n ≤ K n / Real.sqrt n := by
    rw [div_le_div_iff₀ hn' hr]
    calc
      _ ≤ (Real.sqrt n*c)*Real.sqrt n := mul_le_mul_of_nonneg_right hx hr.le
      _ = c*n := by rw [mul_right_comm,Real.mul_self_sqrt hn'.le,mul_comm]
      _ ≤ _ := mul_le_mul_of_nonneg_right hc hn'.le
  by_cases hi : l.val = 0
  · have hden : 2*countExponent l = 1 := by norm_num [countExponent,hi]
    simp only [layerSum,dif_pos hi,hden,Real.rpow_one,ji,← sub_mul,abs_mul,← Finset.mul_sum,← Finset.sum_mul]
    apply divide (c := M n*S) (le_trans (by nlinarith only [mul_le_mul_of_nonneg_right hm₂ hs,sq_nonneg (M n)]) hk)
    simpa only [mul_assoc,S] using mul_le_mul_of_nonneg_right ((he 0).2.sum_gap) hs
  · by_cases hl : l.val ≤ H
    · let k : Fin H := ⟨l.val-1,by omega⟩
      have ho : l ≠ Fin.last (H+1) := fun eq => by
        subst l
        simp at hl
      have hden : 2*countExponent l = 2 := by norm_num [countExponent,hi,ho]
      have er (i j : Fin n) : |U W k.succ n i*X W k.castSucc n j-U F k.succ n i*X F k.castSucc n j| ≤
          M n * (|U W k.succ n i-U F k.succ n i|+|X W k.castSucc n j-X F k.castSucc n j|) := by
        rw [show U W k.succ n i*X W k.castSucc n j-U F k.succ n i*X F k.castSucc n j =
          (U W k.succ n i-U F k.succ n i)*X W k.castSucc n j +
          U F k.succ n i*(X W k.castSucc n j-X F k.castSucc n j) by ring]
        refine (abs_add_le _ _).trans ?_
        simp only [abs_mul,mul_add]
        apply add_le_add
        · rw [mul_comm]
          exact mul_le_mul_of_nonneg_right ((he k.castSucc).1.left j) (abs_nonneg _)
        · exact mul_le_mul_of_nonneg_right ((he k.succ).2.right i) (abs_nonneg _)
      let E := ∑ i, ∑ j, |U W k.succ n i*X W k.castSucc n j-U F k.succ n i*X F k.castSucc n j|
      have hE : E ≤ (n : ℝ)*(Real.sqrt n*(2*(M n)^2)) := by
        calc
          _ ≤ ∑ i, ∑ j, M n*(|U W k.succ n i-U F k.succ n i|+|X W k.castSucc n j-X F k.castSucc n j|) :=
            Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => er i j
          _ = (n : ℝ)*M n*((∑ i, |U W k.succ n i-U F k.succ n i|)+∑ j, |X W k.castSucc n j-X F k.castSucc n j|) := by
            simp only [← Finset.mul_sum,Finset.sum_add_distrib,Finset.sum_const,Finset.card_univ,
              Fintype.card_fin,nsmul_eq_mul]
            ring
          _ ≤ n*M n*(Real.sqrt n*M n+Real.sqrt n*M n) := mul_le_mul_of_nonneg_left
            (add_le_add (he k.succ).2.sum_gap (he k.castSucc).1.sum_gap) (mul_nonneg hn'.le (zero_le_one.trans hm))
          _ = _ := by ring
      simp only [layerSum,dif_neg hi,dif_pos hl,hden,Real.rpow_two,jm]
      change E/(n : ℝ)^2 ≤ _
      rw [pow_two,← div_div]
      apply divide (c := 2*M n^2) (le_trans (by nlinarith only [mul_nonneg hs (sq_nonneg (M n))]) hk)
      exact (div_le_iff₀ hn').2 (by simpa only [mul_comm (n : ℝ) _] using hE)
    · have ho : l = Fin.last (H+1) := by
        apply Fin.ext
        change l.val = H+1
        omega
      have hden : 2*countExponent l = 1 := by norm_num [countExponent,ho]
      simp only [layerSum,dif_neg hi,dif_neg hl,hden,Real.rpow_one,jo]
      exact divide ((by nlinarith only [hm₂,sq_nonneg (M n),mul_nonneg hs (sq_nonneg (M n))] :
        M n ≤ (2+S)*M n^2).trans hk) (he (Fin.last H)).1.sum_gap

/-- Dominate the normalized layer average by a finite family of entrywise error bounds. -/
private theorem edgeAverage_bound {n : ℕ} {ι : Type} [Fintype ι] (l : Layer H) {f : Weights H d n}
    (v : ι → Weights H d n) (c : ℝ) (h : ∀ e, f e ≤ c * ∑ i, v i e) :
    edgeAverage l f ≤ c * ∑ i, edgeAverage l (v i) := by
  calc
    _ ≤ edgeAverage l (c • ∑ i, v i) := edgeAverage_mono l fun e => by
      simpa only [Pi.smul_apply,smul_eq_mul,Finset.sum_apply] using h e
    _ = _ := by rw [map_smul,map_sum,smul_eq_mul]

/-- Finite contractions retain the error bound for any bounded, draw-dependent coefficients. -/
private theorem edgeClose_sum {ι : Type} [Fintype ι] (c : ℕ → ι → ℝ) (M : ℝ)
    (hc : ∀ᶠ n in atTop, ∀ b, |c n b| ≤ M)
    {x y : ι → (n : ℕ) → Weights H d n} (h : ∀ b, EdgeClose (x b) (y b)) :
    EdgeClose (fun n e => ∑ b, c n b*x b n e) (fun n e => ∑ b, c n b*y b n e) := by
  choose K hK using h
  let V := WidthBound.total K
  let D := (WidthBound.const |M|).mul V
  refine ⟨D,?_⟩
  filter_upwards [hc,Filter.eventually_all.2 hK] with n hb hn
  have hsum : (∑ i, K i n) ≤ V n := le_add_of_nonneg_left zero_le_one
  have hDom : |M| * V n ≤ D n := mul_le_mul_of_nonneg_right (le_max_right _ _) (zero_le_one.trans (V.one_le n))
  have sup' (u : ι → Weights H d n) (hs : ∀ i e, |u i e| ≤ K i n) (e : Edge H d n) :
      |∑ i, c n i*u i e| ≤ D n := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc
      _ ≤ ∑ i, |M| * K i n := Finset.sum_le_sum fun i _ => by
        rw [abs_mul]
        exact mul_le_mul ((hb i).trans (le_abs_self M)) (hs i e) (abs_nonneg _) (abs_nonneg _)
      _ ≤ D n := by
        rw [← Finset.mul_sum]
        exact (mul_le_mul_of_nonneg_left hsum (abs_nonneg _)).trans hDom
  refine ⟨sup' _ (fun i => (hn i).left),sup' _ (fun i => (hn i).right),?_⟩
  intro l
  let v (i : ι) (e : Edge H d n) := |x i n e-y i n e|
  have he (e : Edge H d n) : |(∑ i, c n i*x i n e)-∑ i, c n i*y i n e| ≤ |M| * ∑ i, v i e := by
    rw [← Finset.sum_sub_distrib,Finset.mul_sum]
    apply (Finset.abs_sum_le_sum_abs _ _).trans
    refine Finset.sum_le_sum fun i _ => ?_
    rw [← mul_sub,abs_mul]
    exact mul_le_mul_of_nonneg_right ((hb i).trans (le_abs_self M)) (abs_nonneg _)
  refine (edgeAverage_bound l v |M| he).trans ?_
  calc
    _ ≤ |M| * ∑ i, K i n / Real.sqrt n := mul_le_mul_of_nonneg_left
      (Finset.sum_le_sum fun i _ => (hn i).mean l) (abs_nonneg _)
    _ ≤ D n / Real.sqrt n := by
      rw [← Finset.sum_div,← mul_div_assoc]
      exact div_le_div_of_nonneg_right ((mul_le_mul_of_nonneg_left hsum (abs_nonneg _)).trans hDom)
        (Real.sqrt_nonneg _)

/-- Earlier entries of the physical history agree with execution stopped at the corresponding step. -/
private theorem nt_history_at {n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (z : Draw H d n) (t : ℕ) (u : Fin (t+1)) : history (AbcdParam.ntp (H+1)) φ ξ R 0 (plain H d) z t u =
      trained (AbcdParam.ntp (H+1)) φ ξ R 0 (plain H d) u.val z := by
  induction t with
  | zero =>
    have hu : u = 0 := Fin.eq_zero u
    subst u
    rfl
  | succ t ih =>
    refine Fin.lastCases ?_ (fun b => ?_) u
    · rfl
    · simpa only [history,Fin.snoc_castSucc,Fin.val_castSucc] using ih b

/-- A partial layer segment stays inside the two endpoint displacement envelopes. -/
private theorem near_segment {P Q F : (n : ℕ) → Weights H d n} (hp : WeightsNear P F) (hq : WeightsNear Q F)
    (l : Layer H) (τ : ℕ → ℝ) (hτ : ∀ n, τ n ∈ Set.Ioo 0 1) :
    WeightsNear (fun n => segmentWeights (P n) (Q n) l (τ n)) F := by
  obtain ⟨A,hA⟩ := hp
  obtain ⟨B,hB⟩ := hq
  refine ⟨A.add B,?_⟩
  filter_upwards [hA,hB] with n ha hb e
  have hU : 0 ≤ weightUnit n e.layer := Real.rpow_nonneg (Nat.cast_nonneg n) _
  by_cases hi : e.layer.val < l.val
  · simp only [segmentWeights,updatePrefix,if_pos hi,if_pos (show e.layer.val < l.val+1 by omega),
      sub_self,mul_zero,add_zero]
    exact (hb e).trans (le_add_of_nonneg_left (zero_le_one.trans (A.one_le n)))
  by_cases hj : e.layer.val < l.val+1
  · simp only [segmentWeights,updatePrefix,if_neg hi,if_pos hj]
    have he : P n e + τ n*(Q n e-P n e)-F n e =
        (1-τ n)*(P n e-F n e)+τ n*(Q n e-F n e) := by ring
    rw [he]
    have ht := (hτ n).1.le
    have ht' := (hτ n).2.le
    refine (mul_le_mul_of_nonneg_left (abs_add_le _ _) hU).trans ?_
    simp only [abs_mul,abs_of_nonneg ht,abs_of_nonneg (sub_nonneg.mpr ht'),mul_add]
    change _ ≤ A n+B n
    apply add_le_add
    · refine le_trans ?_ (ha e)
      rw [← mul_assoc]
      exact mul_le_mul_of_nonneg_right (mul_le_of_le_one_right hU (by linarith)) (abs_nonneg _)
    · refine le_trans ?_ (hb e)
      rw [← mul_assoc]
      exact mul_le_mul_of_nonneg_right (mul_le_of_le_one_right hU ht') (abs_nonneg _)
  · simp only [segmentWeights,updatePrefix,if_neg hi,if_neg hj,sub_self,mul_zero,add_zero]
    exact (ha e).trans (le_add_of_nonneg_right (zero_le_one.trans (B.one_le n)))

/-- Packing a finite number of coordinates preserves the vanishing layer average at every positive power. -/
private theorem edgeClose_norm_power {k : ℕ} (x y : (n : ℕ) → Edge H d n → Rows k)
    (h : ∀ b, EdgeClose (fun n e => x n e b) (fun n e => y n e b)) (l : Layer H) (p : ℕ) :
    Tendsto (fun n => edgeAverage l (fun e => ‖x n e-y n e‖^(p+1))) atTop (𝓝 0) := by
  choose K hK using h
  let A := WidthBound.total K
  let D := A.add A
  apply squeeze_zero' _ _ (((D.pow p).mul A).div_sqrt)
  · apply Eventually.of_forall
    intro n
    exact (edgeAverage l).map_zero.ge.trans (edgeAverage_mono l fun _ => pow_nonneg (norm_nonneg _) _)
  · filter_upwards [Filter.eventually_all.2 hK] with n hn
    let g (e : Edge H d n) := ‖x n e-y n e‖
    let v (b : Fin k) (e : Edge H d n) := |x n e b-y n e b|
    have hd (e : Edge H d n) : g e ≤ D n := by
      apply (pi_norm_le_iff_of_nonneg (zero_le_one.trans (D.one_le n))).2
      intro b
      simp only [Pi.sub_apply,Real.norm_eq_abs]
      refine (abs_sub _ _).trans ?_
      exact add_le_add (((hn b).left e).trans (WidthBound.le_total K b n))
        (((hn b).right e).trans (WidthBound.le_total K b n))
    have hv (e : Edge H d n) : g e ≤ ∑ b, v b e := by
      apply (pi_norm_le_iff_of_nonneg (Finset.sum_nonneg fun _ _ => abs_nonneg _)).2
      intro b
      simpa only [Pi.sub_apply,Real.norm_eq_abs,v] using
        Finset.single_le_sum (f := fun j => v j e) (fun _ _ => abs_nonneg _) (Finset.mem_univ b)
    have he (e : Edge H d n) : g e^(p+1) ≤ (D n)^p * ∑ b, v b e := by
      rw [pow_succ]
      exact mul_le_mul (pow_le_pow_left₀ (norm_nonneg _) (hd e) p) (hv e) (norm_nonneg _)
        (pow_nonneg (zero_le_one.trans (D.one_le n)) p)
    refine (edgeAverage_bound l v ((D n)^p) he).trans ?_
    calc
      _ ≤ D n^p * ∑ b, K b n / Real.sqrt n := mul_le_mul_of_nonneg_left
        (Finset.sum_le_sum fun b _ => (hn b).mean l) (pow_nonneg (zero_le_one.trans (D.one_le n)) p)
      _ ≤ _ := by
        rw [← Finset.sum_div,← mul_div_assoc]
        exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left (le_add_of_nonneg_left zero_le_one)
          (pow_nonneg (zero_le_one.trans (D.one_le n)) p)) (Real.sqrt_nonneg _)

set_option maxHeartbeats 1600000 in
/-- Bounded signals preserve all empirical moments and freeze the Jacobian samples in mean square. -/
private theorem segment_sample_moments (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) {S : Type*} [MeasurableSpace S] {μ : Measure S}
    (Z : (n : ℕ) → S → Draw H d n) (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (s : ℕ) (a : Fin B) (l : Layer H) (p : ℕ) :
    ∀ᵐ ω ∂μ,
      let χ := fun n (u : Fin (s+1)) => R.error u.val (output φ ξ R u.val (Z n ω))
      (∃ M : ℝ, ∀ᶠ n in atTop, ‖χ n‖ ≤ M) → ∀ τ : ℕ → ℝ, (∀ n, τ n ∈ Set.Ioo 0 1) →
      let X := fun n => slopeSamples φ ξ R s a l (Z n ω) (τ n)
      let Y := fun n => baseSamples φ ξ s a (χ n) (Z n ω)
      (∃ K : ℝ, ∀ᶠ n in atTop, layerSum (fun e => (1 + ‖X n e‖ + ‖Y n e‖)^p) l /
        (n : ℝ) ^ (2 * countExponent l) ≤ K) ∧
      Tendsto (fun n => layerSum (fun e => ‖X n e - Y n e‖^2) l /
        (n : ℝ) ^ (2 * countExponent l)) atTop (𝓝 0) := by
  classical
  let D (n : ℕ) := (n : ℝ) ^ (2 * countExponent l)
  let signal (ω : S) (n : ℕ) (u : Fin (s+1)) := R.error u.val (output φ ξ R u.val (Z n ω))
  let err (ω : S) (τ : ℕ → ℝ) (q n : ℕ) := layerSum (fun e =>
    ‖slopeSamples φ ξ R s a l (Z n ω) (τ n) e -
      baseSamples φ ξ s a (signal ω n) (Z n ω) e‖^q) l / D n
  suffices herr : ∀ᵐ ω ∂μ, (∃ M : ℝ, ∀ᶠ n in atTop, ‖signal ω n‖ ≤ M) →
      ∀ τ : ℕ → ℝ, (∀ n, τ n ∈ Set.Ioo 0 1) →
        (∃ Ke : ℝ, ∀ᶠ n in atTop, err ω τ p n ≤ Ke) ∧ Tendsto (err ω τ 2) atTop (𝓝 0) by
    filter_upwards [baseSamples_moment_ae φ ξ R hs Z hZ s a l p, herr] with ω hbase herror
    dsimp only
    rintro ⟨M,hM⟩ τ hτ
    let χ := signal ω
    let X (n : ℕ) := slopeSamples φ ξ R s a l (Z n ω) (τ n)
    let Y (n : ℕ) := baseSamples φ ξ s a (χ n) (Z n ω)
    obtain ⟨Ky,hKy⟩ := hbase M
    obtain ⟨⟨Ke,hKe⟩,h₂⟩ := herror ⟨M,hM⟩ τ hτ
    refine ⟨⟨3^p * (Ky + Ke), ?_⟩, h₂⟩
    filter_upwards [hKy, hM, hKe] with n hy hm he
    let v (e : Edge H d n) := (1 + ‖Y n e‖)^p
    let w (e : Edge H d n) := ‖X n e - Y n e‖^p
    have hpoint (e : Edge H d n) : (1 + ‖X n e‖ + ‖Y n e‖)^p ≤ 3^p * (v e + w e) := by
      have hx : ‖X n e‖ ≤ ‖X n e - Y n e‖ + ‖Y n e‖ := by
        simpa only [sub_add_cancel] using norm_add_le (X n e - Y n e) (Y n e)
      rcases le_total ‖X n e - Y n e‖ (1 + ‖Y n e‖) with h | h
      · calc
          _ ≤ (3 * (1 + ‖Y n e‖))^p := pow_le_pow_left₀ (by positivity) (by linarith only [hx,h]) _
          _ = 3^p * v e := mul_pow _ _ _
          _ ≤ _ := mul_le_mul_of_nonneg_left (le_add_of_nonneg_right (pow_nonneg (norm_nonneg _) _))
            (by positivity)
      · calc
          _ ≤ (3 * ‖X n e - Y n e‖)^p := pow_le_pow_left₀ (by positivity) (by linarith only [hx,h]) _
          _ = 3^p * w e := mul_pow _ _ _
          _ ≤ _ := mul_le_mul_of_nonneg_left
            (le_add_of_nonneg_left (pow_nonneg (by positivity : 0 ≤ 1 + ‖Y n e‖) _)) (by positivity)
    calc
      _ ≤ edgeAverage l ((3^p : ℝ) • (v+w)) := edgeAverage_mono l hpoint
      _ = 3^p * (edgeAverage l v + edgeAverage l w) := by rw [map_smul,map_add,smul_eq_mul]
      _ ≤ _ := mul_le_mul_of_nonneg_left (add_le_add (hy (χ n) hm) he) (by positivity)
  filter_upwards [frozen_width_bounds φ ξ R hs Z hZ, baseSamples_moment_ae φ ξ R hs Z hZ s a l 0]
    with ω hwidth hcount
  obtain ⟨K,hK,hop⟩ := hwidth
  rintro ⟨M,hM⟩ τ hτ
  let P := AbcdParam.ntp (H+1)
  let z := fun n => Z n ω
  let F := fun n => initial P (z n)
  let W := fun t n => trained P φ ξ R 0 (plain H d) t (z n)
  let χ := fun t n => R.error t (output φ ξ R t (z n))
  have jacClose (A : (n : ℕ) → Weights H d n) (hA : WeightsNear A F) (b : Fin B) :
      EdgeClose (fun n => jacField φ ξ (A n) b) (fun n => jacField φ ξ (F n) b) :=
    nt_jacobian_errors φ ξ b A F (nt_pass_errors φ ξ R hs z K hK hop A b hA)
  have sourceClose (t : ℕ) (ht : t ≤ s) (hA : WeightsNear (W t) F) :
      EdgeClose (fun n e => optimizerInput P φ ξ R t (W t n) e)
        (fun n e => ∑ b, χ t n b * jacField φ ξ (F n) b e) := by
    have hb : ∀ᶠ n in atTop, ∀ b, |χ t n b| ≤ M := by
      filter_upwards [hM] with n hn b
      let u : Fin (s+1) := ⟨t,by omega⟩
      simpa only [χ,signal,z,Real.norm_eq_abs] using (norm_le_pi_norm (signal ω n u) b).trans
        ((norm_le_pi_norm (signal ω n) u).trans hn)
    have he (n : ℕ) (e : Edge H d n) : optimizerInput P φ ξ R t (W t n) e =
        ∑ b, χ t n b * jacField φ ξ (W t n) b e := by
      simp only [optimizerInput,jacField,χ,output,W,P,Finset.mul_sum]
      exact Finset.sum_congr rfl fun _ _ => by ring
    simpa only [he] using edgeClose_sum (χ t) M hb (fun b => jacClose (W t) hA b)
  have near (t : ℕ) : t ≤ s+1 → WeightsNear (W t) F := by
    induction t using Nat.strong_induction_on with
    | h t ih =>
      intro ht
      cases t with
      | zero =>
        refine ⟨WidthBound.const 1,Eventually.of_forall fun n e => ?_⟩
        simp [W,trained,history,F,WidthBound.const]
      | succ t =>
        have hpast (u : Fin (t+1)) := sourceClose u.val (by omega) (ih u.val u.isLt (by omega))
        choose B hB using hpast
        let C := WidthBound.total B
        choose Lq pq hq using fun b : Layer H => hs.optimizer b t
        let Q (b : Layer H) := (WidthBound.const (|R.Q b t 0| + |Lq b|)).mul
          (((WidthBound.const 1).add C).pow (pq b+1))
        let V := WidthBound.total Q
        obtain ⟨A,hA⟩ := ih t (Nat.lt_succ_self _) (by omega)
        refine ⟨A.add ((WidthBound.const |R.η|).mul V),?_⟩
        filter_upwards [hA,Filter.eventually_all.2 hB,eventually_gt_atTop (0 : ℕ)] with n ha hb hn e
        let past := history P φ ξ R 0 (plain H d) (z n) t
        let g (u : Fin (t+1)) := optimizerInput P φ ξ R u.val (past u) e
        have hg : ‖g‖ ≤ C n := by
          refine (pi_norm_le_iff_of_nonneg (zero_le_one.trans (C.one_le n))).2 fun u => ?_
          simpa only [g,past,nt_history_at,W,P,Real.norm_eq_abs] using
            ((hb u).left e).trans (WidthBound.le_total B u n)
        have hraw : |rawUpdate P φ ξ R t past e| ≤ V n := by
          change |R.Q e.layer t g| ≤ V n
          refine le_trans ?_ (WidthBound.le_total Q e.layer n)
          have hpl : Limits.PLn (R.Q e.layer t) (Lq e.layer) (pq e.layer) := hq e.layer
          change _ ≤ max 1 (|R.Q e.layer t 0|+|Lq e.layer|) * (max 1 (1 : ℝ)+C n)^(pq e.layer+1)
          rw [max_self]
          exact (hpl.growth g).trans (mul_le_mul (le_max_right _ _)
            (pow_le_pow_left₀ (by positivity) (by linarith only [hg]) _) (by positivity)
            (zero_le_one.trans (le_max_left _ _)))
        have hu : 0 ≤ weightUnit n e.layer := Real.rpow_nonneg (Nat.cast_nonneg n) _
        have hcancel : weightUnit n e.layer * (n : ℝ)^(-(P.a e.layer+P.c e.layer)) = 1 := by
          rw [weightUnit,← Real.rpow_add (Nat.cast_pos.mpr hn)]
          simp [P]
        have hstep : W (t+1) n e = W t n e -
            R.η*(n : ℝ)^(-(P.a e.layer+P.c e.layer))*rawUpdate P φ ξ R t past e := by
          simp only [W,trained,history,Fin.snoc_last,sub_zero,one_mul,plain,div_one,past]
        have he : weightUnit n e.layer*(W (t+1) n e-F n e) =
            weightUnit n e.layer*(W t n e-F n e)-R.η*rawUpdate P φ ξ R t past e := by
          rw [hstep]
          linear_combination -(R.η*rawUpdate P φ ξ R t past e)*hcancel
        rw [← abs_of_nonneg hu,← abs_mul,he]
        refine (abs_sub _ _).trans ?_
        simp only [abs_mul,abs_of_nonneg hu]
        exact add_le_add (ha e) (mul_le_mul (le_max_right _ _) hraw (abs_nonneg _)
          (zero_le_one.trans (le_max_left _ _)))
  let seg := fun n => segmentWeights (W s n) (W (s+1) n) l (τ n)
  have hseg : WeightsNear seg F := near_segment (near s (by omega)) (near (s+1) le_rfl) l τ hτ
  let X := fun n => slopeSamples φ ξ R s a l (z n) (τ n)
  let Y := fun n => baseSamples φ ξ s a (signal ω n) (z n)
  have hcoords (b : Fin ((s+1)+1)) : EdgeClose (fun n e => X n e b) (fun n e => Y n e b) := by
    refine Fin.cases ?_ (fun u => ?_) b
    · simp only [X,Y,slopeSamples,baseSamples,Fin.cons_zero,seg,W,trained,baseTangent,jacField,
        F,P,one_pow,one_mul]
      exact jacClose seg hseg a
    · simpa only [X,Y,slopeSamples,baseSamples,Fin.cons_succ,nt_history_at,baseTangent,jacField,
        χ,signal,F,P,z,W,one_pow,one_mul] using sourceClose u.val (Nat.le_of_lt_succ u.isLt)
          (near u.val u.isLt.le)
  have hpos (b : ℕ) : Tendsto (err ω τ (b+1)) atTop (𝓝 0) := edgeClose_norm_power X Y hcoords l b
  refine ⟨?_,hpos 1⟩
  cases p with
  | zero =>
    obtain ⟨C,hC⟩ := hcount M
    refine ⟨C,?_⟩
    filter_upwards [hC,hM] with n hn hb
    simpa only [err,pow_zero,D] using hn (signal ω n) hb
  | succ p => exact ⟨1,((hpos p).eventually_lt_const zero_lt_one).mono fun _ h => h.le⟩

/-- A bounded second moment can multiply a vanishing RMS error in the normalized layer sum. -/
private theorem layerSum_weighted_limit (l : Layer H) (w v : (n : ℕ) → Weights H d n)
    (D : ℕ → ℝ) (hD : ∀ n, 0 ≤ D n)
    (hw : ∃ K : ℝ, ∀ᶠ n in atTop, layerSum (fun e => w n e ^ 2) l / D n ≤ K)
    (hv : Tendsto (fun n => layerSum (fun e => v n e ^ 2) l / D n) atTop (𝓝 0)) :
    Tendsto (fun n => layerSum (fun e => w n e * v n e) l / D n) atTop (𝓝 0) := by
  have cs₂ {ι κ : Type} [Fintype ι] [Fintype κ] (f g : ι → κ → ℝ) :
      (∑ i, ∑ j, f i j * g i j)^2 ≤ (∑ i, ∑ j, f i j ^ 2) * ∑ i, ∑ j, g i j ^ 2 := by
    simpa only [Fintype.sum_prod_type] using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
      (fun ij : ι × κ => f ij.1 ij.2) (fun ij : ι × κ => g ij.1 ij.2)
  have hcs (n : ℕ) : (layerSum (fun e => w n e * v n e) l)^2 ≤
      layerSum (fun e => w n e ^ 2) l * layerSum (fun e => v n e ^ 2) l := by
    by_cases hi : l.val = 0
    · simp only [layerSum, dif_pos hi]
      exact cs₂ (fun i j => w n (.input i j)) (fun i j => v n (.input i j))
    · by_cases hm : l.val ≤ H
      · simp only [layerSum, dif_neg hi, dif_pos hm]
        exact cs₂ (fun i j => w n (.middle _ i j)) (fun i j => v n (.middle _ i j))
      · simp only [layerSum, dif_neg hi, dif_neg hm]
        exact Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
          (fun i => w n (.output i)) (fun i => v n (.output i))
  obtain ⟨K,hK⟩ := hw
  let E (n : ℕ) := layerSum (fun e => v n e ^ 2) l / D n
  have he (n : ℕ) : 0 ≤ E n := by
    apply div_nonneg _ (hD n)
    unfold layerSum
    split_ifs <;> positivity
  have hlim : Tendsto (fun n => Real.sqrt (K * E n)) atTop (𝓝 0) := by
    have h := (Real.continuous_sqrt.tendsto (K * 0)).comp (hv.const_mul K)
    simp only [mul_zero, Real.sqrt_zero] at h
    exact h
  apply squeeze_zero_norm' _ hlim
  filter_upwards [hK] with n hn
  rw [Real.norm_eq_abs]
  apply Real.le_sqrt_of_sq_le
  rw [sq_abs, div_pow]
  calc
    _ ≤ (layerSum (fun e => w n e ^ 2) l * layerSum (fun e => v n e ^ 2) l) / D n ^ 2 :=
      div_le_div_of_nonneg_right (hcs n) (sq_nonneg _)
    _ = (layerSum (fun e => w n e ^ 2) l / D n) * E n := by
      dsimp only [E]
      rw [div_mul_div_comm, pow_two (D n)]
    _ ≤ _ := mul_le_mul_of_nonneg_right hn (he n)

/-- The physical step and the optimizer's gradient units give the contraction's width divisor. -/
private theorem slopeSamples_deriv {n : ℕ} (hn : 0 < n) (φ : ℝ → ℝ) (hφ : Differentiable ℝ φ)
    (ξ : Fin B → Fin d → ℝ) (R : Routine H B) (s : ℕ) (a : Fin B) (l : Layer H)
    (z : Draw H d n) (t : ℝ) :
    let W := fun u => trained (AbcdParam.ntp (H+1)) φ ξ R 0 (plain H d) u z
    let X := slopeSamples φ ξ R s a l z t
    deriv (layerLogit φ ξ (W s) (W (s+1)) l a) t =
      -R.η * (layerSum (fun e => X e 0 * R.Q l s (fun u => X e u.succ)) l /
        (n : ℝ) ^ (2 * countExponent l)) := by
  let p := AbcdParam.ntp (H+1)
  let W := fun u => trained p φ ξ R 0 (plain H d) u z
  let J := jacobian φ ξ (segmentWeights (W s) (W (s+1)) l t) a
  let X := slopeSamples φ ξ R s a l z t
  let f (e : Edge H d n) := X e 0 * R.Q l s (fun u => X e u.succ)
  let c := -R.η / (n : ℝ) ^ (2 * countExponent l)
  have hexp : p.c l + p.d l = 2 * countExponent l := by
    by_cases ho : l = Fin.last (H+1)
    · subst l
      norm_num [p, AbcdParam.ntp, AbcdParam.uniform, countExponent]
    · by_cases hi : l.val = 0
      · have hl : l = 0 := Fin.ext hi
        norm_num [p, AbcdParam.ntp, AbcdParam.uniform, countExponent, ho, hi, hl]
      · have hl : l ≠ 0 := fun h => hi (by simp [h])
        norm_num [p, AbcdParam.ntp, AbcdParam.uniform, countExponent, ho, hi, hl]
  have hscale : (n : ℝ) ^ (-(p.a l + p.c l)) =
      (n : ℝ) ^ (p.d l - p.a l) / (n : ℝ) ^ (2 * countExponent l) := by
    rw [← Real.rpow_sub (Nat.cast_pos.mpr hn)]
    congr 1
    linarith
  have he (e : Edge H d n) (hel : e.layer = l) :
      J e * (W (s+1) e - W s e) = c * f e := by
    let past := history p φ ξ R 0 (plain H d) z s
    have hstep : W (s+1) e - W s e =
        -(R.η * (n : ℝ) ^ (-(p.a e.layer + p.c e.layer)) * rawUpdate p φ ξ R s past e) := by
      change (history p φ ξ R 0 (plain H d) z (s+1) (Fin.last (s+1))) e - past (Fin.last s) e = _
      simp only [history, Fin.snoc_last, sub_zero, one_mul, plain, div_one, past]
      ring
    rw [hstep]
    change J e * -(R.η * _ * R.Q e.layer s (fun u => optimizerInput p φ ξ R u.val (past u) e)) =
      c * (((n : ℝ) ^ (p.d e.layer - p.a e.layer) * J e) *
        R.Q l s (fun u => optimizerInput p φ ξ R u.val (past u) e))
    rw [hel, hscale]
    dsimp only [c]
    ring
  change deriv (layerLogit φ ξ (W s) (W (s+1)) l a) t = _
  rw [layerLogit_deriv φ hφ]
  change layerSum (fun e => J e * (W (s+1) e - W s e)) l =
    -R.η * (layerSum f l / (n : ℝ) ^ (2 * countExponent l))
  suffices layerSum (fun e => J e * (W (s+1) e - W s e)) l = c * layerSum f l by
    rw [this]
    dsimp only [c]
    ring
  by_cases hi : l.val = 0
  · simp only [layerSum, dif_pos hi, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ =>
      he (.input i j) (Fin.ext hi.symm)
  · by_cases hm : l.val ≤ H
    · simp only [layerSum, dif_neg hi, dif_pos hm, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => he (.middle _ i j) ?_
      apply Fin.ext
      change l.val-1+1 = l.val
      omega
    · simp only [layerSum, dif_neg hi, dif_neg hm, Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => he (.output j) ?_
      apply Fin.ext
      have := l.isLt
      change H+1 = l.val
      omega

/-- Freeze the directional derivative for one updated tensor, uniformly along its segment. -/
private theorem frozen_layer_slope (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) {S : Type*} [MeasurableSpace S] {μ : Measure S}
    (Z : (n : ℕ) → S → Draw H d n) (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (s : ℕ) (a : Fin B) (l : Layer H) :
    ∀ᵐ ω ∂μ,
      let W := fun n t => trained (AbcdParam.ntp (H+1)) φ ξ R 0 (plain H d) t (Z n ω)
      let χ := fun n (u : Fin (s+1)) => R.error u.val (output φ ξ R u.val (Z n ω))
      (∃ M : ℝ, ∀ᶠ n in atTop, ‖χ n‖ ≤ M) → ∀ τ : ℕ → ℝ, (∀ n, τ n ∈ Set.Ioo 0 1) →
        Tendsto (fun n => deriv (layerLogit φ ξ (W n s) (W n (s+1)) l a) (τ n) +
          R.η * contraction φ ξ R 1 s (χ n) ((0 : Fin 1),a) l (Z n ω)) atTop (𝓝 0) := by
  let F (w : Rows ((s+1)+1)) := w 0 * R.Q l s (fun u => w u.succ)
  have hF : Blocks.PLx F := (Blocks.PLx.coord 0).mul
    (Blocks.PLx.comp_pl (hs.optimizer l s) (s := fun u w => w u.succ) fun _ => Blocks.PLx.coord _)
  obtain ⟨C,p,hp⟩ := hF
  have hpl : Limits.PLn F C p := hp
  filter_upwards [segment_sample_moments φ ξ R hs Z hZ s a l (p*2)] with ω hω
  dsimp only
  intro hb τ hτ
  let χ := fun n (u : Fin (s+1)) => R.error u.val (output φ ξ R u.val (Z n ω))
  let X := fun n => slopeSamples φ ξ R s a l (Z n ω) (τ n)
  let Y := fun n => baseSamples φ ξ s a (χ n) (Z n ω)
  let b (n : ℕ) (e : Edge H d n) := (1 + ‖X n e‖ + ‖Y n e‖)^p * ‖X n e - Y n e‖
  let D (n : ℕ) := (n : ℝ) ^ (2 * countExponent l)
  obtain ⟨⟨K,hK⟩,hms⟩ := hω hb τ hτ
  have hweighted : Tendsto (fun n => layerSum (b n) l / D n) atTop (𝓝 0) := by
    apply layerSum_weighted_limit l (fun n e => (1 + ‖X n e‖ + ‖Y n e‖)^p)
      (fun n e => ‖X n e - Y n e‖) D (fun n => Real.rpow_nonneg (Nat.cast_nonneg _) _)
    · exact ⟨K, by simpa only [← pow_mul] using hK⟩
    · exact hms
  have hbound : Tendsto (fun n => |C| * (layerSum (b n) l / D n)) atTop (𝓝 0) := by
    simpa only [mul_zero] using hweighted.const_mul |C|
  have herr : Tendsto (fun n => layerSum (fun e => F (X n e)) l / D n -
      layerSum (fun e => F (Y n e)) l / D n) atTop (𝓝 0) := by
    apply (tendsto_zero_iff_abs_tendsto_zero _).mpr
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hbound
      (fun _ => abs_nonneg _) (fun n => ?_)
    have hD : 0 ≤ D n := Real.rpow_nonneg (Nat.cast_nonneg _) _
    rw [Function.comp_apply, ← sub_div, abs_div, abs_of_nonneg hD, ← mul_div_assoc]
    apply div_le_div_of_nonneg_right _ hD
    exact layerSum_error l _ _ (b n) |C| fun e => by
      simpa only [b, ← mul_assoc] using hpl.abs (X n e) (Y n e)
  have hlim := herr.const_mul (-R.η)
  rw [mul_zero] at hlim
  apply hlim.congr'
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  rw [slopeSamples_deriv hn φ hs.diff ξ R s a l (Z n ω) (τ n)]
  change -R.η * (layerSum (fun e => F (X n e)) l / D n - layerSum (fun e => F (Y n e)) l / D n) =
    -R.η * (layerSum (fun e => F (X n e)) l / D n) + R.η * (layerSum (fun e => F (Y n e)) l / D n)
  ring

/-- Successive tensor replacements telescope with the preceding layer index l − 1 (TP4b's
    Lemma 3.3.1 statement prints L − 1; its proof needs l − 1). -/
private theorem frozen_step_remainder (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) {S : Type*} [MeasurableSpace S] {μ : Measure S}
    (Z : (n : ℕ) → S → Draw H d n) (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (s : ℕ) (a : Fin B) :
    ∀ᵐ ω ∂μ,
      let χ := fun n (u : Fin (s+1)) => R.error u.val (output φ ξ R u.val (Z n ω))
      (∃ M : ℝ, ∀ᶠ n in atTop, ‖χ n‖ ≤ M) →
        Tendsto (fun n => output φ ξ R (s+1) (Z n ω) a -
          (output φ ξ R s (Z n ω) a - R.η * ∑ l, contraction φ ξ R 1 s (χ n) ((0 : Fin 1),a) l (Z n ω)))
          atTop (𝓝 0) := by
  classical
  have hslopes := ae_all_iff.2 (frozen_layer_slope φ ξ R hs Z hZ s a)
  filter_upwards [hslopes] with ω hω
  dsimp only
  intro hb
  let W (n t : ℕ) := trained (AbcdParam.ntp (H+1)) φ ξ R 0 (plain H d) t (Z n ω)
  let P (n k : ℕ) := updatePrefix (W n s) (W n (s+1)) k
  let f (n k : ℕ) := logits φ ξ (P n k) a
  let χ (n : ℕ) (u : Fin (s+1)) := R.error u.val (output φ ξ R u.val (Z n ω))
  let c (n : ℕ) (l : Layer H) := contraction φ ξ R 1 s (χ n) ((0 : Fin 1),a) l (Z n ω)
  have hinc (l : Layer H) : Tendsto (fun n => f n (l.val+1) - f n l.val + R.η * c n l)
      atTop (𝓝 0) := by
    let g (n : ℕ) := layerLogit φ ξ (W n s) (W n (s+1)) l a
    have hd (n : ℕ) : Differentiable ℝ (g n) := differentiable_layerLogit φ hs.diff ξ _ _ l a
    have he (n : ℕ) : ∃ t ∈ Set.Ioo (0 : ℝ) 1, deriv (g n) t = f n (l.val+1) - f n l.val := by
      obtain ⟨t,ht,he⟩ := exists_deriv_eq_slope (g n) zero_lt_one
        (hd n).continuous.continuousOn (hd n).differentiableOn
      have h₀ : g n 0 = f n l.val := by simp only [g, layerLogit, f, P, zero_mul, add_zero]
      have h₁ : g n 1 = f n (l.val+1) := by
        simp only [g, f, P, layerLogit, one_mul, add_sub_cancel]
      exact ⟨t,ht, by simpa only [h₀, h₁, sub_zero, div_one] using he⟩
    choose τ hτ hder using he
    apply (hω l hb τ hτ).congr
    intro n
    change deriv (g n) (τ n) + R.η * c n l = _
    rw [hder]
  have hsum := tendsto_finsetSum Finset.univ (fun l _ => hinc l)
  have htel (n k : ℕ) : (∑ l : Fin k, (f n (l.val+1) - f n l.val)) = f n k - f n 0 := by
    rw [Fin.sum_univ_eq_sum_range (fun j => f n (j+1) - f n j), Finset.sum_range_sub]
  have h₀ (n : ℕ) : f n 0 = output φ ξ R s (Z n ω) a := by
    have he : P n 0 = W n s := funext fun e => if_neg (Nat.not_lt_zero _)
    simp only [f, he, W, output]
  have h₁ (n : ℕ) : f n ((H+1)+1) = output φ ξ R (s+1) (Z n ω) a := by
    have he : P n ((H+1)+1) = W n (s+1) := by
      funext e
      exact if_pos e.layer.isLt
    simp only [f, he, W, output]
  have hend : Tendsto (fun n => (output φ ξ R (s+1) (Z n ω) a - output φ ξ R s (Z n ω) a) +
      R.η * ∑ l, c n l) atTop (𝓝 0) := by
    simpa only [Finset.sum_add_distrib, ← Finset.mul_sum, htel, h₀, h₁, Finset.sum_const_zero] using hsum
  apply hend.congr
  intro n
  change _ = output φ ξ R (s+1) (Z n ω) a - (output φ ξ R s (Z n ω) a - R.η * ∑ l, c n l)
  ring

/-- Taylor transport of the frozen contractions through the finite error history [eq:Zzt, lemma:dh|delh]. -/
theorem transport_of_contractions (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B) (hs : Smooth φ R)
    {S : Type*} [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (f₀ : S → Rows B) (hf : ∀ᵐ ω ∂μ,
      Tendsto (fun n => output φ ξ R 0 (Z n ω)) atTop (𝓝 (f₀ ω))) (T : ℕ) :
    (∀ s < T, ∀ (χ : Fin (s+1) → Rows B) (a : Fin B) (l : Layer H), ∀ᵐ ω ∂μ,
      Tendsto (fun n => contraction φ ξ R 1 s χ ((0 : Fin 1),a) l (Z n ω)) atTop
        (𝓝 (operator (tangent H 0 φ ξ 1) R.Q s χ (0,a) l))) →
    ∀ᵐ ω ∂μ, Tendsto (fun n (s : Fin (T+1)) => output φ ξ R s.val (Z n ω))
      atTop (𝓝 (trajectory (tangent H 0 φ ξ 1) R (f₀ ω) T)) := by
  intro hcon
  let m := tangent H 0 φ ξ 1
  have step (s : ℕ) (hsT : s < T) (a : Fin B) (l : Layer H) := ae_moving_argument
    (fun n ω χ => contraction φ ξ R 1 s χ ((0 : Fin 1),a) l (Z n ω))
    (fun χ => operator m R.Q s χ (0,a) l) (fun χ => hcon s hsT χ a l)
    (contraction_lipschitz_ae φ ξ R hs Z hZ s a l)
  have history_limit : ∀ t, t ≤ T → ∀ᵐ ω ∂μ,
      Tendsto (fun n (u : Fin (t+1)) => output φ ξ R u.val (Z n ω)) atTop
        (𝓝 (trajectory m R (f₀ ω) t)) := by
    intro t
    induction t with
    | zero =>
      intro _
      filter_upwards [hf] with ω hω
      apply tendsto_pi_nhds.2
      intro u
      have hu : u.val = 0 := by
        have := u.isLt
        omega
      simpa only [hu, trajectory] using hω
    | succ s ih =>
      intro hsT
      have hmove := ae_all_iff.2 fun a => ae_all_iff.2 (step s (by omega) a)
      have hrem := ae_all_iff.2 (frozen_step_remainder φ ξ R hs Z hZ s)
      filter_upwards [ih (by omega), hmove, hrem] with ω hp hm hr
      let past := trajectory m R (f₀ ω) s
      let χ (n : ℕ) (u : Fin (s+1)) := R.error u.val (output φ ξ R u.val (Z n ω))
      let χlim (u : Fin (s+1)) := R.error u.val (past u)
      have hχ : Tendsto χ atTop (𝓝 χlim) := by
        refine tendsto_pi_nhds.2 fun u => tendsto_pi_nhds.2 fun b => ?_
        obtain ⟨L,p,hpl⟩ := hs.signals u.val b
        exact hpl.continuous.continuousAt.tendsto.comp (tendsto_pi_nhds.1 hp u)
      have hb : ∀ᶠ n in atTop, ‖χ n‖ ≤ ‖χlim‖ + 1 :=
        (hχ.norm.eventually (gt_mem_nhds (show ‖χlim‖ < ‖χlim‖ + 1 by linarith))).mono
          fun _ hn => hn.le
      apply tendsto_pi_nhds.2
      intro u
      refine Fin.lastCases ?_ (fun v => ?_) u
      · rw [trajectory, Fin.snoc_last]
        apply tendsto_pi_nhds.2
        intro a
        have hsum := tendsto_finsetSum Finset.univ (fun l _ => hm a l χ χlim hχ)
        have hprev := tendsto_pi_nhds.1 (tendsto_pi_nhds.1 hp (Fin.last s)) a
        have hnew := ((hr a ⟨_, hb⟩).add (hprev.sub (hsum.const_mul R.η)))
        simpa only [χ, χlim, past, Fin.val_last, sub_add_cancel, zero_add] using hnew
      · simpa only [trajectory, Fin.snoc_castSucc, Fin.val_castSucc] using
          tendsto_pi_nhds.1 hp v
  exact history_limit T le_rfl

/-- Given-space NT trajectories after coupling the initial Gaussian logits [thm:memorylessNTK, TP4b:867–891]. -/
theorem nt_transport (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B) (hs : Smooth φ R)
    {S : Type*} [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (f₀ : S → Rows B) (hf : ∀ᵐ ω ∂μ,
      Tendsto (fun n => output φ ξ R 0 (Z n ω)) atTop (𝓝 (f₀ ω))) (T : ℕ) :
    ∀ᵐ ω ∂μ, Tendsto (fun n (s : Fin (T+1)) => output φ ξ R s.val (Z n ω))
      atTop (𝓝 (trajectory (tangent H 0 φ ξ 1) R (f₀ ω) T)) :=
  transport_of_contractions φ ξ R hs Z hZ f₀ hf T
    (fun s _ χ a l => contraction_ae φ ξ R hs 1 s χ ((0 : Fin 1),a) l Z hZ)

/-- A pseudo-Lipschitz coordinate map is continuous. -/
private theorem continuous_plx {k : ℕ} {f : Rows k → ℝ} (hf : Blocks.PLx f) : Continuous f := by
  obtain ⟨L, p, hf⟩ := hf
  exact hf.continuous

/-- The forward and reverse passes preserve continuity along plain training. -/
private theorem continuous_nt_output {n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) (t : ℕ) :
    Continuous (fun z : Draw H d n => output φ ξ R t z) := by
  have hφ := hs.diff.continuous
  have hderiv : Continuous (deriv φ) := by
    have hconst : Continuous (fun x : ℝ => fun _ : Fin 1 => x) :=
      continuous_pi_iff.2 fun _ => continuous_id
    exact (continuous_plx hs.derivative).comp hconst
  have hpre : ∀ k a i, Continuous (fun W : Weights H d n => preact φ ξ W k a i) := by
    intro k
    induction k with
    | zero =>
        intro a i
        simp only [preact, Ops.linear_apply, mul_one]
        exact continuous_finsetSum _ fun j _ =>
          (continuous_apply (Edge.input i j)).mul continuous_const
    | succ k ih =>
        intro a i
        by_cases hk : k < H
        · simp only [preact, dif_pos hk, Ops.linear_apply, mul_one]
          exact continuous_finsetSum _ fun j _ =>
            (continuous_apply (Edge.middle ⟨k, hk⟩ i j)).mul (hφ.comp (ih a j))
        · simpa only [preact, dif_neg hk, Pi.zero_apply] using
            (continuous_const : Continuous (fun _ : Weights H d n => (0 : ℝ)))
  have hlogits : Continuous (logits φ ξ : Weights H d n → Rows B) := by
    refine continuous_pi_iff.2 fun a => ?_
    simp only [logits, Ops.linear_apply, mul_one]
    exact continuous_finsetSum _ fun j _ =>
      (continuous_apply (Edge.output j)).mul (hφ.comp (hpre H a j))
  have hup : ∀ k a i, Continuous (fun W : Weights H d n => upstream φ ξ W k a i) := by
    intro k
    induction k with
    | zero =>
        intro a i
        exact continuous_apply (Edge.output i)
    | succ k ih =>
        intro a i
        by_cases hk : k < H
        · simp only [upstream, dif_pos hk, Ops.linearT, Ops.dot, Ops.sumFin_eq_sum, mul_one]
          exact continuous_finsetSum _ fun j _ =>
            ((ih a j).mul (hderiv.comp (hpre (H-k) a j))).mul
              (continuous_apply (Edge.middle ⟨H-1-k, by omega⟩ j i))
        · simpa only [upstream, dif_neg hk, Pi.zero_apply] using
            (continuous_const : Continuous (fun _ : Weights H d n => (0 : ℝ)))
  have hjac (a : Fin B) (e : Edge H d n) :
      Continuous (fun W : Weights H d n => jacobian φ ξ W a e) := by
    have hsens (k : ℕ) (i : Fin n) :
        Continuous (fun W : Weights H d n => sensitivity φ ξ W k a i) :=
      (hup (H-k) a i).mul (hderiv.comp (hpre k a i))
    cases e with
    | input i j => exact (hsens 0 i).mul continuous_const
    | middle k i j => exact (hsens (k.val+1) i).mul (hφ.comp (hpre k.val a j))
    | output j => exact hφ.comp (hpre H a j)
  let p := AbcdParam.ntp (H+1)
  have hinput (s : ℕ) (e : Edge H d n) :
      Continuous (fun W : Weights H d n => optimizerInput p φ ξ R s W e) := by
    unfold optimizerInput
    exact continuous_const.mul (continuous_finsetSum _ fun a _ =>
      ((continuous_plx (hs.signals s a)).comp hlogits).mul (hjac a e))
  have hinit : Continuous (initial p : Draw H d n → Weights H d n) := by
    refine continuous_pi_iff.2 fun e => ?_
    unfold initial
    apply continuous_const.mul
    cases e with
    | input i j =>
        exact (continuous_apply j.castSucc).comp ((continuous_apply i).comp continuous_fst)
    | middle k i j => exact (continuous_apply (k, i, j)).comp continuous_snd
    | output j =>
        exact (continuous_apply (Fin.last d)).comp ((continuous_apply j).comp continuous_fst)
  have hhist : ∀ s (u : Fin (s+1)),
      Continuous (fun z : Draw H d n => history p φ ξ R 0 (plain H d) z s u) := by
    intro s
    induction s with
    | zero =>
        intro u
        exact hinit
    | succ s ih =>
        intro u
        refine Fin.lastCases ?_ (fun v => ?_) u
        · refine continuous_pi_iff.2 fun e => ?_
          have hupdate : Continuous (fun z : Draw H d n =>
              rawUpdate p φ ξ R s (history p φ ξ R 0 (plain H d) z s) e) :=
            (continuous_plx (hs.optimizer e.layer s)).comp
              (continuous_pi_iff.2 fun v => (hinput v.val e).comp (ih v))
          simp only [history, Fin.snoc_last, sub_zero, one_mul, plain, div_one]
          exact ((continuous_apply e).comp (ih (Fin.last s))).sub (continuous_const.mul hupdate)
        · simpa only [history, Fin.snoc_castSucc] using ih v
  exact hlogits.comp (hhist t (Fin.last t))

/-- The tangent law has finite mass, including the fixed input counting factor. -/
private theorem tangent_isFiniteMeasure (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (l : Layer H) :
    IsFiniteMeasure (tangent H 0 φ ξ 1 l) := by
  letI hnormal : ∀ K : Matrix (Site 0 B) (Site 0 B) ℝ, IsFiniteMeasure (normal K) :=
    fun K => (multivariateGaussian 0 K).isFiniteMeasure_map WithLp.ofLp
  letI hpre : ∀ k : ℕ, IsFiniteMeasure (preLaw 0 φ ξ 1 k) := by
    intro k
    cases k <;> simp only [preLaw] <;> infer_instance
  letI hback : ∀ k : ℕ, IsFiniteMeasure (backLaw H 0 φ ξ 1 k) := by
    intro k
    cases k <;> simp only [backLaw] <;> exact Measure.isFiniteMeasure_map _ _
  letI hpush : ∀ k : ℕ, IsFiniteMeasure (pushActivation φ (preLaw 0 φ ξ 1 k)) :=
    fun k => Measure.isFiniteMeasure_map (preLaw 0 φ ξ 1 k) _
  by_cases h₀ : l.val = 0
  · rw [tangent, if_pos h₀]
    letI hinput : ∀ j : Fin d, IsFiniteMeasure
        ((backLaw H 0 φ ξ 1 H).map (fun g a => g a * ξ a.2 j)) :=
      fun _ => Measure.isFiniteMeasure_map _ _
    infer_instance
  · by_cases hout : l = Fin.last (H+1)
    · rw [tangent, if_neg h₀, if_pos hout]
      infer_instance
    · rw [tangent, if_neg h₀, if_neg hout]
      exact Measure.isFiniteMeasure_map _ _

/-- Finite compositions and integrals in the NT trajectory are Borel [assm:MLPsmooth]. -/
theorem nt_measurable (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (T : ℕ) :
    (∀ n, Measurable (fun (z : Draw H d n) (s : Fin (T+1)) => output φ ξ R s.val z)) ∧
    Measurable (fun g : EuclideanSpace ℝ (Site 0 B) =>
      trajectory (tangent H 0 φ ξ 1) R (fun a => g (0,a)) T) := by
  refine ⟨fun n => measurable_pi_iff.2 fun s =>
    (continuous_nt_output (n := n) φ ξ R hs s.val).measurable, ?_⟩
  let m := tangent H 0 φ ξ 1
  have hop (s : ℕ) (a : Fin B) (l : Layer H) :
      Measurable (fun χ : Fin (s+1) → Rows B => operator m R.Q s χ (0,a) l) := by
    letI : IsFiniteMeasure (m l) := tangent_isFiniteMeasure φ ξ l
    have harg : Continuous (fun z : (Fin (s+1) → Rows B) × SiteValues 0 B =>
        fun u : Fin (s+1) => ∑ b, z.1 u b * z.2 (timeIndex 0 u.val, b)) := by
      refine continuous_pi_iff.2 fun u => continuous_finsetSum _ fun b _ => ?_
      refine Continuous.mul ?_ ?_
      · exact (continuous_apply b).comp ((continuous_apply u).comp continuous_fst)
      · exact (continuous_apply (timeIndex 0 u.val, b)).comp continuous_snd
    have hproduct : Continuous (fun z : (Fin (s+1) → Rows B) × SiteValues 0 B =>
        z.2 (0,a) * response R.Q l s z.1 z.2) :=
      ((continuous_apply (0,a)).comp continuous_snd).mul ((continuous_plx (hs.optimizer l s)).comp harg)
    exact (hproduct.measurable.stronglyMeasurable.integral_prod_right' (ν := m l)).measurable
  let f₀ (g : EuclideanSpace ℝ (Site 0 B)) : Rows B := fun a => g (0,a)
  have h₀ : Measurable f₀ := by
    have hg (a : Fin B) : Continuous (fun g : EuclideanSpace ℝ (Site 0 B) => g (0,a)) :=
      PiLp.continuous_apply 2 _ (0,a)
    exact (continuous_pi_iff.2 hg).measurable
  have htraj : ∀ t (u : Fin (t+1)),
      Measurable (fun g => trajectory m R (f₀ g) t u) := by
    intro t
    induction t with
    | zero =>
        intro u
        exact h₀
    | succ s ih =>
        intro u
        refine Fin.lastCases ?_ (fun v => ?_) u
        · refine measurable_pi_iff.2 fun a => ?_
          let χ (g : EuclideanSpace ℝ (Site 0 B)) (v : Fin (s+1)) : Rows B :=
            R.error v.val (trajectory m R (f₀ g) s v)
          have hχ : Measurable χ := measurable_pi_iff.2 fun v => measurable_pi_iff.2 fun b =>
            (continuous_plx (hs.signals v.val b)).measurable.comp (ih v)
          have hsum : Measurable (fun g => ∑ l, operator m R.Q s (χ g) (0,a) l) :=
            Finset.measurable_sum _ fun l _ => (hop s a l).comp hχ
          simp only [trajectory, Fin.snoc_last]
          exact ((measurable_pi_apply a).comp (ih (Fin.last s))).sub (measurable_const.mul hsum)
        · simpa only [trajectory, Fin.snoc_castSucc] using ih v
  exact measurable_pi_iff.2 (htraj T)

/-- The joint NT trajectory is driven by one Gaussian logit and the history-valued operator [TP4b:867–891]. -/
theorem nt_memoryful (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (T : ℕ) :
    TendstoInDistribution (fun n (z : Draw H d n) (s : Fin (T+1)) => output φ ξ R s.val z)
      atTop (fun g : EuclideanSpace ℝ (Site 0 B) =>
        trajectory (tangent H 0 φ ξ 1) R (fun a => g (0,a)) T)
      (primitiveLaw H (d+1)) (multivariateGaussian 0 (baseCov H 0 φ ξ 1)) := by
  obtain ⟨μ,hZ,hg,hbase⟩ := baseline_coupling H 0 φ ξ R hs 1
  obtain ⟨hm,hF⟩ := nt_measurable φ ξ R hs T
  apply law_of_coupled_paths _ μ _ _ hZ hg _ _ hm hF
  apply nt_transport φ ξ R hs _ hZ
  filter_upwards [hbase] with z hz
  apply tendsto_pi_nhds.2
  intro a
  simpa [output, trained, history] using (tendsto_pi_nhds.1 hz (0,a))

end NT
end TensorEngine.TP4bLimits
