import TensorEngine.Proofs.TP4bLimits.NT.Kets
import TensorEngine.Proofs.Blocks.TrainExec
import TensorEngine.Proofs.Limits.PLn
import TensorEngine.Proofs.Programs.OuterAS.Master
import TensorEngine.Proofs.Programs.Outer.Vstat
import TensorEngine.Proofs.Programs.Univ.Layered.Append
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import TensorEngine.Proofs.CLT.GaussianMatrix
import TensorEngine.Proofs.Blocks.GaussRows
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.Programs.K4
import Mathlib.Analysis.SpecialFunctions.ContinuousFunctionalCalculus.Rpow.Measurable
import Mathlib.MeasureTheory.Function.ConvergenceInDistribution
import Mathlib.Probability.Kernel.Disintegration.StandardBorel
import Mathlib.Probability.ProductMeasure
import TensorEngine.OpsReal
import Mathlib.MeasureTheory.Integral.Prod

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

/-- Given-space readout of the MLP program [thm:MasterTheorem], P73 E1. -/
theorem Readout.ae (A : Readout H d) {S : Type*} [MeasurableSpace S] {μ : Measure S}
    (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => A.eval (Z n ω)) atTop (𝓝 A.ket) := by
  obtain ⟨C,p,h⟩ := A.regular
  have ha := nexort_ae A.program A.K hZ (θ := fun _ _ => 0) (c₀ := 0)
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
        · simp only [P, instr, dif_pos hin, G, Fin.val_last]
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
              simp only [PrimitiveProgram.lineKernel, hstep, P, instr, dif_neg hin, dif_pos hk, hd, dif_pos hf]
            have hreg (i : Fin n) :
                Programs.Outer.reg P.order (P.lineKernel 0) (P.gvars 0 z k) k i = φ (V a q.val i) := by
              rw [Programs.Outer.reg_of_le _ _ _ le_rfl]
              change (∑ b : Fin 1 → Fin n, P.lineKernel 0 k (row i) (fun j => row (b j))) / (n : ℝ) ^ 1 = _
              have hp := hPre a q.val hf.le (getG k (row i)) i (fun j hj => hget i j (by omega))
              simp only [hK, hp, Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_fin,
                pow_one, nsmul_eq_mul, mul_div_cancel_left₀ _ hnR.ne']
            rw [hstep]
            simp only [Bool.false_eq_true, if_false, hreg, G, Fin.val_last, dif_neg hin, dif_pos hk, hd, if_pos hf,
              V, preact, dif_pos hf, Ops.linear_apply, hWm, mul_one, Programs.blk]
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
              simp only [PrimitiveProgram.lineKernel, hstep, P, instr, dif_neg hin, dif_pos hk, hd, dif_neg hf, b]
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
            simp only [if_pos rfl, ite_true, hreg, G, Fin.val_last, dif_neg hin, dif_pos hk, hd, if_neg hf,
              show q.val - H = b from rfl, U, upstream, dif_pos hb, Ops.linearT_apply, hWm,
              mul_one, Programs.blk]
            rw [Finset.sum_mul, Finset.mul_sum]
            exact Finset.sum_congr rfl fun _ _ => by ring
        · simp only [P, instr, dif_neg hin, dif_neg hk, G, Fin.val_last, Pi.zero_apply]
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
    have hstep : P.step K = .register := by simp only [P, instr, dif_neg hiK, dif_neg (Nat.lt_irrefl K)]
    change (∑ b : Fin 1 → Fin n, P.lineKernel 0 K (row i) (fun j => row (b j))) / (n : ℝ) ^ 1 = _
    simp only [PrimitiveProgram.lineKernel, hstep, P, instr, dif_neg hiK, dif_neg (Nat.lt_irrefl K), pow_one]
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
  -- Use the moment-free prefix in jacobian_readout. Reflect the independent readout
  -- and the transposed registers together: the forward operands are even and the
  -- reverse operands odd. netsor_bplike_inputs gives zero cross-orientation covariance,
  -- also at zero pivots. Distinct labels give independent Gaussian blocks. Within
  -- each label the operand Gram times the two site scales is exactly fieldCov.
  sorry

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
theorem jacobian_ket {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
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
  exact ⟨A,hA,jacobian_ket φ ξ R hs ρ l _ hf A hA⟩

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
    have hk := jacobian_ket φ ξ R hs ρ l _ (site_product_pl a b) A hA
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
theorem baseline_gp (H T : ℕ) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) :
    TendstoInDistribution (fun n (z : Draw H d n) (i : Site T B) =>
      logits φ ξ (fun e => ρ ^ i.1.val * initial (AbcdParam.ntp (H+1)) z e) i.2)
      atTop WithLp.ofLp (primitiveLaw H (d+1)) (multivariateGaussian 0 (baseCov H T φ ξ ρ)) := by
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
  -- Work on the frozen row-moment and square-matrix operator-norm event [prop:S0_matmul].
  -- On a bounded signal prefix, PL growth bounds the RMS updates at each fixed step.
  -- Their physical Frobenius norms are n^o(1) at input and n^(-1/2+o(1)) elsewhere,
  -- also on a partial segment. Propagate ℓ² errors of features and √n-scaled upstreams;
  -- the PL gate costs n^o(1) since each row maximum is bounded by its base maximum
  -- plus its ℓ² error (P74 R2). The product Jacobians then have normalized RMS error
  -- n^(-1/2+o(1)). Multiplying its square by any fixed power of the maximal error
  -- still gives o(1), so every higher moment stays bounded by the frozen moments.
  sorry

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

/-- Successive tensor replacements telescope with the preceding layer index corrected in TP4b §9a.12. -/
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

/-- A single stationary update function acts on the current error signal [thm:memorylessNTK]. -/
theorem nt_memoryless (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (η : ℝ) (Q : ℝ → ℝ)
    (ε : ℕ → Rows B → Rows B)
    (hs : Smooth φ (⟨η, fun _ t g => Q (g (Fin.last t)), ε⟩ : Routine H B)) (T : ℕ) :
    let R : Routine H B := ⟨η, fun _ t g => Q (g (Fin.last t)), ε⟩
    TendstoInDistribution (fun n (z : Draw H d n) (s : Fin (T+1)) => output φ ξ R s.val z)
      atTop (fun g : EuclideanSpace ℝ (Site 0 B) =>
        trajectory (tangent H 0 φ ξ 1) R (fun a => g (0,a)) T)
      (primitiveLaw H (d+1)) (multivariateGaussian 0 (baseCov H 0 φ ξ 1)) :=
  nt_memoryful φ ξ _ hs T

end NT
end TensorEngine.TP4bLimits
