/- Local regularity of the NETSOR⊤+ row map (`locReg_stGA`, `locReg_stGM`): every coordinate of the row map is
   locally regular at θ₀ when every φ_a is jointly Borel and the first k inputs are polynomially bounded and
   continuous at the stage-k evaluation point for a.e. Gaussian row (`ContAt`). The piecewise version (`KinkAt`,
   `locReg_stGM`) is a corollary via `ClassA`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.NonSmooth.ClassA
import TensorEngine.Proofs.Programs.NonSmooth.NoAtom
import TensorEngine.Proofs.Programs.NonSmooth.Osc

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Limits (PseudoLipschitz)

/-! ### Measurability and evaluation points -/

lemma continuous_append_right {a : ℕ} (m : Fin a → ℝ) :
    Continuous fun u : Fin a → ℝ => (Fin.append m u : Fin (a + a) → ℝ) := by
  refine continuous_pi fun i => ?_
  refine Fin.addCases (fun b => ?_) (fun c => ?_) i
  · simp only [Fin.append_left]
    exact continuous_const
  · simp only [Fin.append_right]
    exact continuous_apply c

lemma measurable_of_stacked_right {a : ℕ} {f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ}
    (hf : Measurable (stacked f)) (m : Fin a → ℝ) : Measurable (f m) := by
  have h : f m = fun u => stacked f (Fin.append m u) := funext fun u => (stacked_append f m u).symm
  rw [h]
  exact hf.comp (continuous_append_right m).measurable

lemma measurable_of_stacked_joint {a : ℕ} {f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ}
    (hf : Measurable (stacked f)) : Measurable fun p : (Fin a → ℝ) × (Fin a → ℝ) => f p.1 p.2 := by
  have h : (fun p : (Fin a → ℝ) × (Fin a → ℝ) => f p.1 p.2) = fun p => stacked f (Fin.append p.1 p.2) :=
    funext fun p => (stacked_append f p.1 p.2).symm
  rw [h]
  exact hf.comp (Fin.continuous_append _ _).measurable

lemma measurable_pwFun {eφ : (a : ℕ) → PExpr (a + a)} (hφ : PWF eφ) (a : ℕ) (m : Fin a → ℝ) :
    Measurable (pwFun eφ a m) :=
  measurable_of_stacked_right (by
    rw [stacked_pwFun]
    exact PExpr.measurable_eval (eφ a) (hφ a)) m

/-- An a.e. property under N(0, I_(k+1)) that depends only on `Fin.init` holds a.e. under N(0, I_k). -/
lemma ae_of_ae_init {k : ℕ} {P : (Fin k → ℝ) → Prop}
    (h : ∀ᵐ e ∂(stdPi (k + 1)), P (Fin.init e)) : ∀ᵐ η ∂(stdPi k), P η := by
  have hmp := Programs.measurePreserving_snocRow k
  have h1 : ∀ᵐ q ∂((stdPi k).prod (gaussianReal 0 1)),
      P (Fin.init (Fin.snoc (α := fun _ => ℝ) q.1 q.2)) := by
    rw [← hmp.map_eq] at h
    exact ae_of_ae_map hmp.measurable.aemeasurable h
  have hprod : ∀ᵐ q ∂((stdPi k).prod (gaussianReal 0 1)), P q.1 := by
    filter_upwards [h1] with q hq
    simpa only [Fin.init_snoc] using hq
  filter_upwards [Measure.ae_ae_of_ae_prod hprod] with η hη
  obtain ⟨_, hz⟩ := hη.exists
  exact hz

lemma ae_init_of_ae {k : ℕ} {P : (Fin k → ℝ) → Prop}
    (h : ∀ᵐ η ∂(stdPi k), P η) : ∀ᵐ e ∂(stdPi (k + 1)), P (Fin.init e) := by
  rw [← Programs.stdPi_map_init k] at h
  exact ae_of_ae_map (Programs.measurable_init k).aemeasurable h

lemma ae_init_iff {k : ℕ} {P : (Fin k → ℝ) → Prop} :
    (∀ᵐ e ∂(stdPi (k + 1)), P (Fin.init e)) ↔ ∀ᵐ η ∂(stdPi k), P η :=
  ⟨ae_of_ae_init, ae_init_of_ae⟩

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)

/-- The point at which φ_a is evaluated on the stage-k row map with parameters θ (a ≤ k): (stored moments
    m_(<a); G-vars g^0, ..., g^(a-1)). -/
def ptAtA (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {k : ℕ} (θ : ParG k) (a : ℕ) (h : a ≤ k)
    (e : Fin k → ℝ) : Fin (a + a) → ℝ :=
  Fin.append (fun b : Fin a => pg θ 4 b b) (fun c : Fin a => zG mat tr σ φ k θ e (Fin.castLE h c))

/-- The inputs of the first k instructions are polynomially bounded and continuous at the stage-k evaluation point
    for a.e. Gaussian row. -/
def ContAt (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (k : ℕ) (θ : ParG k) : Prop :=
  ∀ a (h : a < k), RegAt (stacked (φ a)) (ptAtA mat tr σ φ θ a h.le)

/-- Stage restriction of the evaluation point. -/
lemma ptAtA_restP {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {k : ℕ} (θ : ParG (k + 1)) (a : ℕ) (h : a ≤ k)
    (e : Fin (k + 1) → ℝ) :
    ptAtA mat tr σ φ θ a (h.trans (Nat.le_succ k)) e = ptAtA mat tr σ φ (restP θ) a h (Fin.init e) := by
  unfold ptAtA
  congr 1
  · funext b
    rw [pg_restP θ 4 (lt_of_lt_of_le b.isLt h) (lt_of_lt_of_le b.isLt h)]
  · funext c
    have h1 := congrFun (init_zGM mat tr σ φ θ e) (Fin.castLE h c)
    simp only [Fin.init] at h1
    exact h1

lemma contAt_restP {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {k : ℕ} {θ : ParG (k + 1)}
    (hC : ContAt mat tr σ φ (k + 1) θ) : ContAt mat tr σ φ k (restP θ) := by
  intro a ha
  have h := hC a (ha.trans (Nat.lt_succ_self k))
  refine ⟨h.1, ae_of_ae_init (P := fun η =>
    ContinuousAt (stacked (φ a)) (ptAtA mat tr σ φ (restP θ) a ha.le η)) ?_⟩
  filter_upwards [h.2] with e he
  rwa [ptAtA_restP mat tr σ θ a ha.le e] at he

/-- The point at which φ_a is evaluated on the stage-k row map with parameters θ (a ≤ k), piecewise form. -/
def ptAt (eφ : (a : ℕ) → PExpr (a + a)) {k : ℕ} (θ : ParG k) (a : ℕ) (h : a ≤ k) (e : Fin k → ℝ) :
    Fin (a + a) → ℝ :=
  Fin.append (fun b : Fin a => pg θ 4 b b) (fun c : Fin a => zG mat tr σ (pwFun eφ) k θ e (Fin.castLE h c))

/-- The kinks of the inputs of the first k instructions have no atom on the stage-k row map at θ. -/
def KinkAt (eφ : (a : ℕ) → PExpr (a + a)) (k : ℕ) (θ : ParG k) : Prop :=
  ∀ a (h : a < k), (eφ a).NoKinkAtom (stdPi k) (ptAt mat tr σ eφ θ a h.le)

lemma measurable_ptAt {eφ : (a : ℕ) → PExpr (a + a)} (hφ : PWF eφ) {k : ℕ} (θ : ParG k) (a : ℕ) (h : a ≤ k) :
    Measurable (ptAt mat tr σ eφ θ a h) := by
  refine (continuous_append_right _).measurable.comp (measurable_pi_iff.2 fun c => ?_)
  exact measurable_stG mat tr σ (pwFun eφ) (measurable_pwFun hφ) k θ _ 0

lemma ptAt_restP {eφ : (a : ℕ) → PExpr (a + a)} {k : ℕ} (θ : ParG (k + 1)) (a : ℕ) (h : a ≤ k)
    (e : Fin (k + 1) → ℝ) :
    ptAt mat tr σ eφ θ a (h.trans (Nat.le_succ k)) e = ptAt mat tr σ eφ (restP θ) a h (Fin.init e) :=
  ptAtA_restP (φ := pwFun eφ) mat tr σ θ a h e

/-! ### The row map is locally regular -/

section Generic

variable {Θ : Type*} [SeminormedAddCommGroup Θ] {m : ℕ} {θ₀ : Θ}

lemma locReg_eg (s : ℕ) : LocReg (Θ := Θ) (fun _ (e : Fin m → ℝ) => eg e s) θ₀ :=
  LocReg.of_locPL (Programs.locPL_eg s)

lemma locReg_sg {k : ℕ} {S : Θ → (Fin m → ℝ) → Fin k → Fin 2 → ℝ} (hS : ∀ s q, LocReg (fun θ e => S θ e s q) θ₀)
    (q : Fin 2) (t : ℕ) : LocReg (fun θ e => sg (S θ e) q t) θ₀ := by
  by_cases ht : t < k
  · refine LocReg.congr (fun θ e => ?_) (hS ⟨t, ht⟩ q)
    simp only [sg, dif_pos ht]
  · refine LocReg.congr (fun θ e => ?_) (LocReg.const (Θ := Θ) (K := m) (θ₀ := θ₀) 0)
    simp only [sg, dif_neg ht]

variable {k k' : ℕ} {P : Θ → ParG k'} (hP : ∀ q s t, LocReg (fun θ (_ : Fin m → ℝ) => pg (P θ) q s t) θ₀)
  {S : Θ → (Fin m → ℝ) → Fin k → Fin 2 → ℝ} (hS : ∀ s q, LocReg (fun θ e => S θ e s q) θ₀)
  {ev : Θ → (Fin m → ℝ) → ℕ → ℝ} (hev : ∀ s, LocReg (fun θ e => ev θ e s) θ₀)
include hP hS hev

lemma locReg_aRow (s : ℕ) : LocReg (fun θ e => aRow mat tr (P θ) (S θ e) (ev θ e) s) θ₀ := by
  unfold aRow
  refine (hev s).sub (LocReg.finset_sum (F := fun (t : Fin s) θ e => if cls mat tr t = oppClass mat tr s then
    pg (P θ) 1 s t * sg (S θ e) 1 t else 0) _ fun t _ => ?_)
  exact LocReg.ite_const _ ((hP 1 s t).mul (locReg_sg hS 1 t))

lemma locReg_gamRow (s : ℕ) : LocReg (fun θ e => gamRow mat tr (P θ) (S θ e) (ev θ e) s) θ₀ := by
  unfold gamRow
  refine (hP 3 s s).mul (((hP 0 s s).mul (locReg_aRow mat tr hP hS hev s)).add
    (LocReg.finset_sum (F := fun (t : Fin s) θ e => if cls mat tr t = oppClass mat tr s then
      pg (P θ) 2 s t * sg (S θ e) 1 t else 0) _ fun t _ => ?_))
  exact LocReg.ite_const _ ((hP 2 s t).mul (locReg_sg hS 1 t))

end Generic

section Row

variable {Θ : Type*} [SeminormedAddCommGroup Θ] {m : ℕ} {θ₀ : Θ}

/-- The inputs are LocReg when φ_a is jointly Borel, polynomially bounded and a.e. continuous at θ₀. -/
lemma locReg_inpA {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (hφ : ∀ a, Measurable (stacked (φ a)))
    {k k' : ℕ} {P : Θ → ParG k'} (hP : ∀ q s t, LocReg (fun θ (_ : Fin m → ℝ) => pg (P θ) q s t) θ₀)
    {u : Θ → (Fin m → ℝ) → Fin k → ℝ} (hu : ∀ j, LocReg (fun θ e => u θ e j) θ₀) (a : ℕ)
    (hreg : ∀ h : a ≤ k, RegAt (stacked (φ a))
      (fun e => Fin.append (fun b : Fin a => pg (P θ₀) 4 b b) (fun c : Fin a => u θ₀ e (Fin.castLE h c)))) :
    LocReg (fun θ e => inpM σ φ (P θ) k a (u θ e)) θ₀ := by
  by_cases h : a ≤ k
  · have hF : ∀ j : Fin (a + a), LocReg (fun θ e => (Fin.append (fun b : Fin a => pg (P θ) 4 b b)
        (fun c : Fin a => u θ e (Fin.castLE h c)) : Fin (a + a) → ℝ) j) θ₀ := by
      intro j
      refine Fin.addCases (fun b => ?_) (fun c => ?_) j
      · simp only [Fin.append_left]
        exact hP 4 b b
      · simp only [Fin.append_right]
        exact hu _
    obtain ⟨⟨_, _, _, hgb⟩, hc⟩ := hreg h
    have hE := LocReg.comp_cont (hφ a) hgb hF hc
    refine LocReg.congr (fun θ e => ?_) ((LocReg.const (σ a)).mul hE)
    simp only [inpM, dif_pos h]
    exact congrArg (σ a * ·) (stacked_append (φ a) _ _)
  · refine LocReg.congr (fun θ e => ?_) (LocReg.const (Θ := Θ) (K := m) (θ₀ := θ₀) 0)
    simp only [inpM, dif_neg h]

lemma locReg_newGM {k : ℕ} {P : Θ → ParG (k + 1)} (hP : ∀ q s t, LocReg (fun θ (_ : Fin m → ℝ) => pg (P θ) q s t) θ₀)
    {S : Θ → (Fin m → ℝ) → Fin k → Fin 2 → ℝ} (hS : ∀ s q, LocReg (fun θ e => S θ e s q) θ₀)
    {ev : Θ → (Fin m → ℝ) → ℕ → ℝ} (hev : ∀ s, LocReg (fun θ e => ev θ e s) θ₀) :
    LocReg (fun θ e => newG mat tr (P θ) (S θ e) (ev θ e)) θ₀ := by
  unfold newG
  refine ((LocReg.finset_sum (F := fun (s : Fin k) θ e => if cls mat tr s = cls mat tr k then
    pg (P θ) 0 k s * gamRow mat tr (P θ) (S θ e) (ev θ e) s else 0) _ fun s _ => ?_).add
    ((hP 0 k k).mul (locReg_aRow mat tr hP hS hev k))).add
    (LocReg.finset_sum (F := fun (t : Fin k) θ e => if cls mat tr t = oppClass mat tr k then
      pg (P θ) 2 k t * sg (S θ e) 1 t else 0) _ fun t _ => ?_)
  · exact LocReg.ite_const _ ((hP 0 k s).mul (locReg_gamRow mat tr hP hS hev s))
  · exact LocReg.ite_const _ ((hP 2 k t).mul (locReg_sg hS 1 t))

lemma locReg_newDA {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (hφ : ∀ a, Measurable (stacked (φ a)))
    {k : ℕ} {P : Θ → ParG (k + 1)} (hP : ∀ q s t, LocReg (fun θ (_ : Fin m → ℝ) => pg (P θ) q s t) θ₀)
    {S : Θ → (Fin m → ℝ) → Fin k → Fin 2 → ℝ} (hS : ∀ s q, LocReg (fun θ e => S θ e s q) θ₀)
    (hreg : RegAt (stacked (φ k))
      (fun e => Fin.append (fun b : Fin k => pg (P θ₀) 4 b b) (fun c : Fin k => S θ₀ e c 0))) :
    LocReg (fun θ e => newD mat tr σ φ (P θ) (S θ e)) θ₀ := by
  unfold newD
  refine (hP 3 k k).mul ((locReg_inpA σ hφ hP (u := fun θ e j => S θ e j 0) (fun j => hS j 0) k
    (fun _ => by simpa using hreg)).sub
    (LocReg.finset_sum (F := fun (u : Fin k) θ e => if cls mat tr u = cls mat tr k then
      pg (P θ) 0 k u * sg (S θ e) 1 u else 0) _ fun u _ => ?_))
  exact LocReg.ite_const _ ((hP 0 k u).mul (locReg_sg hS 1 u))

end Row

lemma locReg_pgM {k m : ℕ} (θ₀ : ParG k) (q : Fin 5) (s t : ℕ) :
    LocReg (K := m) (fun (θ : ParG k) _ => pg θ q s t) θ₀ :=
  LocReg.param (pg_lipM q s t)

/-- **Every coordinate of the row map is LocReg** at θ₀ when every φ_a is jointly Borel and the first k inputs
    satisfy `ContAt` at θ₀. -/
theorem locReg_stGA {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (hφ : ∀ a, Measurable (stacked (φ a))) :
    ∀ (k : ℕ) (θ₀ : ParG k), ContAt mat tr σ φ k θ₀ → ∀ (s : Fin k) (q : Fin 2),
      LocReg (fun θ e => stG mat tr σ φ k θ e s q) θ₀
  | 0, _, _, s, _ => s.elim0
  | k + 1, θ₀, hC, s, q => by
      have hS : ∀ (s : Fin k) (q : Fin 2), LocReg (fun (θ : ParG (k + 1)) (e : Fin (k + 1) → ℝ) =>
          stG mat tr σ φ k (restP θ) (Fin.init e) s q) θ₀ := fun s q =>
        (locReg_stGA hφ k (restP θ₀) (contAt_restP mat tr σ hC) s q).comp_map (g := restP) rfl restP_lipM
          (r := fun (e : Fin (k + 1) → ℝ) => Fin.init e) (Programs.measurable_init k)
          (fun a => Programs.norm_init_le a) (Programs.stdPi_map_init k)
      have hP := fun q s t => locReg_pgM (m := k + 1) θ₀ q s t
      refine Fin.lastCases ?_ (fun s' => ?_) s
      · have hG := locReg_newGM mat tr (P := id) hP hS (ev := fun _ e => eg e) (fun s => locReg_eg s)
        have hreg : RegAt (stacked (φ k)) (fun e => Fin.append (fun b : Fin k => pg (id θ₀) 4 b b)
            (fun c : Fin k => stG mat tr σ φ k (restP θ₀) (Fin.init e) c 0)) := by
          have h := hC k (Nat.lt_succ_self k)
          have e : ptAtA mat tr σ φ θ₀ k (Nat.lt_succ_self k).le = fun e => Fin.append
              (fun b : Fin k => pg (id θ₀) 4 b b)
              (fun c : Fin k => stG mat tr σ φ k (restP θ₀) (Fin.init e) c 0) := by
            funext e
            rw [ptAtA_restP mat tr σ θ₀ k le_rfl e]
            unfold ptAtA
            congr 1
            · funext b
              rw [pg_restP θ₀ 4 b.isLt b.isLt]
              rfl
          rwa [e] at h
        have hD := locReg_newDA mat tr σ hφ (P := id) hP hS hreg
        refine LocReg.congr (fun θ e => ?_) (LocReg.ite_const (q = 0) hG |>.add (LocReg.ite_const (q = 1) hD))
        show _ = stG mat tr σ φ (k + 1) θ e (Fin.last k) q
        simp only [stG, Fin.snoc_last, id]
        fin_cases q <;> simp
      · refine LocReg.congr (fun θ e => ?_) (hS s' q)
        simp only [stG, Fin.snoc_castSucc]

/-- The inputs of the row map are LocReg (a ≤ k), given `ContAt` and `RegAt` for φ_a on stage-k rows. -/
lemma locReg_inp_zGA {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (hφ : ∀ a, Measurable (stacked (φ a)))
    {k : ℕ} (θ₀ : ParG k) (hC : ContAt mat tr σ φ k θ₀) (a : ℕ)
    (ha : ∀ h : a ≤ k, RegAt (stacked (φ a)) (ptAtA mat tr σ φ θ₀ a h)) :
    LocReg (fun θ e => inpM σ φ θ k a (zG mat tr σ φ k θ e)) θ₀ :=
  locReg_inpA σ hφ (P := id) (fun q s t => locReg_pgM θ₀ q s t)
    (u := fun θ e j => stG mat tr σ φ k θ e j 0) (fun j => locReg_stGA mat tr σ hφ k θ₀ hC j 0) a ha

/-- A class-𝒜 function of (stored moments, G-var coordinates) of the row map is LocReg. -/
lemma locReg_mom_zGA {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
    (hφ : ∀ a, Measurable (stacked (φ a))) (hψ : ∀ b, Measurable (stacked (ψ b))) {k : ℕ} (θ₀ : ParG k)
    (hC : ContAt mat tr σ φ k θ₀)
    (hreg : RegAt (stacked (ψ k)) (fun e => Fin.append (fun b : Fin k => pg θ₀ 4 b b) (zG mat tr σ φ k θ₀ e))) :
    LocReg (fun θ e => ψ k (fun b : Fin k => pg θ 4 b b) (zG mat tr σ φ k θ e)) θ₀ := by
  have h := locReg_inpA (fun _ => 1) hψ (P := id) (fun q s t => locReg_pgM θ₀ q s t)
    (u := fun θ e j => stG mat tr σ φ k θ e j 0) (fun j => locReg_stGA mat tr σ hφ k θ₀ hC j 0) k
    (fun _ => by
      simp only [Fin.castLE_refl]
      exact hreg)
  refine LocReg.congr (fun θ e => ?_) h
  simp only [inpM, dif_pos le_rfl, one_mul, id]
  rfl

/-- **Every coordinate of the row map is LocReg** at θ₀ when the kinks of the inputs of the first k instructions
    have no atom on the stage-k row map at θ₀ (piecewise corollary of `locReg_stGA`). -/
theorem locReg_stGM {eφ : (a : ℕ) → PExpr (a + a)} (hφ : PWF eφ) :
    ∀ (k : ℕ) (θ₀ : ParG k), KinkAt mat tr σ eφ k θ₀ → ∀ (s : Fin k) (q : Fin 2),
      LocReg (fun θ e => stG mat tr σ (pwFun eφ) k θ e s q) θ₀ :=
  fun k θ₀ hK => locReg_stGA mat tr σ
    (fun a => by
      rw [stacked_pwFun]
      exact PExpr.measurable_eval (eφ a) (hφ a))
    k θ₀
    (fun a ha => by
      rw [stacked_pwFun]
      exact PExpr.regAt_eval (eφ a) (hφ a) (hK a ha))

end TensorEngine.Programs.GenX.NonSmooth
