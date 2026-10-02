/- Programs with piecewise nonlinearities, part (II): every coordinate of the row map is locally regular
   (`locReg_stGM`) when the kinks of the inputs of the earlier instructions have no atom at the base point
   (`KinkAt`). (Copy of `General/X/MRowLoc.lean` with LocReg in place of LocPL; the copy can be removed by
   deriving the moment master theorem from the piecewise one, since every LocPL function is LocReg.) -/
import TensorEngine.Proofs.Programs.NonSmooth.RegLLN
import TensorEngine.Proofs.Programs.NonSmooth.NoAtom

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (eφ : (a : ℕ) → PExpr (a + a))

/-! ### Measurability -/

lemma continuous_append_right {a : ℕ} (m : Fin a → ℝ) : Continuous fun u : Fin a → ℝ => (Fin.append m u : Fin (a + a) → ℝ) := by
  refine continuous_pi fun i => ?_
  refine Fin.addCases (fun b => ?_) (fun c => ?_) i
  · simp only [Fin.append_left]
    exact continuous_const
  · simp only [Fin.append_right]
    exact continuous_apply c

lemma continuous_append {a : ℕ} :
    Continuous fun p : (Fin a → ℝ) × (Fin a → ℝ) => (Fin.append p.1 p.2 : Fin (a + a) → ℝ) := by
  refine continuous_pi fun i => ?_
  refine Fin.addCases (fun b => ?_) (fun c => ?_) i
  · simp only [Fin.append_left]
    exact (continuous_apply b).comp continuous_fst
  · simp only [Fin.append_right]
    exact (continuous_apply c).comp continuous_snd

variable {eφ}

lemma measurable_pwFun (hφ : PWF eφ) (a : ℕ) (m : Fin a → ℝ) : Measurable (pwFun eφ a m) :=
  (PExpr.measurable_eval (eφ a) (hφ a)).comp (continuous_append_right m).measurable

lemma measurable_pwFun_joint (hφ : PWF eφ) (a : ℕ) :
    Measurable fun p : (Fin a → ℝ) × (Fin a → ℝ) => pwFun eφ a p.1 p.2 :=
  (PExpr.measurable_eval (eφ a) (hφ a)).comp continuous_append.measurable

variable (eφ)

/-- The point at which φ_a is evaluated on the stage-k row map with parameters θ (a ≤ k): (stored moments
    m_(<a); G-vars g^0, ..., g^(a-1)). -/
def ptAt {k : ℕ} (θ : ParG k) (a : ℕ) (h : a ≤ k) (e : Fin k → ℝ) : Fin (a + a) → ℝ :=
  Fin.append (fun b : Fin a => pg θ 4 b b) (fun c : Fin a => zG mat tr σ (pwFun eφ) k θ e (Fin.castLE h c))

/-- The kinks of the inputs of the first k instructions have no atom on the stage-k row map at θ. -/
def KinkAt (k : ℕ) (θ : ParG k) : Prop :=
  ∀ a (h : a < k), (eφ a).NoKinkAtom (stdPi k) (ptAt mat tr σ eφ θ a h.le)

variable {eφ}

lemma measurable_ptAt (hφ : PWF eφ) {k : ℕ} (θ : ParG k) (a : ℕ) (h : a ≤ k) :
    Measurable (ptAt mat tr σ eφ θ a h) := by
  refine (continuous_append_right _).measurable.comp (measurable_pi_iff.2 fun c => ?_)
  exact measurable_stG mat tr σ (pwFun eφ) (measurable_pwFun hφ) k θ _ 0

/-- Stage restriction of the evaluation point. -/
lemma ptAt_restP {k : ℕ} (θ : ParG (k + 1)) (a : ℕ) (h : a ≤ k) (e : Fin (k + 1) → ℝ) :
    ptAt mat tr σ eφ θ a (h.trans (Nat.le_succ k)) e = ptAt mat tr σ eφ (restP θ) a h (Fin.init e) := by
  unfold ptAt
  congr 1
  · funext b
    rw [pg_restP θ 4 (lt_of_lt_of_le b.isLt h) (lt_of_lt_of_le b.isLt h)]
  · funext c
    have h1 := congrFun (init_zGM mat tr σ (pwFun eφ) θ e) (Fin.castLE h c)
    simp only [Fin.init] at h1
    exact h1

lemma kinkAt_restP (hφ : PWF eφ) {k : ℕ} {θ : ParG (k + 1)} (hK : KinkAt mat tr σ eφ (k + 1) θ) :
    KinkAt mat tr σ eφ k (restP θ) := by
  intro a ha
  have h := hK a (ha.trans (Nat.lt_succ_self k))
  have e : ptAt mat tr σ eφ θ a (ha.trans (Nat.lt_succ_self k)).le
      = ptAt mat tr σ eφ (restP θ) a ha.le ∘ fun e => Fin.init e := funext fun e => ptAt_restP mat tr σ θ a ha.le e
  rw [e] at h
  exact (PExpr.noKinkAtom_comp (Programs.measurable_init k) (Programs.stdPi_map_init k)
    (measurable_ptAt mat tr σ hφ _ a ha.le) (eφ a) (hφ a)).1 h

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

/-- The inputs are LocReg when the kinks of φ_a have no atom at θ₀. -/
lemma locReg_inpM (hφ : PWF eφ) {k k' : ℕ} {P : Θ → ParG k'}
    (hP : ∀ q s t, LocReg (fun θ (_ : Fin m → ℝ) => pg (P θ) q s t) θ₀)
    {u : Θ → (Fin m → ℝ) → Fin k → ℝ} (hu : ∀ j, LocReg (fun θ e => u θ e j) θ₀) (a : ℕ)
    (hk : ∀ h : a ≤ k, (eφ a).NoKinkAtom (stdPi m)
      (fun e => Fin.append (fun b : Fin a => pg (P θ₀) 4 b b) (fun c : Fin a => u θ₀ e (Fin.castLE h c)))) :
    LocReg (fun θ e => inpM σ (pwFun eφ) (P θ) k a (u θ e)) θ₀ := by
  by_cases h : a ≤ k
  · have hF : ∀ j : Fin (a + a), LocReg (fun θ e => (Fin.append (fun b : Fin a => pg (P θ) 4 b b)
        (fun c : Fin a => u θ e (Fin.castLE h c)) : Fin (a + a) → ℝ) j) θ₀ := by
      intro j
      refine Fin.addCases (fun b => ?_) (fun c => ?_) j
      · simp only [Fin.append_left]
        exact hP 4 b b
      · simp only [Fin.append_right]
        exact hu _
    have hE := LocReg.eval hF (eφ a) (hφ a) (hk h)
    refine LocReg.congr (fun θ e => ?_) ((LocReg.const (σ a)).mul hE)
    simp only [inpM, dif_pos h, pwFun]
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

lemma locReg_newDM (hφ : PWF eφ) {k : ℕ} {P : Θ → ParG (k + 1)}
    (hP : ∀ q s t, LocReg (fun θ (_ : Fin m → ℝ) => pg (P θ) q s t) θ₀)
    {S : Θ → (Fin m → ℝ) → Fin k → Fin 2 → ℝ} (hS : ∀ s q, LocReg (fun θ e => S θ e s q) θ₀)
    (hk : (eφ k).NoKinkAtom (stdPi m)
      (fun e => Fin.append (fun b : Fin k => pg (P θ₀) 4 b b) (fun c : Fin k => S θ₀ e c 0))) :
    LocReg (fun θ e => newD mat tr σ (pwFun eφ) (P θ) (S θ e)) θ₀ := by
  unfold newD
  refine (hP 3 k k).mul ((locReg_inpM σ hφ hP (u := fun θ e j => S θ e j 0) (fun j => hS j 0) k
    (fun h => by simpa using hk)).sub
    (LocReg.finset_sum (F := fun (u : Fin k) θ e => if cls mat tr u = cls mat tr k then
      pg (P θ) 0 k u * sg (S θ e) 1 u else 0) _ fun u _ => ?_))
  exact LocReg.ite_const _ ((hP 0 k u).mul (locReg_sg hS 1 u))

end Row

lemma locReg_pgM {k m : ℕ} (θ₀ : ParG k) (q : Fin 5) (s t : ℕ) :
    LocReg (K := m) (fun (θ : ParG k) _ => pg θ q s t) θ₀ :=
  LocReg.param (pg_lipM q s t)

/-- **Every coordinate of the row map is LocReg** at θ₀ when the kinks of the inputs of the first k instructions
    have no atom on the stage-k row map at θ₀. -/
theorem locReg_stGM (hφ : PWF eφ) :
    ∀ (k : ℕ) (θ₀ : ParG k), KinkAt mat tr σ eφ k θ₀ → ∀ (s : Fin k) (q : Fin 2),
      LocReg (fun θ e => stG mat tr σ (pwFun eφ) k θ e s q) θ₀
  | 0, _, _, s, _ => s.elim0
  | k + 1, θ₀, hK, s, q => by
      have hS : ∀ (s : Fin k) (q : Fin 2), LocReg (fun (θ : ParG (k + 1)) (e : Fin (k + 1) → ℝ) =>
          stG mat tr σ (pwFun eφ) k (restP θ) (Fin.init e) s q) θ₀ := fun s q =>
        (locReg_stGM hφ k (restP θ₀) (kinkAt_restP mat tr σ hφ hK) s q).comp_map (g := restP) rfl restP_lipM
          (r := fun (e : Fin (k + 1) → ℝ) => Fin.init e) (Programs.measurable_init k)
          (fun a => Programs.norm_init_le a) (Programs.stdPi_map_init k)
      have hP := fun q s t => locReg_pgM (m := k + 1) θ₀ q s t
      refine Fin.lastCases ?_ (fun s' => ?_) s
      · have hG := locReg_newGM mat tr (P := id) hP hS (ev := fun _ e => eg e) (fun s => locReg_eg s)
        have hk : (eφ k).NoKinkAtom (stdPi (k + 1)) (fun e => Fin.append (fun b : Fin k => pg (id θ₀) 4 b b)
            (fun c : Fin k => stG mat tr σ (pwFun eφ) k (restP θ₀) (Fin.init e) c 0)) := by
          have h := hK k (Nat.lt_succ_self k)
          have e : ptAt mat tr σ eφ θ₀ k (Nat.lt_succ_self k).le = fun e => Fin.append
              (fun b : Fin k => pg (id θ₀) 4 b b) (fun c : Fin k => stG mat tr σ (pwFun eφ) k (restP θ₀) (Fin.init e) c 0) := by
            funext e
            rw [ptAt_restP mat tr σ θ₀ k le_rfl e]
            unfold ptAt
            congr 1
            · funext b
              rw [pg_restP θ₀ 4 b.isLt b.isLt]
              rfl
          rwa [e] at h
        have hD := locReg_newDM mat tr σ hφ (P := id) hP hS hk
        refine LocReg.congr (fun θ e => ?_) (LocReg.ite_const (q = 0) hG |>.add (LocReg.ite_const (q = 1) hD))
        show _ = stG mat tr σ (pwFun eφ) (k + 1) θ e (Fin.last k) q
        simp only [stG, Fin.snoc_last, id]
        fin_cases q <;> simp
      · refine LocReg.congr (fun θ e => ?_) (hS s' q)
        simp only [stG, Fin.snoc_castSucc]

/-- A pseudo-Lipschitz function of the G-var coordinates of the row map is LocReg. -/
lemma locReg_comp_zGM (hφ : PWF eφ) {k : ℕ} (θ₀ : ParG k) (hK : KinkAt mat tr σ eφ k θ₀)
    {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) :
    LocReg (fun θ e => f (zG mat tr σ (pwFun eφ) k θ e)) θ₀ :=
  LocReg.comp_pl hf (F := fun j θ e => stG mat tr σ (pwFun eφ) k θ e j 0) fun j =>
    locReg_stGM mat tr σ hφ k θ₀ hK j 0

/-- The inputs of the row map are LocReg (a ≤ k), given the kink condition of φ_a on stage-k rows. -/
lemma locReg_inp_zGM (hφ : PWF eφ) {k : ℕ} (θ₀ : ParG k) (hK : KinkAt mat tr σ eφ k θ₀) (a : ℕ)
    (ha : ∀ h : a ≤ k, (eφ a).NoKinkAtom (stdPi k) (ptAt mat tr σ eφ θ₀ a h)) :
    LocReg (fun θ e => inpM σ (pwFun eφ) θ k a (zG mat tr σ (pwFun eφ) k θ e)) θ₀ :=
  locReg_inpM σ hφ (P := id) (fun q s t => locReg_pgM θ₀ q s t)
    (u := fun θ e j => stG mat tr σ (pwFun eφ) k θ e j 0) (fun j => locReg_stGM mat tr σ hφ k θ₀ hK j 0) a ha

/-- A piecewise function of (stored moments, G-var coordinates) of the row map is LocReg when its kinks have no
    atom. -/
lemma locReg_mom_zGM (hφ : PWF eφ) {eψ : (a : ℕ) → PExpr (a + a)} (hψ : PWF eψ) {k : ℕ} (θ₀ : ParG k)
    (hK : KinkAt mat tr σ eφ k θ₀)
    (hk : (eψ k).NoKinkAtom (stdPi k)
      (fun e => Fin.append (fun b : Fin k => pg θ₀ 4 b b) (zG mat tr σ (pwFun eφ) k θ₀ e))) :
    LocReg (fun θ e => pwFun eψ k (fun b : Fin k => pg θ 4 b b) (zG mat tr σ (pwFun eφ) k θ e)) θ₀ := by
  have h := locReg_inpM (fun _ => 1) (eφ := eψ) hψ (P := id) (fun q s t => locReg_pgM θ₀ q s t)
    (u := fun θ e j => stG mat tr σ (pwFun eφ) k θ e j 0) (fun j => locReg_stGM mat tr σ hφ k θ₀ hK j 0) k
    (fun h => by simp only [Fin.castLE_refl]; exact hk)
  refine LocReg.congr (fun θ e => ?_) h
  simp only [inpM, dif_pos le_rfl, one_mul, id]
  rfl

end TensorEngine.Programs.GenX.NonSmooth
