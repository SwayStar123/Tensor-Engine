/- The limit outer functions of the AdamNet program: consistency and existence.

   For limit outer functions Of, the ideal program (`idealPhi`, `idealPsi`) has the NETSOR⊤+ limit parameters
   `thStar`, limit G-var row `uStar ξ` (ξ ~ N(0, I_K)), stored limit moments `mStar` and limit events `zStar ξ`. Of is
   CONSISTENT when, for every use of a matrix k by an instruction a, Of a k t of the own factors x is the limit of the
   outer average of that use: E Q_t(x, oRow ξ) (`Form`). A consistent family of Lipschitz outer functions exists
   (`consistent_star`, `outerPL_star`): `Ostar` is defined by recursion over the slot index (`EventRec.star`), each
   function from the limit of the program whose earlier functions are already defined (`star_fam`, from
   `GenX.thetaStarG_congr`, `GenX.zG_lt_congr`). Its kernel Q_t = `oQ` is `Outer.Regular` (`oQ_regular`). -/
import TensorEngine.Proofs.AdamNet.IdealPW
import TensorEngine.Proofs.Programs.InProb.Outer
import TensorEngine.Proofs.Programs.Outer.Regular
import TensorEngine.Proofs.Programs.Adam.OuterRec
import TensorEngine.Proofs.Programs.Adam.ThetaCongr

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX
open Limits (PseudoLipschitz)

/-! ### The outer kernel is regular -/

section Kernel

lemma norm_prod_le {t D : ℕ} (a b : Fin t → Fin D) (u u' w w' : Fin D → ℝ) :
    ‖(fun s => u (a s) * w (b s)) - (fun s => u' (a s) * w' (b s))‖ ≤ ‖u - u'‖ * ‖w‖ + ‖u'‖ * ‖w - w'‖ := by
  have h1 := Outer.norm_prod_sub_le a b u u' w
  have h2 := Outer.norm_prod_sub_le' a b u' w w'
  have h3 := norm_sub_le_norm_sub_add_norm_sub (fun s => u (a s) * w (b s)) (fun s => u' (a s) * w (b s))
    (fun s => u' (a s) * w' (b s))
  linarith

lemma adam_lipT {t D : ℕ} (U : (Fin t → ℝ) → ℝ) {BU LU : ℝ} (hLU : 0 ≤ LU) (hBU : 0 ≤ BU)
    (hUB : ∀ x, |U x| ≤ BU) (hUL : ∀ x y, |U x - U y| ≤ LU * ‖x - y‖) (a b : Fin t → Fin D) (cc : Fin D) :
    InProb.OuterLipT (fun u w => U (fun s => u (a s) * w (b s)) * w cc) LU BU := by
  intro u u' w w'
  have hwc : |w cc| ≤ ‖w‖ := by rw [← Real.norm_eq_abs]; exact norm_le_pi_norm w cc
  have hdc : |w cc - w' cc| ≤ ‖w - w'‖ := by
    rw [← Real.norm_eq_abs, ← Pi.sub_apply]; exact norm_le_pi_norm (w - w') cc
  have hsplit : U (fun s => u (a s) * w (b s)) * w cc - U (fun s => u' (a s) * w' (b s)) * w' cc
      = (U (fun s => u (a s) * w (b s)) - U (fun s => u' (a s) * w' (b s))) * w cc
        + U (fun s => u' (a s) * w' (b s)) * (w cc - w' cc) := by ring
  have h1 := (hUL _ _).trans (mul_le_mul_of_nonneg_left (norm_prod_le a b u u' w w') hLU)
  rw [hsplit]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_mul]
  have hn := norm_nonneg w
  calc _ ≤ LU * (‖u - u'‖ * ‖w‖ + ‖u'‖ * ‖w - w'‖) * ‖w‖ + BU * ‖w - w'‖ :=
        add_le_add (mul_le_mul h1 hwc (abs_nonneg _) (by positivity)) (mul_le_mul (hUB _) hdc (abs_nonneg _) hBU)
    _ = _ := by ring

/-- The accumulated Adam update of an entry whose step-r gradient is Σ_p g (r, p), g flattened by `finProdFinEquiv`. -/
def accSum (c : AdamMlp.Cfg) (t P : ℕ) (g : Fin (t * P) → ℝ) : ℝ :=
  accUpd c t fun r => if h : r < t then ∑ p : Fin P, g (finProdFinEquiv (⟨r, h⟩, p)) else 0

lemma accSum_bound {c : AdamMlp.Cfg} (hb2 : 0 < c.β₂) (hb2' : c.β₂ < 1) (hε : 0 < c.ε) (t P : ℕ) :
    ∃ B, 0 ≤ B ∧ ∀ g, |accSum c t P g| ≤ B := by
  choose B hB0 hB using fun s : ℕ => AdamMlp.adS_bound hb2 hb2' hε (c := c) (s + 1)
  refine ⟨∑ s : Fin t, B s, sum_nonneg fun s _ => hB0 s, fun g => ?_⟩
  unfold accSum accUpd
  exact (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun s _ => hB s _)

/-- The step sums of the first s + 1 steps move by at most P times the sup norm of the flattened products. -/
lemma norm_stepSum_sub_le {t P : ℕ} (s : Fin t) (g g' : Fin (t * P) → ℝ) :
    ‖(fun r : Fin (s + 1) => ∑ p : Fin P, g (finProdFinEquiv (⟨r, by omega⟩, p))) -
      (fun r : Fin (s + 1) => ∑ p : Fin P, g' (finProdFinEquiv (⟨r, by omega⟩, p)))‖ ≤ P * ‖g - g'‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun r => ?_
  rw [Pi.sub_apply, ← sum_sub_distrib, Real.norm_eq_abs]
  refine (abs_sum_le_sum_abs _ _).trans ?_
  calc ∑ p : Fin P, |g (finProdFinEquiv (⟨r, by omega⟩, p)) - g' (finProdFinEquiv (⟨r, by omega⟩, p))|
      ≤ ∑ _p : Fin P, ‖g - g'‖ := sum_le_sum fun p _ => by
        rw [← Real.norm_eq_abs, ← Pi.sub_apply]
        exact norm_le_pi_norm (g - g') _
    _ = P * ‖g - g'‖ := by simp

lemma accSum_lip {c : AdamMlp.Cfg} (hb2 : 0 < c.β₂) (hb2' : c.β₂ < 1) (hε : 0 < c.ε) (t P : ℕ) :
    ∃ L, 0 ≤ L ∧ ∀ g g', |accSum c t P g - accSum c t P g'| ≤ L * ‖g - g'‖ := by
  choose L hL0 hL using fun s : ℕ => AdamMlp.adS_lip hb2 hb2' hε (c := c) (s + 1)
  refine ⟨∑ s : Fin t, L s * P, sum_nonneg fun s _ => mul_nonneg (hL0 s) (Nat.cast_nonneg P), fun g g' => ?_⟩
  unfold accSum accUpd
  rw [← sum_sub_distrib, sum_mul]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun s _ => (hL s _ _).trans ?_)
  have hr : ∀ r : Fin (s + 1), (r : ℕ) < t := fun r => by omega
  simp only [hr, ↓reduceDIte]
  rw [mul_assoc]
  exact mul_le_mul_of_nonneg_left (norm_stepSum_sub_le s g g') (hL0 s)

end Kernel

variable {Tag Mat Vec : Type} [Fintype Tag] (net : Net Tag Mat Vec) {ker : NonSmooth.PExpr 1 → Prop}

namespace Net

/-- **The outer kernel is a bounded Lipschitz Adam map of the products of the own and other factors, times the
    input**: of Lipschitz type (stability) and `Outer.Regular` (the limit law). -/
theorem oQ_regular (hreg : net.RegWith ker) (k : Mat) (t : ℕ) :
    (∃ L B, 0 ≤ L ∧ 0 ≤ B ∧ InProb.OuterLipT (net.oQ k t) L B) ∧ ∃ B L, 0 ≤ L ∧ Outer.Regular (net.oQ k t) B L := by
  obtain ⟨B, hB0, hB⟩ := accSum_bound (c := net.acfg (net.meps k)) hreg.β₂pos hreg.β₂lt (hreg.meps k) t (net.oP k)
  obtain ⟨L, hL0, hL⟩ := accSum_lip (c := net.acfg (net.meps k)) hreg.β₂pos hreg.β₂lt (hreg.meps k) t (net.oP k)
  have e : net.oQ k t = fun u w => accSum (net.acfg (net.meps k)) t (net.oP k)
      (fun s => u (Fin.castAdd 1 (Fin.castAdd (t * net.oP k) s)) * w (Fin.castAdd 1 (Fin.natAdd (t * net.oP k) s))) *
        w (iC t (net.oP k)) := rfl
  rw [e]
  exact ⟨⟨L, B, hL0, hB0, adam_lipT _ hL0 hB0 hB hL _ _ _⟩,
    ⟨B, L, hL0, Outer.elementwise_form_regular _ hL0 hB hL _ _ _⟩⟩

end Net

/-- A row of own factors x padded by zeros to a longer row. -/
def pad {m m' : ℕ} (x : Fin m → ℝ) : Fin m' → ℝ := fun c => if h : (c : ℕ) < m then x ⟨c, h⟩ else 0

lemma pad_pl {m m' : ℕ} (c : Fin m') : PseudoLipschitz (fun x : Fin m → ℝ => pad x c) 1 0 := by
  unfold pad
  by_cases hc : (c : ℕ) < m
  · simp only [hc, ↓reduceDIte]
    exact pseudoLipschitz_coord _
  · simp only [hc, ↓reduceDIte]
    intro u u'
    simp

variable [Fintype Vec] [Fintype Mat]

namespace Net

/-! ### The limit of the ideal program of a family -/

section Limit

variable (T : ℕ) (Of : net.OuterFns)

/-- The limit parameters of the ideal program. -/
def thStar : GenX.ParG (net.K T) :=
  GenX.thetaStarG (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T) (net.K T)

/-- The limit G-var row (by index) at the Gaussian row ξ. -/
def uStar (ξ : Fin (net.K T) → ℝ) : ℕ → ℝ :=
  eg (GenX.zG (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.K T) (net.thStar T Of) ξ)

/-- The stored limit moments (by index). -/
def mStar : ℕ → ℝ := fun b => GenX.pg (net.thStar T Of) 4 b b

/-- The limit events at ξ. -/
def zStar (ξ : Fin (net.K T) → ℝ) : ℕ → ℝ := net.idealZ Of (net.uStar T Of ξ) (net.mStar T Of)

/-- The limit of the outer average of a use of matrix k on e at step t, at the own factors x: E Q_t(x, oRow ξ). -/
def Form (k : Mat) (tr : Bool) (e : RE Tag Vec) (t : ℕ) (x : Fin (t * net.oP k) → ℝ) : ℝ :=
  Outer.outerLim (stdPi (net.K T)) (fun ξ => net.oRow k tr e t (net.uStar T Of ξ) (net.zStar T Of ξ)) (net.oQ k t)
    (pad x)

/-- The outer functions are consistent: each is the limit of the outer average of its use (`bwd`: transposed). -/
def Consistent : Prop := ∀ a k e tr, (net.ins a = .fwd k e ∧ tr = false ∨ net.ins a = .bwd k e ∧ tr = true) →
  ∀ t x, Of a k t x = net.Form T Of k tr e t x

variable {net T Of}

lemma pad_own {t P : ℕ} (x : Fin (t * P) → ℝ) (c : Fin (t * P)) :
    pad x (Fin.castAdd 1 (Fin.castAdd (t * P) c) : Fin (t * P + t * P + 1)) = x c := by
  simp [pad, c.isLt]

omit [Fintype Vec] [Fintype Mat] in
/-- Q_t reads the outer row through its own-factor coordinates only. -/
lemma oQ_congr (k : Mat) (t : ℕ) {x x' : Fin (t * net.oP k + t * net.oP k + 1) → ℝ}
    (h : ∀ r p, x (iA r p) = x' (iA r p)) (y : Fin (t * net.oP k + t * net.oP k + 1) → ℝ) :
    net.oQ k t x y = net.oQ k t x' y := by
  unfold oQ
  simp only [h]

/-- **The ideal event of a use is the limit of its outer average**, when the outer functions are consistent. -/
theorem idealZ_use (hcons : net.Consistent T Of) {a : Tag} {t : ℕ} {k : Mat} {e : RE Tag Vec} {tr : Bool}
    (h : net.ins a = .fwd k e ∧ tr = false ∨ net.ins a = .bwd k e ∧ tr = true) (u m : ℕ → ℝ) :
    net.idealZ Of u m (net.slot a t) = Outer.outerLim (stdPi (net.K T))
      (fun ξ => net.oRow k tr e t (net.uStar T Of ξ) (net.zStar T Of ξ)) (net.oQ k t)
      (net.oRow k tr e t u (net.idealZ Of u m)) := by
  have hz : ∀ i < net.slot a t, (fun j => if j < net.slot a t then net.idealZ Of u m j else 0) i =
      net.idealZ Of u m i := fun i hi => by simp only [hi, ↓reduceIte]
  have hc := hcons a k e tr h t
  rw [idealZ_unfold, evIdeal, lab_slot]
  simp only
  rcases h with ⟨hi, rfl⟩ | ⟨hi, rfl⟩
  all_goals
    rw [hi]
    simp only
    rw [ownRow_congr k _ e (fun _ _ => rfl) hz, hc, Form, Outer.outerLim, Outer.outerLim]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => oQ_congr k t (fun r p => ?_) _)
    exact pad_own _ _

end Limit

/-! ### Two families that agree on the uses below a slot -/

/-- Of and Of' agree on the uses at slots below E. -/
def FamAgree (E : ℕ) (Of Of' : net.OuterFns) : Prop := ∀ a k t, net.slot a t < E → Of a k t = Of' a k t

section Agree

variable {net} {E : ℕ} {Of Of' : net.OuterFns} (h : net.FamAgree E Of Of')
include h

omit [Fintype Mat] in
lemma idealZ_fam (u m : ℕ → ℝ) : ∀ j < E, net.idealZ Of u m j = net.idealZ Of' u m j := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
  intro hj
  rw [idealZ_eq, idealZ_eq]
  unfold evIdeal
  rcases hl : net.lab j with _ | ⟨a, t⟩
  · rfl
  · obtain rfl := slot_of_lab hl
    simp only
    rcases hi : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
    · simp only
      rw [h a k t hj]
      exact congrArg _ (ownRow_congr k false e (fun _ _ => rfl) fun i hi' => ih i hi' (hi'.trans hj))
    · simp only
      rw [h a k t hj]
      exact congrArg _ (ownRow_congr k true e (fun _ _ => rfl) fun i hi' => ih i hi' (hi'.trans hj))
    · rfl
    · rfl

variable (hwf : net.WF)
include hwf

omit [Fintype Mat] in
lemma idealPhi_fam : ∀ j ≤ E, net.idealPhi Of j = net.idealPhi Of' j := by
  intro j hj
  funext m u
  exact phiR_congr hwf (fun _ _ => rfl) fun e he => idealZ_fam h _ _ e (by omega)

omit [Fintype Mat] in
lemma idealPsi_fam : ∀ j ≤ E, net.idealPsi Of j = net.idealPsi Of' j := by
  intro j hj
  funext m u
  exact psiR_congr hwf (fun _ _ => rfl) fun e he => idealZ_fam h _ _ e (by omega)

variable (T : ℕ)

lemma thStar_fam (s t : Fin (net.K T)) (hs : (s : ℕ) < min (E + 1) (net.K T))
    (ht : (t : ℕ) < min (E + 1) (net.K T)) : net.thStar T Of s t = net.thStar T Of' s t := by
  set k := min (E + 1) (net.K T)
  have hk : k ≤ net.K T := min_le_right _ _
  funext q
  have hpg : ∀ θ : GenX.ParG (net.K T), GenX.pg θ q s t = θ s t q := fun θ => by
    unfold GenX.pg
    simp only [s.isLt, t.isLt, ↓reduceDIte]
  rw [← hpg (net.thStar T Of), ← hpg (net.thStar T Of')]
  unfold thStar
  rw [pg_thetaStarGM_stage (net.pMat T) net.pTr _ _ _ hk q hs ht,
    pg_thetaStarGM_stage (net.pMat T) net.pTr _ _ _ hk q hs ht,
    thetaStarG_congr (net.pMat T) net.pTr (fun _ => 1) (net.K T) k
      (fun j hj => idealPhi_fam h hwf j (by omega)) (fun j hj => idealPsi_fam h hwf j (by omega))]

lemma star_fam (ξ : Fin (net.K T) → ℝ) :
    (∀ b < E + 1, net.uStar T Of ξ b = net.uStar T Of' ξ b) ∧
      (∀ b < E + 1, net.mStar T Of b = net.mStar T Of' b) ∧
      ∀ e < E, net.zStar T Of ξ e = net.zStar T Of' ξ e := by
  have hu : ∀ b < E + 1, net.uStar T Of ξ b = net.uStar T Of' ξ b := by
    intro b hb
    unfold uStar eg
    by_cases hK : b < net.K T
    · simp only [hK, ↓reduceDIte]
      exact zG_lt_congr (net.pMat T) net.pTr _ (min_le_right _ _) (fun j hj => idealPhi_fam h hwf j (by omega)) _ _
        (fun s t hs ht => thStar_fam h hwf T s t hs ht) ξ ⟨b, hK⟩ (lt_min hb hK)
    · simp only [hK, ↓reduceDIte]
  have hm : ∀ b < E + 1, net.mStar T Of b = net.mStar T Of' b := by
    intro b hb
    unfold mStar GenX.pg
    by_cases hK : b < net.K T
    · simp only [hK, ↓reduceDIte]
      rw [thStar_fam h hwf T ⟨b, hK⟩ ⟨b, hK⟩ (lt_min hb hK) (lt_min hb hK)]
    · simp only [hK, ↓reduceDIte]
  refine ⟨hu, hm, fun e he => ?_⟩
  unfold zStar
  rw [idealZ_congr (u' := net.uStar T Of' ξ) (m' := net.mStar T Of') e (fun i hi => hu i (by omega))
    fun i hi => hm i (by omega)]
  exact idealZ_fam h _ _ e he

/-- The limit outer average of a use reads the outer functions of the earlier slots only. -/
lemma Form_fam {a : Tag} {t : ℕ} (hE : net.slot a t ≤ E) (k : Mat) (tr : Bool) {e : RE Tag Vec}
    (he : e.Reads fun b => net.N.rk b < net.N.rk a) : net.Form T Of k tr e t = net.Form T Of' k tr e t := by
  funext x
  unfold Form Outer.outerLim
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
  obtain ⟨hu, -, hz⟩ := star_fam h hwf T ξ
  beta_reduce
  rw [oRow_congr hwf k tr he (fun i hi => hu i (by omega)) fun i hi => hz i (by omega)]

end Agree

/-! ### Regularity of the limit rows and of the limit outer averages -/

section Reg

variable {net} (hreg : net.Reg) (T : ℕ) {Of : net.OuterFns} (hO : net.OuterPL Of)
include hreg hO

lemma plx_uStar (b : ℕ) : Plx fun ξ => net.uStar T Of ξ b :=
  plx_eg_zG (net.pMat T) net.pTr (fun _ => 1) (jointPL_idealPhi hreg hO) _ b

lemma plx_zStar (j : ℕ) : Plx fun ξ => net.zStar T Of ξ j :=
  plx_idealZ hreg hO (U := net.uStar T Of) (M := fun _ => net.mStar T Of) (plx_uStar hreg T hO)
    (fun _ => plx_const _) j

end Reg

section FormPL

variable {net} (hreg : net.RegWith ker) (T : ℕ) {Of : net.OuterFns} (hO : net.OuterPL Of)
include hreg hO

/-- The outer rows of a regular use are measurable with polynomial growth along the limit rows (`pw0_prog`),
    whatever the kernels of the row expressions. -/
lemma oRow_pb (k : Mat) (tr : Bool) {e : RE Tag Vec} (he : e.RegWith ker net.Bdd) (t : ℕ) :
    ∀ c, NonSmooth.PB fun ξ => net.oRow k tr e t (net.uStar T Of ξ) (net.zStar T Of ξ) c := fun c =>
  (pw0_prog hreg hO).pb_row (mat := net.pMat T) (tr := net.pTr) (σ := fun _ => 1) (K := net.K T)
    (q := fun u z => net.oRow k tr e t u z c)
    (pw0_oRow (net.idealZ Of) (fun j => pw0_idealZ hreg hO j) hreg k tr he t c)

/-- **The limit outer average of a regular use is Lipschitz in the own factors.** -/
lemma Form_pl (k : Mat) (tr : Bool) {e : RE Tag Vec} (he : e.RegWith ker net.Bdd) (t : ℕ) :
    ∃ L, PseudoLipschitz (net.Form T Of k tr e t) L 0 := by
  obtain ⟨B, L, -, hQ⟩ := (net.oQ_regular hreg k t).2
  exact NonSmooth.outerLim_pl_of_pb (oRow_pb hreg T hO k tr he t) hQ pad_pl

end FormPL

/-! ### Construction by recursion over the slot index -/

section Construct

variable (T : ℕ)

/-- The largest number of outer products of a gradient: every use reads a history of at most t·Pm own factors. -/
def Pm : ℕ := Finset.univ.sup net.oP

omit [Fintype Vec] in
lemma oP_le_Pm (k : Mat) : net.oP k ≤ net.Pm := Finset.le_sup (f := net.oP) (Finset.mem_univ k)

/-- Families indexed by the instruction, reading a history in ℝ^(t·Pm) (the uniform size `EventRec` needs). -/
abbrev UFam : Type := EventRec.Fam Tag fun t => t * net.Pm

/-- The outer functions of a family: the own factors of the use, padded. -/
def ofFam (G : net.UFam) : net.OuterFns := fun a _ t x => G a t (pad x)

/-- The own factors of a uniform history. -/
def trim (k : Mat) (t : ℕ) (y : Fin (t * net.Pm) → ℝ) : Fin (t * net.oP k) → ℝ := fun c =>
  y (Fin.castLE (Nat.mul_le_mul_left t (net.oP_le_Pm k)) c)

/-- The form of a family: the limit outer average of each use, under the limit law of the program the family defines. -/
def formFam (G : net.UFam) : net.UFam := fun a t y =>
  match net.ins a with
  | .fwd k e => net.Form T (net.ofFam G) k false e t (net.trim k t y)
  | .bwd k e => net.Form T (net.ofFam G) k true e t (net.trim k t y)
  | _ => 0

/-- The constructed outer functions: the function of each use from the limit of the program whose earlier uses are
    already defined (`EventRec.star` over the slot index). -/
def Ostar : net.OuterFns := net.ofFam (EventRec.star (fun t => t * net.Pm) net.slot net.lab (net.formFam T))

variable {net}

omit [Fintype Vec] in
lemma trim_pad (k : Mat) (t : ℕ) (x : Fin (t * net.oP k) → ℝ) : net.trim k t (pad x) = x := by
  funext c
  simp [trim, pad, c.isLt]

omit [Fintype Vec] in
lemma trim_pl {k : Mat} {t : ℕ} (c : Fin (t * net.oP k)) :
    PseudoLipschitz (fun y : Fin (t * net.Pm) → ℝ => net.trim k t y c) 1 0 :=
  pseudoLipschitz_coord _

lemma formFam_causal (hwf : net.WF) (F F' : net.UFam) (a : Tag) (t : ℕ)
    (hF : ∀ a' t', net.slot a' t' < net.slot a t → F a' t' = F' a' t') :
    net.formFam T F a t = net.formFam T F' a t := by
  have hA : net.FamAgree (net.slot a t) (net.ofFam F) (net.ofFam F') := fun a' k' t' h' => by
    funext x
    exact congrFun (hF a' t' h') (pad x)
  have hR := hwf a
  funext y
  unfold formFam
  rcases hi : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
  · rw [hi] at hR
    simp only
    rw [Form_fam hA hwf T le_rfl k false hR]
  · rw [hi] at hR
    simp only
    rw [Form_fam hA hwf T le_rfl k true hR]
  · rfl
  · rfl

/-- **The constructed outer functions are consistent.** -/
theorem consistent_star (hwf : net.WF) : net.Consistent T (net.Ostar T) := by
  intro a k e tr h t x
  have hfix := congrFun (EventRec.star_fix (fun t => t * net.Pm) net.slot net.lab (net.formFam T)
    (fun a t => lab_slot a t) (fun F F' a t hF => formFam_causal T hwf F F' a t hF) a t) (pad x)
  rcases h with ⟨hi, rfl⟩ | ⟨hi, rfl⟩
  all_goals
    show EventRec.star (fun t => t * net.Pm) net.slot net.lab (net.formFam T) a t (pad x) = _
    rw [hfix]
    simp only [formFam, hi, trim_pad]
    rfl

variable (hreg : net.RegWith ker)
include hreg

omit [Fintype Vec] hreg in
lemma ofFam_pl {G : net.UFam} (hG : ∀ a t, ∃ L, PseudoLipschitz (G a t) L 0) : net.OuterPL (net.ofFam G) :=
  fun a _ t => (hG a t).elim fun _ hL => ⟨_, Outer.pl_comp_lip hL pad_pl⟩

lemma formFam_pl {G : net.UFam} (hG : ∀ a t, ∃ L, PseudoLipschitz (G a t) L 0) (a : Tag) (t : ℕ) :
    ∃ L, PseudoLipschitz (net.formFam T G a t) L 0 := by
  have he := hreg.ins a
  unfold formFam
  rcases hi : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
  · rw [hi] at he
    obtain ⟨L, hL⟩ := Form_pl hreg T (ofFam_pl hG) k false he t
    exact ⟨_, Outer.pl_comp_lip hL trim_pl⟩
  · rw [hi] at he
    obtain ⟨L, hL⟩ := Form_pl hreg T (ofFam_pl hG) k true he t
    exact ⟨_, Outer.pl_comp_lip hL trim_pl⟩
  · exact ⟨0, fun u u' => by simp⟩
  · exact ⟨0, fun u u' => by simp⟩

/-- **The constructed outer functions are Lipschitz**, for well-formed kernels of any growth (any `ker`: act' need
    not be bounded or Lipschitz). -/
theorem outerPL_star : net.OuterPL (net.Ostar T) := fun a _ t => by
  obtain ⟨L, hL⟩ := EventRec.star_pl (fun t => t * net.Pm) net.slot net.lab (net.formFam T) (fun a t => lab_slot a t)
    (fun F hF a t => formFam_pl T hreg hF a t) a t
  exact ⟨_, Outer.pl_comp_lip hL pad_pl⟩

end Construct

end Net

end TensorEngine.Programs.AdamNet
