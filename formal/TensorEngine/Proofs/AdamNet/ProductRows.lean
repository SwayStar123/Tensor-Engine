/- A regularity class for all-degree averages, independent of the bounded-factor
   mean-square stability argument. The syntax, Adam update and executor are unchanged. -/
import TensorEngine.Proofs.AdamNet.ProductExec
import TensorEngine.Proofs.AdamNet.RowCalc
import TensorEngine.Proofs.Programs.Outer.Limit

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX
open Limits (PseudoLipschitz PLn)

variable {Tag Mat Vec : Type}

/-- Step-free PL rows. Unlike Reg, neither a bmul kernel nor a vector multiplier has to be bounded. -/
def RE.Poly : RE Tag Vec → Prop
  | .row _ | .vpar _ | .cst _ => True
  | .sum es => ∀ j, (es j).Poly
  | .scl σ _ e => (∃ L p, PseudoLipschitz σ L p) ∧ e.Poly
  | .lip g e => Lip g ∧ e.Poly
  | .bmul p e f => Plx p.eval ∧ e.Poly ∧ f.Poly
  | .vmul _ e => e.Poly

/-- A genuine two-row product in the existing IR. -/
def RE.prod (e f : RE Tag Vec) : RE Tag Vec := .bmul (kerFn id) e f

lemma RE.Poly.prod {e f : RE Tag Vec} (he : e.Poly) (hf : f.Poly) : (e.prod f).Poly := by
  refine ⟨?_, he, hf⟩
  have hid : (kerFn id).eval = fun x => x 0 := by
    funext x
    simp [kerFn, NonSmooth.eval_fnE, NonSmooth.PExpr.eval]
  rw [hid]
  exact plx_coord 0

lemma RE.eval_prod (e f : RE Tag Vec) (u m : Tag → ℝ) (w : Vec → ℝ) :
    (e.prod f).eval u m w = e.eval u m w * f.eval u m w := by
  simp [prod, eval]

private lemma RE.poly_eval {ρ : (ℕ → ℝ) → (ℕ → ℝ) → Tag → ℝ} {μ : (ℕ → ℝ) → Tag → ℝ}
    {ω : (ℕ → ℝ) → (ℕ → ℝ) → Vec → ℝ}
    (hρ : ∀ b, GenPL fun u z => ρ u z b) (hμ : ∀ b, GenPL fun _ z => μ z b)
    (hω : ∀ v, GenPL fun u z => ω u z v) (e : RE Tag Vec) :
    e.Poly → GenPL fun u z => e.eval (ρ u z) (μ z) (ω u z) := by
  induction e with
  | row a => exact fun _ => hρ a
  | vpar v => exact fun _ => hω v
  | cst c => exact fun _ => genPL_const c
  | sum es ih => exact fun h => genPLClass.fsum fun j => ih j (h j)
  | scl σ ms e ih =>
    intro h
    obtain ⟨L, p, hσ⟩ := h.1
    exact genPL_mul (GenPL.vec (Q := fun j _ z => μ z (ms j)) (fun j => hμ (ms j)) hσ) (ih h.2)
  | lip g e ih => exact fun h => genPL_comp (ih h.2) h.1
  | bmul p e f ih ih' =>
    intro h
    obtain ⟨L, d, hp⟩ := h.1.pl
    refine genPL_mul ?_ (ih' h.2.2)
    have h1 (x : ℝ) : ![x] = fun _ => x := by
      ext i
      fin_cases i
      rfl
    simp only [h1]
    exact GenPL.vec (Q := fun _ u z => e.eval (ρ u z) (μ z) (ω u z)) (fun _ => ih h.2.1) hp
  | vmul v e ih => exact fun h => genPL_mul (hω v) (ih h)

def Ins.Poly : Ins Tag Mat Vec → Prop
  | .fwd _ e | .bwd _ e | .row e => e.Poly
  | .mom e f => e.Poly ∧ f.Poly

def Outer.Poly (g : Outer Tag Vec) : Prop := ∀ p, (g.l p).Poly ∧ (g.r p).Poly

namespace Net

variable [Fintype Tag] {net : Net Tag Mat Vec}

/-- Syntactic hypotheses only, in addition to the shipped Adam domain. -/
structure Poly (net : Net Tag Mat Vec) : Prop where
  β₁lo : 0 ≤ net.β₁
  β₁hi : net.β₁ < 1
  β₂pos : 0 < net.β₂
  β₂lt : net.β₂ < 1
  meps : ∀ k, 0 < net.meps k
  veps : ∀ v, 0 < net.veps v
  ins : ∀ a, (net.ins a).Poly
  mgrad : ∀ k, (net.mgrad k).Poly
  vgrad : ∀ v, (net.vgrad v).Poly

variable [Fintype Vec] (hp : net.Poly)
include hp

private lemma poly_at (t : ℕ) (hw : ∀ v, GenPL fun u z => net.vparR u z v t)
    {e : RE Tag Vec} (he : e.Poly) : GenPL fun u z => net.reR u z t e := by
  have hm := mom_c (net := net) genPLClass genPL_ev t
  have hf (b : Tag) : GenPL fun u z => net.fbR u z t b := by
    unfold fbR
    split
    · exact (genPL_col _).sub (genPL_mul (genPL_const _) (genPL_ev _))
    · exact (genPL_col _).sub (genPL_mul (genPL_const _) (genPL_ev _))
    all_goals exact genPL_const _
  unfold reR ev
  refine RE.poly_eval ?_ hm hw e he
  intro b
  induction h : net.N.rk b using Nat.strong_induction_on generalizing b with
  | _ k ih =>
  have hr := hp.ins b
  rcases hrow : net.ins b with ⟨k', e⟩ | ⟨k', e⟩ | e | ⟨e, f⟩
  · simp only [rowVal_of_fwd hrow]
    exact hf b
  · simp only [rowVal_of_bwd hrow]
    exact hf b
  · simp only [rowVal_of_row hrow]
    rw [hrow] at hr
    refine RE.poly_eval (fun a => ?_) hm hw e hr
    by_cases ha : net.N.rk a < net.N.rk b
    · simp only [ha, ↓reduceDIte]
      exact ih _ (h ▸ ha) a rfl
    · simp only [ha, ↓reduceDIte]
      exact genPL_const 0
  · simp only [rowVal_of_mom hrow]
    exact genPL_const 0

/-- PL in arbitrary PL columns and events, including the trained vector parameters. -/
theorem Poly.reR (t : ℕ) {e : RE Tag Vec} (he : e.Poly) :
    GenPL fun u z => net.reR u z t e := by
  refine poly_at hp t ?_ he
  clear he e
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro v
  simp only [vparR_eq]
  refine (init_c (net := net) genPLClass v).sub (genPL_mul (genPL_const _) ?_)
  refine genPLClass.accUpdC (c := net.acfg (net.veps v))
    (AdamMlp.adS_plip hp.β₂pos hp.β₂lt (hp.veps v)) (g := fun r u z => net.vOuterR u z v r) ?_
  intro r hr
  exact genPLClass.fsum fun p => genPL_mul
    (poly_at hp r (ih r hr) (hp.vgrad v p).1) (poly_at hp r (ih r hr) (hp.vgrad v p).2)

variable {m : ℕ} {u z v w : (Fin m → ℝ) → ℕ → ℝ}

private lemma plx_kern (hu : ∀ i, Plx fun x => u x i) (hz : ∀ i, Plx fun x => z x i)
    (hv : ∀ i, Plx fun x => v x i) (hw : ∀ i, Plx fun x => w x i) (k : Mat) (t : ℕ) :
    Plx fun x => net.kern k t (u x) (z x) (v x) (w x) := by
  unfold kern accUpd
  refine AdamMlp.Plx.sum univ (f := fun (s : Fin t) x => AdamMlp.adS (net.acfg (net.meps k))
    fun r : Fin (s + 1) => net.mOuterR k r (u x) (z x) (v x) (w x)) fun s _ => ?_
  obtain ⟨_, hl⟩ := AdamMlp.adS_plip (c := net.acfg (net.meps k)) hp.β₂pos hp.β₂lt (hp.meps k) (s + 1)
  refine AdamMlp.Plx.comp_vec hl (P := fun x r => net.mOuterR k r (u x) (z x) (v x) (w x)) fun r => ?_
  exact AdamMlp.Plx.sum univ (f := fun p x => net.reR (u x) (z x) r ((net.mgrad k).l p) *
    net.reR (v x) (w x) r ((net.mgrad k).r p)) fun p _ =>
    (hp.reR r (hp.mgrad k p).1 _ u z hu hz).mul (hp.reR r (hp.mgrad k p).2 _ v w hv hw)

private lemma plx_pair (hu : ∀ i, Plx fun x => u x i) (hz : ∀ i, Plx fun x => z x i)
    (hv : ∀ i, Plx fun x => v x i) (hw : ∀ i, Plx fun x => w x i) (j : ℕ) :
    Plx fun x => net.pair j (u x) (z x) (v x) (w x) := by
  rcases hl : net.lab j with _ | ⟨a, t⟩
  · simp only [pair, hl]
    exact plx_const 0
  have h := hp.ins a
  rcases hi : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, f⟩ <;> rw [hi] at h
  · simp only [pair, hl, hi, oQ_fwd]
    exact (plx_kern hp hu hz hv hw k t).mul (hp.reR t h _ v w hv hw)
  · simp only [pair, hl, hi, oQ_bwd]
    exact (plx_kern hp hv hw hu hz k t).mul (hp.reR t h _ v w hv hw)
  · simp only [pair, hl, hi]
    exact plx_const 0
  · simp only [pair, hl, hi, psiR]
    exact (hp.reR t h.1 _ v w hv hw).mul (hp.reR t h.2 _ v w hv hw)

omit hp in
private lemma plx_cols {b : ℕ} {x : (Fin m → ℝ) → Fin (b + b) → ℝ}
    (hx : ∀ i, Plx fun y => x y i) (j : ℕ) : Plx fun y => cols b (x y) j := by
  unfold cols
  split
  · exact hx _
  · exact plx_const _

omit hp in
private lemma plx_events {b : ℕ} {x : (Fin m → ℝ) → Fin (b + b) → ℝ}
    (hx : ∀ i, Plx fun y => x y i) (j : ℕ) : Plx fun y => events b (x y) j := by
  unfold events
  split
  · exact hx _
  · exact plx_const _

theorem Poly.decode (T t : ℕ) {e : RE Tag Vec} (he : e.Poly) : Plx (net.decode T t e) :=
  hp.reR t he _ _ _ (plx_cols plx_coord) (plx_events plx_coord)

omit hp in
private lemma pln_pair {d r : ℕ} (i : Fin r) (f : (Fin d → ℝ) → (Fin d → ℝ) → ℝ)
    (hf : Plx fun x : Fin (d + d) → ℝ =>
      f (fun k => x (Fin.castAdd d k)) (fun k => x (Fin.natAdd d k))) :
    ∃ L p, PLn (fun q : (Fin d → ℝ) × (Fin r → Fin d → ℝ) => f q.1 (q.2 i)) L p := by
  let Q := (Fin d → ℝ) × (Fin r → Fin d → ℝ)
  let A : Q →+ (Fin (d + d) → ℝ) :=
    { toFun := fun q => Fin.append q.1 (q.2 i)
      map_zero' := by
        ext j
        refine Fin.addCases (fun k => ?_) (fun k => ?_) j
        · rw [Fin.append_left]
          rfl
        · rw [Fin.append_right]
          rfl
      map_add' := by
        intro x y
        ext j
        refine Fin.addCases (fun k => ?_) (fun k => ?_) j
        · simp only [Pi.add_apply, Fin.append_left]
          rfl
        · simp only [Pi.add_apply, Fin.append_right]
          rfl }
  have ha (x : Q) : ‖A x‖ ≤ ‖x‖ := by
    refine (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2 fun j => ?_
    change ‖Fin.append x.1 (x.2 i) j‖ ≤ _
    refine Fin.addCases (fun k => ?_) (fun k => ?_) j
    · rw [Fin.append_left]
      exact (norm_le_pi_norm x.1 k).trans (norm_fst_le x)
    · rw [Fin.append_right]
      exact (norm_le_pi_norm (x.2 i) k).trans ((norm_le_pi_norm x.2 i).trans (norm_snd_le x))
  obtain ⟨L, p, h⟩ := hf.pl
  refine ⟨|L|, p, ?_⟩
  have h' := PLn.comp_hom (E := Fin (d + d) → ℝ) h A ha
  simpa only [A, AddMonoidHom.coe_mk, ZeroHom.coe_mk, Fin.append_left, Fin.append_right] using h'

/-- The order-one register includes both rows' entire gradient histories. -/
theorem Poly.kernPL : Programs.Outer.KernPL Programs.Outer.ordM net.productKern := by
  intro b
  by_cases h : 0 < Programs.Outer.ordM b
  · simp only [productKern, dite_eq_left h]
    refine pln_pair ⟨0, h⟩ (fun x y => net.pair (b / 2) (cols b x) (events b x) (cols b y) (events b y)) ?_
    exact plx_pair hp (plx_cols fun _ => plx_coord _) (plx_events fun _ => plx_coord _)
      (plx_cols fun _ => plx_coord _) (plx_events fun _ => plx_coord _) _
  · have hφ : GenPL fun u z => net.phiR u z (b / 2) :=
      phiR_c genPLClass _ fun a t k e _ hi => hp.reR t (by
        have ha := hp.ins a
        rcases hi with hi | hi <;> rw [hi] at ha <;> exact ha)
    obtain ⟨L, p, hl⟩ := (hφ (b + b) (cols b) (events b) (plx_cols plx_coord) (plx_events plx_coord)).pl
    simp only [productKern, dite_eq_right h]
    let R := Fin (b + b) → ℝ
    exact ⟨|L|, p, PLn.comp_hom (E := R) (f := fun x => net.phiR (cols b x) (events b x) (b / 2))
      hl (AddMonoidHom.fst R (Fin (Programs.Outer.ordM b) → R)) norm_fst_le⟩

end Net

end TensorEngine.Programs.AdamNet
