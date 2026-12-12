/- The row calculus of the AdamNet IR: every row expression, outer row, input and moment of the program is a row
   functional of any class closed under the calculus (`RowClass`: `RowClass.eval`, `Net.reR_c`, `Net.soRow_c`), given
   the kernel sites of the net (`Net.RowSites`, `Net.PrevSites`). Instances: pseudo-Lipschitz functionals
   (`GenPL`, `Net.genPL_reR`, ...; kernels Lipschitz) and the piecewise ones (`IdealPW.lean`). Rows are also close on
   two programs (`RowClose`) once the rows, moments and vector parameters they read are (`close_eval`,
   `Net.close_rowVal`); a moment-dependent scale σ is only pseudo-Lipschitz, so closeness of σ(moments) needs
   `SCl.vec_pl`.

   The row functionals of `net.scaleLr η` (every learning rate scaled by η) depend on η only through the matrix-use
   outputs and the vector parameters; with η = lr z a functional of the class they are in the class (`Net.reR_c`, ...),
   and the unscaled net's are the case η = 1. The instances for closeness: `ContRows.lean`. -/
import TensorEngine.Proofs.AdamNet.Exec
import TensorEngine.Proofs.AdamNet.RowClass
import TensorEngine.Proofs.Programs.Adam.IdealPL

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX GenX.NonSmooth AttentionAdam InProb
open Limits (PseudoLipschitz)

variable {Tag Mat Vec : Type}

/-! ### Row functionals of a row class -/

section Calc

variable {C : RowFn → Prop} {Kk : PExpr 1 → RowFn → Prop}

/-- A row expression of row functionals of the class is in the class: the rows it reads (those of P), the moments and
    the vector parameters are, and every kernel site is fine along its argument. -/
lemma RowClass.eval (hC : RowClass C Kk) {bdd : Vec → Prop} {P : Tag → Prop} {ρ : (ℕ → ℝ) → (ℕ → ℝ) → Tag → ℝ}
    {μ : (ℕ → ℝ) → Tag → ℝ} {ω : (ℕ → ℝ) → (ℕ → ℝ) → Vec → ℝ} (hρ : ∀ b, P b → C fun u z => ρ u z b)
    (hμ : ∀ b, C fun _ z => μ z b) (hω : ∀ v, C fun u z => ω u z v) :
    ∀ e : RE Tag Vec, e.RegPW bdd → e.Reads P →
      e.Sites (fun p e' => Kk p fun u z => e'.eval (ρ u z) (μ z) (ω u z)) → C fun u z => e.eval (ρ u z) (μ z) (ω u
          z) := by
  intro e
  induction e with
  | row a => exact fun _ hr _ => hρ a hr
  | vpar v => exact fun _ _ _ => hω v
  | cst c => exact fun _ _ _ => hC.const c
  | sum es ih => exact fun he hr hs => hC.fsum fun i => ih i (he i) (hr i) (hs i)
  | scl σ ms e ih =>
      intro he hr hs
      obtain ⟨L, p, hσ⟩ := he.1
      exact hC.mul (hC.vec (Q := fun j _ z => μ z (ms j)) (fun j => hμ (ms j)) hσ) (ih he.2 hr.2 hs)
  | lip g e ih => exact fun he hr hs => hC.fn (ih he.2 hr hs) he.1
  | bmul p e e' ih ih' =>
      exact fun he hr hs => hC.mul (hC.expr (ih he.2.2.2.1 hr.1 hs.2.1) he.2.1.wf hs.1) (ih' he.2.2.2.2 hr.2 hs.2.2)
  | vmul v e ih => exact fun he hr hs => hC.mul (hω v) (ih he.2 hr hs)

/-- The accumulated Adam update of gradient histories in the class is. -/
lemma RowClass.accUpdC (hC : RowClass C Kk) {c : AdamMlp.Cfg}
    (hc : ∀ t, ∃ L, PseudoLipschitz (fun g : Fin t → ℝ => AdamMlp.adS c g) L 0) {t : ℕ} {g : ℕ → RowFn}
    (hg : ∀ r < t, C (g r)) : C fun u z => accUpd c t fun r => g r u z := by
  unfold accUpd
  refine hC.fsum fun s => ?_
  obtain ⟨L, hL⟩ := hc (s + 1)
  exact hC.vec (Q := fun (r : Fin (s + 1)) => g r) (fun r => hg r (r.isLt.trans_le s.isLt)) hL

lemma RE.reads_true : ∀ e : RE Tag Vec, e.Reads fun _ => True
  | .row _ | .vpar _ | .cst _ => trivial
  | .sum es => fun i => reads_true (es i)
  | .scl _ _ e => ⟨fun _ => trivial, reads_true e⟩
  | .lip _ e => reads_true e
  | .bmul _ e e' => ⟨reads_true e, reads_true e'⟩
  | .vmul _ e => reads_true e

lemma Ins.reads_true : ∀ i : Ins Tag Mat Vec, i.Reads fun _ => True
  | .fwd _ e | .bwd _ e | .row e => RE.reads_true e
  | .mom e e' => ⟨RE.reads_true e, RE.reads_true e'⟩

variable [Fintype Tag] {net : Net Tag Mat Vec}

lemma Net.RegPW.adS_lip (hreg : net.RegPW) {ε : ℝ} (hε : 0 < ε) (t : ℕ) :
    ∃ L, 0 ≤ L ∧ ∀ g g' : Fin t → ℝ, |AdamMlp.adS (net.acfg ε) g - AdamMlp.adS (net.acfg ε) g'| ≤ L * ‖g - g'‖ :=
  AdamMlp.adS_lip (c := net.acfg ε) hreg.β₂pos hreg.β₂lt hε t

lemma Net.RegPW.adS_pl (hreg : net.RegPW) {ε : ℝ} (hε : 0 < ε) (t : ℕ) :
    ∃ L, PseudoLipschitz (fun g : Fin t → ℝ => AdamMlp.adS (net.acfg ε) g) L 0 :=
  AdamMlp.adS_plip hreg.β₂pos hreg.β₂lt hε t

namespace Net

variable (net) in
/-- Every learning rate scaled by η. -/
abbrev scaleLr (η : ℝ) : Net Tag Mat Vec :=
  { net with mlr := fun k => η * net.mlr k, vlr := fun v => η * net.vlr v }

lemma scaleLr_reg {ker : PExpr 1 → Prop} (hreg : net.RegWith ker) (η : ℝ) : (net.scaleLr η).RegWith ker :=
  ⟨hreg.β₂pos, hreg.β₂lt, hreg.meps, hreg.veps, hreg.ins, hreg.mgrad, hreg.vgrad⟩

lemma scaleLr_wf (hwf : net.WF) (η : ℝ) : (net.scaleLr η).WF := hwf

/-- The rows of a coordinate do not read the learning rates. -/
lemma rowVal_scaleLr (η : ℝ) : (net.scaleLr η).rowVal = net.rowVal := by
  funext fb m w a
  induction h : net.N.rk a using Nat.strong_induction_on generalizing a with
  | _ k ih =>
  rw [rowVal, rowVal]
  show (match net.ins a with
    | .row e => e.eval (fun b => if _h : net.N.rk b < net.N.rk a then (net.scaleLr η).rowVal fb m w b else 0) m w
    | .mom _ _ => 0
    | .fwd _ _ => fb a
    | .bwd _ _ => fb a) = _
  split
  · next e he =>
      simp only [he]
      congr 1
      funext b
      split_ifs with hb
      · exact ih _ (h ▸ hb) b rfl
      · rfl
  all_goals simp_all

lemma scaleLr_one : net.scaleLr 1 = net := by
  cases net
  simp [scaleLr]

variable [Fintype Vec]

/-! ### The row functions of the scaled net -/

section Scaled

variable (η : ℝ) (u z : ℕ → ℝ)

/-- A matrix-use output of the scaled net: the base net's on the events scaled by η. -/
lemma fbR_scaleLr (t : ℕ) (b : Tag) : (net.scaleLr η).fbR u z t b = net.fbR u (fun s => η * z s) t b := by
  have hs : (net.scaleLr η).slot = net.slot := rfl
  unfold fbR
  rw [hs]
  rcases hi : net.ins b with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
  all_goals ring

lemma vparR_scaleLr (v : Vec) (t : ℕ) : (net.scaleLr η).vparR u z v t =
    net.initR u v - η * net.vlr v * accUpd (net.acfg (net.veps v)) t ((net.scaleLr η).vOuterR u z v) :=
  vparR_eq (net.scaleLr η) u z v t

lemma reR_scaleLr (t : ℕ) (e : RE Tag Vec) : (net.scaleLr η).reR u z t e =
    e.eval (net.rowVal ((net.scaleLr η).fbR u z t) (net.momR z t) fun v => (net.scaleLr η).vparR u z v t)
      (net.momR z t) fun v => (net.scaleLr η).vparR u z v t := by
  unfold reR ev
  rw [rowVal_scaleLr]
  rfl

lemma vOuterR_scaleLr (v : Vec) (r : ℕ) : (net.scaleLr η).vOuterR u z v r =
    ∑ p, (net.scaleLr η).reR u z r ((net.vgrad v).l p) * (net.scaleLr η).reR u z r ((net.vgrad v).r p) := rfl

lemma phiR_scaleLr (j : ℕ) : (net.scaleLr η).phiR u z j =
    match net.lab j with
    | some (a, t) => match net.ins a with
      | .fwd _ e => (net.scaleLr η).reR u z t e
      | .bwd _ e => (net.scaleLr η).reR u z t e
      | _ => 1
    | none => 1 := rfl

lemma psiR_scaleLr (j : ℕ) : (net.scaleLr η).psiR u z j =
    match net.lab j with
    | some (a, t) => match net.ins a with
      | .mom e e' => (net.scaleLr η).reR u z t e * (net.scaleLr η).reR u z t e'
      | _ => 0
    | none => 0 := rfl

end Scaled

/-! ### The kernel sites of the net, read through the rows of the scaled net -/

section Sites

variable (net) (Kk : PExpr 1 → RowFn → Prop) (lr : (ℕ → ℝ) → ℝ)

/-- The kernel sites of the expression `e'` of a row instruction `a` (read through its rows below `a`) at step t. -/
def RowSites (t : ℕ) (P : Tag → Prop) : Prop := ∀ a e, P a → net.ins a = .row e →
  e.Sites fun p e' => Kk p fun u z => e'.eval
    (fun c => if net.N.rk c < net.N.rk a then net.rowVal ((net.scaleLr (lr z)).fbR u z t) (net.momR z t)
      (fun v => (net.scaleLr (lr z)).vparR u z v t) c else 0) (net.momR z t) fun v => (net.scaleLr (lr z)).vparR u z v t

/-- The kernel sites of an expression at step r, read as the scaled net's row expression. -/
def SiteAt (r : ℕ) (p : PExpr 1) (e' : RE Tag Vec) : Prop := Kk p fun u z => (net.scaleLr (lr z)).reR u z r e'

/-- The kernel sites of the net at the steps before t. -/
def PrevSites (t : ℕ) : Prop := ∀ r < t, net.RowSites Kk lr r (fun _ => True) ∧
  (∀ k, (net.mgrad k).Sites (net.SiteAt Kk lr r)) ∧ ∀ v, (net.vgrad v).Sites (net.SiteAt Kk lr r)

variable {net Kk lr}

lemma PrevSites.mono {t t' : ℕ} (h : net.PrevSites Kk lr t) (ht : t' ≤ t) : net.PrevSites Kk lr t' :=
  fun r hr => h r (hr.trans_le ht)

/-- The kernel sites of a regular net are fine when every Lipschitz-well-formed kernel in `ker` is, along any row
    functional. -/
lemma RowSites.of_reg {ker : PExpr 1 → Prop} (hreg : net.RegWith ker) (hS : ∀ p q, p.LipWF → ker p → Kk p q) (t : ℕ)
    (P : Tag → Prop) : net.RowSites Kk lr t P := fun a e _ hI =>
  RE.RegWith.sites (fun p _ hp hk => hS p _ hp hk) e (by
    have h := hreg.ins a
    rw [hI] at h
    exact h)

lemma PrevSites.of_reg {ker : PExpr 1 → Prop} (hreg : net.RegWith ker) (hS : ∀ p q, p.LipWF → ker p → Kk p q) (t : ℕ) :
    net.PrevSites Kk lr t := fun r _ =>
  ⟨RowSites.of_reg hreg hS r _, fun k p => ⟨RE.RegWith.sites (fun p _ hp hk => hS p _ hp hk) _ (hreg.mgrad k p).1,
      RE.RegWith.sites (fun p _ hp hk => hS p _ hp hk) _ (hreg.mgrad k p).2⟩,
    fun v p => ⟨RE.RegWith.sites (fun p _ hp hk => hS p _ hp hk) _ (hreg.vgrad v p).1,
      RE.RegWith.sites (fun p _ hp hk => hS p _ hp hk) _ (hreg.vgrad v p).2⟩⟩

/-- A row expression reading ranks below that of b, over the guarded rows, is the row expression of the scaled net. -/
lemma eval_guard {b : Tag} {e' : RE Tag Vec} (hr : e'.Reads fun c => net.N.rk c < net.N.rk b) (c : ℝ) (u z : ℕ → ℝ)
    (r : ℕ) :
    e'.eval (fun d => if net.N.rk d < net.N.rk b then net.rowVal ((net.scaleLr c).fbR u z r) (net.momR z r)
      (fun v => (net.scaleLr c).vparR u z v r) d else 0) (net.momR z r) (fun v => (net.scaleLr c).vparR u z v r) =
      (net.scaleLr c).reR u z r e' := by
  rw [reR_scaleLr]
  exact RE.eval_congr _ (P := fun c => net.N.rk c < net.N.rk b) (fun c hc => by simp [hc]) (fun _ _ => rfl) e' hr

/-- The kernel sites of the row instructions in P at step t, from the sites `S` of their expressions, which lift to
    the sites of the class along the rows they read. -/
lemma RowSites.of_lift (hwf : net.WF) {S : PExpr 1 → RE Tag Vec → Prop} {t : ℕ} {P : Tag → Prop}
    (hS : ∀ b e, P b → net.ins b = .row e → e.Sites S)
    (hlift : ∀ b, P b → ∀ e', e'.Reads (fun c => net.N.rk c < net.N.rk b) → ∀ p, S p e' → net.SiteAt Kk lr t p e') :
    net.RowSites Kk lr t P := by
  intro b e hb hI
  have hR := hwf b
  rw [hI] at hR
  refine RE.Sites.mono_reads (P := fun c => net.N.rk c < net.N.rk b) (fun p e' hr hp => ?_) e hR (hS b e hb hI)
  have h1 := funext fun u => funext fun z => eval_guard (net := net) hr (lr z) u z t
  rw [h1]
  exact hlift b hb e' hr p hp

/-- The kernel sites at the steps before t, from the sites `S r` of the net at each step r, which lift to the sites of
    the class. -/
lemma PrevSites.of_lift (hwf : net.WF) {S : ℕ → PExpr 1 → RE Tag Vec → Prop} {t : ℕ}
    (hS : ∀ r < t, net.Sites (S r)) (hlift : ∀ r < t, ∀ p e', S r p e' → net.SiteAt Kk lr r p e') :
    net.PrevSites Kk lr t := fun r hr =>
  ⟨RowSites.of_lift hwf (fun b e _ hI => by
      have h := (hS r hr).1 b
      rw [hI] at h
      exact h) fun _ _ e' _ p hp => hlift r hr p e' hp,
    fun k p => ⟨RE.Sites.mono (hlift r hr) _ ((hS r hr).2.1 k p).1, RE.Sites.mono (hlift r hr) _ ((hS r hr).2.1 k p).2⟩,
    fun v p => ⟨RE.Sites.mono (hlift r hr) _ ((hS r hr).2.2 v p).1, RE.Sites.mono (hlift r hr) _ ((hS r hr).2.2 v p).2⟩⟩

variable (net Kk) (Pa : Tag → Tag → Prop)

/-- The kernel sites that put the expressions of instruction a at step t in a row class: the steps before t, the row
    instructions read (those of `Pa a`) and the instruction's own expressions. -/
def SlotSites (a : Tag) (t : ℕ) : Prop :=
  net.PrevSites Kk (fun _ => 1) t ∧ net.RowSites Kk (fun _ => 1) t (Pa a) ∧
    (net.ins a).Sites (net.SiteAt Kk (fun _ => 1) t)

variable {net Kk Pa}

lemma SlotSites.of_reg {ker : PExpr 1 → Prop} (hreg : net.RegWith ker) (hS : ∀ p q, p.LipWF → ker p → Kk p q) (a : Tag)
    (t : ℕ) : net.SlotSites Kk Pa a t :=
  ⟨PrevSites.of_reg hreg hS t, RowSites.of_reg hreg hS t _,
    Ins.RegWith.sites (fun p _ hp hk => hS p _ hp hk) _ (hreg.ins a)⟩

end Sites

lemma reR_scaleLr_one : (net.scaleLr 1).reR = net.reR := by rw [scaleLr_one]

section Generic

variable (hC : RowClass C Kk) (hev : ∀ e, C fun _ z => z e) {lr : (ℕ → ℝ) → ℝ}
include hC hev

lemma mom_c (t : ℕ) (b : Tag) : C fun _ z => net.momR z t b := by
  unfold momR
  split
  · exact hev _
  · exact hC.const 0

omit hev in
lemma init_c (v : Vec) : C fun u _ => net.initR u v := by
  unfold initR
  split
  · exact hC.const _
  · exact hC.col _

lemma fb_c (hlr : C fun _ z => lr z) (t : ℕ) (b : Tag) : C fun u z => (net.scaleLr (lr z)).fbR u z t b := by
  simp only [fbR_scaleLr]
  unfold fbR
  split
  · exact hC.sub (hC.col _) (hC.mul (hC.const _) (hC.mul hlr (hev _)))
  · exact hC.sub (hC.col _) (hC.mul (hC.const _) (hC.mul hlr (hev _)))
  · exact hC.const 0

omit [Fintype Vec] hev in
/-- The rows of a coordinate of the instructions in P are in the class once the matrix-use outputs and vector
    parameters are and the kernel sites of their row expressions are fine. -/
lemma rowVal_c (hreg : net.RegPW) {P : Tag → Prop} (hP : ∀ a b, P a → net.N.rk b < net.N.rk a → P b)
    {fb : (ℕ → ℝ) → (ℕ → ℝ) → Tag → ℝ} {μ : (ℕ → ℝ) → Tag → ℝ} {w : (ℕ → ℝ) → (ℕ → ℝ) → Vec → ℝ}
    (hfb : ∀ b, C fun u z => fb u z b) (hμ : ∀ b, C fun _ z => μ z b) (hw : ∀ v, C fun u z => w u z v)
    (hs : ∀ a e, P a → net.ins a = .row e → e.Sites fun p e' => Kk p fun u z => e'.eval
      (fun c => if net.N.rk c < net.N.rk a then net.rowVal (fb u z) (μ z) (w u z) c else 0) (μ z) (w u z)) :
    ∀ a, P a → C fun u z => net.rowVal (fb u z) (μ z) (w u z) a := by
  intro a
  induction h : net.N.rk a using Nat.strong_induction_on generalizing a with
  | _ k ih =>
  intro ha
  rcases hI : net.ins a with ⟨k', e⟩ | ⟨k', e⟩ | e | ⟨e, e'⟩
  · simp only [rowVal_of_fwd hI]
    exact hfb a
  · simp only [rowVal_of_bwd hI]
    exact hfb a
  · simp only [rowVal_of_row hI]
    have he := hreg.ins a
    rw [hI] at he
    refine hC.eval (bdd := net.Bdd) (P := fun _ => True) (fun b _ => ?_) hμ hw e he (RE.reads_true e) (hs a e ha hI)
    by_cases hb : net.N.rk b < net.N.rk a
    · simp only [hb, ↓reduceDIte]
      exact ih _ (h ▸ hb) b rfl (hP a b ha hb)
    · simp only [hb, ↓reduceDIte]
      exact hC.const 0
  · simp only [rowVal_of_mom hI]
    exact hC.const 0

/-- A row expression of instructions in P at step t is in the class, given its vector parameters. -/
lemma reR_c (hlr : C fun _ z => lr z) (hreg : net.RegPW) (t : ℕ) {P : Tag → Prop}
    (hP : ∀ a b, P a → net.N.rk b < net.N.rk a → P b) (hw : ∀ v, C fun u z => (net.scaleLr (lr z)).vparR u z v t)
    (hS : net.RowSites Kk lr t P) {e : RE Tag Vec} (he : e.RegPW net.Bdd) (hr : e.Reads P)
    (hse : e.Sites (net.SiteAt Kk lr t)) : C fun u z => (net.scaleLr (lr z)).reR u z t e := by
  simp only [reR_scaleLr]
  have hrow := rowVal_c hC hreg hP (fb := fun u z => (net.scaleLr (lr z)).fbR u z t) (μ := fun z => net.momR z t)
    (w := fun u z v => (net.scaleLr (lr z)).vparR u z v t) (fb_c hC hev hlr t) (mom_c hC hev t) hw hS
  refine hC.eval (bdd := net.Bdd) (P := P) (fun b hb => hrow b hb) (mom_c hC hev t) hw e he hr ?_
  refine RE.Sites.mono ?_ e hse
  intro p e' h
  unfold SiteAt at h
  simpa only [reR_scaleLr] using h

/-- The vector parameters at step t are in the class, given the kernel sites of the earlier steps. -/
theorem vpar_c (hlr : C fun _ z => lr z) (hreg : net.RegPW) :
    ∀ t, net.PrevSites Kk lr t → ∀ v, C fun u z => (net.scaleLr (lr z)).vparR u z v t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro hS v
  simp only [vparR_scaleLr]
  refine hC.sub (init_c hC v) (hC.mul (hC.mul hlr (hC.const _))
    (hC.accUpdC (g := fun r u z => (net.scaleLr (lr z)).vOuterR u z v r) (hreg.adS_pl (hreg.veps v)) fun r hr => ?_))
  show C fun u z => (net.scaleLr (lr z)).vOuterR u z v r
  simp only [vOuterR_scaleLr]
  have hw := ih r hr (hS.mono hr.le)
  refine hC.fsum fun p => hC.mul ?_ ?_
  · exact reR_c hC hev hlr hreg r (P := fun _ => True) (fun _ _ _ _ => trivial) hw (hS r hr).1 (hreg.vgrad v p).1
      (RE.reads_true _) ((hS r hr).2.2 v p).1
  · exact reR_c hC hev hlr hreg r (P := fun _ => True) (fun _ _ _ _ => trivial) hw (hS r hr).1 (hreg.vgrad v p).2
      (RE.reads_true _) ((hS r hr).2.2 v p).2

/-- A row expression at step r is in the class, given the kernel sites of the steps up to r. -/
lemma reR_all (hlr : C fun _ z => lr z) (hreg : net.RegPW) {r : ℕ} (hS : net.PrevSites Kk lr (r + 1)) {e : RE Tag Vec}
    (he : e.RegPW net.Bdd) (hse : e.Sites (net.SiteAt Kk lr r)) : C fun u z => (net.scaleLr (lr z)).reR u z r e :=
  reR_c hC hev hlr hreg r (P := fun _ => True) (fun _ _ _ _ => trivial)
    (vpar_c hC hev hlr hreg r (hS.mono (Nat.le_succ r))) (hS r (Nat.lt_succ_self r)).1 he (RE.reads_true e) hse

/-- The outer row of a use at step t is in the class, given its input row. -/
theorem soRow_c (hlr : C fun _ z => lr z) (hreg : net.RegPW) (k : Mat) (tr : Bool) {e : RE Tag Vec} (t : ℕ)
    (hS : net.PrevSites Kk lr t) (hin : C fun u z => (net.scaleLr (lr z)).reR u z t e)
    (c : Fin (t * net.oP k + t * net.oP k + 1)) : C fun u z => (net.scaleLr (lr z)).oRow k tr e t u z c := by
  have hfac : ∀ (left : Bool) (c : Fin (t * net.oP k)), C fun u z => (net.scaleLr (lr z)).reR u z
      (finProdFinEquiv.symm c).1 (if left then (net.mgrad k).l (finProdFinEquiv.symm c).2
        else (net.mgrad k).r (finProdFinEquiv.symm c).2) := by
    intro left c
    have hr : ((finProdFinEquiv.symm c).1 : ℕ) < t := (finProdFinEquiv.symm c).1.isLt
    have hw := vpar_c hC hev hlr hreg _ (hS.mono hr.le)
    cases left
    · exact reR_c hC hev hlr hreg _ (P := fun _ => True) (fun _ _ _ _ => trivial) hw (hS _ hr).1
        (hreg.mgrad k _).2 (RE.reads_true _) (((hS _ hr).2.1 k) _).2
    · exact reR_c hC hev hlr hreg _ (P := fun _ => True) (fun _ _ _ _ => trivial) hw (hS _ hr).1
        (hreg.mgrad k _).1 (RE.reads_true _) (((hS _ hr).2.1 k) _).1
  induction c using Fin.addCases with
  | left c =>
      induction c using Fin.addCases with
      | left c =>
          simp only [oRow_own]
          exact hfac _ c
      | right c =>
          simp only [oRow_other]
          exact hfac _ c
  | right c =>
      simp only [oRow_in]
      exact hin

/-- A row expression of the plain net (learning rates as they are). -/
lemma reR_c1 (hreg : net.RegPW) (t : ℕ) {P : Tag → Prop} (hP : ∀ a b, P a → net.N.rk b < net.N.rk a → P b)
    (hS : net.PrevSites Kk (fun _ => 1) t) (hSrow : net.RowSites Kk (fun _ => 1) t P) {e : RE Tag Vec}
    (he : e.RegPW net.Bdd) (hr : e.Reads P) (hse : e.Sites (net.SiteAt Kk (fun _ => 1) t)) :
    C fun u z => net.reR u z t e := by
  simpa only [reR_scaleLr_one] using
    reR_c hC hev (hC.const 1) hreg t hP (vpar_c hC hev (hC.const 1) hreg t hS) hSrow he hr hse

/-- The outer row of a use of the plain net, given its input row. -/
lemma oRow_c1 (hreg : net.RegPW) (k : Mat) (tr : Bool) {e : RE Tag Vec} (t : ℕ) (hS : net.PrevSites Kk (fun _ => 1) t)
    (hin : C fun u z => net.reR u z t e) (c : Fin (t * net.oP k + t * net.oP k + 1)) :
    C fun u z => net.oRow k tr e t u z c := by
  simpa only [oRow, reR_scaleLr_one] using
    soRow_c hC hev (hC.const 1) hreg k tr t hS (by simpa only [reR_scaleLr_one] using hin) c

omit hev in
/-- The input of slot j is in the class when the row expression of its use is. -/
lemma phiR_c (j : ℕ) (hre : ∀ a t k e, net.lab j = some (a, t) → (net.ins a = .fwd k e ∨ net.ins a = .bwd k e) →
    C fun u z => net.reR u z t e) : C fun u z => net.phiR u z j := by
  unfold phiR
  rcases hl : net.lab j with _ | ⟨a, t⟩
  · exact hC.const 1
  · rcases hI : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
    · simp only [hI]
      exact hre a t k e hl (Or.inl hI)
    · simp only [hI]
      exact hre a t k e hl (Or.inr hI)
    · simp only [hI]
      exact hC.const 1
    · simp only [hI]
      exact hC.const 1

omit hev in
/-- The moment summand of slot j is in the class when the row expressions of its use are. -/
lemma psiR_c (j : ℕ) (hre : ∀ a t e e', net.lab j = some (a, t) → net.ins a = .mom e e' →
    (C fun u z => net.reR u z t e) ∧ C fun u z => net.reR u z t e') : C fun u z => net.psiR u z j := by
  unfold psiR
  rcases hl : net.lab j with _ | ⟨a, t⟩
  · exact hC.const 0
  · rcases hI : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
    · simp only [hI]
      exact hC.const 0
    · simp only [hI]
      exact hC.const 0
    · simp only [hI]
      exact hC.const 0
    · simp only [hI]
      exact hC.mul (hre a t e e' hl hI).1 (hre a t e e' hl hI).2

/-- The row expression of a use at step t is in the class, given the slot sites of its instruction. -/
lemma use_c1 (hreg : net.RegPW) {Pa : Tag → Tag → Prop}
    (hP : ∀ a b c, Pa a b → net.N.rk c < net.N.rk b → Pa a c) (hrd : ∀ a, (net.ins a).Reads (Pa a)) {a : Tag} {t : ℕ}
    {k : Mat} {e : RE Tag Vec} (hs : net.SlotSites Kk Pa a t) (hi : net.ins a = .fwd k e ∨ net.ins a = .bwd k e) :
    C fun u z => net.reR u z t e := by
  have he := hreg.ins a
  have hr := hrd a
  have hse := hs.2.2
  rcases hi with hi | hi <;> rw [hi] at he hr hse <;> exact reR_c1 hC hev hreg t (hP a) hs.1 hs.2.1 he hr hse

/-- The two row expressions of a moment at step t are in the class, given the slot sites of its instruction. -/
lemma mom_c1 (hreg : net.RegPW) {Pa : Tag → Tag → Prop}
    (hP : ∀ a b c, Pa a b → net.N.rk c < net.N.rk b → Pa a c) (hrd : ∀ a, (net.ins a).Reads (Pa a)) {a : Tag} {t : ℕ}
    {e e' : RE Tag Vec} (hs : net.SlotSites Kk Pa a t) (hi : net.ins a = .mom e e') :
    (C fun u z => net.reR u z t e) ∧ C fun u z => net.reR u z t e' := by
  have he := hreg.ins a
  have hr := hrd a
  have hse := hs.2.2
  rw [hi] at he hr hse
  exact ⟨reR_c1 hC hev hreg t (hP a) hs.1 hs.2.1 he.1 hr.1 hse.1,
    reR_c1 hC hev hreg t (hP a) hs.1 hs.2.1 he.2 hr.2 hse.2⟩

/-- The input of slot j is in the class, given the slot sites of its instruction. -/
lemma phiR_slot (hreg : net.RegPW) {Pa : Tag → Tag → Prop}
    (hP : ∀ a b c, Pa a b → net.N.rk c < net.N.rk b → Pa a c) (hrd : ∀ a, (net.ins a).Reads (Pa a)) (j : ℕ)
    (hS : ∀ a t, net.lab j = some (a, t) → net.SlotSites Kk Pa a t) : C fun u z => net.phiR u z j :=
  phiR_c hC j fun a t _ _ hl hI => use_c1 hC hev hreg hP hrd (hS a t hl) hI

/-- The moment summand of slot j is in the class, given the slot sites of its instruction. -/
lemma psiR_slot (hreg : net.RegPW) {Pa : Tag → Tag → Prop}
    (hP : ∀ a b c, Pa a b → net.N.rk c < net.N.rk b → Pa a c) (hrd : ∀ a, (net.ins a).Reads (Pa a)) (j : ℕ)
    (hS : ∀ a t, net.lab j = some (a, t) → net.SlotSites Kk Pa a t) : C fun u z => net.psiR u z j :=
  psiR_c hC j fun a t _ _ hl hI => mom_c1 hC hev hreg hP hrd (hS a t hl) hI

end Generic

end Net

end Calc

/-! ### Pseudo-Lipschitz row functionals -/

section PL

variable [Fintype Tag] [Fintype Vec] {net : Net Tag Mat Vec}

namespace Net

theorem genPL_reR (hreg : net.Reg) (t : ℕ) {e : RE Tag Vec} (he : e.Reg net.Bdd) :
    GenPL fun u z => net.reR u z t e :=
  reR_c1 genPLClass genPL_ev hreg.pw t (P := fun _ => True) (fun _ _ _ _ => trivial)
    (PrevSites.of_reg hreg (fun _ _ => RE.ker_lip) t) (RowSites.of_reg hreg (fun _ _ => RE.ker_lip) t _) he.pw
    (RE.reads_true e) (RE.RegWith.sites (fun _ _ h hs => RE.ker_lip h hs) e he)

theorem genPL_phiR (hreg : net.Reg) (j : ℕ) : GenPL fun u z => net.phiR u z j :=
  phiR_c genPLClass j fun a t _ e _ hI => genPL_reR hreg t (by
    have h := hreg.ins a
    rcases hI with hI | hI <;> rw [hI] at h <;> exact h)

theorem genPL_oRow (hreg : net.Reg) (k : Mat) (tr : Bool) {e : RE Tag Vec} (he : e.Reg net.Bdd) (t : ℕ)
    (c : Fin (t * net.oP k + t * net.oP k + 1)) : GenPL fun u z => net.oRow k tr e t u z c :=
  oRow_c1 genPLClass genPL_ev hreg.pw k tr t (PrevSites.of_reg hreg (fun _ _ => RE.ker_lip) t) (genPL_reR hreg t he) c

end Net

end PL

/-! ### Closeness -/

section Close

variable {M K : ℕ} {A Z A' Z' : Rows M} {U Zs : (Fin K → ℝ) → ℕ → ℝ} {C : RowFn → Prop} {Kk : PExpr 1 → RowFn → Prop}

/-- The row class in which the rows (A, Z) are compared with the rows (A', Z') obeying the LLN for it, events
    included: a kernel `p` of a close member q is close when `Kk p q`. -/
structure CloseCls (C : RowFn → Prop) (Kk : PExpr 1 → RowFn → Prop) (A Z A' Z' : Rows M)
    (U Zs : (Fin K → ℝ) → ℕ → ℝ) : Prop where
  cls : RowClass C Kk
  ev : ∀ e, C fun _ z => z e
  lln : RowsLLN C A' Z' U Zs
  expr : ∀ {q : RowFn} {p : PExpr 1}, RowClose A Z A' Z' q → C q → p.LipWF → Kk p q →
    RowClose A Z A' Z' fun u z => p.eval ![q u z]

private lemma rowClose_mul_comm {q r : RowFn} (h : RowClose A Z A' Z' fun u z => q u z * r u z) :
    RowClose A Z A' Z' fun u z => r u z * q u z := by
  simpa only [mul_comm] using h

/-- **A row expression of close rows, moments and vector parameters is close** (the rows and moments it reads in P;
    the moments are close random scalars, the vector parameters of `vmul` bounded), given the kernel sites. -/
lemma close_eval (hK : CloseCls C Kk A Z A' Z' U Zs) {bdd : Vec → Prop} {P : Tag → Prop}
    {ρ : (ℕ → ℝ) → (ℕ → ℝ) → Tag → ℝ} {μ : (ℕ → ℝ) → Tag → ℝ} {ω : (ℕ → ℝ) → (ℕ → ℝ) → Vec → ℝ}
    (hρ : ∀ b, P b → RowClose A Z A' Z' fun u z => ρ u z b) (hρP : ∀ b, C fun u z => ρ u z b)
    (hμP : ∀ b, C fun _ z => μ z b)
    (hμ : ∀ b, P b → ∃ α α' : RV M, SCl α α' ∧ (∀ n Ws i, μ (Z n Ws i) b = α n Ws) ∧
      ∀ n Ws i, μ (Z' n Ws i) b = α' n Ws)
    (hω : ∀ v, RowClose A Z A' Z' fun u z => ω u z v) (hωP : ∀ v, C fun u z => ω u z v)
    (hωB : ∀ v, bdd v → ∃ B, ∀ u z, |ω u z v| ≤ B) :
    ∀ e : RE Tag Vec, e.RegPW bdd → e.Reads P →
      e.Sites (fun p e' => Kk p fun u z => e'.eval (ρ u z) (μ z) (ω u z)) →
      RowClose A Z A' Z' fun u z => e.eval (ρ u z) (μ z) (ω u z) := by
  have hcP := fun (e : RE Tag Vec) he hs => hK.cls.eval (bdd := bdd) (P := fun _ => True) (fun b _ => hρP b) hμP hωP
    e he (RE.reads_true e) hs
  intro e
  induction e with
  | row a => exact fun _ hr _ => hρ a hr
  | vpar v => exact fun _ _ _ => hω v
  | cst c => exact fun _ _ _ => rowClose_const c
  | sum es ih => exact fun he hr hs => rowClose_sum fun i => ih i (he i) (hr i) (hs i)
  | scl σ ms e ih =>
      intro he hr hs
      obtain ⟨L, p, hσ⟩ := he.1
      choose α α' hα hE hI using fun j => hμ (ms j) (hr.1 j)
      exact hK.lln.rowClose_mul_scl (ih he.2 hr.2 hs) (hcP e he.2 hs)
        (SCl.vec_pl hα hσ) (σ := fun z => σ fun j => μ z (ms j)) (fun n Ws i => by simp only [hE])
        fun n Ws i => by simp only [hI]
  | lip g e ih => exact fun he hr hs => rowClose_comp (ih he.2 hr hs) he.1
  | bmul p e e' ih ih' =>
      intro he hr hs
      obtain ⟨B, hB⟩ := he.1
      exact rowClose_mul_comm (hK.lln.rowClose_mul_bdd (ih' he.2.2.2.2 hr.2 hs.2.2)
        (hK.expr (ih he.2.2.2.1 hr.1 hs.2.1) (hcP e he.2.2.2.1 hs.2.1) he.2.1 hs.1)
        (hcP e' he.2.2.2.2 hs.2.2) ((abs_nonneg _).trans (hB 0)) fun u z => hB _)
  | vmul v e ih =>
      intro he hr hs
      obtain ⟨B, hB⟩ := hωB v he.1
      exact rowClose_mul_comm (hK.lln.rowClose_mul_bdd (ih he.2 hr hs) (hω v)
        (hcP e he.2 hs)
        ((abs_nonneg _).trans (hB (fun _ => 0) (fun _ => 0))) fun u z => hB u z)

variable [Fintype Tag] [Fintype Vec] {net : Net Tag Mat Vec}

namespace Net

/-- The rows of a coordinate are close once the matrix-use outputs, the moments and the vector parameters they read
    are, given the kernel sites. -/
lemma close_rowVal (hK : CloseCls C Kk A Z A' Z' U Zs) (hreg : net.RegPW) (hwf : net.WF) (t : ℕ) {r : ℕ}
    {fb : (ℕ → ℝ) → (ℕ → ℝ) → Tag → ℝ} {μ : (ℕ → ℝ) → Tag → ℝ} {w : (ℕ → ℝ) → (ℕ → ℝ) → Vec → ℝ}
    (hfbP : ∀ b, C fun u z => fb u z b) (hμP : ∀ b, C fun _ z => μ z b) (hwP : ∀ v, C fun u z => w u z v)
    (hwB : ∀ v, net.Bdd v → ∃ B, ∀ u z, |w u z v| ≤ B)
    (hs : ∀ a e, net.ins a = .row e → e.Sites fun p e' => Kk p fun u z => e'.eval
      (fun c => if net.N.rk c < net.N.rk a then net.rowVal (fb u z) (μ z) (w u z) c else 0) (μ z) (w u z))
    (hfb : ∀ b, net.N.rk b < r → RowClose A Z A' Z' fun u z => fb u z b)
    (hmom : ∀ b, net.N.rk b < r → ∃ α α' : RV M, SCl α α' ∧ (∀ n Ws i, μ (Z n Ws i) b = α n Ws) ∧
      ∀ n Ws i, μ (Z' n Ws i) b = α' n Ws)
    (hw : ∀ v, RowClose A Z A' Z' fun u z => w u z v) :
    ∀ a, net.N.rk a < r → RowClose A Z A' Z' fun u z => net.rowVal (fb u z) (μ z) (w u z) a := by
  intro a
  induction h : net.N.rk a using Nat.strong_induction_on generalizing a with
  | _ k ih =>
  intro ha'
  have ha : net.N.rk a < r := by omega
  rcases hI : net.ins a with ⟨k', e⟩ | ⟨k', e⟩ | e | ⟨e, e'⟩
  · simp only [rowVal_of_fwd hI]
    exact hfb a ha
  · simp only [rowVal_of_bwd hI]
    exact hfb a ha
  · simp only [rowVal_of_row hI]
    have he := hreg.ins a
    have hR := hwf a
    rw [hI] at he hR
    refine close_eval (bdd := net.Bdd) (P := fun b => net.N.rk b < net.N.rk a) hK
      (ρ := fun u z b => if _h : net.N.rk b < net.N.rk a then net.rowVal (fb u z) (μ z) (w u z) b else 0)
      (μ := μ) (fun b hb => ?_) (fun b => ?_) hμP (fun b hb => hmom b (hb.trans ha)) hw hwP hwB e he hR
      (hs a e hI)
    · simp only [hb, ↓reduceDIte]
      exact ih _ (h ▸ hb) b rfl (hb.trans ha)
    · by_cases hb : net.N.rk b < net.N.rk a
      · simp only [hb, ↓reduceDIte]
        exact Net.rowVal_c hK.cls hreg (P := fun _ => True) (fun _ _ _ _ => trivial) hfbP hμP hwP
          (fun a e _ hI => hs a e hI) b trivial
      · simp only [hb, ↓reduceDIte]
        exact hK.cls.const 0
  · simp only [rowVal_of_mom hI]
    exact rowClose_const 0

end Net

end Close

end TensorEngine.Programs.AdamNet
