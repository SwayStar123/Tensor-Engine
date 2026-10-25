/- Closeness of the executed and the ideal attention Adam programs: the setting (mirrors `AdamMlp.CloseBase`).

   On the same matrices, a row functional q is evaluated on the executed rows (`eq`) and on the ideal rows (`iq`);
   `CQ q` says they are close in mean square. The ideal side is controlled by the LLN for ideal rows (`msBdd_iq`,
   `bdd4_iq`, `toConst_mI` for every `GenPL` q). The moment events of both programs are averages of their summands
   (`mE`, `mI`, `aZ_mom`, `idZ_mom'`), and the scalars built from them (attention weights `PE`, score signals `dSE`,
   outputs) are close random scalars (`InProb.SCl`) once the moments are. -/
import TensorEngine.Proofs.AttentionAdam.Cols
import TensorEngine.Proofs.AttentionAdam.IdealExec
import TensorEngine.Proofs.AttentionAdam.ScalarClose
import TensorEngine.Proofs.Programs.Adam.CloseBase

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open Stab GenX Limits InProb Ops

variable {S d : ℕ} (c : Cfg S d) (T : ℕ) (Of : OuterFns S)

/-- A row functional evaluated on the executed rows and on the ideal rows. -/
abbrev eq (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : RVec (K S d T + 4) := fun _ Ws i => q (aA c T Ws i) (aZ c T Ws i)
abbrev iq (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : RVec (K S d T + 4) := fun _ Ws i => q (idA c T Of Ws i) (idZ c T Of Ws i)

/-- The executed and the ideal values of q are close in mean square. -/
def CQ (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : Prop := Close (eq c T q) (iq c T Of q)

/-- The executed and the ideal moment of a slot: the averages of its summand. -/
def mE (s : Slot S d) : RV (K S d T + 4) := fun n Ws => (∑ l, psiSlot c s (aA c T Ws l) (aZ c T Ws l)) / n
def mI (s : Slot S d) : RV (K S d T + 4) := fun n Ws => (∑ l, psiSlot c s (idA c T Of Ws l) (idZ c T Of Ws l)) / n

variable {c T Of}

lemma aZ_mom {s : Slot S d} (hs : IsMom s) {n : ℕ} (Ws : Idx (K S d T + 4) n → ℝ) (i : Fin n) :
    aZ c T Ws i (idx s) = mE c T s n Ws := by
  rw [aZ_idx]
  cases s <;> first | rfl | exact absurd hs id

lemma idZ_mom' {s : Slot S d} (hs : IsMom s) (hK : idx s < K S d T) {n : ℕ} (Ws : Idx (K S d T + 4) n → ℝ)
    (i : Fin n) : idZ c T Of Ws i (idx s) = mI c T Of s n Ws := by
  rw [idZ_mom c T Of Ws hs i, idMo_idx c T Of Ws s hK]
  rfl

lemma close_trans {X Y Z : RVec (K S d T + 4)} (h1 : Close X Y) (h2 : Close Y Z) : Close X Z :=
  AdamMlp.close_trans h1 h2

/-! ### Pseudo-Lipschitz row functionals -/

/-- q is pseudo-Lipschitz in v whenever the row and the events are. -/
def GenPL (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : Prop :=
  ∀ (m : ℕ) (U Zs : (Fin m → ℝ) → ℕ → ℝ), (∀ b, Plx fun v => U v b) → (∀ e, Plx fun v => Zs v e) →
    Plx fun v => q (U v) (Zs v)

section GenPL

variable (hc : Reg c)
include hc

lemma idealPL_of_gen {Of : OuterFns S} (hO : OuterPL Of) {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPL q) :
    IdealPL c Of q := fun _ =>
  hq _ _ _ (fun b => plx_eg_right b) (plx_idealZ hc hO (fun b => plx_eg_right b) (fun b => plx_eg_left b))

omit hc in
lemma genPL_col (b : ℕ) : GenPL fun u _ => u b := fun _ _ _ hU _ => hU b
omit hc in
lemma genPL_ev (e : ℕ) : GenPL fun _ z => z e := fun _ _ _ _ hZ => hZ e
omit hc in
lemma GenPL.sub {q q' : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPL q) (hq' : GenPL q') :
    GenPL fun u z => q u z - q' u z := fun _ _ _ hU hZ => (hq _ _ _ hU hZ).sub (hq' _ _ _ hU hZ)
omit hc in
lemma GenPL.const_mul {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPL q) (a : ℝ) : GenPL fun u z => a * q u z :=
  fun _ _ _ hU hZ => (plx_const a).mul (hq _ _ _ hU hZ)
omit hc in
lemma genPL_mul {q q' : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPL q) (hq' : GenPL q') :
    GenPL fun u z => q u z * q' u z := fun _ _ _ hU hZ => (hq _ _ _ hU hZ).mul (hq' _ _ _ hU hZ)

lemma genPL_psiSlot (s : Slot S d) : GenPL (psiSlot c s) := fun _ _ _ hU hZ =>
  plx_psiSlot hc hU (E := base S d s.major) (fun e _ => hZ e) s le_rfl
lemma genPL_phiRow (k : ℕ) : GenPL (phiRow c k) := fun _ _ _ hU hZ =>
  plx_phiRow hc hU (E := k) (fun e _ => hZ e) k le_rfl
lemma genPL_oRow (o : Outer S) (t : ℕ) (k : Fin (t * S + t * S + 1)) :
    GenPL fun u z => oRow c o t u z k := fun _ _ _ hU hZ =>
  plx_oRow hc hU (E := base S d (oSlot o t : Slot S d).major) (fun e _ => hZ e) o t le_rfl k
omit hc in
lemma genPL_xR (μ : Fin 3) (t : ℕ) (p : Fin S) : GenPL fun u z => xR c u z μ t p := fun _ _ _ hU hZ =>
  plx_xR hU (E := base S d (7 + 10 * t)) (fun e _ => hZ e) le_rfl μ p
omit hc in
lemma genPL_yR (t : ℕ) (p : Fin S) : GenPL fun u z => yR c u z t p := fun _ _ _ hU hZ =>
  plx_yR hU (E := base S d (10 + 10 * t)) (fun e _ => hZ e) le_rfl p
lemma genPL_vR (t : ℕ) : GenPL fun u z => vR c u z t := fun _ _ _ hU hZ =>
  plx_vR hc hU (E := base S d (4 + 10 * t)) (fun e _ => hZ e) le_rfl
lemma genPL_gAR (t : ℕ) (p : Fin S) : GenPL fun u z => gAR c u z t p := fun _ _ _ hU hZ =>
  plx_gAR hc hU (E := base S d (13 + 10 * t)) (fun e _ => hZ e) le_rfl p
lemma genPL_lft (μ : Fin 4) (t : ℕ) (p : Fin S) : GenPL fun u z => lft c u z μ t p := fun _ _ _ hU hZ =>
  plx_lft hc hU (E := base S d (14 + 10 * t)) (fun e _ => hZ e) le_rfl μ p
omit hc in
lemma genPL_rgt (μ : Fin 4) (t : ℕ) (p : Fin S) : GenPL fun u z => rgt c u z μ t p := fun _ _ _ hU hZ =>
  plx_rgt hU (E := base S d (14 + 10 * t)) (fun e _ => hZ e) le_rfl μ p
omit hc in
lemma genPL_hR (p : Fin S) : GenPL fun u _ => hR c u p := fun _ _ _ hU _ => plx_hR hU p

end GenPL

/-! ### The ideal side -/

section Ideal

variable (hc : Reg c) (hO : OuterPL Of)
  (hRS : RankStableG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c Of) (idealPsi c Of) (K S d T))
include hc hO hRS

lemma ideal_lln1 (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) (hq : GenPL q) {f : ℝ → ℝ}
    (hf : Plx fun v : Fin 1 → ℝ => f (v 0)) :
    ToConst (M := K S d T + 4) (fun n Ws => (∑ i, f (iq c T Of q n Ws i)) / n)
      (∫ ξ, f (q (uStar c T Of ξ) (zStar c T Of ξ)) ∂(stdPi (K S d T))) := by
  obtain ⟨L, p, hpl⟩ := hf.pl
  exact ideal_rows_lln hc T hO hRS (fun _ : Fin 1 => q) (fun _ => idealPL_of_gen hc hO hq) (fun v => f (v 0)) hpl

lemma msBdd_iq (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) (hq : GenPL q) : MsBdd (iq c T Of q) :=
  (ideal_lln1 hc hO hRS q hq (f := fun x => x ^ 2) (by
    simpa [sq] using (plx_coord (0 : Fin 1)).mul (plx_coord (0 : Fin 1)))).bdd

lemma bdd4_iq (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) (hq : GenPL q) : Bdd4 (iq c T Of q) :=
  (ideal_lln1 hc hO hRS q hq (f := fun x => x ^ 4) (by
    have h := ((plx_coord (0 : Fin 1)).mul (plx_coord (0 : Fin 1))).mul
      ((plx_coord (0 : Fin 1)).mul (plx_coord (0 : Fin 1)))
    refine LocPL.congr (fun _ v => ?_) h
    ring)).bdd

/-- The ideal moment converges to its expectation over the limit rows. -/
lemma toConst_mI (s : Slot S d) :
    ToConst (mI c T Of s) (∫ ξ, psiSlot c s (uStar c T Of ξ) (zStar c T Of ξ) ∂(stdPi (K S d T))) :=
  ideal_lln1 hc hO hRS (psiSlot c s) (genPL_psiSlot hc s) (f := id) (plx_coord 0)

end Ideal

/-! ### Scalars of the moments -/

lemma abs_softmax_le (p : Fin S) (s : Fin S → ℝ) (q : Fin S) : |causalSoftmaxRow p s q| ≤ 1 := by
  rw [abs_of_nonneg (causalSoftmaxRow_nonneg p s q), ← causalSoftmaxRow_sum p s]
  exact single_le_sum (f := fun j => causalSoftmaxRow p s j) (fun j _ => causalSoftmaxRow_nonneg p s j) (mem_univ q)

variable (c T Of)

/-- The attention weights of the two programs. -/
def PE (t : ℕ) (p q : Fin S) : RV (K S d T + 4) := fun n Ws =>
  causalSoftmaxRow p (fun k => mE c T (.sc t p k) n Ws) q
def PI (t : ℕ) (p q : Fin S) : RV (K S d T + 4) := fun n Ws =>
  causalSoftmaxRow p (fun k => mI c T Of (.sc t p k) n Ws) q

/-- The score signals of the two programs. -/
def dSE (t : ℕ) (p q : Fin S) : RV (K S d T + 4) := fun n Ws =>
  causalSoftmaxBackRow p (fun k => mE c T (.sc t p k) n Ws) (fun k => mE c T (.dp t p k) n Ws) q
def dSI (t : ℕ) (p q : Fin S) : RV (K S d T + 4) := fun n Ws =>
  causalSoftmaxBackRow p (fun k => mI c T Of (.sc t p k) n Ws) (fun k => mI c T Of (.dp t p k) n Ws) q

variable {c T Of}

lemma pR_aZ {n : ℕ} (Ws : Idx (K S d T + 4) n → ℝ) (i : Fin n) (t : ℕ) (p q : Fin S) :
    pR (d := d) (aZ c T Ws i) t p q = PE c T t p q n Ws := by
  unfold pR scR PE
  simp only [aZ_mom (s := Slot.sc t p _) trivial]

lemma pR_idZ {t : ℕ} (ht : 8 + 10 * t ≤ 11 + 10 * T) {n : ℕ} (Ws : Idx (K S d T + 4) n → ℝ) (i : Fin n)
    (p q : Fin S) : pR (d := d) (idZ c T Of Ws i) t p q = PI c T Of t p q n Ws := by
  unfold pR scR PI
  congr 1
  funext k
  exact idZ_mom' (s := Slot.sc t p k) trivial (idx_lt_K T (by simp only [Slot.major]; omega)) Ws i

lemma dSR_aZ {n : ℕ} (Ws : Idx (K S d T + 4) n → ℝ) (i : Fin n) (t : ℕ) (p q : Fin S) :
    dSR (d := d) (aZ c T Ws i) t p q = dSE c T t p q n Ws := by
  unfold dSR scR dSE
  simp only [aZ_mom (s := Slot.sc t p _) trivial, aZ_mom (s := Slot.dp t p _) trivial]

lemma dSR_idZ {t : ℕ} (ht : t < T) {n : ℕ} (Ws : Idx (K S d T + 4) n → ℝ) (i : Fin n) (p q : Fin S) :
    dSR (d := d) (idZ c T Of Ws i) t p q = dSI c T Of t p q n Ws := by
  unfold dSR scR dSI
  congr 1
  · funext k
    exact idZ_mom' (s := Slot.sc t p k) trivial (idx_lt_K T (by simp only [Slot.major]; omega)) Ws i
  · funext k
    exact idZ_mom' (s := Slot.dp t p k) trivial (idx_lt_K T (by simp only [Slot.major]; omega)) Ws i

/-- Close moments make close attention weights and score signals. -/
lemma SCl_P {t : ℕ} {p : Fin S} (h : ∀ k, SCl (mE c T (.sc t p k)) (mI c T Of (.sc t p k))) (q : Fin S) :
    SCl (PE c T t p q) (PI c T Of t p q) :=
  SCl.vec_lip h (g := fun s => causalSoftmaxRow p s q) (L := 2) (B := 1)
    (fun x y => by rw [abs_sub_comm, norm_sub_rev]; exact AttnNet.softmaxRow_lip p q x y)
    (fun x => abs_softmax_le p x q)

lemma SCl_dS {t : ℕ} {p : Fin S} (hs : ∀ k, SCl (mE c T (.sc t p k)) (mI c T Of (.sc t p k)))
    (hd : ∀ k, SCl (mE c T (.dp t p k)) (mI c T Of (.dp t p k))) (q : Fin S) :
    SCl (dSE c T t p q) (dSI c T Of t p q) := by
  have e : ∀ (m : Fin S → Slot S d → RV (K S d T + 4)), (fun n Ws => causalSoftmaxBackRow p
      (fun k => m k (.sc t p k) n Ws) (fun k => m k (.dp t p k) n Ws) q) = fun n Ws =>
      causalSoftmaxRow p (fun k => m k (.sc t p k) n Ws) q * (m q (.dp t p q) n Ws -
        ∑ j, m j (.dp t p j) n Ws * causalSoftmaxRow p (fun k => m k (.sc t p k) n Ws) j) := fun m => by
    funext n Ws
    rw [causalSoftmaxBackRow_apply]
  have h1 := e (fun _ => mE c T)
  have h2 := e (fun _ => mI c T Of)
  unfold dSE dSI
  rw [h1, h2]
  exact (SCl_P hs q).mul ((hd q).sub (SCl.sum _ fun j _ => (hd j).mul (SCl_P hs j)))

end TensorEngine.Programs.AttentionAdam.Prog
