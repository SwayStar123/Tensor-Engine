import TensorEngine.Proofs.RankFree.GateLocal
import TensorEngine.Proofs.RankFree.MatrixLocal
import TensorEngine.Proofs.RankFree.SinglePivotDefs

open MeasureTheory Finset
open scoped Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

variable {M K L : ℕ} (P : Program M K L)

private lemma xin_eq_of_replay {S : Set ℕ} {t k j n a : ℕ}
    (hs : P.SinglePivot S t k) (hk : k < K) (hjk : j < k) (haj : a ≤ j)
    (G H : Fin n → Row j) (hrow : ∀ i (l : Fin j), l.val ≠ t → G i l = H i l) :
    GenX.xin P.input G a = GenX.xin P.input H a := by
  rw [GenX.xin, GenX.xin, dite_eq_left haj, dite_eq_left haj]
  by_cases ha : t < a
  · have hak : a < k := haj.trans_lt hjk
    have hgate : ¬ reads (P.φ a) t false := by
      intro h
      exact hs.noGatePath a ha hak (Relation.TransGen.single (by simpa [Program.edge] using h))
    funext i
    simp only [Program.input, ite_eq_left (hak.trans hk)]
    exact gate_eq_of_omitted_coordinate P
      (fun i l => G i (Fin.castLE haj l)) (fun i l => H i (Fin.castLE haj l))
      (fun i l hl => hrow i (Fin.castLE haj l) hl)
      hgate (fun j hj => hs.noScalarPath a j ha hak.le hj) i
  · have he : (fun i (l : Fin a) => G i (Fin.castLE haj l)) =
        fun i (l : Fin a) => H i (Fin.castLE haj l) := by
      funext i l
      exact hrow i (Fin.castLE haj l) (Nat.ne_of_lt (l.isLt.trans_le (Nat.le_of_not_gt ha)))
    rw [he]

/-- Omitting an innovation changes no other G-var in the protected interval.
The second invariant tracks the answers for matrices distinct from the pivot matrix. -/
lemma resRows_agree_outside_pivot {S : Set ℕ} {t k n : ℕ}
    (hs : P.SinglePivot S t k) (hk : k < K) {j : ℕ} (hjk : j ≤ k)
    (E E' : Fin n → Row j)
    (hE : ∀ i (l : Fin j), l.val ≠ t → E i l = E' i l) :
    (∀ (l : Fin j), l.val ≠ t → ∀ i, P.resRows j n E i l = P.resRows j n E' i l) ∧
    (∀ (l : Fin j), P.mat l ≠ P.mat t →
      ∀ i, GenX.ansS P.mat P.tr P.input j E i l = GenX.ansS P.mat P.tr P.input j E' i l) := by
  induction j with
  | zero => exact ⟨fun l => l.elim0, fun l => l.elim0⟩
  | succ j ih =>
    have hj : j < k := hjk
    by_cases hjt : j < t
    · have he : E = E' := by
        funext i l
        exact hE i l (Nat.ne_of_lt ((Nat.le_of_lt_succ l.isLt).trans_lt hjt))
      subst E'
      exact ⟨fun _ _ _ => rfl, fun _ _ _ => rfl⟩
    · have hpref := ih hj.le (initCol E) (initCol E')
        (fun i l hl => hE i l.castSucc hl)
      let G := P.resRows j n (initCol E)
      let H := P.resRows j n (initCol E')
      have hX (a : ℕ) (ha : a ≤ j) : GenX.xin P.input G a = GenX.xin P.input H a :=
        xin_eq_of_replay P hs hk hj ha G H fun i l hl => hpref.1 l hl i
      have hstep (hne : j ≠ t) :
          GenX.newCoord P.mat P.tr P.input G (GenX.colOf (GenX.ansS P.mat P.tr P.input (j + 1) E)) =
            GenX.newCoord P.mat P.tr P.input H (GenX.colOf (GenX.ansS P.mat P.tr P.input (j + 1) E')) ∧
          GenX.ansStepS P.mat P.tr P.input G (lastCol E) =
            GenX.ansStepS P.mat P.tr P.input H (lastCol E') := by
        have hlast : lastCol E = lastCol E' := funext fun i => hE i (Fin.last j) hne
        have hM : P.mat j ≠ P.mat t := by
          rw [((cls_eq_opp_iff P.mat P.tr).1 hs.opposite.2).1]
          exact hs.noReuse j (lt_of_le_of_ne (not_lt.mp hjt) hne.symm) hj
        have hstepAns : GenX.ansStepS P.mat P.tr P.input G (lastCol E) =
            GenX.ansStepS P.mat P.tr P.input H (lastCol E') := by
          rw [hlast]
          exact ansStepS_matrix_congr P.mat P.tr P.input G H _ (fun a ha _ => hX a ha)
        refine ⟨newCoord_matrix_congr P.mat P.tr P.input G H _ _ (fun a ha _ => hX a ha) ?_, hstepAns⟩
        intro a ha hma
        funext i
        simp only [GenX.colOf, dite_eq_left (Nat.lt_succ_of_le ha)]
        rcases ha.lt_or_eq with hlt | he
        · change Fin.snoc (α := fun _ => ℝ) (GenX.ansS P.mat P.tr P.input j (initCol E) i)
              (GenX.ansStepS P.mat P.tr P.input G (lastCol E) i) (Fin.castSucc ⟨a, hlt⟩) =
            Fin.snoc (α := fun _ => ℝ) (GenX.ansS P.mat P.tr P.input j (initCol E') i)
              (GenX.ansStepS P.mat P.tr P.input H (lastCol E') i) (Fin.castSucc ⟨a, hlt⟩)
          simpa only [Fin.snoc_castSucc] using hpref.2 ⟨a, hlt⟩ (hma.trans_ne hM) i
        · subst a
          change Fin.snoc (α := fun _ => ℝ) (GenX.ansS P.mat P.tr P.input j (initCol E) i)
              (GenX.ansStepS P.mat P.tr P.input G (lastCol E) i) (Fin.last j) =
            Fin.snoc (α := fun _ => ℝ) (GenX.ansS P.mat P.tr P.input j (initCol E') i)
              (GenX.ansStepS P.mat P.tr P.input H (lastCol E') i) (Fin.last j)
          simpa only [Fin.snoc_last] using congrFun hstepAns i
      have hAns (U : Fin n → Row (j + 1)) :
          GenX.ansS P.mat P.tr P.input (j + 1) U = fun i =>
            Fin.snoc (α := fun _ => ℝ) (GenX.ansS P.mat P.tr P.input j (initCol U) i)
              (GenX.ansStepS P.mat P.tr P.input (P.resRows j n (initCol U)) (lastCol U) i) := rfl
      constructor
      · intro l
        refine Fin.lastCases ?_ (fun a => ?_) l
        · intro hne i
          simp only [Program.resRows, StableDeg.resGen_succ, Fin.snoc_last]
          exact congrFun (hstep hne).1 i
        · intro hne i
          simp only [Program.resRows, StableDeg.resGen_succ, Fin.snoc_castSucc]
          exact hpref.1 a hne i
      · intro l
        refine Fin.lastCases ?_ (fun a => ?_) l
        · intro hne i
          have hn : j ≠ t := fun h => hne (congrArg P.mat h)
          simp only [hAns, Fin.snoc_last]
          exact congrFun (hstep hn).2 i
        · intro hne i
          simp only [hAns, Fin.snoc_castSucc]
          exact hpref.2 a hne i

/-- Restricting a resampled execution only drops unused later innovations. -/
lemma resGen_firstCols {n j k : ℕ} (hjk : j ≤ k) (E : Fin n → Row k) :
    (fun i (a : Fin j) => P.resRows k n E i (Fin.castLE hjk a)) =
      P.resRows j n (StableDeg.firstCols hjk E) := by
  induction k, hjk using Nat.le_induction with
  | base => rfl
  | succ k h ih =>
    have hf : StableDeg.firstCols (n := n) (h.trans (Nat.le_succ k)) E =
        StableDeg.firstCols h (initCol E) := rfl
    rw [hf, ← ih (initCol E)]
    funext i a
    simp only [Program.resRows, StableDeg.resGen_succ]
    exact Fin.snoc_castSucc _ _ (Fin.castLE h a)

/-- The answer at any earlier use is its fresh Gaussian column, projected and pivot-masked. -/
lemma resAnswer_eq_maskedColumn {k n t : ℕ} (ht : t < k) (E : Fin n → Row k) :
    P.resAnswer E t = if P.resPivot E t = 0 then 0 else
      GenX.projOut P.mat P.tr P.input (P.resRows k n E) (oppClass P.mat P.tr t) t (GenX.colOf E t) := by
  have h := resGen_firstCols P ht.le E
  let G := P.resRows k n E
  let H := P.resRows t n (StableDeg.firstCols ht.le E)
  have hx (a : ℕ) (ha : a ≤ t) : GenX.xin P.input G a = GenX.xin P.input H a := by
    rw [GenX.xin, GenX.xin, dite_eq_left (ha.trans ht.le), dite_eq_left ha]
    congr 1
    funext i b
    exact congrFun (congrFun h i) (Fin.castLE ha b)
  have hd := (gs_congr (cls P.mat P.tr) (x := GenX.xin P.input G) (x' := GenX.xin P.input H) t hx).2.2.1
  have hq (j : Fin t) :
      GenX.qd (cls P.mat P.tr) P.input G j = GenX.qd (cls P.mat P.tr) P.input H j := by
    unfold GenX.qd
    rw [(gs_congr (cls P.mat P.tr) _ j (fun a ha => hx a (ha.trans j.isLt.le))).1]
  unfold Program.resAnswer
  rw [StableDeg.colOf_ansS P.mat P.tr ht E]
  have hl : lastCol (StableDeg.firstCols ht E) = GenX.colOf E t := by
    funext i
    simp only [lastCol, StableDeg.firstCols, GenX.colOf, dite_eq_left ht] <;> rfl
  rw [hl]
  change GenX.ansStepS P.mat P.tr P.input H (GenX.colOf E t) = _
  change _ = if gsNrm (cls P.mat P.tr) (GenX.xin P.input G) t = 0 then 0 else
      GenX.projOut P.mat P.tr P.input G (oppClass P.mat P.tr t) t (GenX.colOf E t)
  rw [hd]
  unfold GenX.ansStepS GenX.projOut
  simp only [hq]

private lemma newCoord_sub_pivot_congr {n t : ℕ} (G : Fin n → Row t) (a b : ℕ → Row n)
    (h : ∀ j < t, a j = b j) :
    GenX.newCoord P.mat P.tr P.input G a - gsNrm (cls P.mat P.tr) (GenX.xin P.input G) t • a t =
      GenX.newCoord P.mat P.tr P.input G b - gsNrm (cls P.mat P.tr) (GenX.xin P.input G) t • b t := by
  let c := cls P.mat P.tr
  let d := gsNrm c (GenX.xin P.input G) t
  let coef := cholRec c (GenX.empGram P.input G) t
  let rest (v : ℕ → Row n) (j : ℕ) : Row n :=
    ∑ i : Fin j, if c i = oppClass P.mat P.tr j then
      dotProduct (v i) (GenX.qd c P.input G j) • GenX.qd c P.input G i else 0
  have hrest (j : ℕ) (hj : j ≤ t) : rest a j = rest b j := by
    unfold rest
    exact Finset.sum_congr rfl fun i _ => by rw [h i (i.isLt.trans_le hj)]
  have hdiag : coef t = d := (gs_chol c (GenX.xin P.input G) t).2.symm
  have hnew (v : ℕ → Row n) :
      GenX.newCoord P.mat P.tr P.input G v - d • v t =
        (∑ j : Fin t, coef j • (v j + rest v j)) + d • rest v t := by
    change (∑ j : Fin (t + 1), coef j • (v j + rest v j)) - d • v t = _
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last, hdiag, smul_add]
    abel
  rw [hnew a, hnew b, hrest t le_rfl]
  exact congrArg (fun z => z + d • rest b t) (Finset.sum_congr rfl fun i _ => by
    rw [h i i.isLt, hrest i i.isLt.le])

lemma checkColumn_omit {k n t : ℕ} (ht : t < k) (E E' : Fin n → Row k)
    (h : ∀ i (l : Fin k), l.val ≠ t → E i l = E' i l) :
    P.checkColumn t E = P.checkColumn t E' := by
  let htk : t + 1 ≤ k := ht
  let F := StableDeg.firstCols htk E
  let H := StableDeg.firstCols htk E'
  have hinit : initCol F = initCol H := by
    funext i l
    exact h i (Fin.castLE htk l.castSucc) l.isLt.ne
  have hadapt (U : Fin n → Row k) :
      P.checkColumn t U =
        P.checkColumn t (StableDeg.firstCols htk U) := by
    have hrow := resGen_firstCols P htk U
    have hin : ∀ j ≤ t, GenX.xin P.input (P.resRows k n U) j =
        GenX.xin P.input (P.resRows (t + 1) n (StableDeg.firstCols htk U)) j := by
      intro j hj
      have hjk : j ≤ k := hj.trans ht.le
      have hjt : j ≤ t + 1 := hj.trans (Nat.le_succ t)
      rw [GenX.xin, GenX.xin, dite_eq_left hjk, dite_eq_left hjt]
      congr 1
      funext i b
      exact congrFun (congrFun hrow i) (Fin.castLE hjt b)
    have hu : GenX.colOf (P.resRows k n U) t =
        GenX.colOf (P.resRows (t + 1) n (StableDeg.firstCols htk U)) t := by
      funext i
      simp only [GenX.colOf, dite_eq_left ht, dite_eq_left (Nat.lt_succ_self t)]
      exact congrFun (congrFun hrow i) (Fin.last t)
    have hp := (gs_congr (cls P.mat P.tr)
      (x := GenX.xin P.input (P.resRows k n U))
      (x' := GenX.xin P.input (P.resRows (t + 1) n (StableDeg.firstCols htk U))) t hin).2.2.1
    unfold Program.checkColumn Program.resPivot Program.resAnswer
    rw [hu, hp, StableDeg.colOf_ansS P.mat P.tr htk U,
      StableDeg.colOf_ansS P.mat P.tr (le_rfl : t + 1 ≤ t + 1)] <;> rfl
  rw [hadapt E, hadapt E']
  change P.checkColumn t F = P.checkColumn t H
  let G := P.resRows t n (initCol F)
  let a := P.resAnswer F
  let b := P.resAnswer H
  have ha (j : ℕ) (hj : j < t) : a j = b j := by
    funext i
    simp only [a, b, GenX.colOf, dite_eq_left (hj.trans (Nat.lt_succ_self t))]
    change Fin.snoc (α := fun _ => ℝ) (GenX.ansS P.mat P.tr P.input t (initCol F) i)
      (GenX.ansStepS P.mat P.tr P.input (P.resRows t n (initCol F)) (lastCol F) i) (Fin.castSucc ⟨j, hj⟩) =
      Fin.snoc (α := fun _ => ℝ) (GenX.ansS P.mat P.tr P.input t (initCol H) i)
        (GenX.ansStepS P.mat P.tr P.input (P.resRows t n (initCol H)) (lastCol H) i) (Fin.castSucc ⟨j, hj⟩)
    simp only [Fin.snoc_castSucc, hinit]
  have he (U : Fin n → Row (t + 1)) :
      P.checkColumn t U =
        GenX.newCoord P.mat P.tr P.input (P.resRows t n (initCol U)) (P.resAnswer U) -
          gsNrm (cls P.mat P.tr) (GenX.xin P.input (P.resRows t n (initCol U))) t •
            P.resAnswer U t := by
    have hrow : GenX.colOf (P.resRows (t + 1) n U) t =
        GenX.newCoord P.mat P.tr P.input (P.resRows t n (initCol U)) (P.resAnswer U) := by
      funext i
      simp only [Program.resRows, StableDeg.resGen_succ, GenX.colOf, dite_eq_left (Nat.lt_succ_self t)]
      exact Fin.snoc_last _ _
    have hp := (gs_congr (cls P.mat P.tr)
      (x := GenX.xin P.input (P.resRows (t + 1) n U))
      (x' := GenX.xin P.input (P.resRows t n (initCol U))) t
        fun a ha => StableDeg.xin_resGen_succ P.mat P.tr ha U).2.2.1
    unfold Program.checkColumn Program.resPivot
    rw [hrow, hp]
  rw [he F, he H, ← hinit]
  exact newCoord_sub_pivot_congr P G a b ha

end TensorEngine.Programs.RankFree
