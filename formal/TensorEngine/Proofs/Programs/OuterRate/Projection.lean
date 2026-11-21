import TensorEngine.Proofs.Programs.General.X.MStein
import TensorEngine.Proofs.Programs.Initial.Encode
import TensorEngine.Proofs.Programs.OuterRate.Master
import TensorEngine.Proofs.Programs.OuterRate.VectorProgram

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterRate

namespace VectorProgram

variable {M v d : ℕ} (P : VectorProgram M v d)

/-- Skip the v constant registers used to generate the Gaussian inputs. -/
def column (v k : ℕ) : Fin (v + k + k) → Fin ((v + k) + (v + k)) :=
  Fin.append (fun j : Fin (v + k) => Fin.castAdd (v + k) j) (fun j : Fin k => Fin.natAdd (v + k) (Fin.natAdd v j))

def projectRow (v k : ℕ) (u : Fin ((v + k) + (v + k)) → ℝ) : Fin (v + k + k) → ℝ :=
  fun j => u (column v k j)

def encodedOrder (a : ℕ) : ℕ := if a < v then 0 else P.order (a - v)

/-- The fresh prefix acts on ones, and each later kernel reads only original columns. -/
def encodedKernel (t : Fin d → ℝ) : Outer.Kern P.encodedOrder := fun a u w =>
  if h : a < v then 1 else
    let project := fun row : Fin (a + a) → ℝ =>
      projectRow v (a - v) (fun j => row (Fin.cast (by omega) j))
    P.kernel t (a - v) (project u)
      (fun l => project (w (Fin.cast (by simp [encodedOrder, h]) l)))

theorem encodedKernel_pl (a : ℕ) : ∃ (L : ℝ) (p : ℕ), Limits.PLn
    (fun q : (Fin d → ℝ) × ((Fin (a + a) → ℝ) × Rows (P.encodedOrder a) (a + a)) =>
      P.encodedKernel q.1 a q.2.1 q.2.2) L p := by
  by_cases h : a < v
  · refine ⟨0, 0, ?_⟩
    intro x y
    simp [encodedKernel, h]
  · obtain ⟨L, p, hk⟩ := P.kernel_pl (a - v)
    -- The anchor and every summed row read the same original columns.
    let col (c : Fin (v + (a - v) + (a - v))) : Fin (a + a) :=
      Fin.cast (by omega) (column v (a - v) c)
    let slot (l : Fin (P.order (a - v))) : Fin (P.encodedOrder a) :=
      Fin.cast (by simp [encodedOrder, h]) l
    let A : ((Fin d → ℝ) × ((Fin (a + a) → ℝ) × Rows (P.encodedOrder a) (a + a))) →+
        ((Fin d → ℝ) × ((Fin (v + (a - v) + (a - v)) → ℝ) ×
          Rows (P.order (a - v)) (v + (a - v) + (a - v)))) :=
      { toFun := fun x => (x.1, (fun c => x.2.1 (col c)), fun l c => x.2.2 (slot l) (col c))
        map_zero' := rfl
        map_add' := fun _ _ => rfl }
    refine ⟨|L|, p, ?_⟩
    simp only [encodedKernel, dif_neg h]
    apply hk.comp_hom A
    intro x
    -- Coordinate restriction contracts each factor of the product sup norm.
    change max ‖x.1‖ (max ‖fun c => x.2.1 (col c)‖ ‖fun l c => x.2.2 (slot l) (col c)‖) ≤ ‖x‖
    refine max_le (norm_fst_le x) (max_le ?_ ?_)
    · refine (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2 fun c => ?_
      exact (norm_le_pi_norm x.2.1 (col c)).trans ((norm_fst_le x.2).trans (norm_snd_le x))
    · refine (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2 fun l => ?_
      refine (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2 fun c => ?_
      exact (norm_le_pi_norm (x.2.2 (slot l)) (col c)).trans
        ((norm_le_pi_norm x.2.2 (slot l)).trans ((norm_snd_le x.2).trans (norm_snd_le x)))

/-- The matrix blocks are the original matrices, the v fresh matrices, and one padding matrix. -/
def encoded : ScalarProgram (M + v + 1) d where
  mat a := if h : a < v then (Fin.natAdd M (⟨a, h⟩ : Fin v)).castSucc else
    match P.mat (a - v) with
    | some m => (Fin.castAdd v m).castSucc
    | none => Fin.last (M + v)
  tr := IV.encTr P.tr v
  σ := IV.encSig P.scale v
  order := P.encodedOrder
  kernel := P.encodedKernel
  kernel_pl := P.encodedKernel_pl

private theorem project_append (k : ℕ) (g h : Fin (v + k) → ℝ) :
    projectRow v k (Fin.append g h) = Fin.append g (fun b : Fin k => h (Fin.natAdd v b)) := by
  funext j
  refine Fin.addCases (fun c => ?_) (fun c => ?_) j <;>
    simp only [projectRow, column, Fin.append_left, Fin.append_right]

private theorem suffixOrder (k : ℕ) : P.encodedOrder (v + k) = P.order k := by
  simp only [encodedOrder, if_neg (show ¬ v + k < v by omega), Nat.add_sub_cancel_left]

private theorem suffixKernel (t : Fin d → ℝ) (k : ℕ) (u : Fin ((v + k) + (v + k)) → ℝ)
    (w : Rows (P.encodedOrder (v + k)) ((v + k) + (v + k))) :
    P.encodedKernel t (v + k) u w = P.kernel t k (projectRow v k u)
      (fun l => projectRow v k (w (Fin.cast (P.suffixOrder k).symm l))) := by
  unfold encodedKernel
  rw [dif_neg (show ¬ v + k < v by omega)]
  -- Transport both the tuple length and its kernel along the subtraction identity.
  have transport (b : ℕ) (hb : b = k) (e : (v + b) + (v + b) = (v + k) + (v + k))
      (o : P.order b = P.encodedOrder (v + k)) :
      P.kernel t b (projectRow v b (fun j => u (Fin.cast e j)))
          (fun l => projectRow v b (fun j => w (Fin.cast o l) (Fin.cast e j))) =
        P.kernel t k (projectRow v k u) (fun l => projectRow v k (w (Fin.cast (P.suffixOrder k).symm l))) := by
    subst b
    rfl
  exact transport _ (Nat.add_sub_cancel_left (n := v) (m := k)) (by omega)
    (by rw [Nat.add_sub_cancel_left, P.suffixOrder])

private theorem vstat_reindex {m n a r s : ℕ} (hr : r = s) (R : Rows n m)
    (π : (Fin m → ℝ) → (Fin a → ℝ)) (f : Rows s a → ℝ) :
    Outer.vstat (fun w => f (fun l => π (w (Fin.cast hr.symm l)))) R =
      Outer.vstat f (fun i => π (R i)) := by
  subst s
  rfl

/-- Equality for every realized scalar and matrix, including every transposed or repeated use. -/
theorem project_executedRows (k n : ℕ) (x : Input (M + v + 1) d n) :
    (fun i => projectRow v k (P.encoded.executedRows (v + k) n x i)) =
      P.executedRows (decodeVectorInput 1 x) k := by
  let G := fun a => Outer.exG P.encoded.mat P.encoded.tr P.encoded.σ P.encodedOrder
    (P.encodedKernel x.2) n a x.1
  let H := fun a => Outer.reg P.encodedOrder (P.encodedKernel x.2) (G a)
  -- Evaluate column a at horizon b on its known input vector.
  have evalCol {a b : ℕ} (hab : a < b) (i : Fin n) (y : Fin n → ℝ)
      (hy : GenX.xin (Outer.xO P.encodedOrder (P.encodedKernel x.2) P.encoded.σ) (G a) a = y) :
      G b i ⟨a, hab⟩ = (if P.encoded.tr a then
        Ops.linearT (1 / Real.sqrt n) (blk x.1 (P.encoded.mat a)) y
      else Ops.linear (1 / Real.sqrt n) (blk x.1 (P.encoded.mat a)) y) i := by
    subst y
    exact GenX.gvarsT_col P.encoded.mat P.encoded.tr
      (Outer.xO P.encodedOrder (P.encodedKernel x.2) P.encoded.σ) x.1 hab i
  have restrictG {a b : ℕ} (hab : a ≤ b) :
      (fun i (c : Fin a) => G b i (Fin.castLE hab c)) = G a :=
    GenX.gvarsT_restrict P.encoded.mat P.encoded.tr _ x.1 hab
  have restrictH {a b c : ℕ} (hab : a ≤ b) (hc : c ≤ a) : H b c = H a c :=
    (Outer.reg_restrict (r := P.encodedOrder) (ψ := P.encodedKernel x.2) (G b) hab c hc).symm.trans
      (congrArg (fun A => Outer.reg P.encodedOrder (P.encodedKernel x.2) A c) (restrictG hab))
  have rowEq (a : ℕ) (i : Fin n) : projectRow v a (P.encoded.executedRows (v + a) n x i) =
      Fin.append (G (v + a) i) (fun b : Fin a => H (v + a) (v + (b : ℕ)) i) := by
    -- At its own horizon the executed row appends all registers to the full G-var row.
    change projectRow v a (Fin.append (G (v + a) i) (fun c : Fin (v + a) => H (v + a) c i)) = _
    exact project_append (v := v) a (G (v + a) i) (fun c => H (v + a) c i)
  induction k with
  | zero =>
    funext i
    rw [rowEq, Fin.append_right_nil _ _ rfl]
    funext j
    have hj : (j : ℕ) < v := j.isLt
    -- At order zero the sum has exactly one index, the empty tuple.
    have hone (l : Fin n) : H j j l = 1 := by
      have horder : P.encodedOrder j = 0 := if_pos hj
      change Outer.reg _ _ (G j) j l = 1
      rw [Outer.reg_of_le _ _ _ le_rfl]
      calc
        _ = (∑ _ : Fin (P.encodedOrder j) → Fin n, (1 : ℝ)) / (n : ℝ) ^ P.encodedOrder j := by
          simp only [encodedKernel, dif_pos hj]
        _ = 1 := by rw [horder, Fintype.sum_unique, pow_zero, div_one]
    have hx : GenX.xin (Outer.xO P.encodedOrder (P.encodedKernel x.2) P.encoded.σ) (G j) j =
        fun _ => 1 := by
      rw [Outer.xin_xO _ _ le_rfl]
      funext l
      change P.encoded.σ j * H j j l = 1
      have hσ : P.encoded.σ j = 1 := if_pos hj
      rw [hone l, hσ, mul_one]
    -- The forward product on ones uses the same fresh block as the decoder.
    change G v i j = IV.xiOf (M := M) (d := v) (IV.restr x.1) i j
    have ht : P.encoded.tr j = false := if_pos hj
    have hm : P.encoded.mat j = (Fin.natAdd M j).castSucc := dif_pos hj
    -- The index constructed by evalCol has the same value as j.
    have hindex : j = (⟨(j : ℕ), hj⟩ : Fin v) := Fin.ext rfl
    calc
      G v i j = G v i ⟨(j : ℕ), hj⟩ := congrArg (G v i) hindex
      -- The prefix orientation selects the forward product on this block.
      _ = Ops.linear (1 / Real.sqrt n) (blk x.1 (Fin.natAdd M j).castSucc) (fun _ => 1) i := by
        simpa only [ht, hm, Bool.false_eq_true, if_false] using
          (evalCol (a := (j : ℕ)) (b := v) hj i (fun _ => 1) hx)
      _ = IV.xiOf (M := M) (d := v) (IV.restr x.1) i j := rfl
  | succ k ih =>
    let R := P.executedRows (decodeVectorInput 1 x) k
    let h := fun i => Outer.vstat (P.kernel x.2 k (R i)) R
    have prev (i) : Fin.append (G (v + k) i) (fun b : Fin k => H (v + k) (v + (b : ℕ)) i) = R i :=
      (rowEq k i).symm.trans (congrFun ih i)
    -- Project the anchor and all summed rows in the new register.
    have hnew (i) : H (v + k) (v + k) i = h i := by
      let E := P.encoded.executedRows (v + k) n x
      change Outer.reg _ _ (G (v + k)) (v + k) i = _
      rw [Outer.reg_of_le _ _ _ le_rfl]
      change Outer.vstat (P.encodedKernel x.2 (v + k) (E i)) E = _
      have hk := funext (P.suffixKernel x.2 k (E i))
      rw [hk, vstat_reindex (P.suffixOrder k) E (projectRow v k) (P.kernel x.2 k _), congrFun ih i]
      exact congrArg (Outer.vstat (P.kernel x.2 k (R i))) ih
    funext i
    rw [rowEq, executedRows]
    -- Identify the two blocks independently, retaining all previous columns in each.
    apply congrArg₂ Fin.append
    · funext j
      refine Fin.lastCases ?_ (fun c => ?_) j
      · conv_rhs => rw [Fin.snoc_last]
        have hx : GenX.xin (Outer.xO P.encodedOrder (P.encodedKernel x.2) P.encoded.σ)
            (G (v + k)) (v + k) = fun l => P.encoded.σ (v + k) * h l := by
          rw [Outer.xin_xO _ _ le_rfl]
          funext l
          exact congrArg (P.encoded.σ (v + k) * ·) (hnew l)
        -- The last coordinate at the successor horizon is column v + k on the scaled register.
        change G ((v + k) + 1) i (Fin.last (v + k)) = _
        refine (evalCol (b := (v + k) + 1) (Nat.lt_succ_self (v + k)) i _ hx).trans ?_
        have hlt : ¬ v + k < v := by omega
        -- Beyond the prefix, the orientation, matrix label and scale all read native line k.
        simp only [encoded, IV.encTr, IV.encSig, dif_neg hlt, if_neg hlt, Nat.add_sub_cancel_left, scale]
        cases hm : P.mat k with
        | none =>
          -- A register-only line applies the padding matrix to the zero vector.
          cases ht : P.tr k <;> simp [Ops.linear_apply, Ops.linearT_apply]
        | some m =>
          -- Decoding restricts to the very same block and preserves the register input.
          rfl
      · conv_rhs => rw [Fin.snoc_castSucc]
        have hc := congrFun (congrFun (restrictG (Nat.le_succ (v + k))) i) c
        exact hc.trans (by simpa only [Fin.append_left] using congrFun (prev i) (Fin.castAdd k c))
    · funext j
      refine Fin.lastCases ?_ (fun c => ?_) j
      · conv_rhs => rw [Fin.snoc_last]
        exact (congrFun (restrictH (Nat.le_succ (v + k)) (le_refl (v + k))) i).trans (hnew i)
      · conv_rhs => rw [Fin.snoc_castSucc]
        have hc := congrFun (restrictH (Nat.le_succ (v + k)) (Nat.add_le_add_left c.isLt.le v)) i
        exact hc.trans (by simpa only [Fin.append_right] using congrFun (prev i) (Fin.natAdd (v + k) c))

private theorem chol_labels {m n : ℕ} (c : ℕ → Fin m) (c' : ℕ → Fin n)
    (eqc : ∀ i j, c i = c j ↔ c' i = c' j) (Γ : ℕ → ℕ → ℝ) (i j : ℕ) :
    cholRec c Γ i j = cholRec c' Γ i j := by
  induction i using Nat.strong_induction_on generalizing j with
  | h i hi =>
    induction j using Nat.strong_induction_on with
    | h j hj =>
      rcases lt_trichotomy j i with h | h | h
      · by_cases hc : c j = c i
        · rw [cholRec_lt_same _ _ h hc, cholRec_lt_same _ _ h ((eqc _ _).1 hc)]
          simp only [eqc, hi j h, fun t : Fin j => hj t t.isLt]
        · rw [cholRec_lt_ne _ _ h hc, cholRec_lt_ne _ _ h (fun e => hc ((eqc _ _).2 e))]
      · subst j
        rw [cholRec_diag, cholRec_diag]
        simp only [eqc, fun t : Fin i => hj t t.isLt]
      · rw [cholRec_gt _ _ h, cholRec_gt _ _ h]

private theorem sum_on_uses {j : ℕ} (p p' : Fin j → Prop) [DecidablePred p] [DecidablePred p']
    (F F' : Fin j → ℝ) (hp : ∀ s, p s ↔ p' s) (hF : ∀ s, p s → F s = F' s) :
    (∑ s, if p s then F s else 0) = ∑ s, if p' s then F' s else 0 := by
  refine Finset.sum_congr rfl fun s _ => ?_
  by_cases hs : p s
  · rw [if_pos hs, if_pos ((hp s).1 hs), hF s hs]
  · rw [if_neg hs, if_neg (fun e => hs ((hp s).2 e))]

-- A longer horizon can enable a reciprocal only on a direction unused in the common prefix.
private theorem zRow_prefix_labels {m n : ℕ} (A : ℕ → Fin m) (B : ℕ → Fin n)
    (labels : ∀ s t, A s = A t ↔ B s = B t) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (H : (j : ℕ) → (Fin j → ℝ) → ℝ) {J K : ℕ} (hJK : J ≤ K) :
    Outer.zRow A tr σ K J H = Outer.zRow B tr σ J J H := by
  let φ := Outer.phiH H
  let θ := GenX.thetaStarG A tr σ φ Outer.psi0 K
  let θ' := GenX.thetaStarG B tr σ φ Outer.psi0 J
  let S := fun a => GenX.stG A tr σ φ a (θ a)
  let S' := fun a => GenX.stG B tr σ φ a (θ' a)
  let live := usedLater A J
  let slot := fun (q : Fin 5) (s : ℕ) => q = 0 ∨ q = 2 ∨ (q = 3 ∧ live s)
  -- Frozen inputs ignore the moment slots, including when the two parameter arrays differ.
  have inp {m b : ℕ} (p p' : GenX.ParG m) (a : ℕ) (u : Fin b → ℝ) :
      GenX.inpM σ φ p b a u = GenX.inpM σ φ p' b a u := by
    by_cases h : a ≤ b
    · simp only [GenX.inpM, dif_pos h, φ, Outer.phiH]
    · simp only [GenX.inpM, dif_neg h]
  have ansA (a : ℕ) {b : ℕ} (U : Fin b → Fin 2 → ℝ) (f : ℕ → ℝ) (t : ℕ) :
      GenX.aRow A tr (θ a) U f t = f t := GenX.aRow_star A tr σ φ Outer.psi0 U f t
  have ansB (a : ℕ) {b : ℕ} (U : Fin b → Fin 2 → ℝ) (f : ℕ → ℝ) (t : ℕ) :
      GenX.aRow B tr (θ' a) U f t = f t := GenX.aRow_star B tr σ φ Outer.psi0 U f t
  have same (s t) : cls A tr s = cls A tr t ↔ cls B tr s = cls B tr t := by
    simp only [GenX.cls_eq_iff, labels]
  have opp (s t) : cls A tr s = oppClass A tr t ↔ cls B tr s = oppClass B tr t := by
    simp only [GenX.cls_eq_opp_iff, labels]
  have later {s t} (hs : s < t) (ht : t < J) (he : A s = A t) : live s :=
    GenX.usedLater_of A hs ht he.symm
  have sumSame {j : ℕ} (hj : j < J) (F F' : Fin j → ℝ) (hf : ∀ s : Fin j, live s → F s = F' s) :=
    sum_on_uses (fun s : Fin j => cls A tr s = cls A tr j) (fun s => cls B tr s = cls B tr j)
      F F' (fun s => same s j) (fun s e => hf s (later s.isLt hj ((GenX.cls_eq_iff A tr).1 e).1))
  have sumOpp {j : ℕ} (hj : j < J) (F F' : Fin j → ℝ) (hf : ∀ s : Fin j, live s → F s = F' s) :=
    sum_on_uses (fun s : Fin j => cls A tr s = oppClass A tr j) (fun s => cls B tr s = oppClass B tr j)
      F F' (fun s => opp s j) (fun s e => hf s (later s.isLt hj ((GenX.cls_eq_opp_iff A tr).1 e).1))
  -- Compare all G-vars, and the direction and reciprocal slots that a later prefix line can read.
  have agree (k : ℕ) (hk : k ≤ J) :
      (∀ q s t, slot q s → GenX.pg (θ k) q s t = GenX.pg (θ' k) q s t) ∧
      (∀ e, GenX.zG A tr σ φ k (θ k) e = GenX.zG B tr σ φ k (θ' k) e) ∧
      (∀ e (s : Fin k), live s → S k e s 1 = S' k e s 1) := by
    induction k with
    | zero =>
      exact ⟨fun _ _ _ _ => rfl, fun _ => rfl, fun _ s => s.elim0⟩
    | succ k ih =>
      have hkJ : k < J := hk
      obtain ⟨oldP, oldZ, oldD⟩ := ih hkJ.le
      have dir (e : Fin k → ℝ) {s : ℕ} (hs : s < k) (hl : live s) :
          sg (S k e) 1 s = sg (S' k e) 1 s := by
        simpa only [sg, dif_pos hs] using oldD e ⟨s, hs⟩ hl
      -- Moment-free inputs read only G-vars, so the entire input Gram matrix agrees.
      have gram : GenX.gramG A tr σ φ k (θ k) = GenX.gramG B tr σ φ k (θ' k) := by
        funext a b
        unfold GenX.gramG
        simp only [oldZ, inp (θ k) (θ' k)]
      have chol (s t) : cholRec (cls A tr) (GenX.gramG A tr σ φ k (θ k)) s t =
          cholRec (cls B tr) (GenX.gramG B tr σ φ k (θ' k)) s t := by
        rw [gram]
        exact chol_labels _ _ same _ s t
      have row (t : Fin (k + 1)) (q : Fin 5) (hq : slot q k) :
          GenX.newRowStar A tr σ φ Outer.psi0 K k (θ k) t q =
            GenX.newRowStar B tr σ φ Outer.psi0 J k (θ' k) t q := by
        rcases hq with rfl | rfl | ⟨rfl, hl⟩
        · exact chol k t
        · change (if cls A tr t = oppClass A tr k then _ else 0) =
              (if cls B tr t = oppClass B tr k then _ else 0)
          by_cases hc : cls A tr t = oppClass A tr k
          · rw [if_pos hc, if_pos ((opp _ _).1 hc)]
            apply congrArg₂ (· - ·)
            · simp only [ansA, ansB, oldZ, inp (θ k) (θ' k)]
            · apply sumSame hkJ
              intro u hu
              simp only [chol, ansA, ansB]
              exact congrArg (fun f : (Fin k → ℝ) → ℝ =>
                cholRec (cls B tr) (GenX.gramG B tr σ φ k (θ' k)) k u *
                  ∫ ξ, eg ξ t * f ξ ∂(stdPi k)) (funext fun e => dir e u.isLt hu)
          · rw [if_neg hc, if_neg (fun e => hc ((opp _ _).2 e))]
        · obtain ⟨j, hj, he⟩ := hl
          obtain ⟨hkj, hjJ⟩ := Finset.mem_Ioo.1 hj
          have hA := GenX.usedLater_of A hkj (hjJ.trans_le hJK) he
          have hB := GenX.usedLater_of B hkj hjJ ((labels j k).1 he)
          change (if (t : ℕ) = k ∧ usedLater A K k then _ else 0) =
            (if (t : ℕ) = k ∧ usedLater B J k then _ else 0)
          simp only [hA, hB, and_true, chol]
      have par (q : Fin 5) (s t : ℕ) (hq : slot q s) :
          GenX.pg (θ (k + 1)) q s t = GenX.pg (θ' (k + 1)) q s t := by
        change GenX.pg (GenX.growP (θ k) _) q s t = GenX.pg (GenX.growP (θ' k) _) q s t
        by_cases hs : s < k + 1
        · by_cases ht : t < k + 1
          · rcases (show s < k ∨ s = k by omega) with hs | rfl
            · rcases (show t < k ∨ t = k by omega) with ht | rfl
              · rw [GenX.pg_growP_old _ _ q hs ht, GenX.pg_growP_old _ _ q hs ht]
                exact oldP q s t hq
              · rw [GenX.pg_growP_pad _ _ q hs, GenX.pg_growP_pad _ _ q hs]
            · rw [GenX.pg_growP_new _ _ q ht, GenX.pg_growP_new _ _ q ht]
              exact row ⟨t, ht⟩ q hq
          · simp only [GenX.pg, dif_pos hs, dif_neg ht]
        · simp only [GenX.pg, dif_neg hs]
      have L := fun s t => par 0 s t (Or.inl rfl)
      have C := fun s t => par 2 s t (Or.inr (Or.inl rfl))
      have lam := fun s (hl : live s) => par 3 s s (Or.inr (Or.inr ⟨rfl, hl⟩))
      -- The inner direction reads of a revealed column all come from earlier opposite uses.
      have gamma (e : Fin k → ℝ) (f : ℕ → ℝ) (s : Fin k) (hs : live s) :
          GenX.gamRow A tr (θ (k + 1)) (S k e) f s =
            GenX.gamRow B tr (θ' (k + 1)) (S' k e) f s := by
        unfold GenX.gamRow
        rw [lam s hs, L, ansA, ansB]
        apply congrArg (fun x : ℝ => GenX.pg (θ' (k + 1)) 3 s s *
          (GenX.pg (θ' (k + 1)) 0 s s * f s + x))
        apply sumOpp (s.isLt.trans hkJ)
        intro t ht
        rw [C, dir e (t.isLt.trans s.isLt) ht]
      have newG (e : Fin k → ℝ) (f : ℕ → ℝ) :
          GenX.newG A tr (θ (k + 1)) (S k e) f = GenX.newG B tr (θ' (k + 1)) (S' k e) f := by
        unfold GenX.newG
        simp only [L, C, ansA, ansB]
        apply congrArg₂ (· + ·)
        · apply congrArg (fun x : ℝ => x + GenX.pg (θ' (k + 1)) 0 k k * f k)
          apply sumSame hkJ
          intro s hs
          rw [gamma e f s hs]
        · apply sumOpp hkJ
          intro s hs
          rw [dir e s.isLt hs]
      have newD (e : Fin k → ℝ) (hl : live k) :
          GenX.newD A tr σ φ (θ (k + 1)) (S k e) = GenX.newD B tr σ φ (θ' (k + 1)) (S' k e) := by
        have hz : (fun s => S k e s 0) = fun s => S' k e s 0 := oldZ e
        unfold GenX.newD
        rw [hz, lam k hl, inp (θ (k + 1)) (θ' (k + 1))]
        simp only [L]
        apply congrArg (fun x : ℝ => GenX.pg (θ' (k + 1)) 3 k k *
          (GenX.inpM σ φ (θ' (k + 1)) k k (fun s => S' k e s 0) - x))
        apply sumSame hkJ
        intro s hs
        rw [dir e s.isLt hs]
      have rest₁ : GenX.restP (θ (k + 1)) = θ k := GenX.restP_growP _ _
      have rest₂ : GenX.restP (θ' (k + 1)) = θ' k := GenX.restP_growP _ _
      refine ⟨par, ?_, ?_⟩
      · intro e
        funext s
        induction s using Fin.lastCases with
        | cast s =>
          simpa only [GenX.zG, GenX.stG, rest₁, rest₂, Fin.snoc_castSucc] using
            congrFun (oldZ (Fin.init e)) s
        | last =>
          simpa only [GenX.zG, GenX.stG, rest₁, rest₂, Fin.snoc_last, Matrix.cons_val_zero] using
            newG (Fin.init e) (eg e)
      · intro e s
        induction s using Fin.lastCases with
        | cast s =>
          intro hs
          simpa only [S, S', GenX.stG, rest₁, rest₂, Fin.snoc_castSucc] using oldD (Fin.init e) s hs
        | last =>
          intro hs
          simpa only [S, S', GenX.stG, rest₁, rest₂, Fin.snoc_last, Matrix.cons_val_one,
            Matrix.cons_val_zero] using newD (Fin.init e) hs
  exact funext (agree J le_rfl).2.1

private theorem encoded_labels (s t : ℕ) :
    P.encoded.mat s = P.encoded.mat t ↔ IV.encMat P.paddedMat v s = IV.encMat P.paddedMat v t := by
  -- In the IV layout padding precedes the fresh block; in the scalar layout it follows it.
  by_cases hs : s < v <;> by_cases ht : t < v <;>
    cases es : P.mat (s - v) <;> cases et : P.mat (t - v) <;>
    simp [encoded, IV.encMat, paddedMat, hs, ht, es, et, Fin.ext_iff] <;> omega

private theorem identity_encRow (k : ℕ) (u : Fin (v + k) → ℝ) :
    IV.encRow (0 : Fin v → ℝ) 1 u k = u := by
  funext i
  by_cases hi : (i : ℕ) < v
  · rw [IV.encRow, dif_pos hi]
    change 0 + ((1 : Matrix (Fin v) (Fin v) ℝ).mulVec (fun l => eg u l)) ⟨i, hi⟩ = u i
    rw [Matrix.one_mulVec, zero_add]
    exact GenX.eg_of_lt u i
  · rw [IV.encRow, dif_neg hi]
    exact GenX.eg_of_lt u i

private theorem gaussian_prefix (F : (a : ℕ) → (Fin a → ℝ) → ℝ)
    (H : (a : ℕ) → (Fin (v + a) → ℝ) → ℝ) {K k : ℕ} (hk : v + k ≤ K)
    (hf : ∀ a < v, ∀ u, F a u = 1) (hs : ∀ a < k, F (v + a) = H a) :
    Outer.zRow P.encoded.mat P.encoded.tr P.encoded.σ K (v + k) F = P.gaussianRow H k := by
  let φ := fun a (_ : Fin a → ℝ) (u : Fin (v + a) → ℝ) => H a u
  let ψ := fun a (_ : Fin a → ℝ) (_ : Fin (v + a) → ℝ) => (0 : ℝ)
  let E := fun a u => IV.encPhi (0 : Fin v → ℝ) 1 φ a 0 u
  have hφ : Outer.phiH E = IV.encPhi (0 : Fin v → ℝ) 1 φ := rfl
  have hψ : Outer.psi0 = IV.encPsi (0 : Fin v → ℝ) 1 ψ := by
    funext a m u
    unfold Outer.psi0 IV.encPsi
    split <;> rfl
  have he : ∀ a < v + k, F a = E a := by
    intro a ha
    by_cases h : a < v
    · funext u
      simp only [E, IV.encPhi, if_neg (show ¬ v ≤ a by omega), hf a h]
    · obtain ⟨b, rfl⟩ : ∃ b, a = v + b := ⟨a - v, by omega⟩
      funext u
      simp only [hs b (by omega), E, IV.encPhi_add, identity_encRow, φ]
  calc
    _ = Outer.zRow P.encoded.mat P.encoded.tr P.encoded.σ K (v + k) E := Outer.zRow_congr K he
    _ = Outer.zRow (IV.encMat P.paddedMat v) P.encoded.tr P.encoded.σ (v + k) (v + k) E :=
      zRow_prefix_labels _ _ P.encoded_labels _ _ E hk
    _ = _ := by
      funext e
      unfold gaussianRow IV.zV IV.thetaV Outer.zRow
      -- The encoded orientation and scale are the fields used by the IV recursion.
      simp only [identity_encRow, hφ, hψ, encoded, φ, ψ]

private theorem projected_frozenRow (F : (a : ℕ) → (Fin a → ℝ) → ℝ)
    (H : (a : ℕ) → (Fin (v + a) → ℝ) → ℝ) (k : ℕ) (hs : ∀ a < k, F (v + a) = H a)
    (u : Fin (v + k) → ℝ) :
    projectRow v k (Outer.rowF F (v + k) u) = frozenRow H k u := by
  rw [Outer.rowF, project_append, frozenRow]
  apply congrArg (Fin.append u)
  funext b
  -- Both registers read the first v + b coordinates of the same row.
  exact congrFun (hs b b.isLt) (fun j : Fin (v + (b : ℕ)) =>
    u (Fin.castLE (Nat.add_le_add_left b.isLt.le v) j))

private theorem vlim_reindex {m n a r s : ℕ} (hr : r = s) (E : (Fin n → ℝ) → Fin m → ℝ)
    (π : (Fin m → ℝ) → (Fin a → ℝ)) (f : Rows s a → ℝ) :
    Outer.vlim E r (fun w => f (fun l => π (w (Fin.cast hr.symm l)))) =
      Outer.vlim (fun e => π (E e)) s f := by
  subst s
  change Outer.vlim E r (fun w => f (fun l => π (w l))) = Outer.vlim (fun e => π (E e)) r f
  induction r with
  | zero =>
    apply congrArg f
    funext l
    exact l.elim0
  | succ r ih =>
    simp only [Outer.vlim]
    apply congrArg (fun g : (Fin n → ℝ) → ℝ => ∫ e, g e ∂(stdPi n))
    funext e
    -- Projection commutes with prepending the newly integrated row.
    calc
      _ = Outer.vlim E r (fun w => f (Fin.cons (π (E e)) (π ∘ w))) :=
        congrArg (Outer.vlim E r) (funext fun w => congrArg f (Fin.comp_cons π (E e) w))
      _ = _ := ih (fun w => f (Fin.cons (π (E e)) w))

/-- The fresh innovations supply the native Gaussian input kets on the same latent row. -/
theorem project_ketRow (k : ℕ) (ξ : Fin (v + k) → ℝ) :
    projectRow v k (P.encoded.ketRow (v + k) (v + k) ξ) = P.ketRow k ξ := by
  let F := Outer.frz P.encoded.mat P.encoded.tr P.encoded.σ P.encodedOrder (P.encodedKernel 0) (v + k)
  have fresh (a : ℕ) (ha : a < v) (u : Fin a → ℝ) : F a u = 1 := by
    change Outer.frz _ _ _ _ _ _ a u = _
    rw [Outer.frz_eq]
    simp only [encodedKernel, dif_pos ha]
    have orderZero (Z : (Fin a → ℝ) → Fin (a + a) → ℝ) (r : ℕ) (hr : r = 0) :
        Outer.vlim Z r (fun _ => 1) = 1 := by
      subst r
      rfl
    exact orderZero _ _ (if_pos ha)
  have regs (j : ℕ) (hj : j ≤ k) : F (v + j) = P.frozen j := by
    induction j using Nat.strong_induction_on with
    | h j ih =>
      -- The native recursion supplies kernels below j and truncates all later lines.
      let H := fun a (w : Fin (v + a) → ℝ) => if _h : a < j then P.frozen a w else 0
      have hs (a) (ha : a < j) : F (v + a) = H a := by
        funext w
        -- Below j the truncation selects the frozen register from the induction hypothesis.
        simpa only [H, dite_eq_left ha] using congrFun (ih a ha (ha.le.trans hj)) w
      have hz := P.gaussian_prefix F H (Nat.add_le_add_left hj v) fresh hs
      funext u
      change Outer.frz _ _ _ _ _ _ (v + j) u = P.frozen j u
      rw [Outer.frz_eq]
      conv_rhs => rw [frozen]
      let Z := Outer.zRow P.encoded.mat P.encoded.tr P.encoded.σ (v + k) (v + j) F
      change Outer.vlim (fun e => Outer.rowF F (v + j) (Z e)) (P.encodedOrder (v + j))
          (P.encodedKernel 0 (v + j) (Outer.rowF F (v + j) u)) =
        Outer.vlim (fun e => frozenRow H j (P.gaussianRow H j e)) (P.order j)
          (P.kernel 0 j (frozenRow H j u))
      -- Use the same innovation in each integrated slot of the two programs.
      rw [funext (P.suffixKernel 0 j _),
        vlim_reindex (P.suffixOrder j) (fun e => Outer.rowF F (v + j) (Z e)) (projectRow v j) (P.kernel 0 j _),
        projected_frozenRow F H j hs u]
      apply congrArg (fun T => Outer.vlim T (P.order j) (P.kernel 0 j (frozenRow H j u)))
      funext e
      exact (projected_frozenRow F H j hs (Z e)).trans (congrArg (frozenRow H j) (congrFun hz e))
  have hs := fun a (ha : a < k) => regs a ha.le
  have hz := P.gaussian_prefix F P.frozen (le_refl (v + k)) fresh hs
  exact (projected_frozenRow F P.frozen k hs _).trans (congrArg (frozenRow P.frozen k) (congrFun hz ξ))

def projectTest {k : ℕ} (f : (Fin d → ℝ) × (Fin (v + k + k) → ℝ) → ℝ)
    (q : (Fin d → ℝ) × (Fin ((v + k) + (v + k)) → ℝ)) : ℝ :=
  f (q.1, projectRow v k q.2)

/-- Restricting coordinates in the sup norm preserves the readout's PL degree. -/
theorem projectTest_pl {k p : ℕ} {L : ℝ} {f : (Fin d → ℝ) × (Fin (v + k + k) → ℝ) → ℝ}
    (hf : Limits.PLn f L p) : Limits.PLn (projectTest (v := v) (k := k) f) |L| p := by
  let A : ((Fin d → ℝ) × (Fin ((v + k) + (v + k)) → ℝ)) →+ ((Fin d → ℝ) × (Fin (v + k + k) → ℝ)) :=
    { toFun := fun q => (q.1, projectRow v k q.2)
      map_zero' := rfl
      map_add' := fun _ _ => rfl }
  change Limits.PLn (fun x => f (A x)) |L| p
  apply hf.comp_hom A
  intro x
  change max ‖x.1‖ ‖projectRow v k x.2‖ ≤ ‖x‖
  refine max_le (norm_fst_le x) ((pi_norm_le_iff_of_nonneg (norm_nonneg x)).2 ?_)
  intro j
  exact (norm_le_pi_norm x.2 (column v k j)).trans (norm_snd_le x)

theorem project_scalarReadout (k n : ℕ) (f : (Fin d → ℝ) × (Fin (v + k + k) → ℝ) → ℝ)
    (x : Input (M + v + 1) d n) :
    P.encoded.scalarReadout (v + k) (projectTest f) n x = P.scalarReadout k f (decodeVectorInput 1 x) := by
  unfold ScalarProgram.scalarReadout scalarReadout projectTest
  apply congrArg (fun a : ℝ => a / n)
  exact Finset.sum_congr rfl fun i _ => congrArg (fun r => f (x.2, r)) (congrFun (P.project_executedRows k n x) i)

end VectorProgram

open VectorProgram (projectRow projectTest)

/-- Lift a whole native input process while keeping the original vectors and scalars together at every width. -/
theorem lift_gaussian_vector_process {Ω : Type*} [MeasurableSpace Ω] {M v d : ℕ}
    (ρ : Measure Ω) [IsProbabilityMeasure ρ] (X : ∀ n, Ω → VectorInput M v d n)
    (hm : ∀ n, Measurable (X n))
    (hν : ∀ n, (ρ.map (X n)).map Prod.fst = (Limits.weightLaw n v).prod (matsLaw M n)) :
    ∃ Q : Measure (Ω × (∀ n, Input (M + v + 1) d n)), Q.map Prod.fst = ρ ∧
      GaussianInputs (fun n => Q.map (fun z => z.2 n)) ∧
      ∀ᵐ z ∂Q, ∀ n, decodeVectorInput 1 (z.2 n) = X n z.1 := by
  choose μ hmat hdecode using fun n => lift_gaussian_vector_inputs (ρ.map (X n)) (hν n) 1
  let D := fun n => decodeVectorInput (M := M) (v := v) (d := d) (n := n) 1
  have hD (n : ℕ) : Measurable (D n) := by
    -- Drop the padding matrix before applying the finite-dimensional Gaussian input split.
    have hw : Measurable (fun x : Input (M + v + 1) d n =>
        IV.restr (M := M + v) (d := 1) x.1) :=
      measurable_pi_iff.2 fun c => (measurable_pi_apply (Fin.castAdd 1 c.1, c.2)).comp measurable_fst
    have hs : Measurable (IV.splitLin (M := M) (d := v) (n := n)) :=
      (LinearMap.continuous_of_finiteDimensional _).measurable
    exact ((IV.measurable_splitE.comp hs).comp hw).prodMk measurable_snd
  let graph := fun n (x : Input (M + v + 1) d n) => (D n x, x)
  have hg (n : ℕ) : Measurable (graph n) := (hD n).prodMk measurable_id
  obtain ⟨Q, hQ, hpair⟩ := extend_width_couplings ρ X hm (fun n => (μ n).map (graph n)) (fun n =>
    (Measure.map_map measurable_fst (hg n)).trans (hdecode n))
  let pair := fun n (z : Ω × (∀ n, Input (M + v + 1) d n)) => (X n z.1, z.2 n)
  have hp (n : ℕ) : Measurable (pair n) :=
    ((hm n).comp measurable_fst).prodMk ((measurable_pi_apply n).comp measurable_snd)
  refine ⟨Q, hQ, fun n => ?_, ae_all_iff.2 fun n => ?_⟩
  · have h : Q.map (Prod.snd ∘ pair n) = μ n := by
      -- The second projection of the decoding graph is the identity on encoded inputs.
      calc
        _ = (Q.map (pair n)).map Prod.snd := (Measure.map_map measurable_snd (hp n)).symm
        _ = ((μ n).map (graph n)).map Prod.snd := congrArg (Measure.map Prod.snd) (hpair n)
        _ = (μ n).map (Prod.snd ∘ graph n) := Measure.map_map measurable_snd (hg n)
        _ = μ n := Measure.map_id
    exact (congrArg (Measure.map Prod.fst) h).trans (hmat n)
  · have he : ∀ᵐ p ∂((μ n).map (graph n)), D n p.2 = p.1 :=
      (ae_map_iff (hg n).aemeasurable (measurableSet_eq_fun ((hD n).comp measurable_snd) measurable_fst)).2
        (Filter.Eventually.of_forall fun _ => rfl)
    -- Pull graph membership back along the realized pair at this width.
    apply ae_of_ae_map (p := fun p => D n p.2 = p.1) (hp n).aemeasurable
    exact (hpair n).symm ▸ he

/-- TP4b Def 2.6.1 [TP4b:1020-1046], the original joint inputs, columns, Avg and one-row ket law. -/
theorem nexort_gaussian_vector_projection {M v d n : ℕ} (P : VectorProgram M v d)
    (ν : Measure (VectorInput M v d n)) [IsProbabilityMeasure ν]
    (hν : ν.map Prod.fst = (Limits.weightLaw n v).prod (matsLaw M n)) (k : ℕ)
    (f : (Fin d → ℝ) × (Fin (v + k + k) → ℝ) → ℝ) :
    ∃ μ : Measure (Input (M + v + 1) d n), μ.map Prod.fst = matsLaw (M + v + 1) n ∧
      μ.map (decodeVectorInput (M := M) (v := v) 1) = ν ∧
      (∀ x, (fun i => projectRow v k (P.encoded.executedRows (v + k) n x i)) =
        P.executedRows (decodeVectorInput 1 x) k) ∧
      (∀ x, P.encoded.scalarReadout (v + k) (projectTest f) n x =
        P.scalarReadout k f (decodeVectorInput 1 x)) ∧
      (P.encoded.ketLaw (v + k)).map (projectRow v k) = (stdPi (v + k)).map (P.ketRow k) := by
  obtain ⟨μ, hmat, hlaw⟩ := lift_gaussian_vector_inputs ν hν 1
  refine ⟨μ, hmat, hlaw, P.project_executedRows k n, P.project_scalarReadout k n f, ?_⟩
  have hm : Measurable (projectRow v k) := measurable_pi_iff.2 fun j => measurable_pi_apply _
  have hk : Measurable (P.encoded.ketRow (v + k) (v + k)) := by
    refine measurable_pi_iff.2 fun j => ?_
    obtain ⟨L, p, hj⟩ := (Outer.frRows_good (mat := P.encoded.mat) (tr := P.encoded.tr)
      (σ := P.encoded.σ) P.encoded.zeroKernPL (K := v + k) le_rfl).1 j
    exact hj.continuous.measurable
  unfold ScalarProgram.ketLaw
  rw [Measure.map_map hm hk]
  exact congrArg (fun g => (stdPi (v + k)).map g) (funext (P.project_ketRow k))

end TensorEngine.Programs.OuterRate
