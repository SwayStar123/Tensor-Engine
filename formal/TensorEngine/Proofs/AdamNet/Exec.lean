/- The AdamNet IR read from a GenX program's arrays: the slot layout, the row functions of one program row, and the
   executed run from the arrays.

   Layout (horizon T): the free vector inits at slots 0..|Vec|-1 (`vslot`), then instruction a at step t ≤ T at
   `slot a t` = |Vec| + t |Tag| + idx a. The G-var of a matrix use is the initial matrix (`matIdx`) on its input `phiR`;
   every other slot is a placeholder (its own fresh matrix, input 1). The event of a matrix use is its outer average,
   that of a moment its average `psiR`.

   Row functions of one program row (G-vars u, events z): a matrix use is its G-var minus lr times its event (`fbR`),
   a moment is its event (`momR`), a vector parameter its init minus its accumulated Adam update (`vparR`), every row
   expression `Net.ev` of these (`reR`). An outer event of a use of matrix k is (1/n) Σ_j oQ(R_i, R_j) of the outer
   rows R (`oRow`), oQ = `kern` times the input (`oQ_fwd`, `oQ_bwd`). The executed run (`exRun`) starts from the
   program's matrices (`W0`) and placeholder G-vars (`g0`); its weights have the entry form W_t = W_0 − lr Σ_s
   adS(history) (`run_W`, `run_w`). -/
import TensorEngine.Proofs.AdamNet.Defs

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX AttentionAdam

variable {Tag Mat Vec : Type} [Fintype Tag] (net : Net Tag Mat Vec)

namespace Net

/-! ### Entry form of the run -/

section Entry

variable {n : ℕ} (W₀ : Mat → Fin n → Fin n → ℝ) (g : Vec → Fin n → ℝ)

/-- Each matrix is the standalone Adam run on the gradients of the earlier states. -/
lemma run_mat (k : Mat) (t : ℕ) : (net.run W₀ g t).mat k = matrixRun (net.acfg (net.meps k / (n * Real.sqrt n)))
    (net.mlr k / Real.sqrt n) (fun r i j => net.mOuterW (net.run W₀ g r).W (net.run W₀ g r).w k i j / (n * Real.sqrt n))
    (W₀ k) t := by
  induction t with
  | zero => rfl
  | succ t ih =>
      simp only [run, step, matrixRun]
      rw [ih]

lemma run_vec (v : Vec) (t : ℕ) : (net.run W₀ g t).vec v = matrixRun (net.acfg (net.veps v / n)) (net.vlr v)
    (fun r i _ => net.vOuterW (net.run W₀ g r).W (net.run W₀ g r).w v i / n) (fun i _ => net.initVec g v i) t := by
  induction t with
  | zero => rfl
  | succ t ih =>
      simp only [run, step, matrixRun]
      rw [ih]

/-- The matrices after t steps: W_t = W_0 − (η/√n) Σ_(s<t) adS(n√n × gradient history). -/
theorem run_W (hn : 0 < n) (t : ℕ) (k : Mat) (i j : Fin n) :
    (net.run W₀ g t).W k i j = W₀ k i j - net.mlr k / Real.sqrt n *
      accUpd (net.acfg (net.meps k)) t fun r => net.mOuterW (net.run W₀ g r).W (net.run W₀ g r).w k i j := by
  have hC : (0 : ℝ) < n * Real.sqrt n := mul_pos (Nat.cast_pos.2 hn) (Real.sqrt_pos.2 (Nat.cast_pos.2 hn))
  show ((net.run W₀ g t).mat k).weight i j = _
  rw [run_mat]
  exact weight_of_grad (net.acfg (net.meps k)) _ hC (W₀ k) _ _ (fun _ _ _ _ => rfl) i j

/-- The vector parameters after t steps: w_t = w_0 − η Σ_(s<t) adS(n × gradient history). -/
theorem run_w (hn : 0 < n) (t : ℕ) (v : Vec) (i : Fin n) :
    (net.run W₀ g t).w v i = net.initVec g v i - net.vlr v *
      accUpd (net.acfg (net.veps v)) t fun r => net.vOuterW (net.run W₀ g r).W (net.run W₀ g r).w v i := by
  show ((net.run W₀ g t).vec v).weight i 0 = _
  rw [run_vec]
  exact weight_of_grad (net.acfg (net.veps v)) _ (Nat.cast_pos.2 hn) (fun i _ => net.initVec g v i)
    (fun r i _ => net.vOuterW (net.run W₀ g r).W (net.run W₀ g r).w v i / n)
    (fun r i _ => net.vOuterW (net.run W₀ g r).W (net.run W₀ g r).w v i) (fun _ _ _ _ => rfl) i 0

end Entry

variable [Fintype Vec]

/-! ### Layout -/

/-- The slot of the free init of vector parameter v (the net argument only fixes the types). -/
def vslot (_ : Net Tag Mat Vec) (v : Vec) : ℕ := Fintype.equivFin Vec v

/-- The slot of instruction a at step t. -/
def slot (a : Tag) (t : ℕ) : ℕ := Fintype.card Vec + t * Fintype.card Tag + net.N.idx a

/-- The number of slots for the steps 0..T (the net argument only fixes the types). -/
def K (_ : Net Tag Mat Vec) (T : ℕ) : ℕ := Fintype.card Vec + (T + 1) * Fintype.card Tag

/-- The instruction and step of slot k (none for the vector inits and beyond the instructions). -/
def lab (k : ℕ) : Option (Tag × ℕ) :=
  if Fintype.card Vec ≤ k then
    (net.N.lab ((k - Fintype.card Vec) % Fintype.card Tag)).map fun a => (a, (k - Fintype.card Vec) / Fintype.card Tag)
  else none

variable {net}

lemma lab_slot (a : Tag) (t : ℕ) : net.lab (net.slot a t) = some (a, t) := by
  have ha := net.N.lt_card a
  have hT : 0 < Fintype.card Tag := lt_of_le_of_lt (Nat.zero_le _) ha
  have hV : Fintype.card Vec ≤ net.slot a t := by
    unfold slot
    omega
  have e : net.slot a t - Fintype.card Vec = net.N.idx a + t * Fintype.card Tag := by
    unfold slot
    omega
  unfold lab
  simp only [hV, ↓reduceIte]
  rw [e, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt ha, AttnNet.Numbering.lab_idx, Nat.add_mul_div_right _ _ hT,
    Nat.div_eq_of_lt ha, zero_add]
  rfl

lemma lab_vslot (v : Vec) : net.lab (net.vslot v) = none := by
  have : ¬Fintype.card Vec ≤ net.vslot v := by
    have := (Fintype.equivFin Vec v).isLt
    unfold vslot
    omega
  unfold lab
  simp only [this, ↓reduceIte]

lemma vslot_lt_slot (v : Vec) (a : Tag) (t : ℕ) : net.vslot v < net.slot a t := by
  have := (Fintype.equivFin Vec v).isLt
  unfold vslot slot
  omega

lemma vslot_lt_K (T : ℕ) (v : Vec) : net.vslot v < net.K T := by
  have := (Fintype.equivFin Vec v).isLt
  unfold vslot K
  omega

/-- Slots of an earlier step come first. -/
lemma slot_lt_slot_step {r t : ℕ} (h : r < t) (a b : Tag) : net.slot b r < net.slot a t := by
  have hb := net.N.lt_card b
  have h2 : (r + 1) * Fintype.card Tag ≤ t * Fintype.card Tag := Nat.mul_le_mul_right _ h
  rw [add_one_mul] at h2
  unfold slot
  omega

lemma slot_le_slot (a : Tag) {r t : ℕ} (h : r ≤ t) : net.slot a r ≤ net.slot a t := by
  unfold slot
  have := Nat.mul_le_mul_right (Fintype.card Tag) h
  omega

lemma slot_lt_K {t T : ℕ} (ht : t ≤ T) (a : Tag) : net.slot a t < net.K T := by
  have ha := net.N.lt_card a
  have h2 : (t + 1) * Fintype.card Tag ≤ (T + 1) * Fintype.card Tag := Nat.mul_le_mul_right _ (by omega)
  rw [add_one_mul] at h2
  unfold slot K
  omega

/-- Within a step, slots of a smaller rank come first. -/
lemma slot_lt_slot_rk {a b : Tag} (h : net.N.rk b < net.N.rk a) (t : ℕ) : net.slot b t < net.slot a t := by
  have := net.N.mono b a h
  unfold slot
  omega

variable (net)

/-! ### Row functions of one program row: G-vars u and events z by slot -/

section Row

variable (u z : ℕ → ℝ)

/-- The output of a matrix use at step t: its G-var minus lr times its outer event (0 for other instructions). -/
def fbR (t : ℕ) (b : Tag) : ℝ :=
  match net.ins b with
  | .fwd k _ => u (net.slot b t) - net.mlr k * z (net.slot b t)
  | .bwd k _ => u (net.slot b t) - net.mlr k * z (net.slot b t)
  | _ => 0

/-- The moment of instruction b at step t (0 for other instructions). -/
def momR (t : ℕ) (b : Tag) : ℝ :=
  match net.ins b with
  | .mom _ _ => z (net.slot b t)
  | _ => 0

/-- The init of vector parameter v: its constant or its placeholder G-var. -/
def initR (v : Vec) : ℝ :=
  match net.vinit v with
  | some c => c
  | none => u (net.vslot v)

/-- Vector parameter v at step t: init minus lr times the accumulated Adam update of its gradient history. -/
def vparR (v : Vec) (t : ℕ) : ℝ :=
  net.initR u v - net.vlr v * accUpd (net.acfg (net.veps v)) t fun r =>
    if _h : r < t then
      ∑ p, net.ev (net.fbR u z r) (net.momR z r) (fun v' => vparR v' r) ((net.vgrad v).l p) *
        net.ev (net.fbR u z r) (net.momR z r) (fun v' => vparR v' r) ((net.vgrad v).r p)
    else 0
termination_by t

/-- A row expression at step t. -/
def reR (t : ℕ) (e : RE Tag Vec) : ℝ := net.ev (net.fbR u z t) (net.momR z t) (fun v => net.vparR u z v t) e

/-- n times the gradient of vector parameter v at step t. -/
def vOuterR (v : Vec) (t : ℕ) : ℝ := ∑ p, net.reR u z t ((net.vgrad v).l p) * net.reR u z t ((net.vgrad v).r p)

lemma vparR_eq (v : Vec) (t : ℕ) :
    net.vparR u z v t = net.initR u v - net.vlr v * accUpd (net.acfg (net.veps v)) t (net.vOuterR u z v) := by
  rw [vparR]
  congr 2
  exact accUpd_congr _ fun r hr => by simp only [hr, ↓reduceDIte, vOuterR, reR]

/-- The input of slot j: the expression of a matrix use at its step, 1 for the placeholders. -/
def phiR (j : ℕ) : ℝ :=
  match net.lab j with
  | some (a, t) => match net.ins a with
    | .fwd _ e => net.reR u z t e
    | .bwd _ e => net.reR u z t e
    | _ => 1
  | none => 1

/-- The summand of the moment at slot j (0 for the other slots). -/
def psiR (j : ℕ) : ℝ :=
  match net.lab j with
  | some (a, t) => match net.ins a with
    | .mom e e' => net.reR u z t e * net.reR u z t e'
    | _ => 0
  | none => 0

end Row

/-- n√n times the gradient entry (i, j) of matrix k at step r, rows i = (u, z) and j = (u', z'). -/
def mOuterR (k : Mat) (r : ℕ) (u z u' z' : ℕ → ℝ) : ℝ :=
  ∑ p, net.reR u z r ((net.mgrad k).l p) * net.reR u' z' r ((net.mgrad k).r p)

/-- The accumulated Adam update of entry (i, j) of matrix k after t steps. -/
def kern (k : Mat) (t : ℕ) (u z u' z' : ℕ → ℝ) : ℝ :=
  accUpd (net.acfg (net.meps k)) t fun r => net.mOuterR k r u z u' z'

/-! ### Outer events: an event of a use of matrix k at step t is (1/n) Σ_j oQ(R_i, R_j) of the rows R = `oRow` -/

/-- The number of outer products of matrix k's gradient. -/
abbrev oP (k : Mat) : ℕ := (net.mgrad k).P

/-- The outer-row coordinates: own factor (r, p), other factor (r, p), current input. -/
def iA {t P : ℕ} (r : Fin t) (p : Fin P) : Fin (t * P + t * P + 1) :=
  Fin.castAdd 1 (Fin.castAdd (t * P) (finProdFinEquiv (r, p)))
def iB {t P : ℕ} (r : Fin t) (p : Fin P) : Fin (t * P + t * P + 1) :=
  Fin.castAdd 1 (Fin.natAdd (t * P) (finProdFinEquiv (r, p)))
def iC (t P : ℕ) : Fin (t * P + t * P + 1) := Fin.last _

/-- The outer row of a use of matrix k on e at step t: the row's own factors at the steps r < t (left forward, right
    transposed), its other factors, its input. -/
def oRow (k : Mat) (tr : Bool) (e : RE Tag Vec) (t : ℕ) (u z : ℕ → ℝ) :
    Fin (t * net.oP k + t * net.oP k + 1) → ℝ :=
  let fac : Bool → Fin (t * net.oP k) → ℝ := fun left c =>
    net.reR u z (finProdFinEquiv.symm c).1 (if left then (net.mgrad k).l (finProdFinEquiv.symm c).2
      else (net.mgrad k).r (finProdFinEquiv.symm c).2)
  Fin.append (Fin.append (fac !tr) (fac tr)) fun _ => net.reR u z t e

/-- The outer kernel: the accumulated Adam update of the entry, own ⊙ other factors, times the input. -/
def oQ (k : Mat) (t : ℕ) (x y : Fin (t * net.oP k + t * net.oP k + 1) → ℝ) : ℝ :=
  accUpd (net.acfg (net.meps k)) t (fun r => if h : r < t then ∑ p, x (iA ⟨r, h⟩ p) * y (iB ⟨r, h⟩ p) else 0) *
    y (iC t (net.oP k))

section OuterRow

variable {net} (k : Mat) (e : RE Tag Vec) (t : ℕ) (u z : ℕ → ℝ)

lemma oRow_own (tr : Bool) (c : Fin (t * net.oP k)) :
    net.oRow k tr e t u z (Fin.castAdd 1 (Fin.castAdd (t * net.oP k) c)) =
      net.reR u z (finProdFinEquiv.symm c).1
        (if !tr then (net.mgrad k).l (finProdFinEquiv.symm c).2 else (net.mgrad k).r (finProdFinEquiv.symm c).2) :=
  (Fin.append_left _ _ _).trans (Fin.append_left _ _ _)

lemma oRow_other (tr : Bool) (c : Fin (t * net.oP k)) :
    net.oRow k tr e t u z (Fin.castAdd 1 (Fin.natAdd (t * net.oP k) c)) =
      net.reR u z (finProdFinEquiv.symm c).1
        (if tr then (net.mgrad k).l (finProdFinEquiv.symm c).2 else (net.mgrad k).r (finProdFinEquiv.symm c).2) :=
  (Fin.append_left _ _ _).trans (Fin.append_right _ _ _)

lemma oRow_in (tr : Bool) (c : Fin 1) :
    net.oRow k tr e t u z (Fin.natAdd (t * net.oP k + t * net.oP k) c) = net.reR u z t e :=
  Fin.append_right _ _ _

lemma oRow_iA (tr : Bool) (r : Fin t) (p : Fin (net.oP k)) :
    net.oRow k tr e t u z (iA r p) = net.reR u z r (if tr then (net.mgrad k).r p else (net.mgrad k).l p) := by
  rw [iA, oRow_own, Equiv.symm_apply_apply]
  cases tr <;> rfl

lemma oRow_iB (tr : Bool) (r : Fin t) (p : Fin (net.oP k)) :
    net.oRow k tr e t u z (iB r p) = net.reR u z r (if tr then (net.mgrad k).l p else (net.mgrad k).r p) := by
  rw [iB, oRow_other, Equiv.symm_apply_apply]

lemma oRow_iC (tr : Bool) : net.oRow k tr e t u z (iC t (net.oP k)) = net.reR u z t e :=
  oRow_in k e t u z tr 0

variable (u' z' : ℕ → ℝ)

/-- A forward use: row i = (u, z) is the left factor of the entry, row j = (u', z') the input. -/
lemma oQ_fwd : net.oQ k t (net.oRow k false e t u z) (net.oRow k false e t u' z') =
    net.kern k t u z u' z' * net.reR u' z' t e := by
  rw [oQ, oRow_iC, kern]
  congr 1
  exact accUpd_congr _ fun r hr => by simp only [hr, ↓reduceDIte, oRow_iA, oRow_iB, Bool.false_eq_true, ↓reduceIte,
    mOuterR]

/-- A transposed use: row j = (u', z') is the right factor of the entry, row i = (u, z) the input. -/
lemma oQ_bwd : net.oQ k t (net.oRow k true e t u' z') (net.oRow k true e t u z) =
    net.kern k t u z u' z' * net.reR u z t e := by
  rw [oQ, oRow_iC, kern]
  congr 1
  refine accUpd_congr _ fun r hr => ?_
  simp only [hr, ↓reduceDIte, oRow_iA, oRow_iB, ↓reduceIte, mOuterR]
  exact Finset.sum_congr rfl fun p _ => mul_comm _ _

end OuterRow

variable [Fintype Mat]

/-- The matrices: the shared ones, one fresh matrix per slot, one spare. -/
abbrev nMat (T : ℕ) : ℕ := Fintype.card Mat + net.K T + 1

def matIdx (T : ℕ) (k : Mat) : Fin (net.nMat T) :=
  ⟨Fintype.equivFin Mat k, by
    have := (Fintype.equivFin Mat k).isLt
    unfold nMat
    omega⟩

def freshIdx (T j : ℕ) : Fin (net.nMat T) :=
  ⟨Fintype.card Mat + min j (net.K T), by
    have := min_le_right j (net.K T)
    unfold nMat
    omega⟩

section Idx

variable {net} {T : ℕ}

lemma matIdx_inj {k k' : Mat} (h : net.matIdx T k = net.matIdx T k') : k = k' := by
  have h1 := congrArg Fin.val h
  exact (Fintype.equivFin Mat).injective (Fin.ext h1)

lemma freshIdx_vslot_inj {v v' : Vec} (h : net.freshIdx T (net.vslot v) = net.freshIdx T (net.vslot v')) : v = v' := by
  have hv := vslot_lt_K (net := net) T v
  have hv' := vslot_lt_K (net := net) T v'
  simp only [freshIdx, min_eq_left hv.le, min_eq_left hv'.le, Fin.mk.injEq, add_right_inj] at h
  exact (Fintype.equivFin Vec).injective (Fin.ext h)

lemma matIdx_ne_freshIdx (k : Mat) (j : ℕ) : net.matIdx T k ≠ net.freshIdx T j := fun h => by
  have h1 := (Fintype.equivFin Mat k).isLt
  have h2 := congrArg Fin.val h
  simp only [matIdx, freshIdx] at h2
  omega

end Idx

/-- The matrix of slot j. -/
def pMat (T j : ℕ) : Fin (net.nMat T) :=
  match net.lab j with
  | some (a, _) => match net.ins a with
    | .fwd k _ => net.matIdx T k
    | .bwd k _ => net.matIdx T k
    | _ => net.freshIdx T j
  | none => net.freshIdx T j

/-- The transposed uses. -/
def pTr (j : ℕ) : Bool :=
  match net.lab j with
  | some (a, _) => match net.ins a with
    | .bwd _ _ => true
    | _ => false
  | none => false

/-! ### The executed run from the program's arrays -/

section Arrays

variable {n : ℕ}

/-- The initial matrices. -/
def W0 (T : ℕ) (Ws : Idx (net.nMat T) n → ℝ) : Mat → Fin n → Fin n → ℝ := fun k => blk Ws (net.matIdx T k)

/-- The free vector inits: the placeholder G-vars (1/√n) W_fresh 1. -/
def g0 (T : ℕ) (Ws : Idx (net.nMat T) n → ℝ) : Vec → Fin n → ℝ := fun v =>
  Ops.linear (1 / Real.sqrt n) (blk Ws (net.freshIdx T (net.vslot v))) fun _ => 1

def exRun (T : ℕ) (Ws : Idx (net.nMat T) n → ℝ) (t : ℕ) : State Mat Vec n := net.run (net.W0 T Ws) (net.g0 T Ws) t

variable {net} {T K' : ℕ}

/-- Matrix w of a program with K' instructions is the net's matrix w when `net.K T = K'`. -/
def embedMat (hK : net.K T = K') (w : Fin (K' + 1)) : Fin (net.nMat T) :=
  ⟨w, by
    have := w.isLt
    unfold nMat
    omega⟩

lemma embedMat_injective (hK : net.K T = K') : Function.Injective (embedMat hK) :=
  fun _ _ h => Fin.ext (by
    have := congrArg Fin.val h
    exact this)

/-- The program's array read from the net's. -/
def embedArr (hK : net.K T = K') (Ws : Idx (net.nMat T) n → ℝ) : Idx (K' + 1) n → ℝ :=
  fun x => Ws (embedMat hK x.1, x.2.1, x.2.2)

lemma exists_embedArr (hK : net.K T = K') (Ws' : Idx (K' + 1) n → ℝ) : ∃ Ws, embedArr hK Ws = Ws' := by
  classical
  have hinj : Function.Injective fun x : Idx (K' + 1) n => (embedMat hK x.1, x.2.1, x.2.2) := fun x y h => by
    simp only [Prod.mk.injEq] at h
    exact Prod.ext (embedMat_injective hK h.1) (Prod.ext h.2.1 h.2.2)
  exact ⟨Function.extend (fun x : Idx (K' + 1) n => (embedMat hK x.1, x.2.1, x.2.2)) Ws' 0,
    funext fun x => hinj.extend_apply Ws' 0 x⟩

/-- For a net with one matrix, matrix 0 is the initial matrix and matrix k + 1 the fresh slot k. -/
lemma embedMat_zero {N : Net Tag Unit Vec} (hK : N.K T = K') : embedMat hK 0 = N.matIdx T () :=
  Fin.ext (by simp [embedMat, matIdx])

lemma embedMat_succ {N : Net Tag Unit Vec} (hK : N.K T = K') {k : ℕ} (hk : k + 1 < K' + 1) :
    embedMat hK ⟨k + 1, hk⟩ = N.freshIdx T k :=
  Fin.ext (by
    simp only [embedMat, freshIdx, Fintype.card_unit]
    rw [min_eq_left (by omega)]
    omega)

end Arrays

end Net

end TensorEngine.Programs.AdamNet
