/- The trained ket interpreter on the actual compiler rows. Collect *all*
   reverse occurrences before recognizing a transpose or residual path. -/
import TensorEngine.Core.AdamSupport
import TensorEngine.Proofs.Core.AdamCompile
import TensorEngine.Proofs.TrainedSupport.Move

open Finset
noncomputable section

namespace TensorEngine.Core.AdamCompile.Plan.Support

open Programs Programs.AdamNet

variable {p : Plan} (L : p.Library) {s : ℕ} {i j : p.Key}

abbrev Noise := (net L).Noise p.run.steps
abbrev P := (net L).productRow p.run.steps

def val (s : ℕ) (i : p.Key) (x : p.Pos) (a : p.Col) := P L s (.row (i,x,a,.value))
def cotan (s : ℕ) (i : p.Key) (x : p.Pos) (a : p.Col) := P L s (.row (i,x,a,.cot))
def edgeAt (s : ℕ) (x : p.Pos) (a : p.Col) (u : p.Use) :=
  P L s (.row (u.1,x,a,.edge u.2))
def weight (s : ℕ) (k : p.Tile) := P L s (.vpar k)
def coef (p : Plan) (i : p.Key) : ℝ := (p.layer i).group.scale

lemma coef_pos (h : 0 < (p.layer i).group.scale) : 0 < coef p i := by
  unfold coef
  exact_mod_cast h

variable {r : ℕ} (ξ : Noise L)

def ev (s : ℕ) (e : p.E r) := P L s e.lower

lemma row {a : p.Tag} {e : p.E (p.rank a)} (h : p.code a = .row e) :
    P L s (.row a) ξ = ev L s e ξ := by
  exact Net.reR_row_row ((net L).raw _ ξ) ((net L).regR _ ξ) s (wf L)
    (b := a) (e := e.lower) (by change (p.code a).ins L = _; rw [h]; rfl)

lemma lit (q : ℚ) : ev L s (r := r) (.lit q) ξ = q := rfl
lemma vec (k : p.Tile) : ev L s (r := r) (.vec k) ξ = weight L s k ξ := rfl
lemma mul (e f : p.E r) :
    ev L s (.mul e f) ξ = ev L s e ξ * ev L s f ξ := RE.eval_prod _ _ _ _ _

lemma scaled (q : ℚ) (e : p.E r) :
    ev L s (scale q e) ξ = q * ev L s e ξ := mul L ξ _ _

lemma plus_eq (e f : p.E r) : ev L s (plus e f) ξ = ev L s e ξ + ev L s f ξ := by
  change (∑ j : Fin 2, ev L s (if j.val = 0 then e else f) ξ) = _
  rw [Fin.sum_univ_two]
  rfl

lemma total_eq (n : ℕ) (f : p.Col → p.E r) :
    ev L s (total n f) ξ = ∑ a : p.Col, if a.val < n then ev L s (f a) ξ else 0 := by
  change (∑ a : p.Col, ev L s (if a.val < n then f a else .lit 0) ξ) = _
  exact sum_congr rfl fun a _ => by split <;> first | rfl | simp [lit]

lemma input_eq {b : Bool} (e : p.src i b = some j) (h : 2*i.val ≤ r)
    (x : p.Pos) (a : p.Col) : ev L s (p.input i h b x a) ξ = val L s j x a ξ := by
  unfold src at e
  cases hp : p.parent i b with
  | none => simp [hp] at e
  | some k =>
    simp only [hp, Option.map_some, Option.some.injEq] at e
    subst j
    rw [input, hp]
    rfl

def moment (s : ℕ) (a : p.Tag) := (net L).momR ((net L).regR p.run.steps 0) s a

lemma mom (hs : s ≤ p.run.steps) (a : p.Before r) :
    ev L s (.mom a) ξ = moment L s a.val := by
  change (net L).momR ((net L).regR p.run.steps ξ) s a.val * 1 = _
  rw [mul_one, Net.mom_const hs _ ξ 0]
  rfl

def rms (s : ℕ) (i : p.Key) (x : p.Pos) :=
  NormNet.sN (p.layer i).floor (((1 / (p.width i : ℚ) : ℚ) : ℝ) *
    ∑ a : p.Col, if a.val < p.width i then moment L s (i,x,a,.aux p.zero) else 0)

lemma rms_pos (s : ℕ) (i : p.Key) (x : p.Pos) : 0 < rms L s i x := by
  have h := p.checked
  simp only [ready, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  have hp : 0 < ((p.layer i).floor : ℝ) := by
    exact_mod_cast (show 0 < (p.layer i).floor from (h.2 i (by simp)).1.1.2)
  unfold rms NormNet.sN
  positivity

lemma inv_eq (hs : s ≤ p.run.steps) (x : p.Pos) (h : 2*i.val < r) :
    ev L s (p.inv i x h) ξ = rms L s i x := by
  change NormNet.sN _ (ev L s (scale _ (total _ _)) ξ) = _
  simp only [scaled, total_eq, mom L ξ hs, rms]

lemma rev (b : Bool) (x : p.Pos) (a : p.Col) :
    ev L s (p.contribution i j b x a) ξ =
      if i.val < j.val ∧ (p.layer j).parents[b.toNat]? = some i.val
        then edgeAt L s x a (j,b) ξ else 0 := by
  unfold contribution
  simp only [beq_iff_eq]
  split_ifs <;> first | rfl | (solve | simp [lit]) | grind

private def slot (i j : p.Key) (b : Bool) : List p.Use :=
  if i.val < j.val ∧ (p.layer j).parents[b.toNat]? = some i.val then [(j,b)] else []

private lemma note_eq (b : Bool) {A : Array (List p.Use)} {xs : List p.Use}
    (h : A[i.val]? = some xs) :
    (p.note j b A)[i.val]? = some (slot i j b ++ xs) := by
  unfold note slot
  cases he : (p.layer j).parents[b.toNat]? with
  | none => simp [h]
  | some k =>
    dsimp only
    by_cases hk : k = i.val
    · subst k
      split <;> simp_all [Array.getElem?_modify]
    · split <;> simp [h, hk, Array.getElem?_modify]

private lemma index_eq (ks : List p.Key) :
    (p.index ks)[i.val]? =
      some (ks.map fun j => slot i j false ++ slot i j true).flatten := by
  induction ks with
  | nil => simp [index, i.isLt]
  | cons j ks ih =>
    simpa only [index, List.foldr_cons, List.map_cons, List.flatten_cons, List.append_assoc] using
      note_eq (j := j) false (note_eq (j := j) true ih)

lemma collect (h : (p.layer i).op ≠ .readout) (x : p.Pos) (a : p.Col) :
    cotan L s i x a ξ = ((p.uses i).map (fun u => edgeAt L s x a u ξ)).sum := by
  unfold cotan
  rw [row L ξ (a := (i,x,a,.cot)) (e := p.cot i x a) rfl]
  rw [cot, ite_eq_right (by simpa using h)]
  change (∑ j : p.Key, ev L s (plus (p.contribution i j false x a)
    (p.contribution i j true x a)) ξ) = _
  rw [uses, index_eq]
  simp only [Option.getD_some, List.finRange, List.map_flatten, List.sum_flatten, List.map_ofFn, List.sum_ofFn,
    plus_eq, rev]
  refine sum_congr rfl fun j _ => ?_
  simp only [Function.comp_apply, List.map_append, List.sum_append, slot]
  split_ifs <;> simp_all only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]

lemma single (h : (p.layer i).op ≠ .readout) {u : p.Use} (e : p.uses i = [u])
    (x : p.Pos) (a : p.Col) : cotan L s i x a ξ = edgeAt L s x a u ξ := by
  simp [collect L ξ h, e]

lemma pair (h : (p.layer i).op ≠ .readout) {u v : p.Use} (e : Two p (p.uses i) u v)
    (x : p.Pos) (a : p.Col) :
    cotan L s i x a ξ = edgeAt L s x a u ξ + edgeAt L s x a v ξ := by
  rcases e with e | e <;> simp [collect L ξ h, e, add_comm]

lemma add_back (h : (p.layer i).op = .add) (b : Bool) (x : p.Pos) (a : p.Col) :
    edgeAt L s x a (i,b) ξ = cotan L s i x a ξ := by
  exact row L ξ (a := (i,x,a,.edge b)) (e := p.incoming i x a) (by
    simp only [code, edge]
    split <;> first | rfl | grind)

lemma gate_back (h : (p.layer i).op = .mul) {b : Bool} (e : p.src i (!b) = some j)
    (x : p.Pos) (a : p.Col) :
    edgeAt L s x a (i,b) ξ = cotan L s i x a ξ * val L s j x a ξ := by
  unfold edgeAt
  erw [row L ξ (a := (i,x,a,.edge b)) (e := .mul (p.incoming i x a)
    (p.input i (by change 2*i.val ≤ p.back i+2; unfold back; omega) (!b) x a)) (by
      simp only [code, edge]
      split <;> first | rfl | grind), mul, input_eq L ξ e]
  rfl

lemma act_eq (h : (p.layer i).op = .silu) (e : p.src i false = some j)
    (x : p.Pos) (a : p.Col) : val L s i x a ξ = Ops.silu (val L s j x a ξ) := by
  have he : p.code (i,x,a,.value) = .row (.silu (p.input i (Nat.le_succ _) false x a)) := by
    simp only [code, forward]
    split <;> first | rfl | grind
  unfold val
  rw [row L ξ he]
  exact congrArg Ops.silu (input_eq L ξ e (Nat.le_succ _) x a)

end TensorEngine.Core.AdamCompile.Plan.Support
