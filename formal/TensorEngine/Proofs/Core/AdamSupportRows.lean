/- The trained ket interpreter on the actual compiler rows. Collect *all*
   reverse occurrences before recognizing a transpose or residual path. -/
import TensorEngine.Core.AdamSupport
import TensorEngine.Proofs.Core.AdamCompileExec
import TensorEngine.Proofs.TrainedSupport.ScheduledGain

open Finset
noncomputable section

namespace TensorEngine.Core.AdamCompile.Plan.Support

open Programs Programs.AdamNet

/-- Replace only the two data columns. All panel addresses are unchanged. -/
abbrev columns (p : Plan) (x : p.Pos → ℕ) (y : Fin p.run.targets.size → ℕ) : Plan :=
  { p with run := { p.run with ids := ⟨_,x⟩, targets := ⟨_,y⟩ }
           checked := p.checked
           sized := p.sized }

/-- One panel inside an ordinary AdamNet, sharing its matrix keys.
    Only the data columns, addressing and gradient selection can vary. -/
structure Frame (p : Plan) where
  Tag : Type
  Vec : Type
  [tags : Fintype Tag]
  [vecs : Fintype Vec]
  N : Net Tag p.Tile Vec
  σ : Schedule p.Tile Vec
  wf : N.WF
  poly : N.Poly
  tag : p.Tag → Tag
  key : p.Tile → Vec
  inj : Function.Injective key
  init : ∀ k, N.vinit (key k) = p.vstart k
  ids : p.Pos → ℕ
  targets : Fin p.run.targets.size → ℕ
  bounds : ∀ x, ids x ≤ maxId p
  δ : (columns p ids targets).Floors
  copy : (columns p ids targets).Row → RE Tag Vec
  eval : ∀ e u m w, (copy e).eval u m w = e.eval (u ∘ tag) (m ∘ tag) (w ∘ key)
  rows : ∀ a e, (columns p ids targets).code a = .row e →
    N.ins (tag a) = .row (copy (e.lower δ))
  fwd : ∀ a k e, (columns p ids targets).code a = .fwd k e →
    N.ins (tag a) = .fwd k (copy (e.lower δ))
  bwd : ∀ a k e, (columns p ids targets).code a = .bwd k e →
    N.ins (tag a) = .bwd k (copy (e.lower δ))
  active : ℕ → Prop
  grad : ∀ t < p.run.steps, active t → ∀ k ξ,
    N.vgradW σ p.run.steps (key k) t ξ =
      ∑ x : p.Pos,
        N.limitW σ p.run.steps t (copy (((columns p ids targets).grad false k x).1.lower δ)) ξ *
        N.limitW σ p.run.steps t (copy (((columns p ids targets).grad false k x).2.lower δ)) ξ
  pick : p.Col → p.Col
  real : ∀ {i : p.Key} (C : CE p i) (v : p.Col), v.val < p.width C.r → (pick v).val < p.width C.r
  first : active 0 → ∀ v : p.Col, absent p v.val → ∀ x : p.Pos,
    (pick v).val ≠ (columns p ids targets).run.targets.getD x.val 0

attribute [instance] Frame.tags Frame.vecs

variable {p : Plan}

abbrev fixed (L : p.Library) : Frame p where
  Tag := p.Tag
  Vec := p.Tile
  N := net L
  σ := p.schedule
  wf := wf L
  poly := poly L
  tag := id
  key := id
  inj := Function.injective_id
  init := fun _ => rfl
  ids := p.run.ids.read
  targets := p.run.targets.read
  bounds := fun x =>
    (List.max?_eq_some_iff.mp (List.max?_cons' (x := 0) (xs := List.ofFn p.run.ids.read))).2 _
      (List.mem_cons_of_mem _ (List.mem_ofFn.mpr ⟨x,rfl⟩))
  δ := L.floors
  copy := id
  eval := fun _ _ _ _ => rfl
  rows := fun a _ h => by change (p.code a).ins L = _; rw [h]; rfl
  fwd := fun a _ _ h => by change (p.code a).ins L = _; rw [h]; rfl
  bwd := fun a _ _ h => by change (p.code a).ins L = _; rw [h]; rfl
  active := fun _ => True
  grad := fun _ _ _ _ _ => rfl
  pick := id
  real := fun _ _ h => h
  first := fun _ v h x => Ne.symm (by simpa using List.all_eq_true.mp h x (by simp))

variable (L : Frame p) {s : ℕ} {i j : p.Key}

abbrev Frame.data := columns p L.ids L.targets
lemma data_layer (i : L.data.Key) : L.data.layer i = p.layer i := rfl
lemma data_width (i : L.data.Key) : L.data.width i = p.width i := rfl
lemma data_fan (i : L.data.Key) (b : Bool) : L.data.fan i b = p.fan i b := rfl
abbrev Noise := L.N.Noise p.run.steps
abbrev P := L.N.limitW L.σ p.run.steps

def val (s : ℕ) (i : p.Key) (x : p.Pos) (a : p.Col) := P L s (.row (L.tag (i,x,a,.value)))
def cotan (s : ℕ) (i : p.Key) (x : p.Pos) (a : p.Col) := P L s (.row (L.tag (i,x,a,.cot)))
def edgeAt (s : ℕ) (x : p.Pos) (a : p.Col) (u : p.Use) :=
  P L s (.row (L.tag (u.1,x,a,.edge u.2)))
def weight (s : ℕ) (k : p.Tile) := P L s (.vpar (L.key k))

def coef (p : Plan) (i : p.Key) : ℝ := (p.layer i).group.scale

lemma coef_pos (h : 0 < (p.layer i).group.scale) : 0 < coef p i := by
  unfold coef
  exact_mod_cast h

variable {r : ℕ} (ξ : Noise L)

def ev (s : ℕ) (e : L.data.E r) (ξ : Noise L) :=
  let z := L.N.limitTape L.σ p.run.steps ξ
  (e.lower L.δ).eval (fun a => P L s (.row (L.tag a)) ξ)
    (fun a => L.N.momR z.2 s (L.tag a)) (fun k => L.N.vecW L.σ z (L.key k) s)

lemma copied (e : L.data.E r) :
    P L s (L.copy (e.lower L.δ)) ξ = ev L s e ξ := by
  let z := L.N.limitTape L.σ p.run.steps ξ
  change L.N.readW L.σ z s (L.copy _) = _
  unfold Net.readW Net.ev
  rw [L.eval]
  rfl

lemma row {a : p.Tag} {e : L.data.E (L.data.rank a)} (h : L.data.code a = .row e) :
    P L s (.row (L.tag a)) ξ = ev L s e ξ := by
  rw [← copied]
  exact Net.rowVal_row L.wf (L.rows a e h) _ _ _

lemma lit (q : ℚ) : ev L s (r := r) (.lit q) ξ = q := rfl
lemma vec (k : p.Tile) : ev L s (r := r) (.vec k) ξ = weight L s k ξ := rfl
lemma mul (e f : L.data.E r) :
    ev L s (.mul e f) ξ = ev L s e ξ * ev L s f ξ := RE.eval_prod _ _ _ _ _

lemma scaled (q : ℚ) (e : L.data.E r) :
    ev L s (scale q e) ξ = q * ev L s e ξ := mul L ξ _ _

lemma plus_eq (e f : L.data.E r) : ev L s (plus e f) ξ = ev L s e ξ + ev L s f ξ := by
  change (∑ j : Fin 2, ev L s (if j.val = 0 then e else f) ξ) = _
  rw [Fin.sum_univ_two]
  rfl

lemma total_eq (n : ℕ) (f : p.Col → L.data.E r) :
    ev L s (total n f) ξ = ∑ a : p.Col, if a.val < n then ev L s (f a) ξ else 0 := by
  change (∑ a : p.Col, ev L s (if a.val < n then f a else .lit 0) ξ) = _
  exact sum_congr rfl fun a _ => by split <;> first | rfl | simp [lit]

lemma input_eq {b : Bool} (e : p.src i b = some j) (h : 2*i.val ≤ r)
    (x : p.Pos) (a : p.Col) : ev L s (L.data.input i h b x a) ξ = val L s j x a ξ := by
  unfold src at e
  cases hp : p.parent i b with
  | none => simp [hp] at e
  | some k =>
    simp only [hp, Option.map_some, Option.some.injEq] at e
    subst j
    unfold input
    erw [hp]
    rfl

def moment (s : ℕ) (a : p.Tag) := L.N.momR (L.N.limitTape L.σ p.run.steps 0).2 s (L.tag a)

lemma mom (hs : s ≤ p.run.steps) (a : L.data.Before r) :
    ev L s (.mom a) ξ = moment L s a.val := by
  change L.N.momR (L.N.limitTape L.σ p.run.steps ξ).2 s (L.tag a.val) * 1 = _
  rw [mul_one, Net.mom_constW L.σ hs _ ξ 0]
  rfl

def rms (s : ℕ) (i : p.Key) (x : p.Pos) :=
  NormNet.sN (L.data.floor L.δ i) (((1 / (p.width i : ℚ) : ℚ) : ℝ) *
    ∑ a : p.Col, if a.val < p.width i then moment L s (i,x,a,.aux p.zero) else 0)

lemma rms_pos (s : ℕ) (i : p.Key) (x : p.Pos) : 0 < rms L s i x := by
  have hp := L.data.floor_pos L.δ i
  unfold rms NormNet.sN
  positivity

lemma inv_eq (hs : s ≤ p.run.steps) (x : p.Pos) (h : 2*i.val < r) :
    ev L s (L.data.inv i x h) ξ = rms L s i x := by
  change NormNet.sN _ (ev L s (scale _ (total _ _)) ξ) = _
  erw [scaled, total_eq]
  simp only [mom L ξ hs, rms]
  rfl

lemma collect (h : (p.layer i).op ≠ .readout) (x : p.Pos) (a : p.Col) :
    cotan L s i x a ξ = ((p.uses i).map (fun u => edgeAt L s x a u ξ)).sum := by
  unfold cotan
  erw [row L ξ (a := (i,x,a,.cot)) (e := L.data.cot i x a) rfl]
  let z := L.N.limitTape L.σ p.run.steps ξ
  exact cot_collect (p := L.data) L.δ h x a (fun tag => P L s (.row (L.tag tag)) ξ)
    (fun a => L.N.momR z.2 s (L.tag a)) (fun k => L.N.vecW L.σ z (L.key k) s)

lemma single (h : (p.layer i).op ≠ .readout) {u : p.Use} (e : p.uses i = [u])
    (x : p.Pos) (a : p.Col) : cotan L s i x a ξ = edgeAt L s x a u ξ := by
  simp [collect L ξ h, e]

lemma pair (h : (p.layer i).op ≠ .readout) {u v : p.Use} (e : Two p (p.uses i) u v)
    (x : p.Pos) (a : p.Col) :
    cotan L s i x a ξ = edgeAt L s x a u ξ + edgeAt L s x a v ξ := by
  rcases e with e | e <;> simp [collect L ξ h, e, add_comm]

lemma add_back (h : (p.layer i).op = .add) (b : Bool) (x : p.Pos) (a : p.Col) :
    edgeAt L s x a (i,b) ξ = cotan L s i x a ξ := by
  exact row L ξ (a := (i,x,a,.edge b)) (e := L.data.incoming i x a) (by
    simp only [code, edge, data_layer]
    split <;> first | rfl | grind)

lemma gate_back (h : (p.layer i).op = .mul) {b : Bool} (e : p.src i (!b) = some j)
    (x : p.Pos) (a : p.Col) :
    edgeAt L s x a (i,b) ξ = cotan L s i x a ξ * val L s j x a ξ := by
  unfold edgeAt
  erw [row L ξ (a := (i,x,a,.edge b)) (e := .mul (L.data.incoming i x a)
    (L.data.input i (by change 2*i.val ≤ p.back i+2; unfold back; have := i.isLt; omega) (!b) x a)) (by
      simp only [code, edge, data_layer]
      split <;> first | rfl | grind), mul, input_eq L ξ e]
  rfl

lemma act_eq (h : (p.layer i).op = .silu) (e : p.src i false = some j)
    (x : p.Pos) (a : p.Col) : val L s i x a ξ = Ops.silu (val L s j x a ξ) := by
  have he : L.data.code (i,x,a,.value) = .row (.silu (L.data.input i (Nat.le_succ _) false x a)) := by
    simp only [code, forward, data_layer]
    split <;> first | rfl | grind
  unfold val
  erw [row L ξ he]
  exact congrArg Ops.silu (input_eq L ξ e (Nat.le_succ _) x a)

end TensorEngine.Core.AdamCompile.Plan.Support
