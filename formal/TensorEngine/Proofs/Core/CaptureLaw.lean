/- The population is a finite empirical law of actual executed rows, at any
   point on any scale ray. The same constants and dictionary budget must
   work throughout. No RMS comparison discharges the coupling. -/
import TensorEngine.Core.CaptureLaw
import TensorEngine.Proofs.Core.TermEval

namespace TensorEngine.Core.CaptureLaw
open Term
noncomputable section

abbrev Values := Nat → Tensor ℝ

/-- Concatenation at its actual segment offsets; an axis is replaced, not
    identified with a different label of the same size. -/
def cat (ext : Nat → Nat) (v : Values) (c : Coord) : List Movement → ℝ
  | [] => 0
  | (a,[x],.part l j xs) :: es =>
    let start := ((xs.take j).map ext).sum
    if start ≤ c l ∧ c l < start + ext x then v a (c.set x (c l - start)) else cat ext v c es
  | _ :: es => cat ext v c es

/-- The actual one-operand read map at fixed layout, including zero padding.
    This also covers affine windows whose dimension names TermEval leaves open. -/
abbrev Layout := Nat → Coord → Option Coord

def ordinary (t : Valued) (e : Env ℝ) : Layout := fun i =>
  match t.nd i with
  | .move _ [(a, axes, act)] => t.pull e.ext i a axes act
  | _ => fun _ => none

/-- A fold is one step, with its history supplied in the environment. -/
def extend (t : Valued) (layout : Layout) (e : Env ℝ) (v : Values) (i : Nat) : Tensor ℝ :=
  match t.nd i with
  | .fold _ a _ => v a
  | .move _ [(a,_,_)] => readAt (layout i) (v a)
  | .move _ (p :: q :: es) => fun c => cat e.ext v c (p :: q :: es)
  | _ => t.step e v i

def Run (t : Valued) (layout : Layout) (e : Env ℝ) (v : Values) : Prop :=
  ∀ i < t.term.nodes.size, v i = extend t layout e v i

theorem eval_run (t : Valued) (ht : t.evaluable) (e : Env ℝ) :
    Run t (ordinary t e) e (t.v e) ∧ t.v e t.term.root = t.eval e := by
  refine ⟨fun i hi => ?_, rfl⟩
  rw [t.v_fix ht e hi]
  have ok := (t.evaluable_node ht hi).1
  unfold extend
  split
  · simp_all [Valued.nodeOk]
  · rename_i hn
    simp [Valued.step, ordinary, hn]
  · simp_all [Valued.nodeOk]
  · rfl

variable {layout : Layout}

def mark (r : Request) (i : Nat) := (pass r).getD i {}

lemma facts {r : Request} (h : valid r) {i : Nat} (hi : i < r.dag.term.nodes.size) :
    supported r.dag i ∧ (∀ j ∈ (r.dag.nd i).refs, j < i) := by
  simp only [valid, Bool.and_eq_true, List.all_eq_true, List.mem_range, decide_eq_true_eq] at h
  exact (h.2 i hi).1

lemma mark_fix {r : Request} (h : valid r) {i : Nat} (hi : i < r.dag.term.nodes.size) :
    mark r i = transfer r (mark r) i := by
  apply build_eq ({} : Mark) (transfer r) r.dag.term.nodes.size _ hi
  intro n hn f g fg
  have eq := fun a ha => fg a ((facts h hn).2 a ha)
  have he : rule r f n = rule r g n := by
    unfold rule
    split <;> try rfl
    all_goals simp only [*, Node.refs, Node.operands, List.mem_cons, List.not_mem_nil, or_false] at eq
    all_goals try simp only [eq _ (Or.inl rfl), eq _ (Or.inr rfl)]
    all_goals try simp only [eq _ rfl]
    · congr 2
      refine List.map_congr_left fun e he => ?_
      rw [eq _ (List.mem_map.mpr ⟨e,he,rfl⟩)]
  unfold transfer
  rw [he]
  split
  · rfl
  · rw [List.map_congr_left (l := (r.dag.nd n).refs) (f := fun a => (f a).sources)
    (g := fun a => (g a).sources) (fun a ha => congrArg Mark.sources (eq a ha))]

/-- Every input (including aliases, gate sources and subleading writes)
    and every coefficient of a linear response remains in scope. -/
theorem ledger_sound (r : Request) :
    (analyse r).ports = List.range r.laws.size ∧
    ∀ i < r.dag.term.nodes.size, ∀ w, (mark r i).gate = some w → (i,w) ∈ (analyse r).gates := by
  refine ⟨rfl, fun i hi w hw => List.mem_filterMap.mpr ⟨i, List.mem_range.mpr ?_, ?_⟩⟩
  · suffices (pass r).size = r.dag.term.nodes.size by rwa [this]
    unfold pass
    generalize r.dag.term.nodes.size = n
    induction n with
    | zero => rfl
    | succ k ih => simp only [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, Array.size_push, ih]
  · change (mark r i).gate.map _ = _
    rw [hw]
    rfl

/-- Paired measurements with a common reference. For diffuse signals the
    reference coefficient is zero (antipodal data); for mean signals two. -/
def Pair (k : ℝ) (x y z : Tensor ℝ) : Prop := ∀ c, x c + y c = k * z c

lemma box {k : ℝ} {x y z : Tensor ℝ} (h : Pair k x y z) (ext : Nat → Nat) (ls : List Nat) :
    Pair k (boxSum ext ls x) (boxSum ext ls y) (boxSum ext ls z) := by
  intro c
  rw [← boxSum_add, show (fun u => x u + y u) = (fun u => k * z u) from funext h]
  induction ls generalizing c with
  | nil => rfl
  | cons l ls ih => simp only [boxSum_cons, ih, Finset.mul_sum]

lemma uniform_eq {ls : List Law} {l : Law} (hl : l ≠ .unknown) (h : uniform ls = l) :
    ∀ x ∈ ls, x = l := by
  simp only [uniform] at h
  split at h
  · subst l
    rename_i ha
    simpa using ha
  · exact (hl h.symm).elim

lemma cat_pair {k : ℝ} {x y z : Values} (ext : Nat → Nat) (es : List Movement)
    (h : ∀ e ∈ es, Pair k (x e.1) (y e.1) (z e.1)) :
    Pair k (fun c => cat ext x c es) (fun c => cat ext y c es) (fun c => cat ext z c es) := by
  intro c
  induction es with
  | nil => simp [cat]
  | cons p ps ih =>
    have hp := h p (by simp)
    specialize ih fun e he => h e (by simp [he])
    dsimp only
    rw [cat.eq_def, cat.eq_def, cat.eq_def]
    split <;> rename_i heq <;> cases heq
    · dsimp only
      split
      · exact hp _
      · exact ih
    · exact ih

/-- A signal path starts at the selected read or write, and stops at
    the recorded multiplier edge. A repeated factor is also a value. -/
inductive Signal (r : Request) : Nat → Prop
  | start {i} (h : site r = some i) : Signal r i
  | step {i j} (hi : Signal r i) (hj : j ∈ (r.dag.nd i).refs)
      (edge : (rule r (mark r) i).2 = none ∨
        ∃ w, (rule r (mark r) i).2 = some w ∧
          ((r.dag.nd i).refs = [j,w] ∨ (r.dag.nd i).refs = [w,j])) : Signal r j

structure Coupling (r : Request) (layout : Layout) (l : Law) (k : ℝ) (a b d : Env ℝ) (x y z : Values) : Prop where
  left : Run r.dag layout a x
  right : Run r.dag layout b y
  center : Run r.dag layout d z
  extL : a.ext = d.ext
  extR : b.ext = d.ext
  signals : ∀ n p ls, Signal r n → r.dag.nd n = .input p ls → r.laws.getD p .unknown = l → ∀ u, a.input p u + b.input p u = k * d.input p u
  held : ∀ i w, (i,w) ∈ (analyse r).gates → x w = z w ∧ y w = z w

lemma product_pair {r : Request} {l : Law} {k : ℝ} {a b d : Env ℝ} {x y z : Values}
    (h : Coupling r layout l k a b d x y z) (hl : l ≠ .unknown) {i u v : Nat}
    (hw : (weighted r (mark r u) (mark r v) v).1 = l)
    (hg : (i,v) ∈ (analyse r).gates)
    (ih : (mark r u).law = l → Pair k (x u) (y u) (z u)) :
    Pair k (fun c => x u c * x v c) (fun c => y u c * y v c) (fun c => z u c * z v c) := by
  simp only [weighted] at hw
  split at hw
  · intro c
    rw [(h.held i v hg).1, (h.held i v hg).2, ← add_mul, ih hw, mul_assoc]
  · exact (hl hw.symm).elim

set_option maxHeartbeats 1600000 in
lemma response {r : Request} {l : Law} {k : ℝ} {a b d : Env ℝ} {x y z : Values}
    (hv : valid r) (h : Coupling r layout l k a b d x y z) (hl : l ≠ .unknown)
    {i : Nat} (hi : i < r.dag.term.nodes.size) (live : Signal r i) (law : (mark r i).law = l) :
    Pair k (x i) (y i) (z i) := by
  induction i using Nat.strong_induction_on with
  | _ i ih =>
    have refs := (facts hv hi).2
    have prev := fun j hj he => ih j (refs j hj) (lt_trans (refs j hj) hi) (Signal.step live hj he)
    have hg := (ledger_sound r).2 i hi
    rw [mark_fix hv hi] at law hg
    simp only [transfer] at law hg
    rw [h.left i hi, h.right i hi, h.center i hi]
    unfold rule at law hg
    split at law <;> rename_i hn
    all_goals try exact (hl law.symm).elim
    all_goals simp only [rule, hn, Node.refs, Node.operands, List.mem_cons, List.not_mem_nil, or_false] at prev
    all_goals simp only [extend, hn, Valued.step, h.extL, h.extR]
    · exact fun c => h.signals _ _ _ live hn law _
    · exact prev _ (.inl rfl) (.inl trivial) law
    · exact prev _ rfl (.inl trivial) law
    · rename_i ls es
      have he : ∀ e ∈ es, Pair k (x e.1) (y e.1) (z e.1) := by
        intro e hem
        exact prev _ (List.mem_map.mpr ⟨e,hem,rfl⟩) (.inl trivial) (uniform_eq hl law _ (List.mem_map.mpr ⟨e,hem,rfl⟩))
      rcases es with _ | ⟨⟨u, axes, act⟩, _ | ⟨q, ps⟩⟩
      · intro c
        simp
      · simp only
        intro c
        unfold readAt
        split
        · exact he _ (List.mem_cons_self ..) _
        · simp
      · simp only
        exact cat_pair _ _ he
    · have h₁ := prev _ (.inl rfl) (.inl trivial) (uniform_eq hl law _ (by simp))
      have h₂ := prev _ (.inr rfl) (.inl trivial) (uniform_eq hl law _ (by simp))
      intro c
      simp only [Fn.ofName, List.map_cons, List.map_nil, Fn.apply]
      linear_combination h₁ c + h₂ c
    · have h₁ := prev _ (.inl rfl) (.inl trivial) (uniform_eq hl law _ (by simp))
      have h₂ := prev _ (.inr rfl) (.inl trivial) (uniform_eq hl law _ (by simp))
      intro c
      simp only [Fn.ofName, List.map_cons, List.map_nil, Fn.apply]
      linear_combination h₁ c - h₂ c
    all_goals try
      simp only [hn] at hg
      split at law
      · rename_i hleft
        have hp := product_pair h hl law (hg _ (by simp [hleft, weighted])) (prev _ (.inr rfl) (.inr ⟨_, by simp [hleft, weighted], .inr rfl⟩))
        simp only [Fn.ofName, List.map_cons, List.map_nil, Fn.apply, prodList_eq, List.prod_cons, List.prod_nil, mul_one]
        first | exact fun c => by simpa only [mul_comm] using hp c
              | apply box; exact fun c => by simpa only [mul_comm] using hp c
      · rename_i hright
        have hp := product_pair h hl law (hg _ (by simp [hright, weighted])) (prev _ (.inl rfl) (.inr ⟨_, by simp [hright, weighted], .inl rfl⟩))
        simp only [Fn.ofName, List.map_cons, List.map_nil, Fn.apply, prodList_eq, List.prod_cons, List.prod_nil, mul_one]
        first | exact hp | exact box hp _ _
    split at law
    · rename_i hs
      simp only [hs]
      exact box (prev _ rfl (.inl (by simp [hs])) law) _ _
    · rename_i hs
      simp only [hs]
      intro c
      rw [← add_div, box (prev _ rfl (.inl (by simp [hs])) law), mul_div_assoc]
    · exact (hl law.symm).elim

lemma selected {r : Request} {l : Law} (h : (analyse r).evidence = .response l) :
    valid r ∧ l ≠ .unknown ∧ ∃ i, site r = some i ∧ i < r.dag.term.nodes.size ∧ (mark r i).law = l := by
  simp only [analyse, select] at h
  split at h <;> try contradiction
  rename_i hv
  split at h <;> try contradiction
  rename_i i hs
  split at h <;> try contradiction
  rename_i hi
  split at h <;> try contradiction
  split at h <;> try contradiction
  split at h <;> try contradiction
  rename_i hl
  cases h
  refine ⟨hv, ?_, i, hs, Nat.lt_of_not_ge hi, rfl⟩
  rcases hl with ⟨hm,_⟩ | ⟨hd,_⟩
  · rw [hm]
    decide
  · rw [hd]
    decide

variable {N M : ℕ}

abbrev Rows (N M : ℕ) := Fin N → Fin M → ℝ

/-- N² times mean energy, and N² times total energy. -/
def shared (x : Rows N M) : ℝ := ∑ j, (∑ i, x i j) ^ 2
def total (x : Rows N M) : ℝ := ∑ j, (N : ℝ) * ∑ i, x i j ^ 2

lemma upper (x : Rows N M) : shared x ≤ total x := by
  refine Finset.sum_le_sum fun j _ => ?_
  simpa using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun _ : Fin N => (1 : ℝ)) (fun i => x i j)

/-- Actual rows of the coupled traces at the returned read/write site.
    For diffuse, the reference can be different in each pair. -/
structure Population (r : Request) (layout : Layout) (l : Law) (k : ℝ) (x : Rows N M) (z : Fin M → ℝ) where
  env : Fin N → Env ℝ
  ref : Fin N → Env ℝ
  v : Fin N → Values
  w : Fin N → Values
  perm : Equiv.Perm (Fin N)
  pair : ∀ i, Coupling r layout l k (env i) (env (perm i)) (ref i) (v i) (v (perm i)) (w i)
  coord : Fin N → Fin M → Coord
  same : ∀ i, coord (perm i) = coord i
  rows : ∀ n, site r = some n → ∀ i j, x i j = v i n (coord i j)
  center : ∀ n, site r = some n → k ≠ 0 → ∀ i j, z j = w i n (coord i j)

lemma aggregate {r : Request} {l : Law} {k : ℝ} {x : Rows N M} {z : Fin M → ℝ}
    (h : (analyse r).evidence = .response l) (p : Population r layout l k x z) (j : Fin M) :
    2 * (∑ i, x i j) = N * (k * z j) := by
  obtain ⟨hv, hl, n, hs, hn, law⟩ := selected h
  have hp : ∀ i, x i j + x (p.perm i) j = k * z j := by
    intro i
    rw [p.rows n hs, p.rows n hs, p.same, response hv (p.pair i) hl hn (.start hs) law]
    by_cases hk : k = 0
    · simp [hk]
    · rw [p.center n hs hk i]
  rw [two_mul]
  have he := Equiv.sum_comp p.perm (fun i => x i j)
  simpa only [Finset.sum_add_distrib, he, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul] using Finset.sum_congr (s₁ := Finset.univ) rfl (fun i _ => hp i)

theorem diffuse_sound {r : Request} {x : Rows N M} {z : Fin M → ℝ}
    (h : (analyse r).evidence = .response .diffuse) (p : Population r layout .diffuse 0 x z)
    (_ht : 0 < total x) : shared x / total x = 0 := by
  have hz : shared x = 0 := by
    apply Finset.sum_eq_zero
    intro j _
    have := aggregate h p j
    simp at this
    simp [this]
  exact (div_eq_zero_iff.mpr (.inl hz))

theorem mean_sound {r : Request} {x : Rows N M} {z : Fin M → ℝ} {C : ℝ}
    (h : (analyse r).evidence = .response .mean) (p : Population r layout .mean 2 x z)
    (ht : 0 < total x) (hc : 0 < C)
    (budget : total x ≤ C * ∑ j, ((N : ℝ) * z j) ^ 2) :
    1 / C ≤ shared x / total x ∧ shared x / total x ≤ 1 := by
  have hs : shared x = ∑ j, ((N : ℝ) * z j) ^ 2 := by
    refine Finset.sum_congr rfl fun j _ => ?_
    have he : ∑ i, x i j = N * z j := by linarith [aggregate h p j]
    rw [he]
  refine ⟨(div_le_div_iff₀ hc ht).mpr ?_, (div_le_one ht).mpr (upper x)⟩
  rwa [hs, one_mul, mul_comm _ C]

lemma cat_congr {x y : Values} (ext : Nat → Nat) (c : Coord) (es : List Movement)
    (h : ∀ e ∈ es, x e.1 = y e.1) : cat ext x c es = cat ext y c es := by
  induction es with
  | nil => rfl
  | cons p ps ih =>
    have hp := h p (by simp)
    specialize ih fun e he => h e (by simp [he])
    rw [cat.eq_def, cat.eq_def]
    split <;> rename_i heq <;> cases heq
    · simp [hp, ih]
    · exact ih

lemma deterministic {r : Request} (hv : valid r) {e : Env ℝ} {x y : Values}
    (hx : Run r.dag layout e x) (hy : Run r.dag layout e y) {i : Nat} (hi : i < r.dag.term.nodes.size) :
    x i = y i := by
  induction i using Nat.strong_induction_on with
  | _ i ih =>
    have prev : ∀ j ∈ (r.dag.nd i).operands, x j = y j := by
      intro j hj
      have := (facts hv hi).2 j (Valued.refs_of_operands hj)
      exact ih j this (lt_trans this hi)
    have step := r.dag.step_congr e i prev
    rw [hx i hi, hy i hi]
    unfold extend
    split
    · rename_i hn
      simp only [hn, Node.operands] at prev
      exact prev _ (List.mem_cons_self ..)
    · rename_i hn
      simp only [hn, Node.operands, List.map_cons, List.map_nil] at prev
      rw [prev _ (List.mem_cons_self ..)]
    · rename_i hn
      funext c
      apply cat_congr
      intro u hu
      apply prev
      simp only [hn, Node.operands]
      exact List.mem_map.mpr ⟨u,hu,rfl⟩
    · exact step

/-- A fixed finite dictionary of joint input templates (not a bound on
    marginal RMS) suffices even for repeated and permuted ports. -/
theorem frame_sound {r : Request} (h : (analyse r).evidence = .dictionary)
    {B : ℕ} (e : Fin B → Env ℝ) (coord : Fin B → Fin M → Coord) (key : Fin N → Fin B)
    (v : Fin N → Values) (run : ∀ i, Run r.dag layout (e (key i)) (v i)) :
    ∃ n, site r = some n ∧ ∃ dict : Fin B → Fin M → ℝ,
      ∀ i j, v i n (coord (key i) j) = dict (key i) j := by
  simp only [analyse, select] at h
  split at h <;> try contradiction
  rename_i hv
  split at h <;> try contradiction
  rename_i n hs
  split at h <;> try contradiction
  rename_i hn
  classical
  refine ⟨n,hs,fun b j => if he : ∃ i, key i = b then v he.choose n (coord b j) else 0, ?_⟩
  intro i j
  have he : ∃ i', key i' = key i := ⟨i,rfl⟩
  dsimp only
  simp only [he, ↓reduceDIte]
  have hr := run he.choose
  rw [he.choose_spec] at hr
  rw [deterministic hv (run i) hr (Nat.lt_of_not_ge hn)]

/-- The actual final entries, not a row/column sum flag. A uniform
    envelope implies capture for either exact or defective normalisation. -/
theorem spread_sound {r : Request} (h : (analyse r).evidence = .spread)
    {e : Fin N → Env ℝ} {v : Fin N → Values} (_run : ∀ i, Run r.dag layout (e i) (v i))
    (coord : Fin N → Fin M → Coord) (x : Rows N M)
    (rows : ∀ i j, x i j = v i r.dag.term.root (coord i j))
    {b K : ℝ} (hb : 0 < b) (hk : 0 < K) (ht : 0 < total x)
    (bounds : ∀ i j, b ≤ v i r.dag.term.root (coord i j) ∧ v i r.dag.term.root (coord i j) ≤ K * b) :
    site r = some r.dag.term.root ∧ 1 / K^2 ≤ shared x / total x ∧ shared x / total x ≤ 1 := by
  have hw : r.write = none := by
    simp only [analyse, select] at h
    split at h <;> try contradiction
    split at h <;> try contradiction
    split at h <;> try contradiction
    split at h
    · rename_i ha
      simpa using (Bool.and_eq_true_iff.mp ha).2
    · split at h <;> try contradiction
      split at h <;> contradiction
  refine ⟨by simp [site,hw], (div_le_div_iff₀ (sq_pos_of_pos hk) ht).mpr ?_, (div_le_one ht).mpr (upper x)⟩
  rw [one_mul, shared, Finset.sum_mul]
  refine Finset.sum_le_sum fun j _ => ?_
  have hentry (i) : b ≤ x i j ∧ x i j ≤ K * b := by rw [rows]; exact bounds i j
  have lo : N * b ≤ ∑ i, x i j := by
    simpa using Finset.sum_le_sum (s := Finset.univ) (fun i _ => (hentry i).1)
  have hi : ∑ i, x i j ^ 2 ≤ N * (K * b)^2 := by
    simpa using Finset.sum_le_sum (s := Finset.univ)
      (fun i _ => pow_le_pow_left₀ (hb.le.trans (hentry i).1) (hentry i).2 2)
  calc
    _ ≤ (N : ℝ) * (N * (K * b)^2) := mul_le_mul_of_nonneg_left hi (by positivity)
    _ = ((N : ℝ) * b)^2 * K^2 := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (by positivity) lo 2) (sq_nonneg _)

/-- A write is an actual piece of the executed step. No claim about
    dominance, mixing, or the result of iterating that step. -/
theorem site_sound {r : Request} {n : Nat} {e : Env ℝ} {v : Values}
    (h : (analyse r).evidence ≠ .none) (hs : site r = some n) (run : Run r.dag layout e v) :
    (r.write = none ∧ n = r.dag.term.root) ∨
    (∃ a, ∀ c, v r.dag.term.root c = v a c + v n c) ∨
    (∃ l u w, ∀ c, e.ext u ≤ c l → c l < e.ext u + e.ext w →
       v r.dag.term.root c = v n (c.set w (c l - e.ext u))) := by
  have hv : valid r := by
    by_contra hn
    simp [analyse, select, hn] at h
  have hr : r.dag.term.root < r.dag.term.nodes.size := by
    simp only [valid, Bool.and_eq_true, beq_iff_eq] at hv
    exact hv.1.1.2.le
  have refs := (facts hv hr).2
  have root := run _ hr
  simp only [site] at hs
  split at hs
  · rename_i hw
    exact .inl ⟨hw, (Option.some.inj hs).symm⟩
  · split at hs <;> try contradiction
    rename_i ls s state hf
    have step := run s (lt_trans (refs s (by simp [hf, Node.refs])) hr)
    simp only [extend, hf] at root
    split at hs <;> try contradiction
    · rename_i ls' a u l xs b w m ys he _
      split at hs <;> try contradiction
      rename_i hb
      obtain ⟨_,rfl,rfl,rfl,_⟩ := hb
      obtain rfl := Option.some.inj hs
      refine .inr (.inr ⟨l,u,w,?_⟩)
      intro c lo hi
      rw [root, step]
      simp [extend, he, cat, not_lt.mpr lo, lo, hi]
    · rename_i ls' a w c he _
      split at hs <;> try contradiction
      obtain rfl := Option.some.inj hs
      refine .inr (.inl ⟨a,?_⟩)
      intro c
      rw [root, step]
      simp only [extend, he, Valued.step, Fn.ofName, Fn.apply, List.map_cons, List.map_nil]
  · contradiction

#print axioms site_sound
#print axioms eval_run
#print axioms ledger_sound
#print axioms frame_sound
#print axioms mean_sound
#print axioms diffuse_sound
#print axioms spread_sound
end
end TensorEngine.Core.CaptureLaw
