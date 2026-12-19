import TensorEngine.Core.GainSites
import TensorEngine.Proofs.Core.TermEval

namespace TensorEngine.Core.GainSites
open Term TensorEngine.Ops
noncomputable section

def forward (env : Env ℝ) (v : Nat → Tensor ℝ) : Primal → Tensor ℝ
  | .product ls args => boxSum env.ext ls fun c => prodList (args.map (v · c))
  | .reduce ls a m => fun c =>
    let s := boxSum env.ext ls (v a) c
    if m then s / Valued.count env.ext ls else s

def send (t : Valued) (env : Env ℝ) (v : Nat → Tensor ℝ) (n : Nat) (dy : Tensor ℝ)
    (e : Edge) : Nat × Tensor ℝ :=
  (e.target, match e.pull with
  | .product others => boxSum env.ext e.over fun c => dy c * prodList (others.map (v · c))
  | .deriv f k args => boxSum env.ext e.over fun c => dy c * f.partial k (args.map (v · c))
  | .scatter axes act => fun c =>
      boxSum env.ext e.over (sendAt (t.labelsOf e.target) (t.pull env.ext n e.target axes act) dy c) c
  | .winners => fun c =>
      let w := winnersAt (v n) (v e.target)
      dy c / boxSum env.ext e.over w c * w c
  | .broadcast ls => fun c => dy c / Valued.count env.ext ls)

variable (t : Valued)

theorem node_sound (ht : admitted t) {n : Nat} (hn : n < t.term.nodes.size) :
    t.nodeOk n ∧ (∀ a ∈ (t.nd n).operands, a < n) ∧ (t.labelsOf n).Nodup := by
  simp only [admitted, Bool.and_eq_true, List.all_eq_true, List.mem_range, decide_eq_true_eq] at ht
  have h := (ht.2 n hn).1
  exact ⟨h.1.1, fun _ ha => h.1.2 _ (Valued.refs_of_operands ha), h.2⟩

lemma root_lt (ht : admitted t) : t.term.root < t.term.nodes.size := by
  simp only [admitted, Bool.and_eq_true, beq_iff_eq] at ht
  omega

lemma v_fix (ht : admitted t) (env : Env ℝ) {n : Nat} (hn : n < t.term.nodes.size) :
    t.v env n = t.step env (t.v env) n :=
  build_eq _ _ _ (fun m hm _ _ h => t.step_congr env m fun a ha => h a ((node_sound t ht hm).2.1 a ha)) hn

theorem trace_at {n : Nat} (hn : n < t.term.nodes.size) :
    (trace t)[n]? = some (row t n) := by
  simp [trace, hn]

theorem instruction_sound (env : Env ℝ) (v : Nat → Tensor ℝ) {n : Nat} (hn : n < t.term.nodes.size)
    {r : Row} (hr : (trace t)[n]? = some r) :
    match r.forward with
    | some k => t.step env v n = forward env v k
    | none => (match t.nd n with
      | .ein .. => False
      | .red .. => t.val n ≠ .how .mean ∧ t.val n ≠ .how .sum
      | _ => True) := by
  rw [trace_at t hn] at hr
  cases hr
  cases h : t.nd n <;> simp [row, h]
  case ein => simp [Valued.step, h, forward]
  case co ls fn args => cases Fn.ofName fn <;> trivial
  case move ls edges =>
    rcases edges with _ | ⟨⟨a,axes,act⟩,_|⟨x,xs⟩⟩ <;> trivial
  case red =>
    cases hv : t.val n <;> simp
    cases ‹How› <;> simp
    all_goals simp [Valued.step, h, hv, forward]

theorem reverse_sound (env : Env ℝ) (v : Nat → Tensor ℝ) (dy : Tensor ℝ)
    {n : Nat} (hn : n < t.term.nodes.size) {r : Row} (hr : (trace t)[n]? = some r) :
    r.sends.map (send t env v n dy) = t.send env v n dy := by
  rw [trace_at t hn] at hr
  cases hr
  cases h : t.nd n <;> simp [row, Valued.send, h, List.map_map, Function.comp_def, send]
  case co => split <;> simp_all [List.map_map, Function.comp_def, send]
  case red =>
    cases hv : t.val n <;> try rfl
    cases ‹How› <;> simp [send, Valued.count]
  case move ls edges =>
    rcases edges with _ | ⟨⟨a,axes,act⟩,_|⟨x,xs⟩⟩ <;> rfl

/-- The box has exactly this many ordered members, before removal of structural zeros. -/
theorem length_sound (ext : Nat → Nat) (ls : List Nat) (c : Coord) :
    boxSum ext ls (fun _ => (1 : ℝ)) c = Valued.count ext ls := by
  induction ls generalizing c with
  | nil => simp [Valued.count]
  | cons l ls ih =>
    rw [boxSum_cons]
    simp only [ih, Valued.count, ← List.prod_eq_foldl]
    simp

/-- At one use and free coordinate, take the second moment in the conditional
    law of the summands. The diagonal is included in each coherence class. -/
theorem gain_sound {ι : Type} [DecidableEq ι] (l : Law) (active : Finset ι) (peers : ι → Finset ι)
    (gram : ι → ι → ℝ) (ms : ℝ) (size : active.card = l.active)
    (sub : ∀ i ∈ active, peers i ⊆ active) (copies : ∀ i ∈ active, (peers i).card = l.repeats)
    (law : ∀ i ∈ active, ∀ j ∈ active, gram i j = if j ∈ peers i then ms else 0) :
    (∑ i ∈ active, ∑ j ∈ active, gram i j) = gainSq l * ms := by
  have item (i) (hi : i ∈ active) : (∑ j ∈ active, gram i j) = (l.repeats : ℝ) * ms := by
    rw [Finset.sum_congr rfl (law i hi), ← Finset.sum_filter,
        Finset.filter_mem_eq_inter, Finset.inter_eq_right.mpr (sub i hi)]
    simp [copies i hi]
  rw [Finset.sum_congr rfl item]
  simp [size, gainSq, mul_assoc]

theorem partial_sound {ι : Type} (active part : Finset ι) (sub : part ⊆ active)
    (gram : ι → ι → ℝ) (pos : ∀ i ∈ active, ∀ j ∈ active, 0 ≤ gram i j) :
    (∑ i ∈ part, ∑ j ∈ part, gram i j) ≤ ∑ i ∈ active, ∑ j ∈ active, gram i j := by
  apply le_trans _ (Finset.sum_le_sum_of_subset_of_nonneg sub
    (fun i hi _ => Finset.sum_nonneg (pos i hi)))
  exact Finset.sum_le_sum fun i hi => Finset.sum_le_sum_of_subset_of_nonneg sub
    fun j hj _ => pos i (sub hi) j hj

def values (s : Source) := build none (transfer t s) t.term.nodes.size

theorem values_fix (ht : admitted t) (s : Source) {n : Nat} (hn : n < t.term.nodes.size) :
    values t s n = transfer t s (values t s) n := by
  apply build_eq none (transfer t s) _ _ hn
  intro m hm f g h
  have he (a) (ha : a ∈ (t.nd m).operands) := h a ((node_sound t ht hm).2.1 a ha)
  unfold transfer
  split <;> simp_all [Node.operands]

open Filter Topology

/-- A scaling ray (use only power zero for exact evaluation). -/
structure Ray where
  w : ℚ → ℕ → ℝ
  pos : ∀ p k, 0 < w p k
  one : ∀ k, w 0 k = 1
  mul : ∀ p q k, w (p+q) k = w p k * w q k
  lower : ∀ p q, p < q → Tendsto (fun k => w p k / w q k) atTop (𝓝 0)

def At (r : Ray) (l : Lead) (f : ℕ → ℝ) (z : ℝ := 1) : Prop :=
  Tendsto (fun k => f k / r.w l.power k) atTop (𝓝 ((l.coeff : ℝ) * z))

variable {z : ℝ} {r : Ray} {x y : Lead} {f g : ℕ → ℝ}

lemma At.lower (h : At r x f z) (lt : x.power < y.power) :
    Tendsto (fun k => f k / r.w y.power k) atTop (𝓝 0) := by
  have hh := Tendsto.mul h (r.lower _ _ lt)
  rw [mul_zero] at hh
  refine hh.congr fun k => ?_
  field_simp [(r.pos _ k).ne']

lemma At.add (a : At r x f z) (b : At r y g z) : At r (plus x y) (fun k => f k + g k) z := by
  unfold At plus
  split
  · simpa only [add_div, zero_add] using (a.lower (y := y) ‹_›).add b
  split
  · simpa only [add_div, add_zero] using Tendsto.add a (b.lower (y := x) ‹_›)
  have he : x.power = y.power := le_antisymm (not_lt.mp ‹¬ y.power < x.power›) (not_lt.mp ‹_›)
  simpa only [At, add_div, Rat.cast_add, add_mul, he] using Tendsto.add a b

lemma At.scale (a : At r x f) (b : At r y g z) : At r (times x y) (fun k => f k * g k) z := by
  simpa only [At, times, r.mul, Rat.cast_mul, div_mul_div_comm, mul_one, mul_assoc] using Tendsto.mul a b

lemma At.neg (a : At r x f z) : At r (times ⟨0,-1⟩ x) (fun k => -f k) z := by
  simpa [At, times, neg_div] using Tendsto.neg a

/-- Two evaluations differing by the chosen source. The executed multiplier is
    common to them. Inputs can be aliases; each port states its own response. -/
structure Run (s : Source) (r : Ray) (c : ℕ → Coord) (u v : ℕ → Env ℝ) (amplitude : ℝ) : Prop where
  input : ∀ i ls n a, t.nd n = .input i ls → s.inputs[i]? = some a →
    At r a (fun k => (v k).input i (ls.map (c k)) - (u k).input i (ls.map (c k))) amplitude
  fac : ∀ n, scalar t n → (∀ k, (v k).leaf n [] = (u k).leaf n []) ∧
    At r s.factor (fun k => (u k).leaf n [])

variable {s : Source} {u v : ℕ → Env ℝ} {c : ℕ → Coord}

lemma factor_value (ht : admitted t) (e : Env ℝ) {a : Nat} (ha : a < t.term.nodes.size)
    (h : scalar t a) (d : Coord) : t.v e a d = e.leaf a [] := by
  unfold scalar at h
  split at h
  · rw [v_fix t ht e ha]
    simp_all [Valued.step]
  · contradiction

theorem leading_sound (ht : admitted t) (run : Run t s r c u v z)
    {l : Lead} (h : own t s = some l) :
    At r l (fun k => t.eval (v k) (c k) - t.eval (u k) (c k)) z := by
  suffices ∀ n < t.term.nodes.size, ∀ y, values t s n = some y →
      At r y (fun k => t.v (v k) n (c k) - t.v (u k) n (c k)) z from
    this _ (root_lt t ht) l h
  intro n
  induction n using Nat.strong_induction_on with
  | h n ih =>
    intro hn y hy
    have earlier (a) (ha : a ∈ (t.nd n).operands) := (node_sound t ht hn).2.1 a ha
    have child (a) (ha : a ∈ (t.nd n).operands) := ih a (earlier a ha) (lt_trans (earlier a ha) hn)
    rw [values_fix t ht s hn] at hy
    unfold transfer at hy
    have eq (w : ℕ → Env ℝ) (k) := v_fix t ht (w k) hn
    split at hy <;> rename_i hd
    · simp only [eq v, eq u, Valued.step, hd]
      exact run.input _ _ _ _ hd hy
    · simp only [eq v, eq u, Valued.step, hd]
      exact child _ (by simp [hd, Node.operands]) _ hy
    · simp only [eq v, eq u, Valued.step, hd, Fn.ofName, Fn.apply, List.map]
      exact child _ (by simp [hd, Node.operands]) _ hy
    · rename_i ls a b
      cases ha : values t s a <;> cases hb : values t s b <;> simp [ha, hb] at hy
      subst y
      simp only [eq v, eq u, Valued.step, hd, Fn.ofName, Fn.apply, List.map, add_sub_add_comm]
      exact (child a (by simp [hd, Node.operands]) _ ha).add (child b (by simp [hd, Node.operands]) _ hb)
    · rename_i ls a
      cases ha : values t s a <;> simp [ha] at hy
      subst y
      simp only [eq v, eq u, Valued.step, hd, Fn.ofName, Fn.apply, List.map, neg_sub_neg]
      simpa only [neg_sub] using (child a (by simp [hd, Node.operands]) _ ha).neg
    · rename_i ls a b
      cases ha : values t s a <;> cases hb : values t s b <;> simp [ha, hb] at hy
      subst y
      simp only [eq v, eq u, Valued.step, hd, Fn.ofName, Fn.apply, List.map, sub_sub_sub_comm (t.v (v _) a _) (t.v (v _) b _)]
      simpa only [sub_eq_add_neg] using (child a (by simp [hd, Node.operands]) _ ha).add
        (child b (by simp [hd, Node.operands]) _ hb).neg
    · rename_i ls a b
      split_ifs at hy with hfa hfb
      · cases hb : values t s b <;> simp [hb] at hy
        subst y
        simp only [eq v, eq u, Valued.step, hd, Fn.ofName, Fn.apply, List.map,
          factor_value t ht _ (lt_trans (earlier a (by simp [hd, Node.operands])) hn) hfa,
          (run.fac a hfa).1, ← mul_sub]
        exact (run.fac a hfa).2.scale (child b (by simp [hd, Node.operands]) _ hb)
      · cases ha : values t s a <;> simp [ha] at hy
        subst y
        simp only [eq v, eq u, Valued.step, hd, Fn.ofName, Fn.apply, List.map,
          factor_value t ht _ (lt_trans (earlier b (by simp [hd, Node.operands])) hn) hfb,
          (run.fac b hfb).1, ← mul_sub, mul_comm _ ((u _).leaf b [])]
        exact (run.fac b hfb).2.scale (child a (by simp [hd, Node.operands]) _ ha)
    · contradiction

theorem exact_sound (ht : admitted t) (e d : Env ℝ) (z : Coord) {amplitude : ℝ}
    (run : Run t s r (fun _ => z) (fun _ => e) (fun _ => d) amplitude)
    {l : Lead} (h : own t s = some l) (hz : l.power = 0) :
    t.eval d z - t.eval e z = (l.coeff : ℝ) * amplitude := by
  have H := leading_sound t ht run h
  simp only [At, hz, r.one, div_one] at H
  exact tendsto_nhds_unique tendsto_const_nhds H

/-- Average within a conditioning cell. No independence of a draw and its input
    is inferred: both runs must use the same executed factor for each outcome. -/
theorem mean_sound {ι : Type} (ht : admitted t) (I : Finset ι) (p : ι → ℝ)
    (e d : ι → Env ℝ) (z : Coord) (sources : ι → Source) (out : ι → Lead) (a : ι → ℝ)
    (run : ∀ i ∈ I, Run t (sources i) r (fun _ => z) (fun _ => e i) (fun _ => d i) (a i))
    (h : ∀ i ∈ I, own t (sources i) = some (out i)) (hz : ∀ i ∈ I, (out i).power = 0) :
    (∑ i ∈ I, p i * t.eval (d i) z) - (∑ i ∈ I, p i * t.eval (e i) z) =
      ∑ i ∈ I, p i * ((out i).coeff * a i) := by
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i hi => by
    rw [← mul_sub, exact_sound t ht _ _ _ (run i hi) (h i hi) (hz i hi)]

theorem power_sound (k m a b : ℚ) (l : ℕ → Law)
    (hk : At r ⟨k,a⟩ (fun n => (l n).active))
    (hm : At r ⟨m,b⟩ (fun n => (l n).repeats)) :
    At r ⟨2 * gainPower k m,a*b⟩ (fun n => gainSq (l n)) := by
  have he : 2 * gainPower k m = k + m := by unfold gainPower; ring
  simpa only [he, times, gainSq, Nat.cast_mul] using hk.scale hm

/-- Second moment of a partial sum in a conditioning cell. -/
def moment {ι Ω : Type} (I : Finset Ω) (p : Ω → ℝ) (x : ι → Ω → ℝ) (s : Finset ι) :=
  ∑ w ∈ I, p w * (∑ i ∈ s, x i w)^2

def cross {ι Ω : Type} (I : Finset Ω) (p : Ω → ℝ) (x : ι → Ω → ℝ) (i j : ι) :=
  ∑ w ∈ I, p w * (x i w * x j w)

lemma expand {ι Ω : Type} (I : Finset Ω) (p : Ω → ℝ) (x : ι → Ω → ℝ) (s : Finset ι) :
    moment I p x s = ∑ i ∈ s, ∑ j ∈ s, cross I p x i j := by
  simp only [moment, cross, sq, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun w _ => by rw [mul_comm (x j w)]

/-- Bridge from the actual summand in instruction_sound or reverse_sound to
    the active members. D must establish pointwise support, including every
    omitted coordinate being zero, at this free coordinate. -/
theorem members_sound {ι : Type} (ext : Nat → Nat) (ls : List Nat) (c : Coord)
    (active : Finset ι) (addr : ι → Coord) (x : ι → ℝ) (summand : Tensor ℝ)
    (hd : ls.Nodup) (valid : ∀ i ∈ active, ∀ l ∈ ls, addr i l < ext l)
    (support : ∀ d : Coord, (∀ l, l ∉ ls → d l = c l) → (∀ l ∈ ls, d l < ext l) →
      summand d = ∑ i ∈ active, if ls.map d = ls.map (addr i) then x i else 0) :
    boxSum ext ls summand c = ∑ i ∈ active, x i := by
  let G : ι → Tensor ℝ := fun i d => if ls.map d = ls.map (addr i) then x i else 0
  rw [boxSum_congr ext ls c (g := fun d => ∑ i ∈ active, G i d) support, boxSum_sum]
  exact Finset.sum_congr rfl fun i hi => boxSum_indicator ext hd (valid i hi) (x i) c

theorem precision_sound {ι Ω : Type} [DecidableEq ι] (I : Finset Ω) (p : Ω → ℝ)
    (x : ι → Ω → ℝ) (l : Law) (active part : Finset ι) (peers : ι → Finset ι)
    (ms : ℝ) (pos : 0 < ms) (size : active.card = l.active)
    (sub : ∀ i ∈ active, peers i ⊆ active) (copies : ∀ i ∈ active, (peers i).card = l.repeats)
    (law : ∀ i ∈ active, ∀ j ∈ active, cross I p x i j = if j ∈ peers i then ms else 0)
    (self : ∀ i ∈ active, i ∈ peers i) (h : part ⊆ active) :
    (∀ i ∈ active, cross I p x i i = ms) ∧
    moment I p x active / ms = gainSq l ∧ moment I p x part ≤ moment I p x active := by
  refine ⟨fun i hi => by rw [law i hi i hi, if_pos (self i hi)], ?_⟩
  rw [expand, expand]
  constructor
  · rw [gain_sound l active peers _ ms size sub copies law, mul_div_cancel_right₀ _ pos.ne']
  · apply partial_sound active part h
    intro i hi j hj
    rw [law i hi j hj]
    split <;> linarith

lemma product_change (ext : Nat → Nat) (ls : List Nat) (w x : Tensor ℝ) (c : Coord) (z : ℝ) :
    boxSum ext ls (fun d => w d * (x d + z)) c - boxSum ext ls (fun d => w d * x d) c =
      z * boxSum ext ls w c := by
  rw [boxSum_mul_left ext ls (Reads.const z (fun _ => False)) (fun _ _ h => h)]
  simp only [mul_add, mul_comm _ z, boxSum_add, add_sub_cancel_left]

/-- At the actual free coordinate, for a copy response z in every member, the
    signed response depends on the SUM of the held weights, not their RMS. -/
theorem mix_sound (ht : admitted t) {i : Nat} {m : Mix} (h : mix t i = some m)
    (e d : Env ℝ) (c : Coord) (z k : ℝ)
    (ext : d.ext = e.ext)
    (fac : ∀ n, scalar t n → d.leaf n [] = k ∧ e.leaf n [] = k)
    (fixed : ∀ xs, d.input m.held xs = e.input m.held xs)
    (copies : ∀ xs, d.input i xs = e.input i xs + z) :
    ∃ a ls, t.nd a = .input m.held ls ∧
      t.eval d c - t.eval e c = k * z * boxSum e.ext m.over (fun q => e.input m.held (ls.map q)) c := by
  unfold mix at h
  split at h <;> try contradiction
  rename_i p f hr
  split at h <;> try contradiction
  rename_i hf
  split at h <;> try contradiction
  rename_i ls a b hp
  split at h <;> try contradiction
  rename_i u us v vs ha hb
  have earlier {n a} (hn : n < t.term.nodes.size) (ha : a ∈ (t.nd n).operands) :=
    lt_trans ((node_sound t ht hn).2.1 a ha) hn
  have p_lt := earlier (a := p) (root_lt t ht) (by simp [hr, Node.operands])
  have f_lt := earlier (a := f) (root_lt t ht) (by simp [hr, Node.operands])
  have a_lt := earlier (a := a) p_lt (by simp [hp, Node.operands])
  have b_lt := earlier (a := b) p_lt (by simp [hp, Node.operands])
  have eval (g : Env ℝ) (hg : g.leaf f [] = k) :
      t.eval g c = boxSum g.ext (t.summed ls [a,b])
        (fun q => g.input u (us.map q) * g.input v (vs.map q)) c * k := by
    change t.v g t.term.root c = _
    rw [v_fix t ht g (root_lt t ht)]
    have hk := factor_value t ht g f_lt hf c
    simp only [Valued.step, hr, Fn.ofName, Fn.apply, List.map, hk, hg, v_fix t ht g p_lt,
      hp, prodList_eq, List.prod_cons, List.prod_nil, mul_one, v_fix t ht g a_lt,
      v_fix t ht g b_lt, ha, hb]
  split_ifs at h <;> try contradiction
  · cases h
    subst i
    refine ⟨a, us, ha, ?_⟩
    rw [eval d (fac f hf).1, eval e (fac f hf).2, ext, ← sub_mul]
    simp only [fixed, copies]
    rw [product_change]
    ring
  · cases h
    subst i
    refine ⟨b, vs, hb, ?_⟩
    rw [eval d (fac f hf).1, eval e (fac f hf).2, ext, ← sub_mul]
    simp only [fixed, copies]
    simp only [mul_comm _ (e.input v _)]
    rw [product_change]
    ring

/-- This tests independence *given* the per-use incidence/Gram witness, not
    the truth of that distributional premise. The resulting k is the denominator
    of the selected average, not the total number of positions. -/
theorem exposure_sound {trained : Bool} {rows : List (List Nat)} {k : Nat}
    (h : independent trained rows = some k) :
    trained ∧ 0 < k ∧ ∀ xs ∈ rows, xs.length = k ∧ ∀ x ∈ xs, x = 1 := by
  simp only [independent] at h
  split at h
  · cases h
    rename_i ok
    simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, beq_iff_eq] at ok
    exact ⟨ok.1.1, ok.1.2, ok.2⟩
  · contradiction

theorem selected_average {ι Ω : Type} [DecidableEq ι] (I : Finset Ω) (p : Ω → ℝ)
    (x : ι → Ω → ℝ) (active : Finset ι) (peers : ι → Finset ι)
    (ms : ℝ) (sub : ∀ i ∈ active, peers i ⊆ active)
    (law : ∀ i ∈ active, ∀ j ∈ active, cross I p x i j = if j ∈ peers i then ms else 0)
    {trained : Bool} {rows : List (List Nat)} {k : Nat} (h : independent trained rows = some k)
    (row : (active.toList.map (fun i => (peers i).card)) ∈ rows) :
    moment I p x active / (k : ℝ)^2 = ms / k := by
  have info := exposure_sound h
  have ⟨len, single⟩ := info.2.2 _ row
  have size : active.card = k := by simpa using len
  have copies : ∀ i ∈ active, (peers i).card = 1 := fun i hi =>
    single _ (List.mem_map.mpr ⟨i, by simpa using hi, rfl⟩)
  have hk : (k : ℝ) ≠ 0 := by exact_mod_cast info.2.1.ne'
  rw [expand, gain_sound ⟨k,1⟩ active peers _ ms size sub copies law]
  simp only [gainSq, mul_one]
  field_simp

/-- A step's addends at the actual iteration. Only the body instructions
    (not slots or loop headers) can use instruction_sound and reverse_sound. -/
theorem loop_sound {b : Loop} (h : loop t = some b) :
    header t = some (b.state,b.step,b.read) ∧
    (∀ n < t.term.root, bodyOk t n) ∧
    ∀ (env : Env ℝ) (v : Nat → Tensor ℝ) (c : Coord),
      t.step env v b.step c = v b.carry c + v b.write c := by
  unfold loop at h
  cases hh : header t with
  | none => simp [hh] at h
  | some l =>
    rcases l with ⟨s,n,out⟩
    simp only [hh] at h
    split at h
    · rename_i ok
      simp only [Bool.and_eq_true, List.all_eq_true, List.mem_range] at ok
      split at h <;> try contradiction
      rename_i hd
      cases h
      refine ⟨rfl, ok.1.1.2, ?_⟩
      intro env v c
      simp [Valued.step, hd, Fn.ofName, Fn.apply]
    · contradiction

/-- Transport each write to the end of the actual unroll. Includes the
    initial state. The supplied suffix maps need only transport the carry;
    identity works for a plain additive stream. No decay or effective
    independent count is implied. -/
theorem writes_sound {b : Loop} (h : loop t = some b)
    (env : ℕ → Env ℝ) (v : ℕ → ℕ → Tensor ℝ) (suffix : ℕ → Tensor ℝ →+ ℝ)
    (n : ℕ) (next : ∀ i < n, v (i+1) b.state = t.step (env i) (v i) b.step)
    (carry : ∀ i < n, suffix (i+1) (v i b.carry) = suffix i (v i b.state)) :
    suffix n (v n b.state) = suffix 0 (v 0 b.state) +
      ∑ i ∈ Finset.range n, suffix (i+1) (v i b.write) := by
  induction n with
  | zero => simp
  | succ n ih =>
    have step : v (n+1) b.state = v n b.carry + v n b.write := by
      rw [next n (Nat.lt_succ_self _)]
      exact funext ((loop_sound t h).2.2 _ _)
    rw [step, map_add, carry n (Nat.lt_succ_self _), ih (fun i hi => next i (Nat.lt_succ_of_lt hi))
      (fun i hi => carry i (Nat.lt_succ_of_lt hi)), Finset.sum_range_succ, add_assoc]

#print axioms loop_sound
#print axioms writes_sound
#print axioms exposure_sound
#print axioms selected_average
#print axioms node_sound
#print axioms trace_at
#print axioms instruction_sound
#print axioms v_fix
#print axioms reverse_sound
#print axioms length_sound
#print axioms members_sound
#print axioms precision_sound
#print axioms power_sound
#print axioms leading_sound
#print axioms exact_sound
#print axioms mean_sound
#print axioms mix_sound

end
end TensorEngine.Core.GainSites
