/- Local soundness at step t of the shape-preserving kinds under `Pre/StepShape.lean`: the init part from
   `Kinds/Shape.lean`, the change part from the generated change rules (identity kinds: `change 0`; reshape:
   `RESHAPE_FORWARD` of the change; scale: `GAIN_FORWARD` of the factor and the change, each channel shifted by the
   factor) and the executed op acting on the change as on the input. -/
import TensorEngine.AbsInt.Pre.StepShape
import TensorEngine.AbsInt.Kinds.Shape

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ} {asm : String → Prop}

section rule

variable {op : OpInfo} {inputs : List ℕ} {p : Option ParamScales} {ctx : Ctx}

/-- A change node's value: the forward rule's exponent and each channel's max of `deltaChannels`. -/
theorem changeNode_some {vs : List ChangeVal} {f : Exp} {ch : Option Exp × Option Exp × Option Exp × Option Exp}
    (h : (changeNode op inputs p ctx).rule vs = some (f, ch)) :
    (forwardNode op inputs p ctx).rule (vs.map (·.1)) = some f ∧ ∃ tS tL tP tG de,
      (deltaChannels op (vs.map (·.1)) (vs.map (·.2.1)) (vs.map (·.2.2.1)) (vs.map (·.2.2.2.1)) (vs.map (·.2.2.2.2))
        p ctx).run {} = .ok ((tS, tL, tP, tG), de) ∧ ch = (maxList tS, maxList tL, maxList tP, maxList tG) := by
  simp only [changeNode] at h
  cases hf : (forward op (vs.map (·.1)) p ctx).run {} with
  | error => rw [hf] at h; cases h
  | ok fr =>
    cases hd : (deltaChannels op (vs.map (·.1)) (vs.map (·.2.1)) (vs.map (·.2.2.1)) (vs.map (·.2.2.2.1))
        (vs.map (·.2.2.2.2)) p ctx).run {} with
    | error => rw [hf, hd] at h; cases h
    | ok dr =>
      obtain ⟨fts, fe⟩ := fr
      obtain ⟨⟨tS, tL, tP, tG⟩, de⟩ := dr
      rw [hf, hd] at h
      simp only at h
      split_ifs at h with hreq
      obtain ⟨f', hf', hv⟩ := Option.map_eq_some_iff.mp h
      simp only [Prod.mk.injEq] at hv
      obtain ⟨rfl, rfl⟩ := hv
      simp only [Bool.and_eq_true] at hreq
      refine ⟨?_, tS, tL, tP, tG, de, rfl, rfl⟩
      simp only [forwardNode, hf, hreq.1, ite_true, hf']

theorem maxList_toList (o : Option Exp) : maxList o.toList = o := by cases o <;> rfl

theorem identity_deltaChannels (hk : op.kind ∈ Pre.identityStepKinds) (xs : List Exp) (a b c e : Option Exp) :
    (deltaChannels op xs [a] [b] [c] [e] p ctx).run {} = .ok ((a.toList, b.toList, c.toList, e.toList), {}) := by
  simp only [Pre.identityStepKinds, List.mem_cons, List.not_mem_nil, or_false] at hk
  rcases hk with hk | hk | hk <;> simp [deltaChannels, delta, hk, RuleSet.runDelta, eval, nth, need] <;> rfl

theorem reshape_deltaChannels (hk : op.kind = "reshape") (xs : List Exp) (a b c e : Option Exp) :
    (deltaChannels op xs [a] [b] [c] [e] p ctx).run {} = .ok (((a.map (one.add ·)).toList,
      (b.map (one.add ·)).toList, (c.map (one.add ·)).toList, (e.map (one.add ·)).toList), {}) := by
  rcases a with _ | a <;> rcases b with _ | b <;> rcases c with _ | c <;> rcases e with _ | e <;>
    simp [deltaChannels, delta, hk, RuleSet.runDelta, eval, nth, need, evalArgs, claimTerms, Claims.RESHAPE_FORWARD,
      combinations, Claim.present, Claim.exponent, Claim.termValue] <;> rfl

theorem scale_deltaChannels (hk : op.kind = "scale") {k : Exp} (hf : ctx.factor = some k) (xs : List Exp)
    (a b c e : Option Exp) :
    (deltaChannels op xs [a] [b] [c] [e] p ctx).run {} = .ok (((a.map ((one.add k).add ·)).toList,
      (b.map ((one.add k).add ·)).toList, (c.map ((one.add k).add ·)).toList, (e.map ((one.add k).add ·)).toList),
      {}) := by
  rcases a with _ | a <;> rcases b with _ | b <;> rcases c with _ | c <;> rcases e with _ | e <;>
    simp [deltaChannels, delta, hk, RuleSet.runDelta, eval, nth, need, hf, evalArgs, claimTerms, Claims.GAIN_FORWARD,
      combinations, Claim.present, Claim.exponent, Claim.termValue] <;> rfl

end rule

/-- A one-input step node's certificate: the input's `c0` (of the node's order, as `missing` checks for a kind
    combining as a map or a sum), the change rule's value `(f, ch)` for it, and the certificate built from them. -/
theorem stepCertify_one {d : UpdateDecl} {μ : Measure Ω} {n : StepNode Ω} {j : ℕ} {t : Tensor Ω}
    {cs : List StepCert} {c : StepCert} (hcomb : combine n.op.op.kind = some .unary ∨ combine n.op.op.kind = some .sum)
    (hcs : List.Forall₂ (fun t c => StepConc A r asm μ t.2 (.ok c)) [(j, t)] cs) (hm : n.missing d cs = none)
    (hc : n.certify d cs = some c) :
    ∃ c0 f ch, cs = [c0] ∧ Conc A r asm μ t.dim t.v0 c0.1 ∧ DConc A r asm μ t c0.2 ∧ c0.2.order = n.order ∧
      n.rule.rule [c0.val] = some (f, ch) ∧
      c = (Cert.of f (n.κ [c0.1]) (n.stated ++ (c0.1.stated ++ c0.2.stated)).eraseDups,
        ⟨ch, n.order, (n.κΔ d [c0]).1, if n.twoSided d [c0] then (n.κΔ d [c0]).2.1 else none, (n.κΔ d [c0]).2.2,
          (n.stated ++ (c0.1.stated ++ c0.2.stated)).eraseDups⟩) := by
  obtain ⟨c0, h0, rfl⟩ : ∃ c0, StepConc A r asm μ t (.ok c0) ∧ cs = [c0] := by
    cases hcs with
    | cons h0 h1 => cases h1; exact ⟨_, h0, rfl⟩
  have hord : c0.2.order = n.order := by
    by_contra hne
    have hK : ∀ m : ℕ, (if m = 0 then some n.order else (combine n.op.op.kind).map (needs · n.order m)) =
        some n.order := fun m => by
      split_ifs
      · rfl
      · rcases hcomb with h | h <;> simp [h, needs]
    simp only [StepNode.missing, hK] at hm
    simp [hne] at hm
  simp only [StepNode.certify, List.map_cons, List.map_nil, Option.map_eq_some_iff, List.flatMap_cons,
    List.flatMap_nil, List.append_nil] at hc
  obtain ⟨⟨f, ch⟩, he, rfl⟩ := hc
  exact ⟨c0, f, ch, rfl, h0.1, h0.2, hord, he, rfl⟩

/-- Init part of a one-input step certificate from the kind's init obligation, its stated assumptions widened by
    the change's. -/
theorem step_init {n : StepNode Ω} {μ : Measure Ω} {t : Tensor Ω} {od : ℝ → ℕ} {c0 : StepCert} {f : Exp}
    {ch : Option Exp × Option Exp × Option Exp × Option Exp}
    (hloc : n.toNode.LocalSound A r asm μ ⟨[t.dim], [t.v0]⟩ od) (h0 : Conc A r asm μ t.dim t.v0 c0.1)
    (he : n.rule.rule [c0.val] = some (f, ch)) :
    Conc A r asm μ od (fun N ω => n.exec N ω [t.v0 N ω])
      (Cert.of f (n.κ [c0.1]) (n.stated ++ (c0.1.stated ++ c0.2.stated)).eraseDups) := by
  have hf : (forwardNode n.op.op n.op.inputs n.op.p n.op.ctx).rule [c0.1.exp] = some f := (changeNode_some he).1
  have h := hloc [c0.1] _ (List.Forall₂.cons h0 List.Forall₂.nil)
    (by simp only [Node.certify, Node.rule, List.map_cons, List.map_nil]; rw [hf]; rfl)
  intro hasm
  refine h fun s hs => hasm s ?_
  simp only [Cert.of, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.mem_eraseDups,
    List.mem_append] at hs ⊢
  tauto

omit [MeasurableSpace Ω] in
theorem dmom_nonneg (k : ℕ) (t : Tensor Ω) (N : ℝ) (ω : Ω) : 0 ≤ dmom k t N ω :=
  div_nonneg (Finset.sum_nonneg fun _ _ => pow_nonneg (abs_nonneg _) _) (Nat.cast_nonneg _)

theorem chanSum_nonneg (c : DCert) {N : ℝ} (hN : 0 ≤ N) : 0 ≤ chanSum A r c N :=
  List.sum_nonneg fun _ hx => by
    obtain ⟨e, -, rfl⟩ := List.mem_map.mp hx
    exact Real.rpow_nonneg hN _

/-- The channels shifted by `s` (each `g e` of value `s + val e`) scale `chanSum` by `N^(k s)`. -/
theorem chanSum_shift {c c0 : DCert} (g : Exp → Exp) (s : ℝ) (hg : ∀ e, val A r (g e) = s + val A r e)
    (hord : c.order = c0.order)
    (hch : c.chans = (c0.chans.1.map g, c0.chans.2.1.map g, c0.chans.2.2.1.map g, c0.chans.2.2.2.map g))
    {N : ℝ} (hN : 0 < N) : chanSum A r c N = N ^ ((c0.order : ℝ) * s) * chanSum A r c0 N := by
  rcases c0 with ⟨⟨a, b, c', e⟩, k0, _, _, _, _⟩
  rcases c with ⟨ch, k, _, _, _, _⟩
  simp only at hch hord hg ⊢
  subst hch hord
  simp only [chanSum]
  have hp : ∀ x, N ^ ((k : ℝ) * val A r (g x)) = N ^ ((k : ℝ) * s) * N ^ ((k : ℝ) * val A r x) :=
    fun x => by rw [hg, mul_add, Real.rpow_add hN]
  rcases a with _ | a <;> rcases b with _ | b <;> rcases c' with _ | c' <;> rcases e with _ | e <;>
    simp [List.filterMap, hp] <;> ring

/-- A change certificate transferred through a map scaling the change's moment by `F N`, within `[b, a] G N` beyond
    the new threshold, the channels' scale multiplied by `G N`. -/
theorem dconc_mul {μ : Measure Ω} {t t' : Tensor Ω} {c0 c : DCert} (F G : ℝ → ℝ) (a b : ℝ)
    (h0 : DConc A r asm μ t c0) (hord : c.order = c0.order) (hst : ∀ s ∈ c0.stated, s ∈ c.stated)
    (hN0 : c0.N0 ≤ c.N0) (hhi : c.hi = a * c0.hi) (hlo : ∀ l, c.lo = some l → ∃ l0, c0.lo = some l0 ∧ l = b * l0)
    (hb : c.lo.isSome → 0 < b) (hdm : ∀ N ω, dmom c0.order t' N ω = F N * dmom c0.order t N ω)
    (hcs : ∀ N : ℝ, 1 ≤ N → chanSum A r c N = G N * chanSum A r c0 N)
    (hF : ∀ N : ℝ, 1 ≤ N → c.N0 ≤ N → 0 ≤ F N ∧ F N ≤ a * G N ∧ (c.lo.isSome → b * G N ≤ F N)) :
    DConc A r asm μ t' c := by
  intro hasm
  obtain ⟨hi, hlo0, hh⟩ := h0 fun s hs => hasm s (hst s hs)
  rw [hord]
  have hfun : ∀ N, dmom c0.order t' N = fun ω => F N * dmom c0.order t N ω := fun N => funext (hdm N)
  have hq : ∀ N, ∫ ω, dmom c0.order t' N ω ∂μ = F N * ∫ ω, dmom c0.order t N ω ∂μ := fun N => by
    rw [hfun, integral_const_mul]
  refine ⟨fun N hN => by rw [hfun]; exact (hi N hN).const_mul _, fun l hl => ?_, fun N hN hN' => ?_⟩
  · obtain ⟨l0, hl0, rfl⟩ := hlo l hl
    exact mul_pos (hb (by simp [hl])) (hlo0 l0 hl0)
  obtain ⟨hu, hl⟩ := hh N hN (hN0.trans hN')
  obtain ⟨hF0, hFa, hFb⟩ := hF N hN hN'
  have hE : 0 ≤ ∫ ω, dmom c0.order t N ω ∂μ := integral_nonneg fun ω => dmom_nonneg c0.order t N ω
  have hc0 := chanSum_nonneg (A := A) (r := r) c0 (by linarith : (0 : ℝ) ≤ N)
  rw [hq, hcs N hN, hhi]
  refine ⟨?_, fun l hl' => ?_⟩
  · calc F N * ∫ ω, dmom c0.order t N ω ∂μ ≤ F N * (c0.hi * chanSum A r c0 N) := mul_le_mul_of_nonneg_left hu hF0
      _ ≤ a * G N * (c0.hi * chanSum A r c0 N) := mul_le_mul_of_nonneg_right hFa (hE.trans hu)
      _ = _ := by ring
  · obtain ⟨l0, hl0, rfl⟩ := hlo l hl'
    calc b * l0 * (G N * chanSum A r c0 N) = (b * G N) * (l0 * chanSum A r c0 N) := by ring
      _ ≤ F N * ∫ ω, dmom c0.order t N ω ∂μ :=
        mul_le_mul (hFb (by simp [hl'])) (hl l0 hl0) (mul_nonneg (hlo0 l0 hl0).le hc0) hF0

/-- A certificate's lower constant, two-sided or not, is the constant map's. -/
theorem lo_of_ite {b : Bool} {x : Option ℝ} {l : ℝ} (h : (if b then x else none) = some l) : x = some l := by
  split_ifs at h
  exact h

omit [MeasurableSpace Ω] in
/-- The change channels of a one-input node whose change rule maps each channel by `g`. -/
theorem step_chans {n : StepNode Ω} {c0 : StepCert} {f : Exp} {ch : Option Exp × Option Exp × Option Exp × Option Exp}
    (g : Exp → Exp) (he : n.rule.rule [c0.val] = some (f, ch))
    (hd : ∀ (a b c e : Option Exp), ∃ de, (deltaChannels n.op.op [c0.1.exp] [a] [b] [c] [e] n.op.p n.op.ctx).run {} =
      .ok (((a.map g).toList, (b.map g).toList, (c.map g).toList, (e.map g).toList), de)) :
    ch = (c0.2.chans.1.map g, c0.2.chans.2.1.map g, c0.2.chans.2.2.1.map g, c0.2.chans.2.2.2.map g) := by
  obtain ⟨-, tS, tL, tP, tG, de, hdc, rfl⟩ := changeNode_some he
  obtain ⟨de', hd'⟩ := hd c0.2.chans.1 c0.2.chans.2.1 c0.2.chans.2.2.1 c0.2.chans.2.2.2
  simp only [List.map_cons, List.map_nil, StepCert.val] at hdc
  rw [hd'] at hdc
  simp only [Except.ok.injEq, Prod.mk.injEq] at hdc
  obtain ⟨⟨rfl, rfl, rfl, rfl⟩, -⟩ := hdc
  simp only [maxList_toList]

omit [MeasurableSpace Ω] in
/-- A step certificate's stated assumptions include the input's change's. -/
theorem stated_sub_step (n : StepNode Ω) (c0 : StepCert) :
    ∀ s ∈ c0.2.stated, s ∈ (n.stated ++ (c0.1.stated ++ c0.2.stated)).eraseDups := fun s hs => by
  simp [List.mem_eraseDups, hs]

/-- The change constants `passκΔ`: the input's change certificate holds of a change of the same moment and the
    same channels' scale. -/
theorem dconc_pass {d : UpdateDecl} {μ : Measure Ω} {n : StepNode Ω} {t t' : Tensor Ω} {c0 : StepCert}
    {ch : Option Exp × Option Exp × Option Exp × Option Exp} (hκΔ : n.κΔ = Pre.passκΔ) (hd0 : DConc A r asm μ t c0.2)
    (hord : c0.2.order = n.order) (hdm : ∀ N ω, dmom c0.2.order t' N ω = dmom c0.2.order t N ω) (g : Exp → Exp)
    (hg : ∀ e, val A r (g e) = val A r e)
    (hch : ch = (c0.2.chans.1.map g, c0.2.chans.2.1.map g, c0.2.chans.2.2.1.map g, c0.2.chans.2.2.2.map g)) :
    DConc A r asm μ t' ⟨ch, n.order, (n.κΔ d [c0]).1, if n.twoSided d [c0] then (n.κΔ d [c0]).2.1 else none,
      (n.κΔ d [c0]).2.2, (n.stated ++ (c0.1.stated ++ c0.2.stated)).eraseDups⟩ := by
  rw [hκΔ]
  refine dconc_mul (fun _ => 1) (fun _ => 1) 1 1 hd0 hord.symm (stated_sub_step n c0) le_rfl (one_mul _).symm
    (fun l hl => ⟨l, lo_of_ite hl, (one_mul l).symm⟩) (fun _ => one_pos) (fun N ω => by rw [hdm, one_mul])
    (fun N hN => ?_) fun _ _ _ => ⟨zero_le_one, by norm_num, fun _ => by norm_num⟩
  rw [chanSum_shift g 0 (fun e => by rw [hg, zero_add]) hord.symm hch (by linarith)]
  simp

/-- **Identity kinds at step t** (stream, stop_gradient, spatial_pool: forward rule `input 0`, change rule
    `change 0`), executed as the identity at init and at step t: the input's init and change certificates hold
    unchanged. -/
theorem identity_stepKindSound (k : String) (hk : k ∈ Pre.identityStepKinds) :
    StepKindSound k (Pre.identityStep (Ω := Ω)) := by
  rintro A r hr asm d n μ U ins od hkind ⟨j, t, rfl, hpre, hexT, hκΔ⟩ - - cs c hcs hm hc
  have hk' : n.op.op.kind ∈ Pre.identityStepKinds := hkind ▸ hk
  have hcomb : combine n.op.op.kind = some .unary ∨ combine n.op.op.kind = some .sum := by
    simp only [Pre.identityStepKinds, List.mem_cons, List.not_mem_nil, or_false] at hk'
    rcases hk' with h | h | h <;> simp [combine, h]
  obtain ⟨c0, f, ch, rfl, h0, hd0, hord, he, rfl⟩ := stepCertify_one hcomb hcs hm hc
  have hinit := step_init (identity_kindSound k (by
    simp only [Pre.identityStepKinds, List.mem_cons, List.not_mem_nil, or_false] at hk
    simp only [Pre.identityKinds, List.mem_cons, List.not_mem_nil, or_false]
    tauto) A r hr asm n.toNode μ _ od hkind hpre) h0 he
  obtain ⟨dd, v, hd, hv, -, hexec, -, hod⟩ := hpre
  cases hd
  subst hod
  refine ⟨by simpa using hinit, dconc_pass hκΔ hd0 hord (fun N ω => ?_) id (fun _ => rfl)
    ((step_chans id he fun a b c e => ⟨_, by simpa using identity_deltaChannels hk' _ a b c e⟩).trans (by simp))⟩
  simp [dmom, hexT, hexec]

/-- The sum over the first `m` entries reindexed by a bijection `σ : Fin m → Fin n` is the sum over the first `n`. -/
theorem sum_range_reindex {m n : ℕ} (σ : Fin m → Fin n) (hσ : Function.Bijective σ) (w : ℕ → ℝ) :
    ∑ i ∈ Finset.range m, (if h : i < m then w (σ ⟨i, h⟩) else 0) = ∑ j ∈ Finset.range n, w j := by
  rw [Finset.sum_range, Finset.sum_range]
  simp only [Fin.is_lt, dite_true, Fin.eta]
  exact (Equiv.ofBijective σ hσ).sum_comp (fun j : Fin n => w j)

/-- **`reshape` at step t**, executed as `Ops.reindex` by a bijection at init and at step t: the change is reindexed
    too, so its moments are kept and the input's change certificate holds unchanged at the rule's channels
    (`RESHAPE_FORWARD` of the change). -/
theorem reshape_stepKindSound : StepKindSound "reshape" (Pre.reshapeStep (Ω := Ω)) := by
  rintro A r hr asm d n μ U ins od hkind ⟨j, t, rfl, hpre, hexT, hκΔ⟩ - - cs c hcs hm hc
  obtain ⟨c0, f, ch, rfl, h0, hd0, hord, he, rfl⟩ := stepCertify_one (Or.inl (by simp [combine, hkind])) hcs hm hc
  have hinit := step_init (reshape_kindSound A r hr asm n.toNode μ _ od hkind hpre) h0 he
  obtain ⟨dd, v, hd, hv, -, σ, hσ, hexec, -⟩ := hpre
  cases hd
  have hbij : ∀ N, od N = t.dim N := fun N => by simpa using Fintype.card_congr (Equiv.ofBijective _ (hσ N))
  refine ⟨by simpa using hinit, dconc_pass hκΔ hd0 hord (fun N ω => ?_) (one.add ·) (fun _ => by simp)
    (step_chans _ he fun a b c e => ⟨_, reshape_deltaChannels hkind _ a b c e⟩)⟩
  simp only [dmom, hexT, hexec, List.map_cons, List.map_nil, List.headD_cons, Ops.reindex]
  have := sum_range_reindex (σ N) (hσ N) fun j => |t.vt N ω j - t.v0 N ω j| ^ c0.2.order
  simp only [hbij N] at this ⊢
  rw [← this]
  refine congrArg (· / _) (Finset.sum_congr rfl fun i hi => ?_)
  have hi' : i < t.dim N := Finset.mem_range.mp hi
  simp only [hi', dite_true]

/-- `|y|^k` as the rpow `(y²)^(k/2)`. -/
theorem abs_pow_eq_sq_rpow (y : ℝ) (k : ℕ) : |y| ^ k = (y ^ 2) ^ ((k : ℝ) / 2) := by
  rw [← sq_abs, ← Real.rpow_natCast |y| 2, ← Real.rpow_mul (abs_nonneg _), ← Real.rpow_natCast]
  congr 1
  push_cast
  ring

/-- `(c N^(2v))^(k/2) = c^(k/2) N^(k v)`. -/
theorem rpow_half_split {c N v : ℝ} (k : ℕ) (hc : 0 ≤ c) (hN : 0 < N) :
    (c * N ^ (2 * v)) ^ ((k : ℝ) / 2) = c ^ ((k : ℝ) / 2) * N ^ ((k : ℝ) * v) := by
  rw [Real.mul_rpow hc (Real.rpow_nonneg hN.le _), ← Real.rpow_mul hN.le]
  congr 2
  ring

/-- **`scale` at step t**, executed as `Ops.scaleBy` by a deterministic `kf N` at init and at step t
    (`Pre.scale`: `kf²` within `[cLo, cHi] N^(2 val k)` beyond `N0`): the change is scaled too, so its k-th moment is
    `|kf|^k` times the input's; each channel is shifted by the factor (`GAIN_FORWARD` of the change), with upper
    constant `cHi^(k/2) hi`, lower `cLo^(k/2) lo`, threshold `max N0' N0`. -/
theorem scale_stepKindSound (kf : ℝ → ℝ) (cHi cLo N0 : ℝ) :
    StepKindSound "scale" (Pre.scaleStep kf cHi cLo N0 (Ω := Ω)) := by
  rintro A r hr asm d n μ U ins od hkind ⟨j, t, rfl, hpre, hexT, hκΔ⟩ - - cs c hcs hm hc
  obtain ⟨c0, f, ch, rfl, h0, hd0, hord, he, rfl⟩ := stepCertify_one (Or.inl (by simp [combine, hkind])) hcs hm hc
  have hinit := step_init (scale_kindSound kf cHi cLo N0 A r hr asm n.toNode μ _ od hkind hpre) h0 he
  obtain ⟨dd, v, kx, hd, hv, -, hf, hexec, -, hod, hcLo, hk⟩ := hpre
  cases hd
  subst hod
  have hch := step_chans _ he fun a b c e => ⟨_, scale_deltaChannels hkind hf _ a b c e⟩
  refine ⟨by simpa using hinit, ?_⟩
  rw [hκΔ]
  set o := c0.2.order
  refine dconc_mul (fun N => |kf N| ^ o) (fun N => N ^ ((o : ℝ) * val A r kx)) (cHi ^ ((o : ℝ) / 2))
    (cLo ^ ((o : ℝ) / 2)) hd0 hord.symm (stated_sub_step n c0) (le_max_left _ _) rfl
    (fun l hl => ?_) (fun _ => Real.rpow_pos_of_pos hcLo _) (fun N ω => ?_)
    (fun N hN => chanSum_shift _ _ (fun e => by simp) hord.symm hch (by linarith)) fun N hN hN' => ?_
  · obtain ⟨l0, hl0, rfl⟩ := Option.map_eq_some_iff.mp (lo_of_ite hl)
    exact ⟨l0, hl0, rfl⟩
  · simp only [dmom, hexT, hexec, List.map_cons, List.map_nil, List.headD_cons, Ops.scaleBy, ← sub_mul, abs_mul,
      mul_pow, ← Finset.sum_mul]
    ring
  · have hN0 : N0 ≤ N := (le_max_right _ _).trans hN'
    have hNp : 0 < N := by linarith
    obtain ⟨hku, hkl⟩ := hk N hN hN0
    have hp := Real.rpow_pos_of_pos hNp (2 * val A r kx)
    have hcHi : 0 ≤ cHi := by
      by_contra hneg
      nlinarith [sq_nonneg (kf N)]
    refine ⟨pow_nonneg (abs_nonneg _) _, ?_, fun _ => ?_⟩
    · rw [abs_pow_eq_sq_rpow, ← rpow_half_split o hcHi hNp]
      exact Real.rpow_le_rpow (sq_nonneg _) hku (by positivity)
    · rw [abs_pow_eq_sq_rpow, ← rpow_half_split o hcLo.le hNp]
      exact Real.rpow_le_rpow (mul_nonneg hcLo.le hp.le) hkl (by positivity)

/-! ### Non-vacuity -/

/-- The witness input: one entry, `0` at init and `1` at step t. -/
abbrev unitStep : Tensor Ω := ⟨fun _ => 1, fun _ _ _ => 0, fun _ _ _ => 1⟩

/-- Its certificate: init exponent `1` (upper `1`), a changed shared channel of exponent `1`, order 2, exact. -/
def unitStepCert : StepCert := (⟨one, 1, none, 1, []⟩, ⟨(some one, none, none, none), 2, 1, some 1, 1, []⟩)

theorem unitStep_conc (A : Finset String) (r : String → ℝ) (asm : String → Prop) (μ : Measure Ω)
    [IsProbabilityMeasure μ] : StepConc A r asm μ unitStep (.ok unitStepCert) := by
  refine ⟨fun _ => ⟨fun _ _ => by simp [ms], ⟨fun _ h => by simp [unitStepCert] at h,
    fun N _ _ => ⟨by simp [ems, ms, unitStepCert], fun _ h => by simp [unitStepCert] at h⟩⟩⟩,
    fun _ => ⟨fun N _ => ?_, fun l h => ?_, fun N _ _ => ?_⟩⟩
  · rw [show dmom unitStepCert.2.order unitStep N = fun _ : Ω => (1 : ℝ) from funext fun _ => by simp [dmom]]
    exact integrable_const _
  · simp only [unitStepCert, Option.some.injEq] at h
    simp [← h]
  · simp [dmom, unitStepCert, chanSum]

/-- `identityStep` holds, with a changed input meeting the node's order (no moment missing) and a certificate. -/
theorem identity_step_witness (A : Finset String) (r : String → ℝ) (asm : String → Prop) (μ : Measure Ω)
    [IsProbabilityMeasure μ] (d : UpdateDecl) (U : Update Ω) :
    ∃ (n : StepNode Ω) (t : Tensor Ω) (c0 : StepCert), n.op.op.kind = "stream" ∧
      Pre.identityStep A r d n μ U [(0, t)] t.dim ∧ c0.2.changed ∧ StepConc A r asm μ t (.ok c0) ∧
      n.missing d [c0] = none ∧ (n.certify d [c0]).isSome := by
  refine ⟨{ op := ⟨{ kind := "stream" }, [0], none, {}⟩, exec := fun _ _ xs => xs.headD fun _ => 0
            κ := Pre.passκ, execT := fun _ _ _ xs => xs.headD fun _ => 0, κΔ := Pre.passκΔ }, unitStep, unitStepCert, rfl,
    ⟨0, unitStep, rfl, ⟨_, _, rfl, rfl, rfl, rfl, rfl, rfl⟩, rfl, rfl⟩, rfl, unitStep_conc A r asm μ, ?_, ?_⟩
  · simp [StepNode.missing, StepNode.live, unitStepCert, DCert.changed, combine, needs]
  · simp only [StepNode.certify, Option.isSome_map]
    exact (by decide : ((changeNode { kind := "stream" } [0] none {}).rule [unitStepCert.val]).isSome)

/-- `reshapeStep` holds (the identity bijection of one entry), with a changed input and a certificate. -/
theorem reshape_step_witness (A : Finset String) (r : String → ℝ) (asm : String → Prop) (μ : Measure Ω)
    [IsProbabilityMeasure μ] (d : UpdateDecl) (U : Update Ω) :
    ∃ (n : StepNode Ω) (t : Tensor Ω) (c0 : StepCert), n.op.op.kind = "reshape" ∧
      Pre.reshapeStep A r d n μ U [(0, t)] t.dim ∧ c0.2.changed ∧ StepConc A r asm μ t (.ok c0) ∧
      n.missing d [c0] = none ∧ (n.certify d [c0]).isSome := by
  let ex : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun _ _ xs i => if h : i < 1 then
    Ops.reindex (fun _ : Fin 1 => (0 : Fin 1)) (fun t : Fin 1 => (xs.headD fun _ => 0) t) ⟨i, h⟩ else 0
  refine ⟨{ op := ⟨{ kind := "reshape" }, [0], none, {}⟩, exec := ex, κ := Pre.passκ, execT := fun _ => ex
            κΔ := Pre.passκΔ }, unitStep, unitStepCert, rfl, ⟨0, unitStep, rfl, ⟨_, _, rfl, rfl, rfl, fun _ _ => 0,
    fun _ => ⟨fun a b _ => Subsingleton.elim a b, fun _ => ⟨0, Subsingleton.elim _ _⟩⟩, rfl, rfl⟩, rfl, rfl⟩, rfl,
    unitStep_conc A r asm μ, ?_, ?_⟩
  · simp [StepNode.missing, StepNode.live, unitStepCert, DCert.changed, combine, needs]
  · simp only [StepNode.certify, Option.isSome_map]
    exact (by decide : ((changeNode { kind := "reshape" } [0] none {}).rule [unitStepCert.val]).isSome)

/-- `scaleStep` holds on the growing ray with the multiplier `N^(-1/2)` (exponent `width (-1/2)`), with a changed
    input and a certificate. -/
theorem scale_step_witness (asm : String → Prop) (μ : Measure Ω) [IsProbabilityMeasure μ] (d : UpdateDecl)
    (U : Update Ω) :
    ∃ (n : StepNode Ω) (t : Tensor Ω) (c0 : StepCert), n.op.op.kind = "scale" ∧
      Pre.scaleStep (fun N => N ^ (-1 / 2 : ℝ)) 1 1 1 wA wr d n μ U [(0, t)] t.dim ∧ c0.2.changed ∧
      StepConc wA wr asm μ t (.ok c0) ∧ n.missing d [c0] = none ∧ (n.certify d [c0]).isSome := by
  let ex : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun N _ xs i => Ops.scaleBy ((xs.headD fun _ => 0) i) (N ^ (-1 / 2 : ℝ))
  refine ⟨{ op := ⟨{ kind := "scale" }, [0], none, { factor := some (Mlp2.width (-1 / 2)) }⟩, exec := ex
            κ := Pre.scaleκ 1 1 1, execT := fun _ => ex, κΔ := Pre.scaleκΔ 1 1 1 }, unitStep, unitStepCert, rfl,
    ⟨0, unitStep, rfl, ⟨_, _, Mlp2.width (-1 / 2), rfl, rfl, rfl, rfl, rfl, rfl, rfl, one_pos, fun N hN _ => ?_⟩,
      rfl, rfl⟩, rfl, unitStep_conc wA wr asm μ, ?_, ?_⟩
  · have hv : (2 : ℝ) * val wA wr (Mlp2.width (-1 / 2)) = -1 := by
      rw [val_width]; push_cast; norm_num
    rw [hv, ← Real.rpow_natCast, ← Real.rpow_mul (by linarith)]
    norm_num
  · simp [StepNode.missing, StepNode.live, unitStepCert, DCert.changed, combine, needs]
  · simp only [StepNode.certify, Option.isSome_map]
    exact (by decide : ((changeNode { kind := "scale" } [0] none { factor := some (Mlp2.width (-1 / 2)) }).rule
      [unitStepCert.val]).isSome)

end TensorEngine.AbsInt
