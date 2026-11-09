/- Soundness of `splitForward` (`Rules/SplitForward.lean`, `solve._forward`): the op's forward hypotheses per reading of the
   split (`SplitHyp`) give the split's terms' max as an upper bound of the output. -/
import TensorEngine.Proofs.RuleCheck.Bridge
import TensorEngine.Proofs.RuleCheck.BridgeHyp
import TensorEngine.Proofs.RuleCheck.Graph
import TensorEngine.Rules.SplitForward

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- With no split, `splitForward` is `forward`. -/
theorem splitForward_nil (op : OpInfo) (xs : List Exp) (p : Option ParamScales) (ctx : Ctx) :
    splitForward {} op xs p ctx = forward op xs p ctx := by
  simp [splitForward, readings, Reading.inputs]

/-- `qIn` with a reading's substituted inputs at the quantities `qs` (one per substitution, in order). -/
def substQ (subst : List (Nat × Exp)) (qs : List (ℝ → ℝ)) (qIn : List (ℝ → ℝ)) : List (ℝ → ℝ) :=
  (subst.zip qs).foldl (fun ys iq => ys.set iq.1.1 iq.2) qIn

/-- What `splitForward` needs: with no split, the op's forward hypotheses (`FwdHyp`); with one, per reading the real
    quantities its substituted inputs stand for (each bounded by solve's scale for it: an own component's, a write's
    identical part's), the op's forward hypotheses at those inputs in the reading's context, and the output at most a
    constant times the readings' outputs' sum: the split's decomposition (claims.LINEAR_INIT_COHERENT for an own
    component, claims.SUM_OF_MEAN_PLUS_NOISE for writes; `SplitClaims.lean`). -/
def SplitHyp (A : Finset String) (r : String → ℝ) (sp : Split) (op : OpInfo) (p : Option ParamScales) (ctx : Ctx)
    (qIn : List (ℝ → ℝ)) (qy : ℝ → ℝ) : Prop :=
  match sp.own, sp.means with
  | none, none => FwdHyp A r op p ctx qIn qy
  | _, _ => ∃ (qs : List (List (ℝ → ℝ) × (ℝ → ℝ))) (K : ℝ),
      List.Forall₂ (fun (rd : Reading) (q : List (ℝ → ℝ) × (ℝ → ℝ)) =>
        List.Forall₂ (fun qi (im : Nat × Exp) => Upper A r qi im.2) q.1 rd.subst ∧
          FwdHyp A r op p rd.ctx (substQ rd.subst q.1 qIn) q.2 ∧ Nonneg q.2) (readings sp op ctx) qs ∧
      ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (qs.map fun q => q.2 N).sum

/-- Every reading keeps the checks of the preceding readings. -/
theorem kr_forward (op : OpInfo) (xs : List Exp) (p : Option ParamScales) (ctx : Ctx) :
    KR (forward op xs p ctx) := by
  have hp : KR (forwardPrim op xs p ctx) := by
    unfold forwardPrim
    split
    · exact kr_eval _ _
    · exact kr_throw _
  unfold forward
  refine kr_bind hp fun _ => ?_
  split
  · refine kr_bind ?_ fun _ => kr_pure _
    intro s ts s' h
    obtain ⟨ts0, s0, h0, -, hs⟩ := withEmits_run h
    rw [hs]
    exact kr_delta _ _ _ _ _ s ts0 s0 h0
  · exact kr_pure _

/-- Forward soundness from any effects state, at any exponent above the returned terms. -/
theorem fwdHyp_sound_from (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {p : Option ParamScales} {ctx : Ctx}
    {qIn : List (ℝ → ℝ)} {qy : ℝ → ℝ} (hyp : FwdHyp A r op p ctx qIn qy) {xs : List Exp}
    (hxs : List.Forall₂ (fun q e => Upper A r q e) qIn xs) {s : Effects} {ts : List Exp} {eff : Effects}
    (h : (forward op xs p ctx).run s = .ok (ts, eff))
    (hreq : ∀ b ∈ eff.requires, b.1.le b.2 = true) {e : Exp}
    (hle : ∀ t ∈ ts, ∀ x, get t x ≤ get e x) : Upper A r qy e := by
  cases hyp with
  | prim hp hng =>
    rw [forward_of_noGrown hng] at h
    exact (fwdHypPrim_sound_from hr hp hxs h hreq).1 e hle
  | @grown σ g ctx qIn qy qb qg hnc hb hd h0 K hid =>
    simp only [forward] at h
    obtain ⟨ts1, s1, h1, h1'⟩ := run_bind_ok' _ _ _ _ _ h
    obtain ⟨ts2, s2, h2, h3⟩ := run_bind_ok' _ _ _ _ _ h1'
    obtain ⟨hts, hs⟩ := Prod.mk.inj (ok_pure_inj h3)
    subst hts
    subst hs
    obtain ⟨ts3, s3, h3, -, hs3⟩ := withEmits_run h2
    have hpre := kr_delta op xs (xs.map fun _ => none) (some ⟨some σ, some g, none⟩)
      { ctx with channel := "shared" } s1 ts3 s3 h3
    have hreq1 : ∀ b ∈ s1.requires, b.1.le b.2 = true :=
      fun b hb' => hreq b (by rw [hs3]; exact hpre.subset hb')
    have u1 := (fwdHypPrim_sound_from hr hb hxs h1 hreq1).1 e
      (fun t ht => hle t (List.mem_append_left _ ht))
    have u2 := upper_of_upperSum_le hr (hd xs hxs s1 ts2 s2 h2)
      (fun t ht => hle t (List.mem_append_right _ ht))
    exact upper_of_le_add u1 u2 h0.1 h0.2 K hid

private theorem forall₂_set {α β : Type} {R : α → β → Prop} {as : List α} {bs : List β}
    (h : List.Forall₂ R as bs) (i : Nat) {a : α} {b : β} (hab : R a b) :
    List.Forall₂ R (as.set i a) (bs.set i b) := by
  induction h generalizing i with
  | nil => simp
  | cons hx ht ih =>
    cases i with
    | zero => exact .cons hab ht
    | succ i => exact .cons hx (ih i)

/-- Substitution preserves the input bounds, including repeated or out-of-range indices. -/
theorem substQ_upper {subst : List (Nat × Exp)} {qs qIn : List (ℝ → ℝ)} {xs : List Exp}
    (hq : List.Forall₂ (fun qi (im : Nat × Exp) => Upper A r qi im.2) qs subst)
    (hxs : List.Forall₂ (fun q e => Upper A r q e) qIn xs) :
    List.Forall₂ (fun q e => Upper A r q e) (substQ subst qs qIn)
      (subst.foldl (fun ys im => ys.set im.1 im.2) xs) := by
  induction hq generalizing qIn xs with
  | nil => exact hxs
  | @cons q im qs subst hq hrest ih =>
    exact ih (forall₂_set hxs im.1 hq)

private theorem readings_upper (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {p : Option ParamScales}
    {qIn : List (ℝ → ℝ)} {xs : List Exp} (hxs : List.Forall₂ (fun q e => Upper A r q e) qIn xs)
    {rds : List Reading} {qs : List (List (ℝ → ℝ) × (ℝ → ℝ))}
    (hyp : List.Forall₂ (fun rd q =>
      List.Forall₂ (fun qi (im : Nat × Exp) => Upper A r qi im.2) q.1 rd.subst ∧
      FwdHyp A r op p rd.ctx (substQ rd.subst q.1 qIn) q.2 ∧ Nonneg q.2) rds qs)
    {s : Effects} {tss : List (List Exp)} {eff : Effects}
    (h : (rds.mapM fun rd => forward op (rd.inputs xs) p rd.ctx).run s = .ok (tss, eff))
    (hreq : ∀ b ∈ eff.requires, b.1.le b.2 = true) {e : Exp}
    (hle : ∀ t ∈ tss.flatten, ∀ x, get t x ≤ get e x) :
    Upper A r (fun N => (qs.map fun q => q.2 N).sum) e ∧
      Nonneg (fun N => (qs.map fun q => q.2 N).sum) := by
  induction hyp generalizing s tss eff with
  | nil => exact ⟨⟨0, fun _ _ => by simp⟩, fun _ _ => by simp⟩
  | @cons rd q rds qs hq hrest ih =>
    rw [List.mapM_cons] at h
    obtain ⟨ts1, s1, h1, h1'⟩ := run_bind_ok' _ _ _ _ _ h
    obtain ⟨ts2, s2, h2, h3⟩ := run_bind_ok' _ _ _ _ _ h1'
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (ok_pure_inj h3)
    have hpre := kr_mapM (fun rd => forward op (rd.inputs xs) p rd.ctx)
      (fun rd => kr_forward _ _ _ _) rds s1 ts2 s2 h2
    have u1 := fwdHyp_sound_from hr hq.2.1 (substQ_upper hq.1 hxs) h1
      (fun b hb => hreq b (hpre.subset hb))
      (fun t ht => hle t (by simp only [List.flatten_cons]; exact List.mem_append_left _ ht))
    obtain ⟨u2, n2⟩ := ih h2 hreq
      (fun t ht => hle t (by simp only [List.flatten_cons]; exact List.mem_append_right _ ht))
    refine ⟨?_, fun N hN => by simpa using add_nonneg (hq.2.2 N hN) (n2 N hN)⟩
    simpa using upper_of_le_add u1 u2 hq.2.2 n2 1 (q := fun N => q.2 N + (qs.map fun q => q.2 N).sum)
      (fun _ _ => by simp)

/-- `splitForward` on sound inputs: when its checks hold, its terms' max bounds the output (`SplitHyp`). -/
theorem splitForward_sound (hr : ∀ a, 0 ≤ r a) {sp : Split} {op : OpInfo} {p : Option ParamScales} {ctx : Ctx}
    {qIn : List (ℝ → ℝ)} {qy : ℝ → ℝ} (hyp : SplitHyp A r sp op p ctx qIn qy) {xs : List Exp}
    (hxs : List.Forall₂ (fun q e => Upper A r q e) qIn xs) {ts : List Exp} {eff : Effects}
    (h : (splitForward sp op xs p ctx).run {} = .ok (ts, eff)) (hreq : ∀ b ∈ eff.requires, b.1.le b.2 = true)
    {m : Exp} (hm : maxList ts = some m) : Upper A r qy m := by
  have plain : sp.own = none → sp.means = none → Upper A r qy m := by
    intro ho hm'
    have hsp : sp = {} := by cases sp; simp_all
    subst sp
    rw [splitForward_nil] at h
    exact fwdHyp_sound_from hr hyp hxs h hreq (le_maxList hm)
  simp only [splitForward] at h
  by_cases ho : sp.own = none
  · by_cases hm' : sp.means = none
    · exact plain ho hm'
    · simp only [SplitHyp, ho] at hyp
      cases hmeans : sp.means with
      | none => exact (hm' hmeans).elim
      | some ms =>
        rw [hmeans] at hyp
        obtain ⟨qs, K, hqs, hbound⟩ := hyp
        obtain ⟨tss, s, hrun, hpure⟩ := run_bind_ok' _ _ _ _ _ h
        obtain ⟨rfl, rfl⟩ := Prod.mk.inj (ok_pure_inj hpure)
        obtain ⟨hu, hn⟩ := readings_upper hr hxs hqs hrun hreq (le_maxList hm)
        exact upper_of_single hu K hbound hn
  · cases hown : sp.own with
    | none => exact (ho hown).elim
    | some os =>
      simp only [SplitHyp, hown] at hyp
      obtain ⟨qs, K, hqs, hbound⟩ := hyp
      obtain ⟨tss, s, hrun, hpure⟩ := run_bind_ok' _ _ _ _ _ h
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (ok_pure_inj hpure)
      obtain ⟨hu, hn⟩ := readings_upper hr hxs hqs hrun hreq (le_maxList hm)
      exact upper_of_single hu K hbound hn

end TensorEngine.Rules
