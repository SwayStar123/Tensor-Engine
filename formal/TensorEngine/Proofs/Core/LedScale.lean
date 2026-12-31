/- Divisor replay at a lookup-led sum. Interpret the forward rows at an independent assignment of
   tensor exponents, not at LP forward coordinates. Only the local row laws on the dependency cone
   are needed; in particular this does not assume attainment of a downstream average. -/
import TensorEngine.Proofs.Core.Divisor

namespace TensorEngine.Core.Cert

open TensorEngine.Solver

variable {c : Cert} {rs : List Replay} {ex : List (String × Exact)} {T : String → ℚ} {root : String}

/-- The true input exponents for evaluating a recipe row: tensor scales for F, x* otherwise. -/
def rowPoint (c : Cert) (T : String → ℚ) (i : ℕ) : ℚ :=
  match c.vars[i]? with
  | some ("F", t) => T t
  | _ => c.lp.at i

/-- Transitive dependencies of the forward terms themselves, including both arms of a minimum. -/
inductive Feeds (c : Cert) (rs : List Replay) (root : String) : String → Prop where
  | here : Feeds c rs root root
  | input {j g b ts p e t} (used : Feeds c rs root g.out) (op : c.ops[j]? = some g)
      (terms : forwardTerms c rs j g b = .ok ts) (term : p ∈ ts) (entry : e ∈ p.1.form ++ p.2.form)
      (var : c.vars[e.1]? = some ("F", t)) : Feeds c rs root t

/-- The semantics of the local rules at T. Forward terms give an upper bound; with the attainment
    checks on (`decided = false`) each is a lower bound too. Otherwise the separate exact forms
    or the local lower law for an average supply the lower bound. No mention of
    replayed scales, LP feasibility or sign of known inputs. -/
structure RowLaws (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (root : String)
    (T : String → ℚ) : Prop where
  upper : ∀ {j g b ts}, Feeds c rs root g.out → c.ops[j]? = some g →
    forwardTerms c rs j g b = .ok ts → ∃ p ∈ ts, T g.out ≤ valueAt (rowPoint c T) p
  lower : ∀ {j g ts}, Feeds c rs root g.out → c.ops[j]? = some g →
    forwardTerms c rs j g false = .ok ts → ∀ p ∈ ts, valueAt (rowPoint c T) p ≤ T g.out
  exact : ∀ {t fs ps q}, Feeds c rs root t → ex.lookup t = some (.ok (some (fs, ps))) →
    formsValue c fs = some q → q ≤ T t
  average : ∀ {j g v}, Feeds c rs root g.out → c.ops[j]? = some g → c.divisorAverage j = some true →
    (c.cut g.out).split = false → (g.node c).zero = false → g.overlap.valueInput g.ins = some v → T v ≤ T g.out

private theorem read_eq {x : ℕ → ℚ} {i : ℕ}
    (other : ∀ i, (∀ t, c.vars[i]? ≠ some ("F", t)) → x i = c.lp.at i)
    (known : ∀ t, c.vars[i]? = some ("F", t) → T t = x i) : rowPoint c T i = x i := by
  unfold rowPoint
  split
  · exact known _ ‹_›
  · exact (other i ‹_›).symm

/-- Replacing an unknown input by its upper bound only increases a term: both arms are monotone
    in precisely those inputs. Known inputs may appear with either sign. -/
private theorem term_le {x : ℕ → ℚ} {kn : ℕ → Bool} {p : Row × Row}
    (other : ∀ i, (∀ t, c.vars[i]? ≠ some ("F", t)) → x i = c.lp.at i)
    (known : ∀ e ∈ p.1.form ++ p.2.form, ∀ t, c.vars[e.1]? = some ("F", t) → kn e.1 = true → T t = x e.1)
    (unknown : ∀ e ∈ p.1.form ++ p.2.form, ∀ t, c.vars[e.1]? = some ("F", t) → kn e.1 = false →
      0 ≤ e.2 ∧ T t ≤ x e.1) :
    valueAt (rowPoint c T) p ≤ valueAt x p := by
  have arm : ∀ r : Row, (∀ e ∈ r.form, e ∈ p.1.form ++ p.2.form) →
      residual r (rowPoint c T) ≤ residual r x := by
    intro r hr
    refine sub_le_sub ?_ le_rfl
    unfold Solver.eval
    apply List.sum_le_sum
    intro e he
    cases hk : kn e.1 with
    | true => rw [read_eq other (fun t hv => known e (hr e he) t hv hk)]
    | false =>
      unfold rowPoint
      split
      · next t hv =>
        obtain ⟨hs, hu⟩ := unknown e (hr e he) t hv hk
        exact mul_le_mul_of_nonneg_left hu hs
      · rw [other _ ‹_›]
  exact min_le_min (arm _ fun _ he => List.mem_append_left _ he) (arm _ fun _ he => List.mem_append_right _ he)

/-- The checker gets the actual row scale, even through negative reads of attained divisors and
    positive reads of upper-only alternatives. Simultaneously, every upper-only read is safe. -/
theorem ScaleAt.realizes (laws : RowLaws c rs ex root T) {t : String} {q : ℚ}
    (h : ScaleAt c rs ex t q) (used : Feeds c rs root t) : T t = q := by
  refine ScaleAt.rec
    (motive_1 := fun t q _ => Feeds c rs root t → T t = q)
    (motive_2 := fun t u _ => Feeds c rs root t → T t ≤ u)
    ?_ ?_ ?_ h used
  · intro j g b ts x kn q hg ht _ sign _ other peak bounds hex ih iu hu
    apply le_antisymm
    · obtain ⟨p, hp, hle⟩ := laws.upper hu hg ht
      exact hle.trans ((term_le (kn := kn) other
        (fun e he t hv hk => ih p hp e he t hv hk (.input hu hg ht hp he hv))
        (fun e he t hv hk => ⟨sign p hp e he t hv hk, iu p hp e he t hv hk (.input hu hg ht hp he hv)⟩)).trans
        (bounds p hp))
    · cases b with
      | true =>
        rcases hex rfl with ⟨fs, ps, he, hf⟩ | ⟨ha, hs, hz, v, hv, p, hp, e, he, hvar, hk, hq⟩
        · exact laws.exact hu he hf
        · have hvq := ih p hp e he v hvar hk (.input hu hg ht hp he hvar)
          rw [← hq, ← hvq]
          exact laws.average hu hg ha hs hz hv
      | false =>
        obtain ⟨p, hp, hall, hv⟩ := peak
        have he : valueAt (rowPoint c T) p = valueAt x p := valueAt_congr fun e he =>
          read_eq other fun t hvar => ih p hp e he t hvar (hall e he) (.input hu hg ht hp he hvar)
        rw [← hv, ← he]
        exact laws.lower hu hg ht p hp
  · intro t q _ ih hu
    exact (ih hu).le
  · intro j g ts x kn u hg ht _ sign _ other _ bounds ih iu hu
    obtain ⟨p, hp, hle⟩ := laws.upper hu hg ht
    exact hle.trans ((term_le (kn := kn) other
      (fun e he t hv hk => ih p hp e he t hv hk (.input hu hg ht hp he hv))
      (fun e he t hv hk => ⟨sign p hp e he t hv hk, iu p hp e he t hv hk (.input hu hg ht hp he hv)⟩)).trans
      (bounds p hp))

/-- Decompose the power that satisfied the gate. The selected table coordinate and,
    for a free multiplier, its coordinate are both in the set that must settle. -/
theorem lookupScale_reads {c : Cert} {j : ℕ} {x o : String} {los : List String} {s : ℚ}
    (hl : c.leads.getD j none = some (x, los)) (ho : o ∈ los)
    (hs : (c.ops.find? (·.out == o)).bind c.lookupScale = some s) :
    ∃ g name i q, c.ops.find? (·.out == o) = some g ∧ g.param = some name ∧
      varOf c "sigma" name = some i ∧ i ∈ c.ledVars j ∧ c.lookupFactor g = some q ∧
      s = c.lp.at i + q ∧ (g.factor = some none →
        ∃ k ∈ c.ledVars j, varOf c "alpha" o = some k ∧ q = c.lp.at k) := by
  simp only [Cert.lookupScale, scaleFrom, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at hs
  obtain ⟨g, hg, name, hn, i, hi, q, hq, rfl⟩ := hs
  refine ⟨g, name, i, q, hg, hn, hi, ?_, hq, rfl, fun hf => ?_⟩
  · simp only [Cert.ledVars, hl, Option.map_some, Option.getD_some]
    exact List.mem_flatMap.mpr ⟨o, ho, List.mem_append_left _ (by simp [hg, hn, hi])⟩
  · have he : g.out = o := by simpa using List.find?_some hg
    simp only [factorFrom, hf, he] at hq
    obtain ⟨k, hk, rfl⟩ := Option.map_eq_some_iff.mp hq
    refine ⟨k, ?_, hk, rfl⟩
    simp only [Cert.ledVars, hl, Option.map_some, Option.getD_some]
    exact List.mem_flatMap.mpr ⟨o, ho, List.mem_append_right _ (Option.mem_toList.mpr hk)⟩

/-- The lead test uses an upper bound on the sum, in fact its exact exponent under the row laws. -/
theorem led_scale {j : ℕ} {los : List String} (laws : RowLaws c rs ex root T)
    (gate : ledFault c rs (scales c rs ex) = none) (hl : c.leads.getD j none = some (root, los))
    (ha : c.divisorAverage j = some true) :
    (scales c rs ex).lookup root = some (.ok (T root)) ∧
      ∃ o ∈ los, ∃ s, (c.ops.find? (·.out == o)).bind c.lookupScale = some s ∧ T root ≤ s := by
  obtain ⟨_, q, hq, _, ho⟩ := ledFault_sound gate hl ha
  rw [(scales_sound hq).realizes laws .here]
  exact ⟨hq, ho⟩

end TensorEngine.Core.Cert
