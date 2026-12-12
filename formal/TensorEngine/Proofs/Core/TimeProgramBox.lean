/- The extremal products on a box occur at endpoints, independently in each coordinate. -/
import TensorEngine.Core.TimeProgram
import TensorEngine.Proofs.Core.Replay
import TensorEngine.Proofs.Core.SignLog

namespace TensorEngine.Core.Time.Program

open TensorEngine.Rules Exp

noncomputable def scale (A : Finset String) (x : String → ℝ) (e : Exp) :=
  ∏ a ∈ A, (x a) ^ (e.get a : ℝ)

/-- Positive scales satisfying all of the named ranges. -/
def InBox (d : Demand) (x : String → ℝ) : Prop :=
  (∀ a, 0 < x a) ∧ ∀ a lo hi, d.ranges.lookup a = some (lo, hi) →
    0 < lo ∧ (lo : ℝ) ≤ x a ∧ x a ≤ (hi : ℝ)

private abbrev Factors := List (ℚ × ℚ)
private noncomputable def prod (ts : Factors) :=
  (ts.map fun t => (t.1 : ℝ) ^ (t.2 : ℝ)).prod

private noncomputable def atPoint (x : String → ℝ) (e : Exp) :=
  (e.map fun t => x t.1 ^ (t.2 : ℝ)).prod

private theorem scale_sub {x : String → ℝ} (hx : ∀ a, 0 < x a) (a b : Exp) (A : Finset String)
    (hA : ∀ k ∈ (a - b).axes, k ∈ A) :
    atPoint x (a - b) = scale A x a / scale A x b := by
  let e := a - b
  have canon : Canon e := canon_build _ _
  have hn : e.axes.Nodup := List.pairwise_map.mpr (canon.1.imp fun h => ne_of_lt h)
  have he (t : String × ℚ) (ht : t ∈ e) : e.get t.1 = t.2 := by
    have := hn
    clear canon hA
    generalize e = es at this ht ⊢
    induction es with
    | nil => contradiction
    | cons u us ih =>
      rw [axes, List.map_cons, List.nodup_cons] at this
      rw [get_cons]
      rcases List.mem_cons.mp ht with rfl | ht
      · simp
      · have ne : u.1 ≠ t.1 := fun h => this.1 (h.symm ▸ List.mem_map_of_mem ht)
        rw [ite_eq_right ne]
        exact ih this.2 ht
  calc
    _ = ∏ k ∈ e.axes.toFinset, x k ^ (e.get k : ℝ) := by
      rw [List.prod_toFinset _ hn, axes, List.map_map]
      exact congrArg List.prod (List.map_congr_left fun t ht => by simp [he _ ht])
    _ = scale A x e := by
      refine Finset.prod_subset (fun k hk => hA k (List.mem_toFinset.mp hk)) ?_
      exact fun k _ hk => by simp [get_eq_zero_of_not_mem e k (by simpa using hk)]
    _ = _ := by
      unfold scale
      rw [← Finset.prod_div_distrib]
      exact Finset.prod_congr rfl fun k _ => by
        change x k ^ ((Exp.sub a b).get k : ℝ) = _
        rw [get_sub, Rat.cast_sub, Real.rpow_sub (hx k)]

private def expand (ranges : List (String × ℚ × ℚ)) (t : String × ℚ) (xs : List Factors) :=
  let (lo, hi) := (ranges.lookup t.1).getD (1, 1)
  if lo == hi then xs.map ((lo, t.2) :: ·) else xs.flatMap fun x => [(lo, t.2) :: x, (hi, t.2) :: x]

private theorem bounds {d : Demand} {x : String → ℝ} (hx : InBox d x) {a : String}
    (h : (d.ranges.lookup a).isNone = false) (q : ℚ) :
    let (lo,hi) := (d.ranges.lookup a).getD (1,1)
    let u := if q ≤ 0 then hi else lo
    let v := if q ≤ 0 then lo else hi
    0 < (u : ℝ) ^ (q : ℝ) ∧ (u : ℝ) ^ (q : ℝ) ≤ x a ^ (q : ℝ) ∧
      x a ^ (q : ℝ) ≤ (v : ℝ) ^ (q : ℝ) := by
  cases he : d.ranges.lookup a with
  | none => simp [he] at h
  | some p =>
    obtain ⟨lo,hi⟩ := p
    obtain ⟨hl,ha,hb⟩ := hx.2 _ _ _ he
    have hl' : 0 < (lo : ℝ) := by exact_mod_cast hl
    have hh := (hx.1 a).trans_le hb
    dsimp only [Option.getD]
    by_cases hq : q ≤ 0
    · simp only [ite_eq_left hq]
      exact ⟨by positivity, Real.rpow_le_rpow_of_nonpos (hx.1 a) hb (by exact_mod_cast hq),
        Real.rpow_le_rpow_of_nonpos hl' ha (by exact_mod_cast hq)⟩
    · simp only [ite_eq_right hq]
      have hq' : 0 ≤ (q : ℝ) := by exact_mod_cast (le_of_not_ge hq)
      exact ⟨by positivity, Real.rpow_le_rpow hl'.le ha hq', Real.rpow_le_rpow (hx.1 a).le hb hq'⟩

private theorem corners {d : Demand} {x : String → ℝ} (hx : InBox d x) (p : Exp)
    (hp : ∀ a ∈ p.axes, (d.ranges.lookup a).isNone = false) {r : ℚ} (hr : 0 < r) :
    let cs := p.foldr (expand d.ranges) [[(r,1)]]
    (∃ l ∈ cs, 0 < prod l ∧ prod l ≤ r * atPoint x p) ∧
      ∃ u ∈ cs, r * atPoint x p ≤ prod u := by
  induction p with
  | nil => simp [prod, atPoint, hr]
  | cons t ts ih =>
    rw [axes, List.map_cons, List.forall_mem_cons] at hp
    obtain ⟨⟨l,hl,pl,le⟩,u,hu,ge⟩ := ih hp.2
    let lo := ((d.ranges.lookup t.1).getD (1,1)).1
    let hi := ((d.ranges.lookup t.1).getD (1,1)).2
    have mem (s) (hs : s ∈ ts.foldr (expand d.ranges) [[(r,1)]]) (y : ℚ) (hy : y = lo ∨ y = hi) :
        (y,t.2) :: s ∈ (t :: ts).foldr (expand d.ranges) [[(r,1)]] := by
      simp only [List.foldr_cons, expand]
      split
      · rename_i h
        have h' : lo = hi := beq_iff_eq.mp h
        have : y = lo := hy.elim id fun e => e.trans h'.symm
        exact List.mem_map.mpr ⟨s,hs,by rw [this]⟩
      · refine List.mem_flatMap.mpr ⟨s,hs,?_⟩
        rcases hy with rfl | rfl <;> simp [lo, hi]
    obtain ⟨p0,p1,p2⟩ := bounds hx hp.1 t.2
    have pos : 0 < x t.1 ^ (t.2 : ℝ) := Real.rpow_pos_of_pos (hx.1 _) _
    refine ⟨⟨_,mem l hl (if t.2 ≤ 0 then hi else lo) (by split <;> simp), mul_pos p0 pl, ?_⟩,
      _,mem u hu (if t.2 ≤ 0 then lo else hi) (by split <;> simp), ?_⟩
    · rw [show atPoint x (t :: ts) = x t.1 ^ (t.2 : ℝ) * atPoint x ts by rfl, mul_left_comm]
      exact mul_le_mul p1 le pl.le pos.le
    · rw [show atPoint x (t :: ts) = x t.1 ^ (t.2 : ℝ) * atPoint x ts by rfl, mul_left_comm]
      exact mul_le_mul p2 ge (pl.le.trans le) (pos.le.trans p2)

private theorem signs_at {ts : List Factors} {ss : List Int} (h : ts.mapM signLog = .ok ss) :
    ∀ t ∈ ts, ∃ s ∈ ss, signLog t = .ok s := by
  induction ts generalizing ss with
  | nil => simp
  | cons t ts ih =>
    rw [List.mapM_cons] at h
    cases ht : signLog t with
    | error => simp [ht, Bind.bind, Except.bind] at h
    | ok s =>
      cases he : ts.mapM signLog with
      | error => simp [ht,he,Bind.bind, Except.bind] at h
      | ok l =>
        simp [ht,he,Bind.bind, Except.bind, pure, Except.pure] at h
        subst ss
        rw [List.forall_mem_cons]
        refine ⟨⟨s,by simp,ht⟩,fun u hu => ?_⟩
        obtain ⟨v,hv,h'⟩ := ih he u hu
        exact ⟨v,List.mem_cons_of_mem _ hv,h'⟩

/-- Equal powers need no base comparison. Otherwise the chosen side wins strictly throughout the box. -/
def Dominates (d : Demand) (n y : Exp) : Prop :=
    (d.mean = n ∧ y = n) ∨ ∃ r : ℚ, d.ratio = some r ∧ 0 < r ∧
      ∀ x, InBox d x → ∀ A : Finset String, (∀ a ∈ (d.mean - n).axes, a ∈ A) →
        (y = d.mean ∧ scale A x n < r * scale A x d.mean) ∨
        (y = n ∧ r * scale A x d.mean < scale A x n)

theorem dominant_sound {d : Demand} {n y : Exp} (h : dominant d n = .ok y) : Dominates d n y := by
  unfold Dominates
  simp only [dominant] at h
  split at h
  · cases h
    exact Or.inl ⟨beq_iff_eq.mp (by assumption),rfl⟩
  right
  split at h
  case h_2 => contradiction
  rename_i r hr
  split at h
  · contradiction
  rename_i complete
  have hall : ∀ a ∈ (d.mean - n).axes, (d.ranges.lookup a).isNone = false := by
    simpa [List.eq_nil_iff_forall_not_mem] using complete
  let cs := (d.mean - n).foldr (expand d.ranges) [[(r,1)]]
  cases hs : cs.mapM signLog with
  | error =>
    change (Except.mapError _ (cs.mapM signLog) >>= _) = _ at h
    rw [hs] at h
    contradiction
  | ok ss =>
    have hh := signs_at hs
    have mem : ∃ t ∈ cs, (r,1) ∈ t := by
      unfold cs
      generalize d.mean - n = p
      induction p with
      | nil => simp
      | cons a p ih =>
        obtain ⟨t,ht,hm⟩ := ih
        simp only [List.foldr_cons, expand]
        split
        · exact ⟨_,List.mem_map_of_mem ht, List.mem_cons_of_mem _ hm⟩
        · exact ⟨_,List.mem_flatMap.mpr ⟨t,ht,List.mem_cons_self⟩,List.mem_cons_of_mem _ hm⟩
    obtain ⟨t, ht, hm⟩ := mem
    obtain ⟨_,_,e⟩ := hh _ ht
    have hp : 0 < r := (signLog_sound e).1 _ hm
    refine ⟨r, hr, hp, fun x hx A hA => ?_⟩
    obtain ⟨⟨l,hl,_,hlo⟩,u,hu,hhi⟩ := corners hx _ hall hp
    rw [scale_sub hx.1 _ _ A hA, ← mul_div_assoc] at hlo hhi
    have pn : 0 < scale A x n := Finset.prod_pos fun _ _ => Real.rpow_pos_of_pos (hx.1 _) _
    change (Except.mapError _ (cs.mapM signLog) >>= _) = _ at h
    rw [hs] at h
    simp only [Bind.bind, Except.bind, Except.mapError] at h
    split at h
    · contradiction
    rename_i hn
    split at h
    · contradiction
    rename_i hc
    simp only [List.contains_iff_mem, Bool.and_eq_true] at hn hc
    split at h
    · cases h
      obtain ⟨s, hs', he⟩ := hh _ hl
      rcases (signLog_sound he).2 with h | h | h
      · exact Or.inl ⟨rfl,(one_lt_div pn).mp (h.2.trans_le hlo)⟩
      · exact (hn (h.1 ▸ hs')).elim
      · exact (hc ⟨List.contains_iff_mem.mp (by assumption),h.1 ▸ hs'⟩).elim
    · rename_i h1
      cases h
      obtain ⟨s,hs',he⟩ := hh _ hu
      rcases (signLog_sound he).2 with h | h | h
      · exact (h1 (List.contains_iff_mem.mpr (h.1 ▸ hs'))).elim
      · exact (hn (h.1 ▸ hs')).elim
      · exact Or.inr ⟨rfl,(div_lt_one pn).mp (hhi.trans_lt h.2)⟩


private def coord (i : Input) (a : String) := i.tokens.get a / 2 - i.batch.get a

private def corner (i : Input) (a : String) : ℚ × ℚ :=
  let q := coord i a
  let (lo, hi) := (i.ranges.lookup a).getD (1,1)
  (if q ≤ 0 then lo else hi, q)

private theorem max_corner {i : Input} {x : String → ℝ} (hx : InBox i.toDemand x) (axes : List String)
    (hall : ∀ a ∈ axes, (i.ranges.lookup a).isNone = false) :
    (axes.map fun a => x a ^ (coord i a : ℝ)).prod ≤ prod (axes.map (corner i)) := by
  induction axes with
  | nil => exact le_rfl
  | cons a axes ih =>
    rw [List.forall_mem_cons] at hall
    have le := (bounds hx hall.1 (coord i a)).2.2
    have hp : 0 ≤ (axes.map fun a => x a ^ (coord i a : ℝ)).prod := by
      refine List.prod_nonneg fun u hu => ?_
      obtain ⟨b,_,rfl⟩ := List.mem_map.mp hu
      exact (Real.rpow_pos_of_pos (hx.1 b) _).le
    exact mul_le_mul le (ih hall.2) hp ((Real.rpow_pos_of_pos (hx.1 a) _).le.trans le)

/-- The offset sufficient condition, including the exposure constant and both power sums. -/
def OffsetBound (i : Input) (rho eps s3 s2 : ℚ) (x : String → ℝ) : Prop :=
  2 * (rho : ℝ) * s3 * (s2 : ℝ) ^ (-3/2 : ℝ) * (i.constant : ℝ) ^ (-1/2 : ℝ) *
    (∏ a ∈ (i.batch.axes ++ i.tokens.axes).toFinset,
      x a ^ ((i.tokens.get a : ℝ) / 2 - i.batch.get a)) ≤ eps

theorem offset_sound {i : Input} {rho eps s3 s2 : ℚ} (hk : i.skew = some (rho,eps)) (he : 0 ≤ eps)
    (hs : i.sums = some (s3,s2)) {lhs} (h : offset i = .offset true lhs) {x : String → ℝ}
    (hx : InBox i.toDemand x) : OffsetBound i rho eps s3 s2 x := by
  simp only [offset, hk, hs, Id.run, pure, Pure.pure] at h
  split at h
  · contradiction
  split at h
  · contradiction
  split at h
  · contradiction
  split at h
  · contradiction
  rename_i complete
  split at h
  · rename_i h0
    simp [OffsetBound, beq_iff_eq.mp h0, he]
  split at h
  · cases h
  split at h
  case h_2 => contradiction
  rename_i s hsign
  have le : s ≤ 0 := by simpa using (Premise.offset.inj h).1
  let axes := sortAxes (i.batch.axes ++ i.tokens.axes)
  have hall : ∀ a ∈ axes, (i.ranges.lookup a).isNone = false := by
    simpa [axes, List.eq_nil_iff_forall_not_mem] using complete
  have nd : axes.Nodup := (perm_isort _).nodup_iff.mpr (nodup_eraseDups _)
  have eq : axes.toFinset = (i.batch.axes ++ i.tokens.axes).toFinset := by
    ext
    simp [axes, mem_sortAxes]
  let factors : Factors := [(2*rho,1),(s3,1),(s2,-3/2),(i.constant,-1/2)]
  change signLog ((eps,-1) :: (factors ++ axes.map (corner i))) = _ at hsign
  obtain ⟨pos, side⟩ := signLog_sound hsign
  have hep : 0 < (eps : ℝ) := by exact_mod_cast (show 0 < eps from pos _ List.mem_cons_self)
  have upper : prod ((eps,-1) :: (factors ++ axes.map (corner i))) ≤ 1 := by
    rcases side with a | b | c
    · omega
    · exact b.2.le
    · exact c.2.le
  have hp : 0 ≤ prod factors := by
    refine List.prod_nonneg fun u hu => ?_
    obtain ⟨a,ha,rfl⟩ := List.mem_map.mp hu
    exact (Real.rpow_pos_of_pos (by exact_mod_cast pos a (by simp [ha])) _).le
  have hh : prod factors * prod (axes.map (corner i)) ≤ eps := by
    simpa [prod, Real.rpow_neg_one, inv_mul_le_iff₀ hep] using upper
  have bound := (mul_le_mul_of_nonneg_left (max_corner hx axes hall) hp).trans hh
  unfold OffsetBound
  rw [← eq, List.prod_toFinset _ nd]
  simpa [factors, prod, coord, mul_assoc] using bound

end TensorEngine.Core.Time.Program
