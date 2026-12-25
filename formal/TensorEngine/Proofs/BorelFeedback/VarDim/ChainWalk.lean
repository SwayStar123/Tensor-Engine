import TensorEngine.Proofs.BorelFeedback.VarDim.DirectCore
import TensorEngine.Proofs.BorelFeedback.VarDim.PositivePolynomial
import TensorEngine.Proofs.BorelFeedback.VarDim.RankFreeOperators

open Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward

private lemma predecessor {a k : ℕ} (s t : List ℕ)
    (h : (s ++ a :: k :: t).Pairwise (· < ·)) (u : Row k) :
    chainGate (s ++ a :: k :: t) k u = eg u a := by
  let f (z : ℝ) (e : ℕ × ℕ) := if k = e.2 then eg u e.1 else z
  have rest (l : List (ℕ × ℕ)) (hl : ∀ e ∈ l, k ≠ e.2) (z : ℝ) : l.foldl f z = z := by
    induction l generalizing z with
    | nil => rfl
    | cons e l ih =>
      rw [List.foldl_cons,ih (fun b hb => hl b (List.mem_cons_of_mem _ hb))]
      exact ite_eq_right (hl _ (List.mem_cons_self ..))
  have aux (l : List ℕ) (hl : (l ++ a :: k :: t).Pairwise (· < ·)) (z : ℝ) :
      ((l ++ a :: k :: t).zip (l ++ a :: k :: t).tail).foldl f z = eg u a := by
    induction l generalizing z with
    | nil =>
      have ht := (List.pairwise_cons.1 (List.pairwise_cons.1 hl).2).1
      change ((a,k) :: (k :: t).zip t).foldl f z = _
      rw [List.foldl_cons,rest]
      · simp [f]
      · intro e he
        exact (ht _ (List.of_mem_zip he).2).ne
    | cons b l ih =>
      specialize ih (List.pairwise_cons.1 hl).2
      cases l with
      | nil => exact ih (f z (b,a))
      | cons c l => exact ih (f z (b,c))
  have he := aux s h 0
  cases s with
  | nil =>
    have hne := ((List.pairwise_cons.1 h).1 k (by simp)).ne'
    exact (ite_eq_right hne).trans he
  | cons b s =>
    have hne := ((List.pairwise_cons.1 h).1 k (by simp)).ne'
    exact (ite_eq_right hne).trans he

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M : ℕ}
variable (U : Usage C M 0) (n : PosProfile C)

abbrev WalkRow (M : ℕ) (n : PosProfile C) := Fin (Width n) → Draw M n → ℝ

def walkIndex (a : ℕ) (i j : Fin (Width n)) : Idx M (Width n) :=
  if U.skeleton.tr a then (U.skeleton.mat a,j,i) else (U.skeleton.mat a,i,j)

def walkStep (x : WalkRow M n) (a : ℕ) : WalkRow M n :=
  fun i W => √((n.1 (U.skeleton.inputClass a) : ℝ)⁻¹) *
    ∑ j : Fin (n.1 (U.skeleton.inputClass a)),
      let l := Fin.castLE (le_outerWidth n.1 (U.skeleton.inputClass a)) j
      W (walkIndex U n a i l) * x l W

def walk (l : List ℕ) (x : WalkRow M n) : WalkRow M n := l.foldl (walkStep U n) x

lemma walk_append (l t : List ℕ) (x : WalkRow M n) :
    walk U n (l ++ t) x = walk U n t (walk U n l x) := List.foldl_append

lemma walkStep_poly {d : ℕ} {x : WalkRow M n} (hx : ∀ i, PosPoly d (x i)) (a : ℕ) (i : Fin (Width n)) :
    PosPoly (d+1) (walkStep U n x a i) := by
  apply PosPoly.scale (Real.sqrt_nonneg _)
  apply PosPoly.sum
  intro j _
  exact PosPoly.step _ (hx _)

lemma walk_poly {d : ℕ} {x : WalkRow M n} (hx : ∀ i, PosPoly d (x i)) (l : List ℕ)
    (i : Fin (Width n)) : PosPoly (d+l.length) (walk U n l x i) := by
  induction l using List.reverseRecOn generalizing i with
  | nil => exact hx i
  | append_singleton l a ih =>
    rw [walk_append,List.length_append,List.length_singleton,← Nat.add_assoc]
    exact walkStep_poly U n ih a i

/-- At each active coordinate the executed chain equals the iterated rectangular action. -/
lemma chain_execution {chain : List ℕ}
    (ho : chain.Pairwise (· < ·)) (hc : chain.IsChain fun a b => a ∈ U.reads b)
    (s : List ℕ) (k : ℕ) (t : List ℕ) (he : chain = s ++ k :: t)
    (W : Draw M n) (i : Fin (Width n)) (hi : i.val < n.1 (U.skeleton.outputClass k)) :
    (chainProgram U chain).run .input n (k+1) W i (Fin.last k) =
      walk U n (s ++ [k]) (fun _ _ => 1) i W := by
  let P := chainProgram U chain
  let X : GenX.InMap := P.paddedWith .input n (fun _ => none)
  induction s using List.reverseRecOn generalizing k t i with
  | nil =>
    have hgate (u : Row k) (v : Row 0) : P.gate k u v = 1 := by
      change chainGate chain k _ = 1
      rw [he]
      simp [chainGate]
    refine (window_run_active_last P .input n k W ⟨i.val,hi⟩).trans ?_
    simp only [hgate]
    rfl
  | append_singleton s a ih =>
    have hchain : chain = s ++ a :: k :: t := by simpa using he
    have hr : a ∈ U.reads k := (List.isChain_append_cons_cons.1 (hchain ▸ hc)).2.1
    obtain ⟨hlt,hclass⟩ := U.causal k a hr
    have hgate (u : Row k) (v : Row 0) : P.gate k u v = u ⟨a,hlt⟩ := by
      change chainGate chain k (P.mask (P.inputClass k) u) = _
      rw [hchain,predecessor _ _ (hchain ▸ ho)]
      have hm : P.outputClass a = P.inputClass k := hclass
      simp [eg,hlt,Program.mask,hm]
    have hprev (j : Fin (n.1 (P.inputClass k))) :
        let l := Fin.castLE (le_outerWidth n.1 (P.inputClass k)) j
        P.run .input n k W l ⟨a,hlt⟩ = walk U n (s ++ [a]) (fun _ _ => 1) l W := by
      intro l
      have hh := congrFun (congrFun (GenX.gvarsT_restrictD P.mat P.tr X hlt W) l) (Fin.last a)
      refine hh.trans (ih a (k :: t) hchain l ?_)
      rw [hclass]
      exact j.isLt
    refine (window_run_active_last P .input n k W ⟨i.val,hi⟩).trans ?_
    rw [walk_append U n (s ++ [a]) [k]]
    simp only [hgate,hprev]
    rfl

lemma chain_average {k : ℕ} (s : List ℕ) (ho : (s ++ [k]).Pairwise (· < ·))
    (hc : (s ++ [k]).IsChain fun a b => a ∈ U.reads b) (p : ℕ) :
    chainPower U (s ++ [k]) k p n =
      fun W => ((n.1 (U.skeleton.outputClass k):ℝ)⁻¹) *
        ∑ i : Fin (n.1 (U.skeleton.outputClass k)),
          walk U n (s ++ [k]) (fun _ _ => 1) (Fin.castLE (le_outerWidth n.1 _) i) W ^ p := by
  funext W
  let P := chainProgram U (s ++ [k])
  change winAvg (n.1 (P.outputClass k))
    (fun i => (P.mask (P.outputClass k) (P.run .input n (k+1) W i) (Fin.last k)) ^ p) = _
  have he : P.outputClass (Fin.last k) = P.outputClass k := rfl
  rw [winAvg_eq (le_outerWidth n.1 _)]
  simp only [Program.mask,he,ite_true]
  exact congrArg (_ * ·) (Finset.sum_congr rfl fun i _ => congrArg (· ^ p)
    (chain_execution U n ho hc s k [] rfl W _ i.isLt))

lemma chain_mean_poly {k : ℕ} (s : List ℕ) (ho : (s ++ [k]).Pairwise (· < ·))
    (hc : (s ++ [k]).IsChain fun a b => a ∈ U.reads b) :
    PosPoly (s ++ [k]).length (chainMean U (s ++ [k]) k n) := by
  change PosPoly _ (chainPower U (s ++ [k]) k 1 n)
  rw [chain_average U n s ho hc 1]
  apply PosPoly.scale (by positivity)
  apply PosPoly.sum
  intro i _
  simpa only [zero_add, pow_one] using walk_poly U n (x := fun _ _ => 1) (fun _ => .one) (s ++ [k])
    (Fin.castLE (le_outerWidth n.1 (U.skeleton.outputClass k)) i)

end TensorEngine.BorelFeedback.VarDim
