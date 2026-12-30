/- Rectangular equations on the *compiler's* pass. No constraint on any
   padding value, no independent copy for transpose or for training. -/
import TensorEngine.Core.AdamLink
import TensorEngine.Proofs.Core.AdamCompileExec
import TensorEngine.Proofs.AdamTile.Padded

noncomputable section

namespace TensorEngine.Core.AdamCompile.Plan

open Programs AdamNet AdamTile Blocks AttentionAdam

variable {p : Plan} {n : ℕ}

def widthRay (p : Plan) (r : ℕ) := AdamTile.width ((Link.extents p).map (r * ·))

theorem head_width (i : p.Key) {h d : ℕ} (hkv : .heads h d ∈ (p.layer i).xs) (r : ℕ) :
    widthRay p r = r * Link.blockWidth p ∧ r * h = widthRay p r * (h / Link.blockWidth p) := by
  have hm : h ∈ Link.extents p := List.mem_flatMap.mpr ⟨p.layer i,
    Array.mem_toList_iff.mpr (Array.getElem_mem _), List.mem_flatMap.mpr
      ⟨.heads h d,List.mem_cons_of_mem _ hkv,List.mem_singleton_self _⟩⟩
  exact ⟨(width_ray _ r).1,(width_ray _ r).2 _ hm⟩

/-- In particular, a one-head base KV input forces exactly the plan's
    replication width, regardless of larger common divisors of dense fans. -/
theorem one_head (i : p.Key) {d : ℕ} (hkv : .heads 1 d ∈ (p.layer i).xs) (r : ℕ) :
    widthRay p r = r := by
  have hm : 1 ∈ Link.extents p := List.mem_flatMap.mpr ⟨p.layer i,
    Array.mem_toList_iff.mpr (Array.getElem_mem _), List.mem_flatMap.mpr
      ⟨.heads 1 d,List.mem_cons_of_mem _ hkv,List.mem_singleton_self _⟩⟩
  have h : Link.blockWidth p = 1 := Nat.dvd_one.mp (width_dvd hm)
  rw [(head_width i hkv r).1,h,mul_one]

private lemma boundFold {α : Type} (f : α → ℕ) (xs : List α) (m : ℕ) :
    let k := xs.foldl (fun u x => max u (f x)) m
    m ≤ k ∧ ∀ x ∈ xs, f x ≤ k := by
  induction xs generalizing m with
  | nil => simp
  | cons a xs ih =>
    have h := ih (max m (f a))
    exact ⟨le_trans (le_max_left ..) h.1,fun x hx => by
      rcases List.mem_cons.mp hx with rfl|hx
      · exact le_trans (le_max_right ..) h.1
      · exact h.2 _ hx⟩

theorem channel_bound (i : p.Key) {s : Shape} (hs : s ∈ (p.layer i).y :: (p.layer i).xs) :
    s.channels p.run.seq ≤ p.cap := by
  let f := Shape.channels p.run.seq
  let l := fun (a : Layer) => a.y :: a.xs
  have aux (ls : List Layer) (m : ℕ) :
      ls.foldl (fun u a => (l a).foldl (fun v x => max v (f x)) u) m =
        (ls.flatMap l).foldl (fun u x => max u (f x)) m := by
    induction ls generalizing m with
    | nil => rfl
    | cons a ls ih => rw [List.foldl_cons, List.flatMap_cons, List.foldl_append, ih]
  change f s ≤ p.largest + 1
  rw [p.sized,maxChannel,← Array.foldl_toList,aux]
  exact Nat.le_succ_of_le ((boundFold _ _ _).2 s (List.mem_flatMap.mpr
    ⟨p.layer i,Array.mem_toList_iff.mpr (Array.getElem_mem _),hs⟩))

theorem outBound (i : p.Key) : p.width i ≤ p.cap := channel_bound i List.mem_cons_self

theorem inBound (i : p.Key) (g : Bool := false) : p.fan i g ≤ p.cap := by
  unfold fan
  cases h : (p.layer i).xs[g.toNat]? with
  | none => exact Nat.zero_le _
  | some s => exact channel_bound i (s := s) (List.mem_cons_of_mem _ (List.mem_of_getElem? h))

variable (lib : p.Library) (A : p.Weights n) (i : p.Key)

/-- Input and n-scaled cotangent of the actual pass. -/
def source (x : p.Pos) (j : Fin n) (b : p.Col) : ℝ :=
  match p.parent i false with
  | none => 0
  | some k => (pass lib A (p.up (i := i) k,x,b,.value)).1 j

def delta (x : p.Pos) (j : Fin n) (a : p.Col) := (pass lib A (i,x,a,.cot)).1 j

lemma input_source {r : ℕ} (hr : 2*i.val ≤ r) (x : p.Pos) (j : Fin n) (b : p.Col) :
    (p.input i hr false x b).value lib.floors (fun z => pass lib A z.val) A.w j = source lib A i x j b := by
  unfold input source
  cases p.parent i false <;> simp [E.value]

def dense := Padded.gather (outBound i) (inBound i) fun a b => A.W (i,a,b)

/-- One joint iid law for the dense arrays and vector seeds fed to train,
    not just a marginal for each tile. Includes the unused matrix banks;
    constant-initialized vector keys ignore their seeds. -/
theorem dense_seed (T n : ℕ) :
    let N := net lib
    let J := Entry p.width (fun k => p.fan k) p.Tile n
    let init := fun Z : Idx (N.nMat T) n → ℝ =>
      train lib (N.W0 T Z) (N.g0 T Z) 0
    (matsLaw (N.nMat T) n).map (fun Z (x : J) =>
      match x with
      | .inl ⟨i,a,b⟩ => dense (init Z) i a b
      | .inr (k,j) => N.g0 T Z k j) = stdG J := by
  intro N J init
  let ι := Padded.labels (o := p.width) (d := fun i => p.fan i) (fun i => outBound i) (fun i => inBound i)
  refine Eq.trans ?_ (Grid.seed_law N ι T n)
  congr 1
  funext Z x
  rcases x with ⟨i,a,b⟩|⟨k,j⟩
  · exact congrFun (congrFun (Padded.initial (fun i => outBound i) (fun i => inBound i) N T Z i) a) b
  · rfl

variable (hi : (p.layer i).op = .linear)
include hi

theorem dense_forward (x : p.Pos) (a : Fin (p.width i)) (j : Fin n) :
    (pass lib A (i,x,Fin.castLE (outBound i) a,.value)).1 j =
      Ops.linear ((p.layer i).group.scale / Real.sqrt n) (dense A i)
        (flatIn n (p.fan i) (source lib A i x)) (finProdFinEquiv (j,a)) := by
  rw [dense, Padded.forward, pass, code]
  unfold forward
  dsimp only
  split <;> try (rename_i h; simp [hi] at h)
  simp only [Line.exec, total, E.value]
  apply Finset.sum_congr rfl
  intro b _
  split
  · simp only [E.value]
    rw [pass,code]
    simp only [fAux, hi, Line.exec, scale, E.value, Ops.mulElem]
    congr 1
    funext l
    exact congrArg ((↑(p.layer i).group.scale : ℝ) * ·) (input_source lib A i (Nat.le_refl _) x l b)
  · simp [E.value]

theorem dense_transpose (x : p.Pos) (b : Fin (p.fan i)) (j : Fin n) :
    (pass lib A (i,x,Fin.castLE (inBound i) b,.edge false)).1 j =
      Ops.linearT ((p.layer i).group.scale / Real.sqrt n) (dense A i)
        (flatIn n (p.width i) (delta lib A i x)) (finProdFinEquiv (j,b)) := by
  rw [dense, Padded.transpose, pass, code]
  unfold edge
  dsimp only
  split <;> try (rename_i h; simp [hi] at h)
  simp only [Line.exec, total, E.value]
  apply Finset.sum_congr rfl
  intro a _
  split
  · simp only [E.value]
    rw [pass,code]
    simp only [dual, hi, Line.exec, scale, E.value, delta, Ops.mulElem]
  · simp [E.value]

/-- Includes the history terms. lr and keep may vary at each call. -/
theorem dense_step (cfg : AdamMlp.Cfg) (lr keep : ℝ) (s : ℕ)
    (a : Fin (p.width i)) (b : Fin (p.fan i)) :
    let k : p.Tile := (i,Fin.castLE (outBound i) a,Fin.castLE (inBound i) b)
    stateTile a b (matrixStep cfg lr s
      (Ops.linearWeightVjp ((p.layer i).group.scale / (n * Real.sqrt n))
        (fun x => flatIn n (p.width i) (delta lib A i x))
        (fun x => flatIn n (p.fan i) (source lib A i x)))
      (Padded.retain keep (Padded.state (outBound i) (inBound i) fun u v => A.mat (i,u,v)))) =
    matrixStep cfg lr s (fun j k' => gradient lib A true k j k' / (n * Real.sqrt n))
      (Padded.retain keep (A.mat k)) := by
  intro k
  rw [Padded.step]
  congr 1
  funext j k'
  simp [k,gradient,grad,hi,a.isLt,b.isLt,signal,scale,E.value,delta,input_source,Ops.mulElem]

end TensorEngine.Core.AdamCompile.Plan
