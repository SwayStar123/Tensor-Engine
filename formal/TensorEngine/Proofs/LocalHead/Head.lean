/- One growing row = one KV head and G consecutive query heads at all
   positions. Only Q/K get RMS and RoPE. The two KV adjoints SUM copies. -/
import TensorEngine.Proofs.LocalHead.Norm
import TensorEngine.Proofs.LocalHead.Softmax
import TensorEngine.Proofs.Blocks.Backward

noncomputable section

namespace TensorEngine.Programs.AdamNet.LocalHead

variable {Tag Vec : Type} {P : Tag → Prop} {S h G : ℕ}

/-- On input: Q, K, V, dOut. On output: dQ, dK, dV, Out. -/
inductive Port (G : ℕ)
  | q (r : Fin G)
  | k
  | v
  | out (r : Fin G)

abbrev Group (G S h : ℕ) (α : Type) := Port G → Fin S → Fin (h+h) → α

structure Config (h : ℕ) where
  freq : Fin h → ℝ
  scale : ℝ
  τ : ℝ
  ε : ℝ
  floor : 0 < ε

variable (b : Config h)

/-- Reference semantics using the block program's executed heads and Ops adjoints. -/
def execute (x : Group G S h ℝ) : Group G S h ℝ :=
  let prep := fun a p => Ops.ropeFreq b.freq b.scale false (p : Fin S) (Ops.rmsnorm b.ε (x a p))
  let pull := fun a (u : Fin S → Fin (h+h) → ℝ) (p : Fin S) =>
    Ops.rmsnormVjp b.ε (Ops.ropeFreq b.freq b.scale true p (u p)) (x a p)
  let dk := fun r => Blocks.headDK S (h+h) b.τ (prep (.q r)) (prep .k) (x .v) (x (.out r))
  let dv := fun r => Blocks.headDV S (h+h) b.τ (prep (.q r)) (prep .k) (x .v) (x (.out r))
  fun a => match a with
    | .out r => Blocks.headOut S (h+h) b.τ (prep (.q r)) (prep .k) (x .v)
    | .q r => pull (.q r) (Blocks.headDQ S (h+h) b.τ (prep (.q r)) (prep .k) (x .v) (x (.out r)))
    | .k => pull .k (fun p c => Ops.expandVjp (fun i r => dk r p i) c)
    | .v => fun p c => Ops.expandVjp (fun i r => dv r p i) c

/-- Scalar compilation. Neither the attention probabilities nor the Q/K
    norm scales are population reads. -/
def compile (x : Group G S h (Code P Vec)) : Group G S h (Code P Vec) :=
  let prep := fun a p => rotate b.freq b.scale false (p : Fin S) (rms b.floor (x a p))
  let pull := fun a (u : Fin S → Fin (h+h) → Code P Vec) (p : Fin S) =>
    rmsBack b.floor (rotate b.freq b.scale true p (u p)) (x a p)
  let score := fun r p j => (total fun c => prep (.q r) p c * prep .k j c) * const b.τ
  let prob := fun r p => softmax p (score r p)
  let ds := fun r p => softBack p (score r p) fun j => total fun c => x (.out r) p c * x .v j c
  fun a => match a with
    | .out r => fun p c => total fun j => prob r p j * x .v j c
    | .q r => pull (.q r) (fun p c => total fun j => ds r p j * const b.τ * prep .k j c)
    | .k => pull .k (fun j c => total fun r => total fun p => ds r p j * const b.τ * prep (.q r) p c)
    | .v => fun j c => total fun r => total fun p => x (.out r) p c * prob r p j

def read (ρ : Env Tag Vec) (x : Group G S h (Code P Vec)) : Group G S h ℝ :=
  fun a p c => val ρ (x a p c)

private lemma contract_row {d : ℕ} (a : ℝ) (x y : Fin S → Fin d → ℝ) (p : Fin S) :
    Ops.contract a x y p = fun j => (∑ c, x p c * y j c) * a :=
  funext fun _ => Ops.contract_apply _ _ _ _ _

private lemma dp_row {d : ℕ} (u v : Fin S → Fin d → ℝ) (p : Fin S) :
    Ops.attendBackP u v p = fun j => ∑ c, u p c * v j c :=
  funext fun _ => Ops.attendBackP_apply _ _ _ _

private lemma dq_row {d : ℕ} (a : ℝ) (s : Fin S → Fin S → ℝ) (k : Fin S → Fin d → ℝ) (p : Fin S) :
    Ops.contractBackA a s k p = fun c => ∑ j, s p j * a * k j c :=
  funext fun _ => Ops.contractBackA_apply _ _ _ _ _

/-- Simultaneous pathwise agreement, including the inverse rotation of the
    summed key signal *before* pulling back the shared RMS. -/
theorem val_compile (ρ : Env Tag Vec) (x : Group G S h (Code P Vec)) :
    read ρ (compile b x) = execute b (read ρ x) := by
  funext a p c
  cases a <;>
    simp only [read, compile, execute, val_rms, val_rmsBack, val_rotate, val_total, val_mul,
      val_const, val_softmax, val_softBack, Blocks.headOut, Blocks.headDQ, Blocks.headDK, Blocks.headDV,
      Blocks.headDS, Ops.expandVjp_eq, Ops.attendMap_apply, Ops.attendBackV_apply, dq_row,
      Ops.contractBackB_apply, Ops.causalSoftmaxBack, Ops.causalSoftmax, contract_row, dp_row] <;> rfl

/-- Joint PL closure for every forward and reverse component, on any fat row. -/
theorem group_pl {m : ℕ} {x : (Fin m → ℝ) → Group G S h ℝ}
    (hx : ∀ a p c, GenX.Plx fun z => x z a p c) (a : Port G) (p : Fin S) (c : Fin (h+h)) :
    ∃ L d, Limits.PseudoLipschitz (fun z => execute b (x z) a p c) L d := by
  let I := Port G × Fin S × Fin (h+h)
  let ρ : (Fin m → ℝ) → Env I Empty :=
    fun z => ⟨fun i => x z i.1 i.2.1 i.2.2, fun _ => 0, Empty.elim⟩
  let e : Group G S h (Code (fun _ : I => True) Empty) :=
    fun a p c => row (a,p,c) trivial
  have hρ : Env.Joint ρ :=
    ⟨fun _ => hx _ _ _, fun _ => GenX.plx_const _, fun v => v.elim⟩
  have he (z) : execute b (x z) = read (ρ z) (compile b e) := (val_compile b (ρ z) e).symm
  simp_rw [he]
  exact (compile b e a p c).pl hρ

end TensorEngine.Programs.AdamNet.LocalHead
