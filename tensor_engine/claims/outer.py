"""NE⊗OR⊤ programs (Tensor Programs IVb, Thm 2.6.10 [TP4b:1219-1239]): outer nonlinearities of every order.

Lean: statements generated into `formal/TensorEngine/Generated/Outer.lean`; proofs in
`formal/TensorEngine/Proofs/Outer.lean` (lemmas under `formal/TensorEngine/Proofs/Programs/Outer/`: `Lang`, `Embed`,
`Kernel`, `Limit`, `Frozen`, `Vstat`, `Moments`, `Master`, `Clip`, `ClipReg`, `ClipDefect`, `MomBdd`, `Witness`;
the clipping moment bound for abstract input maps under `formal/TensorEngine/Proofs/Programs/ClipMom/`). Task 136
(G10). The mathematics is P73 (refereed): the outer law of every order and the executed-versus-frozen comparison; the
moment bound is P71 Prop 9's clipping proof (refereed) for outer nonlinearities. Covered: the language, exact
resampling, NETSOR⊤⁺ as a special case, bounded G-var moments and the master theorem in probability at every degree,
any orientations and reuse, no rank hypothesis. Open: random initial scalars; a.s. and complete convergence; the
Õ(n^-1/2) rate (P74). No rule computes from these claims.
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "Outer"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.Programs.General.X.LawG",
                                 "TensorEngine.Proofs.Programs.Outer.MomBdd",
                                 "TensorEngine.Proofs.Programs.Outer.Witness")
EXTRA_THEOREMS: tuple[str, ...] = ()

_PROGRAM = ("NE⊗OR⊤ program in G-var form (`Programs.Outer.xO r ψ σ`, executed as `Programs.GenX.gvarsT mat tr`): "
            "M square n x n matrices with iid N(0, 1) entries (`Programs.matsLaw`); line b holds a register h^b and "
            "the G-var g^b = W_(mat b) (σ_b h^b)/√n (Wᵀ when `tr b`), any reuse and order of forward and transposed "
            "uses; the register is an outer nonlinearity of order r_b of the rows R_α = (g_α^(<b), h_α^(<b)): "
            "h^b_α = n^(-r_b) Σ_(β ∈ [n]^(r_b)) ψ_b(R_α; R_β₁, …, R_β_(r_b)), diagonals included "
            "(`Programs.Outer.reg`). Nonlin is order 0, Avg an order-1 register ignoring R_α (scalars are constant "
            "vectors), initial Gaussian vectors are G-vars of a fresh matrix on a constant register. "
            "`Programs.Outer.KernPL r ψ`: every ψ_b is pseudo-Lipschitz jointly in (outer row, summed rows). ")

NEXORT_LANGUAGE = Claim(
    name="nexort_language",
    used_by=("the NE⊗OR⊤ master theorems (`nexort_master`): an outer program is a general NETSOR⊤ program with "
             "an abstract input map, so the exact conditioning machinery applies to it"),
    statement=(_PROGRAM + "(0) With measurable kernels (`Programs.Outer.KernMeas`), the law of the G-vars at every "
               "width is that of the resampled program (`Programs.GenX.resampleGen_law`), no rank hypothesis. "
               "(1)-(3) NETSOR⊤⁺ is the special case of order-1 registers that ignore the outer row (P73 §7): the "
               "NETSOR⊤⁺ program `Programs.GenX.xM σ φ ψ` with K G-vars runs as the outer program with 2K lines "
               "(`Programs.Outer.kernM`, orders `ordM`, matrices `matM`, orientations `trM`, scales `sigM`): line 2c "
               "is the moment m_c (σ = 0, so its G-var is 0, (2)), line 2c + 1 the input of G-var c, whose G-var is "
               "G-var c of the NETSOR⊤⁺ program (1), and register 2b is the moment m_b (3); exactly, at every width "
               "and every draw of the matrices."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool),
  (∀ (σ : ℕ → ℝ) (r : ℕ → ℕ) (ψ : Programs.Outer.Kern r), Programs.Outer.KernMeas r ψ → ∀ n k : ℕ,
    (Programs.matsLaw M n).map (Programs.GenX.gvarsT mat tr (Programs.Outer.xO r ψ σ) n k)
      = (Limits.weightLaw n k).map (Programs.GenX.resGen mat tr (Programs.Outer.xO r ψ σ) k)) ∧
  ∀ (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (n : ℕ) (Ws : Programs.Idx M n → ℝ),
    (∀ (c K' K'' : ℕ) (h' : 2 * c + 1 < K') (h'' : c < K'') (γ : Fin n),
      Programs.GenX.gvarsT (Programs.Outer.matM mat) (Programs.Outer.trM tr)
          (Programs.Outer.xO Programs.Outer.ordM (Programs.Outer.kernM φ ψ) (Programs.Outer.sigM σ)) n K' Ws γ
          ⟨2 * c + 1, h'⟩
        = Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K'' Ws γ ⟨c, h''⟩) ∧
    (∀ (c K' : ℕ) (h : 2 * c < K') (γ : Fin n),
      Programs.GenX.gvarsT (Programs.Outer.matM mat) (Programs.Outer.trM tr)
          (Programs.Outer.xO Programs.Outer.ordM (Programs.Outer.kernM φ ψ) (Programs.Outer.sigM σ)) n K' Ws γ
          ⟨2 * c, h⟩ = 0) ∧
    (∀ (K b : ℕ), b ≤ K → ∀ γ : Fin n,
      Programs.Outer.reg Programs.Outer.ordM (Programs.Outer.kernM φ ψ)
          (Programs.GenX.gvarsT (Programs.Outer.matM mat) (Programs.Outer.trM tr)
            (Programs.Outer.xO Programs.Outer.ordM (Programs.Outer.kernM φ ψ) (Programs.Outer.sigM σ)) n (2 * K) Ws)
          (2 * b) γ
        = Programs.GenX.momF ψ (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws) b)
""",
)

_EX = "Programs.Outer.exG mat tr σ r ψ n {k} Ws"
_FR = "Programs.Outer.frG mat tr σ r ψ K n {k} Ws"

NEXORT_MASTER = Claim(
    name="nexort_master",
    used_by=("TP IVb's NE⊗OR⊤ master theorem (Thm 2.6.10, Gaussian setup) in probability: Adam's and attention's "
             "outer updates as instances of one theorem"),
    statement=(_PROGRAM + "The limit: frozen registers H_b(u) = ∫ ψ_b(rowF u; rowF(Z ξ₁), …) dξ, ξ_l iid "
               "N(0, I_b) (`Programs.Outer.frz`, by `Programs.Outer.vlim`), rowF u = (u, H_c(u^(<c)))_(c<b), Z the limit "
               "G-var row map of the moment-free NETSOR⊤ program with inputs σ_a H_a (`Programs.Outer.zRow`); the "
               "limit ket of the K lines is (Z, H(Z)) (`Programs.Outer.ket`), the executed ket rows (g_α, h_α) "
               "(`Programs.Outer.exRows`). `Programs.Outer.LawConv`: every pseudo-Lipschitz average (any degree) "
               "converges in probability to its expectation under the limit. Hypothesis: KernPL only; no rank, "
               "nondegeneracy, orientation or moment hypothesis. (0) The executed G-vars have bounded empirical moments "
               "of every order in probability (`Programs.NoRank.MomBdd`). (1) Every G-var and every register stays o(1) "
               "close in mean square to the frozen program (`Programs.Outer.frG`, the frozen register at the frozen "
               "rows). (2) The ket rows obey the master theorem at every degree. Proof of (0) (P71 Prop 9, clipping, "
               "for an abstract input map, `Programs.ClipMom.momBdd_of_clippable`): with every kernel argument clipped "
               "to [-K, K] the registers are bounded and Lipschitz in the G-vars with constants polynomial in K (a "
               "V-statistic averages its summed rows), so the clipped program's coordinates are Lipschitz in the "
               "Gaussian matrices on the operator event and have width-uniform moments (Gaussian Poincaré, row "
               "exchangeability); the clipping defect is O(K^-s) for every s, bounded by earlier G-var moments, and "
               "the gap obeys a causal recursion; a layer cake at K = t^(1/2a) closes the induction over the lines, "
               "every order at once, in expectation uniformly in the width. Proof of (1)-(2) (P73 §2, §5): the frozen "
               "program is a jointly pseudo-Lipschitz moment-free NETSOR⊤ program (frozen registers are "
               "pseudo-Lipschitz, P73 §2.1 (2)), so it obeys the master theorem with no rank hypothesis; by induction "
               "over G-vars (`Programs.Stab.gvars_msClose`) and registers, rows close to the frozen ones obey the "
               "master theorem (transfer with the tails of bounded moments, register moments bounded by G-var "
               "moments), so a register, a V-statistic of them, is close to its integrated kernel at the executed rows "
               "(a uniform conditional law of large numbers of every order, by peeling summed rows on finite δ-nets, "
               "in place of P73's Wasserstein route), which is close to the frozen register "
               "(`Programs.NoRank.msToZero_jointPL`). Gaussian weights, deterministic kernels (initial scalars "
               "absorbed), in probability, no rate. Open: random initial scalars; a.s. and complete convergence; "
               "Õ(n^-1/2) (P74)."),
    terms=(),
    lean_identity=f"""
∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (r : ℕ → ℕ) (ψ : Programs.Outer.Kern r) (K : ℕ),
  Programs.Outer.KernPL r ψ →
    Programs.NoRank.MomBdd (fun n Ws => {_EX.format(k="K")}) ∧
    (∀ s : Fin K, Programs.Stab.MsToZero (fun n Ws α => {_FR.format(k="K")} α s - {_EX.format(k="K")} α s)) ∧
    (∀ c < K, Programs.Stab.MsToZero (fun n Ws α =>
      Programs.Outer.frz mat tr σ r ψ K c ({_FR.format(k="c")} α) - Programs.Outer.reg r ψ ({_EX.format(k="c")}) c α)) ∧
    Programs.Outer.LawConv (fun n => Programs.matsLaw M n) (Programs.Outer.exRows mat tr σ r ψ K)
      (Programs.Outer.ket mat tr σ r ψ K K)
""",
)

NEXORT_TANH_WITNESS = Claim(
    name="nexort_tanh_witness",
    used_by="showing that `nexort_master` covers outer nonlinearities that couple every pair of rows",
    statement=("A nondegenerate witness (`Programs.Outer.ordW`, `kernW`): one matrix W (M = 1) used forward twice, "
               "σ ≡ 1, K = 2; h⁰ = 1, g⁰ = W 1/√n, h¹_α = n⁻¹ Σ_β tanh(g⁰_α g⁰_β), g¹ = W h¹/√n. (1) The kernels are "
               "pseudo-Lipschitz (degree 1). (2) Register 1 is exactly n⁻¹ Σ_β tanh(g⁰_α g⁰_β) (it couples every "
               "pair of rows; tanh(xy) is not a finite sum of products, so no NETSOR⊤⁺ moment reproduces it). (3) The "
               "master theorem of `nexort_master` applies: every pseudo-Lipschitz average of the rows "
               "(g⁰, g¹, h⁰, h¹) converges in probability to its expectation under the limit ket."),
    terms=(),
    lean_identity="""
Programs.Outer.KernPL Programs.Outer.ordW Programs.Outer.kernW ∧
  (∀ (n a : ℕ) (G : Fin n → Fin a → ℝ), 1 ≤ a → ∀ α : Fin n,
    Programs.Outer.reg Programs.Outer.ordW Programs.Outer.kernW G 1 α
      = (∑ β, Real.tanh (Programs.Outer.rd (G α) 0 * Programs.Outer.rd (G β) 0)) / n) ∧
  Programs.Outer.LawConv (fun n => Programs.matsLaw 1 n)
    (Programs.Outer.exRows (fun _ => (0 : Fin 1)) (fun _ => false) (fun _ => 1) Programs.Outer.ordW Programs.Outer.kernW 2)
    (Programs.Outer.ket (fun _ => (0 : Fin 1)) (fun _ => false) (fun _ => 1) Programs.Outer.ordW Programs.Outer.kernW 2 2)
""",
)

CLAIMS: tuple[Claim, ...] = (NEXORT_LANGUAGE, NEXORT_MASTER, NEXORT_TANH_WITNESS)

__all__ = claim_exports(globals())
