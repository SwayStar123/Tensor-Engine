// Lean compiler output
// Module: TensorEngine.Proofs.AttentionHeads.Tags
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AttentionLimit.Classes
#include <lean/lean.h>
#if defined(__clang__)
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wunused-label"
#elif defined(__GNUC__) && !defined(__CLANG__)
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-label"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#endif
#ifdef __cplusplus
extern "C" {
#endif
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* l_Nat_decEq___boxed(lean_object*, lean_object*);
lean_object* lp_mathlib_Finset_sigma___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Equiv_refl(lean_object*);
lean_object* l_Nat_decLt___boxed(lean_object*, lean_object*);
uint8_t lp_mathlib_Prod_Lex_decidable___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_mathlib_Nat_pair(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lp_mathlib_Sigma_instFintype___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Multiset_disjSum___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Finset_map___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Multiset_filter___redArg(lean_object*, lean_object*);
lean_object* l_List_lengthTR___redArg(lean_object*);
extern lean_object* lp_mathlib_PUnit_fintype;
lean_object* lp_mathlib_Fintype_ofEquiv___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorIdx___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorIdx___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorIdx(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorIdx___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_emb_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_emb_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_emb_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_rd_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_rd_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_rd_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_fz_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_fz_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_fz_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_gh_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_gh_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_gh_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_sc_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_sc_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_sc_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_aa_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_aa_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_aa_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_fo_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_fo_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_fo_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_fm_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_fm_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_fm_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_yy_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_yy_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_yy_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_bo_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_bo_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_bo_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_dp_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_dp_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_dp_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_bz_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_bz_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_bz_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_zz_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_zz_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_zz_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Heads_instDecidableEqTag_decEq___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instDecidableEqTag_decEq___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Heads_instDecidableEqTag_decEq(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instDecidableEqTag_decEq___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Heads_instDecidableEqTag___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instDecidableEqTag___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Heads_instDecidableEqTag(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instDecidableEqTag___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___lam__0(lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___lam__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___lam__1___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___lam__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___lam__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___lam__1___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___lam__1___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___lam__1___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___lam__1(lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___lam__0, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___lam__1, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__3(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__3___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__11(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__11___boxed(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_rk___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_rk___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_rk(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_rk___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_Heads_Tag_enc___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_enc___redArg___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_enc___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_enc___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_enc(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_enc___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Tags_0__TensorEngine_Programs_Heads_instFintypeTag_match__5_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Tags_0__TensorEngine_Programs_Heads_instFintypeTag_match__5_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Tags_0__TensorEngine_Programs_Heads_instFintypeTag_match__5_splitter___boxed(lean_object**);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__7(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__5(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__5___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__6(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__3(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__2___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_Nat_decLt___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__2___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__2___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__2___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__2___closed__1;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__4(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__4___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__12(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__12___boxed(lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__7, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_Nat_decEq___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_numbering(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorIdx___redArg(lean_object* v_x_1_){
_start:
{
switch(lean_obj_tag(v_x_1_))
{
case 0:
{
lean_object* v___x_2_; 
v___x_2_ = lean_unsigned_to_nat(0u);
return v___x_2_;
}
case 1:
{
lean_object* v___x_3_; 
v___x_3_ = lean_unsigned_to_nat(1u);
return v___x_3_;
}
case 2:
{
lean_object* v___x_4_; 
v___x_4_ = lean_unsigned_to_nat(2u);
return v___x_4_;
}
case 3:
{
lean_object* v___x_5_; 
v___x_5_ = lean_unsigned_to_nat(3u);
return v___x_5_;
}
case 4:
{
lean_object* v___x_6_; 
v___x_6_ = lean_unsigned_to_nat(4u);
return v___x_6_;
}
case 5:
{
lean_object* v___x_7_; 
v___x_7_ = lean_unsigned_to_nat(5u);
return v___x_7_;
}
case 6:
{
lean_object* v___x_8_; 
v___x_8_ = lean_unsigned_to_nat(6u);
return v___x_8_;
}
case 7:
{
lean_object* v___x_9_; 
v___x_9_ = lean_unsigned_to_nat(7u);
return v___x_9_;
}
case 8:
{
lean_object* v___x_10_; 
v___x_10_ = lean_unsigned_to_nat(8u);
return v___x_10_;
}
case 9:
{
lean_object* v___x_11_; 
v___x_11_ = lean_unsigned_to_nat(9u);
return v___x_11_;
}
case 10:
{
lean_object* v___x_12_; 
v___x_12_ = lean_unsigned_to_nat(10u);
return v___x_12_;
}
case 11:
{
lean_object* v___x_13_; 
v___x_13_ = lean_unsigned_to_nat(11u);
return v___x_13_;
}
default: 
{
lean_object* v___x_14_; 
v___x_14_ = lean_unsigned_to_nat(12u);
return v___x_14_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorIdx___redArg___boxed(lean_object* v_x_15_){
_start:
{
lean_object* v_res_16_; 
v_res_16_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorIdx___redArg(v_x_15_);
lean_dec(v_x_15_);
return v_res_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorIdx(lean_object* v_H_17_, lean_object* v_S_18_, lean_object* v_d_19_, lean_object* v_T_20_, lean_object* v_x_21_){
_start:
{
lean_object* v___x_22_; 
v___x_22_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorIdx___redArg(v_x_21_);
return v___x_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorIdx___boxed(lean_object* v_H_23_, lean_object* v_S_24_, lean_object* v_d_25_, lean_object* v_T_26_, lean_object* v_x_27_){
_start:
{
lean_object* v_res_28_; 
v_res_28_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorIdx(v_H_23_, v_S_24_, v_d_25_, v_T_26_, v_x_27_);
lean_dec(v_x_27_);
lean_dec(v_T_26_);
lean_dec(v_d_25_);
lean_dec(v_S_24_);
lean_dec(v_H_23_);
return v_res_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(lean_object* v_t_29_, lean_object* v_k_30_){
_start:
{
switch(lean_obj_tag(v_t_29_))
{
case 0:
{
lean_object* v_c_31_; lean_object* v___x_32_; 
v_c_31_ = lean_ctor_get(v_t_29_, 0);
lean_inc(v_c_31_);
lean_dec_ref_known(v_t_29_, 1);
v___x_32_ = lean_apply_1(v_k_30_, v_c_31_);
return v___x_32_;
}
case 1:
{
return v_k_30_;
}
case 5:
{
lean_object* v_h_33_; lean_object* v_t_34_; lean_object* v_r_35_; lean_object* v_p_x27_36_; lean_object* v_p_37_; lean_object* v___x_38_; 
v_h_33_ = lean_ctor_get(v_t_29_, 0);
lean_inc(v_h_33_);
v_t_34_ = lean_ctor_get(v_t_29_, 1);
lean_inc(v_t_34_);
v_r_35_ = lean_ctor_get(v_t_29_, 2);
lean_inc(v_r_35_);
v_p_x27_36_ = lean_ctor_get(v_t_29_, 3);
lean_inc(v_p_x27_36_);
v_p_37_ = lean_ctor_get(v_t_29_, 4);
lean_inc(v_p_37_);
lean_dec_ref_known(v_t_29_, 5);
v___x_38_ = lean_apply_5(v_k_30_, v_h_33_, v_t_34_, v_r_35_, v_p_x27_36_, v_p_37_);
return v___x_38_;
}
case 6:
{
lean_object* v_h_39_; lean_object* v_t_40_; lean_object* v_p_41_; lean_object* v___x_42_; 
v_h_39_ = lean_ctor_get(v_t_29_, 0);
lean_inc(v_h_39_);
v_t_40_ = lean_ctor_get(v_t_29_, 1);
lean_inc(v_t_40_);
v_p_41_ = lean_ctor_get(v_t_29_, 2);
lean_inc(v_p_41_);
lean_dec_ref_known(v_t_29_, 3);
v___x_42_ = lean_apply_3(v_k_30_, v_h_39_, v_t_40_, v_p_41_);
return v___x_42_;
}
case 7:
{
lean_object* v_t_43_; lean_object* v_p_44_; lean_object* v___x_45_; 
v_t_43_ = lean_ctor_get(v_t_29_, 0);
lean_inc(v_t_43_);
v_p_44_ = lean_ctor_get(v_t_29_, 1);
lean_inc(v_p_44_);
lean_dec_ref_known(v_t_29_, 2);
v___x_45_ = lean_apply_2(v_k_30_, v_t_43_, v_p_44_);
return v___x_45_;
}
case 9:
{
lean_object* v_h_46_; lean_object* v_t_47_; lean_object* v_p_48_; lean_object* v___x_49_; 
v_h_46_ = lean_ctor_get(v_t_29_, 0);
lean_inc(v_h_46_);
v_t_47_ = lean_ctor_get(v_t_29_, 1);
lean_inc(v_t_47_);
v_p_48_ = lean_ctor_get(v_t_29_, 2);
lean_inc(v_p_48_);
lean_dec_ref_known(v_t_29_, 3);
v___x_49_ = lean_apply_3(v_k_30_, v_h_46_, v_t_47_, v_p_48_);
return v___x_49_;
}
case 12:
{
lean_object* v_k_50_; lean_object* v_h_51_; lean_object* v_t_52_; lean_object* v_r_53_; lean_object* v_p_x27_54_; lean_object* v_p_55_; lean_object* v___x_56_; 
v_k_50_ = lean_ctor_get(v_t_29_, 0);
lean_inc(v_k_50_);
v_h_51_ = lean_ctor_get(v_t_29_, 1);
lean_inc(v_h_51_);
v_t_52_ = lean_ctor_get(v_t_29_, 2);
lean_inc(v_t_52_);
v_r_53_ = lean_ctor_get(v_t_29_, 3);
lean_inc(v_r_53_);
v_p_x27_54_ = lean_ctor_get(v_t_29_, 4);
lean_inc(v_p_x27_54_);
v_p_55_ = lean_ctor_get(v_t_29_, 5);
lean_inc(v_p_55_);
lean_dec_ref_known(v_t_29_, 6);
v___x_56_ = lean_apply_6(v_k_30_, v_k_50_, v_h_51_, v_t_52_, v_r_53_, v_p_x27_54_, v_p_55_);
return v___x_56_;
}
default: 
{
lean_object* v_k_57_; lean_object* v_h_58_; lean_object* v_t_59_; lean_object* v_p_60_; lean_object* v___x_61_; 
v_k_57_ = lean_ctor_get(v_t_29_, 0);
lean_inc(v_k_57_);
v_h_58_ = lean_ctor_get(v_t_29_, 1);
lean_inc(v_h_58_);
v_t_59_ = lean_ctor_get(v_t_29_, 2);
lean_inc(v_t_59_);
v_p_60_ = lean_ctor_get(v_t_29_, 3);
lean_inc(v_p_60_);
lean_dec(v_t_29_);
v___x_61_ = lean_apply_4(v_k_30_, v_k_57_, v_h_58_, v_t_59_, v_p_60_);
return v___x_61_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim(lean_object* v_H_62_, lean_object* v_S_63_, lean_object* v_d_64_, lean_object* v_T_65_, lean_object* v_motive_66_, lean_object* v_ctorIdx_67_, lean_object* v_t_68_, lean_object* v_h_69_, lean_object* v_k_70_){
_start:
{
lean_object* v___x_71_; 
v___x_71_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_68_, v_k_70_);
return v___x_71_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___boxed(lean_object* v_H_72_, lean_object* v_S_73_, lean_object* v_d_74_, lean_object* v_T_75_, lean_object* v_motive_76_, lean_object* v_ctorIdx_77_, lean_object* v_t_78_, lean_object* v_h_79_, lean_object* v_k_80_){
_start:
{
lean_object* v_res_81_; 
v_res_81_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim(v_H_72_, v_S_73_, v_d_74_, v_T_75_, v_motive_76_, v_ctorIdx_77_, v_t_78_, v_h_79_, v_k_80_);
lean_dec(v_ctorIdx_77_);
lean_dec(v_T_75_);
lean_dec(v_d_74_);
lean_dec(v_S_73_);
lean_dec(v_H_72_);
return v_res_81_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_emb_elim___redArg(lean_object* v_t_82_, lean_object* v_emb_83_){
_start:
{
lean_object* v___x_84_; 
v___x_84_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_82_, v_emb_83_);
return v___x_84_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_emb_elim(lean_object* v_H_85_, lean_object* v_S_86_, lean_object* v_d_87_, lean_object* v_T_88_, lean_object* v_motive_89_, lean_object* v_t_90_, lean_object* v_h_91_, lean_object* v_emb_92_){
_start:
{
lean_object* v___x_93_; 
v___x_93_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_90_, v_emb_92_);
return v___x_93_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_emb_elim___boxed(lean_object* v_H_94_, lean_object* v_S_95_, lean_object* v_d_96_, lean_object* v_T_97_, lean_object* v_motive_98_, lean_object* v_t_99_, lean_object* v_h_100_, lean_object* v_emb_101_){
_start:
{
lean_object* v_res_102_; 
v_res_102_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_emb_elim(v_H_94_, v_S_95_, v_d_96_, v_T_97_, v_motive_98_, v_t_99_, v_h_100_, v_emb_101_);
lean_dec(v_T_97_);
lean_dec(v_d_96_);
lean_dec(v_S_95_);
lean_dec(v_H_94_);
return v_res_102_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_rd_elim___redArg(lean_object* v_t_103_, lean_object* v_rd_104_){
_start:
{
lean_object* v___x_105_; 
v___x_105_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_103_, v_rd_104_);
return v___x_105_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_rd_elim(lean_object* v_H_106_, lean_object* v_S_107_, lean_object* v_d_108_, lean_object* v_T_109_, lean_object* v_motive_110_, lean_object* v_t_111_, lean_object* v_h_112_, lean_object* v_rd_113_){
_start:
{
lean_object* v___x_114_; 
v___x_114_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_111_, v_rd_113_);
return v___x_114_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_rd_elim___boxed(lean_object* v_H_115_, lean_object* v_S_116_, lean_object* v_d_117_, lean_object* v_T_118_, lean_object* v_motive_119_, lean_object* v_t_120_, lean_object* v_h_121_, lean_object* v_rd_122_){
_start:
{
lean_object* v_res_123_; 
v_res_123_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_rd_elim(v_H_115_, v_S_116_, v_d_117_, v_T_118_, v_motive_119_, v_t_120_, v_h_121_, v_rd_122_);
lean_dec(v_T_118_);
lean_dec(v_d_117_);
lean_dec(v_S_116_);
lean_dec(v_H_115_);
return v_res_123_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_fz_elim___redArg(lean_object* v_t_124_, lean_object* v_fz_125_){
_start:
{
lean_object* v___x_126_; 
v___x_126_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_124_, v_fz_125_);
return v___x_126_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_fz_elim(lean_object* v_H_127_, lean_object* v_S_128_, lean_object* v_d_129_, lean_object* v_T_130_, lean_object* v_motive_131_, lean_object* v_t_132_, lean_object* v_h_133_, lean_object* v_fz_134_){
_start:
{
lean_object* v___x_135_; 
v___x_135_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_132_, v_fz_134_);
return v___x_135_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_fz_elim___boxed(lean_object* v_H_136_, lean_object* v_S_137_, lean_object* v_d_138_, lean_object* v_T_139_, lean_object* v_motive_140_, lean_object* v_t_141_, lean_object* v_h_142_, lean_object* v_fz_143_){
_start:
{
lean_object* v_res_144_; 
v_res_144_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_fz_elim(v_H_136_, v_S_137_, v_d_138_, v_T_139_, v_motive_140_, v_t_141_, v_h_142_, v_fz_143_);
lean_dec(v_T_139_);
lean_dec(v_d_138_);
lean_dec(v_S_137_);
lean_dec(v_H_136_);
return v_res_144_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_gh_elim___redArg(lean_object* v_t_145_, lean_object* v_gh_146_){
_start:
{
lean_object* v___x_147_; 
v___x_147_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_145_, v_gh_146_);
return v___x_147_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_gh_elim(lean_object* v_H_148_, lean_object* v_S_149_, lean_object* v_d_150_, lean_object* v_T_151_, lean_object* v_motive_152_, lean_object* v_t_153_, lean_object* v_h_154_, lean_object* v_gh_155_){
_start:
{
lean_object* v___x_156_; 
v___x_156_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_153_, v_gh_155_);
return v___x_156_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_gh_elim___boxed(lean_object* v_H_157_, lean_object* v_S_158_, lean_object* v_d_159_, lean_object* v_T_160_, lean_object* v_motive_161_, lean_object* v_t_162_, lean_object* v_h_163_, lean_object* v_gh_164_){
_start:
{
lean_object* v_res_165_; 
v_res_165_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_gh_elim(v_H_157_, v_S_158_, v_d_159_, v_T_160_, v_motive_161_, v_t_162_, v_h_163_, v_gh_164_);
lean_dec(v_T_160_);
lean_dec(v_d_159_);
lean_dec(v_S_158_);
lean_dec(v_H_157_);
return v_res_165_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_sc_elim___redArg(lean_object* v_t_166_, lean_object* v_sc_167_){
_start:
{
lean_object* v___x_168_; 
v___x_168_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_166_, v_sc_167_);
return v___x_168_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_sc_elim(lean_object* v_H_169_, lean_object* v_S_170_, lean_object* v_d_171_, lean_object* v_T_172_, lean_object* v_motive_173_, lean_object* v_t_174_, lean_object* v_h_175_, lean_object* v_sc_176_){
_start:
{
lean_object* v___x_177_; 
v___x_177_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_174_, v_sc_176_);
return v___x_177_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_sc_elim___boxed(lean_object* v_H_178_, lean_object* v_S_179_, lean_object* v_d_180_, lean_object* v_T_181_, lean_object* v_motive_182_, lean_object* v_t_183_, lean_object* v_h_184_, lean_object* v_sc_185_){
_start:
{
lean_object* v_res_186_; 
v_res_186_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_sc_elim(v_H_178_, v_S_179_, v_d_180_, v_T_181_, v_motive_182_, v_t_183_, v_h_184_, v_sc_185_);
lean_dec(v_T_181_);
lean_dec(v_d_180_);
lean_dec(v_S_179_);
lean_dec(v_H_178_);
return v_res_186_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_aa_elim___redArg(lean_object* v_t_187_, lean_object* v_aa_188_){
_start:
{
lean_object* v___x_189_; 
v___x_189_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_187_, v_aa_188_);
return v___x_189_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_aa_elim(lean_object* v_H_190_, lean_object* v_S_191_, lean_object* v_d_192_, lean_object* v_T_193_, lean_object* v_motive_194_, lean_object* v_t_195_, lean_object* v_h_196_, lean_object* v_aa_197_){
_start:
{
lean_object* v___x_198_; 
v___x_198_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_195_, v_aa_197_);
return v___x_198_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_aa_elim___boxed(lean_object* v_H_199_, lean_object* v_S_200_, lean_object* v_d_201_, lean_object* v_T_202_, lean_object* v_motive_203_, lean_object* v_t_204_, lean_object* v_h_205_, lean_object* v_aa_206_){
_start:
{
lean_object* v_res_207_; 
v_res_207_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_aa_elim(v_H_199_, v_S_200_, v_d_201_, v_T_202_, v_motive_203_, v_t_204_, v_h_205_, v_aa_206_);
lean_dec(v_T_202_);
lean_dec(v_d_201_);
lean_dec(v_S_200_);
lean_dec(v_H_199_);
return v_res_207_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_fo_elim___redArg(lean_object* v_t_208_, lean_object* v_fo_209_){
_start:
{
lean_object* v___x_210_; 
v___x_210_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_208_, v_fo_209_);
return v___x_210_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_fo_elim(lean_object* v_H_211_, lean_object* v_S_212_, lean_object* v_d_213_, lean_object* v_T_214_, lean_object* v_motive_215_, lean_object* v_t_216_, lean_object* v_h_217_, lean_object* v_fo_218_){
_start:
{
lean_object* v___x_219_; 
v___x_219_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_216_, v_fo_218_);
return v___x_219_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_fo_elim___boxed(lean_object* v_H_220_, lean_object* v_S_221_, lean_object* v_d_222_, lean_object* v_T_223_, lean_object* v_motive_224_, lean_object* v_t_225_, lean_object* v_h_226_, lean_object* v_fo_227_){
_start:
{
lean_object* v_res_228_; 
v_res_228_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_fo_elim(v_H_220_, v_S_221_, v_d_222_, v_T_223_, v_motive_224_, v_t_225_, v_h_226_, v_fo_227_);
lean_dec(v_T_223_);
lean_dec(v_d_222_);
lean_dec(v_S_221_);
lean_dec(v_H_220_);
return v_res_228_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_fm_elim___redArg(lean_object* v_t_229_, lean_object* v_fm_230_){
_start:
{
lean_object* v___x_231_; 
v___x_231_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_229_, v_fm_230_);
return v___x_231_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_fm_elim(lean_object* v_H_232_, lean_object* v_S_233_, lean_object* v_d_234_, lean_object* v_T_235_, lean_object* v_motive_236_, lean_object* v_t_237_, lean_object* v_h_238_, lean_object* v_fm_239_){
_start:
{
lean_object* v___x_240_; 
v___x_240_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_237_, v_fm_239_);
return v___x_240_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_fm_elim___boxed(lean_object* v_H_241_, lean_object* v_S_242_, lean_object* v_d_243_, lean_object* v_T_244_, lean_object* v_motive_245_, lean_object* v_t_246_, lean_object* v_h_247_, lean_object* v_fm_248_){
_start:
{
lean_object* v_res_249_; 
v_res_249_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_fm_elim(v_H_241_, v_S_242_, v_d_243_, v_T_244_, v_motive_245_, v_t_246_, v_h_247_, v_fm_248_);
lean_dec(v_T_244_);
lean_dec(v_d_243_);
lean_dec(v_S_242_);
lean_dec(v_H_241_);
return v_res_249_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_yy_elim___redArg(lean_object* v_t_250_, lean_object* v_yy_251_){
_start:
{
lean_object* v___x_252_; 
v___x_252_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_250_, v_yy_251_);
return v___x_252_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_yy_elim(lean_object* v_H_253_, lean_object* v_S_254_, lean_object* v_d_255_, lean_object* v_T_256_, lean_object* v_motive_257_, lean_object* v_t_258_, lean_object* v_h_259_, lean_object* v_yy_260_){
_start:
{
lean_object* v___x_261_; 
v___x_261_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_258_, v_yy_260_);
return v___x_261_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_yy_elim___boxed(lean_object* v_H_262_, lean_object* v_S_263_, lean_object* v_d_264_, lean_object* v_T_265_, lean_object* v_motive_266_, lean_object* v_t_267_, lean_object* v_h_268_, lean_object* v_yy_269_){
_start:
{
lean_object* v_res_270_; 
v_res_270_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_yy_elim(v_H_262_, v_S_263_, v_d_264_, v_T_265_, v_motive_266_, v_t_267_, v_h_268_, v_yy_269_);
lean_dec(v_T_265_);
lean_dec(v_d_264_);
lean_dec(v_S_263_);
lean_dec(v_H_262_);
return v_res_270_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_bo_elim___redArg(lean_object* v_t_271_, lean_object* v_bo_272_){
_start:
{
lean_object* v___x_273_; 
v___x_273_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_271_, v_bo_272_);
return v___x_273_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_bo_elim(lean_object* v_H_274_, lean_object* v_S_275_, lean_object* v_d_276_, lean_object* v_T_277_, lean_object* v_motive_278_, lean_object* v_t_279_, lean_object* v_h_280_, lean_object* v_bo_281_){
_start:
{
lean_object* v___x_282_; 
v___x_282_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_279_, v_bo_281_);
return v___x_282_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_bo_elim___boxed(lean_object* v_H_283_, lean_object* v_S_284_, lean_object* v_d_285_, lean_object* v_T_286_, lean_object* v_motive_287_, lean_object* v_t_288_, lean_object* v_h_289_, lean_object* v_bo_290_){
_start:
{
lean_object* v_res_291_; 
v_res_291_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_bo_elim(v_H_283_, v_S_284_, v_d_285_, v_T_286_, v_motive_287_, v_t_288_, v_h_289_, v_bo_290_);
lean_dec(v_T_286_);
lean_dec(v_d_285_);
lean_dec(v_S_284_);
lean_dec(v_H_283_);
return v_res_291_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_dp_elim___redArg(lean_object* v_t_292_, lean_object* v_dp_293_){
_start:
{
lean_object* v___x_294_; 
v___x_294_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_292_, v_dp_293_);
return v___x_294_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_dp_elim(lean_object* v_H_295_, lean_object* v_S_296_, lean_object* v_d_297_, lean_object* v_T_298_, lean_object* v_motive_299_, lean_object* v_t_300_, lean_object* v_h_301_, lean_object* v_dp_302_){
_start:
{
lean_object* v___x_303_; 
v___x_303_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_300_, v_dp_302_);
return v___x_303_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_dp_elim___boxed(lean_object* v_H_304_, lean_object* v_S_305_, lean_object* v_d_306_, lean_object* v_T_307_, lean_object* v_motive_308_, lean_object* v_t_309_, lean_object* v_h_310_, lean_object* v_dp_311_){
_start:
{
lean_object* v_res_312_; 
v_res_312_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_dp_elim(v_H_304_, v_S_305_, v_d_306_, v_T_307_, v_motive_308_, v_t_309_, v_h_310_, v_dp_311_);
lean_dec(v_T_307_);
lean_dec(v_d_306_);
lean_dec(v_S_305_);
lean_dec(v_H_304_);
return v_res_312_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_bz_elim___redArg(lean_object* v_t_313_, lean_object* v_bz_314_){
_start:
{
lean_object* v___x_315_; 
v___x_315_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_313_, v_bz_314_);
return v___x_315_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_bz_elim(lean_object* v_H_316_, lean_object* v_S_317_, lean_object* v_d_318_, lean_object* v_T_319_, lean_object* v_motive_320_, lean_object* v_t_321_, lean_object* v_h_322_, lean_object* v_bz_323_){
_start:
{
lean_object* v___x_324_; 
v___x_324_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_321_, v_bz_323_);
return v___x_324_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_bz_elim___boxed(lean_object* v_H_325_, lean_object* v_S_326_, lean_object* v_d_327_, lean_object* v_T_328_, lean_object* v_motive_329_, lean_object* v_t_330_, lean_object* v_h_331_, lean_object* v_bz_332_){
_start:
{
lean_object* v_res_333_; 
v_res_333_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_bz_elim(v_H_325_, v_S_326_, v_d_327_, v_T_328_, v_motive_329_, v_t_330_, v_h_331_, v_bz_332_);
lean_dec(v_T_328_);
lean_dec(v_d_327_);
lean_dec(v_S_326_);
lean_dec(v_H_325_);
return v_res_333_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_zz_elim___redArg(lean_object* v_t_334_, lean_object* v_zz_335_){
_start:
{
lean_object* v___x_336_; 
v___x_336_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_334_, v_zz_335_);
return v___x_336_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_zz_elim(lean_object* v_H_337_, lean_object* v_S_338_, lean_object* v_d_339_, lean_object* v_T_340_, lean_object* v_motive_341_, lean_object* v_t_342_, lean_object* v_h_343_, lean_object* v_zz_344_){
_start:
{
lean_object* v___x_345_; 
v___x_345_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorElim___redArg(v_t_342_, v_zz_344_);
return v___x_345_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_zz_elim___boxed(lean_object* v_H_346_, lean_object* v_S_347_, lean_object* v_d_348_, lean_object* v_T_349_, lean_object* v_motive_350_, lean_object* v_t_351_, lean_object* v_h_352_, lean_object* v_zz_353_){
_start:
{
lean_object* v_res_354_; 
v_res_354_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_zz_elim(v_H_346_, v_S_347_, v_d_348_, v_T_349_, v_motive_350_, v_t_351_, v_h_352_, v_zz_353_);
lean_dec(v_T_349_);
lean_dec(v_d_348_);
lean_dec(v_S_347_);
lean_dec(v_H_346_);
return v_res_354_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Heads_instDecidableEqTag_decEq___redArg(lean_object* v_x_355_, lean_object* v_x_356_){
_start:
{
lean_object* v___x_357_; lean_object* v___x_358_; uint8_t v___x_359_; 
v___x_357_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorIdx___redArg(v_x_355_);
v___x_358_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_ctorIdx___redArg(v_x_356_);
v___x_359_ = lean_nat_dec_eq(v___x_357_, v___x_358_);
lean_dec(v___x_358_);
lean_dec(v___x_357_);
if (v___x_359_ == 0)
{
return v___x_359_;
}
else
{
switch(lean_obj_tag(v_x_355_))
{
case 0:
{
lean_object* v_c_360_; lean_object* v_c_361_; uint8_t v___x_362_; 
v_c_360_ = lean_ctor_get(v_x_355_, 0);
v_c_361_ = lean_ctor_get(v_x_356_, 0);
v___x_362_ = lean_nat_dec_eq(v_c_360_, v_c_361_);
return v___x_362_;
}
case 1:
{
return v___x_359_;
}
case 5:
{
lean_object* v_h_363_; lean_object* v_t_364_; lean_object* v_r_365_; lean_object* v_p_x27_366_; lean_object* v_p_367_; lean_object* v_h_368_; lean_object* v_t_369_; lean_object* v_r_370_; lean_object* v_p_x27_371_; lean_object* v_p_372_; uint8_t v___x_373_; 
v_h_363_ = lean_ctor_get(v_x_355_, 0);
v_t_364_ = lean_ctor_get(v_x_355_, 1);
v_r_365_ = lean_ctor_get(v_x_355_, 2);
v_p_x27_366_ = lean_ctor_get(v_x_355_, 3);
v_p_367_ = lean_ctor_get(v_x_355_, 4);
v_h_368_ = lean_ctor_get(v_x_356_, 0);
v_t_369_ = lean_ctor_get(v_x_356_, 1);
v_r_370_ = lean_ctor_get(v_x_356_, 2);
v_p_x27_371_ = lean_ctor_get(v_x_356_, 3);
v_p_372_ = lean_ctor_get(v_x_356_, 4);
v___x_373_ = lean_nat_dec_eq(v_h_363_, v_h_368_);
if (v___x_373_ == 0)
{
return v___x_373_;
}
else
{
uint8_t v___x_374_; 
v___x_374_ = lean_nat_dec_eq(v_t_364_, v_t_369_);
if (v___x_374_ == 0)
{
return v___x_374_;
}
else
{
uint8_t v___x_375_; 
v___x_375_ = lean_nat_dec_eq(v_r_365_, v_r_370_);
if (v___x_375_ == 0)
{
return v___x_375_;
}
else
{
uint8_t v___x_376_; 
v___x_376_ = lean_nat_dec_eq(v_p_x27_366_, v_p_x27_371_);
if (v___x_376_ == 0)
{
return v___x_376_;
}
else
{
uint8_t v___x_377_; 
v___x_377_ = lean_nat_dec_eq(v_p_367_, v_p_372_);
return v___x_377_;
}
}
}
}
}
case 6:
{
lean_object* v_h_378_; lean_object* v_t_379_; lean_object* v_p_380_; lean_object* v_h_381_; lean_object* v_t_382_; lean_object* v_p_383_; uint8_t v___x_384_; 
v_h_378_ = lean_ctor_get(v_x_355_, 0);
v_t_379_ = lean_ctor_get(v_x_355_, 1);
v_p_380_ = lean_ctor_get(v_x_355_, 2);
v_h_381_ = lean_ctor_get(v_x_356_, 0);
v_t_382_ = lean_ctor_get(v_x_356_, 1);
v_p_383_ = lean_ctor_get(v_x_356_, 2);
v___x_384_ = lean_nat_dec_eq(v_h_378_, v_h_381_);
if (v___x_384_ == 0)
{
return v___x_384_;
}
else
{
uint8_t v___x_385_; 
v___x_385_ = lean_nat_dec_eq(v_t_379_, v_t_382_);
if (v___x_385_ == 0)
{
return v___x_385_;
}
else
{
uint8_t v___x_386_; 
v___x_386_ = lean_nat_dec_eq(v_p_380_, v_p_383_);
return v___x_386_;
}
}
}
case 7:
{
lean_object* v_t_387_; lean_object* v_p_388_; lean_object* v_t_389_; lean_object* v_p_390_; uint8_t v___x_391_; 
v_t_387_ = lean_ctor_get(v_x_355_, 0);
v_p_388_ = lean_ctor_get(v_x_355_, 1);
v_t_389_ = lean_ctor_get(v_x_356_, 0);
v_p_390_ = lean_ctor_get(v_x_356_, 1);
v___x_391_ = lean_nat_dec_eq(v_t_387_, v_t_389_);
if (v___x_391_ == 0)
{
return v___x_391_;
}
else
{
uint8_t v___x_392_; 
v___x_392_ = lean_nat_dec_eq(v_p_388_, v_p_390_);
return v___x_392_;
}
}
case 9:
{
lean_object* v_h_393_; lean_object* v_t_394_; lean_object* v_p_395_; lean_object* v_h_396_; lean_object* v_t_397_; lean_object* v_p_398_; uint8_t v___x_399_; 
v_h_393_ = lean_ctor_get(v_x_355_, 0);
v_t_394_ = lean_ctor_get(v_x_355_, 1);
v_p_395_ = lean_ctor_get(v_x_355_, 2);
v_h_396_ = lean_ctor_get(v_x_356_, 0);
v_t_397_ = lean_ctor_get(v_x_356_, 1);
v_p_398_ = lean_ctor_get(v_x_356_, 2);
v___x_399_ = lean_nat_dec_eq(v_h_393_, v_h_396_);
if (v___x_399_ == 0)
{
return v___x_399_;
}
else
{
uint8_t v___x_400_; 
v___x_400_ = lean_nat_dec_eq(v_t_394_, v_t_397_);
if (v___x_400_ == 0)
{
return v___x_400_;
}
else
{
uint8_t v___x_401_; 
v___x_401_ = lean_nat_dec_eq(v_p_395_, v_p_398_);
return v___x_401_;
}
}
}
case 12:
{
lean_object* v_k_402_; lean_object* v_h_403_; lean_object* v_t_404_; lean_object* v_r_405_; lean_object* v_p_x27_406_; lean_object* v_p_407_; lean_object* v_k_408_; lean_object* v_h_409_; lean_object* v_t_410_; lean_object* v_r_411_; lean_object* v_p_x27_412_; lean_object* v_p_413_; uint8_t v___x_414_; 
v_k_402_ = lean_ctor_get(v_x_355_, 0);
v_h_403_ = lean_ctor_get(v_x_355_, 1);
v_t_404_ = lean_ctor_get(v_x_355_, 2);
v_r_405_ = lean_ctor_get(v_x_355_, 3);
v_p_x27_406_ = lean_ctor_get(v_x_355_, 4);
v_p_407_ = lean_ctor_get(v_x_355_, 5);
v_k_408_ = lean_ctor_get(v_x_356_, 0);
v_h_409_ = lean_ctor_get(v_x_356_, 1);
v_t_410_ = lean_ctor_get(v_x_356_, 2);
v_r_411_ = lean_ctor_get(v_x_356_, 3);
v_p_x27_412_ = lean_ctor_get(v_x_356_, 4);
v_p_413_ = lean_ctor_get(v_x_356_, 5);
v___x_414_ = lean_nat_dec_eq(v_k_402_, v_k_408_);
if (v___x_414_ == 0)
{
return v___x_414_;
}
else
{
uint8_t v___x_415_; 
v___x_415_ = lean_nat_dec_eq(v_h_403_, v_h_409_);
if (v___x_415_ == 0)
{
return v___x_415_;
}
else
{
uint8_t v___x_416_; 
v___x_416_ = lean_nat_dec_eq(v_t_404_, v_t_410_);
if (v___x_416_ == 0)
{
return v___x_416_;
}
else
{
uint8_t v___x_417_; 
v___x_417_ = lean_nat_dec_eq(v_r_405_, v_r_411_);
if (v___x_417_ == 0)
{
return v___x_417_;
}
else
{
uint8_t v___x_418_; 
v___x_418_ = lean_nat_dec_eq(v_p_x27_406_, v_p_x27_412_);
if (v___x_418_ == 0)
{
return v___x_418_;
}
else
{
uint8_t v___x_419_; 
v___x_419_ = lean_nat_dec_eq(v_p_407_, v_p_413_);
return v___x_419_;
}
}
}
}
}
}
default: 
{
lean_object* v_k_420_; lean_object* v_h_421_; lean_object* v_t_422_; lean_object* v_p_423_; lean_object* v_k_424_; lean_object* v_h_425_; lean_object* v_t_426_; lean_object* v_p_427_; uint8_t v___x_428_; 
v_k_420_ = lean_ctor_get(v_x_355_, 0);
v_h_421_ = lean_ctor_get(v_x_355_, 1);
v_t_422_ = lean_ctor_get(v_x_355_, 2);
v_p_423_ = lean_ctor_get(v_x_355_, 3);
v_k_424_ = lean_ctor_get(v_x_356_, 0);
v_h_425_ = lean_ctor_get(v_x_356_, 1);
v_t_426_ = lean_ctor_get(v_x_356_, 2);
v_p_427_ = lean_ctor_get(v_x_356_, 3);
v___x_428_ = lean_nat_dec_eq(v_k_420_, v_k_424_);
if (v___x_428_ == 0)
{
return v___x_428_;
}
else
{
uint8_t v___x_429_; 
v___x_429_ = lean_nat_dec_eq(v_h_421_, v_h_425_);
if (v___x_429_ == 0)
{
return v___x_429_;
}
else
{
uint8_t v___x_430_; 
v___x_430_ = lean_nat_dec_eq(v_t_422_, v_t_426_);
if (v___x_430_ == 0)
{
return v___x_430_;
}
else
{
uint8_t v___x_431_; 
v___x_431_ = lean_nat_dec_eq(v_p_423_, v_p_427_);
return v___x_431_;
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instDecidableEqTag_decEq___redArg___boxed(lean_object* v_x_432_, lean_object* v_x_433_){
_start:
{
uint8_t v_res_434_; lean_object* v_r_435_; 
v_res_434_ = lp_TensorEngine_TensorEngine_Programs_Heads_instDecidableEqTag_decEq___redArg(v_x_432_, v_x_433_);
lean_dec(v_x_433_);
lean_dec(v_x_432_);
v_r_435_ = lean_box(v_res_434_);
return v_r_435_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Heads_instDecidableEqTag_decEq(lean_object* v_H_436_, lean_object* v_S_437_, lean_object* v_d_438_, lean_object* v_T_439_, lean_object* v_x_440_, lean_object* v_x_441_){
_start:
{
uint8_t v___x_442_; 
v___x_442_ = lp_TensorEngine_TensorEngine_Programs_Heads_instDecidableEqTag_decEq___redArg(v_x_440_, v_x_441_);
return v___x_442_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instDecidableEqTag_decEq___boxed(lean_object* v_H_443_, lean_object* v_S_444_, lean_object* v_d_445_, lean_object* v_T_446_, lean_object* v_x_447_, lean_object* v_x_448_){
_start:
{
uint8_t v_res_449_; lean_object* v_r_450_; 
v_res_449_ = lp_TensorEngine_TensorEngine_Programs_Heads_instDecidableEqTag_decEq(v_H_443_, v_S_444_, v_d_445_, v_T_446_, v_x_447_, v_x_448_);
lean_dec(v_x_448_);
lean_dec(v_x_447_);
lean_dec(v_T_446_);
lean_dec(v_d_445_);
lean_dec(v_S_444_);
lean_dec(v_H_443_);
v_r_450_ = lean_box(v_res_449_);
return v_r_450_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Heads_instDecidableEqTag___redArg(lean_object* v_x_451_, lean_object* v_x_452_){
_start:
{
uint8_t v___x_453_; 
v___x_453_ = lp_TensorEngine_TensorEngine_Programs_Heads_instDecidableEqTag_decEq___redArg(v_x_451_, v_x_452_);
return v___x_453_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instDecidableEqTag___redArg___boxed(lean_object* v_x_454_, lean_object* v_x_455_){
_start:
{
uint8_t v_res_456_; lean_object* v_r_457_; 
v_res_456_ = lp_TensorEngine_TensorEngine_Programs_Heads_instDecidableEqTag___redArg(v_x_454_, v_x_455_);
lean_dec(v_x_455_);
lean_dec(v_x_454_);
v_r_457_ = lean_box(v_res_456_);
return v_r_457_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Heads_instDecidableEqTag(lean_object* v_H_458_, lean_object* v_S_459_, lean_object* v_d_460_, lean_object* v_T_461_, lean_object* v_x_462_, lean_object* v_x_463_){
_start:
{
uint8_t v___x_464_; 
v___x_464_ = lp_TensorEngine_TensorEngine_Programs_Heads_instDecidableEqTag_decEq___redArg(v_x_462_, v_x_463_);
return v___x_464_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instDecidableEqTag___boxed(lean_object* v_H_465_, lean_object* v_S_466_, lean_object* v_d_467_, lean_object* v_T_468_, lean_object* v_x_469_, lean_object* v_x_470_){
_start:
{
uint8_t v_res_471_; lean_object* v_r_472_; 
v_res_471_ = lp_TensorEngine_TensorEngine_Programs_Heads_instDecidableEqTag(v_H_465_, v_S_466_, v_d_467_, v_T_468_, v_x_469_, v_x_470_);
lean_dec(v_x_470_);
lean_dec(v_x_469_);
lean_dec(v_T_468_);
lean_dec(v_d_467_);
lean_dec(v_S_466_);
lean_dec(v_H_465_);
v_r_472_ = lean_box(v_res_471_);
return v_r_472_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___lam__0(lean_object* v_x_473_){
_start:
{
if (lean_obj_tag(v_x_473_) == 0)
{
lean_object* v_val_474_; lean_object* v___x_476_; uint8_t v_isShared_477_; uint8_t v_isSharedCheck_481_; 
v_val_474_ = lean_ctor_get(v_x_473_, 0);
v_isSharedCheck_481_ = !lean_is_exclusive(v_x_473_);
if (v_isSharedCheck_481_ == 0)
{
v___x_476_ = v_x_473_;
v_isShared_477_ = v_isSharedCheck_481_;
goto v_resetjp_475_;
}
else
{
lean_inc(v_val_474_);
lean_dec(v_x_473_);
v___x_476_ = lean_box(0);
v_isShared_477_ = v_isSharedCheck_481_;
goto v_resetjp_475_;
}
v_resetjp_475_:
{
lean_object* v___x_479_; 
if (v_isShared_477_ == 0)
{
v___x_479_ = v___x_476_;
goto v_reusejp_478_;
}
else
{
lean_object* v_reuseFailAlloc_480_; 
v_reuseFailAlloc_480_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_480_, 0, v_val_474_);
v___x_479_ = v_reuseFailAlloc_480_;
goto v_reusejp_478_;
}
v_reusejp_478_:
{
return v___x_479_;
}
}
}
else
{
lean_object* v_val_482_; 
v_val_482_ = lean_ctor_get(v_x_473_, 0);
lean_inc(v_val_482_);
lean_dec_ref_known(v_x_473_, 1);
if (lean_obj_tag(v_val_482_) == 0)
{
lean_object* v___x_483_; 
lean_dec_ref_known(v_val_482_, 1);
v___x_483_ = lean_box(1);
return v___x_483_;
}
else
{
lean_object* v_val_484_; 
v_val_484_ = lean_ctor_get(v_val_482_, 0);
lean_inc(v_val_484_);
lean_dec_ref_known(v_val_482_, 1);
if (lean_obj_tag(v_val_484_) == 0)
{
lean_object* v_val_485_; lean_object* v_snd_486_; lean_object* v_snd_487_; lean_object* v_fst_488_; lean_object* v_fst_489_; lean_object* v_fst_490_; lean_object* v_snd_491_; lean_object* v___x_492_; 
v_val_485_ = lean_ctor_get(v_val_484_, 0);
lean_inc(v_val_485_);
lean_dec_ref_known(v_val_484_, 1);
v_snd_486_ = lean_ctor_get(v_val_485_, 1);
lean_inc(v_snd_486_);
v_snd_487_ = lean_ctor_get(v_snd_486_, 1);
lean_inc(v_snd_487_);
v_fst_488_ = lean_ctor_get(v_val_485_, 0);
lean_inc(v_fst_488_);
lean_dec(v_val_485_);
v_fst_489_ = lean_ctor_get(v_snd_486_, 0);
lean_inc(v_fst_489_);
lean_dec(v_snd_486_);
v_fst_490_ = lean_ctor_get(v_snd_487_, 0);
lean_inc(v_fst_490_);
v_snd_491_ = lean_ctor_get(v_snd_487_, 1);
lean_inc(v_snd_491_);
lean_dec(v_snd_487_);
v___x_492_ = lean_alloc_ctor(2, 4, 0);
lean_ctor_set(v___x_492_, 0, v_fst_488_);
lean_ctor_set(v___x_492_, 1, v_fst_489_);
lean_ctor_set(v___x_492_, 2, v_fst_490_);
lean_ctor_set(v___x_492_, 3, v_snd_491_);
return v___x_492_;
}
else
{
lean_object* v_val_493_; 
v_val_493_ = lean_ctor_get(v_val_484_, 0);
lean_inc(v_val_493_);
lean_dec_ref_known(v_val_484_, 1);
if (lean_obj_tag(v_val_493_) == 0)
{
lean_object* v_val_494_; lean_object* v_snd_495_; lean_object* v_snd_496_; lean_object* v_fst_497_; lean_object* v_fst_498_; lean_object* v_fst_499_; lean_object* v_snd_500_; lean_object* v___x_501_; 
v_val_494_ = lean_ctor_get(v_val_493_, 0);
lean_inc(v_val_494_);
lean_dec_ref_known(v_val_493_, 1);
v_snd_495_ = lean_ctor_get(v_val_494_, 1);
lean_inc(v_snd_495_);
v_snd_496_ = lean_ctor_get(v_snd_495_, 1);
lean_inc(v_snd_496_);
v_fst_497_ = lean_ctor_get(v_val_494_, 0);
lean_inc(v_fst_497_);
lean_dec(v_val_494_);
v_fst_498_ = lean_ctor_get(v_snd_495_, 0);
lean_inc(v_fst_498_);
lean_dec(v_snd_495_);
v_fst_499_ = lean_ctor_get(v_snd_496_, 0);
lean_inc(v_fst_499_);
v_snd_500_ = lean_ctor_get(v_snd_496_, 1);
lean_inc(v_snd_500_);
lean_dec(v_snd_496_);
v___x_501_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_501_, 0, v_fst_497_);
lean_ctor_set(v___x_501_, 1, v_fst_498_);
lean_ctor_set(v___x_501_, 2, v_fst_499_);
lean_ctor_set(v___x_501_, 3, v_snd_500_);
return v___x_501_;
}
else
{
lean_object* v_val_502_; 
v_val_502_ = lean_ctor_get(v_val_493_, 0);
lean_inc(v_val_502_);
lean_dec_ref_known(v_val_493_, 1);
if (lean_obj_tag(v_val_502_) == 0)
{
lean_object* v_val_503_; lean_object* v_snd_504_; lean_object* v_snd_505_; lean_object* v_fst_506_; lean_object* v_fst_507_; lean_object* v_fst_508_; lean_object* v_snd_509_; lean_object* v___x_510_; 
v_val_503_ = lean_ctor_get(v_val_502_, 0);
lean_inc(v_val_503_);
lean_dec_ref_known(v_val_502_, 1);
v_snd_504_ = lean_ctor_get(v_val_503_, 1);
lean_inc(v_snd_504_);
v_snd_505_ = lean_ctor_get(v_snd_504_, 1);
lean_inc(v_snd_505_);
v_fst_506_ = lean_ctor_get(v_val_503_, 0);
lean_inc(v_fst_506_);
lean_dec(v_val_503_);
v_fst_507_ = lean_ctor_get(v_snd_504_, 0);
lean_inc(v_fst_507_);
lean_dec(v_snd_504_);
v_fst_508_ = lean_ctor_get(v_snd_505_, 0);
lean_inc(v_fst_508_);
v_snd_509_ = lean_ctor_get(v_snd_505_, 1);
lean_inc(v_snd_509_);
lean_dec(v_snd_505_);
v___x_510_ = lean_alloc_ctor(4, 4, 0);
lean_ctor_set(v___x_510_, 0, v_fst_506_);
lean_ctor_set(v___x_510_, 1, v_fst_507_);
lean_ctor_set(v___x_510_, 2, v_fst_508_);
lean_ctor_set(v___x_510_, 3, v_snd_509_);
return v___x_510_;
}
else
{
lean_object* v_val_511_; 
v_val_511_ = lean_ctor_get(v_val_502_, 0);
lean_inc(v_val_511_);
lean_dec_ref_known(v_val_502_, 1);
if (lean_obj_tag(v_val_511_) == 0)
{
lean_object* v_val_512_; lean_object* v_snd_513_; lean_object* v_snd_514_; lean_object* v_snd_515_; lean_object* v_fst_516_; lean_object* v_fst_517_; lean_object* v_fst_518_; lean_object* v_fst_519_; lean_object* v_snd_520_; lean_object* v___x_521_; 
v_val_512_ = lean_ctor_get(v_val_511_, 0);
lean_inc(v_val_512_);
lean_dec_ref_known(v_val_511_, 1);
v_snd_513_ = lean_ctor_get(v_val_512_, 1);
lean_inc(v_snd_513_);
v_snd_514_ = lean_ctor_get(v_snd_513_, 1);
lean_inc(v_snd_514_);
v_snd_515_ = lean_ctor_get(v_snd_514_, 1);
lean_inc(v_snd_515_);
v_fst_516_ = lean_ctor_get(v_val_512_, 0);
lean_inc(v_fst_516_);
lean_dec(v_val_512_);
v_fst_517_ = lean_ctor_get(v_snd_513_, 0);
lean_inc(v_fst_517_);
lean_dec(v_snd_513_);
v_fst_518_ = lean_ctor_get(v_snd_514_, 0);
lean_inc(v_fst_518_);
lean_dec(v_snd_514_);
v_fst_519_ = lean_ctor_get(v_snd_515_, 0);
lean_inc(v_fst_519_);
v_snd_520_ = lean_ctor_get(v_snd_515_, 1);
lean_inc(v_snd_520_);
lean_dec(v_snd_515_);
v___x_521_ = lean_alloc_ctor(5, 5, 0);
lean_ctor_set(v___x_521_, 0, v_fst_516_);
lean_ctor_set(v___x_521_, 1, v_fst_517_);
lean_ctor_set(v___x_521_, 2, v_fst_518_);
lean_ctor_set(v___x_521_, 3, v_fst_519_);
lean_ctor_set(v___x_521_, 4, v_snd_520_);
return v___x_521_;
}
else
{
lean_object* v_val_522_; 
v_val_522_ = lean_ctor_get(v_val_511_, 0);
lean_inc(v_val_522_);
lean_dec_ref_known(v_val_511_, 1);
if (lean_obj_tag(v_val_522_) == 0)
{
lean_object* v_val_523_; lean_object* v_snd_524_; lean_object* v_fst_525_; lean_object* v_fst_526_; lean_object* v_snd_527_; lean_object* v___x_528_; 
v_val_523_ = lean_ctor_get(v_val_522_, 0);
lean_inc(v_val_523_);
lean_dec_ref_known(v_val_522_, 1);
v_snd_524_ = lean_ctor_get(v_val_523_, 1);
lean_inc(v_snd_524_);
v_fst_525_ = lean_ctor_get(v_val_523_, 0);
lean_inc(v_fst_525_);
lean_dec(v_val_523_);
v_fst_526_ = lean_ctor_get(v_snd_524_, 0);
lean_inc(v_fst_526_);
v_snd_527_ = lean_ctor_get(v_snd_524_, 1);
lean_inc(v_snd_527_);
lean_dec(v_snd_524_);
v___x_528_ = lean_alloc_ctor(6, 3, 0);
lean_ctor_set(v___x_528_, 0, v_fst_525_);
lean_ctor_set(v___x_528_, 1, v_fst_526_);
lean_ctor_set(v___x_528_, 2, v_snd_527_);
return v___x_528_;
}
else
{
lean_object* v_val_529_; 
v_val_529_ = lean_ctor_get(v_val_522_, 0);
lean_inc(v_val_529_);
lean_dec_ref_known(v_val_522_, 1);
if (lean_obj_tag(v_val_529_) == 0)
{
lean_object* v_val_530_; lean_object* v_fst_531_; lean_object* v_snd_532_; lean_object* v___x_534_; uint8_t v_isShared_535_; uint8_t v_isSharedCheck_539_; 
v_val_530_ = lean_ctor_get(v_val_529_, 0);
lean_inc(v_val_530_);
lean_dec_ref_known(v_val_529_, 1);
v_fst_531_ = lean_ctor_get(v_val_530_, 0);
v_snd_532_ = lean_ctor_get(v_val_530_, 1);
v_isSharedCheck_539_ = !lean_is_exclusive(v_val_530_);
if (v_isSharedCheck_539_ == 0)
{
v___x_534_ = v_val_530_;
v_isShared_535_ = v_isSharedCheck_539_;
goto v_resetjp_533_;
}
else
{
lean_inc(v_snd_532_);
lean_inc(v_fst_531_);
lean_dec(v_val_530_);
v___x_534_ = lean_box(0);
v_isShared_535_ = v_isSharedCheck_539_;
goto v_resetjp_533_;
}
v_resetjp_533_:
{
lean_object* v___x_537_; 
if (v_isShared_535_ == 0)
{
lean_ctor_set_tag(v___x_534_, 7);
v___x_537_ = v___x_534_;
goto v_reusejp_536_;
}
else
{
lean_object* v_reuseFailAlloc_538_; 
v_reuseFailAlloc_538_ = lean_alloc_ctor(7, 2, 0);
lean_ctor_set(v_reuseFailAlloc_538_, 0, v_fst_531_);
lean_ctor_set(v_reuseFailAlloc_538_, 1, v_snd_532_);
v___x_537_ = v_reuseFailAlloc_538_;
goto v_reusejp_536_;
}
v_reusejp_536_:
{
return v___x_537_;
}
}
}
else
{
lean_object* v_val_540_; 
v_val_540_ = lean_ctor_get(v_val_529_, 0);
lean_inc(v_val_540_);
lean_dec_ref_known(v_val_529_, 1);
if (lean_obj_tag(v_val_540_) == 0)
{
lean_object* v_val_541_; lean_object* v_snd_542_; lean_object* v_snd_543_; lean_object* v_fst_544_; lean_object* v_fst_545_; lean_object* v_fst_546_; lean_object* v_snd_547_; lean_object* v___x_548_; 
v_val_541_ = lean_ctor_get(v_val_540_, 0);
lean_inc(v_val_541_);
lean_dec_ref_known(v_val_540_, 1);
v_snd_542_ = lean_ctor_get(v_val_541_, 1);
lean_inc(v_snd_542_);
v_snd_543_ = lean_ctor_get(v_snd_542_, 1);
lean_inc(v_snd_543_);
v_fst_544_ = lean_ctor_get(v_val_541_, 0);
lean_inc(v_fst_544_);
lean_dec(v_val_541_);
v_fst_545_ = lean_ctor_get(v_snd_542_, 0);
lean_inc(v_fst_545_);
lean_dec(v_snd_542_);
v_fst_546_ = lean_ctor_get(v_snd_543_, 0);
lean_inc(v_fst_546_);
v_snd_547_ = lean_ctor_get(v_snd_543_, 1);
lean_inc(v_snd_547_);
lean_dec(v_snd_543_);
v___x_548_ = lean_alloc_ctor(8, 4, 0);
lean_ctor_set(v___x_548_, 0, v_fst_544_);
lean_ctor_set(v___x_548_, 1, v_fst_545_);
lean_ctor_set(v___x_548_, 2, v_fst_546_);
lean_ctor_set(v___x_548_, 3, v_snd_547_);
return v___x_548_;
}
else
{
lean_object* v_val_549_; 
v_val_549_ = lean_ctor_get(v_val_540_, 0);
lean_inc(v_val_549_);
lean_dec_ref_known(v_val_540_, 1);
if (lean_obj_tag(v_val_549_) == 0)
{
lean_object* v_val_550_; lean_object* v_snd_551_; lean_object* v_fst_552_; lean_object* v_fst_553_; lean_object* v_snd_554_; lean_object* v___x_555_; 
v_val_550_ = lean_ctor_get(v_val_549_, 0);
lean_inc(v_val_550_);
lean_dec_ref_known(v_val_549_, 1);
v_snd_551_ = lean_ctor_get(v_val_550_, 1);
lean_inc(v_snd_551_);
v_fst_552_ = lean_ctor_get(v_val_550_, 0);
lean_inc(v_fst_552_);
lean_dec(v_val_550_);
v_fst_553_ = lean_ctor_get(v_snd_551_, 0);
lean_inc(v_fst_553_);
v_snd_554_ = lean_ctor_get(v_snd_551_, 1);
lean_inc(v_snd_554_);
lean_dec(v_snd_551_);
v___x_555_ = lean_alloc_ctor(9, 3, 0);
lean_ctor_set(v___x_555_, 0, v_fst_552_);
lean_ctor_set(v___x_555_, 1, v_fst_553_);
lean_ctor_set(v___x_555_, 2, v_snd_554_);
return v___x_555_;
}
else
{
lean_object* v_val_556_; 
v_val_556_ = lean_ctor_get(v_val_549_, 0);
lean_inc(v_val_556_);
lean_dec_ref_known(v_val_549_, 1);
if (lean_obj_tag(v_val_556_) == 0)
{
lean_object* v_val_557_; lean_object* v_snd_558_; lean_object* v_snd_559_; lean_object* v_fst_560_; lean_object* v_fst_561_; lean_object* v_fst_562_; lean_object* v_snd_563_; lean_object* v___x_564_; 
v_val_557_ = lean_ctor_get(v_val_556_, 0);
lean_inc(v_val_557_);
lean_dec_ref_known(v_val_556_, 1);
v_snd_558_ = lean_ctor_get(v_val_557_, 1);
lean_inc(v_snd_558_);
v_snd_559_ = lean_ctor_get(v_snd_558_, 1);
lean_inc(v_snd_559_);
v_fst_560_ = lean_ctor_get(v_val_557_, 0);
lean_inc(v_fst_560_);
lean_dec(v_val_557_);
v_fst_561_ = lean_ctor_get(v_snd_558_, 0);
lean_inc(v_fst_561_);
lean_dec(v_snd_558_);
v_fst_562_ = lean_ctor_get(v_snd_559_, 0);
lean_inc(v_fst_562_);
v_snd_563_ = lean_ctor_get(v_snd_559_, 1);
lean_inc(v_snd_563_);
lean_dec(v_snd_559_);
v___x_564_ = lean_alloc_ctor(10, 4, 0);
lean_ctor_set(v___x_564_, 0, v_fst_560_);
lean_ctor_set(v___x_564_, 1, v_fst_561_);
lean_ctor_set(v___x_564_, 2, v_fst_562_);
lean_ctor_set(v___x_564_, 3, v_snd_563_);
return v___x_564_;
}
else
{
lean_object* v_val_565_; 
v_val_565_ = lean_ctor_get(v_val_556_, 0);
lean_inc(v_val_565_);
lean_dec_ref_known(v_val_556_, 1);
if (lean_obj_tag(v_val_565_) == 0)
{
lean_object* v_val_566_; lean_object* v_snd_567_; lean_object* v_snd_568_; lean_object* v_fst_569_; lean_object* v_fst_570_; lean_object* v_fst_571_; lean_object* v_snd_572_; lean_object* v___x_573_; 
v_val_566_ = lean_ctor_get(v_val_565_, 0);
lean_inc(v_val_566_);
lean_dec_ref_known(v_val_565_, 1);
v_snd_567_ = lean_ctor_get(v_val_566_, 1);
lean_inc(v_snd_567_);
v_snd_568_ = lean_ctor_get(v_snd_567_, 1);
lean_inc(v_snd_568_);
v_fst_569_ = lean_ctor_get(v_val_566_, 0);
lean_inc(v_fst_569_);
lean_dec(v_val_566_);
v_fst_570_ = lean_ctor_get(v_snd_567_, 0);
lean_inc(v_fst_570_);
lean_dec(v_snd_567_);
v_fst_571_ = lean_ctor_get(v_snd_568_, 0);
lean_inc(v_fst_571_);
v_snd_572_ = lean_ctor_get(v_snd_568_, 1);
lean_inc(v_snd_572_);
lean_dec(v_snd_568_);
v___x_573_ = lean_alloc_ctor(11, 4, 0);
lean_ctor_set(v___x_573_, 0, v_fst_569_);
lean_ctor_set(v___x_573_, 1, v_fst_570_);
lean_ctor_set(v___x_573_, 2, v_fst_571_);
lean_ctor_set(v___x_573_, 3, v_snd_572_);
return v___x_573_;
}
else
{
lean_object* v_val_574_; lean_object* v_snd_575_; lean_object* v_snd_576_; lean_object* v_snd_577_; lean_object* v_snd_578_; lean_object* v_fst_579_; lean_object* v_fst_580_; lean_object* v_fst_581_; lean_object* v_fst_582_; lean_object* v_fst_583_; lean_object* v_snd_584_; lean_object* v___x_585_; 
v_val_574_ = lean_ctor_get(v_val_565_, 0);
lean_inc(v_val_574_);
lean_dec_ref_known(v_val_565_, 1);
v_snd_575_ = lean_ctor_get(v_val_574_, 1);
lean_inc(v_snd_575_);
v_snd_576_ = lean_ctor_get(v_snd_575_, 1);
lean_inc(v_snd_576_);
v_snd_577_ = lean_ctor_get(v_snd_576_, 1);
lean_inc(v_snd_577_);
v_snd_578_ = lean_ctor_get(v_snd_577_, 1);
lean_inc(v_snd_578_);
v_fst_579_ = lean_ctor_get(v_val_574_, 0);
lean_inc(v_fst_579_);
lean_dec(v_val_574_);
v_fst_580_ = lean_ctor_get(v_snd_575_, 0);
lean_inc(v_fst_580_);
lean_dec(v_snd_575_);
v_fst_581_ = lean_ctor_get(v_snd_576_, 0);
lean_inc(v_fst_581_);
lean_dec(v_snd_576_);
v_fst_582_ = lean_ctor_get(v_snd_577_, 0);
lean_inc(v_fst_582_);
lean_dec(v_snd_577_);
v_fst_583_ = lean_ctor_get(v_snd_578_, 0);
lean_inc(v_fst_583_);
v_snd_584_ = lean_ctor_get(v_snd_578_, 1);
lean_inc(v_snd_584_);
lean_dec(v_snd_578_);
v___x_585_ = lean_alloc_ctor(12, 6, 0);
lean_ctor_set(v___x_585_, 0, v_fst_579_);
lean_ctor_set(v___x_585_, 1, v_fst_580_);
lean_ctor_set(v___x_585_, 2, v_fst_581_);
lean_ctor_set(v___x_585_, 3, v_fst_582_);
lean_ctor_set(v___x_585_, 4, v_fst_583_);
lean_ctor_set(v___x_585_, 5, v_snd_584_);
return v___x_585_;
}
}
}
}
}
}
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___lam__1(lean_object* v_x_590_){
_start:
{
switch(lean_obj_tag(v_x_590_))
{
case 0:
{
lean_object* v_c_591_; lean_object* v___x_593_; uint8_t v_isShared_594_; uint8_t v_isSharedCheck_598_; 
v_c_591_ = lean_ctor_get(v_x_590_, 0);
v_isSharedCheck_598_ = !lean_is_exclusive(v_x_590_);
if (v_isSharedCheck_598_ == 0)
{
v___x_593_ = v_x_590_;
v_isShared_594_ = v_isSharedCheck_598_;
goto v_resetjp_592_;
}
else
{
lean_inc(v_c_591_);
lean_dec(v_x_590_);
v___x_593_ = lean_box(0);
v_isShared_594_ = v_isSharedCheck_598_;
goto v_resetjp_592_;
}
v_resetjp_592_:
{
lean_object* v___x_596_; 
if (v_isShared_594_ == 0)
{
v___x_596_ = v___x_593_;
goto v_reusejp_595_;
}
else
{
lean_object* v_reuseFailAlloc_597_; 
v_reuseFailAlloc_597_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_597_, 0, v_c_591_);
v___x_596_ = v_reuseFailAlloc_597_;
goto v_reusejp_595_;
}
v_reusejp_595_:
{
return v___x_596_;
}
}
}
case 1:
{
lean_object* v___x_599_; 
v___x_599_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___lam__1___closed__1));
return v___x_599_;
}
case 2:
{
lean_object* v_k_600_; lean_object* v_h_601_; lean_object* v_t_602_; lean_object* v_p_603_; lean_object* v___x_604_; lean_object* v___x_605_; lean_object* v___x_606_; lean_object* v___x_607_; lean_object* v___x_608_; lean_object* v___x_609_; 
v_k_600_ = lean_ctor_get(v_x_590_, 0);
lean_inc(v_k_600_);
v_h_601_ = lean_ctor_get(v_x_590_, 1);
lean_inc(v_h_601_);
v_t_602_ = lean_ctor_get(v_x_590_, 2);
lean_inc(v_t_602_);
v_p_603_ = lean_ctor_get(v_x_590_, 3);
lean_inc(v_p_603_);
lean_dec_ref_known(v_x_590_, 4);
v___x_604_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_604_, 0, v_t_602_);
lean_ctor_set(v___x_604_, 1, v_p_603_);
v___x_605_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_605_, 0, v_h_601_);
lean_ctor_set(v___x_605_, 1, v___x_604_);
v___x_606_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_606_, 0, v_k_600_);
lean_ctor_set(v___x_606_, 1, v___x_605_);
v___x_607_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_607_, 0, v___x_606_);
v___x_608_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_608_, 0, v___x_607_);
v___x_609_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_609_, 0, v___x_608_);
return v___x_609_;
}
case 3:
{
lean_object* v_t_610_; lean_object* v_r_611_; lean_object* v_p_x27_612_; lean_object* v_p_613_; lean_object* v___x_614_; lean_object* v___x_615_; lean_object* v___x_616_; lean_object* v___x_617_; lean_object* v___x_618_; lean_object* v___x_619_; lean_object* v___x_620_; 
v_t_610_ = lean_ctor_get(v_x_590_, 0);
lean_inc(v_t_610_);
v_r_611_ = lean_ctor_get(v_x_590_, 1);
lean_inc(v_r_611_);
v_p_x27_612_ = lean_ctor_get(v_x_590_, 2);
lean_inc(v_p_x27_612_);
v_p_613_ = lean_ctor_get(v_x_590_, 3);
lean_inc(v_p_613_);
lean_dec_ref_known(v_x_590_, 4);
v___x_614_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_614_, 0, v_p_x27_612_);
lean_ctor_set(v___x_614_, 1, v_p_613_);
v___x_615_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_615_, 0, v_r_611_);
lean_ctor_set(v___x_615_, 1, v___x_614_);
v___x_616_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_616_, 0, v_t_610_);
lean_ctor_set(v___x_616_, 1, v___x_615_);
v___x_617_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_617_, 0, v___x_616_);
v___x_618_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_618_, 0, v___x_617_);
v___x_619_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_619_, 0, v___x_618_);
v___x_620_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_620_, 0, v___x_619_);
return v___x_620_;
}
case 4:
{
lean_object* v_h_621_; lean_object* v_t_622_; lean_object* v_p_623_; lean_object* v_q_624_; lean_object* v___x_625_; lean_object* v___x_626_; lean_object* v___x_627_; lean_object* v___x_628_; lean_object* v___x_629_; lean_object* v___x_630_; lean_object* v___x_631_; lean_object* v___x_632_; 
v_h_621_ = lean_ctor_get(v_x_590_, 0);
lean_inc(v_h_621_);
v_t_622_ = lean_ctor_get(v_x_590_, 1);
lean_inc(v_t_622_);
v_p_623_ = lean_ctor_get(v_x_590_, 2);
lean_inc(v_p_623_);
v_q_624_ = lean_ctor_get(v_x_590_, 3);
lean_inc(v_q_624_);
lean_dec_ref_known(v_x_590_, 4);
v___x_625_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_625_, 0, v_p_623_);
lean_ctor_set(v___x_625_, 1, v_q_624_);
v___x_626_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_626_, 0, v_t_622_);
lean_ctor_set(v___x_626_, 1, v___x_625_);
v___x_627_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_627_, 0, v_h_621_);
lean_ctor_set(v___x_627_, 1, v___x_626_);
v___x_628_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_628_, 0, v___x_627_);
v___x_629_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_629_, 0, v___x_628_);
v___x_630_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_630_, 0, v___x_629_);
v___x_631_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_631_, 0, v___x_630_);
v___x_632_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_632_, 0, v___x_631_);
return v___x_632_;
}
case 5:
{
lean_object* v_h_633_; lean_object* v_t_634_; lean_object* v_r_635_; lean_object* v_p_x27_636_; lean_object* v_p_637_; lean_object* v___x_638_; lean_object* v___x_639_; lean_object* v___x_640_; lean_object* v___x_641_; lean_object* v___x_642_; lean_object* v___x_643_; lean_object* v___x_644_; lean_object* v___x_645_; lean_object* v___x_646_; lean_object* v___x_647_; 
v_h_633_ = lean_ctor_get(v_x_590_, 0);
lean_inc(v_h_633_);
v_t_634_ = lean_ctor_get(v_x_590_, 1);
lean_inc(v_t_634_);
v_r_635_ = lean_ctor_get(v_x_590_, 2);
lean_inc(v_r_635_);
v_p_x27_636_ = lean_ctor_get(v_x_590_, 3);
lean_inc(v_p_x27_636_);
v_p_637_ = lean_ctor_get(v_x_590_, 4);
lean_inc(v_p_637_);
lean_dec_ref_known(v_x_590_, 5);
v___x_638_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_638_, 0, v_p_x27_636_);
lean_ctor_set(v___x_638_, 1, v_p_637_);
v___x_639_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_639_, 0, v_r_635_);
lean_ctor_set(v___x_639_, 1, v___x_638_);
v___x_640_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_640_, 0, v_t_634_);
lean_ctor_set(v___x_640_, 1, v___x_639_);
v___x_641_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_641_, 0, v_h_633_);
lean_ctor_set(v___x_641_, 1, v___x_640_);
v___x_642_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_642_, 0, v___x_641_);
v___x_643_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_643_, 0, v___x_642_);
v___x_644_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_644_, 0, v___x_643_);
v___x_645_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_645_, 0, v___x_644_);
v___x_646_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_646_, 0, v___x_645_);
v___x_647_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_647_, 0, v___x_646_);
return v___x_647_;
}
case 6:
{
lean_object* v_h_648_; lean_object* v_t_649_; lean_object* v_p_650_; lean_object* v___x_651_; lean_object* v___x_652_; lean_object* v___x_653_; lean_object* v___x_654_; lean_object* v___x_655_; lean_object* v___x_656_; lean_object* v___x_657_; lean_object* v___x_658_; lean_object* v___x_659_; 
v_h_648_ = lean_ctor_get(v_x_590_, 0);
lean_inc(v_h_648_);
v_t_649_ = lean_ctor_get(v_x_590_, 1);
lean_inc(v_t_649_);
v_p_650_ = lean_ctor_get(v_x_590_, 2);
lean_inc(v_p_650_);
lean_dec_ref_known(v_x_590_, 3);
v___x_651_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_651_, 0, v_t_649_);
lean_ctor_set(v___x_651_, 1, v_p_650_);
v___x_652_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_652_, 0, v_h_648_);
lean_ctor_set(v___x_652_, 1, v___x_651_);
v___x_653_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_653_, 0, v___x_652_);
v___x_654_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_654_, 0, v___x_653_);
v___x_655_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_655_, 0, v___x_654_);
v___x_656_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_656_, 0, v___x_655_);
v___x_657_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_657_, 0, v___x_656_);
v___x_658_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_658_, 0, v___x_657_);
v___x_659_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_659_, 0, v___x_658_);
return v___x_659_;
}
case 7:
{
lean_object* v_t_660_; lean_object* v_p_661_; lean_object* v___x_663_; uint8_t v_isShared_664_; uint8_t v_isSharedCheck_676_; 
v_t_660_ = lean_ctor_get(v_x_590_, 0);
v_p_661_ = lean_ctor_get(v_x_590_, 1);
v_isSharedCheck_676_ = !lean_is_exclusive(v_x_590_);
if (v_isSharedCheck_676_ == 0)
{
v___x_663_ = v_x_590_;
v_isShared_664_ = v_isSharedCheck_676_;
goto v_resetjp_662_;
}
else
{
lean_inc(v_p_661_);
lean_inc(v_t_660_);
lean_dec(v_x_590_);
v___x_663_ = lean_box(0);
v_isShared_664_ = v_isSharedCheck_676_;
goto v_resetjp_662_;
}
v_resetjp_662_:
{
lean_object* v___x_666_; 
if (v_isShared_664_ == 0)
{
lean_ctor_set_tag(v___x_663_, 0);
v___x_666_ = v___x_663_;
goto v_reusejp_665_;
}
else
{
lean_object* v_reuseFailAlloc_675_; 
v_reuseFailAlloc_675_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_675_, 0, v_t_660_);
lean_ctor_set(v_reuseFailAlloc_675_, 1, v_p_661_);
v___x_666_ = v_reuseFailAlloc_675_;
goto v_reusejp_665_;
}
v_reusejp_665_:
{
lean_object* v___x_667_; lean_object* v___x_668_; lean_object* v___x_669_; lean_object* v___x_670_; lean_object* v___x_671_; lean_object* v___x_672_; lean_object* v___x_673_; lean_object* v___x_674_; 
v___x_667_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_667_, 0, v___x_666_);
v___x_668_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_668_, 0, v___x_667_);
v___x_669_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_669_, 0, v___x_668_);
v___x_670_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_670_, 0, v___x_669_);
v___x_671_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_671_, 0, v___x_670_);
v___x_672_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_672_, 0, v___x_671_);
v___x_673_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_673_, 0, v___x_672_);
v___x_674_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_674_, 0, v___x_673_);
return v___x_674_;
}
}
}
case 8:
{
lean_object* v_t_677_; lean_object* v_r_678_; lean_object* v_p_x27_679_; lean_object* v_p_680_; lean_object* v___x_681_; lean_object* v___x_682_; lean_object* v___x_683_; lean_object* v___x_684_; lean_object* v___x_685_; lean_object* v___x_686_; lean_object* v___x_687_; lean_object* v___x_688_; lean_object* v___x_689_; lean_object* v___x_690_; lean_object* v___x_691_; lean_object* v___x_692_; 
v_t_677_ = lean_ctor_get(v_x_590_, 0);
lean_inc(v_t_677_);
v_r_678_ = lean_ctor_get(v_x_590_, 1);
lean_inc(v_r_678_);
v_p_x27_679_ = lean_ctor_get(v_x_590_, 2);
lean_inc(v_p_x27_679_);
v_p_680_ = lean_ctor_get(v_x_590_, 3);
lean_inc(v_p_680_);
lean_dec_ref_known(v_x_590_, 4);
v___x_681_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_681_, 0, v_p_x27_679_);
lean_ctor_set(v___x_681_, 1, v_p_680_);
v___x_682_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_682_, 0, v_r_678_);
lean_ctor_set(v___x_682_, 1, v___x_681_);
v___x_683_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_683_, 0, v_t_677_);
lean_ctor_set(v___x_683_, 1, v___x_682_);
v___x_684_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_684_, 0, v___x_683_);
v___x_685_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_685_, 0, v___x_684_);
v___x_686_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_686_, 0, v___x_685_);
v___x_687_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_687_, 0, v___x_686_);
v___x_688_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_688_, 0, v___x_687_);
v___x_689_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_689_, 0, v___x_688_);
v___x_690_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_690_, 0, v___x_689_);
v___x_691_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_691_, 0, v___x_690_);
v___x_692_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_692_, 0, v___x_691_);
return v___x_692_;
}
case 9:
{
lean_object* v_h_693_; lean_object* v_t_694_; lean_object* v_p_695_; lean_object* v___x_696_; lean_object* v___x_697_; lean_object* v___x_698_; lean_object* v___x_699_; lean_object* v___x_700_; lean_object* v___x_701_; lean_object* v___x_702_; lean_object* v___x_703_; lean_object* v___x_704_; lean_object* v___x_705_; lean_object* v___x_706_; lean_object* v___x_707_; 
v_h_693_ = lean_ctor_get(v_x_590_, 0);
lean_inc(v_h_693_);
v_t_694_ = lean_ctor_get(v_x_590_, 1);
lean_inc(v_t_694_);
v_p_695_ = lean_ctor_get(v_x_590_, 2);
lean_inc(v_p_695_);
lean_dec_ref_known(v_x_590_, 3);
v___x_696_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_696_, 0, v_t_694_);
lean_ctor_set(v___x_696_, 1, v_p_695_);
v___x_697_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_697_, 0, v_h_693_);
lean_ctor_set(v___x_697_, 1, v___x_696_);
v___x_698_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_698_, 0, v___x_697_);
v___x_699_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_699_, 0, v___x_698_);
v___x_700_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_700_, 0, v___x_699_);
v___x_701_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_701_, 0, v___x_700_);
v___x_702_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_702_, 0, v___x_701_);
v___x_703_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_703_, 0, v___x_702_);
v___x_704_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_704_, 0, v___x_703_);
v___x_705_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_705_, 0, v___x_704_);
v___x_706_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_706_, 0, v___x_705_);
v___x_707_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_707_, 0, v___x_706_);
return v___x_707_;
}
case 10:
{
lean_object* v_h_708_; lean_object* v_t_709_; lean_object* v_p_710_; lean_object* v_q_711_; lean_object* v___x_712_; lean_object* v___x_713_; lean_object* v___x_714_; lean_object* v___x_715_; lean_object* v___x_716_; lean_object* v___x_717_; lean_object* v___x_718_; lean_object* v___x_719_; lean_object* v___x_720_; lean_object* v___x_721_; lean_object* v___x_722_; lean_object* v___x_723_; lean_object* v___x_724_; lean_object* v___x_725_; 
v_h_708_ = lean_ctor_get(v_x_590_, 0);
lean_inc(v_h_708_);
v_t_709_ = lean_ctor_get(v_x_590_, 1);
lean_inc(v_t_709_);
v_p_710_ = lean_ctor_get(v_x_590_, 2);
lean_inc(v_p_710_);
v_q_711_ = lean_ctor_get(v_x_590_, 3);
lean_inc(v_q_711_);
lean_dec_ref_known(v_x_590_, 4);
v___x_712_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_712_, 0, v_p_710_);
lean_ctor_set(v___x_712_, 1, v_q_711_);
v___x_713_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_713_, 0, v_t_709_);
lean_ctor_set(v___x_713_, 1, v___x_712_);
v___x_714_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_714_, 0, v_h_708_);
lean_ctor_set(v___x_714_, 1, v___x_713_);
v___x_715_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_715_, 0, v___x_714_);
v___x_716_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_716_, 0, v___x_715_);
v___x_717_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_717_, 0, v___x_716_);
v___x_718_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_718_, 0, v___x_717_);
v___x_719_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_719_, 0, v___x_718_);
v___x_720_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_720_, 0, v___x_719_);
v___x_721_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_721_, 0, v___x_720_);
v___x_722_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_722_, 0, v___x_721_);
v___x_723_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_723_, 0, v___x_722_);
v___x_724_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_724_, 0, v___x_723_);
v___x_725_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_725_, 0, v___x_724_);
return v___x_725_;
}
case 11:
{
lean_object* v_k_726_; lean_object* v_h_727_; lean_object* v_t_728_; lean_object* v_p_729_; lean_object* v___x_730_; lean_object* v___x_731_; lean_object* v___x_732_; lean_object* v___x_733_; lean_object* v___x_734_; lean_object* v___x_735_; lean_object* v___x_736_; lean_object* v___x_737_; lean_object* v___x_738_; lean_object* v___x_739_; lean_object* v___x_740_; lean_object* v___x_741_; lean_object* v___x_742_; lean_object* v___x_743_; lean_object* v___x_744_; 
v_k_726_ = lean_ctor_get(v_x_590_, 0);
lean_inc(v_k_726_);
v_h_727_ = lean_ctor_get(v_x_590_, 1);
lean_inc(v_h_727_);
v_t_728_ = lean_ctor_get(v_x_590_, 2);
lean_inc(v_t_728_);
v_p_729_ = lean_ctor_get(v_x_590_, 3);
lean_inc(v_p_729_);
lean_dec_ref_known(v_x_590_, 4);
v___x_730_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_730_, 0, v_t_728_);
lean_ctor_set(v___x_730_, 1, v_p_729_);
v___x_731_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_731_, 0, v_h_727_);
lean_ctor_set(v___x_731_, 1, v___x_730_);
v___x_732_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_732_, 0, v_k_726_);
lean_ctor_set(v___x_732_, 1, v___x_731_);
v___x_733_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_733_, 0, v___x_732_);
v___x_734_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_734_, 0, v___x_733_);
v___x_735_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_735_, 0, v___x_734_);
v___x_736_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_736_, 0, v___x_735_);
v___x_737_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_737_, 0, v___x_736_);
v___x_738_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_738_, 0, v___x_737_);
v___x_739_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_739_, 0, v___x_738_);
v___x_740_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_740_, 0, v___x_739_);
v___x_741_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_741_, 0, v___x_740_);
v___x_742_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_742_, 0, v___x_741_);
v___x_743_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_743_, 0, v___x_742_);
v___x_744_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_744_, 0, v___x_743_);
return v___x_744_;
}
default: 
{
lean_object* v_k_745_; lean_object* v_h_746_; lean_object* v_t_747_; lean_object* v_r_748_; lean_object* v_p_x27_749_; lean_object* v_p_750_; lean_object* v___x_751_; lean_object* v___x_752_; lean_object* v___x_753_; lean_object* v___x_754_; lean_object* v___x_755_; lean_object* v___x_756_; lean_object* v___x_757_; lean_object* v___x_758_; lean_object* v___x_759_; lean_object* v___x_760_; lean_object* v___x_761_; lean_object* v___x_762_; lean_object* v___x_763_; lean_object* v___x_764_; lean_object* v___x_765_; lean_object* v___x_766_; lean_object* v___x_767_; 
v_k_745_ = lean_ctor_get(v_x_590_, 0);
lean_inc(v_k_745_);
v_h_746_ = lean_ctor_get(v_x_590_, 1);
lean_inc(v_h_746_);
v_t_747_ = lean_ctor_get(v_x_590_, 2);
lean_inc(v_t_747_);
v_r_748_ = lean_ctor_get(v_x_590_, 3);
lean_inc(v_r_748_);
v_p_x27_749_ = lean_ctor_get(v_x_590_, 4);
lean_inc(v_p_x27_749_);
v_p_750_ = lean_ctor_get(v_x_590_, 5);
lean_inc(v_p_750_);
lean_dec_ref_known(v_x_590_, 6);
v___x_751_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_751_, 0, v_p_x27_749_);
lean_ctor_set(v___x_751_, 1, v_p_750_);
v___x_752_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_752_, 0, v_r_748_);
lean_ctor_set(v___x_752_, 1, v___x_751_);
v___x_753_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_753_, 0, v_t_747_);
lean_ctor_set(v___x_753_, 1, v___x_752_);
v___x_754_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_754_, 0, v_h_746_);
lean_ctor_set(v___x_754_, 1, v___x_753_);
v___x_755_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_755_, 0, v_k_745_);
lean_ctor_set(v___x_755_, 1, v___x_754_);
v___x_756_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_756_, 0, v___x_755_);
v___x_757_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_757_, 0, v___x_756_);
v___x_758_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_758_, 0, v___x_757_);
v___x_759_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_759_, 0, v___x_758_);
v___x_760_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_760_, 0, v___x_759_);
v___x_761_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_761_, 0, v___x_760_);
v___x_762_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_762_, 0, v___x_761_);
v___x_763_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_763_, 0, v___x_762_);
v___x_764_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_764_, 0, v___x_763_);
v___x_765_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_765_, 0, v___x_764_);
v___x_766_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_766_, 0, v___x_765_);
v___x_767_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_767_, 0, v___x_766_);
return v___x_767_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv(lean_object* v_H_773_, lean_object* v_S_774_, lean_object* v_d_775_, lean_object* v_T_776_){
_start:
{
lean_object* v___x_777_; 
v___x_777_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___closed__2));
return v___x_777_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv___boxed(lean_object* v_H_778_, lean_object* v_S_779_, lean_object* v_d_780_, lean_object* v_T_781_){
_start:
{
lean_object* v_res_782_; 
v_res_782_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv(v_H_778_, v_S_779_, v_d_780_, v_T_781_);
lean_dec(v_T_781_);
lean_dec(v_d_780_);
lean_dec(v_S_779_);
lean_dec(v_H_778_);
return v_res_782_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__0(lean_object* v___x_783_, lean_object* v_i_784_){
_start:
{
lean_inc(v___x_783_);
return v___x_783_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__0___boxed(lean_object* v___x_785_, lean_object* v_i_786_){
_start:
{
lean_object* v_res_787_; 
v_res_787_ = lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__0(v___x_785_, v_i_786_);
lean_dec(v_i_786_);
lean_dec(v___x_785_);
return v_res_787_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__1(lean_object* v_T_788_, lean_object* v___f_789_, lean_object* v_i_790_){
_start:
{
lean_object* v___x_791_; lean_object* v___x_792_; lean_object* v___x_793_; lean_object* v___x_794_; 
v___x_791_ = lean_unsigned_to_nat(1u);
v___x_792_ = lean_nat_add(v_T_788_, v___x_791_);
v___x_793_ = l_List_finRange(v___x_792_);
v___x_794_ = lp_mathlib_Sigma_instFintype___redArg(v___f_789_, v___x_793_);
return v___x_794_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__1___boxed(lean_object* v_T_795_, lean_object* v___f_796_, lean_object* v_i_797_){
_start:
{
lean_object* v_res_798_; 
v_res_798_ = lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__1(v_T_795_, v___f_796_, v_i_797_);
lean_dec(v_i_797_);
lean_dec(v_T_795_);
return v_res_798_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__3(lean_object* v___f_799_, lean_object* v___x_800_, lean_object* v_i_801_){
_start:
{
lean_object* v___x_802_; 
v___x_802_ = lp_mathlib_Sigma_instFintype___redArg(v___f_799_, v___x_800_);
return v___x_802_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__3___boxed(lean_object* v___f_803_, lean_object* v___x_804_, lean_object* v_i_805_){
_start:
{
lean_object* v_res_806_; 
v_res_806_ = lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__3(v___f_803_, v___x_804_, v_i_805_);
lean_dec(v_i_805_);
return v_res_806_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__11(lean_object* v___x_807_, lean_object* v_i_808_){
_start:
{
lean_inc(v___x_807_);
return v___x_807_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__11___boxed(lean_object* v___x_809_, lean_object* v_i_810_){
_start:
{
lean_object* v_res_811_; 
v_res_811_ = lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__11(v___x_809_, v_i_810_);
lean_dec(v_i_810_);
lean_dec(v___x_809_);
return v_res_811_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___closed__0(void){
_start:
{
lean_object* v___x_812_; lean_object* v___x_813_; 
v___x_812_ = lean_unsigned_to_nat(3u);
v___x_813_ = l_List_finRange(v___x_812_);
return v___x_813_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag(lean_object* v_H_814_, lean_object* v_S_815_, lean_object* v_d_816_, lean_object* v_T_817_){
_start:
{
lean_object* v___x_818_; lean_object* v___x_819_; lean_object* v___x_820_; lean_object* v___f_821_; lean_object* v___f_822_; lean_object* v___f_823_; lean_object* v___f_824_; lean_object* v___x_825_; lean_object* v___f_826_; lean_object* v___x_827_; lean_object* v___x_828_; lean_object* v___x_829_; lean_object* v___x_830_; lean_object* v___x_831_; lean_object* v___f_832_; lean_object* v___f_833_; lean_object* v___x_834_; lean_object* v___f_835_; lean_object* v___x_836_; lean_object* v___x_837_; lean_object* v___f_838_; lean_object* v___x_839_; lean_object* v___x_840_; lean_object* v___x_841_; lean_object* v___x_842_; lean_object* v___x_843_; lean_object* v___x_844_; lean_object* v___x_845_; lean_object* v___x_846_; lean_object* v___x_847_; lean_object* v___x_848_; lean_object* v___x_849_; lean_object* v___x_850_; lean_object* v___x_851_; lean_object* v___x_852_; lean_object* v___x_853_; lean_object* v___x_854_; lean_object* v___x_855_; 
v___x_818_ = lp_mathlib_PUnit_fintype;
lean_inc(v_d_816_);
v___x_819_ = l_List_finRange(v_d_816_);
lean_inc(v_S_815_);
v___x_820_ = l_List_finRange(v_S_815_);
lean_inc(v___x_820_);
v___f_821_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__0___boxed), 2, 1);
lean_closure_set(v___f_821_, 0, v___x_820_);
lean_inc_ref_n(v___f_821_, 3);
lean_inc_n(v_T_817_, 2);
v___f_822_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__1___boxed), 3, 2);
lean_closure_set(v___f_822_, 0, v_T_817_);
lean_closure_set(v___f_822_, 1, v___f_821_);
v___f_823_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__3___boxed), 3, 2);
lean_closure_set(v___f_823_, 0, v___f_821_);
lean_closure_set(v___f_823_, 1, v___x_820_);
lean_inc_ref(v___f_823_);
v___f_824_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__1___boxed), 3, 2);
lean_closure_set(v___f_824_, 0, v_T_817_);
lean_closure_set(v___f_824_, 1, v___f_823_);
lean_inc(v_H_814_);
v___x_825_ = l_List_finRange(v_H_814_);
lean_inc_n(v___x_825_, 3);
v___f_826_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__3___boxed), 3, 2);
lean_closure_set(v___f_826_, 0, v___f_822_);
lean_closure_set(v___f_826_, 1, v___x_825_);
v___x_827_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___closed__0, &lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___closed__0);
v___x_828_ = lp_mathlib_Sigma_instFintype___redArg(v___f_826_, v___x_827_);
v___x_829_ = lean_unsigned_to_nat(1u);
v___x_830_ = lean_nat_add(v_T_817_, v___x_829_);
v___x_831_ = l_List_finRange(v___x_830_);
lean_inc_n(v___x_831_, 3);
v___f_832_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__3___boxed), 3, 2);
lean_closure_set(v___f_832_, 0, v___f_823_);
lean_closure_set(v___f_832_, 1, v___x_831_);
v___f_833_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__3___boxed), 3, 2);
lean_closure_set(v___f_833_, 0, v___f_821_);
lean_closure_set(v___f_833_, 1, v___x_831_);
v___x_834_ = lp_mathlib_Sigma_instFintype___redArg(v___f_824_, v___x_831_);
lean_inc_n(v___x_834_, 2);
v___f_835_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__11___boxed), 2, 1);
lean_closure_set(v___f_835_, 0, v___x_834_);
v___x_836_ = lp_mathlib_Sigma_instFintype___redArg(v___f_832_, v___x_825_);
v___x_837_ = lp_mathlib_Sigma_instFintype___redArg(v___f_835_, v___x_825_);
lean_inc(v___x_837_);
v___f_838_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__11___boxed), 2, 1);
lean_closure_set(v___f_838_, 0, v___x_837_);
v___x_839_ = lp_mathlib_Sigma_instFintype___redArg(v___f_833_, v___x_825_);
v___x_840_ = lp_mathlib_Sigma_instFintype___redArg(v___f_821_, v___x_831_);
v___x_841_ = lp_mathlib_Sigma_instFintype___redArg(v___f_838_, v___x_827_);
lean_inc(v___x_828_);
v___x_842_ = lp_mathlib_Multiset_disjSum___redArg(v___x_828_, v___x_841_);
lean_inc(v___x_836_);
v___x_843_ = lp_mathlib_Multiset_disjSum___redArg(v___x_836_, v___x_842_);
lean_inc(v___x_839_);
v___x_844_ = lp_mathlib_Multiset_disjSum___redArg(v___x_839_, v___x_843_);
v___x_845_ = lp_mathlib_Multiset_disjSum___redArg(v___x_834_, v___x_844_);
v___x_846_ = lp_mathlib_Multiset_disjSum___redArg(v___x_840_, v___x_845_);
v___x_847_ = lp_mathlib_Multiset_disjSum___redArg(v___x_839_, v___x_846_);
v___x_848_ = lp_mathlib_Multiset_disjSum___redArg(v___x_837_, v___x_847_);
v___x_849_ = lp_mathlib_Multiset_disjSum___redArg(v___x_836_, v___x_848_);
v___x_850_ = lp_mathlib_Multiset_disjSum___redArg(v___x_834_, v___x_849_);
v___x_851_ = lp_mathlib_Multiset_disjSum___redArg(v___x_828_, v___x_850_);
v___x_852_ = lp_mathlib_Multiset_disjSum___redArg(v___x_818_, v___x_851_);
v___x_853_ = lp_mathlib_Multiset_disjSum___redArg(v___x_819_, v___x_852_);
v___x_854_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv(v_H_814_, v_S_815_, v_d_816_, v_T_817_);
lean_dec(v_T_817_);
lean_dec(v_d_816_);
lean_dec(v_S_815_);
lean_dec(v_H_814_);
v___x_855_ = lp_mathlib_Fintype_ofEquiv___redArg(v___x_853_, v___x_854_);
return v___x_855_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_rk___redArg(lean_object* v_x_856_){
_start:
{
switch(lean_obj_tag(v_x_856_))
{
case 2:
{
lean_object* v_t_857_; lean_object* v___x_858_; lean_object* v___x_859_; lean_object* v___x_860_; lean_object* v___x_861_; lean_object* v___x_862_; 
v_t_857_ = lean_ctor_get(v_x_856_, 2);
v___x_858_ = lean_unsigned_to_nat(16u);
v___x_859_ = lean_unsigned_to_nat(1u);
v___x_860_ = lean_nat_add(v_t_857_, v___x_859_);
v___x_861_ = lean_nat_mul(v___x_858_, v___x_860_);
lean_dec(v___x_860_);
v___x_862_ = lean_nat_add(v___x_861_, v___x_859_);
lean_dec(v___x_861_);
return v___x_862_;
}
case 3:
{
lean_object* v_t_863_; lean_object* v___x_864_; lean_object* v___x_865_; lean_object* v___x_866_; lean_object* v___x_867_; lean_object* v___x_868_; lean_object* v___x_869_; 
v_t_863_ = lean_ctor_get(v_x_856_, 0);
v___x_864_ = lean_unsigned_to_nat(16u);
v___x_865_ = lean_unsigned_to_nat(1u);
v___x_866_ = lean_nat_add(v_t_863_, v___x_865_);
v___x_867_ = lean_nat_mul(v___x_864_, v___x_866_);
lean_dec(v___x_866_);
v___x_868_ = lean_unsigned_to_nat(2u);
v___x_869_ = lean_nat_add(v___x_867_, v___x_868_);
lean_dec(v___x_867_);
return v___x_869_;
}
case 4:
{
lean_object* v_t_870_; lean_object* v___x_871_; lean_object* v___x_872_; lean_object* v___x_873_; lean_object* v___x_874_; lean_object* v___x_875_; lean_object* v___x_876_; 
v_t_870_ = lean_ctor_get(v_x_856_, 1);
v___x_871_ = lean_unsigned_to_nat(16u);
v___x_872_ = lean_unsigned_to_nat(1u);
v___x_873_ = lean_nat_add(v_t_870_, v___x_872_);
v___x_874_ = lean_nat_mul(v___x_871_, v___x_873_);
lean_dec(v___x_873_);
v___x_875_ = lean_unsigned_to_nat(3u);
v___x_876_ = lean_nat_add(v___x_874_, v___x_875_);
lean_dec(v___x_874_);
return v___x_876_;
}
case 5:
{
lean_object* v_t_877_; lean_object* v___x_878_; lean_object* v___x_879_; lean_object* v___x_880_; lean_object* v___x_881_; lean_object* v___x_882_; lean_object* v___x_883_; 
v_t_877_ = lean_ctor_get(v_x_856_, 1);
v___x_878_ = lean_unsigned_to_nat(16u);
v___x_879_ = lean_unsigned_to_nat(1u);
v___x_880_ = lean_nat_add(v_t_877_, v___x_879_);
v___x_881_ = lean_nat_mul(v___x_878_, v___x_880_);
lean_dec(v___x_880_);
v___x_882_ = lean_unsigned_to_nat(4u);
v___x_883_ = lean_nat_add(v___x_881_, v___x_882_);
lean_dec(v___x_881_);
return v___x_883_;
}
case 6:
{
lean_object* v_t_884_; lean_object* v___x_885_; lean_object* v___x_886_; lean_object* v___x_887_; lean_object* v___x_888_; lean_object* v___x_889_; lean_object* v___x_890_; 
v_t_884_ = lean_ctor_get(v_x_856_, 1);
v___x_885_ = lean_unsigned_to_nat(16u);
v___x_886_ = lean_unsigned_to_nat(1u);
v___x_887_ = lean_nat_add(v_t_884_, v___x_886_);
v___x_888_ = lean_nat_mul(v___x_885_, v___x_887_);
lean_dec(v___x_887_);
v___x_889_ = lean_unsigned_to_nat(5u);
v___x_890_ = lean_nat_add(v___x_888_, v___x_889_);
lean_dec(v___x_888_);
return v___x_890_;
}
case 7:
{
lean_object* v_t_891_; lean_object* v___x_892_; lean_object* v___x_893_; lean_object* v___x_894_; lean_object* v___x_895_; lean_object* v___x_896_; lean_object* v___x_897_; 
v_t_891_ = lean_ctor_get(v_x_856_, 0);
v___x_892_ = lean_unsigned_to_nat(16u);
v___x_893_ = lean_unsigned_to_nat(1u);
v___x_894_ = lean_nat_add(v_t_891_, v___x_893_);
v___x_895_ = lean_nat_mul(v___x_892_, v___x_894_);
lean_dec(v___x_894_);
v___x_896_ = lean_unsigned_to_nat(6u);
v___x_897_ = lean_nat_add(v___x_895_, v___x_896_);
lean_dec(v___x_895_);
return v___x_897_;
}
case 8:
{
lean_object* v_t_898_; lean_object* v___x_899_; lean_object* v___x_900_; lean_object* v___x_901_; lean_object* v___x_902_; lean_object* v___x_903_; lean_object* v___x_904_; 
v_t_898_ = lean_ctor_get(v_x_856_, 0);
v___x_899_ = lean_unsigned_to_nat(16u);
v___x_900_ = lean_unsigned_to_nat(1u);
v___x_901_ = lean_nat_add(v_t_898_, v___x_900_);
v___x_902_ = lean_nat_mul(v___x_899_, v___x_901_);
lean_dec(v___x_901_);
v___x_903_ = lean_unsigned_to_nat(7u);
v___x_904_ = lean_nat_add(v___x_902_, v___x_903_);
lean_dec(v___x_902_);
return v___x_904_;
}
case 9:
{
lean_object* v_t_905_; lean_object* v___x_906_; lean_object* v___x_907_; lean_object* v___x_908_; lean_object* v___x_909_; lean_object* v___x_910_; lean_object* v___x_911_; 
v_t_905_ = lean_ctor_get(v_x_856_, 1);
v___x_906_ = lean_unsigned_to_nat(16u);
v___x_907_ = lean_unsigned_to_nat(1u);
v___x_908_ = lean_nat_add(v_t_905_, v___x_907_);
v___x_909_ = lean_nat_mul(v___x_906_, v___x_908_);
lean_dec(v___x_908_);
v___x_910_ = lean_unsigned_to_nat(8u);
v___x_911_ = lean_nat_add(v___x_909_, v___x_910_);
lean_dec(v___x_909_);
return v___x_911_;
}
case 10:
{
lean_object* v_t_912_; lean_object* v___x_913_; lean_object* v___x_914_; lean_object* v___x_915_; lean_object* v___x_916_; lean_object* v___x_917_; lean_object* v___x_918_; 
v_t_912_ = lean_ctor_get(v_x_856_, 1);
v___x_913_ = lean_unsigned_to_nat(16u);
v___x_914_ = lean_unsigned_to_nat(1u);
v___x_915_ = lean_nat_add(v_t_912_, v___x_914_);
v___x_916_ = lean_nat_mul(v___x_913_, v___x_915_);
lean_dec(v___x_915_);
v___x_917_ = lean_unsigned_to_nat(9u);
v___x_918_ = lean_nat_add(v___x_916_, v___x_917_);
lean_dec(v___x_916_);
return v___x_918_;
}
case 11:
{
lean_object* v_t_919_; lean_object* v___x_920_; lean_object* v___x_921_; lean_object* v___x_922_; lean_object* v___x_923_; lean_object* v___x_924_; lean_object* v___x_925_; 
v_t_919_ = lean_ctor_get(v_x_856_, 2);
v___x_920_ = lean_unsigned_to_nat(16u);
v___x_921_ = lean_unsigned_to_nat(1u);
v___x_922_ = lean_nat_add(v_t_919_, v___x_921_);
v___x_923_ = lean_nat_mul(v___x_920_, v___x_922_);
lean_dec(v___x_922_);
v___x_924_ = lean_unsigned_to_nat(10u);
v___x_925_ = lean_nat_add(v___x_923_, v___x_924_);
lean_dec(v___x_923_);
return v___x_925_;
}
case 12:
{
lean_object* v_t_926_; lean_object* v___x_927_; lean_object* v___x_928_; lean_object* v___x_929_; lean_object* v___x_930_; lean_object* v___x_931_; lean_object* v___x_932_; 
v_t_926_ = lean_ctor_get(v_x_856_, 2);
v___x_927_ = lean_unsigned_to_nat(16u);
v___x_928_ = lean_unsigned_to_nat(1u);
v___x_929_ = lean_nat_add(v_t_926_, v___x_928_);
v___x_930_ = lean_nat_mul(v___x_927_, v___x_929_);
lean_dec(v___x_929_);
v___x_931_ = lean_unsigned_to_nat(11u);
v___x_932_ = lean_nat_add(v___x_930_, v___x_931_);
lean_dec(v___x_930_);
return v___x_932_;
}
default: 
{
lean_object* v___x_933_; 
v___x_933_ = lean_unsigned_to_nat(0u);
return v___x_933_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_rk___redArg___boxed(lean_object* v_x_934_){
_start:
{
lean_object* v_res_935_; 
v_res_935_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_rk___redArg(v_x_934_);
lean_dec(v_x_934_);
return v_res_935_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_rk(lean_object* v_H_936_, lean_object* v_S_937_, lean_object* v_d_938_, lean_object* v_T_939_, lean_object* v_x_940_){
_start:
{
lean_object* v___x_941_; 
v___x_941_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_rk___redArg(v_x_940_);
return v___x_941_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_rk___boxed(lean_object* v_H_942_, lean_object* v_S_943_, lean_object* v_d_944_, lean_object* v_T_945_, lean_object* v_x_946_){
_start:
{
lean_object* v_res_947_; 
v_res_947_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_rk(v_H_942_, v_S_943_, v_d_944_, v_T_945_, v_x_946_);
lean_dec(v_x_946_);
lean_dec(v_T_945_);
lean_dec(v_d_944_);
lean_dec(v_S_943_);
lean_dec(v_H_942_);
return v_res_947_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_Heads_Tag_enc___redArg___closed__0(void){
_start:
{
lean_object* v___x_948_; lean_object* v___x_949_; lean_object* v___x_950_; 
v___x_948_ = lean_unsigned_to_nat(0u);
v___x_949_ = lean_unsigned_to_nat(1u);
v___x_950_ = lp_mathlib_Nat_pair(v___x_949_, v___x_948_);
return v___x_950_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_enc___redArg(lean_object* v_x_951_){
_start:
{
switch(lean_obj_tag(v_x_951_))
{
case 0:
{
lean_object* v_c_952_; lean_object* v___x_953_; lean_object* v___x_954_; 
v_c_952_ = lean_ctor_get(v_x_951_, 0);
v___x_953_ = lean_unsigned_to_nat(0u);
v___x_954_ = lp_mathlib_Nat_pair(v___x_953_, v_c_952_);
return v___x_954_;
}
case 1:
{
lean_object* v___x_955_; 
v___x_955_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_Heads_Tag_enc___redArg___closed__0, &lp_TensorEngine_TensorEngine_Programs_Heads_Tag_enc___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_Heads_Tag_enc___redArg___closed__0);
return v___x_955_;
}
case 2:
{
lean_object* v_k_956_; lean_object* v_h_957_; lean_object* v_t_958_; lean_object* v_p_959_; lean_object* v___x_960_; lean_object* v___x_961_; lean_object* v___x_962_; lean_object* v___x_963_; lean_object* v___x_964_; 
v_k_956_ = lean_ctor_get(v_x_951_, 0);
v_h_957_ = lean_ctor_get(v_x_951_, 1);
v_t_958_ = lean_ctor_get(v_x_951_, 2);
v_p_959_ = lean_ctor_get(v_x_951_, 3);
v___x_960_ = lean_unsigned_to_nat(2u);
v___x_961_ = lp_mathlib_Nat_pair(v_t_958_, v_p_959_);
v___x_962_ = lp_mathlib_Nat_pair(v_h_957_, v___x_961_);
lean_dec(v___x_961_);
v___x_963_ = lp_mathlib_Nat_pair(v_k_956_, v___x_962_);
lean_dec(v___x_962_);
v___x_964_ = lp_mathlib_Nat_pair(v___x_960_, v___x_963_);
lean_dec(v___x_963_);
return v___x_964_;
}
case 3:
{
lean_object* v_t_965_; lean_object* v_r_966_; lean_object* v_p_x27_967_; lean_object* v_p_968_; lean_object* v___x_969_; lean_object* v___x_970_; lean_object* v___x_971_; lean_object* v___x_972_; lean_object* v___x_973_; 
v_t_965_ = lean_ctor_get(v_x_951_, 0);
v_r_966_ = lean_ctor_get(v_x_951_, 1);
v_p_x27_967_ = lean_ctor_get(v_x_951_, 2);
v_p_968_ = lean_ctor_get(v_x_951_, 3);
v___x_969_ = lean_unsigned_to_nat(3u);
v___x_970_ = lp_mathlib_Nat_pair(v_p_x27_967_, v_p_968_);
v___x_971_ = lp_mathlib_Nat_pair(v_r_966_, v___x_970_);
lean_dec(v___x_970_);
v___x_972_ = lp_mathlib_Nat_pair(v_t_965_, v___x_971_);
lean_dec(v___x_971_);
v___x_973_ = lp_mathlib_Nat_pair(v___x_969_, v___x_972_);
lean_dec(v___x_972_);
return v___x_973_;
}
case 4:
{
lean_object* v_h_974_; lean_object* v_t_975_; lean_object* v_p_976_; lean_object* v_q_977_; lean_object* v___x_978_; lean_object* v___x_979_; lean_object* v___x_980_; lean_object* v___x_981_; lean_object* v___x_982_; 
v_h_974_ = lean_ctor_get(v_x_951_, 0);
v_t_975_ = lean_ctor_get(v_x_951_, 1);
v_p_976_ = lean_ctor_get(v_x_951_, 2);
v_q_977_ = lean_ctor_get(v_x_951_, 3);
v___x_978_ = lean_unsigned_to_nat(4u);
v___x_979_ = lp_mathlib_Nat_pair(v_p_976_, v_q_977_);
v___x_980_ = lp_mathlib_Nat_pair(v_t_975_, v___x_979_);
lean_dec(v___x_979_);
v___x_981_ = lp_mathlib_Nat_pair(v_h_974_, v___x_980_);
lean_dec(v___x_980_);
v___x_982_ = lp_mathlib_Nat_pair(v___x_978_, v___x_981_);
lean_dec(v___x_981_);
return v___x_982_;
}
case 5:
{
lean_object* v_h_983_; lean_object* v_t_984_; lean_object* v_r_985_; lean_object* v_p_x27_986_; lean_object* v_p_987_; lean_object* v___x_988_; lean_object* v___x_989_; lean_object* v___x_990_; lean_object* v___x_991_; lean_object* v___x_992_; lean_object* v___x_993_; 
v_h_983_ = lean_ctor_get(v_x_951_, 0);
v_t_984_ = lean_ctor_get(v_x_951_, 1);
v_r_985_ = lean_ctor_get(v_x_951_, 2);
v_p_x27_986_ = lean_ctor_get(v_x_951_, 3);
v_p_987_ = lean_ctor_get(v_x_951_, 4);
v___x_988_ = lean_unsigned_to_nat(5u);
v___x_989_ = lp_mathlib_Nat_pair(v_p_x27_986_, v_p_987_);
v___x_990_ = lp_mathlib_Nat_pair(v_r_985_, v___x_989_);
lean_dec(v___x_989_);
v___x_991_ = lp_mathlib_Nat_pair(v_t_984_, v___x_990_);
lean_dec(v___x_990_);
v___x_992_ = lp_mathlib_Nat_pair(v_h_983_, v___x_991_);
lean_dec(v___x_991_);
v___x_993_ = lp_mathlib_Nat_pair(v___x_988_, v___x_992_);
lean_dec(v___x_992_);
return v___x_993_;
}
case 6:
{
lean_object* v_h_994_; lean_object* v_t_995_; lean_object* v_p_996_; lean_object* v___x_997_; lean_object* v___x_998_; lean_object* v___x_999_; lean_object* v___x_1000_; 
v_h_994_ = lean_ctor_get(v_x_951_, 0);
v_t_995_ = lean_ctor_get(v_x_951_, 1);
v_p_996_ = lean_ctor_get(v_x_951_, 2);
v___x_997_ = lean_unsigned_to_nat(6u);
v___x_998_ = lp_mathlib_Nat_pair(v_t_995_, v_p_996_);
v___x_999_ = lp_mathlib_Nat_pair(v_h_994_, v___x_998_);
lean_dec(v___x_998_);
v___x_1000_ = lp_mathlib_Nat_pair(v___x_997_, v___x_999_);
lean_dec(v___x_999_);
return v___x_1000_;
}
case 7:
{
lean_object* v_t_1001_; lean_object* v_p_1002_; lean_object* v___x_1003_; lean_object* v___x_1004_; lean_object* v___x_1005_; 
v_t_1001_ = lean_ctor_get(v_x_951_, 0);
v_p_1002_ = lean_ctor_get(v_x_951_, 1);
v___x_1003_ = lean_unsigned_to_nat(7u);
v___x_1004_ = lp_mathlib_Nat_pair(v_t_1001_, v_p_1002_);
v___x_1005_ = lp_mathlib_Nat_pair(v___x_1003_, v___x_1004_);
lean_dec(v___x_1004_);
return v___x_1005_;
}
case 8:
{
lean_object* v_t_1006_; lean_object* v_r_1007_; lean_object* v_p_x27_1008_; lean_object* v_p_1009_; lean_object* v___x_1010_; lean_object* v___x_1011_; lean_object* v___x_1012_; lean_object* v___x_1013_; lean_object* v___x_1014_; 
v_t_1006_ = lean_ctor_get(v_x_951_, 0);
v_r_1007_ = lean_ctor_get(v_x_951_, 1);
v_p_x27_1008_ = lean_ctor_get(v_x_951_, 2);
v_p_1009_ = lean_ctor_get(v_x_951_, 3);
v___x_1010_ = lean_unsigned_to_nat(8u);
v___x_1011_ = lp_mathlib_Nat_pair(v_p_x27_1008_, v_p_1009_);
v___x_1012_ = lp_mathlib_Nat_pair(v_r_1007_, v___x_1011_);
lean_dec(v___x_1011_);
v___x_1013_ = lp_mathlib_Nat_pair(v_t_1006_, v___x_1012_);
lean_dec(v___x_1012_);
v___x_1014_ = lp_mathlib_Nat_pair(v___x_1010_, v___x_1013_);
lean_dec(v___x_1013_);
return v___x_1014_;
}
case 9:
{
lean_object* v_h_1015_; lean_object* v_t_1016_; lean_object* v_p_1017_; lean_object* v___x_1018_; lean_object* v___x_1019_; lean_object* v___x_1020_; lean_object* v___x_1021_; 
v_h_1015_ = lean_ctor_get(v_x_951_, 0);
v_t_1016_ = lean_ctor_get(v_x_951_, 1);
v_p_1017_ = lean_ctor_get(v_x_951_, 2);
v___x_1018_ = lean_unsigned_to_nat(9u);
v___x_1019_ = lp_mathlib_Nat_pair(v_t_1016_, v_p_1017_);
v___x_1020_ = lp_mathlib_Nat_pair(v_h_1015_, v___x_1019_);
lean_dec(v___x_1019_);
v___x_1021_ = lp_mathlib_Nat_pair(v___x_1018_, v___x_1020_);
lean_dec(v___x_1020_);
return v___x_1021_;
}
case 10:
{
lean_object* v_h_1022_; lean_object* v_t_1023_; lean_object* v_p_1024_; lean_object* v_q_1025_; lean_object* v___x_1026_; lean_object* v___x_1027_; lean_object* v___x_1028_; lean_object* v___x_1029_; lean_object* v___x_1030_; 
v_h_1022_ = lean_ctor_get(v_x_951_, 0);
v_t_1023_ = lean_ctor_get(v_x_951_, 1);
v_p_1024_ = lean_ctor_get(v_x_951_, 2);
v_q_1025_ = lean_ctor_get(v_x_951_, 3);
v___x_1026_ = lean_unsigned_to_nat(10u);
v___x_1027_ = lp_mathlib_Nat_pair(v_p_1024_, v_q_1025_);
v___x_1028_ = lp_mathlib_Nat_pair(v_t_1023_, v___x_1027_);
lean_dec(v___x_1027_);
v___x_1029_ = lp_mathlib_Nat_pair(v_h_1022_, v___x_1028_);
lean_dec(v___x_1028_);
v___x_1030_ = lp_mathlib_Nat_pair(v___x_1026_, v___x_1029_);
lean_dec(v___x_1029_);
return v___x_1030_;
}
case 11:
{
lean_object* v_k_1031_; lean_object* v_h_1032_; lean_object* v_t_1033_; lean_object* v_p_1034_; lean_object* v___x_1035_; lean_object* v___x_1036_; lean_object* v___x_1037_; lean_object* v___x_1038_; lean_object* v___x_1039_; 
v_k_1031_ = lean_ctor_get(v_x_951_, 0);
v_h_1032_ = lean_ctor_get(v_x_951_, 1);
v_t_1033_ = lean_ctor_get(v_x_951_, 2);
v_p_1034_ = lean_ctor_get(v_x_951_, 3);
v___x_1035_ = lean_unsigned_to_nat(11u);
v___x_1036_ = lp_mathlib_Nat_pair(v_t_1033_, v_p_1034_);
v___x_1037_ = lp_mathlib_Nat_pair(v_h_1032_, v___x_1036_);
lean_dec(v___x_1036_);
v___x_1038_ = lp_mathlib_Nat_pair(v_k_1031_, v___x_1037_);
lean_dec(v___x_1037_);
v___x_1039_ = lp_mathlib_Nat_pair(v___x_1035_, v___x_1038_);
lean_dec(v___x_1038_);
return v___x_1039_;
}
default: 
{
lean_object* v_k_1040_; lean_object* v_h_1041_; lean_object* v_t_1042_; lean_object* v_r_1043_; lean_object* v_p_x27_1044_; lean_object* v_p_1045_; lean_object* v___x_1046_; lean_object* v___x_1047_; lean_object* v___x_1048_; lean_object* v___x_1049_; lean_object* v___x_1050_; lean_object* v___x_1051_; lean_object* v___x_1052_; 
v_k_1040_ = lean_ctor_get(v_x_951_, 0);
v_h_1041_ = lean_ctor_get(v_x_951_, 1);
v_t_1042_ = lean_ctor_get(v_x_951_, 2);
v_r_1043_ = lean_ctor_get(v_x_951_, 3);
v_p_x27_1044_ = lean_ctor_get(v_x_951_, 4);
v_p_1045_ = lean_ctor_get(v_x_951_, 5);
v___x_1046_ = lean_unsigned_to_nat(12u);
v___x_1047_ = lp_mathlib_Nat_pair(v_p_x27_1044_, v_p_1045_);
v___x_1048_ = lp_mathlib_Nat_pair(v_r_1043_, v___x_1047_);
lean_dec(v___x_1047_);
v___x_1049_ = lp_mathlib_Nat_pair(v_t_1042_, v___x_1048_);
lean_dec(v___x_1048_);
v___x_1050_ = lp_mathlib_Nat_pair(v_h_1041_, v___x_1049_);
lean_dec(v___x_1049_);
v___x_1051_ = lp_mathlib_Nat_pair(v_k_1040_, v___x_1050_);
lean_dec(v___x_1050_);
v___x_1052_ = lp_mathlib_Nat_pair(v___x_1046_, v___x_1051_);
lean_dec(v___x_1051_);
return v___x_1052_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_enc___redArg___boxed(lean_object* v_x_1053_){
_start:
{
lean_object* v_res_1054_; 
v_res_1054_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_enc___redArg(v_x_1053_);
lean_dec(v_x_1053_);
return v_res_1054_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_enc(lean_object* v_H_1055_, lean_object* v_S_1056_, lean_object* v_d_1057_, lean_object* v_T_1058_, lean_object* v_x_1059_){
_start:
{
lean_object* v___x_1060_; 
v___x_1060_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_enc___redArg(v_x_1059_);
return v___x_1060_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_enc___boxed(lean_object* v_H_1061_, lean_object* v_S_1062_, lean_object* v_d_1063_, lean_object* v_T_1064_, lean_object* v_x_1065_){
_start:
{
lean_object* v_res_1066_; 
v_res_1066_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_enc(v_H_1061_, v_S_1062_, v_d_1063_, v_T_1064_, v_x_1065_);
lean_dec(v_x_1065_);
lean_dec(v_T_1064_);
lean_dec(v_d_1063_);
lean_dec(v_S_1062_);
lean_dec(v_H_1061_);
return v_res_1066_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Tags_0__TensorEngine_Programs_Heads_instFintypeTag_match__5_splitter___redArg(lean_object* v_x_1067_, lean_object* v_h__1_1068_, lean_object* v_h__2_1069_, lean_object* v_h__3_1070_, lean_object* v_h__4_1071_, lean_object* v_h__5_1072_, lean_object* v_h__6_1073_, lean_object* v_h__7_1074_, lean_object* v_h__8_1075_, lean_object* v_h__9_1076_, lean_object* v_h__10_1077_, lean_object* v_h__11_1078_, lean_object* v_h__12_1079_, lean_object* v_h__13_1080_){
_start:
{
switch(lean_obj_tag(v_x_1067_))
{
case 0:
{
lean_object* v_c_1081_; lean_object* v___x_1082_; 
lean_dec(v_h__13_1080_);
lean_dec(v_h__12_1079_);
lean_dec(v_h__11_1078_);
lean_dec(v_h__10_1077_);
lean_dec(v_h__9_1076_);
lean_dec(v_h__8_1075_);
lean_dec(v_h__7_1074_);
lean_dec(v_h__6_1073_);
lean_dec(v_h__5_1072_);
lean_dec(v_h__4_1071_);
lean_dec(v_h__3_1070_);
lean_dec(v_h__2_1069_);
v_c_1081_ = lean_ctor_get(v_x_1067_, 0);
lean_inc(v_c_1081_);
lean_dec_ref_known(v_x_1067_, 1);
v___x_1082_ = lean_apply_1(v_h__1_1068_, v_c_1081_);
return v___x_1082_;
}
case 1:
{
lean_object* v___x_1083_; lean_object* v___x_1084_; 
lean_dec(v_h__13_1080_);
lean_dec(v_h__12_1079_);
lean_dec(v_h__11_1078_);
lean_dec(v_h__10_1077_);
lean_dec(v_h__9_1076_);
lean_dec(v_h__8_1075_);
lean_dec(v_h__7_1074_);
lean_dec(v_h__6_1073_);
lean_dec(v_h__5_1072_);
lean_dec(v_h__4_1071_);
lean_dec(v_h__3_1070_);
lean_dec(v_h__1_1068_);
v___x_1083_ = lean_box(0);
v___x_1084_ = lean_apply_1(v_h__2_1069_, v___x_1083_);
return v___x_1084_;
}
case 2:
{
lean_object* v_k_1085_; lean_object* v_h_1086_; lean_object* v_t_1087_; lean_object* v_p_1088_; lean_object* v___x_1089_; 
lean_dec(v_h__13_1080_);
lean_dec(v_h__12_1079_);
lean_dec(v_h__11_1078_);
lean_dec(v_h__10_1077_);
lean_dec(v_h__9_1076_);
lean_dec(v_h__8_1075_);
lean_dec(v_h__7_1074_);
lean_dec(v_h__6_1073_);
lean_dec(v_h__5_1072_);
lean_dec(v_h__4_1071_);
lean_dec(v_h__2_1069_);
lean_dec(v_h__1_1068_);
v_k_1085_ = lean_ctor_get(v_x_1067_, 0);
lean_inc(v_k_1085_);
v_h_1086_ = lean_ctor_get(v_x_1067_, 1);
lean_inc(v_h_1086_);
v_t_1087_ = lean_ctor_get(v_x_1067_, 2);
lean_inc(v_t_1087_);
v_p_1088_ = lean_ctor_get(v_x_1067_, 3);
lean_inc(v_p_1088_);
lean_dec_ref_known(v_x_1067_, 4);
v___x_1089_ = lean_apply_4(v_h__3_1070_, v_k_1085_, v_h_1086_, v_t_1087_, v_p_1088_);
return v___x_1089_;
}
case 3:
{
lean_object* v_t_1090_; lean_object* v_r_1091_; lean_object* v_p_x27_1092_; lean_object* v_p_1093_; lean_object* v___x_1094_; 
lean_dec(v_h__13_1080_);
lean_dec(v_h__12_1079_);
lean_dec(v_h__11_1078_);
lean_dec(v_h__10_1077_);
lean_dec(v_h__9_1076_);
lean_dec(v_h__8_1075_);
lean_dec(v_h__7_1074_);
lean_dec(v_h__6_1073_);
lean_dec(v_h__5_1072_);
lean_dec(v_h__3_1070_);
lean_dec(v_h__2_1069_);
lean_dec(v_h__1_1068_);
v_t_1090_ = lean_ctor_get(v_x_1067_, 0);
lean_inc(v_t_1090_);
v_r_1091_ = lean_ctor_get(v_x_1067_, 1);
lean_inc(v_r_1091_);
v_p_x27_1092_ = lean_ctor_get(v_x_1067_, 2);
lean_inc(v_p_x27_1092_);
v_p_1093_ = lean_ctor_get(v_x_1067_, 3);
lean_inc(v_p_1093_);
lean_dec_ref_known(v_x_1067_, 4);
v___x_1094_ = lean_apply_4(v_h__4_1071_, v_t_1090_, v_r_1091_, v_p_x27_1092_, v_p_1093_);
return v___x_1094_;
}
case 4:
{
lean_object* v_h_1095_; lean_object* v_t_1096_; lean_object* v_p_1097_; lean_object* v_q_1098_; lean_object* v___x_1099_; 
lean_dec(v_h__13_1080_);
lean_dec(v_h__12_1079_);
lean_dec(v_h__11_1078_);
lean_dec(v_h__10_1077_);
lean_dec(v_h__9_1076_);
lean_dec(v_h__8_1075_);
lean_dec(v_h__7_1074_);
lean_dec(v_h__6_1073_);
lean_dec(v_h__4_1071_);
lean_dec(v_h__3_1070_);
lean_dec(v_h__2_1069_);
lean_dec(v_h__1_1068_);
v_h_1095_ = lean_ctor_get(v_x_1067_, 0);
lean_inc(v_h_1095_);
v_t_1096_ = lean_ctor_get(v_x_1067_, 1);
lean_inc(v_t_1096_);
v_p_1097_ = lean_ctor_get(v_x_1067_, 2);
lean_inc(v_p_1097_);
v_q_1098_ = lean_ctor_get(v_x_1067_, 3);
lean_inc(v_q_1098_);
lean_dec_ref_known(v_x_1067_, 4);
v___x_1099_ = lean_apply_4(v_h__5_1072_, v_h_1095_, v_t_1096_, v_p_1097_, v_q_1098_);
return v___x_1099_;
}
case 5:
{
lean_object* v_h_1100_; lean_object* v_t_1101_; lean_object* v_r_1102_; lean_object* v_p_x27_1103_; lean_object* v_p_1104_; lean_object* v___x_1105_; 
lean_dec(v_h__13_1080_);
lean_dec(v_h__12_1079_);
lean_dec(v_h__11_1078_);
lean_dec(v_h__10_1077_);
lean_dec(v_h__9_1076_);
lean_dec(v_h__8_1075_);
lean_dec(v_h__7_1074_);
lean_dec(v_h__5_1072_);
lean_dec(v_h__4_1071_);
lean_dec(v_h__3_1070_);
lean_dec(v_h__2_1069_);
lean_dec(v_h__1_1068_);
v_h_1100_ = lean_ctor_get(v_x_1067_, 0);
lean_inc(v_h_1100_);
v_t_1101_ = lean_ctor_get(v_x_1067_, 1);
lean_inc(v_t_1101_);
v_r_1102_ = lean_ctor_get(v_x_1067_, 2);
lean_inc(v_r_1102_);
v_p_x27_1103_ = lean_ctor_get(v_x_1067_, 3);
lean_inc(v_p_x27_1103_);
v_p_1104_ = lean_ctor_get(v_x_1067_, 4);
lean_inc(v_p_1104_);
lean_dec_ref_known(v_x_1067_, 5);
v___x_1105_ = lean_apply_5(v_h__6_1073_, v_h_1100_, v_t_1101_, v_r_1102_, v_p_x27_1103_, v_p_1104_);
return v___x_1105_;
}
case 6:
{
lean_object* v_h_1106_; lean_object* v_t_1107_; lean_object* v_p_1108_; lean_object* v___x_1109_; 
lean_dec(v_h__13_1080_);
lean_dec(v_h__12_1079_);
lean_dec(v_h__11_1078_);
lean_dec(v_h__10_1077_);
lean_dec(v_h__9_1076_);
lean_dec(v_h__8_1075_);
lean_dec(v_h__6_1073_);
lean_dec(v_h__5_1072_);
lean_dec(v_h__4_1071_);
lean_dec(v_h__3_1070_);
lean_dec(v_h__2_1069_);
lean_dec(v_h__1_1068_);
v_h_1106_ = lean_ctor_get(v_x_1067_, 0);
lean_inc(v_h_1106_);
v_t_1107_ = lean_ctor_get(v_x_1067_, 1);
lean_inc(v_t_1107_);
v_p_1108_ = lean_ctor_get(v_x_1067_, 2);
lean_inc(v_p_1108_);
lean_dec_ref_known(v_x_1067_, 3);
v___x_1109_ = lean_apply_3(v_h__7_1074_, v_h_1106_, v_t_1107_, v_p_1108_);
return v___x_1109_;
}
case 7:
{
lean_object* v_t_1110_; lean_object* v_p_1111_; lean_object* v___x_1112_; 
lean_dec(v_h__13_1080_);
lean_dec(v_h__12_1079_);
lean_dec(v_h__11_1078_);
lean_dec(v_h__10_1077_);
lean_dec(v_h__9_1076_);
lean_dec(v_h__7_1074_);
lean_dec(v_h__6_1073_);
lean_dec(v_h__5_1072_);
lean_dec(v_h__4_1071_);
lean_dec(v_h__3_1070_);
lean_dec(v_h__2_1069_);
lean_dec(v_h__1_1068_);
v_t_1110_ = lean_ctor_get(v_x_1067_, 0);
lean_inc(v_t_1110_);
v_p_1111_ = lean_ctor_get(v_x_1067_, 1);
lean_inc(v_p_1111_);
lean_dec_ref_known(v_x_1067_, 2);
v___x_1112_ = lean_apply_2(v_h__8_1075_, v_t_1110_, v_p_1111_);
return v___x_1112_;
}
case 8:
{
lean_object* v_t_1113_; lean_object* v_r_1114_; lean_object* v_p_x27_1115_; lean_object* v_p_1116_; lean_object* v___x_1117_; 
lean_dec(v_h__13_1080_);
lean_dec(v_h__12_1079_);
lean_dec(v_h__11_1078_);
lean_dec(v_h__10_1077_);
lean_dec(v_h__8_1075_);
lean_dec(v_h__7_1074_);
lean_dec(v_h__6_1073_);
lean_dec(v_h__5_1072_);
lean_dec(v_h__4_1071_);
lean_dec(v_h__3_1070_);
lean_dec(v_h__2_1069_);
lean_dec(v_h__1_1068_);
v_t_1113_ = lean_ctor_get(v_x_1067_, 0);
lean_inc(v_t_1113_);
v_r_1114_ = lean_ctor_get(v_x_1067_, 1);
lean_inc(v_r_1114_);
v_p_x27_1115_ = lean_ctor_get(v_x_1067_, 2);
lean_inc(v_p_x27_1115_);
v_p_1116_ = lean_ctor_get(v_x_1067_, 3);
lean_inc(v_p_1116_);
lean_dec_ref_known(v_x_1067_, 4);
v___x_1117_ = lean_apply_4(v_h__9_1076_, v_t_1113_, v_r_1114_, v_p_x27_1115_, v_p_1116_);
return v___x_1117_;
}
case 9:
{
lean_object* v_h_1118_; lean_object* v_t_1119_; lean_object* v_p_1120_; lean_object* v___x_1121_; 
lean_dec(v_h__13_1080_);
lean_dec(v_h__12_1079_);
lean_dec(v_h__11_1078_);
lean_dec(v_h__9_1076_);
lean_dec(v_h__8_1075_);
lean_dec(v_h__7_1074_);
lean_dec(v_h__6_1073_);
lean_dec(v_h__5_1072_);
lean_dec(v_h__4_1071_);
lean_dec(v_h__3_1070_);
lean_dec(v_h__2_1069_);
lean_dec(v_h__1_1068_);
v_h_1118_ = lean_ctor_get(v_x_1067_, 0);
lean_inc(v_h_1118_);
v_t_1119_ = lean_ctor_get(v_x_1067_, 1);
lean_inc(v_t_1119_);
v_p_1120_ = lean_ctor_get(v_x_1067_, 2);
lean_inc(v_p_1120_);
lean_dec_ref_known(v_x_1067_, 3);
v___x_1121_ = lean_apply_3(v_h__10_1077_, v_h_1118_, v_t_1119_, v_p_1120_);
return v___x_1121_;
}
case 10:
{
lean_object* v_h_1122_; lean_object* v_t_1123_; lean_object* v_p_1124_; lean_object* v_q_1125_; lean_object* v___x_1126_; 
lean_dec(v_h__13_1080_);
lean_dec(v_h__12_1079_);
lean_dec(v_h__10_1077_);
lean_dec(v_h__9_1076_);
lean_dec(v_h__8_1075_);
lean_dec(v_h__7_1074_);
lean_dec(v_h__6_1073_);
lean_dec(v_h__5_1072_);
lean_dec(v_h__4_1071_);
lean_dec(v_h__3_1070_);
lean_dec(v_h__2_1069_);
lean_dec(v_h__1_1068_);
v_h_1122_ = lean_ctor_get(v_x_1067_, 0);
lean_inc(v_h_1122_);
v_t_1123_ = lean_ctor_get(v_x_1067_, 1);
lean_inc(v_t_1123_);
v_p_1124_ = lean_ctor_get(v_x_1067_, 2);
lean_inc(v_p_1124_);
v_q_1125_ = lean_ctor_get(v_x_1067_, 3);
lean_inc(v_q_1125_);
lean_dec_ref_known(v_x_1067_, 4);
v___x_1126_ = lean_apply_4(v_h__11_1078_, v_h_1122_, v_t_1123_, v_p_1124_, v_q_1125_);
return v___x_1126_;
}
case 11:
{
lean_object* v_k_1127_; lean_object* v_h_1128_; lean_object* v_t_1129_; lean_object* v_p_1130_; lean_object* v___x_1131_; 
lean_dec(v_h__13_1080_);
lean_dec(v_h__11_1078_);
lean_dec(v_h__10_1077_);
lean_dec(v_h__9_1076_);
lean_dec(v_h__8_1075_);
lean_dec(v_h__7_1074_);
lean_dec(v_h__6_1073_);
lean_dec(v_h__5_1072_);
lean_dec(v_h__4_1071_);
lean_dec(v_h__3_1070_);
lean_dec(v_h__2_1069_);
lean_dec(v_h__1_1068_);
v_k_1127_ = lean_ctor_get(v_x_1067_, 0);
lean_inc(v_k_1127_);
v_h_1128_ = lean_ctor_get(v_x_1067_, 1);
lean_inc(v_h_1128_);
v_t_1129_ = lean_ctor_get(v_x_1067_, 2);
lean_inc(v_t_1129_);
v_p_1130_ = lean_ctor_get(v_x_1067_, 3);
lean_inc(v_p_1130_);
lean_dec_ref_known(v_x_1067_, 4);
v___x_1131_ = lean_apply_4(v_h__12_1079_, v_k_1127_, v_h_1128_, v_t_1129_, v_p_1130_);
return v___x_1131_;
}
default: 
{
lean_object* v_k_1132_; lean_object* v_h_1133_; lean_object* v_t_1134_; lean_object* v_r_1135_; lean_object* v_p_x27_1136_; lean_object* v_p_1137_; lean_object* v___x_1138_; 
lean_dec(v_h__12_1079_);
lean_dec(v_h__11_1078_);
lean_dec(v_h__10_1077_);
lean_dec(v_h__9_1076_);
lean_dec(v_h__8_1075_);
lean_dec(v_h__7_1074_);
lean_dec(v_h__6_1073_);
lean_dec(v_h__5_1072_);
lean_dec(v_h__4_1071_);
lean_dec(v_h__3_1070_);
lean_dec(v_h__2_1069_);
lean_dec(v_h__1_1068_);
v_k_1132_ = lean_ctor_get(v_x_1067_, 0);
lean_inc(v_k_1132_);
v_h_1133_ = lean_ctor_get(v_x_1067_, 1);
lean_inc(v_h_1133_);
v_t_1134_ = lean_ctor_get(v_x_1067_, 2);
lean_inc(v_t_1134_);
v_r_1135_ = lean_ctor_get(v_x_1067_, 3);
lean_inc(v_r_1135_);
v_p_x27_1136_ = lean_ctor_get(v_x_1067_, 4);
lean_inc(v_p_x27_1136_);
v_p_1137_ = lean_ctor_get(v_x_1067_, 5);
lean_inc(v_p_1137_);
lean_dec_ref_known(v_x_1067_, 6);
v___x_1138_ = lean_apply_6(v_h__13_1080_, v_k_1132_, v_h_1133_, v_t_1134_, v_r_1135_, v_p_x27_1136_, v_p_1137_);
return v___x_1138_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Tags_0__TensorEngine_Programs_Heads_instFintypeTag_match__5_splitter(lean_object* v_H_1139_, lean_object* v_S_1140_, lean_object* v_d_1141_, lean_object* v_T_1142_, lean_object* v_motive_1143_, lean_object* v_x_1144_, lean_object* v_h__1_1145_, lean_object* v_h__2_1146_, lean_object* v_h__3_1147_, lean_object* v_h__4_1148_, lean_object* v_h__5_1149_, lean_object* v_h__6_1150_, lean_object* v_h__7_1151_, lean_object* v_h__8_1152_, lean_object* v_h__9_1153_, lean_object* v_h__10_1154_, lean_object* v_h__11_1155_, lean_object* v_h__12_1156_, lean_object* v_h__13_1157_){
_start:
{
switch(lean_obj_tag(v_x_1144_))
{
case 0:
{
lean_object* v_c_1158_; lean_object* v___x_1159_; 
lean_dec(v_h__13_1157_);
lean_dec(v_h__12_1156_);
lean_dec(v_h__11_1155_);
lean_dec(v_h__10_1154_);
lean_dec(v_h__9_1153_);
lean_dec(v_h__8_1152_);
lean_dec(v_h__7_1151_);
lean_dec(v_h__6_1150_);
lean_dec(v_h__5_1149_);
lean_dec(v_h__4_1148_);
lean_dec(v_h__3_1147_);
lean_dec(v_h__2_1146_);
v_c_1158_ = lean_ctor_get(v_x_1144_, 0);
lean_inc(v_c_1158_);
lean_dec_ref_known(v_x_1144_, 1);
v___x_1159_ = lean_apply_1(v_h__1_1145_, v_c_1158_);
return v___x_1159_;
}
case 1:
{
lean_object* v___x_1160_; lean_object* v___x_1161_; 
lean_dec(v_h__13_1157_);
lean_dec(v_h__12_1156_);
lean_dec(v_h__11_1155_);
lean_dec(v_h__10_1154_);
lean_dec(v_h__9_1153_);
lean_dec(v_h__8_1152_);
lean_dec(v_h__7_1151_);
lean_dec(v_h__6_1150_);
lean_dec(v_h__5_1149_);
lean_dec(v_h__4_1148_);
lean_dec(v_h__3_1147_);
lean_dec(v_h__1_1145_);
v___x_1160_ = lean_box(0);
v___x_1161_ = lean_apply_1(v_h__2_1146_, v___x_1160_);
return v___x_1161_;
}
case 2:
{
lean_object* v_k_1162_; lean_object* v_h_1163_; lean_object* v_t_1164_; lean_object* v_p_1165_; lean_object* v___x_1166_; 
lean_dec(v_h__13_1157_);
lean_dec(v_h__12_1156_);
lean_dec(v_h__11_1155_);
lean_dec(v_h__10_1154_);
lean_dec(v_h__9_1153_);
lean_dec(v_h__8_1152_);
lean_dec(v_h__7_1151_);
lean_dec(v_h__6_1150_);
lean_dec(v_h__5_1149_);
lean_dec(v_h__4_1148_);
lean_dec(v_h__2_1146_);
lean_dec(v_h__1_1145_);
v_k_1162_ = lean_ctor_get(v_x_1144_, 0);
lean_inc(v_k_1162_);
v_h_1163_ = lean_ctor_get(v_x_1144_, 1);
lean_inc(v_h_1163_);
v_t_1164_ = lean_ctor_get(v_x_1144_, 2);
lean_inc(v_t_1164_);
v_p_1165_ = lean_ctor_get(v_x_1144_, 3);
lean_inc(v_p_1165_);
lean_dec_ref_known(v_x_1144_, 4);
v___x_1166_ = lean_apply_4(v_h__3_1147_, v_k_1162_, v_h_1163_, v_t_1164_, v_p_1165_);
return v___x_1166_;
}
case 3:
{
lean_object* v_t_1167_; lean_object* v_r_1168_; lean_object* v_p_x27_1169_; lean_object* v_p_1170_; lean_object* v___x_1171_; 
lean_dec(v_h__13_1157_);
lean_dec(v_h__12_1156_);
lean_dec(v_h__11_1155_);
lean_dec(v_h__10_1154_);
lean_dec(v_h__9_1153_);
lean_dec(v_h__8_1152_);
lean_dec(v_h__7_1151_);
lean_dec(v_h__6_1150_);
lean_dec(v_h__5_1149_);
lean_dec(v_h__3_1147_);
lean_dec(v_h__2_1146_);
lean_dec(v_h__1_1145_);
v_t_1167_ = lean_ctor_get(v_x_1144_, 0);
lean_inc(v_t_1167_);
v_r_1168_ = lean_ctor_get(v_x_1144_, 1);
lean_inc(v_r_1168_);
v_p_x27_1169_ = lean_ctor_get(v_x_1144_, 2);
lean_inc(v_p_x27_1169_);
v_p_1170_ = lean_ctor_get(v_x_1144_, 3);
lean_inc(v_p_1170_);
lean_dec_ref_known(v_x_1144_, 4);
v___x_1171_ = lean_apply_4(v_h__4_1148_, v_t_1167_, v_r_1168_, v_p_x27_1169_, v_p_1170_);
return v___x_1171_;
}
case 4:
{
lean_object* v_h_1172_; lean_object* v_t_1173_; lean_object* v_p_1174_; lean_object* v_q_1175_; lean_object* v___x_1176_; 
lean_dec(v_h__13_1157_);
lean_dec(v_h__12_1156_);
lean_dec(v_h__11_1155_);
lean_dec(v_h__10_1154_);
lean_dec(v_h__9_1153_);
lean_dec(v_h__8_1152_);
lean_dec(v_h__7_1151_);
lean_dec(v_h__6_1150_);
lean_dec(v_h__4_1148_);
lean_dec(v_h__3_1147_);
lean_dec(v_h__2_1146_);
lean_dec(v_h__1_1145_);
v_h_1172_ = lean_ctor_get(v_x_1144_, 0);
lean_inc(v_h_1172_);
v_t_1173_ = lean_ctor_get(v_x_1144_, 1);
lean_inc(v_t_1173_);
v_p_1174_ = lean_ctor_get(v_x_1144_, 2);
lean_inc(v_p_1174_);
v_q_1175_ = lean_ctor_get(v_x_1144_, 3);
lean_inc(v_q_1175_);
lean_dec_ref_known(v_x_1144_, 4);
v___x_1176_ = lean_apply_4(v_h__5_1149_, v_h_1172_, v_t_1173_, v_p_1174_, v_q_1175_);
return v___x_1176_;
}
case 5:
{
lean_object* v_h_1177_; lean_object* v_t_1178_; lean_object* v_r_1179_; lean_object* v_p_x27_1180_; lean_object* v_p_1181_; lean_object* v___x_1182_; 
lean_dec(v_h__13_1157_);
lean_dec(v_h__12_1156_);
lean_dec(v_h__11_1155_);
lean_dec(v_h__10_1154_);
lean_dec(v_h__9_1153_);
lean_dec(v_h__8_1152_);
lean_dec(v_h__7_1151_);
lean_dec(v_h__5_1149_);
lean_dec(v_h__4_1148_);
lean_dec(v_h__3_1147_);
lean_dec(v_h__2_1146_);
lean_dec(v_h__1_1145_);
v_h_1177_ = lean_ctor_get(v_x_1144_, 0);
lean_inc(v_h_1177_);
v_t_1178_ = lean_ctor_get(v_x_1144_, 1);
lean_inc(v_t_1178_);
v_r_1179_ = lean_ctor_get(v_x_1144_, 2);
lean_inc(v_r_1179_);
v_p_x27_1180_ = lean_ctor_get(v_x_1144_, 3);
lean_inc(v_p_x27_1180_);
v_p_1181_ = lean_ctor_get(v_x_1144_, 4);
lean_inc(v_p_1181_);
lean_dec_ref_known(v_x_1144_, 5);
v___x_1182_ = lean_apply_5(v_h__6_1150_, v_h_1177_, v_t_1178_, v_r_1179_, v_p_x27_1180_, v_p_1181_);
return v___x_1182_;
}
case 6:
{
lean_object* v_h_1183_; lean_object* v_t_1184_; lean_object* v_p_1185_; lean_object* v___x_1186_; 
lean_dec(v_h__13_1157_);
lean_dec(v_h__12_1156_);
lean_dec(v_h__11_1155_);
lean_dec(v_h__10_1154_);
lean_dec(v_h__9_1153_);
lean_dec(v_h__8_1152_);
lean_dec(v_h__6_1150_);
lean_dec(v_h__5_1149_);
lean_dec(v_h__4_1148_);
lean_dec(v_h__3_1147_);
lean_dec(v_h__2_1146_);
lean_dec(v_h__1_1145_);
v_h_1183_ = lean_ctor_get(v_x_1144_, 0);
lean_inc(v_h_1183_);
v_t_1184_ = lean_ctor_get(v_x_1144_, 1);
lean_inc(v_t_1184_);
v_p_1185_ = lean_ctor_get(v_x_1144_, 2);
lean_inc(v_p_1185_);
lean_dec_ref_known(v_x_1144_, 3);
v___x_1186_ = lean_apply_3(v_h__7_1151_, v_h_1183_, v_t_1184_, v_p_1185_);
return v___x_1186_;
}
case 7:
{
lean_object* v_t_1187_; lean_object* v_p_1188_; lean_object* v___x_1189_; 
lean_dec(v_h__13_1157_);
lean_dec(v_h__12_1156_);
lean_dec(v_h__11_1155_);
lean_dec(v_h__10_1154_);
lean_dec(v_h__9_1153_);
lean_dec(v_h__7_1151_);
lean_dec(v_h__6_1150_);
lean_dec(v_h__5_1149_);
lean_dec(v_h__4_1148_);
lean_dec(v_h__3_1147_);
lean_dec(v_h__2_1146_);
lean_dec(v_h__1_1145_);
v_t_1187_ = lean_ctor_get(v_x_1144_, 0);
lean_inc(v_t_1187_);
v_p_1188_ = lean_ctor_get(v_x_1144_, 1);
lean_inc(v_p_1188_);
lean_dec_ref_known(v_x_1144_, 2);
v___x_1189_ = lean_apply_2(v_h__8_1152_, v_t_1187_, v_p_1188_);
return v___x_1189_;
}
case 8:
{
lean_object* v_t_1190_; lean_object* v_r_1191_; lean_object* v_p_x27_1192_; lean_object* v_p_1193_; lean_object* v___x_1194_; 
lean_dec(v_h__13_1157_);
lean_dec(v_h__12_1156_);
lean_dec(v_h__11_1155_);
lean_dec(v_h__10_1154_);
lean_dec(v_h__8_1152_);
lean_dec(v_h__7_1151_);
lean_dec(v_h__6_1150_);
lean_dec(v_h__5_1149_);
lean_dec(v_h__4_1148_);
lean_dec(v_h__3_1147_);
lean_dec(v_h__2_1146_);
lean_dec(v_h__1_1145_);
v_t_1190_ = lean_ctor_get(v_x_1144_, 0);
lean_inc(v_t_1190_);
v_r_1191_ = lean_ctor_get(v_x_1144_, 1);
lean_inc(v_r_1191_);
v_p_x27_1192_ = lean_ctor_get(v_x_1144_, 2);
lean_inc(v_p_x27_1192_);
v_p_1193_ = lean_ctor_get(v_x_1144_, 3);
lean_inc(v_p_1193_);
lean_dec_ref_known(v_x_1144_, 4);
v___x_1194_ = lean_apply_4(v_h__9_1153_, v_t_1190_, v_r_1191_, v_p_x27_1192_, v_p_1193_);
return v___x_1194_;
}
case 9:
{
lean_object* v_h_1195_; lean_object* v_t_1196_; lean_object* v_p_1197_; lean_object* v___x_1198_; 
lean_dec(v_h__13_1157_);
lean_dec(v_h__12_1156_);
lean_dec(v_h__11_1155_);
lean_dec(v_h__9_1153_);
lean_dec(v_h__8_1152_);
lean_dec(v_h__7_1151_);
lean_dec(v_h__6_1150_);
lean_dec(v_h__5_1149_);
lean_dec(v_h__4_1148_);
lean_dec(v_h__3_1147_);
lean_dec(v_h__2_1146_);
lean_dec(v_h__1_1145_);
v_h_1195_ = lean_ctor_get(v_x_1144_, 0);
lean_inc(v_h_1195_);
v_t_1196_ = lean_ctor_get(v_x_1144_, 1);
lean_inc(v_t_1196_);
v_p_1197_ = lean_ctor_get(v_x_1144_, 2);
lean_inc(v_p_1197_);
lean_dec_ref_known(v_x_1144_, 3);
v___x_1198_ = lean_apply_3(v_h__10_1154_, v_h_1195_, v_t_1196_, v_p_1197_);
return v___x_1198_;
}
case 10:
{
lean_object* v_h_1199_; lean_object* v_t_1200_; lean_object* v_p_1201_; lean_object* v_q_1202_; lean_object* v___x_1203_; 
lean_dec(v_h__13_1157_);
lean_dec(v_h__12_1156_);
lean_dec(v_h__10_1154_);
lean_dec(v_h__9_1153_);
lean_dec(v_h__8_1152_);
lean_dec(v_h__7_1151_);
lean_dec(v_h__6_1150_);
lean_dec(v_h__5_1149_);
lean_dec(v_h__4_1148_);
lean_dec(v_h__3_1147_);
lean_dec(v_h__2_1146_);
lean_dec(v_h__1_1145_);
v_h_1199_ = lean_ctor_get(v_x_1144_, 0);
lean_inc(v_h_1199_);
v_t_1200_ = lean_ctor_get(v_x_1144_, 1);
lean_inc(v_t_1200_);
v_p_1201_ = lean_ctor_get(v_x_1144_, 2);
lean_inc(v_p_1201_);
v_q_1202_ = lean_ctor_get(v_x_1144_, 3);
lean_inc(v_q_1202_);
lean_dec_ref_known(v_x_1144_, 4);
v___x_1203_ = lean_apply_4(v_h__11_1155_, v_h_1199_, v_t_1200_, v_p_1201_, v_q_1202_);
return v___x_1203_;
}
case 11:
{
lean_object* v_k_1204_; lean_object* v_h_1205_; lean_object* v_t_1206_; lean_object* v_p_1207_; lean_object* v___x_1208_; 
lean_dec(v_h__13_1157_);
lean_dec(v_h__11_1155_);
lean_dec(v_h__10_1154_);
lean_dec(v_h__9_1153_);
lean_dec(v_h__8_1152_);
lean_dec(v_h__7_1151_);
lean_dec(v_h__6_1150_);
lean_dec(v_h__5_1149_);
lean_dec(v_h__4_1148_);
lean_dec(v_h__3_1147_);
lean_dec(v_h__2_1146_);
lean_dec(v_h__1_1145_);
v_k_1204_ = lean_ctor_get(v_x_1144_, 0);
lean_inc(v_k_1204_);
v_h_1205_ = lean_ctor_get(v_x_1144_, 1);
lean_inc(v_h_1205_);
v_t_1206_ = lean_ctor_get(v_x_1144_, 2);
lean_inc(v_t_1206_);
v_p_1207_ = lean_ctor_get(v_x_1144_, 3);
lean_inc(v_p_1207_);
lean_dec_ref_known(v_x_1144_, 4);
v___x_1208_ = lean_apply_4(v_h__12_1156_, v_k_1204_, v_h_1205_, v_t_1206_, v_p_1207_);
return v___x_1208_;
}
default: 
{
lean_object* v_k_1209_; lean_object* v_h_1210_; lean_object* v_t_1211_; lean_object* v_r_1212_; lean_object* v_p_x27_1213_; lean_object* v_p_1214_; lean_object* v___x_1215_; 
lean_dec(v_h__12_1156_);
lean_dec(v_h__11_1155_);
lean_dec(v_h__10_1154_);
lean_dec(v_h__9_1153_);
lean_dec(v_h__8_1152_);
lean_dec(v_h__7_1151_);
lean_dec(v_h__6_1150_);
lean_dec(v_h__5_1149_);
lean_dec(v_h__4_1148_);
lean_dec(v_h__3_1147_);
lean_dec(v_h__2_1146_);
lean_dec(v_h__1_1145_);
v_k_1209_ = lean_ctor_get(v_x_1144_, 0);
lean_inc(v_k_1209_);
v_h_1210_ = lean_ctor_get(v_x_1144_, 1);
lean_inc(v_h_1210_);
v_t_1211_ = lean_ctor_get(v_x_1144_, 2);
lean_inc(v_t_1211_);
v_r_1212_ = lean_ctor_get(v_x_1144_, 3);
lean_inc(v_r_1212_);
v_p_x27_1213_ = lean_ctor_get(v_x_1144_, 4);
lean_inc(v_p_x27_1213_);
v_p_1214_ = lean_ctor_get(v_x_1144_, 5);
lean_inc(v_p_1214_);
lean_dec_ref_known(v_x_1144_, 6);
v___x_1215_ = lean_apply_6(v_h__13_1157_, v_k_1209_, v_h_1210_, v_t_1211_, v_r_1212_, v_p_x27_1213_, v_p_1214_);
return v___x_1215_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Tags_0__TensorEngine_Programs_Heads_instFintypeTag_match__5_splitter___boxed(lean_object** _args){
lean_object* v_H_1216_ = _args[0];
lean_object* v_S_1217_ = _args[1];
lean_object* v_d_1218_ = _args[2];
lean_object* v_T_1219_ = _args[3];
lean_object* v_motive_1220_ = _args[4];
lean_object* v_x_1221_ = _args[5];
lean_object* v_h__1_1222_ = _args[6];
lean_object* v_h__2_1223_ = _args[7];
lean_object* v_h__3_1224_ = _args[8];
lean_object* v_h__4_1225_ = _args[9];
lean_object* v_h__5_1226_ = _args[10];
lean_object* v_h__6_1227_ = _args[11];
lean_object* v_h__7_1228_ = _args[12];
lean_object* v_h__8_1229_ = _args[13];
lean_object* v_h__9_1230_ = _args[14];
lean_object* v_h__10_1231_ = _args[15];
lean_object* v_h__11_1232_ = _args[16];
lean_object* v_h__12_1233_ = _args[17];
lean_object* v_h__13_1234_ = _args[18];
_start:
{
lean_object* v_res_1235_; 
v_res_1235_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Tags_0__TensorEngine_Programs_Heads_instFintypeTag_match__5_splitter(v_H_1216_, v_S_1217_, v_d_1218_, v_T_1219_, v_motive_1220_, v_x_1221_, v_h__1_1222_, v_h__2_1223_, v_h__3_1224_, v_h__4_1225_, v_h__5_1226_, v_h__6_1227_, v_h__7_1228_, v_h__8_1229_, v_h__9_1230_, v_h__10_1231_, v_h__11_1232_, v_h__12_1233_, v_h__13_1234_);
lean_dec(v_T_1219_);
lean_dec(v_d_1218_);
lean_dec(v_S_1217_);
lean_dec(v_H_1216_);
return v_res_1235_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__7(lean_object* v_self_1236_, lean_object* v___y_1237_){
_start:
{
lean_object* v_toFun_1238_; lean_object* v___x_1239_; 
v_toFun_1238_ = lean_ctor_get(v_self_1236_, 0);
lean_inc(v_toFun_1238_);
lean_dec_ref(v_self_1236_);
v___x_1239_ = lean_apply_1(v_toFun_1238_, v___y_1237_);
return v___x_1239_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__5(lean_object* v_T_1240_, lean_object* v___f_1241_, lean_object* v_i_1242_){
_start:
{
lean_object* v___x_1243_; lean_object* v___x_1244_; lean_object* v___x_1245_; lean_object* v___x_1246_; 
v___x_1243_ = lean_unsigned_to_nat(1u);
v___x_1244_ = lean_nat_add(v_T_1240_, v___x_1243_);
v___x_1245_ = l_List_finRange(v___x_1244_);
v___x_1246_ = lp_mathlib_Sigma_instFintype___redArg(v___f_1241_, v___x_1245_);
return v___x_1246_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__5___boxed(lean_object* v_T_1247_, lean_object* v___f_1248_, lean_object* v_i_1249_){
_start:
{
lean_object* v_res_1250_; 
v_res_1250_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__5(v_T_1247_, v___f_1248_, v_i_1249_);
lean_dec(v_i_1249_);
lean_dec(v_T_1247_);
return v_res_1250_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__6(lean_object* v___x_1251_, lean_object* v___y_1252_){
_start:
{
lean_object* v_toFun_1253_; lean_object* v___x_1254_; 
v_toFun_1253_ = lean_ctor_get(v___x_1251_, 0);
lean_inc(v_toFun_1253_);
lean_dec_ref(v___x_1251_);
v___x_1254_ = lean_apply_1(v_toFun_1253_, v___y_1252_);
return v___x_1254_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__3(lean_object* v___f_1255_, lean_object* v_x_1256_){
_start:
{
lean_object* v___x_1257_; 
v___x_1257_ = lean_apply_1(v___f_1255_, v_x_1256_);
return v___x_1257_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__2___closed__1(void){
_start:
{
lean_object* v___x_1259_; 
v___x_1259_ = lp_mathlib_Equiv_refl(lean_box(0));
return v___x_1259_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__2(lean_object* v_rk_1260_, lean_object* v_enc_1261_, lean_object* v___f_1262_, lean_object* v_a_1263_, lean_object* v___f_1264_, lean_object* v_a_1265_){
_start:
{
lean_object* v___x_1266_; lean_object* v___x_1267_; lean_object* v___x_1268_; lean_object* v___x_1269_; lean_object* v___x_1270_; lean_object* v___x_1271_; lean_object* v___x_1272_; lean_object* v___x_1273_; lean_object* v___x_1274_; lean_object* v___x_1275_; uint8_t v___x_1276_; 
v___x_1266_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__2___closed__0));
v___x_1267_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__2___closed__1, &lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__2___closed__1_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__2___closed__1);
lean_inc_ref(v_rk_1260_);
lean_inc(v_a_1265_);
v___x_1268_ = lean_apply_1(v_rk_1260_, v_a_1265_);
lean_inc_ref(v_enc_1261_);
v___x_1269_ = lean_apply_1(v_enc_1261_, v_a_1265_);
v___x_1270_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1270_, 0, v___x_1268_);
lean_ctor_set(v___x_1270_, 1, v___x_1269_);
lean_inc_ref(v___f_1262_);
v___x_1271_ = lean_apply_2(v___f_1262_, v___x_1267_, v___x_1270_);
lean_inc(v_a_1263_);
v___x_1272_ = lean_apply_1(v_rk_1260_, v_a_1263_);
v___x_1273_ = lean_apply_1(v_enc_1261_, v_a_1263_);
v___x_1274_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1274_, 0, v___x_1272_);
lean_ctor_set(v___x_1274_, 1, v___x_1273_);
v___x_1275_ = lean_apply_2(v___f_1262_, v___x_1267_, v___x_1274_);
v___x_1276_ = lp_mathlib_Prod_Lex_decidable___redArg(v___f_1264_, v___x_1266_, v___x_1266_, v___x_1271_, v___x_1275_);
return v___x_1276_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__2___boxed(lean_object* v_rk_1277_, lean_object* v_enc_1278_, lean_object* v___f_1279_, lean_object* v_a_1280_, lean_object* v___f_1281_, lean_object* v_a_1282_){
_start:
{
uint8_t v_res_1283_; lean_object* v_r_1284_; 
v_res_1283_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__2(v_rk_1277_, v_enc_1278_, v___f_1279_, v_a_1280_, v___f_1281_, v_a_1282_);
v_r_1284_ = lean_box(v_res_1283_);
return v_r_1284_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__4(lean_object* v___x_1285_, lean_object* v___f_1286_, lean_object* v_x_1287_){
_start:
{
lean_object* v___x_1288_; 
v___x_1288_ = lp_mathlib_Finset_sigma___redArg(v___x_1285_, v___f_1286_);
return v___x_1288_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__4___boxed(lean_object* v___x_1289_, lean_object* v___f_1290_, lean_object* v_x_1291_){
_start:
{
lean_object* v_res_1292_; 
v_res_1292_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__4(v___x_1289_, v___f_1290_, v_x_1291_);
lean_dec(v_x_1291_);
return v_res_1292_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__1(lean_object* v_S_1293_, lean_object* v___f_1294_, lean_object* v_x_1295_){
_start:
{
lean_object* v___x_1296_; lean_object* v___x_1297_; 
v___x_1296_ = l_List_finRange(v_S_1293_);
v___x_1297_ = lp_mathlib_Finset_sigma___redArg(v___x_1296_, v___f_1294_);
return v___x_1297_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__1___boxed(lean_object* v_S_1298_, lean_object* v___f_1299_, lean_object* v_x_1300_){
_start:
{
lean_object* v_res_1301_; 
v_res_1301_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__1(v_S_1298_, v___f_1299_, v_x_1300_);
lean_dec(v_x_1300_);
return v_res_1301_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__0(lean_object* v_S_1302_, lean_object* v_x_1303_){
_start:
{
lean_object* v___x_1304_; 
v___x_1304_ = l_List_finRange(v_S_1302_);
return v___x_1304_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__0___boxed(lean_object* v_S_1305_, lean_object* v_x_1306_){
_start:
{
lean_object* v_res_1307_; 
v_res_1307_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__0(v_S_1305_, v_x_1306_);
lean_dec(v_x_1306_);
return v_res_1307_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__12(lean_object* v_H_1308_, lean_object* v___f_1309_, lean_object* v_x_1310_){
_start:
{
lean_object* v___x_1311_; lean_object* v___x_1312_; 
v___x_1311_ = l_List_finRange(v_H_1308_);
v___x_1312_ = lp_mathlib_Finset_sigma___redArg(v___x_1311_, v___f_1309_);
return v___x_1312_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__12___boxed(lean_object* v_H_1313_, lean_object* v___f_1314_, lean_object* v_x_1315_){
_start:
{
lean_object* v_res_1316_; 
v_res_1316_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__12(v_H_1313_, v___f_1314_, v_x_1315_);
lean_dec(v_x_1315_);
return v_res_1316_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0(lean_object* v_H_1322_, lean_object* v_S_1323_, lean_object* v_d_1324_, lean_object* v_T_1325_, lean_object* v_rk_1326_, lean_object* v_enc_1327_, lean_object* v_a_1328_){
_start:
{
lean_object* v___f_1329_; lean_object* v___f_1330_; lean_object* v___f_1331_; lean_object* v___f_1332_; lean_object* v___f_1333_; lean_object* v___x_1334_; lean_object* v___f_1335_; lean_object* v___f_1336_; lean_object* v___f_1337_; lean_object* v___f_1338_; lean_object* v___f_1339_; lean_object* v___f_1340_; lean_object* v___f_1341_; lean_object* v___x_1342_; lean_object* v___x_1343_; lean_object* v___x_1344_; lean_object* v___f_1345_; lean_object* v___x_1346_; lean_object* v___x_1347_; lean_object* v___x_1348_; lean_object* v___x_1349_; lean_object* v___x_1350_; lean_object* v___f_1351_; lean_object* v___f_1352_; lean_object* v___f_1353_; lean_object* v___x_1354_; lean_object* v___x_1355_; lean_object* v___f_1356_; lean_object* v___f_1357_; lean_object* v___x_1358_; lean_object* v___x_1359_; lean_object* v___x_1360_; lean_object* v___x_1361_; lean_object* v___x_1362_; lean_object* v___x_1363_; lean_object* v___x_1364_; lean_object* v___x_1365_; lean_object* v___x_1366_; lean_object* v___x_1367_; lean_object* v___x_1368_; lean_object* v___x_1369_; lean_object* v___x_1370_; lean_object* v___x_1371_; lean_object* v___x_1372_; lean_object* v___x_1373_; lean_object* v___x_1374_; lean_object* v___x_1375_; lean_object* v___x_1376_; lean_object* v___x_1377_; lean_object* v___x_1378_; 
lean_inc_n(v_S_1323_, 3);
v___f_1329_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__0___boxed), 2, 1);
lean_closure_set(v___f_1329_, 0, v_S_1323_);
lean_inc_ref_n(v___f_1329_, 2);
v___f_1330_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__1___boxed), 3, 2);
lean_closure_set(v___f_1330_, 0, v_S_1323_);
lean_closure_set(v___f_1330_, 1, v___f_1329_);
v___f_1331_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___closed__0));
v___f_1332_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___closed__1));
v___f_1333_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__2___boxed), 6, 5);
lean_closure_set(v___f_1333_, 0, v_rk_1326_);
lean_closure_set(v___f_1333_, 1, v_enc_1327_);
lean_closure_set(v___f_1333_, 2, v___f_1331_);
lean_closure_set(v___f_1333_, 3, v_a_1328_);
lean_closure_set(v___f_1333_, 4, v___f_1332_);
v___x_1334_ = l_List_finRange(v_S_1323_);
lean_inc(v___x_1334_);
v___f_1335_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__0___boxed), 2, 1);
lean_closure_set(v___f_1335_, 0, v___x_1334_);
lean_inc_ref(v___f_1335_);
v___f_1336_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___lam__3___boxed), 3, 2);
lean_closure_set(v___f_1336_, 0, v___f_1335_);
lean_closure_set(v___f_1336_, 1, v___x_1334_);
lean_inc_n(v_T_1325_, 2);
v___f_1337_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__5___boxed), 3, 2);
lean_closure_set(v___f_1337_, 0, v_T_1325_);
lean_closure_set(v___f_1337_, 1, v___f_1336_);
v___f_1338_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__3), 2, 1);
lean_closure_set(v___f_1338_, 0, v___f_1337_);
v___f_1339_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__5___boxed), 3, 2);
lean_closure_set(v___f_1339_, 0, v_T_1325_);
lean_closure_set(v___f_1339_, 1, v___f_1335_);
v___f_1340_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__3), 2, 1);
lean_closure_set(v___f_1340_, 0, v___f_1339_);
lean_inc_ref(v___f_1340_);
lean_inc(v_H_1322_);
v___f_1341_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__12___boxed), 3, 2);
lean_closure_set(v___f_1341_, 0, v_H_1322_);
lean_closure_set(v___f_1341_, 1, v___f_1340_);
v___x_1342_ = lean_unsigned_to_nat(1u);
v___x_1343_ = lean_nat_add(v_T_1325_, v___x_1342_);
v___x_1344_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv(v_H_1322_, v_S_1323_, v_d_1324_, v_T_1325_);
lean_dec(v_T_1325_);
lean_dec(v_S_1323_);
v___f_1345_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__6), 2, 1);
lean_closure_set(v___f_1345_, 0, v___x_1344_);
v___x_1346_ = l_List_finRange(v_d_1324_);
v___x_1347_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___closed__2));
v___x_1348_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___closed__0, &lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_Heads_instFintypeTag___closed__0);
v___x_1349_ = lp_mathlib_Finset_sigma___redArg(v___x_1348_, v___f_1341_);
v___x_1350_ = l_List_finRange(v___x_1343_);
lean_inc_n(v___x_1350_, 4);
v___f_1351_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__4___boxed), 3, 2);
lean_closure_set(v___f_1351_, 0, v___x_1350_);
lean_closure_set(v___f_1351_, 1, v___f_1330_);
lean_inc_ref(v___f_1338_);
v___f_1352_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__4___boxed), 3, 2);
lean_closure_set(v___f_1352_, 0, v___x_1350_);
lean_closure_set(v___f_1352_, 1, v___f_1338_);
v___f_1353_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__4___boxed), 3, 2);
lean_closure_set(v___f_1353_, 0, v___x_1350_);
lean_closure_set(v___f_1353_, 1, v___f_1329_);
v___x_1354_ = lp_mathlib_Finset_sigma___redArg(v___x_1350_, v___f_1338_);
v___x_1355_ = l_List_finRange(v_H_1322_);
lean_inc_ref(v___f_1352_);
lean_inc_n(v___x_1355_, 4);
v___f_1356_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__4___boxed), 3, 2);
lean_closure_set(v___f_1356_, 0, v___x_1355_);
lean_closure_set(v___f_1356_, 1, v___f_1352_);
v___f_1357_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0___lam__4___boxed), 3, 2);
lean_closure_set(v___f_1357_, 0, v___x_1355_);
lean_closure_set(v___f_1357_, 1, v___f_1340_);
v___x_1358_ = lp_mathlib_Finset_sigma___redArg(v___x_1355_, v___f_1351_);
v___x_1359_ = lp_mathlib_Finset_sigma___redArg(v___x_1355_, v___f_1352_);
v___x_1360_ = lp_mathlib_Finset_sigma___redArg(v___x_1355_, v___f_1353_);
v___x_1361_ = lp_mathlib_Finset_sigma___redArg(v___x_1350_, v___f_1329_);
v___x_1362_ = lp_mathlib_Finset_sigma___redArg(v___x_1348_, v___f_1357_);
v___x_1363_ = lp_mathlib_Finset_sigma___redArg(v___x_1348_, v___f_1356_);
v___x_1364_ = lp_mathlib_Multiset_disjSum___redArg(v___x_1362_, v___x_1363_);
lean_inc(v___x_1358_);
v___x_1365_ = lp_mathlib_Multiset_disjSum___redArg(v___x_1358_, v___x_1364_);
lean_inc(v___x_1360_);
v___x_1366_ = lp_mathlib_Multiset_disjSum___redArg(v___x_1360_, v___x_1365_);
lean_inc(v___x_1354_);
v___x_1367_ = lp_mathlib_Multiset_disjSum___redArg(v___x_1354_, v___x_1366_);
v___x_1368_ = lp_mathlib_Multiset_disjSum___redArg(v___x_1361_, v___x_1367_);
v___x_1369_ = lp_mathlib_Multiset_disjSum___redArg(v___x_1360_, v___x_1368_);
v___x_1370_ = lp_mathlib_Multiset_disjSum___redArg(v___x_1359_, v___x_1369_);
v___x_1371_ = lp_mathlib_Multiset_disjSum___redArg(v___x_1358_, v___x_1370_);
v___x_1372_ = lp_mathlib_Multiset_disjSum___redArg(v___x_1354_, v___x_1371_);
v___x_1373_ = lp_mathlib_Multiset_disjSum___redArg(v___x_1349_, v___x_1372_);
v___x_1374_ = lp_mathlib_Multiset_disjSum___redArg(v___x_1347_, v___x_1373_);
v___x_1375_ = lp_mathlib_Multiset_disjSum___redArg(v___x_1346_, v___x_1374_);
v___x_1376_ = lp_mathlib_Finset_map___redArg(v___f_1345_, v___x_1375_);
v___x_1377_ = lp_mathlib_Multiset_filter___redArg(v___f_1333_, v___x_1376_);
v___x_1378_ = l_List_lengthTR___redArg(v___x_1377_);
lean_dec(v___x_1377_);
return v___x_1378_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0___redArg___lam__0(lean_object* v_H_1379_, lean_object* v_S_1380_, lean_object* v_d_1381_, lean_object* v_T_1382_, lean_object* v_rk_1383_, lean_object* v_enc_1384_, lean_object* v___y_1385_){
_start:
{
lean_object* v___x_1386_; 
v___x_1386_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0_spec__0(v_H_1379_, v_S_1380_, v_d_1381_, v_T_1382_, v_rk_1383_, v_enc_1384_, v___y_1385_);
return v___x_1386_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0___redArg(lean_object* v_H_1387_, lean_object* v_S_1388_, lean_object* v_d_1389_, lean_object* v_T_1390_, lean_object* v_rk_1391_, lean_object* v_enc_1392_){
_start:
{
lean_object* v___f_1393_; lean_object* v___x_1394_; 
lean_inc_ref(v_rk_1391_);
v___f_1393_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0___redArg___lam__0), 7, 6);
lean_closure_set(v___f_1393_, 0, v_H_1387_);
lean_closure_set(v___f_1393_, 1, v_S_1388_);
lean_closure_set(v___f_1393_, 2, v_d_1389_);
lean_closure_set(v___f_1393_, 3, v_T_1390_);
lean_closure_set(v___f_1393_, 4, v_rk_1391_);
lean_closure_set(v___f_1393_, 5, v_enc_1392_);
v___x_1394_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1394_, 0, v___f_1393_);
lean_ctor_set(v___x_1394_, 1, v_rk_1391_);
return v___x_1394_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_numbering(lean_object* v_H_1395_, lean_object* v_S_1396_, lean_object* v_d_1397_, lean_object* v_T_1398_){
_start:
{
lean_object* v___x_1399_; lean_object* v___x_1400_; lean_object* v___x_1401_; 
lean_inc_n(v_T_1398_, 2);
lean_inc_n(v_d_1397_, 2);
lean_inc_n(v_S_1396_, 2);
lean_inc_n(v_H_1395_, 2);
v___x_1399_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_Tag_rk___boxed), 5, 4);
lean_closure_set(v___x_1399_, 0, v_H_1395_);
lean_closure_set(v___x_1399_, 1, v_S_1396_);
lean_closure_set(v___x_1399_, 2, v_d_1397_);
lean_closure_set(v___x_1399_, 3, v_T_1398_);
v___x_1400_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_Tag_enc___boxed), 5, 4);
lean_closure_set(v___x_1400_, 0, v_H_1395_);
lean_closure_set(v___x_1400_, 1, v_S_1396_);
lean_closure_set(v___x_1400_, 2, v_d_1397_);
lean_closure_set(v___x_1400_, 3, v_T_1398_);
v___x_1401_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0___redArg(v_H_1395_, v_S_1396_, v_d_1397_, v_T_1398_, v___x_1399_, v___x_1400_);
return v___x_1401_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0(lean_object* v_H_1402_, lean_object* v_S_1403_, lean_object* v_d_1404_, lean_object* v_T_1405_, lean_object* v_rk_1406_, lean_object* v_enc_1407_, lean_object* v_henc_1408_){
_start:
{
lean_object* v___x_1409_; 
v___x_1409_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_Heads_numbering_spec__0___redArg(v_H_1402_, v_S_1403_, v_d_1404_, v_T_1405_, v_rk_1406_, v_enc_1407_);
return v___x_1409_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Classes(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionHeads_Tags(uint8_t builtin) {
lean_object * res;
if (_G_initialized) return lean_io_result_mk_ok(lean_box(0));
_G_initialized = true;
lean_initialize();
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Classes(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
