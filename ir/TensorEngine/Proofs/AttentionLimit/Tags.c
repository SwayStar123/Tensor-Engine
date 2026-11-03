// Lean compiler output
// Module: TensorEngine.Proofs.AttentionLimit.Tags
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
extern lean_object* lp_mathlib_PUnit_fintype;
lean_object* l_List_finRange(lean_object*);
lean_object* lp_mathlib_Sigma_instFintype___redArg(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lp_mathlib_Multiset_disjSum___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Fintype_ofEquiv___redArg(lean_object*, lean_object*);
lean_object* l_Nat_decEq___boxed(lean_object*, lean_object*);
lean_object* l_Nat_decLt___boxed(lean_object*, lean_object*);
lean_object* lp_mathlib_Equiv_refl(lean_object*);
uint8_t lp_mathlib_Prod_Lex_decidable___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Finset_sigma___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Finset_map___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Multiset_filter___redArg(lean_object*, lean_object*);
lean_object* l_List_lengthTR___redArg(lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lp_mathlib_Nat_pair(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorIdx___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorIdx___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorIdx(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorIdx___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_emb_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_emb_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_emb_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_rd_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_rd_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_rd_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_gh_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_gh_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_gh_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fq_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fq_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fq_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fk_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fk_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fk_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fv_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fv_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fv_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_sc_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_sc_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_sc_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_aa_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_aa_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_aa_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fo_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fo_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fo_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fm_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fm_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fm_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_yy_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_yy_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_yy_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_bo_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_bo_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_bo_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_dp_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_dp_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_dp_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AttnNet_instDecidableEqTag_decEq___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_instDecidableEqTag_decEq___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AttnNet_instDecidableEqTag_decEq(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_instDecidableEqTag_decEq___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AttnNet_instDecidableEqTag___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_instDecidableEqTag___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AttnNet_instDecidableEqTag(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_instDecidableEqTag___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___lam__0(lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___lam__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___lam__1___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___lam__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___lam__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___lam__1___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___lam__1___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___lam__1___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___lam__1(lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___lam__0, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___lam__1, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_instFintypeTag___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_instFintypeTag___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_instFintypeTag___lam__2(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_instFintypeTag___lam__2___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_instFintypeTag(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_instFintypeTag___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_rk___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_rk___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_rk(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_rk___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_enc___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_enc___redArg___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_enc___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_enc___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_enc(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_enc___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Tags_0__TensorEngine_Programs_AttnNet_instFintypeTag_match__5_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Tags_0__TensorEngine_Programs_AttnNet_instFintypeTag_match__5_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Tags_0__TensorEngine_Programs_AttnNet_instFintypeTag_match__5_splitter___boxed(lean_object**);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__3(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__5(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__5___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__4(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__4___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__0___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__2___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_Nat_decLt___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__2___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__2___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__2___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__2___closed__1;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__1, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_Nat_decEq___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_numbering(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorIdx___redArg(lean_object* v_x_1_){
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorIdx___redArg___boxed(lean_object* v_x_15_){
_start:
{
lean_object* v_res_16_; 
v_res_16_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorIdx___redArg(v_x_15_);
lean_dec(v_x_15_);
return v_res_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorIdx(lean_object* v_S_17_, lean_object* v_d_18_, lean_object* v_T_19_, lean_object* v_x_20_){
_start:
{
lean_object* v___x_21_; 
v___x_21_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorIdx___redArg(v_x_20_);
return v___x_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorIdx___boxed(lean_object* v_S_22_, lean_object* v_d_23_, lean_object* v_T_24_, lean_object* v_x_25_){
_start:
{
lean_object* v_res_26_; 
v_res_26_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorIdx(v_S_22_, v_d_23_, v_T_24_, v_x_25_);
lean_dec(v_x_25_);
lean_dec(v_T_24_);
lean_dec(v_d_23_);
lean_dec(v_S_22_);
return v_res_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(lean_object* v_t_27_, lean_object* v_k_28_){
_start:
{
switch(lean_obj_tag(v_t_27_))
{
case 1:
{
return v_k_28_;
}
case 2:
{
lean_object* v_p_29_; lean_object* v_p_x27_30_; lean_object* v___x_31_; 
v_p_29_ = lean_ctor_get(v_t_27_, 0);
lean_inc(v_p_29_);
v_p_x27_30_ = lean_ctor_get(v_t_27_, 1);
lean_inc(v_p_x27_30_);
lean_dec_ref_known(v_t_27_, 2);
v___x_31_ = lean_apply_2(v_k_28_, v_p_29_, v_p_x27_30_);
return v___x_31_;
}
case 6:
{
lean_object* v_t_32_; lean_object* v_p_33_; lean_object* v_q_34_; lean_object* v___x_35_; 
v_t_32_ = lean_ctor_get(v_t_27_, 0);
lean_inc(v_t_32_);
v_p_33_ = lean_ctor_get(v_t_27_, 1);
lean_inc(v_p_33_);
v_q_34_ = lean_ctor_get(v_t_27_, 2);
lean_inc(v_q_34_);
lean_dec_ref_known(v_t_27_, 3);
v___x_35_ = lean_apply_3(v_k_28_, v_t_32_, v_p_33_, v_q_34_);
return v___x_35_;
}
case 7:
{
lean_object* v_t_36_; lean_object* v_r_37_; lean_object* v_p_x27_38_; lean_object* v_p_39_; lean_object* v___x_40_; 
v_t_36_ = lean_ctor_get(v_t_27_, 0);
lean_inc(v_t_36_);
v_r_37_ = lean_ctor_get(v_t_27_, 1);
lean_inc(v_r_37_);
v_p_x27_38_ = lean_ctor_get(v_t_27_, 2);
lean_inc(v_p_x27_38_);
v_p_39_ = lean_ctor_get(v_t_27_, 3);
lean_inc(v_p_39_);
lean_dec_ref_known(v_t_27_, 4);
v___x_40_ = lean_apply_4(v_k_28_, v_t_36_, v_r_37_, v_p_x27_38_, v_p_39_);
return v___x_40_;
}
case 8:
{
lean_object* v_t_41_; lean_object* v_p_42_; lean_object* v___x_43_; 
v_t_41_ = lean_ctor_get(v_t_27_, 0);
lean_inc(v_t_41_);
v_p_42_ = lean_ctor_get(v_t_27_, 1);
lean_inc(v_p_42_);
lean_dec_ref_known(v_t_27_, 2);
v___x_43_ = lean_apply_2(v_k_28_, v_t_41_, v_p_42_);
return v___x_43_;
}
case 9:
{
lean_object* v_t_44_; lean_object* v_p_45_; lean_object* v___x_46_; 
v_t_44_ = lean_ctor_get(v_t_27_, 0);
lean_inc(v_t_44_);
v_p_45_ = lean_ctor_get(v_t_27_, 1);
lean_inc(v_p_45_);
lean_dec_ref_known(v_t_27_, 2);
v___x_46_ = lean_apply_2(v_k_28_, v_t_44_, v_p_45_);
return v___x_46_;
}
case 10:
{
lean_object* v_t_47_; lean_object* v_r_48_; lean_object* v_p_x27_49_; lean_object* v_p_50_; lean_object* v___x_51_; 
v_t_47_ = lean_ctor_get(v_t_27_, 0);
lean_inc(v_t_47_);
v_r_48_ = lean_ctor_get(v_t_27_, 1);
lean_inc(v_r_48_);
v_p_x27_49_ = lean_ctor_get(v_t_27_, 2);
lean_inc(v_p_x27_49_);
v_p_50_ = lean_ctor_get(v_t_27_, 3);
lean_inc(v_p_50_);
lean_dec_ref_known(v_t_27_, 4);
v___x_51_ = lean_apply_4(v_k_28_, v_t_47_, v_r_48_, v_p_x27_49_, v_p_50_);
return v___x_51_;
}
case 11:
{
lean_object* v_t_52_; lean_object* v_p_53_; lean_object* v___x_54_; 
v_t_52_ = lean_ctor_get(v_t_27_, 0);
lean_inc(v_t_52_);
v_p_53_ = lean_ctor_get(v_t_27_, 1);
lean_inc(v_p_53_);
lean_dec_ref_known(v_t_27_, 2);
v___x_54_ = lean_apply_2(v_k_28_, v_t_52_, v_p_53_);
return v___x_54_;
}
case 12:
{
lean_object* v_t_55_; lean_object* v_p_56_; lean_object* v_q_57_; lean_object* v___x_58_; 
v_t_55_ = lean_ctor_get(v_t_27_, 0);
lean_inc(v_t_55_);
v_p_56_ = lean_ctor_get(v_t_27_, 1);
lean_inc(v_p_56_);
v_q_57_ = lean_ctor_get(v_t_27_, 2);
lean_inc(v_q_57_);
lean_dec_ref_known(v_t_27_, 3);
v___x_58_ = lean_apply_3(v_k_28_, v_t_55_, v_p_56_, v_q_57_);
return v___x_58_;
}
default: 
{
lean_object* v_c_59_; lean_object* v___x_60_; 
v_c_59_ = lean_ctor_get(v_t_27_, 0);
lean_inc(v_c_59_);
lean_dec(v_t_27_);
v___x_60_ = lean_apply_1(v_k_28_, v_c_59_);
return v___x_60_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim(lean_object* v_S_61_, lean_object* v_d_62_, lean_object* v_T_63_, lean_object* v_motive_64_, lean_object* v_ctorIdx_65_, lean_object* v_t_66_, lean_object* v_h_67_, lean_object* v_k_68_){
_start:
{
lean_object* v___x_69_; 
v___x_69_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_66_, v_k_68_);
return v___x_69_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___boxed(lean_object* v_S_70_, lean_object* v_d_71_, lean_object* v_T_72_, lean_object* v_motive_73_, lean_object* v_ctorIdx_74_, lean_object* v_t_75_, lean_object* v_h_76_, lean_object* v_k_77_){
_start:
{
lean_object* v_res_78_; 
v_res_78_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim(v_S_70_, v_d_71_, v_T_72_, v_motive_73_, v_ctorIdx_74_, v_t_75_, v_h_76_, v_k_77_);
lean_dec(v_ctorIdx_74_);
lean_dec(v_T_72_);
lean_dec(v_d_71_);
lean_dec(v_S_70_);
return v_res_78_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_emb_elim___redArg(lean_object* v_t_79_, lean_object* v_emb_80_){
_start:
{
lean_object* v___x_81_; 
v___x_81_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_79_, v_emb_80_);
return v___x_81_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_emb_elim(lean_object* v_S_82_, lean_object* v_d_83_, lean_object* v_T_84_, lean_object* v_motive_85_, lean_object* v_t_86_, lean_object* v_h_87_, lean_object* v_emb_88_){
_start:
{
lean_object* v___x_89_; 
v___x_89_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_86_, v_emb_88_);
return v___x_89_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_emb_elim___boxed(lean_object* v_S_90_, lean_object* v_d_91_, lean_object* v_T_92_, lean_object* v_motive_93_, lean_object* v_t_94_, lean_object* v_h_95_, lean_object* v_emb_96_){
_start:
{
lean_object* v_res_97_; 
v_res_97_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_emb_elim(v_S_90_, v_d_91_, v_T_92_, v_motive_93_, v_t_94_, v_h_95_, v_emb_96_);
lean_dec(v_T_92_);
lean_dec(v_d_91_);
lean_dec(v_S_90_);
return v_res_97_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_rd_elim___redArg(lean_object* v_t_98_, lean_object* v_rd_99_){
_start:
{
lean_object* v___x_100_; 
v___x_100_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_98_, v_rd_99_);
return v___x_100_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_rd_elim(lean_object* v_S_101_, lean_object* v_d_102_, lean_object* v_T_103_, lean_object* v_motive_104_, lean_object* v_t_105_, lean_object* v_h_106_, lean_object* v_rd_107_){
_start:
{
lean_object* v___x_108_; 
v___x_108_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_105_, v_rd_107_);
return v___x_108_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_rd_elim___boxed(lean_object* v_S_109_, lean_object* v_d_110_, lean_object* v_T_111_, lean_object* v_motive_112_, lean_object* v_t_113_, lean_object* v_h_114_, lean_object* v_rd_115_){
_start:
{
lean_object* v_res_116_; 
v_res_116_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_rd_elim(v_S_109_, v_d_110_, v_T_111_, v_motive_112_, v_t_113_, v_h_114_, v_rd_115_);
lean_dec(v_T_111_);
lean_dec(v_d_110_);
lean_dec(v_S_109_);
return v_res_116_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_gh_elim___redArg(lean_object* v_t_117_, lean_object* v_gh_118_){
_start:
{
lean_object* v___x_119_; 
v___x_119_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_117_, v_gh_118_);
return v___x_119_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_gh_elim(lean_object* v_S_120_, lean_object* v_d_121_, lean_object* v_T_122_, lean_object* v_motive_123_, lean_object* v_t_124_, lean_object* v_h_125_, lean_object* v_gh_126_){
_start:
{
lean_object* v___x_127_; 
v___x_127_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_124_, v_gh_126_);
return v___x_127_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_gh_elim___boxed(lean_object* v_S_128_, lean_object* v_d_129_, lean_object* v_T_130_, lean_object* v_motive_131_, lean_object* v_t_132_, lean_object* v_h_133_, lean_object* v_gh_134_){
_start:
{
lean_object* v_res_135_; 
v_res_135_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_gh_elim(v_S_128_, v_d_129_, v_T_130_, v_motive_131_, v_t_132_, v_h_133_, v_gh_134_);
lean_dec(v_T_130_);
lean_dec(v_d_129_);
lean_dec(v_S_128_);
return v_res_135_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fq_elim___redArg(lean_object* v_t_136_, lean_object* v_fq_137_){
_start:
{
lean_object* v___x_138_; 
v___x_138_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_136_, v_fq_137_);
return v___x_138_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fq_elim(lean_object* v_S_139_, lean_object* v_d_140_, lean_object* v_T_141_, lean_object* v_motive_142_, lean_object* v_t_143_, lean_object* v_h_144_, lean_object* v_fq_145_){
_start:
{
lean_object* v___x_146_; 
v___x_146_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_143_, v_fq_145_);
return v___x_146_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fq_elim___boxed(lean_object* v_S_147_, lean_object* v_d_148_, lean_object* v_T_149_, lean_object* v_motive_150_, lean_object* v_t_151_, lean_object* v_h_152_, lean_object* v_fq_153_){
_start:
{
lean_object* v_res_154_; 
v_res_154_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fq_elim(v_S_147_, v_d_148_, v_T_149_, v_motive_150_, v_t_151_, v_h_152_, v_fq_153_);
lean_dec(v_T_149_);
lean_dec(v_d_148_);
lean_dec(v_S_147_);
return v_res_154_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fk_elim___redArg(lean_object* v_t_155_, lean_object* v_fk_156_){
_start:
{
lean_object* v___x_157_; 
v___x_157_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_155_, v_fk_156_);
return v___x_157_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fk_elim(lean_object* v_S_158_, lean_object* v_d_159_, lean_object* v_T_160_, lean_object* v_motive_161_, lean_object* v_t_162_, lean_object* v_h_163_, lean_object* v_fk_164_){
_start:
{
lean_object* v___x_165_; 
v___x_165_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_162_, v_fk_164_);
return v___x_165_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fk_elim___boxed(lean_object* v_S_166_, lean_object* v_d_167_, lean_object* v_T_168_, lean_object* v_motive_169_, lean_object* v_t_170_, lean_object* v_h_171_, lean_object* v_fk_172_){
_start:
{
lean_object* v_res_173_; 
v_res_173_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fk_elim(v_S_166_, v_d_167_, v_T_168_, v_motive_169_, v_t_170_, v_h_171_, v_fk_172_);
lean_dec(v_T_168_);
lean_dec(v_d_167_);
lean_dec(v_S_166_);
return v_res_173_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fv_elim___redArg(lean_object* v_t_174_, lean_object* v_fv_175_){
_start:
{
lean_object* v___x_176_; 
v___x_176_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_174_, v_fv_175_);
return v___x_176_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fv_elim(lean_object* v_S_177_, lean_object* v_d_178_, lean_object* v_T_179_, lean_object* v_motive_180_, lean_object* v_t_181_, lean_object* v_h_182_, lean_object* v_fv_183_){
_start:
{
lean_object* v___x_184_; 
v___x_184_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_181_, v_fv_183_);
return v___x_184_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fv_elim___boxed(lean_object* v_S_185_, lean_object* v_d_186_, lean_object* v_T_187_, lean_object* v_motive_188_, lean_object* v_t_189_, lean_object* v_h_190_, lean_object* v_fv_191_){
_start:
{
lean_object* v_res_192_; 
v_res_192_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fv_elim(v_S_185_, v_d_186_, v_T_187_, v_motive_188_, v_t_189_, v_h_190_, v_fv_191_);
lean_dec(v_T_187_);
lean_dec(v_d_186_);
lean_dec(v_S_185_);
return v_res_192_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_sc_elim___redArg(lean_object* v_t_193_, lean_object* v_sc_194_){
_start:
{
lean_object* v___x_195_; 
v___x_195_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_193_, v_sc_194_);
return v___x_195_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_sc_elim(lean_object* v_S_196_, lean_object* v_d_197_, lean_object* v_T_198_, lean_object* v_motive_199_, lean_object* v_t_200_, lean_object* v_h_201_, lean_object* v_sc_202_){
_start:
{
lean_object* v___x_203_; 
v___x_203_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_200_, v_sc_202_);
return v___x_203_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_sc_elim___boxed(lean_object* v_S_204_, lean_object* v_d_205_, lean_object* v_T_206_, lean_object* v_motive_207_, lean_object* v_t_208_, lean_object* v_h_209_, lean_object* v_sc_210_){
_start:
{
lean_object* v_res_211_; 
v_res_211_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_sc_elim(v_S_204_, v_d_205_, v_T_206_, v_motive_207_, v_t_208_, v_h_209_, v_sc_210_);
lean_dec(v_T_206_);
lean_dec(v_d_205_);
lean_dec(v_S_204_);
return v_res_211_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_aa_elim___redArg(lean_object* v_t_212_, lean_object* v_aa_213_){
_start:
{
lean_object* v___x_214_; 
v___x_214_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_212_, v_aa_213_);
return v___x_214_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_aa_elim(lean_object* v_S_215_, lean_object* v_d_216_, lean_object* v_T_217_, lean_object* v_motive_218_, lean_object* v_t_219_, lean_object* v_h_220_, lean_object* v_aa_221_){
_start:
{
lean_object* v___x_222_; 
v___x_222_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_219_, v_aa_221_);
return v___x_222_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_aa_elim___boxed(lean_object* v_S_223_, lean_object* v_d_224_, lean_object* v_T_225_, lean_object* v_motive_226_, lean_object* v_t_227_, lean_object* v_h_228_, lean_object* v_aa_229_){
_start:
{
lean_object* v_res_230_; 
v_res_230_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_aa_elim(v_S_223_, v_d_224_, v_T_225_, v_motive_226_, v_t_227_, v_h_228_, v_aa_229_);
lean_dec(v_T_225_);
lean_dec(v_d_224_);
lean_dec(v_S_223_);
return v_res_230_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fo_elim___redArg(lean_object* v_t_231_, lean_object* v_fo_232_){
_start:
{
lean_object* v___x_233_; 
v___x_233_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_231_, v_fo_232_);
return v___x_233_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fo_elim(lean_object* v_S_234_, lean_object* v_d_235_, lean_object* v_T_236_, lean_object* v_motive_237_, lean_object* v_t_238_, lean_object* v_h_239_, lean_object* v_fo_240_){
_start:
{
lean_object* v___x_241_; 
v___x_241_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_238_, v_fo_240_);
return v___x_241_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fo_elim___boxed(lean_object* v_S_242_, lean_object* v_d_243_, lean_object* v_T_244_, lean_object* v_motive_245_, lean_object* v_t_246_, lean_object* v_h_247_, lean_object* v_fo_248_){
_start:
{
lean_object* v_res_249_; 
v_res_249_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fo_elim(v_S_242_, v_d_243_, v_T_244_, v_motive_245_, v_t_246_, v_h_247_, v_fo_248_);
lean_dec(v_T_244_);
lean_dec(v_d_243_);
lean_dec(v_S_242_);
return v_res_249_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fm_elim___redArg(lean_object* v_t_250_, lean_object* v_fm_251_){
_start:
{
lean_object* v___x_252_; 
v___x_252_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_250_, v_fm_251_);
return v___x_252_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fm_elim(lean_object* v_S_253_, lean_object* v_d_254_, lean_object* v_T_255_, lean_object* v_motive_256_, lean_object* v_t_257_, lean_object* v_h_258_, lean_object* v_fm_259_){
_start:
{
lean_object* v___x_260_; 
v___x_260_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_257_, v_fm_259_);
return v___x_260_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fm_elim___boxed(lean_object* v_S_261_, lean_object* v_d_262_, lean_object* v_T_263_, lean_object* v_motive_264_, lean_object* v_t_265_, lean_object* v_h_266_, lean_object* v_fm_267_){
_start:
{
lean_object* v_res_268_; 
v_res_268_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_fm_elim(v_S_261_, v_d_262_, v_T_263_, v_motive_264_, v_t_265_, v_h_266_, v_fm_267_);
lean_dec(v_T_263_);
lean_dec(v_d_262_);
lean_dec(v_S_261_);
return v_res_268_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_yy_elim___redArg(lean_object* v_t_269_, lean_object* v_yy_270_){
_start:
{
lean_object* v___x_271_; 
v___x_271_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_269_, v_yy_270_);
return v___x_271_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_yy_elim(lean_object* v_S_272_, lean_object* v_d_273_, lean_object* v_T_274_, lean_object* v_motive_275_, lean_object* v_t_276_, lean_object* v_h_277_, lean_object* v_yy_278_){
_start:
{
lean_object* v___x_279_; 
v___x_279_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_276_, v_yy_278_);
return v___x_279_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_yy_elim___boxed(lean_object* v_S_280_, lean_object* v_d_281_, lean_object* v_T_282_, lean_object* v_motive_283_, lean_object* v_t_284_, lean_object* v_h_285_, lean_object* v_yy_286_){
_start:
{
lean_object* v_res_287_; 
v_res_287_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_yy_elim(v_S_280_, v_d_281_, v_T_282_, v_motive_283_, v_t_284_, v_h_285_, v_yy_286_);
lean_dec(v_T_282_);
lean_dec(v_d_281_);
lean_dec(v_S_280_);
return v_res_287_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_bo_elim___redArg(lean_object* v_t_288_, lean_object* v_bo_289_){
_start:
{
lean_object* v___x_290_; 
v___x_290_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_288_, v_bo_289_);
return v___x_290_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_bo_elim(lean_object* v_S_291_, lean_object* v_d_292_, lean_object* v_T_293_, lean_object* v_motive_294_, lean_object* v_t_295_, lean_object* v_h_296_, lean_object* v_bo_297_){
_start:
{
lean_object* v___x_298_; 
v___x_298_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_295_, v_bo_297_);
return v___x_298_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_bo_elim___boxed(lean_object* v_S_299_, lean_object* v_d_300_, lean_object* v_T_301_, lean_object* v_motive_302_, lean_object* v_t_303_, lean_object* v_h_304_, lean_object* v_bo_305_){
_start:
{
lean_object* v_res_306_; 
v_res_306_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_bo_elim(v_S_299_, v_d_300_, v_T_301_, v_motive_302_, v_t_303_, v_h_304_, v_bo_305_);
lean_dec(v_T_301_);
lean_dec(v_d_300_);
lean_dec(v_S_299_);
return v_res_306_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_dp_elim___redArg(lean_object* v_t_307_, lean_object* v_dp_308_){
_start:
{
lean_object* v___x_309_; 
v___x_309_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_307_, v_dp_308_);
return v___x_309_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_dp_elim(lean_object* v_S_310_, lean_object* v_d_311_, lean_object* v_T_312_, lean_object* v_motive_313_, lean_object* v_t_314_, lean_object* v_h_315_, lean_object* v_dp_316_){
_start:
{
lean_object* v___x_317_; 
v___x_317_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorElim___redArg(v_t_314_, v_dp_316_);
return v___x_317_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_dp_elim___boxed(lean_object* v_S_318_, lean_object* v_d_319_, lean_object* v_T_320_, lean_object* v_motive_321_, lean_object* v_t_322_, lean_object* v_h_323_, lean_object* v_dp_324_){
_start:
{
lean_object* v_res_325_; 
v_res_325_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_dp_elim(v_S_318_, v_d_319_, v_T_320_, v_motive_321_, v_t_322_, v_h_323_, v_dp_324_);
lean_dec(v_T_320_);
lean_dec(v_d_319_);
lean_dec(v_S_318_);
return v_res_325_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AttnNet_instDecidableEqTag_decEq___redArg(lean_object* v_x_326_, lean_object* v_x_327_){
_start:
{
lean_object* v___x_328_; lean_object* v___x_329_; uint8_t v___x_330_; 
v___x_328_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorIdx___redArg(v_x_326_);
v___x_329_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_ctorIdx___redArg(v_x_327_);
v___x_330_ = lean_nat_dec_eq(v___x_328_, v___x_329_);
lean_dec(v___x_329_);
lean_dec(v___x_328_);
if (v___x_330_ == 0)
{
return v___x_330_;
}
else
{
switch(lean_obj_tag(v_x_326_))
{
case 1:
{
return v___x_330_;
}
case 2:
{
lean_object* v_p_331_; lean_object* v_p_x27_332_; lean_object* v_p_333_; lean_object* v_p_x27_334_; uint8_t v___x_335_; 
v_p_331_ = lean_ctor_get(v_x_326_, 0);
v_p_x27_332_ = lean_ctor_get(v_x_326_, 1);
v_p_333_ = lean_ctor_get(v_x_327_, 0);
v_p_x27_334_ = lean_ctor_get(v_x_327_, 1);
v___x_335_ = lean_nat_dec_eq(v_p_331_, v_p_333_);
if (v___x_335_ == 0)
{
return v___x_335_;
}
else
{
uint8_t v___x_336_; 
v___x_336_ = lean_nat_dec_eq(v_p_x27_332_, v_p_x27_334_);
return v___x_336_;
}
}
case 6:
{
lean_object* v_t_337_; lean_object* v_p_338_; lean_object* v_q_339_; lean_object* v_t_340_; lean_object* v_p_341_; lean_object* v_q_342_; uint8_t v___x_343_; 
v_t_337_ = lean_ctor_get(v_x_326_, 0);
v_p_338_ = lean_ctor_get(v_x_326_, 1);
v_q_339_ = lean_ctor_get(v_x_326_, 2);
v_t_340_ = lean_ctor_get(v_x_327_, 0);
v_p_341_ = lean_ctor_get(v_x_327_, 1);
v_q_342_ = lean_ctor_get(v_x_327_, 2);
v___x_343_ = lean_nat_dec_eq(v_t_337_, v_t_340_);
if (v___x_343_ == 0)
{
return v___x_343_;
}
else
{
uint8_t v___x_344_; 
v___x_344_ = lean_nat_dec_eq(v_p_338_, v_p_341_);
if (v___x_344_ == 0)
{
return v___x_344_;
}
else
{
uint8_t v___x_345_; 
v___x_345_ = lean_nat_dec_eq(v_q_339_, v_q_342_);
return v___x_345_;
}
}
}
case 7:
{
lean_object* v_t_346_; lean_object* v_r_347_; lean_object* v_p_x27_348_; lean_object* v_p_349_; lean_object* v_t_350_; lean_object* v_r_351_; lean_object* v_p_x27_352_; lean_object* v_p_353_; uint8_t v___x_354_; 
v_t_346_ = lean_ctor_get(v_x_326_, 0);
v_r_347_ = lean_ctor_get(v_x_326_, 1);
v_p_x27_348_ = lean_ctor_get(v_x_326_, 2);
v_p_349_ = lean_ctor_get(v_x_326_, 3);
v_t_350_ = lean_ctor_get(v_x_327_, 0);
v_r_351_ = lean_ctor_get(v_x_327_, 1);
v_p_x27_352_ = lean_ctor_get(v_x_327_, 2);
v_p_353_ = lean_ctor_get(v_x_327_, 3);
v___x_354_ = lean_nat_dec_eq(v_t_346_, v_t_350_);
if (v___x_354_ == 0)
{
return v___x_354_;
}
else
{
uint8_t v___x_355_; 
v___x_355_ = lean_nat_dec_eq(v_r_347_, v_r_351_);
if (v___x_355_ == 0)
{
return v___x_355_;
}
else
{
uint8_t v___x_356_; 
v___x_356_ = lean_nat_dec_eq(v_p_x27_348_, v_p_x27_352_);
if (v___x_356_ == 0)
{
return v___x_356_;
}
else
{
uint8_t v___x_357_; 
v___x_357_ = lean_nat_dec_eq(v_p_349_, v_p_353_);
return v___x_357_;
}
}
}
}
case 8:
{
lean_object* v_t_358_; lean_object* v_p_359_; lean_object* v_t_360_; lean_object* v_p_361_; uint8_t v___x_362_; 
v_t_358_ = lean_ctor_get(v_x_326_, 0);
v_p_359_ = lean_ctor_get(v_x_326_, 1);
v_t_360_ = lean_ctor_get(v_x_327_, 0);
v_p_361_ = lean_ctor_get(v_x_327_, 1);
v___x_362_ = lean_nat_dec_eq(v_t_358_, v_t_360_);
if (v___x_362_ == 0)
{
return v___x_362_;
}
else
{
uint8_t v___x_363_; 
v___x_363_ = lean_nat_dec_eq(v_p_359_, v_p_361_);
return v___x_363_;
}
}
case 9:
{
lean_object* v_t_364_; lean_object* v_p_365_; lean_object* v_t_366_; lean_object* v_p_367_; uint8_t v___x_368_; 
v_t_364_ = lean_ctor_get(v_x_326_, 0);
v_p_365_ = lean_ctor_get(v_x_326_, 1);
v_t_366_ = lean_ctor_get(v_x_327_, 0);
v_p_367_ = lean_ctor_get(v_x_327_, 1);
v___x_368_ = lean_nat_dec_eq(v_t_364_, v_t_366_);
if (v___x_368_ == 0)
{
return v___x_368_;
}
else
{
uint8_t v___x_369_; 
v___x_369_ = lean_nat_dec_eq(v_p_365_, v_p_367_);
return v___x_369_;
}
}
case 10:
{
lean_object* v_t_370_; lean_object* v_r_371_; lean_object* v_p_x27_372_; lean_object* v_p_373_; lean_object* v_t_374_; lean_object* v_r_375_; lean_object* v_p_x27_376_; lean_object* v_p_377_; uint8_t v___x_378_; 
v_t_370_ = lean_ctor_get(v_x_326_, 0);
v_r_371_ = lean_ctor_get(v_x_326_, 1);
v_p_x27_372_ = lean_ctor_get(v_x_326_, 2);
v_p_373_ = lean_ctor_get(v_x_326_, 3);
v_t_374_ = lean_ctor_get(v_x_327_, 0);
v_r_375_ = lean_ctor_get(v_x_327_, 1);
v_p_x27_376_ = lean_ctor_get(v_x_327_, 2);
v_p_377_ = lean_ctor_get(v_x_327_, 3);
v___x_378_ = lean_nat_dec_eq(v_t_370_, v_t_374_);
if (v___x_378_ == 0)
{
return v___x_378_;
}
else
{
uint8_t v___x_379_; 
v___x_379_ = lean_nat_dec_eq(v_r_371_, v_r_375_);
if (v___x_379_ == 0)
{
return v___x_379_;
}
else
{
uint8_t v___x_380_; 
v___x_380_ = lean_nat_dec_eq(v_p_x27_372_, v_p_x27_376_);
if (v___x_380_ == 0)
{
return v___x_380_;
}
else
{
uint8_t v___x_381_; 
v___x_381_ = lean_nat_dec_eq(v_p_373_, v_p_377_);
return v___x_381_;
}
}
}
}
case 11:
{
lean_object* v_t_382_; lean_object* v_p_383_; lean_object* v_t_384_; lean_object* v_p_385_; uint8_t v___x_386_; 
v_t_382_ = lean_ctor_get(v_x_326_, 0);
v_p_383_ = lean_ctor_get(v_x_326_, 1);
v_t_384_ = lean_ctor_get(v_x_327_, 0);
v_p_385_ = lean_ctor_get(v_x_327_, 1);
v___x_386_ = lean_nat_dec_eq(v_t_382_, v_t_384_);
if (v___x_386_ == 0)
{
return v___x_386_;
}
else
{
uint8_t v___x_387_; 
v___x_387_ = lean_nat_dec_eq(v_p_383_, v_p_385_);
return v___x_387_;
}
}
case 12:
{
lean_object* v_t_388_; lean_object* v_p_389_; lean_object* v_q_390_; lean_object* v_t_391_; lean_object* v_p_392_; lean_object* v_q_393_; uint8_t v___x_394_; 
v_t_388_ = lean_ctor_get(v_x_326_, 0);
v_p_389_ = lean_ctor_get(v_x_326_, 1);
v_q_390_ = lean_ctor_get(v_x_326_, 2);
v_t_391_ = lean_ctor_get(v_x_327_, 0);
v_p_392_ = lean_ctor_get(v_x_327_, 1);
v_q_393_ = lean_ctor_get(v_x_327_, 2);
v___x_394_ = lean_nat_dec_eq(v_t_388_, v_t_391_);
if (v___x_394_ == 0)
{
return v___x_394_;
}
else
{
uint8_t v___x_395_; 
v___x_395_ = lean_nat_dec_eq(v_p_389_, v_p_392_);
if (v___x_395_ == 0)
{
return v___x_395_;
}
else
{
uint8_t v___x_396_; 
v___x_396_ = lean_nat_dec_eq(v_q_390_, v_q_393_);
return v___x_396_;
}
}
}
default: 
{
lean_object* v_c_397_; lean_object* v_c_398_; uint8_t v___x_399_; 
v_c_397_ = lean_ctor_get(v_x_326_, 0);
v_c_398_ = lean_ctor_get(v_x_327_, 0);
v___x_399_ = lean_nat_dec_eq(v_c_397_, v_c_398_);
return v___x_399_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_instDecidableEqTag_decEq___redArg___boxed(lean_object* v_x_400_, lean_object* v_x_401_){
_start:
{
uint8_t v_res_402_; lean_object* v_r_403_; 
v_res_402_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_instDecidableEqTag_decEq___redArg(v_x_400_, v_x_401_);
lean_dec(v_x_401_);
lean_dec(v_x_400_);
v_r_403_ = lean_box(v_res_402_);
return v_r_403_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AttnNet_instDecidableEqTag_decEq(lean_object* v_S_404_, lean_object* v_d_405_, lean_object* v_T_406_, lean_object* v_x_407_, lean_object* v_x_408_){
_start:
{
uint8_t v___x_409_; 
v___x_409_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_instDecidableEqTag_decEq___redArg(v_x_407_, v_x_408_);
return v___x_409_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_instDecidableEqTag_decEq___boxed(lean_object* v_S_410_, lean_object* v_d_411_, lean_object* v_T_412_, lean_object* v_x_413_, lean_object* v_x_414_){
_start:
{
uint8_t v_res_415_; lean_object* v_r_416_; 
v_res_415_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_instDecidableEqTag_decEq(v_S_410_, v_d_411_, v_T_412_, v_x_413_, v_x_414_);
lean_dec(v_x_414_);
lean_dec(v_x_413_);
lean_dec(v_T_412_);
lean_dec(v_d_411_);
lean_dec(v_S_410_);
v_r_416_ = lean_box(v_res_415_);
return v_r_416_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AttnNet_instDecidableEqTag___redArg(lean_object* v_x_417_, lean_object* v_x_418_){
_start:
{
uint8_t v___x_419_; 
v___x_419_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_instDecidableEqTag_decEq___redArg(v_x_417_, v_x_418_);
return v___x_419_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_instDecidableEqTag___redArg___boxed(lean_object* v_x_420_, lean_object* v_x_421_){
_start:
{
uint8_t v_res_422_; lean_object* v_r_423_; 
v_res_422_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_instDecidableEqTag___redArg(v_x_420_, v_x_421_);
lean_dec(v_x_421_);
lean_dec(v_x_420_);
v_r_423_ = lean_box(v_res_422_);
return v_r_423_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AttnNet_instDecidableEqTag(lean_object* v_S_424_, lean_object* v_d_425_, lean_object* v_T_426_, lean_object* v_x_427_, lean_object* v_x_428_){
_start:
{
uint8_t v___x_429_; 
v___x_429_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_instDecidableEqTag_decEq___redArg(v_x_427_, v_x_428_);
return v___x_429_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_instDecidableEqTag___boxed(lean_object* v_S_430_, lean_object* v_d_431_, lean_object* v_T_432_, lean_object* v_x_433_, lean_object* v_x_434_){
_start:
{
uint8_t v_res_435_; lean_object* v_r_436_; 
v_res_435_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_instDecidableEqTag(v_S_430_, v_d_431_, v_T_432_, v_x_433_, v_x_434_);
lean_dec(v_x_434_);
lean_dec(v_x_433_);
lean_dec(v_T_432_);
lean_dec(v_d_431_);
lean_dec(v_S_430_);
v_r_436_ = lean_box(v_res_435_);
return v_r_436_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___lam__0(lean_object* v_x_437_){
_start:
{
if (lean_obj_tag(v_x_437_) == 0)
{
lean_object* v_val_438_; lean_object* v___x_440_; uint8_t v_isShared_441_; uint8_t v_isSharedCheck_445_; 
v_val_438_ = lean_ctor_get(v_x_437_, 0);
v_isSharedCheck_445_ = !lean_is_exclusive(v_x_437_);
if (v_isSharedCheck_445_ == 0)
{
v___x_440_ = v_x_437_;
v_isShared_441_ = v_isSharedCheck_445_;
goto v_resetjp_439_;
}
else
{
lean_inc(v_val_438_);
lean_dec(v_x_437_);
v___x_440_ = lean_box(0);
v_isShared_441_ = v_isSharedCheck_445_;
goto v_resetjp_439_;
}
v_resetjp_439_:
{
lean_object* v___x_443_; 
if (v_isShared_441_ == 0)
{
v___x_443_ = v___x_440_;
goto v_reusejp_442_;
}
else
{
lean_object* v_reuseFailAlloc_444_; 
v_reuseFailAlloc_444_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_444_, 0, v_val_438_);
v___x_443_ = v_reuseFailAlloc_444_;
goto v_reusejp_442_;
}
v_reusejp_442_:
{
return v___x_443_;
}
}
}
else
{
lean_object* v_val_446_; 
v_val_446_ = lean_ctor_get(v_x_437_, 0);
lean_inc(v_val_446_);
lean_dec_ref_known(v_x_437_, 1);
if (lean_obj_tag(v_val_446_) == 0)
{
lean_object* v___x_447_; 
lean_dec_ref_known(v_val_446_, 1);
v___x_447_ = lean_box(1);
return v___x_447_;
}
else
{
lean_object* v_val_448_; 
v_val_448_ = lean_ctor_get(v_val_446_, 0);
lean_inc(v_val_448_);
lean_dec_ref_known(v_val_446_, 1);
if (lean_obj_tag(v_val_448_) == 0)
{
lean_object* v_val_449_; lean_object* v_fst_450_; lean_object* v_snd_451_; lean_object* v___x_453_; uint8_t v_isShared_454_; uint8_t v_isSharedCheck_458_; 
v_val_449_ = lean_ctor_get(v_val_448_, 0);
lean_inc(v_val_449_);
lean_dec_ref_known(v_val_448_, 1);
v_fst_450_ = lean_ctor_get(v_val_449_, 0);
v_snd_451_ = lean_ctor_get(v_val_449_, 1);
v_isSharedCheck_458_ = !lean_is_exclusive(v_val_449_);
if (v_isSharedCheck_458_ == 0)
{
v___x_453_ = v_val_449_;
v_isShared_454_ = v_isSharedCheck_458_;
goto v_resetjp_452_;
}
else
{
lean_inc(v_snd_451_);
lean_inc(v_fst_450_);
lean_dec(v_val_449_);
v___x_453_ = lean_box(0);
v_isShared_454_ = v_isSharedCheck_458_;
goto v_resetjp_452_;
}
v_resetjp_452_:
{
lean_object* v___x_456_; 
if (v_isShared_454_ == 0)
{
lean_ctor_set_tag(v___x_453_, 2);
v___x_456_ = v___x_453_;
goto v_reusejp_455_;
}
else
{
lean_object* v_reuseFailAlloc_457_; 
v_reuseFailAlloc_457_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v_reuseFailAlloc_457_, 0, v_fst_450_);
lean_ctor_set(v_reuseFailAlloc_457_, 1, v_snd_451_);
v___x_456_ = v_reuseFailAlloc_457_;
goto v_reusejp_455_;
}
v_reusejp_455_:
{
return v___x_456_;
}
}
}
else
{
lean_object* v_val_459_; 
v_val_459_ = lean_ctor_get(v_val_448_, 0);
lean_inc(v_val_459_);
lean_dec_ref_known(v_val_448_, 1);
if (lean_obj_tag(v_val_459_) == 0)
{
lean_object* v_val_460_; lean_object* v___x_462_; uint8_t v_isShared_463_; uint8_t v_isSharedCheck_467_; 
v_val_460_ = lean_ctor_get(v_val_459_, 0);
v_isSharedCheck_467_ = !lean_is_exclusive(v_val_459_);
if (v_isSharedCheck_467_ == 0)
{
v___x_462_ = v_val_459_;
v_isShared_463_ = v_isSharedCheck_467_;
goto v_resetjp_461_;
}
else
{
lean_inc(v_val_460_);
lean_dec(v_val_459_);
v___x_462_ = lean_box(0);
v_isShared_463_ = v_isSharedCheck_467_;
goto v_resetjp_461_;
}
v_resetjp_461_:
{
lean_object* v___x_465_; 
if (v_isShared_463_ == 0)
{
lean_ctor_set_tag(v___x_462_, 3);
v___x_465_ = v___x_462_;
goto v_reusejp_464_;
}
else
{
lean_object* v_reuseFailAlloc_466_; 
v_reuseFailAlloc_466_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v_reuseFailAlloc_466_, 0, v_val_460_);
v___x_465_ = v_reuseFailAlloc_466_;
goto v_reusejp_464_;
}
v_reusejp_464_:
{
return v___x_465_;
}
}
}
else
{
lean_object* v_val_468_; 
v_val_468_ = lean_ctor_get(v_val_459_, 0);
lean_inc(v_val_468_);
lean_dec_ref_known(v_val_459_, 1);
if (lean_obj_tag(v_val_468_) == 0)
{
lean_object* v_val_469_; lean_object* v___x_471_; uint8_t v_isShared_472_; uint8_t v_isSharedCheck_476_; 
v_val_469_ = lean_ctor_get(v_val_468_, 0);
v_isSharedCheck_476_ = !lean_is_exclusive(v_val_468_);
if (v_isSharedCheck_476_ == 0)
{
v___x_471_ = v_val_468_;
v_isShared_472_ = v_isSharedCheck_476_;
goto v_resetjp_470_;
}
else
{
lean_inc(v_val_469_);
lean_dec(v_val_468_);
v___x_471_ = lean_box(0);
v_isShared_472_ = v_isSharedCheck_476_;
goto v_resetjp_470_;
}
v_resetjp_470_:
{
lean_object* v___x_474_; 
if (v_isShared_472_ == 0)
{
lean_ctor_set_tag(v___x_471_, 4);
v___x_474_ = v___x_471_;
goto v_reusejp_473_;
}
else
{
lean_object* v_reuseFailAlloc_475_; 
v_reuseFailAlloc_475_ = lean_alloc_ctor(4, 1, 0);
lean_ctor_set(v_reuseFailAlloc_475_, 0, v_val_469_);
v___x_474_ = v_reuseFailAlloc_475_;
goto v_reusejp_473_;
}
v_reusejp_473_:
{
return v___x_474_;
}
}
}
else
{
lean_object* v_val_477_; 
v_val_477_ = lean_ctor_get(v_val_468_, 0);
lean_inc(v_val_477_);
lean_dec_ref_known(v_val_468_, 1);
if (lean_obj_tag(v_val_477_) == 0)
{
lean_object* v_val_478_; lean_object* v___x_480_; uint8_t v_isShared_481_; uint8_t v_isSharedCheck_485_; 
v_val_478_ = lean_ctor_get(v_val_477_, 0);
v_isSharedCheck_485_ = !lean_is_exclusive(v_val_477_);
if (v_isSharedCheck_485_ == 0)
{
v___x_480_ = v_val_477_;
v_isShared_481_ = v_isSharedCheck_485_;
goto v_resetjp_479_;
}
else
{
lean_inc(v_val_478_);
lean_dec(v_val_477_);
v___x_480_ = lean_box(0);
v_isShared_481_ = v_isSharedCheck_485_;
goto v_resetjp_479_;
}
v_resetjp_479_:
{
lean_object* v___x_483_; 
if (v_isShared_481_ == 0)
{
lean_ctor_set_tag(v___x_480_, 5);
v___x_483_ = v___x_480_;
goto v_reusejp_482_;
}
else
{
lean_object* v_reuseFailAlloc_484_; 
v_reuseFailAlloc_484_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v_reuseFailAlloc_484_, 0, v_val_478_);
v___x_483_ = v_reuseFailAlloc_484_;
goto v_reusejp_482_;
}
v_reusejp_482_:
{
return v___x_483_;
}
}
}
else
{
lean_object* v_val_486_; 
v_val_486_ = lean_ctor_get(v_val_477_, 0);
lean_inc(v_val_486_);
lean_dec_ref_known(v_val_477_, 1);
if (lean_obj_tag(v_val_486_) == 0)
{
lean_object* v_val_487_; lean_object* v_snd_488_; lean_object* v_fst_489_; lean_object* v_fst_490_; lean_object* v_snd_491_; lean_object* v___x_492_; 
v_val_487_ = lean_ctor_get(v_val_486_, 0);
lean_inc(v_val_487_);
lean_dec_ref_known(v_val_486_, 1);
v_snd_488_ = lean_ctor_get(v_val_487_, 1);
lean_inc(v_snd_488_);
v_fst_489_ = lean_ctor_get(v_val_487_, 0);
lean_inc(v_fst_489_);
lean_dec(v_val_487_);
v_fst_490_ = lean_ctor_get(v_snd_488_, 0);
lean_inc(v_fst_490_);
v_snd_491_ = lean_ctor_get(v_snd_488_, 1);
lean_inc(v_snd_491_);
lean_dec(v_snd_488_);
v___x_492_ = lean_alloc_ctor(6, 3, 0);
lean_ctor_set(v___x_492_, 0, v_fst_489_);
lean_ctor_set(v___x_492_, 1, v_fst_490_);
lean_ctor_set(v___x_492_, 2, v_snd_491_);
return v___x_492_;
}
else
{
lean_object* v_val_493_; 
v_val_493_ = lean_ctor_get(v_val_486_, 0);
lean_inc(v_val_493_);
lean_dec_ref_known(v_val_486_, 1);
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
v___x_501_ = lean_alloc_ctor(7, 4, 0);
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
lean_object* v_val_503_; lean_object* v_fst_504_; lean_object* v_snd_505_; lean_object* v___x_507_; uint8_t v_isShared_508_; uint8_t v_isSharedCheck_512_; 
v_val_503_ = lean_ctor_get(v_val_502_, 0);
lean_inc(v_val_503_);
lean_dec_ref_known(v_val_502_, 1);
v_fst_504_ = lean_ctor_get(v_val_503_, 0);
v_snd_505_ = lean_ctor_get(v_val_503_, 1);
v_isSharedCheck_512_ = !lean_is_exclusive(v_val_503_);
if (v_isSharedCheck_512_ == 0)
{
v___x_507_ = v_val_503_;
v_isShared_508_ = v_isSharedCheck_512_;
goto v_resetjp_506_;
}
else
{
lean_inc(v_snd_505_);
lean_inc(v_fst_504_);
lean_dec(v_val_503_);
v___x_507_ = lean_box(0);
v_isShared_508_ = v_isSharedCheck_512_;
goto v_resetjp_506_;
}
v_resetjp_506_:
{
lean_object* v___x_510_; 
if (v_isShared_508_ == 0)
{
lean_ctor_set_tag(v___x_507_, 8);
v___x_510_ = v___x_507_;
goto v_reusejp_509_;
}
else
{
lean_object* v_reuseFailAlloc_511_; 
v_reuseFailAlloc_511_ = lean_alloc_ctor(8, 2, 0);
lean_ctor_set(v_reuseFailAlloc_511_, 0, v_fst_504_);
lean_ctor_set(v_reuseFailAlloc_511_, 1, v_snd_505_);
v___x_510_ = v_reuseFailAlloc_511_;
goto v_reusejp_509_;
}
v_reusejp_509_:
{
return v___x_510_;
}
}
}
else
{
lean_object* v_val_513_; 
v_val_513_ = lean_ctor_get(v_val_502_, 0);
lean_inc(v_val_513_);
lean_dec_ref_known(v_val_502_, 1);
if (lean_obj_tag(v_val_513_) == 0)
{
lean_object* v_val_514_; lean_object* v_fst_515_; lean_object* v_snd_516_; lean_object* v___x_518_; uint8_t v_isShared_519_; uint8_t v_isSharedCheck_523_; 
v_val_514_ = lean_ctor_get(v_val_513_, 0);
lean_inc(v_val_514_);
lean_dec_ref_known(v_val_513_, 1);
v_fst_515_ = lean_ctor_get(v_val_514_, 0);
v_snd_516_ = lean_ctor_get(v_val_514_, 1);
v_isSharedCheck_523_ = !lean_is_exclusive(v_val_514_);
if (v_isSharedCheck_523_ == 0)
{
v___x_518_ = v_val_514_;
v_isShared_519_ = v_isSharedCheck_523_;
goto v_resetjp_517_;
}
else
{
lean_inc(v_snd_516_);
lean_inc(v_fst_515_);
lean_dec(v_val_514_);
v___x_518_ = lean_box(0);
v_isShared_519_ = v_isSharedCheck_523_;
goto v_resetjp_517_;
}
v_resetjp_517_:
{
lean_object* v___x_521_; 
if (v_isShared_519_ == 0)
{
lean_ctor_set_tag(v___x_518_, 9);
v___x_521_ = v___x_518_;
goto v_reusejp_520_;
}
else
{
lean_object* v_reuseFailAlloc_522_; 
v_reuseFailAlloc_522_ = lean_alloc_ctor(9, 2, 0);
lean_ctor_set(v_reuseFailAlloc_522_, 0, v_fst_515_);
lean_ctor_set(v_reuseFailAlloc_522_, 1, v_snd_516_);
v___x_521_ = v_reuseFailAlloc_522_;
goto v_reusejp_520_;
}
v_reusejp_520_:
{
return v___x_521_;
}
}
}
else
{
lean_object* v_val_524_; 
v_val_524_ = lean_ctor_get(v_val_513_, 0);
lean_inc(v_val_524_);
lean_dec_ref_known(v_val_513_, 1);
if (lean_obj_tag(v_val_524_) == 0)
{
lean_object* v_val_525_; lean_object* v_snd_526_; lean_object* v_snd_527_; lean_object* v_fst_528_; lean_object* v_fst_529_; lean_object* v_fst_530_; lean_object* v_snd_531_; lean_object* v___x_532_; 
v_val_525_ = lean_ctor_get(v_val_524_, 0);
lean_inc(v_val_525_);
lean_dec_ref_known(v_val_524_, 1);
v_snd_526_ = lean_ctor_get(v_val_525_, 1);
lean_inc(v_snd_526_);
v_snd_527_ = lean_ctor_get(v_snd_526_, 1);
lean_inc(v_snd_527_);
v_fst_528_ = lean_ctor_get(v_val_525_, 0);
lean_inc(v_fst_528_);
lean_dec(v_val_525_);
v_fst_529_ = lean_ctor_get(v_snd_526_, 0);
lean_inc(v_fst_529_);
lean_dec(v_snd_526_);
v_fst_530_ = lean_ctor_get(v_snd_527_, 0);
lean_inc(v_fst_530_);
v_snd_531_ = lean_ctor_get(v_snd_527_, 1);
lean_inc(v_snd_531_);
lean_dec(v_snd_527_);
v___x_532_ = lean_alloc_ctor(10, 4, 0);
lean_ctor_set(v___x_532_, 0, v_fst_528_);
lean_ctor_set(v___x_532_, 1, v_fst_529_);
lean_ctor_set(v___x_532_, 2, v_fst_530_);
lean_ctor_set(v___x_532_, 3, v_snd_531_);
return v___x_532_;
}
else
{
lean_object* v_val_533_; 
v_val_533_ = lean_ctor_get(v_val_524_, 0);
lean_inc(v_val_533_);
lean_dec_ref_known(v_val_524_, 1);
if (lean_obj_tag(v_val_533_) == 0)
{
lean_object* v_val_534_; lean_object* v_fst_535_; lean_object* v_snd_536_; lean_object* v___x_538_; uint8_t v_isShared_539_; uint8_t v_isSharedCheck_543_; 
v_val_534_ = lean_ctor_get(v_val_533_, 0);
lean_inc(v_val_534_);
lean_dec_ref_known(v_val_533_, 1);
v_fst_535_ = lean_ctor_get(v_val_534_, 0);
v_snd_536_ = lean_ctor_get(v_val_534_, 1);
v_isSharedCheck_543_ = !lean_is_exclusive(v_val_534_);
if (v_isSharedCheck_543_ == 0)
{
v___x_538_ = v_val_534_;
v_isShared_539_ = v_isSharedCheck_543_;
goto v_resetjp_537_;
}
else
{
lean_inc(v_snd_536_);
lean_inc(v_fst_535_);
lean_dec(v_val_534_);
v___x_538_ = lean_box(0);
v_isShared_539_ = v_isSharedCheck_543_;
goto v_resetjp_537_;
}
v_resetjp_537_:
{
lean_object* v___x_541_; 
if (v_isShared_539_ == 0)
{
lean_ctor_set_tag(v___x_538_, 11);
v___x_541_ = v___x_538_;
goto v_reusejp_540_;
}
else
{
lean_object* v_reuseFailAlloc_542_; 
v_reuseFailAlloc_542_ = lean_alloc_ctor(11, 2, 0);
lean_ctor_set(v_reuseFailAlloc_542_, 0, v_fst_535_);
lean_ctor_set(v_reuseFailAlloc_542_, 1, v_snd_536_);
v___x_541_ = v_reuseFailAlloc_542_;
goto v_reusejp_540_;
}
v_reusejp_540_:
{
return v___x_541_;
}
}
}
else
{
lean_object* v_val_544_; lean_object* v_snd_545_; lean_object* v_fst_546_; lean_object* v_fst_547_; lean_object* v_snd_548_; lean_object* v___x_549_; 
v_val_544_ = lean_ctor_get(v_val_533_, 0);
lean_inc(v_val_544_);
lean_dec_ref_known(v_val_533_, 1);
v_snd_545_ = lean_ctor_get(v_val_544_, 1);
lean_inc(v_snd_545_);
v_fst_546_ = lean_ctor_get(v_val_544_, 0);
lean_inc(v_fst_546_);
lean_dec(v_val_544_);
v_fst_547_ = lean_ctor_get(v_snd_545_, 0);
lean_inc(v_fst_547_);
v_snd_548_ = lean_ctor_get(v_snd_545_, 1);
lean_inc(v_snd_548_);
lean_dec(v_snd_545_);
v___x_549_ = lean_alloc_ctor(12, 3, 0);
lean_ctor_set(v___x_549_, 0, v_fst_546_);
lean_ctor_set(v___x_549_, 1, v_fst_547_);
lean_ctor_set(v___x_549_, 2, v_snd_548_);
return v___x_549_;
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___lam__1(lean_object* v_x_554_){
_start:
{
switch(lean_obj_tag(v_x_554_))
{
case 0:
{
lean_object* v_c_555_; lean_object* v___x_557_; uint8_t v_isShared_558_; uint8_t v_isSharedCheck_562_; 
v_c_555_ = lean_ctor_get(v_x_554_, 0);
v_isSharedCheck_562_ = !lean_is_exclusive(v_x_554_);
if (v_isSharedCheck_562_ == 0)
{
v___x_557_ = v_x_554_;
v_isShared_558_ = v_isSharedCheck_562_;
goto v_resetjp_556_;
}
else
{
lean_inc(v_c_555_);
lean_dec(v_x_554_);
v___x_557_ = lean_box(0);
v_isShared_558_ = v_isSharedCheck_562_;
goto v_resetjp_556_;
}
v_resetjp_556_:
{
lean_object* v___x_560_; 
if (v_isShared_558_ == 0)
{
v___x_560_ = v___x_557_;
goto v_reusejp_559_;
}
else
{
lean_object* v_reuseFailAlloc_561_; 
v_reuseFailAlloc_561_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_561_, 0, v_c_555_);
v___x_560_ = v_reuseFailAlloc_561_;
goto v_reusejp_559_;
}
v_reusejp_559_:
{
return v___x_560_;
}
}
}
case 1:
{
lean_object* v___x_563_; 
v___x_563_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___lam__1___closed__1));
return v___x_563_;
}
case 2:
{
lean_object* v_p_564_; lean_object* v_p_x27_565_; lean_object* v___x_567_; uint8_t v_isShared_568_; uint8_t v_isSharedCheck_575_; 
v_p_564_ = lean_ctor_get(v_x_554_, 0);
v_p_x27_565_ = lean_ctor_get(v_x_554_, 1);
v_isSharedCheck_575_ = !lean_is_exclusive(v_x_554_);
if (v_isSharedCheck_575_ == 0)
{
v___x_567_ = v_x_554_;
v_isShared_568_ = v_isSharedCheck_575_;
goto v_resetjp_566_;
}
else
{
lean_inc(v_p_x27_565_);
lean_inc(v_p_564_);
lean_dec(v_x_554_);
v___x_567_ = lean_box(0);
v_isShared_568_ = v_isSharedCheck_575_;
goto v_resetjp_566_;
}
v_resetjp_566_:
{
lean_object* v___x_570_; 
if (v_isShared_568_ == 0)
{
lean_ctor_set_tag(v___x_567_, 0);
v___x_570_ = v___x_567_;
goto v_reusejp_569_;
}
else
{
lean_object* v_reuseFailAlloc_574_; 
v_reuseFailAlloc_574_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_574_, 0, v_p_564_);
lean_ctor_set(v_reuseFailAlloc_574_, 1, v_p_x27_565_);
v___x_570_ = v_reuseFailAlloc_574_;
goto v_reusejp_569_;
}
v_reusejp_569_:
{
lean_object* v___x_571_; lean_object* v___x_572_; lean_object* v___x_573_; 
v___x_571_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_571_, 0, v___x_570_);
v___x_572_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_572_, 0, v___x_571_);
v___x_573_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_573_, 0, v___x_572_);
return v___x_573_;
}
}
}
case 3:
{
lean_object* v_p_576_; lean_object* v___x_578_; uint8_t v_isShared_579_; uint8_t v_isSharedCheck_586_; 
v_p_576_ = lean_ctor_get(v_x_554_, 0);
v_isSharedCheck_586_ = !lean_is_exclusive(v_x_554_);
if (v_isSharedCheck_586_ == 0)
{
v___x_578_ = v_x_554_;
v_isShared_579_ = v_isSharedCheck_586_;
goto v_resetjp_577_;
}
else
{
lean_inc(v_p_576_);
lean_dec(v_x_554_);
v___x_578_ = lean_box(0);
v_isShared_579_ = v_isSharedCheck_586_;
goto v_resetjp_577_;
}
v_resetjp_577_:
{
lean_object* v___x_581_; 
if (v_isShared_579_ == 0)
{
lean_ctor_set_tag(v___x_578_, 0);
v___x_581_ = v___x_578_;
goto v_reusejp_580_;
}
else
{
lean_object* v_reuseFailAlloc_585_; 
v_reuseFailAlloc_585_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_585_, 0, v_p_576_);
v___x_581_ = v_reuseFailAlloc_585_;
goto v_reusejp_580_;
}
v_reusejp_580_:
{
lean_object* v___x_582_; lean_object* v___x_583_; lean_object* v___x_584_; 
v___x_582_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_582_, 0, v___x_581_);
v___x_583_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_583_, 0, v___x_582_);
v___x_584_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_584_, 0, v___x_583_);
return v___x_584_;
}
}
}
case 4:
{
lean_object* v_p_587_; lean_object* v___x_589_; uint8_t v_isShared_590_; uint8_t v_isSharedCheck_598_; 
v_p_587_ = lean_ctor_get(v_x_554_, 0);
v_isSharedCheck_598_ = !lean_is_exclusive(v_x_554_);
if (v_isSharedCheck_598_ == 0)
{
v___x_589_ = v_x_554_;
v_isShared_590_ = v_isSharedCheck_598_;
goto v_resetjp_588_;
}
else
{
lean_inc(v_p_587_);
lean_dec(v_x_554_);
v___x_589_ = lean_box(0);
v_isShared_590_ = v_isSharedCheck_598_;
goto v_resetjp_588_;
}
v_resetjp_588_:
{
lean_object* v___x_592_; 
if (v_isShared_590_ == 0)
{
lean_ctor_set_tag(v___x_589_, 0);
v___x_592_ = v___x_589_;
goto v_reusejp_591_;
}
else
{
lean_object* v_reuseFailAlloc_597_; 
v_reuseFailAlloc_597_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_597_, 0, v_p_587_);
v___x_592_ = v_reuseFailAlloc_597_;
goto v_reusejp_591_;
}
v_reusejp_591_:
{
lean_object* v___x_593_; lean_object* v___x_594_; lean_object* v___x_595_; lean_object* v___x_596_; 
v___x_593_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_593_, 0, v___x_592_);
v___x_594_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_594_, 0, v___x_593_);
v___x_595_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_595_, 0, v___x_594_);
v___x_596_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_596_, 0, v___x_595_);
return v___x_596_;
}
}
}
case 5:
{
lean_object* v_p_599_; lean_object* v___x_601_; uint8_t v_isShared_602_; uint8_t v_isSharedCheck_611_; 
v_p_599_ = lean_ctor_get(v_x_554_, 0);
v_isSharedCheck_611_ = !lean_is_exclusive(v_x_554_);
if (v_isSharedCheck_611_ == 0)
{
v___x_601_ = v_x_554_;
v_isShared_602_ = v_isSharedCheck_611_;
goto v_resetjp_600_;
}
else
{
lean_inc(v_p_599_);
lean_dec(v_x_554_);
v___x_601_ = lean_box(0);
v_isShared_602_ = v_isSharedCheck_611_;
goto v_resetjp_600_;
}
v_resetjp_600_:
{
lean_object* v___x_604_; 
if (v_isShared_602_ == 0)
{
lean_ctor_set_tag(v___x_601_, 0);
v___x_604_ = v___x_601_;
goto v_reusejp_603_;
}
else
{
lean_object* v_reuseFailAlloc_610_; 
v_reuseFailAlloc_610_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_610_, 0, v_p_599_);
v___x_604_ = v_reuseFailAlloc_610_;
goto v_reusejp_603_;
}
v_reusejp_603_:
{
lean_object* v___x_605_; lean_object* v___x_606_; lean_object* v___x_607_; lean_object* v___x_608_; lean_object* v___x_609_; 
v___x_605_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_605_, 0, v___x_604_);
v___x_606_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_606_, 0, v___x_605_);
v___x_607_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_607_, 0, v___x_606_);
v___x_608_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_608_, 0, v___x_607_);
v___x_609_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_609_, 0, v___x_608_);
return v___x_609_;
}
}
}
case 6:
{
lean_object* v_t_612_; lean_object* v_p_613_; lean_object* v_q_614_; lean_object* v___x_615_; lean_object* v___x_616_; lean_object* v___x_617_; lean_object* v___x_618_; lean_object* v___x_619_; lean_object* v___x_620_; lean_object* v___x_621_; lean_object* v___x_622_; lean_object* v___x_623_; 
v_t_612_ = lean_ctor_get(v_x_554_, 0);
lean_inc(v_t_612_);
v_p_613_ = lean_ctor_get(v_x_554_, 1);
lean_inc(v_p_613_);
v_q_614_ = lean_ctor_get(v_x_554_, 2);
lean_inc(v_q_614_);
lean_dec_ref_known(v_x_554_, 3);
v___x_615_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_615_, 0, v_p_613_);
lean_ctor_set(v___x_615_, 1, v_q_614_);
v___x_616_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_616_, 0, v_t_612_);
lean_ctor_set(v___x_616_, 1, v___x_615_);
v___x_617_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_617_, 0, v___x_616_);
v___x_618_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_618_, 0, v___x_617_);
v___x_619_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_619_, 0, v___x_618_);
v___x_620_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_620_, 0, v___x_619_);
v___x_621_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_621_, 0, v___x_620_);
v___x_622_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_622_, 0, v___x_621_);
v___x_623_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_623_, 0, v___x_622_);
return v___x_623_;
}
case 7:
{
lean_object* v_t_624_; lean_object* v_r_625_; lean_object* v_p_x27_626_; lean_object* v_p_627_; lean_object* v___x_628_; lean_object* v___x_629_; lean_object* v___x_630_; lean_object* v___x_631_; lean_object* v___x_632_; lean_object* v___x_633_; lean_object* v___x_634_; lean_object* v___x_635_; lean_object* v___x_636_; lean_object* v___x_637_; lean_object* v___x_638_; 
v_t_624_ = lean_ctor_get(v_x_554_, 0);
lean_inc(v_t_624_);
v_r_625_ = lean_ctor_get(v_x_554_, 1);
lean_inc(v_r_625_);
v_p_x27_626_ = lean_ctor_get(v_x_554_, 2);
lean_inc(v_p_x27_626_);
v_p_627_ = lean_ctor_get(v_x_554_, 3);
lean_inc(v_p_627_);
lean_dec_ref_known(v_x_554_, 4);
v___x_628_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_628_, 0, v_p_x27_626_);
lean_ctor_set(v___x_628_, 1, v_p_627_);
v___x_629_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_629_, 0, v_r_625_);
lean_ctor_set(v___x_629_, 1, v___x_628_);
v___x_630_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_630_, 0, v_t_624_);
lean_ctor_set(v___x_630_, 1, v___x_629_);
v___x_631_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_631_, 0, v___x_630_);
v___x_632_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_632_, 0, v___x_631_);
v___x_633_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_633_, 0, v___x_632_);
v___x_634_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_634_, 0, v___x_633_);
v___x_635_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_635_, 0, v___x_634_);
v___x_636_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_636_, 0, v___x_635_);
v___x_637_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_637_, 0, v___x_636_);
v___x_638_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_638_, 0, v___x_637_);
return v___x_638_;
}
case 8:
{
lean_object* v_t_639_; lean_object* v_p_640_; lean_object* v___x_642_; uint8_t v_isShared_643_; uint8_t v_isSharedCheck_656_; 
v_t_639_ = lean_ctor_get(v_x_554_, 0);
v_p_640_ = lean_ctor_get(v_x_554_, 1);
v_isSharedCheck_656_ = !lean_is_exclusive(v_x_554_);
if (v_isSharedCheck_656_ == 0)
{
v___x_642_ = v_x_554_;
v_isShared_643_ = v_isSharedCheck_656_;
goto v_resetjp_641_;
}
else
{
lean_inc(v_p_640_);
lean_inc(v_t_639_);
lean_dec(v_x_554_);
v___x_642_ = lean_box(0);
v_isShared_643_ = v_isSharedCheck_656_;
goto v_resetjp_641_;
}
v_resetjp_641_:
{
lean_object* v___x_645_; 
if (v_isShared_643_ == 0)
{
lean_ctor_set_tag(v___x_642_, 0);
v___x_645_ = v___x_642_;
goto v_reusejp_644_;
}
else
{
lean_object* v_reuseFailAlloc_655_; 
v_reuseFailAlloc_655_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_655_, 0, v_t_639_);
lean_ctor_set(v_reuseFailAlloc_655_, 1, v_p_640_);
v___x_645_ = v_reuseFailAlloc_655_;
goto v_reusejp_644_;
}
v_reusejp_644_:
{
lean_object* v___x_646_; lean_object* v___x_647_; lean_object* v___x_648_; lean_object* v___x_649_; lean_object* v___x_650_; lean_object* v___x_651_; lean_object* v___x_652_; lean_object* v___x_653_; lean_object* v___x_654_; 
v___x_646_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_646_, 0, v___x_645_);
v___x_647_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_647_, 0, v___x_646_);
v___x_648_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_648_, 0, v___x_647_);
v___x_649_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_649_, 0, v___x_648_);
v___x_650_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_650_, 0, v___x_649_);
v___x_651_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_651_, 0, v___x_650_);
v___x_652_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_652_, 0, v___x_651_);
v___x_653_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_653_, 0, v___x_652_);
v___x_654_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_654_, 0, v___x_653_);
return v___x_654_;
}
}
}
case 9:
{
lean_object* v_t_657_; lean_object* v_p_658_; lean_object* v___x_660_; uint8_t v_isShared_661_; uint8_t v_isSharedCheck_675_; 
v_t_657_ = lean_ctor_get(v_x_554_, 0);
v_p_658_ = lean_ctor_get(v_x_554_, 1);
v_isSharedCheck_675_ = !lean_is_exclusive(v_x_554_);
if (v_isSharedCheck_675_ == 0)
{
v___x_660_ = v_x_554_;
v_isShared_661_ = v_isSharedCheck_675_;
goto v_resetjp_659_;
}
else
{
lean_inc(v_p_658_);
lean_inc(v_t_657_);
lean_dec(v_x_554_);
v___x_660_ = lean_box(0);
v_isShared_661_ = v_isSharedCheck_675_;
goto v_resetjp_659_;
}
v_resetjp_659_:
{
lean_object* v___x_663_; 
if (v_isShared_661_ == 0)
{
lean_ctor_set_tag(v___x_660_, 0);
v___x_663_ = v___x_660_;
goto v_reusejp_662_;
}
else
{
lean_object* v_reuseFailAlloc_674_; 
v_reuseFailAlloc_674_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_674_, 0, v_t_657_);
lean_ctor_set(v_reuseFailAlloc_674_, 1, v_p_658_);
v___x_663_ = v_reuseFailAlloc_674_;
goto v_reusejp_662_;
}
v_reusejp_662_:
{
lean_object* v___x_664_; lean_object* v___x_665_; lean_object* v___x_666_; lean_object* v___x_667_; lean_object* v___x_668_; lean_object* v___x_669_; lean_object* v___x_670_; lean_object* v___x_671_; lean_object* v___x_672_; lean_object* v___x_673_; 
v___x_664_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_664_, 0, v___x_663_);
v___x_665_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_665_, 0, v___x_664_);
v___x_666_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_666_, 0, v___x_665_);
v___x_667_ = lean_alloc_ctor(1, 1, 0);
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
return v___x_673_;
}
}
}
case 10:
{
lean_object* v_t_676_; lean_object* v_r_677_; lean_object* v_p_x27_678_; lean_object* v_p_679_; lean_object* v___x_680_; lean_object* v___x_681_; lean_object* v___x_682_; lean_object* v___x_683_; lean_object* v___x_684_; lean_object* v___x_685_; lean_object* v___x_686_; lean_object* v___x_687_; lean_object* v___x_688_; lean_object* v___x_689_; lean_object* v___x_690_; lean_object* v___x_691_; lean_object* v___x_692_; lean_object* v___x_693_; 
v_t_676_ = lean_ctor_get(v_x_554_, 0);
lean_inc(v_t_676_);
v_r_677_ = lean_ctor_get(v_x_554_, 1);
lean_inc(v_r_677_);
v_p_x27_678_ = lean_ctor_get(v_x_554_, 2);
lean_inc(v_p_x27_678_);
v_p_679_ = lean_ctor_get(v_x_554_, 3);
lean_inc(v_p_679_);
lean_dec_ref_known(v_x_554_, 4);
v___x_680_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_680_, 0, v_p_x27_678_);
lean_ctor_set(v___x_680_, 1, v_p_679_);
v___x_681_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_681_, 0, v_r_677_);
lean_ctor_set(v___x_681_, 1, v___x_680_);
v___x_682_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_682_, 0, v_t_676_);
lean_ctor_set(v___x_682_, 1, v___x_681_);
v___x_683_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_683_, 0, v___x_682_);
v___x_684_ = lean_alloc_ctor(1, 1, 0);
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
v___x_693_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_693_, 0, v___x_692_);
return v___x_693_;
}
case 11:
{
lean_object* v_t_694_; lean_object* v_p_695_; lean_object* v___x_697_; uint8_t v_isShared_698_; uint8_t v_isSharedCheck_714_; 
v_t_694_ = lean_ctor_get(v_x_554_, 0);
v_p_695_ = lean_ctor_get(v_x_554_, 1);
v_isSharedCheck_714_ = !lean_is_exclusive(v_x_554_);
if (v_isSharedCheck_714_ == 0)
{
v___x_697_ = v_x_554_;
v_isShared_698_ = v_isSharedCheck_714_;
goto v_resetjp_696_;
}
else
{
lean_inc(v_p_695_);
lean_inc(v_t_694_);
lean_dec(v_x_554_);
v___x_697_ = lean_box(0);
v_isShared_698_ = v_isSharedCheck_714_;
goto v_resetjp_696_;
}
v_resetjp_696_:
{
lean_object* v___x_700_; 
if (v_isShared_698_ == 0)
{
lean_ctor_set_tag(v___x_697_, 0);
v___x_700_ = v___x_697_;
goto v_reusejp_699_;
}
else
{
lean_object* v_reuseFailAlloc_713_; 
v_reuseFailAlloc_713_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_713_, 0, v_t_694_);
lean_ctor_set(v_reuseFailAlloc_713_, 1, v_p_695_);
v___x_700_ = v_reuseFailAlloc_713_;
goto v_reusejp_699_;
}
v_reusejp_699_:
{
lean_object* v___x_701_; lean_object* v___x_702_; lean_object* v___x_703_; lean_object* v___x_704_; lean_object* v___x_705_; lean_object* v___x_706_; lean_object* v___x_707_; lean_object* v___x_708_; lean_object* v___x_709_; lean_object* v___x_710_; lean_object* v___x_711_; lean_object* v___x_712_; 
v___x_701_ = lean_alloc_ctor(0, 1, 0);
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
v___x_708_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_708_, 0, v___x_707_);
v___x_709_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_709_, 0, v___x_708_);
v___x_710_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_710_, 0, v___x_709_);
v___x_711_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_711_, 0, v___x_710_);
v___x_712_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_712_, 0, v___x_711_);
return v___x_712_;
}
}
}
default: 
{
lean_object* v_t_715_; lean_object* v_p_716_; lean_object* v_q_717_; lean_object* v___x_718_; lean_object* v___x_719_; lean_object* v___x_720_; lean_object* v___x_721_; lean_object* v___x_722_; lean_object* v___x_723_; lean_object* v___x_724_; lean_object* v___x_725_; lean_object* v___x_726_; lean_object* v___x_727_; lean_object* v___x_728_; lean_object* v___x_729_; lean_object* v___x_730_; lean_object* v___x_731_; 
v_t_715_ = lean_ctor_get(v_x_554_, 0);
lean_inc(v_t_715_);
v_p_716_ = lean_ctor_get(v_x_554_, 1);
lean_inc(v_p_716_);
v_q_717_ = lean_ctor_get(v_x_554_, 2);
lean_inc(v_q_717_);
lean_dec_ref_known(v_x_554_, 3);
v___x_718_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_718_, 0, v_p_716_);
lean_ctor_set(v___x_718_, 1, v_q_717_);
v___x_719_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_719_, 0, v_t_715_);
lean_ctor_set(v___x_719_, 1, v___x_718_);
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
v___x_726_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_726_, 0, v___x_725_);
v___x_727_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_727_, 0, v___x_726_);
v___x_728_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_728_, 0, v___x_727_);
v___x_729_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_729_, 0, v___x_728_);
v___x_730_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_730_, 0, v___x_729_);
v___x_731_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_731_, 0, v___x_730_);
return v___x_731_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv(lean_object* v_S_737_, lean_object* v_d_738_, lean_object* v_T_739_){
_start:
{
lean_object* v___x_740_; 
v___x_740_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___closed__2));
return v___x_740_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv___boxed(lean_object* v_S_741_, lean_object* v_d_742_, lean_object* v_T_743_){
_start:
{
lean_object* v_res_744_; 
v_res_744_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv(v_S_741_, v_d_742_, v_T_743_);
lean_dec(v_T_743_);
lean_dec(v_d_742_);
lean_dec(v_S_741_);
return v_res_744_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_instFintypeTag___lam__0(lean_object* v___x_745_, lean_object* v_i_746_){
_start:
{
lean_inc(v___x_745_);
return v___x_745_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_instFintypeTag___lam__0___boxed(lean_object* v___x_747_, lean_object* v_i_748_){
_start:
{
lean_object* v_res_749_; 
v_res_749_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_instFintypeTag___lam__0(v___x_747_, v_i_748_);
lean_dec(v_i_748_);
lean_dec(v___x_747_);
return v_res_749_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_instFintypeTag___lam__2(lean_object* v___x_750_, lean_object* v_i_751_){
_start:
{
lean_inc(v___x_750_);
return v___x_750_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_instFintypeTag___lam__2___boxed(lean_object* v___x_752_, lean_object* v_i_753_){
_start:
{
lean_object* v_res_754_; 
v_res_754_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_instFintypeTag___lam__2(v___x_752_, v_i_753_);
lean_dec(v_i_753_);
lean_dec(v___x_752_);
return v_res_754_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_instFintypeTag(lean_object* v_S_755_, lean_object* v_d_756_, lean_object* v_T_757_){
_start:
{
lean_object* v___x_758_; lean_object* v___x_759_; lean_object* v___x_760_; lean_object* v___f_761_; lean_object* v___x_762_; lean_object* v___f_763_; lean_object* v___x_764_; lean_object* v___x_765_; lean_object* v___x_766_; lean_object* v___x_767_; lean_object* v___f_768_; lean_object* v___x_769_; lean_object* v___x_770_; lean_object* v___x_771_; lean_object* v___x_772_; lean_object* v___x_773_; lean_object* v___x_774_; lean_object* v___x_775_; lean_object* v___x_776_; lean_object* v___x_777_; lean_object* v___x_778_; lean_object* v___x_779_; lean_object* v___x_780_; lean_object* v___x_781_; lean_object* v___x_782_; lean_object* v___x_783_; lean_object* v___x_784_; 
v___x_758_ = lp_mathlib_PUnit_fintype;
lean_inc(v_d_756_);
v___x_759_ = l_List_finRange(v_d_756_);
lean_inc(v_S_755_);
v___x_760_ = l_List_finRange(v_S_755_);
lean_inc_n(v___x_760_, 4);
v___f_761_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_instFintypeTag___lam__0___boxed), 2, 1);
lean_closure_set(v___f_761_, 0, v___x_760_);
lean_inc_ref(v___f_761_);
v___x_762_ = lp_mathlib_Sigma_instFintype___redArg(v___f_761_, v___x_760_);
lean_inc(v___x_762_);
v___f_763_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_instFintypeTag___lam__2___boxed), 2, 1);
lean_closure_set(v___f_763_, 0, v___x_762_);
v___x_764_ = lean_unsigned_to_nat(1u);
v___x_765_ = lean_nat_add(v_T_757_, v___x_764_);
v___x_766_ = l_List_finRange(v___x_765_);
lean_inc_n(v___x_766_, 2);
v___x_767_ = lp_mathlib_Sigma_instFintype___redArg(v___f_763_, v___x_766_);
lean_inc_n(v___x_767_, 2);
v___f_768_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_instFintypeTag___lam__2___boxed), 2, 1);
lean_closure_set(v___f_768_, 0, v___x_767_);
v___x_769_ = lp_mathlib_Sigma_instFintype___redArg(v___f_768_, v___x_766_);
v___x_770_ = lp_mathlib_Sigma_instFintype___redArg(v___f_761_, v___x_766_);
lean_inc_n(v___x_770_, 2);
v___x_771_ = lp_mathlib_Multiset_disjSum___redArg(v___x_770_, v___x_767_);
lean_inc(v___x_769_);
v___x_772_ = lp_mathlib_Multiset_disjSum___redArg(v___x_769_, v___x_771_);
v___x_773_ = lp_mathlib_Multiset_disjSum___redArg(v___x_770_, v___x_772_);
v___x_774_ = lp_mathlib_Multiset_disjSum___redArg(v___x_770_, v___x_773_);
v___x_775_ = lp_mathlib_Multiset_disjSum___redArg(v___x_769_, v___x_774_);
v___x_776_ = lp_mathlib_Multiset_disjSum___redArg(v___x_767_, v___x_775_);
v___x_777_ = lp_mathlib_Multiset_disjSum___redArg(v___x_760_, v___x_776_);
v___x_778_ = lp_mathlib_Multiset_disjSum___redArg(v___x_760_, v___x_777_);
v___x_779_ = lp_mathlib_Multiset_disjSum___redArg(v___x_760_, v___x_778_);
v___x_780_ = lp_mathlib_Multiset_disjSum___redArg(v___x_762_, v___x_779_);
v___x_781_ = lp_mathlib_Multiset_disjSum___redArg(v___x_758_, v___x_780_);
v___x_782_ = lp_mathlib_Multiset_disjSum___redArg(v___x_759_, v___x_781_);
v___x_783_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv(v_S_755_, v_d_756_, v_T_757_);
lean_dec(v_d_756_);
lean_dec(v_S_755_);
v___x_784_ = lp_mathlib_Fintype_ofEquiv___redArg(v___x_782_, v___x_783_);
return v___x_784_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_instFintypeTag___boxed(lean_object* v_S_785_, lean_object* v_d_786_, lean_object* v_T_787_){
_start:
{
lean_object* v_res_788_; 
v_res_788_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_instFintypeTag(v_S_785_, v_d_786_, v_T_787_);
lean_dec(v_T_787_);
return v_res_788_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_rk___redArg(lean_object* v_x_789_){
_start:
{
switch(lean_obj_tag(v_x_789_))
{
case 0:
{
lean_object* v___x_790_; 
v___x_790_ = lean_unsigned_to_nat(0u);
return v___x_790_;
}
case 1:
{
lean_object* v___x_791_; 
v___x_791_ = lean_unsigned_to_nat(0u);
return v___x_791_;
}
case 2:
{
lean_object* v___x_792_; 
v___x_792_ = lean_unsigned_to_nat(1u);
return v___x_792_;
}
case 6:
{
lean_object* v_t_793_; lean_object* v___x_794_; lean_object* v___x_795_; lean_object* v___x_796_; lean_object* v___x_797_; lean_object* v___x_798_; 
v_t_793_ = lean_ctor_get(v_x_789_, 0);
v___x_794_ = lean_unsigned_to_nat(16u);
v___x_795_ = lean_unsigned_to_nat(1u);
v___x_796_ = lean_nat_add(v_t_793_, v___x_795_);
v___x_797_ = lean_nat_mul(v___x_794_, v___x_796_);
lean_dec(v___x_796_);
v___x_798_ = lean_nat_add(v___x_797_, v___x_795_);
lean_dec(v___x_797_);
return v___x_798_;
}
case 7:
{
lean_object* v_t_799_; lean_object* v___x_800_; lean_object* v___x_801_; lean_object* v___x_802_; lean_object* v___x_803_; lean_object* v___x_804_; lean_object* v___x_805_; 
v_t_799_ = lean_ctor_get(v_x_789_, 0);
v___x_800_ = lean_unsigned_to_nat(16u);
v___x_801_ = lean_unsigned_to_nat(1u);
v___x_802_ = lean_nat_add(v_t_799_, v___x_801_);
v___x_803_ = lean_nat_mul(v___x_800_, v___x_802_);
lean_dec(v___x_802_);
v___x_804_ = lean_unsigned_to_nat(2u);
v___x_805_ = lean_nat_add(v___x_803_, v___x_804_);
lean_dec(v___x_803_);
return v___x_805_;
}
case 8:
{
lean_object* v_t_806_; lean_object* v___x_807_; lean_object* v___x_808_; lean_object* v___x_809_; lean_object* v___x_810_; lean_object* v___x_811_; lean_object* v___x_812_; 
v_t_806_ = lean_ctor_get(v_x_789_, 0);
v___x_807_ = lean_unsigned_to_nat(16u);
v___x_808_ = lean_unsigned_to_nat(1u);
v___x_809_ = lean_nat_add(v_t_806_, v___x_808_);
v___x_810_ = lean_nat_mul(v___x_807_, v___x_809_);
lean_dec(v___x_809_);
v___x_811_ = lean_unsigned_to_nat(3u);
v___x_812_ = lean_nat_add(v___x_810_, v___x_811_);
lean_dec(v___x_810_);
return v___x_812_;
}
case 9:
{
lean_object* v_t_813_; lean_object* v___x_814_; lean_object* v___x_815_; lean_object* v___x_816_; lean_object* v___x_817_; lean_object* v___x_818_; lean_object* v___x_819_; 
v_t_813_ = lean_ctor_get(v_x_789_, 0);
v___x_814_ = lean_unsigned_to_nat(16u);
v___x_815_ = lean_unsigned_to_nat(1u);
v___x_816_ = lean_nat_add(v_t_813_, v___x_815_);
v___x_817_ = lean_nat_mul(v___x_814_, v___x_816_);
lean_dec(v___x_816_);
v___x_818_ = lean_unsigned_to_nat(4u);
v___x_819_ = lean_nat_add(v___x_817_, v___x_818_);
lean_dec(v___x_817_);
return v___x_819_;
}
case 10:
{
lean_object* v_t_820_; lean_object* v___x_821_; lean_object* v___x_822_; lean_object* v___x_823_; lean_object* v___x_824_; lean_object* v___x_825_; lean_object* v___x_826_; 
v_t_820_ = lean_ctor_get(v_x_789_, 0);
v___x_821_ = lean_unsigned_to_nat(16u);
v___x_822_ = lean_unsigned_to_nat(1u);
v___x_823_ = lean_nat_add(v_t_820_, v___x_822_);
v___x_824_ = lean_nat_mul(v___x_821_, v___x_823_);
lean_dec(v___x_823_);
v___x_825_ = lean_unsigned_to_nat(5u);
v___x_826_ = lean_nat_add(v___x_824_, v___x_825_);
lean_dec(v___x_824_);
return v___x_826_;
}
case 11:
{
lean_object* v_t_827_; lean_object* v___x_828_; lean_object* v___x_829_; lean_object* v___x_830_; lean_object* v___x_831_; lean_object* v___x_832_; lean_object* v___x_833_; 
v_t_827_ = lean_ctor_get(v_x_789_, 0);
v___x_828_ = lean_unsigned_to_nat(16u);
v___x_829_ = lean_unsigned_to_nat(1u);
v___x_830_ = lean_nat_add(v_t_827_, v___x_829_);
v___x_831_ = lean_nat_mul(v___x_828_, v___x_830_);
lean_dec(v___x_830_);
v___x_832_ = lean_unsigned_to_nat(6u);
v___x_833_ = lean_nat_add(v___x_831_, v___x_832_);
lean_dec(v___x_831_);
return v___x_833_;
}
case 12:
{
lean_object* v_t_834_; lean_object* v___x_835_; lean_object* v___x_836_; lean_object* v___x_837_; lean_object* v___x_838_; lean_object* v___x_839_; lean_object* v___x_840_; 
v_t_834_ = lean_ctor_get(v_x_789_, 0);
v___x_835_ = lean_unsigned_to_nat(16u);
v___x_836_ = lean_unsigned_to_nat(1u);
v___x_837_ = lean_nat_add(v_t_834_, v___x_836_);
v___x_838_ = lean_nat_mul(v___x_835_, v___x_837_);
lean_dec(v___x_837_);
v___x_839_ = lean_unsigned_to_nat(7u);
v___x_840_ = lean_nat_add(v___x_838_, v___x_839_);
lean_dec(v___x_838_);
return v___x_840_;
}
default: 
{
lean_object* v___x_841_; 
v___x_841_ = lean_unsigned_to_nat(2u);
return v___x_841_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_rk___redArg___boxed(lean_object* v_x_842_){
_start:
{
lean_object* v_res_843_; 
v_res_843_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_rk___redArg(v_x_842_);
lean_dec(v_x_842_);
return v_res_843_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_rk(lean_object* v_S_844_, lean_object* v_d_845_, lean_object* v_T_846_, lean_object* v_x_847_){
_start:
{
lean_object* v___x_848_; 
v___x_848_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_rk___redArg(v_x_847_);
return v___x_848_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_rk___boxed(lean_object* v_S_849_, lean_object* v_d_850_, lean_object* v_T_851_, lean_object* v_x_852_){
_start:
{
lean_object* v_res_853_; 
v_res_853_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_rk(v_S_849_, v_d_850_, v_T_851_, v_x_852_);
lean_dec(v_x_852_);
lean_dec(v_T_851_);
lean_dec(v_d_850_);
lean_dec(v_S_849_);
return v_res_853_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_enc___redArg___closed__0(void){
_start:
{
lean_object* v___x_854_; lean_object* v___x_855_; lean_object* v___x_856_; 
v___x_854_ = lean_unsigned_to_nat(0u);
v___x_855_ = lean_unsigned_to_nat(1u);
v___x_856_ = lp_mathlib_Nat_pair(v___x_855_, v___x_854_);
return v___x_856_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_enc___redArg(lean_object* v_x_857_){
_start:
{
switch(lean_obj_tag(v_x_857_))
{
case 0:
{
lean_object* v_c_858_; lean_object* v___x_859_; lean_object* v___x_860_; 
v_c_858_ = lean_ctor_get(v_x_857_, 0);
v___x_859_ = lean_unsigned_to_nat(0u);
v___x_860_ = lp_mathlib_Nat_pair(v___x_859_, v_c_858_);
return v___x_860_;
}
case 1:
{
lean_object* v___x_861_; 
v___x_861_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_enc___redArg___closed__0, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_enc___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_enc___redArg___closed__0);
return v___x_861_;
}
case 2:
{
lean_object* v_p_862_; lean_object* v_p_x27_863_; lean_object* v___x_864_; lean_object* v___x_865_; lean_object* v___x_866_; 
v_p_862_ = lean_ctor_get(v_x_857_, 0);
v_p_x27_863_ = lean_ctor_get(v_x_857_, 1);
v___x_864_ = lean_unsigned_to_nat(2u);
v___x_865_ = lp_mathlib_Nat_pair(v_p_862_, v_p_x27_863_);
v___x_866_ = lp_mathlib_Nat_pair(v___x_864_, v___x_865_);
lean_dec(v___x_865_);
return v___x_866_;
}
case 3:
{
lean_object* v_p_867_; lean_object* v___x_868_; lean_object* v___x_869_; 
v_p_867_ = lean_ctor_get(v_x_857_, 0);
v___x_868_ = lean_unsigned_to_nat(3u);
v___x_869_ = lp_mathlib_Nat_pair(v___x_868_, v_p_867_);
return v___x_869_;
}
case 4:
{
lean_object* v_p_870_; lean_object* v___x_871_; lean_object* v___x_872_; 
v_p_870_ = lean_ctor_get(v_x_857_, 0);
v___x_871_ = lean_unsigned_to_nat(4u);
v___x_872_ = lp_mathlib_Nat_pair(v___x_871_, v_p_870_);
return v___x_872_;
}
case 5:
{
lean_object* v_p_873_; lean_object* v___x_874_; lean_object* v___x_875_; 
v_p_873_ = lean_ctor_get(v_x_857_, 0);
v___x_874_ = lean_unsigned_to_nat(5u);
v___x_875_ = lp_mathlib_Nat_pair(v___x_874_, v_p_873_);
return v___x_875_;
}
case 6:
{
lean_object* v_t_876_; lean_object* v_p_877_; lean_object* v_q_878_; lean_object* v___x_879_; lean_object* v___x_880_; lean_object* v___x_881_; lean_object* v___x_882_; 
v_t_876_ = lean_ctor_get(v_x_857_, 0);
v_p_877_ = lean_ctor_get(v_x_857_, 1);
v_q_878_ = lean_ctor_get(v_x_857_, 2);
v___x_879_ = lean_unsigned_to_nat(6u);
v___x_880_ = lp_mathlib_Nat_pair(v_p_877_, v_q_878_);
v___x_881_ = lp_mathlib_Nat_pair(v_t_876_, v___x_880_);
lean_dec(v___x_880_);
v___x_882_ = lp_mathlib_Nat_pair(v___x_879_, v___x_881_);
lean_dec(v___x_881_);
return v___x_882_;
}
case 7:
{
lean_object* v_t_883_; lean_object* v_r_884_; lean_object* v_p_x27_885_; lean_object* v_p_886_; lean_object* v___x_887_; lean_object* v___x_888_; lean_object* v___x_889_; lean_object* v___x_890_; lean_object* v___x_891_; 
v_t_883_ = lean_ctor_get(v_x_857_, 0);
v_r_884_ = lean_ctor_get(v_x_857_, 1);
v_p_x27_885_ = lean_ctor_get(v_x_857_, 2);
v_p_886_ = lean_ctor_get(v_x_857_, 3);
v___x_887_ = lean_unsigned_to_nat(7u);
v___x_888_ = lp_mathlib_Nat_pair(v_p_x27_885_, v_p_886_);
v___x_889_ = lp_mathlib_Nat_pair(v_r_884_, v___x_888_);
lean_dec(v___x_888_);
v___x_890_ = lp_mathlib_Nat_pair(v_t_883_, v___x_889_);
lean_dec(v___x_889_);
v___x_891_ = lp_mathlib_Nat_pair(v___x_887_, v___x_890_);
lean_dec(v___x_890_);
return v___x_891_;
}
case 8:
{
lean_object* v_t_892_; lean_object* v_p_893_; lean_object* v___x_894_; lean_object* v___x_895_; lean_object* v___x_896_; 
v_t_892_ = lean_ctor_get(v_x_857_, 0);
v_p_893_ = lean_ctor_get(v_x_857_, 1);
v___x_894_ = lean_unsigned_to_nat(8u);
v___x_895_ = lp_mathlib_Nat_pair(v_t_892_, v_p_893_);
v___x_896_ = lp_mathlib_Nat_pair(v___x_894_, v___x_895_);
lean_dec(v___x_895_);
return v___x_896_;
}
case 9:
{
lean_object* v_t_897_; lean_object* v_p_898_; lean_object* v___x_899_; lean_object* v___x_900_; lean_object* v___x_901_; 
v_t_897_ = lean_ctor_get(v_x_857_, 0);
v_p_898_ = lean_ctor_get(v_x_857_, 1);
v___x_899_ = lean_unsigned_to_nat(9u);
v___x_900_ = lp_mathlib_Nat_pair(v_t_897_, v_p_898_);
v___x_901_ = lp_mathlib_Nat_pair(v___x_899_, v___x_900_);
lean_dec(v___x_900_);
return v___x_901_;
}
case 10:
{
lean_object* v_t_902_; lean_object* v_r_903_; lean_object* v_p_x27_904_; lean_object* v_p_905_; lean_object* v___x_906_; lean_object* v___x_907_; lean_object* v___x_908_; lean_object* v___x_909_; lean_object* v___x_910_; 
v_t_902_ = lean_ctor_get(v_x_857_, 0);
v_r_903_ = lean_ctor_get(v_x_857_, 1);
v_p_x27_904_ = lean_ctor_get(v_x_857_, 2);
v_p_905_ = lean_ctor_get(v_x_857_, 3);
v___x_906_ = lean_unsigned_to_nat(10u);
v___x_907_ = lp_mathlib_Nat_pair(v_p_x27_904_, v_p_905_);
v___x_908_ = lp_mathlib_Nat_pair(v_r_903_, v___x_907_);
lean_dec(v___x_907_);
v___x_909_ = lp_mathlib_Nat_pair(v_t_902_, v___x_908_);
lean_dec(v___x_908_);
v___x_910_ = lp_mathlib_Nat_pair(v___x_906_, v___x_909_);
lean_dec(v___x_909_);
return v___x_910_;
}
case 11:
{
lean_object* v_t_911_; lean_object* v_p_912_; lean_object* v___x_913_; lean_object* v___x_914_; lean_object* v___x_915_; 
v_t_911_ = lean_ctor_get(v_x_857_, 0);
v_p_912_ = lean_ctor_get(v_x_857_, 1);
v___x_913_ = lean_unsigned_to_nat(11u);
v___x_914_ = lp_mathlib_Nat_pair(v_t_911_, v_p_912_);
v___x_915_ = lp_mathlib_Nat_pair(v___x_913_, v___x_914_);
lean_dec(v___x_914_);
return v___x_915_;
}
default: 
{
lean_object* v_t_916_; lean_object* v_p_917_; lean_object* v_q_918_; lean_object* v___x_919_; lean_object* v___x_920_; lean_object* v___x_921_; lean_object* v___x_922_; 
v_t_916_ = lean_ctor_get(v_x_857_, 0);
v_p_917_ = lean_ctor_get(v_x_857_, 1);
v_q_918_ = lean_ctor_get(v_x_857_, 2);
v___x_919_ = lean_unsigned_to_nat(12u);
v___x_920_ = lp_mathlib_Nat_pair(v_p_917_, v_q_918_);
v___x_921_ = lp_mathlib_Nat_pair(v_t_916_, v___x_920_);
lean_dec(v___x_920_);
v___x_922_ = lp_mathlib_Nat_pair(v___x_919_, v___x_921_);
lean_dec(v___x_921_);
return v___x_922_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_enc___redArg___boxed(lean_object* v_x_923_){
_start:
{
lean_object* v_res_924_; 
v_res_924_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_enc___redArg(v_x_923_);
lean_dec(v_x_923_);
return v_res_924_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_enc(lean_object* v_S_925_, lean_object* v_d_926_, lean_object* v_T_927_, lean_object* v_x_928_){
_start:
{
lean_object* v___x_929_; 
v___x_929_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_enc___redArg(v_x_928_);
return v___x_929_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_enc___boxed(lean_object* v_S_930_, lean_object* v_d_931_, lean_object* v_T_932_, lean_object* v_x_933_){
_start:
{
lean_object* v_res_934_; 
v_res_934_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_enc(v_S_930_, v_d_931_, v_T_932_, v_x_933_);
lean_dec(v_x_933_);
lean_dec(v_T_932_);
lean_dec(v_d_931_);
lean_dec(v_S_930_);
return v_res_934_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Tags_0__TensorEngine_Programs_AttnNet_instFintypeTag_match__5_splitter___redArg(lean_object* v_x_935_, lean_object* v_h__1_936_, lean_object* v_h__2_937_, lean_object* v_h__3_938_, lean_object* v_h__4_939_, lean_object* v_h__5_940_, lean_object* v_h__6_941_, lean_object* v_h__7_942_, lean_object* v_h__8_943_, lean_object* v_h__9_944_, lean_object* v_h__10_945_, lean_object* v_h__11_946_, lean_object* v_h__12_947_, lean_object* v_h__13_948_){
_start:
{
switch(lean_obj_tag(v_x_935_))
{
case 0:
{
lean_object* v_c_949_; lean_object* v___x_950_; 
lean_dec(v_h__13_948_);
lean_dec(v_h__12_947_);
lean_dec(v_h__11_946_);
lean_dec(v_h__10_945_);
lean_dec(v_h__9_944_);
lean_dec(v_h__8_943_);
lean_dec(v_h__7_942_);
lean_dec(v_h__6_941_);
lean_dec(v_h__5_940_);
lean_dec(v_h__4_939_);
lean_dec(v_h__3_938_);
lean_dec(v_h__2_937_);
v_c_949_ = lean_ctor_get(v_x_935_, 0);
lean_inc(v_c_949_);
lean_dec_ref_known(v_x_935_, 1);
v___x_950_ = lean_apply_1(v_h__1_936_, v_c_949_);
return v___x_950_;
}
case 1:
{
lean_object* v___x_951_; lean_object* v___x_952_; 
lean_dec(v_h__13_948_);
lean_dec(v_h__12_947_);
lean_dec(v_h__11_946_);
lean_dec(v_h__10_945_);
lean_dec(v_h__9_944_);
lean_dec(v_h__8_943_);
lean_dec(v_h__7_942_);
lean_dec(v_h__6_941_);
lean_dec(v_h__5_940_);
lean_dec(v_h__4_939_);
lean_dec(v_h__3_938_);
lean_dec(v_h__1_936_);
v___x_951_ = lean_box(0);
v___x_952_ = lean_apply_1(v_h__2_937_, v___x_951_);
return v___x_952_;
}
case 2:
{
lean_object* v_p_953_; lean_object* v_p_x27_954_; lean_object* v___x_955_; 
lean_dec(v_h__13_948_);
lean_dec(v_h__12_947_);
lean_dec(v_h__11_946_);
lean_dec(v_h__10_945_);
lean_dec(v_h__9_944_);
lean_dec(v_h__8_943_);
lean_dec(v_h__7_942_);
lean_dec(v_h__6_941_);
lean_dec(v_h__5_940_);
lean_dec(v_h__4_939_);
lean_dec(v_h__2_937_);
lean_dec(v_h__1_936_);
v_p_953_ = lean_ctor_get(v_x_935_, 0);
lean_inc(v_p_953_);
v_p_x27_954_ = lean_ctor_get(v_x_935_, 1);
lean_inc(v_p_x27_954_);
lean_dec_ref_known(v_x_935_, 2);
v___x_955_ = lean_apply_2(v_h__3_938_, v_p_953_, v_p_x27_954_);
return v___x_955_;
}
case 3:
{
lean_object* v_p_956_; lean_object* v___x_957_; 
lean_dec(v_h__13_948_);
lean_dec(v_h__12_947_);
lean_dec(v_h__11_946_);
lean_dec(v_h__10_945_);
lean_dec(v_h__9_944_);
lean_dec(v_h__8_943_);
lean_dec(v_h__7_942_);
lean_dec(v_h__6_941_);
lean_dec(v_h__5_940_);
lean_dec(v_h__3_938_);
lean_dec(v_h__2_937_);
lean_dec(v_h__1_936_);
v_p_956_ = lean_ctor_get(v_x_935_, 0);
lean_inc(v_p_956_);
lean_dec_ref_known(v_x_935_, 1);
v___x_957_ = lean_apply_1(v_h__4_939_, v_p_956_);
return v___x_957_;
}
case 4:
{
lean_object* v_p_958_; lean_object* v___x_959_; 
lean_dec(v_h__13_948_);
lean_dec(v_h__12_947_);
lean_dec(v_h__11_946_);
lean_dec(v_h__10_945_);
lean_dec(v_h__9_944_);
lean_dec(v_h__8_943_);
lean_dec(v_h__7_942_);
lean_dec(v_h__6_941_);
lean_dec(v_h__4_939_);
lean_dec(v_h__3_938_);
lean_dec(v_h__2_937_);
lean_dec(v_h__1_936_);
v_p_958_ = lean_ctor_get(v_x_935_, 0);
lean_inc(v_p_958_);
lean_dec_ref_known(v_x_935_, 1);
v___x_959_ = lean_apply_1(v_h__5_940_, v_p_958_);
return v___x_959_;
}
case 5:
{
lean_object* v_p_960_; lean_object* v___x_961_; 
lean_dec(v_h__13_948_);
lean_dec(v_h__12_947_);
lean_dec(v_h__11_946_);
lean_dec(v_h__10_945_);
lean_dec(v_h__9_944_);
lean_dec(v_h__8_943_);
lean_dec(v_h__7_942_);
lean_dec(v_h__5_940_);
lean_dec(v_h__4_939_);
lean_dec(v_h__3_938_);
lean_dec(v_h__2_937_);
lean_dec(v_h__1_936_);
v_p_960_ = lean_ctor_get(v_x_935_, 0);
lean_inc(v_p_960_);
lean_dec_ref_known(v_x_935_, 1);
v___x_961_ = lean_apply_1(v_h__6_941_, v_p_960_);
return v___x_961_;
}
case 6:
{
lean_object* v_t_962_; lean_object* v_p_963_; lean_object* v_q_964_; lean_object* v___x_965_; 
lean_dec(v_h__13_948_);
lean_dec(v_h__12_947_);
lean_dec(v_h__11_946_);
lean_dec(v_h__10_945_);
lean_dec(v_h__9_944_);
lean_dec(v_h__8_943_);
lean_dec(v_h__6_941_);
lean_dec(v_h__5_940_);
lean_dec(v_h__4_939_);
lean_dec(v_h__3_938_);
lean_dec(v_h__2_937_);
lean_dec(v_h__1_936_);
v_t_962_ = lean_ctor_get(v_x_935_, 0);
lean_inc(v_t_962_);
v_p_963_ = lean_ctor_get(v_x_935_, 1);
lean_inc(v_p_963_);
v_q_964_ = lean_ctor_get(v_x_935_, 2);
lean_inc(v_q_964_);
lean_dec_ref_known(v_x_935_, 3);
v___x_965_ = lean_apply_3(v_h__7_942_, v_t_962_, v_p_963_, v_q_964_);
return v___x_965_;
}
case 7:
{
lean_object* v_t_966_; lean_object* v_r_967_; lean_object* v_p_x27_968_; lean_object* v_p_969_; lean_object* v___x_970_; 
lean_dec(v_h__13_948_);
lean_dec(v_h__12_947_);
lean_dec(v_h__11_946_);
lean_dec(v_h__10_945_);
lean_dec(v_h__9_944_);
lean_dec(v_h__7_942_);
lean_dec(v_h__6_941_);
lean_dec(v_h__5_940_);
lean_dec(v_h__4_939_);
lean_dec(v_h__3_938_);
lean_dec(v_h__2_937_);
lean_dec(v_h__1_936_);
v_t_966_ = lean_ctor_get(v_x_935_, 0);
lean_inc(v_t_966_);
v_r_967_ = lean_ctor_get(v_x_935_, 1);
lean_inc(v_r_967_);
v_p_x27_968_ = lean_ctor_get(v_x_935_, 2);
lean_inc(v_p_x27_968_);
v_p_969_ = lean_ctor_get(v_x_935_, 3);
lean_inc(v_p_969_);
lean_dec_ref_known(v_x_935_, 4);
v___x_970_ = lean_apply_4(v_h__8_943_, v_t_966_, v_r_967_, v_p_x27_968_, v_p_969_);
return v___x_970_;
}
case 8:
{
lean_object* v_t_971_; lean_object* v_p_972_; lean_object* v___x_973_; 
lean_dec(v_h__13_948_);
lean_dec(v_h__12_947_);
lean_dec(v_h__11_946_);
lean_dec(v_h__10_945_);
lean_dec(v_h__8_943_);
lean_dec(v_h__7_942_);
lean_dec(v_h__6_941_);
lean_dec(v_h__5_940_);
lean_dec(v_h__4_939_);
lean_dec(v_h__3_938_);
lean_dec(v_h__2_937_);
lean_dec(v_h__1_936_);
v_t_971_ = lean_ctor_get(v_x_935_, 0);
lean_inc(v_t_971_);
v_p_972_ = lean_ctor_get(v_x_935_, 1);
lean_inc(v_p_972_);
lean_dec_ref_known(v_x_935_, 2);
v___x_973_ = lean_apply_2(v_h__9_944_, v_t_971_, v_p_972_);
return v___x_973_;
}
case 9:
{
lean_object* v_t_974_; lean_object* v_p_975_; lean_object* v___x_976_; 
lean_dec(v_h__13_948_);
lean_dec(v_h__12_947_);
lean_dec(v_h__11_946_);
lean_dec(v_h__9_944_);
lean_dec(v_h__8_943_);
lean_dec(v_h__7_942_);
lean_dec(v_h__6_941_);
lean_dec(v_h__5_940_);
lean_dec(v_h__4_939_);
lean_dec(v_h__3_938_);
lean_dec(v_h__2_937_);
lean_dec(v_h__1_936_);
v_t_974_ = lean_ctor_get(v_x_935_, 0);
lean_inc(v_t_974_);
v_p_975_ = lean_ctor_get(v_x_935_, 1);
lean_inc(v_p_975_);
lean_dec_ref_known(v_x_935_, 2);
v___x_976_ = lean_apply_2(v_h__10_945_, v_t_974_, v_p_975_);
return v___x_976_;
}
case 10:
{
lean_object* v_t_977_; lean_object* v_r_978_; lean_object* v_p_x27_979_; lean_object* v_p_980_; lean_object* v___x_981_; 
lean_dec(v_h__13_948_);
lean_dec(v_h__12_947_);
lean_dec(v_h__10_945_);
lean_dec(v_h__9_944_);
lean_dec(v_h__8_943_);
lean_dec(v_h__7_942_);
lean_dec(v_h__6_941_);
lean_dec(v_h__5_940_);
lean_dec(v_h__4_939_);
lean_dec(v_h__3_938_);
lean_dec(v_h__2_937_);
lean_dec(v_h__1_936_);
v_t_977_ = lean_ctor_get(v_x_935_, 0);
lean_inc(v_t_977_);
v_r_978_ = lean_ctor_get(v_x_935_, 1);
lean_inc(v_r_978_);
v_p_x27_979_ = lean_ctor_get(v_x_935_, 2);
lean_inc(v_p_x27_979_);
v_p_980_ = lean_ctor_get(v_x_935_, 3);
lean_inc(v_p_980_);
lean_dec_ref_known(v_x_935_, 4);
v___x_981_ = lean_apply_4(v_h__11_946_, v_t_977_, v_r_978_, v_p_x27_979_, v_p_980_);
return v___x_981_;
}
case 11:
{
lean_object* v_t_982_; lean_object* v_p_983_; lean_object* v___x_984_; 
lean_dec(v_h__13_948_);
lean_dec(v_h__11_946_);
lean_dec(v_h__10_945_);
lean_dec(v_h__9_944_);
lean_dec(v_h__8_943_);
lean_dec(v_h__7_942_);
lean_dec(v_h__6_941_);
lean_dec(v_h__5_940_);
lean_dec(v_h__4_939_);
lean_dec(v_h__3_938_);
lean_dec(v_h__2_937_);
lean_dec(v_h__1_936_);
v_t_982_ = lean_ctor_get(v_x_935_, 0);
lean_inc(v_t_982_);
v_p_983_ = lean_ctor_get(v_x_935_, 1);
lean_inc(v_p_983_);
lean_dec_ref_known(v_x_935_, 2);
v___x_984_ = lean_apply_2(v_h__12_947_, v_t_982_, v_p_983_);
return v___x_984_;
}
default: 
{
lean_object* v_t_985_; lean_object* v_p_986_; lean_object* v_q_987_; lean_object* v___x_988_; 
lean_dec(v_h__12_947_);
lean_dec(v_h__11_946_);
lean_dec(v_h__10_945_);
lean_dec(v_h__9_944_);
lean_dec(v_h__8_943_);
lean_dec(v_h__7_942_);
lean_dec(v_h__6_941_);
lean_dec(v_h__5_940_);
lean_dec(v_h__4_939_);
lean_dec(v_h__3_938_);
lean_dec(v_h__2_937_);
lean_dec(v_h__1_936_);
v_t_985_ = lean_ctor_get(v_x_935_, 0);
lean_inc(v_t_985_);
v_p_986_ = lean_ctor_get(v_x_935_, 1);
lean_inc(v_p_986_);
v_q_987_ = lean_ctor_get(v_x_935_, 2);
lean_inc(v_q_987_);
lean_dec_ref_known(v_x_935_, 3);
v___x_988_ = lean_apply_3(v_h__13_948_, v_t_985_, v_p_986_, v_q_987_);
return v___x_988_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Tags_0__TensorEngine_Programs_AttnNet_instFintypeTag_match__5_splitter(lean_object* v_S_989_, lean_object* v_d_990_, lean_object* v_T_991_, lean_object* v_motive_992_, lean_object* v_x_993_, lean_object* v_h__1_994_, lean_object* v_h__2_995_, lean_object* v_h__3_996_, lean_object* v_h__4_997_, lean_object* v_h__5_998_, lean_object* v_h__6_999_, lean_object* v_h__7_1000_, lean_object* v_h__8_1001_, lean_object* v_h__9_1002_, lean_object* v_h__10_1003_, lean_object* v_h__11_1004_, lean_object* v_h__12_1005_, lean_object* v_h__13_1006_){
_start:
{
switch(lean_obj_tag(v_x_993_))
{
case 0:
{
lean_object* v_c_1007_; lean_object* v___x_1008_; 
lean_dec(v_h__13_1006_);
lean_dec(v_h__12_1005_);
lean_dec(v_h__11_1004_);
lean_dec(v_h__10_1003_);
lean_dec(v_h__9_1002_);
lean_dec(v_h__8_1001_);
lean_dec(v_h__7_1000_);
lean_dec(v_h__6_999_);
lean_dec(v_h__5_998_);
lean_dec(v_h__4_997_);
lean_dec(v_h__3_996_);
lean_dec(v_h__2_995_);
v_c_1007_ = lean_ctor_get(v_x_993_, 0);
lean_inc(v_c_1007_);
lean_dec_ref_known(v_x_993_, 1);
v___x_1008_ = lean_apply_1(v_h__1_994_, v_c_1007_);
return v___x_1008_;
}
case 1:
{
lean_object* v___x_1009_; lean_object* v___x_1010_; 
lean_dec(v_h__13_1006_);
lean_dec(v_h__12_1005_);
lean_dec(v_h__11_1004_);
lean_dec(v_h__10_1003_);
lean_dec(v_h__9_1002_);
lean_dec(v_h__8_1001_);
lean_dec(v_h__7_1000_);
lean_dec(v_h__6_999_);
lean_dec(v_h__5_998_);
lean_dec(v_h__4_997_);
lean_dec(v_h__3_996_);
lean_dec(v_h__1_994_);
v___x_1009_ = lean_box(0);
v___x_1010_ = lean_apply_1(v_h__2_995_, v___x_1009_);
return v___x_1010_;
}
case 2:
{
lean_object* v_p_1011_; lean_object* v_p_x27_1012_; lean_object* v___x_1013_; 
lean_dec(v_h__13_1006_);
lean_dec(v_h__12_1005_);
lean_dec(v_h__11_1004_);
lean_dec(v_h__10_1003_);
lean_dec(v_h__9_1002_);
lean_dec(v_h__8_1001_);
lean_dec(v_h__7_1000_);
lean_dec(v_h__6_999_);
lean_dec(v_h__5_998_);
lean_dec(v_h__4_997_);
lean_dec(v_h__2_995_);
lean_dec(v_h__1_994_);
v_p_1011_ = lean_ctor_get(v_x_993_, 0);
lean_inc(v_p_1011_);
v_p_x27_1012_ = lean_ctor_get(v_x_993_, 1);
lean_inc(v_p_x27_1012_);
lean_dec_ref_known(v_x_993_, 2);
v___x_1013_ = lean_apply_2(v_h__3_996_, v_p_1011_, v_p_x27_1012_);
return v___x_1013_;
}
case 3:
{
lean_object* v_p_1014_; lean_object* v___x_1015_; 
lean_dec(v_h__13_1006_);
lean_dec(v_h__12_1005_);
lean_dec(v_h__11_1004_);
lean_dec(v_h__10_1003_);
lean_dec(v_h__9_1002_);
lean_dec(v_h__8_1001_);
lean_dec(v_h__7_1000_);
lean_dec(v_h__6_999_);
lean_dec(v_h__5_998_);
lean_dec(v_h__3_996_);
lean_dec(v_h__2_995_);
lean_dec(v_h__1_994_);
v_p_1014_ = lean_ctor_get(v_x_993_, 0);
lean_inc(v_p_1014_);
lean_dec_ref_known(v_x_993_, 1);
v___x_1015_ = lean_apply_1(v_h__4_997_, v_p_1014_);
return v___x_1015_;
}
case 4:
{
lean_object* v_p_1016_; lean_object* v___x_1017_; 
lean_dec(v_h__13_1006_);
lean_dec(v_h__12_1005_);
lean_dec(v_h__11_1004_);
lean_dec(v_h__10_1003_);
lean_dec(v_h__9_1002_);
lean_dec(v_h__8_1001_);
lean_dec(v_h__7_1000_);
lean_dec(v_h__6_999_);
lean_dec(v_h__4_997_);
lean_dec(v_h__3_996_);
lean_dec(v_h__2_995_);
lean_dec(v_h__1_994_);
v_p_1016_ = lean_ctor_get(v_x_993_, 0);
lean_inc(v_p_1016_);
lean_dec_ref_known(v_x_993_, 1);
v___x_1017_ = lean_apply_1(v_h__5_998_, v_p_1016_);
return v___x_1017_;
}
case 5:
{
lean_object* v_p_1018_; lean_object* v___x_1019_; 
lean_dec(v_h__13_1006_);
lean_dec(v_h__12_1005_);
lean_dec(v_h__11_1004_);
lean_dec(v_h__10_1003_);
lean_dec(v_h__9_1002_);
lean_dec(v_h__8_1001_);
lean_dec(v_h__7_1000_);
lean_dec(v_h__5_998_);
lean_dec(v_h__4_997_);
lean_dec(v_h__3_996_);
lean_dec(v_h__2_995_);
lean_dec(v_h__1_994_);
v_p_1018_ = lean_ctor_get(v_x_993_, 0);
lean_inc(v_p_1018_);
lean_dec_ref_known(v_x_993_, 1);
v___x_1019_ = lean_apply_1(v_h__6_999_, v_p_1018_);
return v___x_1019_;
}
case 6:
{
lean_object* v_t_1020_; lean_object* v_p_1021_; lean_object* v_q_1022_; lean_object* v___x_1023_; 
lean_dec(v_h__13_1006_);
lean_dec(v_h__12_1005_);
lean_dec(v_h__11_1004_);
lean_dec(v_h__10_1003_);
lean_dec(v_h__9_1002_);
lean_dec(v_h__8_1001_);
lean_dec(v_h__6_999_);
lean_dec(v_h__5_998_);
lean_dec(v_h__4_997_);
lean_dec(v_h__3_996_);
lean_dec(v_h__2_995_);
lean_dec(v_h__1_994_);
v_t_1020_ = lean_ctor_get(v_x_993_, 0);
lean_inc(v_t_1020_);
v_p_1021_ = lean_ctor_get(v_x_993_, 1);
lean_inc(v_p_1021_);
v_q_1022_ = lean_ctor_get(v_x_993_, 2);
lean_inc(v_q_1022_);
lean_dec_ref_known(v_x_993_, 3);
v___x_1023_ = lean_apply_3(v_h__7_1000_, v_t_1020_, v_p_1021_, v_q_1022_);
return v___x_1023_;
}
case 7:
{
lean_object* v_t_1024_; lean_object* v_r_1025_; lean_object* v_p_x27_1026_; lean_object* v_p_1027_; lean_object* v___x_1028_; 
lean_dec(v_h__13_1006_);
lean_dec(v_h__12_1005_);
lean_dec(v_h__11_1004_);
lean_dec(v_h__10_1003_);
lean_dec(v_h__9_1002_);
lean_dec(v_h__7_1000_);
lean_dec(v_h__6_999_);
lean_dec(v_h__5_998_);
lean_dec(v_h__4_997_);
lean_dec(v_h__3_996_);
lean_dec(v_h__2_995_);
lean_dec(v_h__1_994_);
v_t_1024_ = lean_ctor_get(v_x_993_, 0);
lean_inc(v_t_1024_);
v_r_1025_ = lean_ctor_get(v_x_993_, 1);
lean_inc(v_r_1025_);
v_p_x27_1026_ = lean_ctor_get(v_x_993_, 2);
lean_inc(v_p_x27_1026_);
v_p_1027_ = lean_ctor_get(v_x_993_, 3);
lean_inc(v_p_1027_);
lean_dec_ref_known(v_x_993_, 4);
v___x_1028_ = lean_apply_4(v_h__8_1001_, v_t_1024_, v_r_1025_, v_p_x27_1026_, v_p_1027_);
return v___x_1028_;
}
case 8:
{
lean_object* v_t_1029_; lean_object* v_p_1030_; lean_object* v___x_1031_; 
lean_dec(v_h__13_1006_);
lean_dec(v_h__12_1005_);
lean_dec(v_h__11_1004_);
lean_dec(v_h__10_1003_);
lean_dec(v_h__8_1001_);
lean_dec(v_h__7_1000_);
lean_dec(v_h__6_999_);
lean_dec(v_h__5_998_);
lean_dec(v_h__4_997_);
lean_dec(v_h__3_996_);
lean_dec(v_h__2_995_);
lean_dec(v_h__1_994_);
v_t_1029_ = lean_ctor_get(v_x_993_, 0);
lean_inc(v_t_1029_);
v_p_1030_ = lean_ctor_get(v_x_993_, 1);
lean_inc(v_p_1030_);
lean_dec_ref_known(v_x_993_, 2);
v___x_1031_ = lean_apply_2(v_h__9_1002_, v_t_1029_, v_p_1030_);
return v___x_1031_;
}
case 9:
{
lean_object* v_t_1032_; lean_object* v_p_1033_; lean_object* v___x_1034_; 
lean_dec(v_h__13_1006_);
lean_dec(v_h__12_1005_);
lean_dec(v_h__11_1004_);
lean_dec(v_h__9_1002_);
lean_dec(v_h__8_1001_);
lean_dec(v_h__7_1000_);
lean_dec(v_h__6_999_);
lean_dec(v_h__5_998_);
lean_dec(v_h__4_997_);
lean_dec(v_h__3_996_);
lean_dec(v_h__2_995_);
lean_dec(v_h__1_994_);
v_t_1032_ = lean_ctor_get(v_x_993_, 0);
lean_inc(v_t_1032_);
v_p_1033_ = lean_ctor_get(v_x_993_, 1);
lean_inc(v_p_1033_);
lean_dec_ref_known(v_x_993_, 2);
v___x_1034_ = lean_apply_2(v_h__10_1003_, v_t_1032_, v_p_1033_);
return v___x_1034_;
}
case 10:
{
lean_object* v_t_1035_; lean_object* v_r_1036_; lean_object* v_p_x27_1037_; lean_object* v_p_1038_; lean_object* v___x_1039_; 
lean_dec(v_h__13_1006_);
lean_dec(v_h__12_1005_);
lean_dec(v_h__10_1003_);
lean_dec(v_h__9_1002_);
lean_dec(v_h__8_1001_);
lean_dec(v_h__7_1000_);
lean_dec(v_h__6_999_);
lean_dec(v_h__5_998_);
lean_dec(v_h__4_997_);
lean_dec(v_h__3_996_);
lean_dec(v_h__2_995_);
lean_dec(v_h__1_994_);
v_t_1035_ = lean_ctor_get(v_x_993_, 0);
lean_inc(v_t_1035_);
v_r_1036_ = lean_ctor_get(v_x_993_, 1);
lean_inc(v_r_1036_);
v_p_x27_1037_ = lean_ctor_get(v_x_993_, 2);
lean_inc(v_p_x27_1037_);
v_p_1038_ = lean_ctor_get(v_x_993_, 3);
lean_inc(v_p_1038_);
lean_dec_ref_known(v_x_993_, 4);
v___x_1039_ = lean_apply_4(v_h__11_1004_, v_t_1035_, v_r_1036_, v_p_x27_1037_, v_p_1038_);
return v___x_1039_;
}
case 11:
{
lean_object* v_t_1040_; lean_object* v_p_1041_; lean_object* v___x_1042_; 
lean_dec(v_h__13_1006_);
lean_dec(v_h__11_1004_);
lean_dec(v_h__10_1003_);
lean_dec(v_h__9_1002_);
lean_dec(v_h__8_1001_);
lean_dec(v_h__7_1000_);
lean_dec(v_h__6_999_);
lean_dec(v_h__5_998_);
lean_dec(v_h__4_997_);
lean_dec(v_h__3_996_);
lean_dec(v_h__2_995_);
lean_dec(v_h__1_994_);
v_t_1040_ = lean_ctor_get(v_x_993_, 0);
lean_inc(v_t_1040_);
v_p_1041_ = lean_ctor_get(v_x_993_, 1);
lean_inc(v_p_1041_);
lean_dec_ref_known(v_x_993_, 2);
v___x_1042_ = lean_apply_2(v_h__12_1005_, v_t_1040_, v_p_1041_);
return v___x_1042_;
}
default: 
{
lean_object* v_t_1043_; lean_object* v_p_1044_; lean_object* v_q_1045_; lean_object* v___x_1046_; 
lean_dec(v_h__12_1005_);
lean_dec(v_h__11_1004_);
lean_dec(v_h__10_1003_);
lean_dec(v_h__9_1002_);
lean_dec(v_h__8_1001_);
lean_dec(v_h__7_1000_);
lean_dec(v_h__6_999_);
lean_dec(v_h__5_998_);
lean_dec(v_h__4_997_);
lean_dec(v_h__3_996_);
lean_dec(v_h__2_995_);
lean_dec(v_h__1_994_);
v_t_1043_ = lean_ctor_get(v_x_993_, 0);
lean_inc(v_t_1043_);
v_p_1044_ = lean_ctor_get(v_x_993_, 1);
lean_inc(v_p_1044_);
v_q_1045_ = lean_ctor_get(v_x_993_, 2);
lean_inc(v_q_1045_);
lean_dec_ref_known(v_x_993_, 3);
v___x_1046_ = lean_apply_3(v_h__13_1006_, v_t_1043_, v_p_1044_, v_q_1045_);
return v___x_1046_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Tags_0__TensorEngine_Programs_AttnNet_instFintypeTag_match__5_splitter___boxed(lean_object** _args){
lean_object* v_S_1047_ = _args[0];
lean_object* v_d_1048_ = _args[1];
lean_object* v_T_1049_ = _args[2];
lean_object* v_motive_1050_ = _args[3];
lean_object* v_x_1051_ = _args[4];
lean_object* v_h__1_1052_ = _args[5];
lean_object* v_h__2_1053_ = _args[6];
lean_object* v_h__3_1054_ = _args[7];
lean_object* v_h__4_1055_ = _args[8];
lean_object* v_h__5_1056_ = _args[9];
lean_object* v_h__6_1057_ = _args[10];
lean_object* v_h__7_1058_ = _args[11];
lean_object* v_h__8_1059_ = _args[12];
lean_object* v_h__9_1060_ = _args[13];
lean_object* v_h__10_1061_ = _args[14];
lean_object* v_h__11_1062_ = _args[15];
lean_object* v_h__12_1063_ = _args[16];
lean_object* v_h__13_1064_ = _args[17];
_start:
{
lean_object* v_res_1065_; 
v_res_1065_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Tags_0__TensorEngine_Programs_AttnNet_instFintypeTag_match__5_splitter(v_S_1047_, v_d_1048_, v_T_1049_, v_motive_1050_, v_x_1051_, v_h__1_1052_, v_h__2_1053_, v_h__3_1054_, v_h__4_1055_, v_h__5_1056_, v_h__6_1057_, v_h__7_1058_, v_h__8_1059_, v_h__9_1060_, v_h__10_1061_, v_h__11_1062_, v_h__12_1063_, v_h__13_1064_);
lean_dec(v_T_1049_);
lean_dec(v_d_1048_);
lean_dec(v_S_1047_);
return v_res_1065_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__3(lean_object* v___x_1066_, lean_object* v___y_1067_){
_start:
{
lean_object* v_toFun_1068_; lean_object* v___x_1069_; 
v_toFun_1068_ = lean_ctor_get(v___x_1066_, 0);
lean_inc(v_toFun_1068_);
lean_dec_ref(v___x_1066_);
v___x_1069_ = lean_apply_1(v_toFun_1068_, v___y_1067_);
return v___x_1069_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__1(lean_object* v_self_1070_, lean_object* v___y_1071_){
_start:
{
lean_object* v_toFun_1072_; lean_object* v___x_1073_; 
v_toFun_1072_ = lean_ctor_get(v_self_1070_, 0);
lean_inc(v_toFun_1072_);
lean_dec_ref(v_self_1070_);
v___x_1073_ = lean_apply_1(v_toFun_1072_, v___y_1071_);
return v___x_1073_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__5(lean_object* v___x_1074_, lean_object* v___f_1075_, lean_object* v_x_1076_){
_start:
{
lean_object* v___x_1077_; 
v___x_1077_ = lp_mathlib_Finset_sigma___redArg(v___x_1074_, v___f_1075_);
return v___x_1077_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__5___boxed(lean_object* v___x_1078_, lean_object* v___f_1079_, lean_object* v_x_1080_){
_start:
{
lean_object* v_res_1081_; 
v_res_1081_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__5(v___x_1078_, v___f_1079_, v_x_1080_);
lean_dec(v_x_1080_);
return v_res_1081_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__4(lean_object* v___x_1082_, lean_object* v_x_1083_){
_start:
{
lean_inc(v___x_1082_);
return v___x_1082_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__4___boxed(lean_object* v___x_1084_, lean_object* v_x_1085_){
_start:
{
lean_object* v_res_1086_; 
v_res_1086_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__4(v___x_1084_, v_x_1085_);
lean_dec(v_x_1085_);
lean_dec(v___x_1084_);
return v_res_1086_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__0(lean_object* v_S_1087_, lean_object* v_x_1088_){
_start:
{
lean_object* v___x_1089_; 
v___x_1089_ = l_List_finRange(v_S_1087_);
return v___x_1089_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__0___boxed(lean_object* v_S_1090_, lean_object* v_x_1091_){
_start:
{
lean_object* v_res_1092_; 
v_res_1092_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__0(v_S_1090_, v_x_1091_);
lean_dec(v_x_1091_);
return v_res_1092_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__2___closed__1(void){
_start:
{
lean_object* v___x_1094_; 
v___x_1094_ = lp_mathlib_Equiv_refl(lean_box(0));
return v___x_1094_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__2(lean_object* v_rk_1095_, lean_object* v_enc_1096_, lean_object* v___f_1097_, lean_object* v_a_1098_, lean_object* v___f_1099_, lean_object* v_a_1100_){
_start:
{
lean_object* v___x_1101_; lean_object* v___x_1102_; lean_object* v___x_1103_; lean_object* v___x_1104_; lean_object* v___x_1105_; lean_object* v___x_1106_; lean_object* v___x_1107_; lean_object* v___x_1108_; lean_object* v___x_1109_; lean_object* v___x_1110_; uint8_t v___x_1111_; 
v___x_1101_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__2___closed__0));
v___x_1102_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__2___closed__1, &lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__2___closed__1_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__2___closed__1);
lean_inc_ref(v_rk_1095_);
lean_inc(v_a_1100_);
v___x_1103_ = lean_apply_1(v_rk_1095_, v_a_1100_);
lean_inc_ref(v_enc_1096_);
v___x_1104_ = lean_apply_1(v_enc_1096_, v_a_1100_);
v___x_1105_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1105_, 0, v___x_1103_);
lean_ctor_set(v___x_1105_, 1, v___x_1104_);
lean_inc_ref(v___f_1097_);
v___x_1106_ = lean_apply_2(v___f_1097_, v___x_1102_, v___x_1105_);
lean_inc(v_a_1098_);
v___x_1107_ = lean_apply_1(v_rk_1095_, v_a_1098_);
v___x_1108_ = lean_apply_1(v_enc_1096_, v_a_1098_);
v___x_1109_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1109_, 0, v___x_1107_);
lean_ctor_set(v___x_1109_, 1, v___x_1108_);
v___x_1110_ = lean_apply_2(v___f_1097_, v___x_1102_, v___x_1109_);
v___x_1111_ = lp_mathlib_Prod_Lex_decidable___redArg(v___f_1099_, v___x_1101_, v___x_1101_, v___x_1106_, v___x_1110_);
return v___x_1111_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__2___boxed(lean_object* v_rk_1112_, lean_object* v_enc_1113_, lean_object* v___f_1114_, lean_object* v_a_1115_, lean_object* v___f_1116_, lean_object* v_a_1117_){
_start:
{
uint8_t v_res_1118_; lean_object* v_r_1119_; 
v_res_1118_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__2(v_rk_1112_, v_enc_1113_, v___f_1114_, v_a_1115_, v___f_1116_, v_a_1117_);
v_r_1119_ = lean_box(v_res_1118_);
return v_r_1119_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0(lean_object* v_S_1125_, lean_object* v_d_1126_, lean_object* v_T_1127_, lean_object* v_rk_1128_, lean_object* v_enc_1129_, lean_object* v_a_1130_){
_start:
{
lean_object* v___f_1131_; lean_object* v___f_1132_; lean_object* v___f_1133_; lean_object* v___f_1134_; lean_object* v___x_1135_; lean_object* v___x_1136_; lean_object* v___x_1137_; lean_object* v___f_1138_; lean_object* v___x_1139_; lean_object* v___x_1140_; lean_object* v___x_1141_; lean_object* v___f_1142_; lean_object* v___f_1143_; lean_object* v___x_1144_; lean_object* v___x_1145_; lean_object* v___f_1146_; lean_object* v___x_1147_; lean_object* v___x_1148_; lean_object* v___x_1149_; lean_object* v___x_1150_; lean_object* v___x_1151_; lean_object* v___x_1152_; lean_object* v___x_1153_; lean_object* v___x_1154_; lean_object* v___x_1155_; lean_object* v___x_1156_; lean_object* v___x_1157_; lean_object* v___x_1158_; lean_object* v___x_1159_; lean_object* v___x_1160_; lean_object* v___x_1161_; lean_object* v___x_1162_; lean_object* v___x_1163_; lean_object* v___x_1164_; 
lean_inc(v_S_1125_);
v___f_1131_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__0___boxed), 2, 1);
lean_closure_set(v___f_1131_, 0, v_S_1125_);
v___f_1132_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___closed__0));
v___f_1133_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___closed__1));
v___f_1134_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__2___boxed), 6, 5);
lean_closure_set(v___f_1134_, 0, v_rk_1128_);
lean_closure_set(v___f_1134_, 1, v_enc_1129_);
lean_closure_set(v___f_1134_, 2, v___f_1132_);
lean_closure_set(v___f_1134_, 3, v_a_1130_);
lean_closure_set(v___f_1134_, 4, v___f_1133_);
v___x_1135_ = lean_unsigned_to_nat(1u);
v___x_1136_ = lean_nat_add(v_T_1127_, v___x_1135_);
v___x_1137_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv(v_S_1125_, v_d_1126_, v_T_1127_);
v___f_1138_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__3), 2, 1);
lean_closure_set(v___f_1138_, 0, v___x_1137_);
v___x_1139_ = l_List_finRange(v_d_1126_);
v___x_1140_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___closed__2));
v___x_1141_ = l_List_finRange(v_S_1125_);
lean_inc_n(v___x_1141_, 5);
v___f_1142_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__4___boxed), 2, 1);
lean_closure_set(v___f_1142_, 0, v___x_1141_);
lean_inc_ref(v___f_1142_);
v___f_1143_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__5___boxed), 3, 2);
lean_closure_set(v___f_1143_, 0, v___x_1141_);
lean_closure_set(v___f_1143_, 1, v___f_1142_);
v___x_1144_ = lp_mathlib_Finset_sigma___redArg(v___x_1141_, v___f_1131_);
v___x_1145_ = l_List_finRange(v___x_1136_);
lean_inc_ref(v___f_1143_);
lean_inc_n(v___x_1145_, 3);
v___f_1146_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___lam__5___boxed), 3, 2);
lean_closure_set(v___f_1146_, 0, v___x_1145_);
lean_closure_set(v___f_1146_, 1, v___f_1143_);
v___x_1147_ = lp_mathlib_Finset_sigma___redArg(v___x_1145_, v___f_1143_);
v___x_1148_ = lp_mathlib_Finset_sigma___redArg(v___x_1145_, v___f_1146_);
v___x_1149_ = lp_mathlib_Finset_sigma___redArg(v___x_1145_, v___f_1142_);
lean_inc(v___x_1147_);
lean_inc_n(v___x_1149_, 2);
v___x_1150_ = lp_mathlib_Multiset_disjSum___redArg(v___x_1149_, v___x_1147_);
lean_inc(v___x_1148_);
v___x_1151_ = lp_mathlib_Multiset_disjSum___redArg(v___x_1148_, v___x_1150_);
v___x_1152_ = lp_mathlib_Multiset_disjSum___redArg(v___x_1149_, v___x_1151_);
v___x_1153_ = lp_mathlib_Multiset_disjSum___redArg(v___x_1149_, v___x_1152_);
v___x_1154_ = lp_mathlib_Multiset_disjSum___redArg(v___x_1148_, v___x_1153_);
v___x_1155_ = lp_mathlib_Multiset_disjSum___redArg(v___x_1147_, v___x_1154_);
v___x_1156_ = lp_mathlib_Multiset_disjSum___redArg(v___x_1141_, v___x_1155_);
v___x_1157_ = lp_mathlib_Multiset_disjSum___redArg(v___x_1141_, v___x_1156_);
v___x_1158_ = lp_mathlib_Multiset_disjSum___redArg(v___x_1141_, v___x_1157_);
v___x_1159_ = lp_mathlib_Multiset_disjSum___redArg(v___x_1144_, v___x_1158_);
v___x_1160_ = lp_mathlib_Multiset_disjSum___redArg(v___x_1140_, v___x_1159_);
v___x_1161_ = lp_mathlib_Multiset_disjSum___redArg(v___x_1139_, v___x_1160_);
v___x_1162_ = lp_mathlib_Finset_map___redArg(v___f_1138_, v___x_1161_);
v___x_1163_ = lp_mathlib_Multiset_filter___redArg(v___f_1134_, v___x_1162_);
v___x_1164_ = l_List_lengthTR___redArg(v___x_1163_);
lean_dec(v___x_1163_);
return v___x_1164_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0___boxed(lean_object* v_S_1165_, lean_object* v_d_1166_, lean_object* v_T_1167_, lean_object* v_rk_1168_, lean_object* v_enc_1169_, lean_object* v_a_1170_){
_start:
{
lean_object* v_res_1171_; 
v_res_1171_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0(v_S_1165_, v_d_1166_, v_T_1167_, v_rk_1168_, v_enc_1169_, v_a_1170_);
lean_dec(v_T_1167_);
return v_res_1171_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0___redArg___lam__0(lean_object* v_S_1172_, lean_object* v_d_1173_, lean_object* v_T_1174_, lean_object* v_rk_1175_, lean_object* v_enc_1176_, lean_object* v___y_1177_){
_start:
{
lean_object* v___x_1178_; 
v___x_1178_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___at___00TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0_spec__0(v_S_1172_, v_d_1173_, v_T_1174_, v_rk_1175_, v_enc_1176_, v___y_1177_);
return v___x_1178_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0___redArg___lam__0___boxed(lean_object* v_S_1179_, lean_object* v_d_1180_, lean_object* v_T_1181_, lean_object* v_rk_1182_, lean_object* v_enc_1183_, lean_object* v___y_1184_){
_start:
{
lean_object* v_res_1185_; 
v_res_1185_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0___redArg___lam__0(v_S_1179_, v_d_1180_, v_T_1181_, v_rk_1182_, v_enc_1183_, v___y_1184_);
lean_dec(v_T_1181_);
return v_res_1185_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0___redArg(lean_object* v_S_1186_, lean_object* v_d_1187_, lean_object* v_T_1188_, lean_object* v_rk_1189_, lean_object* v_enc_1190_){
_start:
{
lean_object* v___f_1191_; lean_object* v___x_1192_; 
lean_inc_ref(v_rk_1189_);
v___f_1191_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0___redArg___lam__0___boxed), 6, 5);
lean_closure_set(v___f_1191_, 0, v_S_1186_);
lean_closure_set(v___f_1191_, 1, v_d_1187_);
lean_closure_set(v___f_1191_, 2, v_T_1188_);
lean_closure_set(v___f_1191_, 3, v_rk_1189_);
lean_closure_set(v___f_1191_, 4, v_enc_1190_);
v___x_1192_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1192_, 0, v___f_1191_);
lean_ctor_set(v___x_1192_, 1, v_rk_1189_);
return v___x_1192_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_numbering(lean_object* v_S_1193_, lean_object* v_d_1194_, lean_object* v_T_1195_){
_start:
{
lean_object* v___x_1196_; lean_object* v___x_1197_; lean_object* v___x_1198_; 
lean_inc_n(v_T_1195_, 2);
lean_inc_n(v_d_1194_, 2);
lean_inc_n(v_S_1193_, 2);
v___x_1196_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_rk___boxed), 4, 3);
lean_closure_set(v___x_1196_, 0, v_S_1193_);
lean_closure_set(v___x_1196_, 1, v_d_1194_);
lean_closure_set(v___x_1196_, 2, v_T_1195_);
v___x_1197_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_enc___boxed), 4, 3);
lean_closure_set(v___x_1197_, 0, v_S_1193_);
lean_closure_set(v___x_1197_, 1, v_d_1194_);
lean_closure_set(v___x_1197_, 2, v_T_1195_);
v___x_1198_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0___redArg(v_S_1193_, v_d_1194_, v_T_1195_, v___x_1196_, v___x_1197_);
return v___x_1198_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0(lean_object* v_S_1199_, lean_object* v_d_1200_, lean_object* v_T_1201_, lean_object* v_rk_1202_, lean_object* v_enc_1203_, lean_object* v_henc_1204_){
_start:
{
lean_object* v___x_1205_; 
v___x_1205_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey___at___00TensorEngine_Programs_AttnNet_numbering_spec__0___redArg(v_S_1199_, v_d_1200_, v_T_1201_, v_rk_1202_, v_enc_1203_);
return v___x_1205_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Classes(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Tags(uint8_t builtin) {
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
