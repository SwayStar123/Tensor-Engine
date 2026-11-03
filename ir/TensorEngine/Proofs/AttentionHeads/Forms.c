// Lean compiler output
// Module: TensorEngine.Proofs.AttentionHeads.Forms
// Imports: public import Init public meta import Init public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.AttentionHeads.Tags public import TensorEngine.Proofs.AttentionLimit.Forms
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
uint8_t lp_TensorEngine_TensorEngine_Programs_Heads_instDecidableEqTag_decEq___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_mathlib_Multiset_map___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_foldrTR___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_mathlib_finProdFinEquiv___redArg(lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
uint8_t l_Option_decidableEqNone___redArg(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gx___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___lam__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___lam__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___lam__2___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___lam__3(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___lam__3___boxed(lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___lam__0___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___lam__1___boxed, .m_arity = 4, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__1_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___lam__2___boxed, .m_arity = 3, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__2_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___lam__3___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*9 + 0, .m_other = 9, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__4_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_stp___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_stp___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_stp(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_stp___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Function_update___at___00Pi_single___at___00TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0_spec__0_spec__1___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Function_update___at___00Pi_single___at___00TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0_spec__0_spec__1___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Pi_single___at___00TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0_spec__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Pi_single___at___00TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_h0___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_h0___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1_spec__2___lam__0(lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1_spec__2___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1_spec__2___lam__0, .m_arity = 3, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1_spec__2___closed__0 = (const lean_object*)&lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1_spec__2___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1_spec__2(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_h0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Function_update___at___00Pi_single___at___00TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0_spec__0_spec__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Function_update___at___00Pi_single___at___00TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0_spec__0_spec__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_hfF___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_hfF___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_hfF(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_zF___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_zF___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_zF(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_zF___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_yF___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_yF___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_yF(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_yF___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_ytot___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_ytot___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_ytot(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_ytot___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_rdF___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_rdF___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_rdF(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_rdF___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_gyF(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_gyF___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_gAF___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_gAF___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_gAF(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_gAF___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_gHF___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_gHF___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_gHF___lam__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_gHF___lam__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_Heads_gHF___lam__3___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_gHF___lam__3___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_gHF___lam__3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_gHF(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wi(lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_Heads_attnUse___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_attnUse___redArg___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_attnUse___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_attnUse(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_attnUse___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_attnCst___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_attnCst(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_attnCst___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___lam__0(lean_object* v_x_1_, lean_object* v___y_2_){
_start:
{
lean_object* v___x_3_; 
v___x_3_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___lam__0___boxed(lean_object* v_x_4_, lean_object* v___y_5_){
_start:
{
lean_object* v_res_6_; 
v_res_6_ = lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___lam__0(v_x_4_, v___y_5_);
lean_dec(v___y_5_);
lean_dec(v_x_4_);
return v_res_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___lam__1(lean_object* v_x_7_, lean_object* v_x_8_, lean_object* v_x_9_, lean_object* v___y_10_){
_start:
{
lean_object* v___x_11_; 
v___x_11_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___lam__1___boxed(lean_object* v_x_12_, lean_object* v_x_13_, lean_object* v_x_14_, lean_object* v___y_15_){
_start:
{
lean_object* v_res_16_; 
v_res_16_ = lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___lam__1(v_x_12_, v_x_13_, v_x_14_, v___y_15_);
lean_dec(v___y_15_);
lean_dec(v_x_14_);
lean_dec(v_x_13_);
lean_dec(v_x_12_);
return v_res_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___lam__2(lean_object* v_x_17_, lean_object* v_x_18_, lean_object* v___y_19_){
_start:
{
lean_object* v___x_20_; 
v___x_20_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___lam__2___boxed(lean_object* v_x_21_, lean_object* v_x_22_, lean_object* v___y_23_){
_start:
{
lean_object* v_res_24_; 
v_res_24_ = lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___lam__2(v_x_21_, v_x_22_, v___y_23_);
lean_dec(v___y_23_);
lean_dec(v_x_22_);
lean_dec(v_x_21_);
return v_res_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___lam__3(lean_object* v_x_25_){
_start:
{
lean_object* v___x_26_; 
v___x_26_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___lam__3___boxed(lean_object* v_x_27_){
_start:
{
lean_object* v_res_28_; 
v_res_28_ = lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___lam__3(v_x_27_);
lean_dec(v_x_27_);
return v_res_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc(lean_object* v_H_38_, lean_object* v_S_39_, lean_object* v_d_40_, lean_object* v_T_41_){
_start:
{
lean_object* v___x_42_; 
v___x_42_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__4));
return v___x_42_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___boxed(lean_object* v_H_43_, lean_object* v_S_44_, lean_object* v_d_45_, lean_object* v_T_46_){
_start:
{
lean_object* v_res_47_; 
v_res_47_ = lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc(v_H_43_, v_S_44_, v_d_45_, v_T_46_);
lean_dec(v_T_46_);
lean_dec(v_d_45_);
lean_dec(v_S_44_);
lean_dec(v_H_43_);
return v_res_47_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_stp___redArg(lean_object* v_r_48_){
_start:
{
lean_inc(v_r_48_);
return v_r_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_stp___redArg___boxed(lean_object* v_r_49_){
_start:
{
lean_object* v_res_50_; 
v_res_50_ = lp_TensorEngine_TensorEngine_Programs_Heads_stp___redArg(v_r_49_);
lean_dec(v_r_49_);
return v_res_50_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_stp(lean_object* v_T_51_, lean_object* v_t_52_, lean_object* v_r_53_){
_start:
{
lean_inc(v_r_53_);
return v_r_53_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_stp___boxed(lean_object* v_T_54_, lean_object* v_t_55_, lean_object* v_r_56_){
_start:
{
lean_object* v_res_57_; 
v_res_57_ = lp_TensorEngine_TensorEngine_Programs_Heads_stp(v_T_54_, v_t_55_, v_r_56_);
lean_dec(v_r_56_);
lean_dec(v_t_55_);
lean_dec(v_T_54_);
return v_res_57_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Function_update___at___00Pi_single___at___00TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0_spec__0_spec__1___redArg(lean_object* v_f_58_, lean_object* v_a_x27_59_, lean_object* v_v_60_, lean_object* v_a_61_){
_start:
{
uint8_t v___x_62_; 
v___x_62_ = lp_TensorEngine_TensorEngine_Programs_Heads_instDecidableEqTag_decEq___redArg(v_a_61_, v_a_x27_59_);
if (v___x_62_ == 0)
{
lean_object* v___x_63_; 
v___x_63_ = lean_apply_1(v_f_58_, v_a_61_);
return v___x_63_;
}
else
{
lean_dec(v_a_61_);
lean_dec(v_f_58_);
lean_inc(v_v_60_);
return v_v_60_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Function_update___at___00Pi_single___at___00TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0_spec__0_spec__1___redArg___boxed(lean_object* v_f_64_, lean_object* v_a_x27_65_, lean_object* v_v_66_, lean_object* v_a_67_){
_start:
{
lean_object* v_res_68_; 
v_res_68_ = lp_TensorEngine_Function_update___at___00Pi_single___at___00TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0_spec__0_spec__1___redArg(v_f_64_, v_a_x27_65_, v_v_66_, v_a_67_);
lean_dec(v_v_66_);
lean_dec(v_a_x27_65_);
return v_res_68_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Pi_single___at___00TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0_spec__0(lean_object* v_H_69_, lean_object* v_S_70_, lean_object* v_d_71_, lean_object* v_T_72_, lean_object* v_i_73_, lean_object* v_x_74_, lean_object* v_a_75_){
_start:
{
lean_object* v___f_76_; lean_object* v___x_77_; 
v___f_76_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__3));
v___x_77_ = lp_TensorEngine_Function_update___at___00Pi_single___at___00TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0_spec__0_spec__1___redArg(v___f_76_, v_i_73_, v_x_74_, v_a_75_);
return v___x_77_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Pi_single___at___00TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0_spec__0___boxed(lean_object* v_H_78_, lean_object* v_S_79_, lean_object* v_d_80_, lean_object* v_T_81_, lean_object* v_i_82_, lean_object* v_x_83_, lean_object* v_a_84_){
_start:
{
lean_object* v_res_85_; 
v_res_85_ = lp_TensorEngine_Pi_single___at___00TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0_spec__0(v_H_78_, v_S_79_, v_d_80_, v_T_81_, v_i_82_, v_x_83_, v_a_84_);
lean_dec(v_x_83_);
lean_dec(v_i_82_);
lean_dec(v_T_81_);
lean_dec(v_d_80_);
lean_dec(v_S_79_);
lean_dec(v_H_78_);
return v_res_85_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0(lean_object* v_H_86_, lean_object* v_S_87_, lean_object* v_d_88_, lean_object* v_T_89_, lean_object* v_a_90_, lean_object* v_j_91_){
_start:
{
lean_object* v___x_92_; lean_object* v___x_93_; 
v___x_92_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___x_93_ = lp_TensorEngine_Pi_single___at___00TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0_spec__0(v_H_86_, v_S_87_, v_d_88_, v_T_89_, v_a_90_, v___x_92_, v_j_91_);
return v___x_93_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0___boxed(lean_object* v_H_94_, lean_object* v_S_95_, lean_object* v_d_96_, lean_object* v_T_97_, lean_object* v_a_98_, lean_object* v_j_99_){
_start:
{
lean_object* v_res_100_; 
v_res_100_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0(v_H_94_, v_S_95_, v_d_96_, v_T_97_, v_a_98_, v_j_99_);
lean_dec(v_a_98_);
lean_dec(v_T_97_);
lean_dec(v_d_96_);
lean_dec(v_S_95_);
lean_dec(v_H_94_);
return v_res_100_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_h0___lam__0(lean_object* v_x_101_, lean_object* v_p_102_, lean_object* v_H_103_, lean_object* v_S_104_, lean_object* v_d_105_, lean_object* v_T_106_, lean_object* v_c_107_, lean_object* v___y_108_){
_start:
{
lean_object* v___x_109_; lean_object* v___x_110_; lean_object* v___x_111_; lean_object* v___f_112_; 
lean_inc(v_c_107_);
v___x_109_ = lean_apply_2(v_x_101_, v_p_102_, v_c_107_);
v___x_110_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_110_, 0, v_c_107_);
v___x_111_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0(v_H_103_, v_S_104_, v_d_105_, v_T_106_, v___x_110_, v___y_108_);
lean_dec_ref_known(v___x_110_, 1);
v___f_112_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_112_, 0, v___x_109_);
lean_closure_set(v___f_112_, 1, v___x_111_);
return v___f_112_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_h0___lam__0___boxed(lean_object* v_x_113_, lean_object* v_p_114_, lean_object* v_H_115_, lean_object* v_S_116_, lean_object* v_d_117_, lean_object* v_T_118_, lean_object* v_c_119_, lean_object* v___y_120_){
_start:
{
lean_object* v_res_121_; 
v_res_121_ = lp_TensorEngine_TensorEngine_Programs_Heads_h0___lam__0(v_x_113_, v_p_114_, v_H_115_, v_S_116_, v_d_117_, v_T_118_, v_c_119_, v___y_120_);
lean_dec(v_T_118_);
lean_dec(v_d_117_);
lean_dec(v_S_116_);
lean_dec(v_H_115_);
return v_res_121_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1_spec__2___lam__0(lean_object* v_x1_122_, lean_object* v_x2_123_, lean_object* v___y_124_){
_start:
{
lean_object* v___x_125_; lean_object* v___x_126_; lean_object* v___f_127_; 
lean_inc(v___y_124_);
v___x_125_ = lean_apply_1(v_x1_122_, v___y_124_);
v___x_126_ = lean_apply_1(v_x2_123_, v___y_124_);
v___f_127_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_127_, 0, v___x_125_);
lean_closure_set(v___f_127_, 1, v___x_126_);
return v___f_127_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1_spec__2(lean_object* v_s_129_, lean_object* v___y_130_){
_start:
{
lean_object* v___f_131_; lean_object* v___f_132_; lean_object* v___x_382__overap_133_; lean_object* v___x_134_; 
v___f_131_ = ((lean_object*)(lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1_spec__2___closed__0));
v___f_132_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_Heads_instInhabitedLoc___closed__3));
v___x_382__overap_133_ = l_List_foldrTR___redArg(v___f_131_, v___f_132_, v_s_129_);
v___x_134_ = lean_apply_1(v___x_382__overap_133_, v___y_130_);
return v___x_134_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1___redArg(lean_object* v_s_135_, lean_object* v_f_136_, lean_object* v___y_137_){
_start:
{
lean_object* v___x_138_; lean_object* v___x_139_; 
v___x_138_ = lp_mathlib_Multiset_map___redArg(v_f_136_, v_s_135_);
v___x_139_ = lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1_spec__2(v___x_138_, v___y_137_);
return v___x_139_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_h0(lean_object* v_H_140_, lean_object* v_S_141_, lean_object* v_d_142_, lean_object* v_T_143_, lean_object* v_x_144_, lean_object* v_p_145_, lean_object* v_a_146_){
_start:
{
lean_object* v___f_147_; lean_object* v___x_148_; lean_object* v___x_149_; 
lean_inc(v_d_142_);
v___f_147_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_h0___lam__0___boxed), 8, 6);
lean_closure_set(v___f_147_, 0, v_x_144_);
lean_closure_set(v___f_147_, 1, v_p_145_);
lean_closure_set(v___f_147_, 2, v_H_140_);
lean_closure_set(v___f_147_, 3, v_S_141_);
lean_closure_set(v___f_147_, 4, v_d_142_);
lean_closure_set(v___f_147_, 5, v_T_143_);
v___x_148_ = l_List_finRange(v_d_142_);
v___x_149_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1___redArg(v___x_148_, v___f_147_, v_a_146_);
return v___x_149_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1(lean_object* v_00_u03b9_150_, lean_object* v_s_151_, lean_object* v_f_152_, lean_object* v___y_153_){
_start:
{
lean_object* v___x_154_; 
v___x_154_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1___redArg(v_s_151_, v_f_152_, v___y_153_);
return v___x_154_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Function_update___at___00Pi_single___at___00TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0_spec__0_spec__1(lean_object* v_H_155_, lean_object* v_S_156_, lean_object* v_d_157_, lean_object* v_T_158_, lean_object* v_00_u03b2_159_, lean_object* v_f_160_, lean_object* v_a_x27_161_, lean_object* v_v_162_, lean_object* v_a_163_){
_start:
{
lean_object* v___x_164_; 
v___x_164_ = lp_TensorEngine_Function_update___at___00Pi_single___at___00TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0_spec__0_spec__1___redArg(v_f_160_, v_a_x27_161_, v_v_162_, v_a_163_);
return v___x_164_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Function_update___at___00Pi_single___at___00TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0_spec__0_spec__1___boxed(lean_object* v_H_165_, lean_object* v_S_166_, lean_object* v_d_167_, lean_object* v_T_168_, lean_object* v_00_u03b2_169_, lean_object* v_f_170_, lean_object* v_a_x27_171_, lean_object* v_v_172_, lean_object* v_a_173_){
_start:
{
lean_object* v_res_174_; 
v_res_174_ = lp_TensorEngine_Function_update___at___00Pi_single___at___00TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0_spec__0_spec__1(v_H_165_, v_S_166_, v_d_167_, v_T_168_, v_00_u03b2_169_, v_f_170_, v_a_x27_171_, v_v_172_, v_a_173_);
lean_dec(v_v_172_);
lean_dec(v_a_x27_171_);
lean_dec(v_T_168_);
lean_dec(v_d_167_);
lean_dec(v_S_166_);
lean_dec(v_H_165_);
return v_res_174_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_hfF___lam__0(lean_object* v_h_175_, lean_object* v_r_176_, lean_object* v_d_177_, lean_object* v_x_178_, lean_object* v_p_179_, lean_object* v_p_x27_180_, lean_object* v___y_181_){
_start:
{
lean_object* v___x_182_; lean_object* v_gH_183_; lean_object* v___x_184_; lean_object* v___x_185_; lean_object* v___f_186_; 
v___x_182_ = lean_apply_1(v_h_175_, v_r_176_);
v_gH_183_ = lean_ctor_get(v___x_182_, 8);
lean_inc(v_gH_183_);
lean_dec_ref(v___x_182_);
lean_inc(v_p_x27_180_);
v___x_184_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gx___redArg(v_d_177_, v_x_178_, v_p_179_, v_p_x27_180_);
v___x_185_ = lean_apply_2(v_gH_183_, v_p_x27_180_, v___y_181_);
v___f_186_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_186_, 0, v___x_184_);
lean_closure_set(v___f_186_, 1, v___x_185_);
return v___f_186_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_hfF___lam__1(lean_object* v_h_187_, lean_object* v_d_188_, lean_object* v_x_189_, lean_object* v_p_190_, lean_object* v_S_191_, lean_object* v_r_192_, lean_object* v___y_193_){
_start:
{
lean_object* v___f_194_; lean_object* v___x_195_; lean_object* v___x_196_; 
v___f_194_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_hfF___lam__0), 7, 5);
lean_closure_set(v___f_194_, 0, v_h_187_);
lean_closure_set(v___f_194_, 1, v_r_192_);
lean_closure_set(v___f_194_, 2, v_d_188_);
lean_closure_set(v___f_194_, 3, v_x_189_);
lean_closure_set(v___f_194_, 4, v_p_190_);
v___x_195_ = l_List_finRange(v_S_191_);
v___x_196_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1___redArg(v___x_195_, v___f_194_, v___y_193_);
return v___x_196_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_hfF(lean_object* v_H_197_, lean_object* v_S_198_, lean_object* v_d_199_, lean_object* v_T_200_, lean_object* v_x_201_, lean_object* v_00_u03b7_202_, lean_object* v_t_203_, lean_object* v_h_204_, lean_object* v_p_205_, lean_object* v_a_206_){
_start:
{
lean_object* v___f_207_; lean_object* v___x_208_; lean_object* v___x_209_; lean_object* v___x_210_; lean_object* v___f_211_; lean_object* v___f_212_; lean_object* v___f_213_; 
lean_inc(v_S_198_);
lean_inc(v_p_205_);
lean_inc(v_x_201_);
lean_inc(v_d_199_);
v___f_207_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_hfF___lam__1), 7, 5);
lean_closure_set(v___f_207_, 0, v_h_204_);
lean_closure_set(v___f_207_, 1, v_d_199_);
lean_closure_set(v___f_207_, 2, v_x_201_);
lean_closure_set(v___f_207_, 3, v_p_205_);
lean_closure_set(v___f_207_, 4, v_S_198_);
v___x_208_ = l_List_finRange(v_t_203_);
lean_inc(v_a_206_);
v___x_209_ = lp_TensorEngine_TensorEngine_Programs_Heads_h0(v_H_197_, v_S_198_, v_d_199_, v_T_200_, v_x_201_, v_p_205_, v_a_206_);
v___x_210_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1___redArg(v___x_208_, v___f_207_, v_a_206_);
v___f_211_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_211_, 0, v_00_u03b7_202_);
lean_closure_set(v___f_211_, 1, v___x_210_);
v___f_212_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_212_, 0, v___f_211_);
v___f_213_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_213_, 0, v___x_209_);
lean_closure_set(v___f_213_, 1, v___f_212_);
return v___f_213_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_zF___lam__0(lean_object* v_t_214_, lean_object* v_r_215_, lean_object* v_p_216_, lean_object* v_h_217_, lean_object* v_m_218_, lean_object* v_k_219_, lean_object* v_hd_220_, lean_object* v_p_x27_221_, lean_object* v___y_222_){
_start:
{
lean_object* v___x_223_; lean_object* v___x_224_; lean_object* v_gZ_225_; lean_object* v___x_226_; lean_object* v___x_227_; lean_object* v___f_228_; 
lean_inc(v_p_x27_221_);
lean_inc(v_r_215_);
v___x_223_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_223_, 0, v_t_214_);
lean_ctor_set(v___x_223_, 1, v_r_215_);
lean_ctor_set(v___x_223_, 2, v_p_x27_221_);
lean_ctor_set(v___x_223_, 3, v_p_216_);
v___x_224_ = lean_apply_1(v_h_217_, v_r_215_);
v_gZ_225_ = lean_ctor_get(v___x_224_, 7);
lean_inc(v_gZ_225_);
lean_dec_ref(v___x_224_);
v___x_226_ = lean_apply_1(v_m_218_, v___x_223_);
v___x_227_ = lean_apply_4(v_gZ_225_, v_k_219_, v_hd_220_, v_p_x27_221_, v___y_222_);
v___f_228_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_228_, 0, v___x_226_);
lean_closure_set(v___f_228_, 1, v___x_227_);
return v___f_228_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_zF___lam__1(lean_object* v_t_229_, lean_object* v_p_230_, lean_object* v_h_231_, lean_object* v_m_232_, lean_object* v_k_233_, lean_object* v_hd_234_, lean_object* v_S_235_, lean_object* v_r_236_, lean_object* v___y_237_){
_start:
{
lean_object* v___f_238_; lean_object* v___x_239_; lean_object* v___x_240_; 
v___f_238_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_zF___lam__0), 9, 7);
lean_closure_set(v___f_238_, 0, v_t_229_);
lean_closure_set(v___f_238_, 1, v_r_236_);
lean_closure_set(v___f_238_, 2, v_p_230_);
lean_closure_set(v___f_238_, 3, v_h_231_);
lean_closure_set(v___f_238_, 4, v_m_232_);
lean_closure_set(v___f_238_, 5, v_k_233_);
lean_closure_set(v___f_238_, 6, v_hd_234_);
v___x_239_ = l_List_finRange(v_S_235_);
v___x_240_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1___redArg(v___x_239_, v___f_238_, v___y_237_);
return v___x_240_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_zF(lean_object* v_H_241_, lean_object* v_S_242_, lean_object* v_d_243_, lean_object* v_T_244_, lean_object* v_00_u03b7_245_, lean_object* v_m_246_, lean_object* v_t_247_, lean_object* v_h_248_, lean_object* v_k_249_, lean_object* v_hd_250_, lean_object* v_p_251_, lean_object* v_a_252_){
_start:
{
lean_object* v___f_253_; lean_object* v___x_254_; lean_object* v___x_255_; lean_object* v___x_256_; lean_object* v___x_257_; lean_object* v___f_258_; lean_object* v___f_259_; lean_object* v___f_260_; 
lean_inc(v_S_242_);
lean_inc(v_hd_250_);
lean_inc(v_k_249_);
lean_inc(v_p_251_);
lean_inc_n(v_t_247_, 2);
v___f_253_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_zF___lam__1), 9, 7);
lean_closure_set(v___f_253_, 0, v_t_247_);
lean_closure_set(v___f_253_, 1, v_p_251_);
lean_closure_set(v___f_253_, 2, v_h_248_);
lean_closure_set(v___f_253_, 3, v_m_246_);
lean_closure_set(v___f_253_, 4, v_k_249_);
lean_closure_set(v___f_253_, 5, v_hd_250_);
lean_closure_set(v___f_253_, 6, v_S_242_);
v___x_254_ = lean_alloc_ctor(2, 4, 0);
lean_ctor_set(v___x_254_, 0, v_k_249_);
lean_ctor_set(v___x_254_, 1, v_hd_250_);
lean_ctor_set(v___x_254_, 2, v_t_247_);
lean_ctor_set(v___x_254_, 3, v_p_251_);
v___x_255_ = l_List_finRange(v_t_247_);
lean_inc(v_a_252_);
v___x_256_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0(v_H_241_, v_S_242_, v_d_243_, v_T_244_, v___x_254_, v_a_252_);
lean_dec_ref_known(v___x_254_, 4);
lean_dec(v_S_242_);
v___x_257_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1___redArg(v___x_255_, v___f_253_, v_a_252_);
v___f_258_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_258_, 0, v_00_u03b7_245_);
lean_closure_set(v___f_258_, 1, v___x_257_);
v___f_259_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_259_, 0, v___f_258_);
v___f_260_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_260_, 0, v___x_256_);
lean_closure_set(v___f_260_, 1, v___f_259_);
return v___f_260_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_zF___boxed(lean_object* v_H_261_, lean_object* v_S_262_, lean_object* v_d_263_, lean_object* v_T_264_, lean_object* v_00_u03b7_265_, lean_object* v_m_266_, lean_object* v_t_267_, lean_object* v_h_268_, lean_object* v_k_269_, lean_object* v_hd_270_, lean_object* v_p_271_, lean_object* v_a_272_){
_start:
{
lean_object* v_res_273_; 
v_res_273_ = lp_TensorEngine_TensorEngine_Programs_Heads_zF(v_H_261_, v_S_262_, v_d_263_, v_T_264_, v_00_u03b7_265_, v_m_266_, v_t_267_, v_h_268_, v_k_269_, v_hd_270_, v_p_271_, v_a_272_);
lean_dec(v_T_264_);
lean_dec(v_d_263_);
lean_dec(v_H_261_);
return v_res_273_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_yF___lam__0(lean_object* v_hd_274_, lean_object* v_t_275_, lean_object* v_r_276_, lean_object* v_p_277_, lean_object* v_h_278_, lean_object* v_m_279_, lean_object* v_p_x27_280_, lean_object* v___y_281_){
_start:
{
lean_object* v___x_282_; lean_object* v___x_283_; lean_object* v_gy_284_; lean_object* v___x_285_; lean_object* v___x_286_; lean_object* v___f_287_; 
lean_inc(v_p_x27_280_);
lean_inc(v_r_276_);
v___x_282_ = lean_alloc_ctor(5, 5, 0);
lean_ctor_set(v___x_282_, 0, v_hd_274_);
lean_ctor_set(v___x_282_, 1, v_t_275_);
lean_ctor_set(v___x_282_, 2, v_r_276_);
lean_ctor_set(v___x_282_, 3, v_p_x27_280_);
lean_ctor_set(v___x_282_, 4, v_p_277_);
v___x_283_ = lean_apply_1(v_h_278_, v_r_276_);
v_gy_284_ = lean_ctor_get(v___x_283_, 5);
lean_inc(v_gy_284_);
lean_dec_ref(v___x_283_);
v___x_285_ = lean_apply_1(v_m_279_, v___x_282_);
v___x_286_ = lean_apply_2(v_gy_284_, v_p_x27_280_, v___y_281_);
v___f_287_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_287_, 0, v___x_285_);
lean_closure_set(v___f_287_, 1, v___x_286_);
return v___f_287_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_yF___lam__1(lean_object* v_hd_288_, lean_object* v_t_289_, lean_object* v_p_290_, lean_object* v_h_291_, lean_object* v_m_292_, lean_object* v_S_293_, lean_object* v_r_294_, lean_object* v___y_295_){
_start:
{
lean_object* v___f_296_; lean_object* v___x_297_; lean_object* v___x_298_; 
v___f_296_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_yF___lam__0), 8, 6);
lean_closure_set(v___f_296_, 0, v_hd_288_);
lean_closure_set(v___f_296_, 1, v_t_289_);
lean_closure_set(v___f_296_, 2, v_r_294_);
lean_closure_set(v___f_296_, 3, v_p_290_);
lean_closure_set(v___f_296_, 4, v_h_291_);
lean_closure_set(v___f_296_, 5, v_m_292_);
v___x_297_ = l_List_finRange(v_S_293_);
v___x_298_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1___redArg(v___x_297_, v___f_296_, v___y_295_);
return v___x_298_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_yF(lean_object* v_H_299_, lean_object* v_S_300_, lean_object* v_d_301_, lean_object* v_T_302_, lean_object* v_00_u03b7_303_, lean_object* v_m_304_, lean_object* v_t_305_, lean_object* v_h_306_, lean_object* v_hd_307_, lean_object* v_p_308_, lean_object* v_a_309_){
_start:
{
lean_object* v___f_310_; lean_object* v___x_311_; lean_object* v___x_312_; lean_object* v___x_313_; lean_object* v___x_314_; lean_object* v___f_315_; lean_object* v___f_316_; lean_object* v___f_317_; 
lean_inc(v_S_300_);
lean_inc(v_p_308_);
lean_inc_n(v_t_305_, 2);
lean_inc(v_hd_307_);
v___f_310_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_yF___lam__1), 8, 6);
lean_closure_set(v___f_310_, 0, v_hd_307_);
lean_closure_set(v___f_310_, 1, v_t_305_);
lean_closure_set(v___f_310_, 2, v_p_308_);
lean_closure_set(v___f_310_, 3, v_h_306_);
lean_closure_set(v___f_310_, 4, v_m_304_);
lean_closure_set(v___f_310_, 5, v_S_300_);
v___x_311_ = lean_alloc_ctor(6, 3, 0);
lean_ctor_set(v___x_311_, 0, v_hd_307_);
lean_ctor_set(v___x_311_, 1, v_t_305_);
lean_ctor_set(v___x_311_, 2, v_p_308_);
v___x_312_ = l_List_finRange(v_t_305_);
lean_inc(v_a_309_);
v___x_313_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0(v_H_299_, v_S_300_, v_d_301_, v_T_302_, v___x_311_, v_a_309_);
lean_dec_ref_known(v___x_311_, 3);
lean_dec(v_S_300_);
v___x_314_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1___redArg(v___x_312_, v___f_310_, v_a_309_);
v___f_315_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_315_, 0, v_00_u03b7_303_);
lean_closure_set(v___f_315_, 1, v___x_314_);
v___f_316_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_316_, 0, v___f_315_);
v___f_317_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_317_, 0, v___x_313_);
lean_closure_set(v___f_317_, 1, v___f_316_);
return v___f_317_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_yF___boxed(lean_object* v_H_318_, lean_object* v_S_319_, lean_object* v_d_320_, lean_object* v_T_321_, lean_object* v_00_u03b7_322_, lean_object* v_m_323_, lean_object* v_t_324_, lean_object* v_h_325_, lean_object* v_hd_326_, lean_object* v_p_327_, lean_object* v_a_328_){
_start:
{
lean_object* v_res_329_; 
v_res_329_ = lp_TensorEngine_TensorEngine_Programs_Heads_yF(v_H_318_, v_S_319_, v_d_320_, v_T_321_, v_00_u03b7_322_, v_m_323_, v_t_324_, v_h_325_, v_hd_326_, v_p_327_, v_a_328_);
lean_dec(v_T_321_);
lean_dec(v_d_320_);
lean_dec(v_H_318_);
return v_res_329_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_ytot___redArg___lam__0(lean_object* v_L_330_, lean_object* v_p_331_, lean_object* v_hd_332_, lean_object* v___y_333_){
_start:
{
lean_object* v_Y_334_; lean_object* v___x_335_; 
v_Y_334_ = lean_ctor_get(v_L_330_, 3);
lean_inc(v_Y_334_);
lean_dec_ref(v_L_330_);
v___x_335_ = lean_apply_3(v_Y_334_, v_hd_332_, v_p_331_, v___y_333_);
return v___x_335_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_ytot___redArg(lean_object* v_H_336_, lean_object* v_L_337_, lean_object* v_p_338_, lean_object* v_a_339_){
_start:
{
lean_object* v___f_340_; lean_object* v___x_341_; lean_object* v___x_342_; 
v___f_340_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_ytot___redArg___lam__0), 4, 2);
lean_closure_set(v___f_340_, 0, v_L_337_);
lean_closure_set(v___f_340_, 1, v_p_338_);
v___x_341_ = l_List_finRange(v_H_336_);
v___x_342_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1___redArg(v___x_341_, v___f_340_, v_a_339_);
return v___x_342_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_ytot(lean_object* v_H_343_, lean_object* v_S_344_, lean_object* v_d_345_, lean_object* v_T_346_, lean_object* v_L_347_, lean_object* v_p_348_, lean_object* v_a_349_){
_start:
{
lean_object* v___x_350_; 
v___x_350_ = lp_TensorEngine_TensorEngine_Programs_Heads_ytot___redArg(v_H_343_, v_L_347_, v_p_348_, v_a_349_);
return v___x_350_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_ytot___boxed(lean_object* v_H_351_, lean_object* v_S_352_, lean_object* v_d_353_, lean_object* v_T_354_, lean_object* v_L_355_, lean_object* v_p_356_, lean_object* v_a_357_){
_start:
{
lean_object* v_res_358_; 
v_res_358_ = lp_TensorEngine_TensorEngine_Programs_Heads_ytot(v_H_351_, v_S_352_, v_d_353_, v_T_354_, v_L_355_, v_p_356_, v_a_357_);
lean_dec(v_T_354_);
lean_dec(v_d_353_);
lean_dec(v_S_352_);
return v_res_358_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_rdF___lam__0(lean_object* v_r_359_, lean_object* v_m_360_, lean_object* v_dl_361_, lean_object* v_h_362_, lean_object* v_H_363_, lean_object* v_p_x27_364_, lean_object* v___y_365_){
_start:
{
lean_object* v___x_366_; lean_object* v___x_367_; lean_object* v___x_368_; lean_object* v___x_369_; lean_object* v___x_370_; lean_object* v___f_371_; 
lean_inc_n(v_p_x27_364_, 2);
lean_inc(v_r_359_);
v___x_366_ = lean_alloc_ctor(7, 2, 0);
lean_ctor_set(v___x_366_, 0, v_r_359_);
lean_ctor_set(v___x_366_, 1, v_p_x27_364_);
v___x_367_ = lean_apply_1(v_m_360_, v___x_366_);
v___x_368_ = lean_apply_2(v_dl_361_, v_p_x27_364_, v___x_367_);
v___x_369_ = lean_apply_1(v_h_362_, v_r_359_);
v___x_370_ = lp_TensorEngine_TensorEngine_Programs_Heads_ytot___redArg(v_H_363_, v___x_369_, v_p_x27_364_, v___y_365_);
v___f_371_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_371_, 0, v___x_368_);
lean_closure_set(v___f_371_, 1, v___x_370_);
return v___f_371_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_rdF___lam__1(lean_object* v_m_372_, lean_object* v_dl_373_, lean_object* v_h_374_, lean_object* v_H_375_, lean_object* v_S_376_, lean_object* v_r_377_, lean_object* v___y_378_){
_start:
{
lean_object* v___f_379_; lean_object* v___x_380_; lean_object* v___x_381_; 
v___f_379_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_rdF___lam__0), 7, 5);
lean_closure_set(v___f_379_, 0, v_r_377_);
lean_closure_set(v___f_379_, 1, v_m_372_);
lean_closure_set(v___f_379_, 2, v_dl_373_);
lean_closure_set(v___f_379_, 3, v_h_374_);
lean_closure_set(v___f_379_, 4, v_H_375_);
v___x_380_ = l_List_finRange(v_S_376_);
v___x_381_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1___redArg(v___x_380_, v___f_379_, v___y_378_);
return v___x_381_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_rdF(lean_object* v_H_382_, lean_object* v_S_383_, lean_object* v_d_384_, lean_object* v_T_385_, lean_object* v_00_u03b7_386_, lean_object* v_dl_387_, lean_object* v_m_388_, lean_object* v_t_389_, lean_object* v_h_390_, lean_object* v_a_391_){
_start:
{
lean_object* v___f_392_; lean_object* v___x_393_; lean_object* v___x_394_; lean_object* v___x_395_; lean_object* v___x_396_; lean_object* v___f_397_; lean_object* v___f_398_; lean_object* v___f_399_; 
lean_inc(v_S_383_);
lean_inc(v_H_382_);
v___f_392_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_rdF___lam__1), 7, 5);
lean_closure_set(v___f_392_, 0, v_m_388_);
lean_closure_set(v___f_392_, 1, v_dl_387_);
lean_closure_set(v___f_392_, 2, v_h_390_);
lean_closure_set(v___f_392_, 3, v_H_382_);
lean_closure_set(v___f_392_, 4, v_S_383_);
v___x_393_ = lean_box(1);
v___x_394_ = l_List_finRange(v_t_389_);
lean_inc(v_a_391_);
v___x_395_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0(v_H_382_, v_S_383_, v_d_384_, v_T_385_, v___x_393_, v_a_391_);
lean_dec(v_S_383_);
lean_dec(v_H_382_);
v___x_396_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1___redArg(v___x_394_, v___f_392_, v_a_391_);
v___f_397_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_397_, 0, v_00_u03b7_386_);
lean_closure_set(v___f_397_, 1, v___x_396_);
v___f_398_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_398_, 0, v___f_397_);
v___f_399_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_399_, 0, v___x_395_);
lean_closure_set(v___f_399_, 1, v___f_398_);
return v___f_399_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_rdF___boxed(lean_object* v_H_400_, lean_object* v_S_401_, lean_object* v_d_402_, lean_object* v_T_403_, lean_object* v_00_u03b7_404_, lean_object* v_dl_405_, lean_object* v_m_406_, lean_object* v_t_407_, lean_object* v_h_408_, lean_object* v_a_409_){
_start:
{
lean_object* v_res_410_; 
v_res_410_ = lp_TensorEngine_TensorEngine_Programs_Heads_rdF(v_H_400_, v_S_401_, v_d_402_, v_T_403_, v_00_u03b7_404_, v_dl_405_, v_m_406_, v_t_407_, v_h_408_, v_a_409_);
lean_dec(v_T_403_);
lean_dec(v_d_402_);
return v_res_410_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_gyF(lean_object* v_H_411_, lean_object* v_S_412_, lean_object* v_d_413_, lean_object* v_T_414_, lean_object* v_00_u03b7_415_, lean_object* v_dl_416_, lean_object* v_m_417_, lean_object* v_t_418_, lean_object* v_h_419_, lean_object* v_p_420_, lean_object* v_a_421_){
_start:
{
lean_object* v___x_422_; lean_object* v___x_423_; lean_object* v___x_424_; lean_object* v___x_425_; lean_object* v___f_426_; 
lean_inc(v_p_420_);
lean_inc(v_t_418_);
v___x_422_ = lean_alloc_ctor(7, 2, 0);
lean_ctor_set(v___x_422_, 0, v_t_418_);
lean_ctor_set(v___x_422_, 1, v_p_420_);
lean_inc(v_m_417_);
v___x_423_ = lean_apply_1(v_m_417_, v___x_422_);
lean_inc(v_dl_416_);
v___x_424_ = lean_apply_2(v_dl_416_, v_p_420_, v___x_423_);
v___x_425_ = lp_TensorEngine_TensorEngine_Programs_Heads_rdF(v_H_411_, v_S_412_, v_d_413_, v_T_414_, v_00_u03b7_415_, v_dl_416_, v_m_417_, v_t_418_, v_h_419_, v_a_421_);
v___f_426_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_426_, 0, v___x_424_);
lean_closure_set(v___f_426_, 1, v___x_425_);
return v___f_426_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_gyF___boxed(lean_object* v_H_427_, lean_object* v_S_428_, lean_object* v_d_429_, lean_object* v_T_430_, lean_object* v_00_u03b7_431_, lean_object* v_dl_432_, lean_object* v_m_433_, lean_object* v_t_434_, lean_object* v_h_435_, lean_object* v_p_436_, lean_object* v_a_437_){
_start:
{
lean_object* v_res_438_; 
v_res_438_ = lp_TensorEngine_TensorEngine_Programs_Heads_gyF(v_H_427_, v_S_428_, v_d_429_, v_T_430_, v_00_u03b7_431_, v_dl_432_, v_m_433_, v_t_434_, v_h_435_, v_p_436_, v_a_437_);
lean_dec(v_T_430_);
lean_dec(v_d_429_);
return v_res_438_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_gAF___lam__0(lean_object* v_t_439_, lean_object* v_r_440_, lean_object* v_p_441_, lean_object* v_h_442_, lean_object* v_m_443_, lean_object* v_hd_444_, lean_object* v_p_x27_445_, lean_object* v___y_446_){
_start:
{
lean_object* v___x_447_; lean_object* v___x_448_; lean_object* v_A_449_; lean_object* v___x_450_; lean_object* v___x_451_; lean_object* v___f_452_; 
lean_inc(v_p_x27_445_);
lean_inc(v_r_440_);
v___x_447_ = lean_alloc_ctor(8, 4, 0);
lean_ctor_set(v___x_447_, 0, v_t_439_);
lean_ctor_set(v___x_447_, 1, v_r_440_);
lean_ctor_set(v___x_447_, 2, v_p_x27_445_);
lean_ctor_set(v___x_447_, 3, v_p_441_);
v___x_448_ = lean_apply_1(v_h_442_, v_r_440_);
v_A_449_ = lean_ctor_get(v___x_448_, 2);
lean_inc(v_A_449_);
lean_dec_ref(v___x_448_);
v___x_450_ = lean_apply_1(v_m_443_, v___x_447_);
v___x_451_ = lean_apply_3(v_A_449_, v_hd_444_, v_p_x27_445_, v___y_446_);
v___f_452_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_452_, 0, v___x_450_);
lean_closure_set(v___f_452_, 1, v___x_451_);
return v___f_452_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_gAF___lam__1(lean_object* v_t_453_, lean_object* v_p_454_, lean_object* v_h_455_, lean_object* v_m_456_, lean_object* v_hd_457_, lean_object* v_S_458_, lean_object* v_r_459_, lean_object* v___y_460_){
_start:
{
lean_object* v___f_461_; lean_object* v___x_462_; lean_object* v___x_463_; 
v___f_461_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_gAF___lam__0), 8, 6);
lean_closure_set(v___f_461_, 0, v_t_453_);
lean_closure_set(v___f_461_, 1, v_r_459_);
lean_closure_set(v___f_461_, 2, v_p_454_);
lean_closure_set(v___f_461_, 3, v_h_455_);
lean_closure_set(v___f_461_, 4, v_m_456_);
lean_closure_set(v___f_461_, 5, v_hd_457_);
v___x_462_ = l_List_finRange(v_S_458_);
v___x_463_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1___redArg(v___x_462_, v___f_461_, v___y_460_);
return v___x_463_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_gAF(lean_object* v_H_464_, lean_object* v_S_465_, lean_object* v_d_466_, lean_object* v_T_467_, lean_object* v_00_u03b7_468_, lean_object* v_m_469_, lean_object* v_t_470_, lean_object* v_h_471_, lean_object* v_hd_472_, lean_object* v_p_473_, lean_object* v_a_474_){
_start:
{
lean_object* v___f_475_; lean_object* v___x_476_; lean_object* v___x_477_; lean_object* v___x_478_; lean_object* v___x_479_; lean_object* v___f_480_; lean_object* v___f_481_; lean_object* v___f_482_; 
lean_inc(v_S_465_);
lean_inc(v_hd_472_);
lean_inc(v_p_473_);
lean_inc_n(v_t_470_, 2);
v___f_475_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_gAF___lam__1), 8, 6);
lean_closure_set(v___f_475_, 0, v_t_470_);
lean_closure_set(v___f_475_, 1, v_p_473_);
lean_closure_set(v___f_475_, 2, v_h_471_);
lean_closure_set(v___f_475_, 3, v_m_469_);
lean_closure_set(v___f_475_, 4, v_hd_472_);
lean_closure_set(v___f_475_, 5, v_S_465_);
v___x_476_ = lean_alloc_ctor(9, 3, 0);
lean_ctor_set(v___x_476_, 0, v_hd_472_);
lean_ctor_set(v___x_476_, 1, v_t_470_);
lean_ctor_set(v___x_476_, 2, v_p_473_);
v___x_477_ = l_List_finRange(v_t_470_);
lean_inc(v_a_474_);
v___x_478_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0(v_H_464_, v_S_465_, v_d_466_, v_T_467_, v___x_476_, v_a_474_);
lean_dec_ref_known(v___x_476_, 3);
lean_dec(v_S_465_);
v___x_479_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1___redArg(v___x_477_, v___f_475_, v_a_474_);
v___f_480_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_480_, 0, v_00_u03b7_468_);
lean_closure_set(v___f_480_, 1, v___x_479_);
v___f_481_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_481_, 0, v___f_480_);
v___f_482_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_482_, 0, v___x_478_);
lean_closure_set(v___f_482_, 1, v___f_481_);
return v___f_482_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_gAF___boxed(lean_object* v_H_483_, lean_object* v_S_484_, lean_object* v_d_485_, lean_object* v_T_486_, lean_object* v_00_u03b7_487_, lean_object* v_m_488_, lean_object* v_t_489_, lean_object* v_h_490_, lean_object* v_hd_491_, lean_object* v_p_492_, lean_object* v_a_493_){
_start:
{
lean_object* v_res_494_; 
v_res_494_ = lp_TensorEngine_TensorEngine_Programs_Heads_gAF(v_H_483_, v_S_484_, v_d_485_, v_T_486_, v_00_u03b7_487_, v_m_488_, v_t_489_, v_h_490_, v_hd_491_, v_p_492_, v_a_493_);
lean_dec(v_T_486_);
lean_dec(v_d_485_);
lean_dec(v_H_483_);
return v_res_494_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_gHF___lam__0(lean_object* v_k_495_, lean_object* v_hd_496_, lean_object* v_t_497_, lean_object* v_r_498_, lean_object* v_p_499_, lean_object* v_h_500_, lean_object* v_m_501_, lean_object* v_p_x27_502_, lean_object* v___y_503_){
_start:
{
lean_object* v___x_504_; lean_object* v___x_505_; lean_object* v_Hf_506_; lean_object* v___x_507_; lean_object* v___x_508_; lean_object* v___f_509_; 
lean_inc(v_p_x27_502_);
lean_inc(v_r_498_);
v___x_504_ = lean_alloc_ctor(12, 6, 0);
lean_ctor_set(v___x_504_, 0, v_k_495_);
lean_ctor_set(v___x_504_, 1, v_hd_496_);
lean_ctor_set(v___x_504_, 2, v_t_497_);
lean_ctor_set(v___x_504_, 3, v_r_498_);
lean_ctor_set(v___x_504_, 4, v_p_x27_502_);
lean_ctor_set(v___x_504_, 5, v_p_499_);
v___x_505_ = lean_apply_1(v_h_500_, v_r_498_);
v_Hf_506_ = lean_ctor_get(v___x_505_, 0);
lean_inc(v_Hf_506_);
lean_dec_ref(v___x_505_);
v___x_507_ = lean_apply_1(v_m_501_, v___x_504_);
v___x_508_ = lean_apply_2(v_Hf_506_, v_p_x27_502_, v___y_503_);
v___f_509_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_509_, 0, v___x_507_);
lean_closure_set(v___f_509_, 1, v___x_508_);
return v___f_509_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_gHF___lam__1(lean_object* v_k_510_, lean_object* v_hd_511_, lean_object* v_t_512_, lean_object* v_p_513_, lean_object* v_h_514_, lean_object* v_m_515_, lean_object* v_S_516_, lean_object* v_r_517_, lean_object* v___y_518_){
_start:
{
lean_object* v___f_519_; lean_object* v___x_520_; lean_object* v___x_521_; 
v___f_519_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_gHF___lam__0), 9, 7);
lean_closure_set(v___f_519_, 0, v_k_510_);
lean_closure_set(v___f_519_, 1, v_hd_511_);
lean_closure_set(v___f_519_, 2, v_t_512_);
lean_closure_set(v___f_519_, 3, v_r_517_);
lean_closure_set(v___f_519_, 4, v_p_513_);
lean_closure_set(v___f_519_, 5, v_h_514_);
lean_closure_set(v___f_519_, 6, v_m_515_);
v___x_520_ = l_List_finRange(v_S_516_);
v___x_521_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1___redArg(v___x_520_, v___f_519_, v___y_518_);
return v___x_521_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_gHF___lam__2(lean_object* v_hd_522_, lean_object* v_t_523_, lean_object* v_p_524_, lean_object* v_h_525_, lean_object* v_m_526_, lean_object* v_S_527_, lean_object* v_H_528_, lean_object* v_d_529_, lean_object* v_T_530_, lean_object* v_00_u03b7_531_, lean_object* v_k_532_, lean_object* v___y_533_){
_start:
{
lean_object* v___f_534_; lean_object* v___x_535_; lean_object* v___x_536_; lean_object* v___x_537_; lean_object* v___x_538_; lean_object* v___f_539_; lean_object* v___f_540_; lean_object* v___f_541_; 
lean_inc(v_S_527_);
lean_inc(v_p_524_);
lean_inc_n(v_t_523_, 2);
lean_inc(v_hd_522_);
lean_inc(v_k_532_);
v___f_534_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_gHF___lam__1), 9, 7);
lean_closure_set(v___f_534_, 0, v_k_532_);
lean_closure_set(v___f_534_, 1, v_hd_522_);
lean_closure_set(v___f_534_, 2, v_t_523_);
lean_closure_set(v___f_534_, 3, v_p_524_);
lean_closure_set(v___f_534_, 4, v_h_525_);
lean_closure_set(v___f_534_, 5, v_m_526_);
lean_closure_set(v___f_534_, 6, v_S_527_);
v___x_535_ = lean_alloc_ctor(11, 4, 0);
lean_ctor_set(v___x_535_, 0, v_k_532_);
lean_ctor_set(v___x_535_, 1, v_hd_522_);
lean_ctor_set(v___x_535_, 2, v_t_523_);
lean_ctor_set(v___x_535_, 3, v_p_524_);
v___x_536_ = l_List_finRange(v_t_523_);
lean_inc(v___y_533_);
v___x_537_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___at___00TensorEngine_Programs_Heads_h0_spec__0(v_H_528_, v_S_527_, v_d_529_, v_T_530_, v___x_535_, v___y_533_);
lean_dec_ref_known(v___x_535_, 4);
lean_dec(v_S_527_);
v___x_538_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1___redArg(v___x_536_, v___f_534_, v___y_533_);
v___f_539_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_539_, 0, v_00_u03b7_531_);
lean_closure_set(v___f_539_, 1, v___x_538_);
v___f_540_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_540_, 0, v___f_539_);
v___f_541_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_541_, 0, v___x_537_);
lean_closure_set(v___f_541_, 1, v___f_540_);
return v___f_541_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_gHF___lam__2___boxed(lean_object* v_hd_542_, lean_object* v_t_543_, lean_object* v_p_544_, lean_object* v_h_545_, lean_object* v_m_546_, lean_object* v_S_547_, lean_object* v_H_548_, lean_object* v_d_549_, lean_object* v_T_550_, lean_object* v_00_u03b7_551_, lean_object* v_k_552_, lean_object* v___y_553_){
_start:
{
lean_object* v_res_554_; 
v_res_554_ = lp_TensorEngine_TensorEngine_Programs_Heads_gHF___lam__2(v_hd_542_, v_t_543_, v_p_544_, v_h_545_, v_m_546_, v_S_547_, v_H_548_, v_d_549_, v_T_550_, v_00_u03b7_551_, v_k_552_, v___y_553_);
lean_dec(v_T_550_);
lean_dec(v_d_549_);
lean_dec(v_H_548_);
return v_res_554_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_Heads_gHF___lam__3___closed__0(void){
_start:
{
lean_object* v___x_555_; lean_object* v___x_556_; 
v___x_555_ = lean_unsigned_to_nat(3u);
v___x_556_ = l_List_finRange(v___x_555_);
return v___x_556_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_gHF___lam__3(lean_object* v_t_557_, lean_object* v_p_558_, lean_object* v_h_559_, lean_object* v_m_560_, lean_object* v_S_561_, lean_object* v_H_562_, lean_object* v_d_563_, lean_object* v_T_564_, lean_object* v_00_u03b7_565_, lean_object* v_hd_566_, lean_object* v___y_567_){
_start:
{
lean_object* v___f_568_; lean_object* v___x_569_; lean_object* v___x_570_; 
v___f_568_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_gHF___lam__2___boxed), 12, 10);
lean_closure_set(v___f_568_, 0, v_hd_566_);
lean_closure_set(v___f_568_, 1, v_t_557_);
lean_closure_set(v___f_568_, 2, v_p_558_);
lean_closure_set(v___f_568_, 3, v_h_559_);
lean_closure_set(v___f_568_, 4, v_m_560_);
lean_closure_set(v___f_568_, 5, v_S_561_);
lean_closure_set(v___f_568_, 6, v_H_562_);
lean_closure_set(v___f_568_, 7, v_d_563_);
lean_closure_set(v___f_568_, 8, v_T_564_);
lean_closure_set(v___f_568_, 9, v_00_u03b7_565_);
v___x_569_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_Heads_gHF___lam__3___closed__0, &lp_TensorEngine_TensorEngine_Programs_Heads_gHF___lam__3___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_Heads_gHF___lam__3___closed__0);
v___x_570_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1___redArg(v___x_569_, v___f_568_, v___y_567_);
return v___x_570_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_gHF(lean_object* v_H_571_, lean_object* v_S_572_, lean_object* v_d_573_, lean_object* v_T_574_, lean_object* v_00_u03b7_575_, lean_object* v_m_576_, lean_object* v_t_577_, lean_object* v_h_578_, lean_object* v_p_579_, lean_object* v_a_580_){
_start:
{
lean_object* v___f_581_; lean_object* v___x_582_; lean_object* v___x_583_; 
lean_inc(v_H_571_);
v___f_581_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_gHF___lam__3), 11, 9);
lean_closure_set(v___f_581_, 0, v_t_577_);
lean_closure_set(v___f_581_, 1, v_p_579_);
lean_closure_set(v___f_581_, 2, v_h_578_);
lean_closure_set(v___f_581_, 3, v_m_576_);
lean_closure_set(v___f_581_, 4, v_S_572_);
lean_closure_set(v___f_581_, 5, v_H_571_);
lean_closure_set(v___f_581_, 6, v_d_573_);
lean_closure_set(v___f_581_, 7, v_T_574_);
lean_closure_set(v___f_581_, 8, v_00_u03b7_575_);
v___x_582_ = l_List_finRange(v_H_571_);
v___x_583_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_h0_spec__1___redArg(v___x_582_, v___f_581_, v_a_580_);
return v___x_583_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wi(lean_object* v_H_584_, lean_object* v_k_585_, lean_object* v_hd_586_){
_start:
{
lean_object* v___x_587_; lean_object* v_toFun_588_; lean_object* v___x_590_; uint8_t v_isShared_591_; uint8_t v_isSharedCheck_596_; 
v___x_587_ = lp_mathlib_finProdFinEquiv___redArg(v_H_584_);
v_toFun_588_ = lean_ctor_get(v___x_587_, 0);
v_isSharedCheck_596_ = !lean_is_exclusive(v___x_587_);
if (v_isSharedCheck_596_ == 0)
{
lean_object* v_unused_597_; 
v_unused_597_ = lean_ctor_get(v___x_587_, 1);
lean_dec(v_unused_597_);
v___x_590_ = v___x_587_;
v_isShared_591_ = v_isSharedCheck_596_;
goto v_resetjp_589_;
}
else
{
lean_inc(v_toFun_588_);
lean_dec(v___x_587_);
v___x_590_ = lean_box(0);
v_isShared_591_ = v_isSharedCheck_596_;
goto v_resetjp_589_;
}
v_resetjp_589_:
{
lean_object* v___x_593_; 
if (v_isShared_591_ == 0)
{
lean_ctor_set(v___x_590_, 1, v_hd_586_);
lean_ctor_set(v___x_590_, 0, v_k_585_);
v___x_593_ = v___x_590_;
goto v_reusejp_592_;
}
else
{
lean_object* v_reuseFailAlloc_595_; 
v_reuseFailAlloc_595_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_595_, 0, v_k_585_);
lean_ctor_set(v_reuseFailAlloc_595_, 1, v_hd_586_);
v___x_593_ = v_reuseFailAlloc_595_;
goto v_reusejp_592_;
}
v_reusejp_592_:
{
lean_object* v___x_594_; 
v___x_594_ = lean_apply_1(v_toFun_588_, v___x_593_);
return v___x_594_;
}
}
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_Heads_attnUse___redArg___closed__0(void){
_start:
{
lean_object* v___x_598_; lean_object* v___x_599_; lean_object* v___x_600_; 
v___x_598_ = lean_unsigned_to_nat(4u);
v___x_599_ = lean_unsigned_to_nat(3u);
v___x_600_ = lean_nat_mod(v___x_599_, v___x_598_);
return v___x_600_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_attnUse___redArg(lean_object* v_H_601_, lean_object* v_x_602_){
_start:
{
switch(lean_obj_tag(v_x_602_))
{
case 2:
{
lean_object* v_k_603_; lean_object* v_h_604_; lean_object* v___x_605_; uint8_t v___x_606_; lean_object* v___x_607_; lean_object* v___x_608_; lean_object* v___x_609_; 
v_k_603_ = lean_ctor_get(v_x_602_, 0);
lean_inc(v_k_603_);
v_h_604_ = lean_ctor_get(v_x_602_, 1);
lean_inc(v_h_604_);
lean_dec_ref_known(v_x_602_, 4);
v___x_605_ = lp_TensorEngine_TensorEngine_Programs_Heads_wi(v_H_601_, v_k_603_, v_h_604_);
v___x_606_ = 0;
v___x_607_ = lean_box(v___x_606_);
v___x_608_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_608_, 0, v___x_605_);
lean_ctor_set(v___x_608_, 1, v___x_607_);
v___x_609_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_609_, 0, v___x_608_);
return v___x_609_;
}
case 6:
{
lean_object* v_h_610_; lean_object* v___x_611_; lean_object* v___x_612_; uint8_t v___x_613_; lean_object* v___x_614_; lean_object* v___x_615_; lean_object* v___x_616_; 
v_h_610_ = lean_ctor_get(v_x_602_, 0);
lean_inc(v_h_610_);
lean_dec_ref_known(v_x_602_, 3);
v___x_611_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_Heads_attnUse___redArg___closed__0, &lp_TensorEngine_TensorEngine_Programs_Heads_attnUse___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_Heads_attnUse___redArg___closed__0);
v___x_612_ = lp_TensorEngine_TensorEngine_Programs_Heads_wi(v_H_601_, v___x_611_, v_h_610_);
v___x_613_ = 0;
v___x_614_ = lean_box(v___x_613_);
v___x_615_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_615_, 0, v___x_612_);
lean_ctor_set(v___x_615_, 1, v___x_614_);
v___x_616_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_616_, 0, v___x_615_);
return v___x_616_;
}
case 9:
{
lean_object* v_h_617_; lean_object* v___x_618_; lean_object* v___x_619_; uint8_t v___x_620_; lean_object* v___x_621_; lean_object* v___x_622_; lean_object* v___x_623_; 
v_h_617_ = lean_ctor_get(v_x_602_, 0);
lean_inc(v_h_617_);
lean_dec_ref_known(v_x_602_, 3);
v___x_618_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_Heads_attnUse___redArg___closed__0, &lp_TensorEngine_TensorEngine_Programs_Heads_attnUse___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_Heads_attnUse___redArg___closed__0);
v___x_619_ = lp_TensorEngine_TensorEngine_Programs_Heads_wi(v_H_601_, v___x_618_, v_h_617_);
v___x_620_ = 1;
v___x_621_ = lean_box(v___x_620_);
v___x_622_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_622_, 0, v___x_619_);
lean_ctor_set(v___x_622_, 1, v___x_621_);
v___x_623_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_623_, 0, v___x_622_);
return v___x_623_;
}
case 11:
{
lean_object* v_k_624_; lean_object* v_h_625_; lean_object* v___x_626_; uint8_t v___x_627_; lean_object* v___x_628_; lean_object* v___x_629_; lean_object* v___x_630_; 
v_k_624_ = lean_ctor_get(v_x_602_, 0);
lean_inc(v_k_624_);
v_h_625_ = lean_ctor_get(v_x_602_, 1);
lean_inc(v_h_625_);
lean_dec_ref_known(v_x_602_, 4);
v___x_626_ = lp_TensorEngine_TensorEngine_Programs_Heads_wi(v_H_601_, v_k_624_, v_h_625_);
v___x_627_ = 1;
v___x_628_ = lean_box(v___x_627_);
v___x_629_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_629_, 0, v___x_626_);
lean_ctor_set(v___x_629_, 1, v___x_628_);
v___x_630_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_630_, 0, v___x_629_);
return v___x_630_;
}
default: 
{
lean_object* v___x_631_; 
lean_dec(v_x_602_);
lean_dec(v_H_601_);
v___x_631_ = lean_box(0);
return v___x_631_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_attnUse(lean_object* v_H_632_, lean_object* v_S_633_, lean_object* v_d_634_, lean_object* v_T_635_, lean_object* v_x_636_){
_start:
{
lean_object* v___x_637_; 
v___x_637_ = lp_TensorEngine_TensorEngine_Programs_Heads_attnUse___redArg(v_H_632_, v_x_636_);
return v___x_637_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_attnUse___boxed(lean_object* v_H_638_, lean_object* v_S_639_, lean_object* v_d_640_, lean_object* v_T_641_, lean_object* v_x_642_){
_start:
{
lean_object* v_res_643_; 
v_res_643_ = lp_TensorEngine_TensorEngine_Programs_Heads_attnUse(v_H_638_, v_S_639_, v_d_640_, v_T_641_, v_x_642_);
lean_dec(v_T_641_);
lean_dec(v_d_640_);
lean_dec(v_S_639_);
return v_res_643_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_attnCst___redArg(lean_object* v_H_644_, lean_object* v_a_645_){
_start:
{
lean_object* v___x_646_; uint8_t v___x_647_; 
v___x_646_ = lp_TensorEngine_TensorEngine_Programs_Heads_attnUse___redArg(v_H_644_, v_a_645_);
v___x_647_ = l_Option_decidableEqNone___redArg(v___x_646_);
lean_dec(v___x_646_);
if (v___x_647_ == 0)
{
lean_object* v___x_648_; 
v___x_648_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_648_;
}
else
{
lean_object* v___x_649_; 
v___x_649_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_649_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_attnCst(lean_object* v_H_650_, lean_object* v_S_651_, lean_object* v_d_652_, lean_object* v_T_653_, lean_object* v_a_654_, lean_object* v_x_655_){
_start:
{
lean_object* v___x_656_; 
v___x_656_ = lp_TensorEngine_TensorEngine_Programs_Heads_attnCst___redArg(v_H_650_, v_a_654_);
return v___x_656_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_attnCst___boxed(lean_object* v_H_657_, lean_object* v_S_658_, lean_object* v_d_659_, lean_object* v_T_660_, lean_object* v_a_661_, lean_object* v_x_662_){
_start:
{
lean_object* v_res_663_; 
v_res_663_ = lp_TensorEngine_TensorEngine_Programs_Heads_attnCst(v_H_657_, v_S_658_, v_d_659_, v_T_660_, v_a_661_, v_x_662_);
lean_dec(v_x_662_);
lean_dec(v_T_660_);
lean_dec(v_d_659_);
lean_dec(v_S_658_);
return v_res_663_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionHeads_Tags(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Forms(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionHeads_Forms(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionHeads_Tags(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Forms(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
