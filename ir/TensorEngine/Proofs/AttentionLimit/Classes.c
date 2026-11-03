// Lean compiler output
// Module: TensorEngine.Proofs.AttentionLimit.Classes
// Imports: public import Init public meta import Init public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.AttentionLimit.LinProg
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
lean_object* l_Nat_decEq___boxed(lean_object*, lean_object*);
lean_object* l_Nat_decLt___boxed(lean_object*, lean_object*);
lean_object* lp_mathlib_Equiv_refl(lean_object*);
uint8_t lp_mathlib_Prod_Lex_decidable___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Multiset_filter___redArg(lean_object*, lean_object*);
lean_object* l_List_lengthTR___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___lam__0(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___lam__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_Nat_decLt___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___lam__1___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___lam__1___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___lam__1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___lam__1___closed__1;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_Nat_decEq___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___lam__0, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___lam__0(lean_object* v_self_1_, lean_object* v___y_2_){
_start:
{
lean_object* v_toFun_3_; lean_object* v___x_4_; 
v_toFun_3_ = lean_ctor_get(v_self_1_, 0);
lean_inc(v_toFun_3_);
lean_dec_ref(v_self_1_);
v___x_4_ = lean_apply_1(v_toFun_3_, v___y_2_);
return v___x_4_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___lam__1___closed__1(void){
_start:
{
lean_object* v___x_6_; 
v___x_6_ = lp_mathlib_Equiv_refl(lean_box(0));
return v___x_6_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___lam__1(lean_object* v_rk_7_, lean_object* v_enc_8_, lean_object* v___f_9_, lean_object* v_a_10_, lean_object* v___f_11_, lean_object* v_a_12_){
_start:
{
lean_object* v___x_13_; lean_object* v___x_14_; lean_object* v___x_15_; lean_object* v___x_16_; lean_object* v___x_17_; lean_object* v___x_18_; lean_object* v___x_19_; lean_object* v___x_20_; lean_object* v___x_21_; lean_object* v___x_22_; uint8_t v___x_23_; 
v___x_13_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___lam__1___closed__0));
v___x_14_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___lam__1___closed__1, &lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___lam__1___closed__1_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___lam__1___closed__1);
lean_inc_ref(v_rk_7_);
lean_inc(v_a_12_);
v___x_15_ = lean_apply_1(v_rk_7_, v_a_12_);
lean_inc_ref(v_enc_8_);
v___x_16_ = lean_apply_1(v_enc_8_, v_a_12_);
v___x_17_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_17_, 0, v___x_15_);
lean_ctor_set(v___x_17_, 1, v___x_16_);
lean_inc_ref(v___f_9_);
v___x_18_ = lean_apply_2(v___f_9_, v___x_14_, v___x_17_);
lean_inc(v_a_10_);
v___x_19_ = lean_apply_1(v_rk_7_, v_a_10_);
v___x_20_ = lean_apply_1(v_enc_8_, v_a_10_);
v___x_21_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_21_, 0, v___x_19_);
lean_ctor_set(v___x_21_, 1, v___x_20_);
v___x_22_ = lean_apply_2(v___f_9_, v___x_14_, v___x_21_);
v___x_23_ = lp_mathlib_Prod_Lex_decidable___redArg(v___f_11_, v___x_13_, v___x_13_, v___x_18_, v___x_22_);
return v___x_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___lam__1___boxed(lean_object* v_rk_24_, lean_object* v_enc_25_, lean_object* v___f_26_, lean_object* v_a_27_, lean_object* v___f_28_, lean_object* v_a_29_){
_start:
{
uint8_t v_res_30_; lean_object* v_r_31_; 
v_res_30_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___lam__1(v_rk_24_, v_enc_25_, v___f_26_, v_a_27_, v___f_28_, v_a_29_);
v_r_31_ = lean_box(v_res_30_);
return v_r_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg(lean_object* v_inst_34_, lean_object* v_rk_35_, lean_object* v_enc_36_, lean_object* v_a_37_){
_start:
{
lean_object* v___f_38_; lean_object* v___f_39_; lean_object* v___f_40_; lean_object* v___x_41_; lean_object* v___x_42_; 
v___f_38_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___closed__0));
v___f_39_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___closed__1));
v___f_40_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg___lam__1___boxed), 6, 5);
lean_closure_set(v___f_40_, 0, v_rk_35_);
lean_closure_set(v___f_40_, 1, v_enc_36_);
lean_closure_set(v___f_40_, 2, v___f_39_);
lean_closure_set(v___f_40_, 3, v_a_37_);
lean_closure_set(v___f_40_, 4, v___f_38_);
v___x_41_ = lp_mathlib_Multiset_filter___redArg(v___f_40_, v_inst_34_);
v___x_42_ = l_List_lengthTR___redArg(v___x_41_);
lean_dec(v___x_41_);
return v___x_42_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx(lean_object* v_Tag_43_, lean_object* v_inst_44_, lean_object* v_rk_45_, lean_object* v_enc_46_, lean_object* v_a_47_){
_start:
{
lean_object* v___x_48_; 
v___x_48_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx___redArg(v_inst_44_, v_rk_45_, v_enc_46_, v_a_47_);
return v___x_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey___redArg(lean_object* v_inst_49_, lean_object* v_rk_50_, lean_object* v_enc_51_){
_start:
{
lean_object* v___x_52_; lean_object* v___x_53_; 
lean_inc_ref(v_rk_50_);
v___x_52_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_keyIdx), 5, 4);
lean_closure_set(v___x_52_, 0, lean_box(0));
lean_closure_set(v___x_52_, 1, v_inst_49_);
lean_closure_set(v___x_52_, 2, v_rk_50_);
lean_closure_set(v___x_52_, 3, v_enc_51_);
v___x_53_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_53_, 0, v___x_52_);
lean_ctor_set(v___x_53_, 1, v_rk_50_);
return v___x_53_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey(lean_object* v_Tag_54_, lean_object* v_inst_55_, lean_object* v_rk_56_, lean_object* v_enc_57_, lean_object* v_henc_58_){
_start:
{
lean_object* v___x_59_; 
v___x_59_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Numbering_ofKey___redArg(v_inst_55_, v_rk_56_, v_enc_57_);
return v___x_59_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_LinProg(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Classes(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_LinProg(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
