// Lean compiler output
// Module: TensorEngine.Proofs.NormAdam.Defs
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.NormAdam.Cfg public import TensorEngine.Proofs.NormLimit.NetDefs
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_mathlib_Matrix_vecEmpty___boxed(lean_object*, lean_object*);
lean_object* lp_mathlib_Matrix_vecCons___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Fin_cases___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_NormNet_netAN(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_NormAdam_x0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_mathlib_Matrix_vecEmpty___boxed, .m_arity = 2, .m_num_fixed = 1, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_x0___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_NormAdam_x0___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_NormAdam_x0___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_x0___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_x0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_x0___boxed(lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_NormAdam_actN___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_NormAdam_x0___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_actN___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_NormAdam_actN___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_actN(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_actN___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__2(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__2___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__1___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__0___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__2___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___boxed(lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_NormAdam_x0___closed__1(void){
_start:
{
lean_object* v___x_2_; lean_object* v___x_3_; lean_object* v___x_4_; lean_object* v___x_5_; 
v___x_2_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_NormAdam_x0___closed__0));
v___x_3_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___x_4_ = lean_unsigned_to_nat(0u);
v___x_5_ = lean_alloc_closure((void*)(lp_mathlib_Matrix_vecCons___boxed), 5, 4);
lean_closure_set(v___x_5_, 0, lean_box(0));
lean_closure_set(v___x_5_, 1, v___x_4_);
lean_closure_set(v___x_5_, 2, v___x_3_);
lean_closure_set(v___x_5_, 3, v___x_2_);
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_x0(lean_object* v_a_6_){
_start:
{
lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; 
v___x_7_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___x_8_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_NormAdam_x0___closed__1, &lp_TensorEngine_TensorEngine_Programs_NormAdam_x0___closed__1_once, _init_lp_TensorEngine_TensorEngine_Programs_NormAdam_x0___closed__1);
v___x_9_ = l_Fin_cases___redArg(v___x_7_, v___x_8_, v_a_6_);
return v___x_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_x0___boxed(lean_object* v_a_10_){
_start:
{
lean_object* v_res_11_; 
v_res_11_ = lp_TensorEngine_TensorEngine_Programs_NormAdam_x0(v_a_10_);
lean_dec(v_a_10_);
return v_res_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_actN(lean_object* v_c_13_, lean_object* v_n_14_, lean_object* v_S_15_, lean_object* v_a_16_){
_start:
{
lean_object* v_toNet_17_; lean_object* v_act_18_; lean_object* v_U_19_; lean_object* v___x_20_; lean_object* v___x_21_; 
v_toNet_17_ = lean_ctor_get(v_S_15_, 0);
lean_inc_ref(v_toNet_17_);
lean_dec_ref(v_S_15_);
v_act_18_ = lean_ctor_get(v_c_13_, 0);
lean_inc(v_act_18_);
lean_dec_ref(v_c_13_);
v_U_19_ = lean_ctor_get(v_toNet_17_, 0);
lean_inc(v_U_19_);
lean_dec_ref(v_toNet_17_);
v___x_20_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_NormAdam_actN___closed__0));
v___x_21_ = lp_TensorEngine_TensorEngine_Programs_NormNet_netAN(v_act_18_, v_n_14_, v_U_19_, v___x_20_, v_a_16_);
return v___x_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_actN___boxed(lean_object* v_c_22_, lean_object* v_n_23_, lean_object* v_S_24_, lean_object* v_a_25_){
_start:
{
lean_object* v_res_26_; 
v_res_26_ = lp_TensorEngine_TensorEngine_Programs_NormAdam_actN(v_c_22_, v_n_23_, v_S_24_, v_a_25_);
lean_dec(v_n_23_);
return v_res_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__0(lean_object* v_x_27_, lean_object* v___y_28_){
_start:
{
lean_object* v___x_29_; 
v___x_29_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__0___boxed(lean_object* v_x_30_, lean_object* v___y_31_){
_start:
{
lean_object* v_res_32_; 
v_res_32_ = lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__0(v_x_30_, v___y_31_);
lean_dec(v___y_31_);
lean_dec(v_x_30_);
return v_res_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__2(lean_object* v_x_33_){
_start:
{
lean_object* v___x_34_; 
v___x_34_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__2___boxed(lean_object* v_x_35_){
_start:
{
lean_object* v_res_36_; 
v_res_36_ = lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__2(v_x_35_);
lean_dec(v_x_35_);
return v_res_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__1(lean_object* v_c_37_, lean_object* v_x_38_){
_start:
{
lean_object* v_00_u03b3_39_; 
v_00_u03b3_39_ = lean_ctor_get(v_c_37_, 8);
lean_inc(v_00_u03b3_39_);
return v_00_u03b3_39_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__1___boxed(lean_object* v_c_40_, lean_object* v_x_41_){
_start:
{
lean_object* v_res_42_; 
v_res_42_ = lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__1(v_c_40_, v_x_41_);
lean_dec(v_x_41_);
lean_dec_ref(v_c_40_);
return v_res_42_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg(lean_object* v_c_45_, lean_object* v_00_u03b8_46_){
_start:
{
lean_object* v_snd_47_; lean_object* v_fst_48_; lean_object* v_fst_49_; lean_object* v_snd_50_; lean_object* v___f_51_; lean_object* v___f_52_; lean_object* v___f_53_; lean_object* v___x_54_; lean_object* v___x_55_; 
v_snd_47_ = lean_ctor_get(v_00_u03b8_46_, 1);
v_fst_48_ = lean_ctor_get(v_00_u03b8_46_, 0);
v_fst_49_ = lean_ctor_get(v_snd_47_, 0);
v_snd_50_ = lean_ctor_get(v_snd_47_, 1);
v___f_51_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___closed__0));
v___f_52_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___closed__1));
v___f_53_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__1___boxed), 2, 1);
lean_closure_set(v___f_53_, 0, v_c_45_);
lean_inc(v_snd_50_);
lean_inc(v_fst_49_);
lean_inc(v_fst_48_);
v___x_54_ = lean_alloc_ctor(0, 9, 0);
lean_ctor_set(v___x_54_, 0, v_fst_48_);
lean_ctor_set(v___x_54_, 1, v_fst_49_);
lean_ctor_set(v___x_54_, 2, v_snd_50_);
lean_ctor_set(v___x_54_, 3, v___f_51_);
lean_ctor_set(v___x_54_, 4, v___f_51_);
lean_ctor_set(v___x_54_, 5, v___f_51_);
lean_ctor_set(v___x_54_, 6, v___f_51_);
lean_ctor_set(v___x_54_, 7, v___f_52_);
lean_ctor_set(v___x_54_, 8, v___f_52_);
v___x_55_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v___x_55_, 0, v___x_54_);
lean_ctor_set(v___x_55_, 1, v___f_53_);
lean_ctor_set(v___x_55_, 2, v___f_52_);
lean_ctor_set(v___x_55_, 3, v___f_52_);
return v___x_55_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___boxed(lean_object* v_c_56_, lean_object* v_00_u03b8_57_){
_start:
{
lean_object* v_res_58_; 
v_res_58_ = lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg(v_c_56_, v_00_u03b8_57_);
lean_dec_ref(v_00_u03b8_57_);
return v_res_58_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState(lean_object* v_c_59_, lean_object* v_n_60_, lean_object* v_00_u03b8_61_){
_start:
{
lean_object* v___x_62_; 
v___x_62_ = lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg(v_c_59_, v_00_u03b8_61_);
return v___x_62_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___boxed(lean_object* v_c_63_, lean_object* v_n_64_, lean_object* v_00_u03b8_65_){
_start:
{
lean_object* v_res_66_; 
v_res_66_ = lp_TensorEngine_TensorEngine_Programs_NormAdam_netState(v_c_63_, v_n_64_, v_00_u03b8_65_);
lean_dec_ref(v_00_u03b8_65_);
lean_dec(v_n_64_);
return v_res_66_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NormAdam_Cfg(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NormLimit_NetDefs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_NormAdam_Defs(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_NormAdam_Cfg(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_NormLimit_NetDefs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
