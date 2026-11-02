// Lean compiler output
// Module: TensorEngine.Proofs.NormAdam.Defs
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.NormLimit.NetDefs public import TensorEngine.Proofs.Programs.Adam.Defs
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_Cfg_adam(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_Cfg_adam___boxed(lean_object*);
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_Cfg_adam(lean_object* v_c_1_){
_start:
{
lean_object* v_act_2_; lean_object* v_dact_3_; lean_object* v_dl_4_; lean_object* v_00_u03b7_5_; lean_object* v_00_u03b2_u2081_6_; lean_object* v_00_u03b2_u2082_7_; lean_object* v_00_u03b5Adam_8_; lean_object* v___x_9_; 
v_act_2_ = lean_ctor_get(v_c_1_, 0);
v_dact_3_ = lean_ctor_get(v_c_1_, 1);
v_dl_4_ = lean_ctor_get(v_c_1_, 2);
v_00_u03b7_5_ = lean_ctor_get(v_c_1_, 3);
v_00_u03b2_u2081_6_ = lean_ctor_get(v_c_1_, 4);
v_00_u03b2_u2082_7_ = lean_ctor_get(v_c_1_, 5);
v_00_u03b5Adam_8_ = lean_ctor_get(v_c_1_, 6);
lean_inc(v_00_u03b5Adam_8_);
lean_inc(v_00_u03b2_u2082_7_);
lean_inc(v_00_u03b2_u2081_6_);
lean_inc(v_00_u03b7_5_);
lean_inc(v_dl_4_);
lean_inc(v_dact_3_);
lean_inc(v_act_2_);
v___x_9_ = lean_alloc_ctor(0, 7, 0);
lean_ctor_set(v___x_9_, 0, v_act_2_);
lean_ctor_set(v___x_9_, 1, v_dact_3_);
lean_ctor_set(v___x_9_, 2, v_dl_4_);
lean_ctor_set(v___x_9_, 3, v_00_u03b7_5_);
lean_ctor_set(v___x_9_, 4, v_00_u03b2_u2081_6_);
lean_ctor_set(v___x_9_, 5, v_00_u03b2_u2082_7_);
lean_ctor_set(v___x_9_, 6, v_00_u03b5Adam_8_);
return v___x_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_Cfg_adam___boxed(lean_object* v_c_10_){
_start:
{
lean_object* v_res_11_; 
v_res_11_ = lp_TensorEngine_TensorEngine_Programs_NormAdam_Cfg_adam(v_c_10_);
lean_dec_ref(v_c_10_);
return v_res_11_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_NormAdam_x0___closed__1(void){
_start:
{
lean_object* v___x_13_; lean_object* v___x_14_; lean_object* v___x_15_; lean_object* v___x_16_; 
v___x_13_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_NormAdam_x0___closed__0));
v___x_14_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___x_15_ = lean_unsigned_to_nat(0u);
v___x_16_ = lean_alloc_closure((void*)(lp_mathlib_Matrix_vecCons___boxed), 5, 4);
lean_closure_set(v___x_16_, 0, lean_box(0));
lean_closure_set(v___x_16_, 1, v___x_15_);
lean_closure_set(v___x_16_, 2, v___x_14_);
lean_closure_set(v___x_16_, 3, v___x_13_);
return v___x_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_x0(lean_object* v_a_17_){
_start:
{
lean_object* v___x_18_; lean_object* v___x_19_; lean_object* v___x_20_; 
v___x_18_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___x_19_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_NormAdam_x0___closed__1, &lp_TensorEngine_TensorEngine_Programs_NormAdam_x0___closed__1_once, _init_lp_TensorEngine_TensorEngine_Programs_NormAdam_x0___closed__1);
v___x_20_ = l_Fin_cases___redArg(v___x_18_, v___x_19_, v_a_17_);
return v___x_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_x0___boxed(lean_object* v_a_21_){
_start:
{
lean_object* v_res_22_; 
v_res_22_ = lp_TensorEngine_TensorEngine_Programs_NormAdam_x0(v_a_21_);
lean_dec(v_a_21_);
return v_res_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_actN(lean_object* v_c_24_, lean_object* v_n_25_, lean_object* v_S_26_, lean_object* v_a_27_){
_start:
{
lean_object* v_toNet_28_; lean_object* v_act_29_; lean_object* v_U_30_; lean_object* v___x_31_; lean_object* v___x_32_; 
v_toNet_28_ = lean_ctor_get(v_S_26_, 0);
lean_inc_ref(v_toNet_28_);
lean_dec_ref(v_S_26_);
v_act_29_ = lean_ctor_get(v_c_24_, 0);
lean_inc(v_act_29_);
lean_dec_ref(v_c_24_);
v_U_30_ = lean_ctor_get(v_toNet_28_, 0);
lean_inc(v_U_30_);
lean_dec_ref(v_toNet_28_);
v___x_31_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_NormAdam_actN___closed__0));
v___x_32_ = lp_TensorEngine_TensorEngine_Programs_NormNet_netAN(v_act_29_, v_n_25_, v_U_30_, v___x_31_, v_a_27_);
return v___x_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_actN___boxed(lean_object* v_c_33_, lean_object* v_n_34_, lean_object* v_S_35_, lean_object* v_a_36_){
_start:
{
lean_object* v_res_37_; 
v_res_37_ = lp_TensorEngine_TensorEngine_Programs_NormAdam_actN(v_c_33_, v_n_34_, v_S_35_, v_a_36_);
lean_dec(v_n_34_);
return v_res_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__0(lean_object* v_x_38_, lean_object* v___y_39_){
_start:
{
lean_object* v___x_40_; 
v___x_40_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_40_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__0___boxed(lean_object* v_x_41_, lean_object* v___y_42_){
_start:
{
lean_object* v_res_43_; 
v_res_43_ = lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__0(v_x_41_, v___y_42_);
lean_dec(v___y_42_);
lean_dec(v_x_41_);
return v_res_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__2(lean_object* v_x_44_){
_start:
{
lean_object* v___x_45_; 
v___x_45_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_45_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__2___boxed(lean_object* v_x_46_){
_start:
{
lean_object* v_res_47_; 
v_res_47_ = lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__2(v_x_46_);
lean_dec(v_x_46_);
return v_res_47_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__1(lean_object* v_c_48_, lean_object* v_x_49_){
_start:
{
lean_object* v_00_u03b3_50_; 
v_00_u03b3_50_ = lean_ctor_get(v_c_48_, 8);
lean_inc(v_00_u03b3_50_);
return v_00_u03b3_50_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__1___boxed(lean_object* v_c_51_, lean_object* v_x_52_){
_start:
{
lean_object* v_res_53_; 
v_res_53_ = lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__1(v_c_51_, v_x_52_);
lean_dec(v_x_52_);
lean_dec_ref(v_c_51_);
return v_res_53_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg(lean_object* v_c_56_, lean_object* v_00_u03b8_57_){
_start:
{
lean_object* v_snd_58_; lean_object* v_fst_59_; lean_object* v_fst_60_; lean_object* v_snd_61_; lean_object* v___f_62_; lean_object* v___f_63_; lean_object* v___f_64_; lean_object* v___x_65_; lean_object* v___x_66_; 
v_snd_58_ = lean_ctor_get(v_00_u03b8_57_, 1);
v_fst_59_ = lean_ctor_get(v_00_u03b8_57_, 0);
v_fst_60_ = lean_ctor_get(v_snd_58_, 0);
v_snd_61_ = lean_ctor_get(v_snd_58_, 1);
v___f_62_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___closed__0));
v___f_63_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___closed__1));
v___f_64_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___lam__1___boxed), 2, 1);
lean_closure_set(v___f_64_, 0, v_c_56_);
lean_inc(v_snd_61_);
lean_inc(v_fst_60_);
lean_inc(v_fst_59_);
v___x_65_ = lean_alloc_ctor(0, 9, 0);
lean_ctor_set(v___x_65_, 0, v_fst_59_);
lean_ctor_set(v___x_65_, 1, v_fst_60_);
lean_ctor_set(v___x_65_, 2, v_snd_61_);
lean_ctor_set(v___x_65_, 3, v___f_62_);
lean_ctor_set(v___x_65_, 4, v___f_62_);
lean_ctor_set(v___x_65_, 5, v___f_62_);
lean_ctor_set(v___x_65_, 6, v___f_62_);
lean_ctor_set(v___x_65_, 7, v___f_63_);
lean_ctor_set(v___x_65_, 8, v___f_63_);
v___x_66_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v___x_66_, 0, v___x_65_);
lean_ctor_set(v___x_66_, 1, v___f_64_);
lean_ctor_set(v___x_66_, 2, v___f_63_);
lean_ctor_set(v___x_66_, 3, v___f_63_);
return v___x_66_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg___boxed(lean_object* v_c_67_, lean_object* v_00_u03b8_68_){
_start:
{
lean_object* v_res_69_; 
v_res_69_ = lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg(v_c_67_, v_00_u03b8_68_);
lean_dec_ref(v_00_u03b8_68_);
return v_res_69_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState(lean_object* v_c_70_, lean_object* v_n_71_, lean_object* v_00_u03b8_72_){
_start:
{
lean_object* v___x_73_; 
v___x_73_ = lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___redArg(v_c_70_, v_00_u03b8_72_);
return v___x_73_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_netState___boxed(lean_object* v_c_74_, lean_object* v_n_75_, lean_object* v_00_u03b8_76_){
_start:
{
lean_object* v_res_77_; 
v_res_77_ = lp_TensorEngine_TensorEngine_Programs_NormAdam_netState(v_c_74_, v_n_75_, v_00_u03b8_76_);
lean_dec_ref(v_00_u03b8_76_);
lean_dec(v_n_75_);
return v_res_77_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NormLimit_NetDefs(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Defs(uint8_t builtin);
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
res = initialize_TensorEngine_TensorEngine_Proofs_NormLimit_NetDefs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
