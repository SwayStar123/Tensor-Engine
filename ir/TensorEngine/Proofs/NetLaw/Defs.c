// Lean compiler output
// Module: TensorEngine.Proofs.NetLaw.Defs
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.Adam.Defs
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
lean_object* lean_nat_mod(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_GenX_replaceSecond___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_replaceSecond___redArg___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_replaceSecond___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_replaceSecond(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_replaceSecond___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg___lam__2(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg___lam__2___boxed(lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg___lam__0___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg___lam__2___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___boxed(lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_replaceSecond___redArg___closed__0(void){
_start:
{
lean_object* v___x_1_; lean_object* v___x_2_; lean_object* v___x_3_; 
v___x_1_ = lean_unsigned_to_nat(2u);
v___x_2_ = lean_unsigned_to_nat(1u);
v___x_3_ = lean_nat_mod(v___x_2_, v___x_1_);
return v___x_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_replaceSecond___redArg(lean_object* v_U_4_, lean_object* v_z_5_, lean_object* v_i_6_, lean_object* v_j_7_){
_start:
{
lean_object* v___x_8_; uint8_t v___x_9_; 
v___x_8_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_replaceSecond___redArg___closed__0, &lp_TensorEngine_TensorEngine_Programs_GenX_replaceSecond___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_replaceSecond___redArg___closed__0);
v___x_9_ = lean_nat_dec_eq(v_j_7_, v___x_8_);
if (v___x_9_ == 0)
{
lean_object* v___x_10_; 
lean_dec(v_z_5_);
v___x_10_ = lean_apply_2(v_U_4_, v_i_6_, v_j_7_);
return v___x_10_;
}
else
{
lean_object* v___x_11_; 
lean_dec(v_j_7_);
lean_dec(v_U_4_);
v___x_11_ = lean_apply_1(v_z_5_, v_i_6_);
return v___x_11_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_replaceSecond(lean_object* v_n_12_, lean_object* v_U_13_, lean_object* v_z_14_, lean_object* v_i_15_, lean_object* v_j_16_){
_start:
{
lean_object* v___x_17_; 
v___x_17_ = lp_TensorEngine_TensorEngine_Programs_GenX_replaceSecond___redArg(v_U_13_, v_z_14_, v_i_15_, v_j_16_);
return v___x_17_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_replaceSecond___boxed(lean_object* v_n_18_, lean_object* v_U_19_, lean_object* v_z_20_, lean_object* v_i_21_, lean_object* v_j_22_){
_start:
{
lean_object* v_res_23_; 
v_res_23_ = lp_TensorEngine_TensorEngine_Programs_GenX_replaceSecond(v_n_18_, v_U_19_, v_z_20_, v_i_21_, v_j_22_);
lean_dec(v_n_18_);
return v_res_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg___lam__0(lean_object* v_x_24_, lean_object* v___y_25_){
_start:
{
lean_object* v___x_26_; 
v___x_26_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg___lam__0___boxed(lean_object* v_x_27_, lean_object* v___y_28_){
_start:
{
lean_object* v_res_29_; 
v_res_29_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg___lam__0(v_x_27_, v___y_28_);
lean_dec(v___y_28_);
lean_dec(v_x_27_);
return v_res_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg___lam__2(lean_object* v_x_30_){
_start:
{
lean_object* v___x_31_; 
v___x_31_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg___lam__2___boxed(lean_object* v_x_32_){
_start:
{
lean_object* v_res_33_; 
v_res_33_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg___lam__2(v_x_32_);
lean_dec(v_x_32_);
return v_res_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg(lean_object* v_00_u03b8_36_){
_start:
{
lean_object* v_snd_37_; lean_object* v_fst_38_; lean_object* v_fst_39_; lean_object* v_snd_40_; lean_object* v___f_41_; lean_object* v___f_42_; lean_object* v___x_43_; 
v_snd_37_ = lean_ctor_get(v_00_u03b8_36_, 1);
v_fst_38_ = lean_ctor_get(v_00_u03b8_36_, 0);
v_fst_39_ = lean_ctor_get(v_snd_37_, 0);
v_snd_40_ = lean_ctor_get(v_snd_37_, 1);
v___f_41_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg___closed__0));
v___f_42_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg___closed__1));
lean_inc(v_snd_40_);
lean_inc(v_fst_39_);
lean_inc(v_fst_38_);
v___x_43_ = lean_alloc_ctor(0, 9, 0);
lean_ctor_set(v___x_43_, 0, v_fst_38_);
lean_ctor_set(v___x_43_, 1, v_fst_39_);
lean_ctor_set(v___x_43_, 2, v_snd_40_);
lean_ctor_set(v___x_43_, 3, v___f_41_);
lean_ctor_set(v___x_43_, 4, v___f_41_);
lean_ctor_set(v___x_43_, 5, v___f_41_);
lean_ctor_set(v___x_43_, 6, v___f_41_);
lean_ctor_set(v___x_43_, 7, v___f_42_);
lean_ctor_set(v___x_43_, 8, v___f_42_);
return v___x_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg___boxed(lean_object* v_00_u03b8_44_){
_start:
{
lean_object* v_res_45_; 
v_res_45_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg(v_00_u03b8_44_);
lean_dec_ref(v_00_u03b8_44_);
return v_res_45_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState(lean_object* v_n_46_, lean_object* v_00_u03b8_47_){
_start:
{
lean_object* v___x_48_; 
v___x_48_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___redArg(v_00_u03b8_47_);
return v___x_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState___boxed(lean_object* v_n_49_, lean_object* v_00_u03b8_50_){
_start:
{
lean_object* v_res_51_; 
v_res_51_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_networkState(v_n_49_, v_00_u03b8_50_);
lean_dec_ref(v_00_u03b8_50_);
lean_dec(v_n_49_);
return v_res_51_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Defs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_NetLaw_Defs(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
