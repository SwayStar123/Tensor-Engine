// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Adam.Eps0SignProg
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.Adam.Eps0SignDefs public import TensorEngine.Proofs.Programs.OddGauss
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_kH1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_kV1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_kH1(lean_object* v_c_1_, lean_object* v_u_2_){
_start:
{
lean_object* v_dact_3_; lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___f_9_; 
v_dact_3_ = lean_ctor_get(v_c_1_, 1);
lean_inc(v_dact_3_);
lean_dec_ref(v_c_1_);
v___x_4_ = lean_unsigned_to_nat(4u);
lean_inc(v_u_2_);
v___x_5_ = lean_apply_1(v_u_2_, v___x_4_);
v___x_6_ = lean_unsigned_to_nat(0u);
v___x_7_ = lean_apply_1(v_u_2_, v___x_6_);
v___x_8_ = lean_apply_1(v_dact_3_, v___x_7_);
v___f_9_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_9_, 0, v___x_5_);
lean_closure_set(v___f_9_, 1, v___x_8_);
return v___f_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_kV1(lean_object* v_c_10_, lean_object* v_u_11_, lean_object* v_m_12_){
_start:
{
lean_object* v_act_13_; lean_object* v_dl_14_; lean_object* v___x_15_; lean_object* v___x_16_; lean_object* v___x_17_; lean_object* v___x_18_; lean_object* v___x_19_; lean_object* v___x_20_; lean_object* v___f_21_; 
v_act_13_ = lean_ctor_get(v_c_10_, 0);
lean_inc(v_act_13_);
v_dl_14_ = lean_ctor_get(v_c_10_, 2);
lean_inc(v_dl_14_);
lean_dec_ref(v_c_10_);
v___x_15_ = lean_unsigned_to_nat(3u);
v___x_16_ = lean_apply_1(v_m_12_, v___x_15_);
v___x_17_ = lean_apply_1(v_dl_14_, v___x_16_);
v___x_18_ = lean_unsigned_to_nat(2u);
v___x_19_ = lean_apply_1(v_u_11_, v___x_18_);
v___x_20_ = lean_apply_1(v_act_13_, v___x_19_);
v___f_21_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_21_, 0, v___x_17_);
lean_closure_set(v___f_21_, 1, v___x_20_);
return v___f_21_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Eps0SignDefs(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_OddGauss(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Eps0SignProg(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Eps0SignDefs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_OddGauss(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
