// Lean compiler output
// Module: TensorEngine.Proofs.AdamRelu.RowPW
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AdamRelu.Cfg public import TensorEngine.Proofs.AdamRelu.PW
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
lean_object* lp_TensorEngine_TensorEngine_Programs_eg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamRelu_rv___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamRelu_rv___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamRelu_rv(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamRelu_mv___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamRelu_mv(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamRelu_mv___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamRelu_rv___lam__0(lean_object* v_a_1_, lean_object* v_v_2_, lean_object* v_j_3_){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; 
v___x_4_ = lean_nat_add(v_a_1_, v_j_3_);
v___x_5_ = lean_apply_1(v_v_2_, v___x_4_);
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamRelu_rv___lam__0___boxed(lean_object* v_a_6_, lean_object* v_v_7_, lean_object* v_j_8_){
_start:
{
lean_object* v_res_9_; 
v_res_9_ = lp_TensorEngine_TensorEngine_Programs_AdamRelu_rv___lam__0(v_a_6_, v_v_7_, v_j_8_);
lean_dec(v_j_8_);
lean_dec(v_a_6_);
return v_res_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamRelu_rv(lean_object* v_a_10_, lean_object* v_v_11_, lean_object* v_s_12_){
_start:
{
lean_object* v___f_13_; lean_object* v___x_14_; 
lean_inc(v_a_10_);
v___f_13_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamRelu_rv___lam__0___boxed), 3, 2);
lean_closure_set(v___f_13_, 0, v_a_10_);
lean_closure_set(v___f_13_, 1, v_v_11_);
v___x_14_ = lp_TensorEngine_TensorEngine_Programs_eg(v_a_10_, v___f_13_, v_s_12_);
lean_dec(v_a_10_);
return v___x_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamRelu_mv___lam__0(lean_object* v_v_15_, lean_object* v_b_16_){
_start:
{
lean_object* v___x_17_; 
v___x_17_ = lean_apply_1(v_v_15_, v_b_16_);
return v___x_17_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamRelu_mv(lean_object* v_a_18_, lean_object* v_v_19_, lean_object* v_s_20_){
_start:
{
lean_object* v___f_21_; lean_object* v___x_22_; 
v___f_21_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamRelu_mv___lam__0), 2, 1);
lean_closure_set(v___f_21_, 0, v_v_19_);
v___x_22_ = lp_TensorEngine_TensorEngine_Programs_eg(v_a_18_, v___f_21_, v_s_20_);
return v___x_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamRelu_mv___boxed(lean_object* v_a_23_, lean_object* v_v_24_, lean_object* v_s_25_){
_start:
{
lean_object* v_res_26_; 
v_res_26_ = lp_TensorEngine_TensorEngine_Programs_AdamRelu_mv(v_a_23_, v_v_24_, v_s_25_);
lean_dec(v_a_23_);
return v_res_26_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamRelu_Cfg(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamRelu_PW(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamRelu_RowPW(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AdamRelu_Cfg(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamRelu_PW(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
