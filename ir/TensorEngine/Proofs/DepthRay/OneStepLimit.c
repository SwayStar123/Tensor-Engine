// Lean compiler output
// Module: TensorEngine.Proofs.DepthRay.OneStepLimit
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.DepthRay.LooA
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
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_bwdBlk(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_bwdBlk___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_bwdBlk(lean_object* v_L_1_, lean_object* v_i_2_){
_start:
{
uint8_t v___x_3_; 
v___x_3_ = lean_nat_dec_lt(v_i_2_, v_L_1_);
if (v___x_3_ == 0)
{
lean_object* v___x_4_; 
v___x_4_ = lean_nat_add(v_L_1_, v_i_2_);
return v___x_4_;
}
else
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; 
v___x_5_ = lean_unsigned_to_nat(1u);
v___x_6_ = lean_nat_sub(v_L_1_, v___x_5_);
v___x_7_ = lean_nat_sub(v___x_6_, v_i_2_);
lean_dec(v___x_6_);
return v___x_7_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_bwdBlk___boxed(lean_object* v_L_8_, lean_object* v_i_9_){
_start:
{
lean_object* v_res_10_; 
v_res_10_ = lp_TensorEngine_TensorEngine_DepthRay_bwdBlk(v_L_8_, v_i_9_);
lean_dec(v_i_9_);
lean_dec(v_L_8_);
return v_res_10_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_LooA(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_OneStepLimit(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_DepthRay_LooA(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
