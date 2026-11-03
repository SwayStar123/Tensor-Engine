// Lean compiler output
// Module: TensorEngine.Proofs.AdamNet.Cont
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AdamNet.Limit public import TensorEngine.Proofs.AdamNet.Zero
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Cont_0__TensorEngine_Programs_AdamNet_Net_momR_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Cont_0__TensorEngine_Programs_AdamNet_Net_momR_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Cont_0__TensorEngine_Programs_AdamNet_Net_momR_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_){
_start:
{
if (lean_obj_tag(v_x_1_) == 3)
{
lean_object* v_e_4_; lean_object* v_e_x27_5_; lean_object* v___x_6_; 
lean_dec(v_h__2_3_);
v_e_4_ = lean_ctor_get(v_x_1_, 0);
lean_inc_ref(v_e_4_);
v_e_x27_5_ = lean_ctor_get(v_x_1_, 1);
lean_inc_ref(v_e_x27_5_);
lean_dec_ref_known(v_x_1_, 2);
v___x_6_ = lean_apply_2(v_h__1_2_, v_e_4_, v_e_x27_5_);
return v___x_6_;
}
else
{
lean_object* v___x_7_; 
lean_dec(v_h__1_2_);
v___x_7_ = lean_apply_2(v_h__2_3_, v_x_1_, lean_box(0));
return v___x_7_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Cont_0__TensorEngine_Programs_AdamNet_Net_momR_match__1_splitter(lean_object* v_Tag_8_, lean_object* v_Mat_9_, lean_object* v_Vec_10_, lean_object* v_motive_11_, lean_object* v_x_12_, lean_object* v_h__1_13_, lean_object* v_h__2_14_){
_start:
{
if (lean_obj_tag(v_x_12_) == 3)
{
lean_object* v_e_15_; lean_object* v_e_x27_16_; lean_object* v___x_17_; 
lean_dec(v_h__2_14_);
v_e_15_ = lean_ctor_get(v_x_12_, 0);
lean_inc_ref(v_e_15_);
v_e_x27_16_ = lean_ctor_get(v_x_12_, 1);
lean_inc_ref(v_e_x27_16_);
lean_dec_ref_known(v_x_12_, 2);
v___x_17_ = lean_apply_2(v_h__1_13_, v_e_15_, v_e_x27_16_);
return v___x_17_;
}
else
{
lean_object* v___x_18_; 
lean_dec(v_h__1_13_);
v___x_18_ = lean_apply_2(v_h__2_14_, v_x_12_, lean_box(0));
return v___x_18_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Limit(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Zero(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Cont(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Limit(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Zero(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
