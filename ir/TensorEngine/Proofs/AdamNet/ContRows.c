// Lean compiler output
// Module: TensorEngine.Proofs.AdamNet.ContRows
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AdamNet.RowCalc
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_ContRows_0__TensorEngine_Programs_AdamNet_Net_fbR_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_ContRows_0__TensorEngine_Programs_AdamNet_Net_fbR_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_ContRows_0__TensorEngine_Programs_AdamNet_Net_fbR_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_, lean_object* v_h__3_4_){
_start:
{
switch(lean_obj_tag(v_x_1_))
{
case 0:
{
lean_object* v_k_5_; lean_object* v_e_6_; lean_object* v___x_7_; 
lean_dec(v_h__3_4_);
lean_dec(v_h__2_3_);
v_k_5_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_k_5_);
v_e_6_ = lean_ctor_get(v_x_1_, 1);
lean_inc_ref(v_e_6_);
lean_dec_ref_known(v_x_1_, 2);
v___x_7_ = lean_apply_2(v_h__1_2_, v_k_5_, v_e_6_);
return v___x_7_;
}
case 1:
{
lean_object* v_k_8_; lean_object* v_e_9_; lean_object* v___x_10_; 
lean_dec(v_h__3_4_);
lean_dec(v_h__1_2_);
v_k_8_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_k_8_);
v_e_9_ = lean_ctor_get(v_x_1_, 1);
lean_inc_ref(v_e_9_);
lean_dec_ref_known(v_x_1_, 2);
v___x_10_ = lean_apply_2(v_h__2_3_, v_k_8_, v_e_9_);
return v___x_10_;
}
default: 
{
lean_object* v___x_11_; 
lean_dec(v_h__2_3_);
lean_dec(v_h__1_2_);
v___x_11_ = lean_apply_3(v_h__3_4_, v_x_1_, lean_box(0), lean_box(0));
return v___x_11_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_ContRows_0__TensorEngine_Programs_AdamNet_Net_fbR_match__1_splitter(lean_object* v_Tag_12_, lean_object* v_Mat_13_, lean_object* v_Vec_14_, lean_object* v_motive_15_, lean_object* v_x_16_, lean_object* v_h__1_17_, lean_object* v_h__2_18_, lean_object* v_h__3_19_){
_start:
{
switch(lean_obj_tag(v_x_16_))
{
case 0:
{
lean_object* v_k_20_; lean_object* v_e_21_; lean_object* v___x_22_; 
lean_dec(v_h__3_19_);
lean_dec(v_h__2_18_);
v_k_20_ = lean_ctor_get(v_x_16_, 0);
lean_inc(v_k_20_);
v_e_21_ = lean_ctor_get(v_x_16_, 1);
lean_inc_ref(v_e_21_);
lean_dec_ref_known(v_x_16_, 2);
v___x_22_ = lean_apply_2(v_h__1_17_, v_k_20_, v_e_21_);
return v___x_22_;
}
case 1:
{
lean_object* v_k_23_; lean_object* v_e_24_; lean_object* v___x_25_; 
lean_dec(v_h__3_19_);
lean_dec(v_h__1_17_);
v_k_23_ = lean_ctor_get(v_x_16_, 0);
lean_inc(v_k_23_);
v_e_24_ = lean_ctor_get(v_x_16_, 1);
lean_inc_ref(v_e_24_);
lean_dec_ref_known(v_x_16_, 2);
v___x_25_ = lean_apply_2(v_h__2_18_, v_k_23_, v_e_24_);
return v___x_25_;
}
default: 
{
lean_object* v___x_26_; 
lean_dec(v_h__2_18_);
lean_dec(v_h__1_17_);
v___x_26_ = lean_apply_3(v_h__3_19_, v_x_16_, lean_box(0), lean_box(0));
return v___x_26_;
}
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_RowCalc(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_ContRows(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AdamNet_RowCalc(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
