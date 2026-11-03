// Lean compiler output
// Module: TensorEngine.Proofs.AdamNet.Ideal
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AdamNet.Prog public import TensorEngine.Proofs.AdamNet.RowCalc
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Ideal_0__TensorEngine_Programs_AdamNet_Net_evIdeal_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Ideal_0__TensorEngine_Programs_AdamNet_Net_evIdeal_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Ideal_0__TensorEngine_Programs_AdamNet_Net_evIdeal_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_, lean_object* v_h__3_4_, lean_object* v_h__4_5_){
_start:
{
switch(lean_obj_tag(v_x_1_))
{
case 0:
{
lean_object* v_k_6_; lean_object* v_e_7_; lean_object* v___x_8_; 
lean_dec(v_h__4_5_);
lean_dec(v_h__3_4_);
lean_dec(v_h__2_3_);
v_k_6_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_k_6_);
v_e_7_ = lean_ctor_get(v_x_1_, 1);
lean_inc_ref(v_e_7_);
lean_dec_ref_known(v_x_1_, 2);
v___x_8_ = lean_apply_2(v_h__1_2_, v_k_6_, v_e_7_);
return v___x_8_;
}
case 1:
{
lean_object* v_k_9_; lean_object* v_e_10_; lean_object* v___x_11_; 
lean_dec(v_h__4_5_);
lean_dec(v_h__3_4_);
lean_dec(v_h__1_2_);
v_k_9_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_k_9_);
v_e_10_ = lean_ctor_get(v_x_1_, 1);
lean_inc_ref(v_e_10_);
lean_dec_ref_known(v_x_1_, 2);
v___x_11_ = lean_apply_2(v_h__2_3_, v_k_9_, v_e_10_);
return v___x_11_;
}
case 2:
{
lean_object* v_e_12_; lean_object* v___x_13_; 
lean_dec(v_h__3_4_);
lean_dec(v_h__2_3_);
lean_dec(v_h__1_2_);
v_e_12_ = lean_ctor_get(v_x_1_, 0);
lean_inc_ref(v_e_12_);
lean_dec_ref_known(v_x_1_, 1);
v___x_13_ = lean_apply_1(v_h__4_5_, v_e_12_);
return v___x_13_;
}
default: 
{
lean_object* v_e_14_; lean_object* v_e_x27_15_; lean_object* v___x_16_; 
lean_dec(v_h__4_5_);
lean_dec(v_h__2_3_);
lean_dec(v_h__1_2_);
v_e_14_ = lean_ctor_get(v_x_1_, 0);
lean_inc_ref(v_e_14_);
v_e_x27_15_ = lean_ctor_get(v_x_1_, 1);
lean_inc_ref(v_e_x27_15_);
lean_dec_ref_known(v_x_1_, 2);
v___x_16_ = lean_apply_2(v_h__3_4_, v_e_14_, v_e_x27_15_);
return v___x_16_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Ideal_0__TensorEngine_Programs_AdamNet_Net_evIdeal_match__1_splitter(lean_object* v_Tag_17_, lean_object* v_Mat_18_, lean_object* v_Vec_19_, lean_object* v_motive_20_, lean_object* v_x_21_, lean_object* v_h__1_22_, lean_object* v_h__2_23_, lean_object* v_h__3_24_, lean_object* v_h__4_25_){
_start:
{
switch(lean_obj_tag(v_x_21_))
{
case 0:
{
lean_object* v_k_26_; lean_object* v_e_27_; lean_object* v___x_28_; 
lean_dec(v_h__4_25_);
lean_dec(v_h__3_24_);
lean_dec(v_h__2_23_);
v_k_26_ = lean_ctor_get(v_x_21_, 0);
lean_inc(v_k_26_);
v_e_27_ = lean_ctor_get(v_x_21_, 1);
lean_inc_ref(v_e_27_);
lean_dec_ref_known(v_x_21_, 2);
v___x_28_ = lean_apply_2(v_h__1_22_, v_k_26_, v_e_27_);
return v___x_28_;
}
case 1:
{
lean_object* v_k_29_; lean_object* v_e_30_; lean_object* v___x_31_; 
lean_dec(v_h__4_25_);
lean_dec(v_h__3_24_);
lean_dec(v_h__1_22_);
v_k_29_ = lean_ctor_get(v_x_21_, 0);
lean_inc(v_k_29_);
v_e_30_ = lean_ctor_get(v_x_21_, 1);
lean_inc_ref(v_e_30_);
lean_dec_ref_known(v_x_21_, 2);
v___x_31_ = lean_apply_2(v_h__2_23_, v_k_29_, v_e_30_);
return v___x_31_;
}
case 2:
{
lean_object* v_e_32_; lean_object* v___x_33_; 
lean_dec(v_h__3_24_);
lean_dec(v_h__2_23_);
lean_dec(v_h__1_22_);
v_e_32_ = lean_ctor_get(v_x_21_, 0);
lean_inc_ref(v_e_32_);
lean_dec_ref_known(v_x_21_, 1);
v___x_33_ = lean_apply_1(v_h__4_25_, v_e_32_);
return v___x_33_;
}
default: 
{
lean_object* v_e_34_; lean_object* v_e_x27_35_; lean_object* v___x_36_; 
lean_dec(v_h__4_25_);
lean_dec(v_h__2_23_);
lean_dec(v_h__1_22_);
v_e_34_ = lean_ctor_get(v_x_21_, 0);
lean_inc_ref(v_e_34_);
v_e_x27_35_ = lean_ctor_get(v_x_21_, 1);
lean_inc_ref(v_e_x27_35_);
lean_dec_ref_known(v_x_21_, 2);
v___x_36_ = lean_apply_2(v_h__3_24_, v_e_34_, v_e_x27_35_);
return v___x_36_;
}
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Prog(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_RowCalc(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Ideal(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Prog(builtin);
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
