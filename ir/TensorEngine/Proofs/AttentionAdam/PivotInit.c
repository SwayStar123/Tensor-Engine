// Lean compiler output
// Module: TensorEngine.Proofs.AttentionAdam.PivotInit
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AttentionAdam.Consistent public import TensorEngine.Proofs.Programs.General.X.MLinPivot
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_PivotInit_0__TensorEngine_Programs_AttentionAdam_Prog_phiSlot_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_PivotInit_0__TensorEngine_Programs_AttentionAdam_Prog_phiSlot_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_PivotInit_0__TensorEngine_Programs_AttentionAdam_Prog_phiSlot_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_PivotInit_0__TensorEngine_Programs_AttentionAdam_Prog_phiSlot_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_x_2_, lean_object* v_x_3_, lean_object* v_h__1_4_, lean_object* v_h__2_5_, lean_object* v_h__3_6_, lean_object* v_h__4_7_){
_start:
{
switch(lean_obj_tag(v_x_1_))
{
case 2:
{
lean_object* v_00_u03bc_8_; lean_object* v_p_9_; lean_object* v___x_10_; 
lean_dec(v_h__4_7_);
lean_dec(v_h__3_6_);
lean_dec(v_h__2_5_);
v_00_u03bc_8_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_00_u03bc_8_);
v_p_9_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_p_9_);
lean_dec_ref_known(v_x_1_, 2);
v___x_10_ = lean_apply_4(v_h__1_4_, v_00_u03bc_8_, v_p_9_, v_x_2_, v_x_3_);
return v___x_10_;
}
case 5:
{
lean_object* v_t_11_; lean_object* v_p_12_; lean_object* v___x_13_; 
lean_dec(v_h__4_7_);
lean_dec(v_h__3_6_);
lean_dec(v_h__1_4_);
v_t_11_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_t_11_);
v_p_12_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_p_12_);
lean_dec_ref_known(v_x_1_, 2);
v___x_13_ = lean_apply_4(v_h__2_5_, v_t_11_, v_p_12_, v_x_2_, v_x_3_);
return v___x_13_;
}
case 7:
{
lean_object* v_t_14_; lean_object* v___x_15_; 
lean_dec(v_h__4_7_);
lean_dec(v_h__2_5_);
lean_dec(v_h__1_4_);
v_t_14_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_t_14_);
lean_dec_ref_known(v_x_1_, 1);
v___x_15_ = lean_apply_3(v_h__3_6_, v_t_14_, v_x_2_, v_x_3_);
return v___x_15_;
}
default: 
{
lean_object* v___x_16_; 
lean_dec(v_h__3_6_);
lean_dec(v_h__2_5_);
lean_dec(v_h__1_4_);
v___x_16_ = lean_apply_6(v_h__4_7_, v_x_1_, v_x_2_, v_x_3_, lean_box(0), lean_box(0), lean_box(0));
return v___x_16_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_PivotInit_0__TensorEngine_Programs_AttentionAdam_Prog_phiSlot_match__1_splitter(lean_object* v_S_17_, lean_object* v_d_18_, lean_object* v_motive_19_, lean_object* v_x_20_, lean_object* v_x_21_, lean_object* v_x_22_, lean_object* v_h__1_23_, lean_object* v_h__2_24_, lean_object* v_h__3_25_, lean_object* v_h__4_26_){
_start:
{
switch(lean_obj_tag(v_x_20_))
{
case 2:
{
lean_object* v_00_u03bc_27_; lean_object* v_p_28_; lean_object* v___x_29_; 
lean_dec(v_h__4_26_);
lean_dec(v_h__3_25_);
lean_dec(v_h__2_24_);
v_00_u03bc_27_ = lean_ctor_get(v_x_20_, 0);
lean_inc(v_00_u03bc_27_);
v_p_28_ = lean_ctor_get(v_x_20_, 1);
lean_inc(v_p_28_);
lean_dec_ref_known(v_x_20_, 2);
v___x_29_ = lean_apply_4(v_h__1_23_, v_00_u03bc_27_, v_p_28_, v_x_21_, v_x_22_);
return v___x_29_;
}
case 5:
{
lean_object* v_t_30_; lean_object* v_p_31_; lean_object* v___x_32_; 
lean_dec(v_h__4_26_);
lean_dec(v_h__3_25_);
lean_dec(v_h__1_23_);
v_t_30_ = lean_ctor_get(v_x_20_, 0);
lean_inc(v_t_30_);
v_p_31_ = lean_ctor_get(v_x_20_, 1);
lean_inc(v_p_31_);
lean_dec_ref_known(v_x_20_, 2);
v___x_32_ = lean_apply_4(v_h__2_24_, v_t_30_, v_p_31_, v_x_21_, v_x_22_);
return v___x_32_;
}
case 7:
{
lean_object* v_t_33_; lean_object* v___x_34_; 
lean_dec(v_h__4_26_);
lean_dec(v_h__2_24_);
lean_dec(v_h__1_23_);
v_t_33_ = lean_ctor_get(v_x_20_, 0);
lean_inc(v_t_33_);
lean_dec_ref_known(v_x_20_, 1);
v___x_34_ = lean_apply_3(v_h__3_25_, v_t_33_, v_x_21_, v_x_22_);
return v___x_34_;
}
default: 
{
lean_object* v___x_35_; 
lean_dec(v_h__3_25_);
lean_dec(v_h__2_24_);
lean_dec(v_h__1_23_);
v___x_35_ = lean_apply_6(v_h__4_26_, v_x_20_, v_x_21_, v_x_22_, lean_box(0), lean_box(0), lean_box(0));
return v___x_35_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_PivotInit_0__TensorEngine_Programs_AttentionAdam_Prog_phiSlot_match__1_splitter___boxed(lean_object* v_S_36_, lean_object* v_d_37_, lean_object* v_motive_38_, lean_object* v_x_39_, lean_object* v_x_40_, lean_object* v_x_41_, lean_object* v_h__1_42_, lean_object* v_h__2_43_, lean_object* v_h__3_44_, lean_object* v_h__4_45_){
_start:
{
lean_object* v_res_46_; 
v_res_46_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_PivotInit_0__TensorEngine_Programs_AttentionAdam_Prog_phiSlot_match__1_splitter(v_S_36_, v_d_37_, v_motive_38_, v_x_39_, v_x_40_, v_x_41_, v_h__1_42_, v_h__2_43_, v_h__3_44_, v_h__4_45_);
lean_dec(v_d_37_);
lean_dec(v_S_36_);
return v_res_46_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_Consistent(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MLinPivot(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_PivotInit(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_Consistent(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MLinPivot(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
