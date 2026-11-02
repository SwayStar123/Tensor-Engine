// Lean compiler output
// Module: TensorEngine.Proofs.AttentionLimit.Init
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.AttentionLimit.Exec3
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
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipE(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_t0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_t0___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_wQ(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_wQ___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Init_0__TensorEngine_Programs_AttnNet_attnUse_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Init_0__TensorEngine_Programs_AttnNet_attnUse_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Init_0__TensorEngine_Programs_AttnNet_attnUse_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW___redArg(lean_object* v_w_1_, lean_object* v_Ws_2_, lean_object* v_c_3_){
_start:
{
lean_object* v_fst_4_; uint8_t v___x_5_; 
v_fst_4_ = lean_ctor_get(v_c_3_, 0);
v___x_5_ = lean_nat_dec_eq(v_fst_4_, v_w_1_);
if (v___x_5_ == 0)
{
lean_object* v___x_6_; 
v___x_6_ = lean_apply_1(v_Ws_2_, v_c_3_);
return v___x_6_;
}
else
{
lean_object* v___x_7_; lean_object* v___f_8_; 
v___x_7_ = lean_apply_1(v_Ws_2_, v_c_3_);
v___f_8_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_8_, 0, v___x_7_);
return v___f_8_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW___redArg___boxed(lean_object* v_w_9_, lean_object* v_Ws_10_, lean_object* v_c_11_){
_start:
{
lean_object* v_res_12_; 
v_res_12_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW___redArg(v_w_9_, v_Ws_10_, v_c_11_);
lean_dec(v_w_9_);
return v_res_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW(lean_object* v_M_13_, lean_object* v_n_14_, lean_object* v_w_15_, lean_object* v_Ws_16_, lean_object* v_c_17_){
_start:
{
lean_object* v___x_18_; 
v___x_18_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW___redArg(v_w_15_, v_Ws_16_, v_c_17_);
return v___x_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW___boxed(lean_object* v_M_19_, lean_object* v_n_20_, lean_object* v_w_21_, lean_object* v_Ws_22_, lean_object* v_c_23_){
_start:
{
lean_object* v_res_24_; 
v_res_24_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW(v_M_19_, v_n_20_, v_w_21_, v_Ws_22_, v_c_23_);
lean_dec(v_w_21_);
lean_dec(v_n_20_);
lean_dec(v_M_19_);
return v_res_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipE(lean_object* v_M_25_, lean_object* v_n_26_, lean_object* v_w_27_){
_start:
{
lean_object* v___x_28_; lean_object* v___x_29_; 
v___x_28_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW___boxed), 5, 3);
lean_closure_set(v___x_28_, 0, v_M_25_);
lean_closure_set(v___x_28_, 1, v_n_26_);
lean_closure_set(v___x_28_, 2, v_w_27_);
lean_inc_ref(v___x_28_);
v___x_29_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_29_, 0, v___x_28_);
lean_ctor_set(v___x_29_, 1, v___x_28_);
return v___x_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_t0(lean_object* v_T_30_){
_start:
{
lean_object* v___x_31_; 
v___x_31_ = lean_unsigned_to_nat(0u);
return v___x_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_t0___boxed(lean_object* v_T_32_){
_start:
{
lean_object* v_res_33_; 
v_res_33_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_t0(v_T_32_);
lean_dec(v_T_32_);
return v_res_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_wQ(lean_object* v_S_34_, lean_object* v_d_35_, lean_object* v_T_36_){
_start:
{
lean_object* v___x_37_; 
v___x_37_ = lean_unsigned_to_nat(0u);
return v___x_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_wQ___boxed(lean_object* v_S_38_, lean_object* v_d_39_, lean_object* v_T_40_){
_start:
{
lean_object* v_res_41_; 
v_res_41_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_wQ(v_S_38_, v_d_39_, v_T_40_);
lean_dec(v_T_40_);
lean_dec(v_d_39_);
lean_dec(v_S_38_);
return v_res_41_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Init_0__TensorEngine_Programs_AttnNet_attnUse_match__1_splitter___redArg(lean_object* v_x_42_, lean_object* v_h__1_43_, lean_object* v_h__2_44_, lean_object* v_h__3_45_, lean_object* v_h__4_46_, lean_object* v_h__5_47_, lean_object* v_h__6_48_){
_start:
{
switch(lean_obj_tag(v_x_42_))
{
case 3:
{
lean_object* v_p_49_; lean_object* v___x_50_; 
lean_dec(v_h__6_48_);
lean_dec(v_h__5_47_);
lean_dec(v_h__4_46_);
lean_dec(v_h__3_45_);
lean_dec(v_h__2_44_);
v_p_49_ = lean_ctor_get(v_x_42_, 0);
lean_inc(v_p_49_);
lean_dec_ref_known(v_x_42_, 1);
v___x_50_ = lean_apply_1(v_h__1_43_, v_p_49_);
return v___x_50_;
}
case 4:
{
lean_object* v_p_51_; lean_object* v___x_52_; 
lean_dec(v_h__6_48_);
lean_dec(v_h__5_47_);
lean_dec(v_h__4_46_);
lean_dec(v_h__3_45_);
lean_dec(v_h__1_43_);
v_p_51_ = lean_ctor_get(v_x_42_, 0);
lean_inc(v_p_51_);
lean_dec_ref_known(v_x_42_, 1);
v___x_52_ = lean_apply_1(v_h__2_44_, v_p_51_);
return v___x_52_;
}
case 5:
{
lean_object* v_p_53_; lean_object* v___x_54_; 
lean_dec(v_h__6_48_);
lean_dec(v_h__5_47_);
lean_dec(v_h__4_46_);
lean_dec(v_h__2_44_);
lean_dec(v_h__1_43_);
v_p_53_ = lean_ctor_get(v_x_42_, 0);
lean_inc(v_p_53_);
lean_dec_ref_known(v_x_42_, 1);
v___x_54_ = lean_apply_1(v_h__3_45_, v_p_53_);
return v___x_54_;
}
case 8:
{
lean_object* v_t_55_; lean_object* v_p_56_; lean_object* v___x_57_; 
lean_dec(v_h__6_48_);
lean_dec(v_h__5_47_);
lean_dec(v_h__3_45_);
lean_dec(v_h__2_44_);
lean_dec(v_h__1_43_);
v_t_55_ = lean_ctor_get(v_x_42_, 0);
lean_inc(v_t_55_);
v_p_56_ = lean_ctor_get(v_x_42_, 1);
lean_inc(v_p_56_);
lean_dec_ref_known(v_x_42_, 2);
v___x_57_ = lean_apply_2(v_h__4_46_, v_t_55_, v_p_56_);
return v___x_57_;
}
case 11:
{
lean_object* v_t_58_; lean_object* v_p_59_; lean_object* v___x_60_; 
lean_dec(v_h__6_48_);
lean_dec(v_h__4_46_);
lean_dec(v_h__3_45_);
lean_dec(v_h__2_44_);
lean_dec(v_h__1_43_);
v_t_58_ = lean_ctor_get(v_x_42_, 0);
lean_inc(v_t_58_);
v_p_59_ = lean_ctor_get(v_x_42_, 1);
lean_inc(v_p_59_);
lean_dec_ref_known(v_x_42_, 2);
v___x_60_ = lean_apply_2(v_h__5_47_, v_t_58_, v_p_59_);
return v___x_60_;
}
default: 
{
lean_object* v___x_61_; 
lean_dec(v_h__5_47_);
lean_dec(v_h__4_46_);
lean_dec(v_h__3_45_);
lean_dec(v_h__2_44_);
lean_dec(v_h__1_43_);
v___x_61_ = lean_apply_6(v_h__6_48_, v_x_42_, lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0));
return v___x_61_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Init_0__TensorEngine_Programs_AttnNet_attnUse_match__1_splitter(lean_object* v_S_62_, lean_object* v_d_63_, lean_object* v_T_64_, lean_object* v_motive_65_, lean_object* v_x_66_, lean_object* v_h__1_67_, lean_object* v_h__2_68_, lean_object* v_h__3_69_, lean_object* v_h__4_70_, lean_object* v_h__5_71_, lean_object* v_h__6_72_){
_start:
{
switch(lean_obj_tag(v_x_66_))
{
case 3:
{
lean_object* v_p_73_; lean_object* v___x_74_; 
lean_dec(v_h__6_72_);
lean_dec(v_h__5_71_);
lean_dec(v_h__4_70_);
lean_dec(v_h__3_69_);
lean_dec(v_h__2_68_);
v_p_73_ = lean_ctor_get(v_x_66_, 0);
lean_inc(v_p_73_);
lean_dec_ref_known(v_x_66_, 1);
v___x_74_ = lean_apply_1(v_h__1_67_, v_p_73_);
return v___x_74_;
}
case 4:
{
lean_object* v_p_75_; lean_object* v___x_76_; 
lean_dec(v_h__6_72_);
lean_dec(v_h__5_71_);
lean_dec(v_h__4_70_);
lean_dec(v_h__3_69_);
lean_dec(v_h__1_67_);
v_p_75_ = lean_ctor_get(v_x_66_, 0);
lean_inc(v_p_75_);
lean_dec_ref_known(v_x_66_, 1);
v___x_76_ = lean_apply_1(v_h__2_68_, v_p_75_);
return v___x_76_;
}
case 5:
{
lean_object* v_p_77_; lean_object* v___x_78_; 
lean_dec(v_h__6_72_);
lean_dec(v_h__5_71_);
lean_dec(v_h__4_70_);
lean_dec(v_h__2_68_);
lean_dec(v_h__1_67_);
v_p_77_ = lean_ctor_get(v_x_66_, 0);
lean_inc(v_p_77_);
lean_dec_ref_known(v_x_66_, 1);
v___x_78_ = lean_apply_1(v_h__3_69_, v_p_77_);
return v___x_78_;
}
case 8:
{
lean_object* v_t_79_; lean_object* v_p_80_; lean_object* v___x_81_; 
lean_dec(v_h__6_72_);
lean_dec(v_h__5_71_);
lean_dec(v_h__3_69_);
lean_dec(v_h__2_68_);
lean_dec(v_h__1_67_);
v_t_79_ = lean_ctor_get(v_x_66_, 0);
lean_inc(v_t_79_);
v_p_80_ = lean_ctor_get(v_x_66_, 1);
lean_inc(v_p_80_);
lean_dec_ref_known(v_x_66_, 2);
v___x_81_ = lean_apply_2(v_h__4_70_, v_t_79_, v_p_80_);
return v___x_81_;
}
case 11:
{
lean_object* v_t_82_; lean_object* v_p_83_; lean_object* v___x_84_; 
lean_dec(v_h__6_72_);
lean_dec(v_h__4_70_);
lean_dec(v_h__3_69_);
lean_dec(v_h__2_68_);
lean_dec(v_h__1_67_);
v_t_82_ = lean_ctor_get(v_x_66_, 0);
lean_inc(v_t_82_);
v_p_83_ = lean_ctor_get(v_x_66_, 1);
lean_inc(v_p_83_);
lean_dec_ref_known(v_x_66_, 2);
v___x_84_ = lean_apply_2(v_h__5_71_, v_t_82_, v_p_83_);
return v___x_84_;
}
default: 
{
lean_object* v___x_85_; 
lean_dec(v_h__5_71_);
lean_dec(v_h__4_70_);
lean_dec(v_h__3_69_);
lean_dec(v_h__2_68_);
lean_dec(v_h__1_67_);
v___x_85_ = lean_apply_6(v_h__6_72_, v_x_66_, lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0));
return v___x_85_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Init_0__TensorEngine_Programs_AttnNet_attnUse_match__1_splitter___boxed(lean_object* v_S_86_, lean_object* v_d_87_, lean_object* v_T_88_, lean_object* v_motive_89_, lean_object* v_x_90_, lean_object* v_h__1_91_, lean_object* v_h__2_92_, lean_object* v_h__3_93_, lean_object* v_h__4_94_, lean_object* v_h__5_95_, lean_object* v_h__6_96_){
_start:
{
lean_object* v_res_97_; 
v_res_97_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Init_0__TensorEngine_Programs_AttnNet_attnUse_match__1_splitter(v_S_86_, v_d_87_, v_T_88_, v_motive_89_, v_x_90_, v_h__1_91_, v_h__2_92_, v_h__3_93_, v_h__4_94_, v_h__5_95_, v_h__6_96_);
lean_dec(v_T_88_);
lean_dec(v_d_87_);
lean_dec(v_S_86_);
return v_res_97_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Exec3(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Init(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Exec3(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
