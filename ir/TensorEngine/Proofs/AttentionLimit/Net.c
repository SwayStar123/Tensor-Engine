// Lean compiler output
// Module: TensorEngine.Proofs.AttentionLimit.Net
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import TensorEngine.Ops.Attention public import TensorEngine.OpsReal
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_line___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_line___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_line___redArg___lam__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_line___redArg___lam__3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_line___redArg___lam__4(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_line___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_line(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_line___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_line___redArg___lam__0(lean_object* v_W_1_, lean_object* v_D_2_, lean_object* v_t_3_, lean_object* v_i_4_, lean_object* v_j_5_){
_start:
{
lean_object* v_WQ_6_; lean_object* v_WQ_7_; lean_object* v___x_8_; lean_object* v___x_9_; lean_object* v___f_10_; lean_object* v___f_11_; 
v_WQ_6_ = lean_ctor_get(v_W_1_, 0);
lean_inc(v_WQ_6_);
lean_dec_ref(v_W_1_);
v_WQ_7_ = lean_ctor_get(v_D_2_, 0);
lean_inc(v_WQ_7_);
lean_dec_ref(v_D_2_);
lean_inc(v_j_5_);
lean_inc(v_i_4_);
v___x_8_ = lean_apply_2(v_WQ_6_, v_i_4_, v_j_5_);
v___x_9_ = lean_apply_2(v_WQ_7_, v_i_4_, v_j_5_);
v___f_10_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_10_, 0, v_t_3_);
lean_closure_set(v___f_10_, 1, v___x_9_);
v___f_11_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_11_, 0, v___x_8_);
lean_closure_set(v___f_11_, 1, v___f_10_);
return v___f_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_line___redArg___lam__1(lean_object* v_W_12_, lean_object* v_D_13_, lean_object* v_t_14_, lean_object* v_i_15_, lean_object* v_j_16_){
_start:
{
lean_object* v_WK_17_; lean_object* v_WK_18_; lean_object* v___x_19_; lean_object* v___x_20_; lean_object* v___f_21_; lean_object* v___f_22_; 
v_WK_17_ = lean_ctor_get(v_W_12_, 1);
lean_inc(v_WK_17_);
lean_dec_ref(v_W_12_);
v_WK_18_ = lean_ctor_get(v_D_13_, 1);
lean_inc(v_WK_18_);
lean_dec_ref(v_D_13_);
lean_inc(v_j_16_);
lean_inc(v_i_15_);
v___x_19_ = lean_apply_2(v_WK_17_, v_i_15_, v_j_16_);
v___x_20_ = lean_apply_2(v_WK_18_, v_i_15_, v_j_16_);
v___f_21_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_21_, 0, v_t_14_);
lean_closure_set(v___f_21_, 1, v___x_20_);
v___f_22_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_22_, 0, v___x_19_);
lean_closure_set(v___f_22_, 1, v___f_21_);
return v___f_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_line___redArg___lam__2(lean_object* v_W_23_, lean_object* v_D_24_, lean_object* v_t_25_, lean_object* v_i_26_, lean_object* v_j_27_){
_start:
{
lean_object* v_WV_28_; lean_object* v_WV_29_; lean_object* v___x_30_; lean_object* v___x_31_; lean_object* v___f_32_; lean_object* v___f_33_; 
v_WV_28_ = lean_ctor_get(v_W_23_, 2);
lean_inc(v_WV_28_);
lean_dec_ref(v_W_23_);
v_WV_29_ = lean_ctor_get(v_D_24_, 2);
lean_inc(v_WV_29_);
lean_dec_ref(v_D_24_);
lean_inc(v_j_27_);
lean_inc(v_i_26_);
v___x_30_ = lean_apply_2(v_WV_28_, v_i_26_, v_j_27_);
v___x_31_ = lean_apply_2(v_WV_29_, v_i_26_, v_j_27_);
v___f_32_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_32_, 0, v_t_25_);
lean_closure_set(v___f_32_, 1, v___x_31_);
v___f_33_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_33_, 0, v___x_30_);
lean_closure_set(v___f_33_, 1, v___f_32_);
return v___f_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_line___redArg___lam__3(lean_object* v_W_34_, lean_object* v_D_35_, lean_object* v_t_36_, lean_object* v_i_37_, lean_object* v_j_38_){
_start:
{
lean_object* v_WO_39_; lean_object* v_WO_40_; lean_object* v___x_41_; lean_object* v___x_42_; lean_object* v___f_43_; lean_object* v___f_44_; 
v_WO_39_ = lean_ctor_get(v_W_34_, 3);
lean_inc(v_WO_39_);
lean_dec_ref(v_W_34_);
v_WO_40_ = lean_ctor_get(v_D_35_, 3);
lean_inc(v_WO_40_);
lean_dec_ref(v_D_35_);
lean_inc(v_j_38_);
lean_inc(v_i_37_);
v___x_41_ = lean_apply_2(v_WO_39_, v_i_37_, v_j_38_);
v___x_42_ = lean_apply_2(v_WO_40_, v_i_37_, v_j_38_);
v___f_43_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_43_, 0, v_t_36_);
lean_closure_set(v___f_43_, 1, v___x_42_);
v___f_44_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_44_, 0, v___x_41_);
lean_closure_set(v___f_44_, 1, v___f_43_);
return v___f_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_line___redArg___lam__4(lean_object* v_W_45_, lean_object* v_D_46_, lean_object* v_t_47_, lean_object* v_i_48_){
_start:
{
lean_object* v_v_49_; lean_object* v_v_50_; lean_object* v___x_51_; lean_object* v___x_52_; lean_object* v___f_53_; lean_object* v___f_54_; 
v_v_49_ = lean_ctor_get(v_W_45_, 4);
lean_inc(v_v_49_);
lean_dec_ref(v_W_45_);
v_v_50_ = lean_ctor_get(v_D_46_, 4);
lean_inc(v_v_50_);
lean_dec_ref(v_D_46_);
lean_inc(v_i_48_);
v___x_51_ = lean_apply_1(v_v_49_, v_i_48_);
v___x_52_ = lean_apply_1(v_v_50_, v_i_48_);
v___f_53_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_53_, 0, v_t_47_);
lean_closure_set(v___f_53_, 1, v___x_52_);
v___f_54_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_54_, 0, v___x_51_);
lean_closure_set(v___f_54_, 1, v___f_53_);
return v___f_54_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_line___redArg(lean_object* v_W_55_, lean_object* v_D_56_, lean_object* v_t_57_){
_start:
{
lean_object* v___f_58_; lean_object* v___f_59_; lean_object* v___f_60_; lean_object* v___f_61_; lean_object* v___f_62_; lean_object* v___x_63_; 
lean_inc_n(v_t_57_, 4);
lean_inc_ref_n(v_D_56_, 4);
lean_inc_ref_n(v_W_55_, 4);
v___f_58_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_line___redArg___lam__0), 5, 3);
lean_closure_set(v___f_58_, 0, v_W_55_);
lean_closure_set(v___f_58_, 1, v_D_56_);
lean_closure_set(v___f_58_, 2, v_t_57_);
v___f_59_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_line___redArg___lam__1), 5, 3);
lean_closure_set(v___f_59_, 0, v_W_55_);
lean_closure_set(v___f_59_, 1, v_D_56_);
lean_closure_set(v___f_59_, 2, v_t_57_);
v___f_60_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_line___redArg___lam__2), 5, 3);
lean_closure_set(v___f_60_, 0, v_W_55_);
lean_closure_set(v___f_60_, 1, v_D_56_);
lean_closure_set(v___f_60_, 2, v_t_57_);
v___f_61_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_line___redArg___lam__3), 5, 3);
lean_closure_set(v___f_61_, 0, v_W_55_);
lean_closure_set(v___f_61_, 1, v_D_56_);
lean_closure_set(v___f_61_, 2, v_t_57_);
v___f_62_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_line___redArg___lam__4), 4, 3);
lean_closure_set(v___f_62_, 0, v_W_55_);
lean_closure_set(v___f_62_, 1, v_D_56_);
lean_closure_set(v___f_62_, 2, v_t_57_);
v___x_63_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_63_, 0, v___f_58_);
lean_ctor_set(v___x_63_, 1, v___f_59_);
lean_ctor_set(v___x_63_, 2, v___f_60_);
lean_ctor_set(v___x_63_, 3, v___f_61_);
lean_ctor_set(v___x_63_, 4, v___f_62_);
return v___x_63_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_line(lean_object* v_n_64_, lean_object* v_W_65_, lean_object* v_D_66_, lean_object* v_t_67_){
_start:
{
lean_object* v___x_68_; 
v___x_68_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_line___redArg(v_W_65_, v_D_66_, v_t_67_);
return v___x_68_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_line___boxed(lean_object* v_n_69_, lean_object* v_W_70_, lean_object* v_D_71_, lean_object* v_t_72_){
_start:
{
lean_object* v_res_73_; 
v_res_73_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_line(v_n_69_, v_W_70_, v_D_71_, v_t_72_);
lean_dec(v_n_69_);
return v_res_73_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops_Attention(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_OpsReal(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Net(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Analysis_Real_Sqrt(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Ops_Attention(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_OpsReal(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
