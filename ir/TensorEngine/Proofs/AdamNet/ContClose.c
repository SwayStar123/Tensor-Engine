// Lean compiler output
// Module: TensorEngine.Proofs.AdamNet.ContClose
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AdamNet.Close public import TensorEngine.Proofs.AdamNet.ContRows public import TensorEngine.Proofs.AdamNet.Own public import TensorEngine.Proofs.StableDegree.Domination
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_K___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_326038627____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1259013419____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_instDecidableEqNat___boxed(lean_object*, lean_object*);
lean_object* lp_mathlib_Function_update___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_rdLr___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_rdLr___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_rdLr(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_rdLr___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_putLr___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_putLr___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_putLr(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_putLr___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_rdLr___redArg(lean_object* v_inst_1_, lean_object* v_inst_2_, lean_object* v_T_3_, lean_object* v_00_u039b_4_, lean_object* v_z_5_){
_start:
{
lean_object* v___f_6_; lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___f_9_; lean_object* v___f_10_; 
lean_inc(v_00_u039b_4_);
v___f_6_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_6_, 0, v_00_u039b_4_);
v___x_7_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_K___redArg(v_inst_1_, v_inst_2_, v_T_3_);
v___x_8_ = lean_apply_1(v_z_5_, v___x_7_);
v___f_9_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_326038627____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_9_, 0, v_00_u039b_4_);
lean_closure_set(v___f_9_, 1, v___x_8_);
v___f_10_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1259013419____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_10_, 0, v___f_6_);
lean_closure_set(v___f_10_, 1, v___f_9_);
return v___f_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_rdLr___redArg___boxed(lean_object* v_inst_11_, lean_object* v_inst_12_, lean_object* v_T_13_, lean_object* v_00_u039b_14_, lean_object* v_z_15_){
_start:
{
lean_object* v_res_16_; 
v_res_16_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_rdLr___redArg(v_inst_11_, v_inst_12_, v_T_13_, v_00_u039b_14_, v_z_15_);
lean_dec(v_T_13_);
lean_dec(v_inst_12_);
lean_dec(v_inst_11_);
return v_res_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_rdLr(lean_object* v_Tag_17_, lean_object* v_Mat_18_, lean_object* v_Vec_19_, lean_object* v_inst_20_, lean_object* v_inst_21_, lean_object* v_net_22_, lean_object* v_T_23_, lean_object* v_00_u039b_24_, lean_object* v_z_25_){
_start:
{
lean_object* v___x_26_; 
v___x_26_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_rdLr___redArg(v_inst_20_, v_inst_21_, v_T_23_, v_00_u039b_24_, v_z_25_);
return v___x_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_rdLr___boxed(lean_object* v_Tag_27_, lean_object* v_Mat_28_, lean_object* v_Vec_29_, lean_object* v_inst_30_, lean_object* v_inst_31_, lean_object* v_net_32_, lean_object* v_T_33_, lean_object* v_00_u039b_34_, lean_object* v_z_35_){
_start:
{
lean_object* v_res_36_; 
v_res_36_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_rdLr(v_Tag_27_, v_Mat_28_, v_Vec_29_, v_inst_30_, v_inst_31_, v_net_32_, v_T_33_, v_00_u039b_34_, v_z_35_);
lean_dec(v_T_33_);
lean_dec_ref(v_net_32_);
lean_dec(v_inst_31_);
lean_dec(v_inst_30_);
return v_res_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_putLr___redArg(lean_object* v_inst_37_, lean_object* v_inst_38_, lean_object* v_T_39_, lean_object* v_c_40_, lean_object* v_z_41_, lean_object* v_a_42_){
_start:
{
lean_object* v___x_43_; lean_object* v___x_44_; lean_object* v___x_45_; 
v___x_43_ = lean_alloc_closure((void*)(l_instDecidableEqNat___boxed), 2, 0);
v___x_44_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_K___redArg(v_inst_37_, v_inst_38_, v_T_39_);
v___x_45_ = lp_mathlib_Function_update___redArg(v___x_43_, v_z_41_, v___x_44_, v_c_40_, v_a_42_);
return v___x_45_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_putLr___redArg___boxed(lean_object* v_inst_46_, lean_object* v_inst_47_, lean_object* v_T_48_, lean_object* v_c_49_, lean_object* v_z_50_, lean_object* v_a_51_){
_start:
{
lean_object* v_res_52_; 
v_res_52_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_putLr___redArg(v_inst_46_, v_inst_47_, v_T_48_, v_c_49_, v_z_50_, v_a_51_);
lean_dec(v_c_49_);
lean_dec(v_T_48_);
lean_dec(v_inst_47_);
lean_dec(v_inst_46_);
return v_res_52_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_putLr(lean_object* v_Tag_53_, lean_object* v_Mat_54_, lean_object* v_Vec_55_, lean_object* v_inst_56_, lean_object* v_inst_57_, lean_object* v_net_58_, lean_object* v_T_59_, lean_object* v_c_60_, lean_object* v_z_61_, lean_object* v_a_62_){
_start:
{
lean_object* v___x_63_; 
v___x_63_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_putLr___redArg(v_inst_56_, v_inst_57_, v_T_59_, v_c_60_, v_z_61_, v_a_62_);
return v___x_63_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_putLr___boxed(lean_object* v_Tag_64_, lean_object* v_Mat_65_, lean_object* v_Vec_66_, lean_object* v_inst_67_, lean_object* v_inst_68_, lean_object* v_net_69_, lean_object* v_T_70_, lean_object* v_c_71_, lean_object* v_z_72_, lean_object* v_a_73_){
_start:
{
lean_object* v_res_74_; 
v_res_74_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_putLr(v_Tag_64_, v_Mat_65_, v_Vec_66_, v_inst_67_, v_inst_68_, v_net_69_, v_T_70_, v_c_71_, v_z_72_, v_a_73_);
lean_dec(v_c_71_);
lean_dec(v_T_70_);
lean_dec_ref(v_net_69_);
lean_dec(v_inst_68_);
lean_dec(v_inst_67_);
return v_res_74_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Close(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_ContRows(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Own(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_StableDegree_Domination(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_ContClose(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Close(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamNet_ContRows(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Own(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_StableDegree_Domination(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
