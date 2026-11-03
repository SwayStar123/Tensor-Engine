// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Univ.Layered.Nets
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.Univ.Backprop.Defs public import TensorEngine.Proofs.Programs.Univ.Layered.Defs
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
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lean_nat_div(lean_object*, lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_rd(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* l_List_range(lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_netPos(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_netPos___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_netMat___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_netMat___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_netMat(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_netMat___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_embed___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_embed___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_embed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_batchMlpPhi(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_batchMlpPhi___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_streamPhi___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_streamPhi___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_streamPhi(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_netPos(lean_object* v_d_1_, lean_object* v_B_2_, lean_object* v_k_3_){
_start:
{
uint8_t v___x_4_; 
v___x_4_ = lean_nat_dec_lt(v_k_3_, v_d_1_);
if (v___x_4_ == 0)
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; 
v___x_5_ = lean_nat_sub(v_k_3_, v_d_1_);
v___x_6_ = lean_nat_div(v___x_5_, v_B_2_);
lean_dec(v___x_5_);
v___x_7_ = lean_nat_add(v_d_1_, v___x_6_);
lean_dec(v___x_6_);
return v___x_7_;
}
else
{
lean_inc(v_k_3_);
return v_k_3_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_netPos___boxed(lean_object* v_d_8_, lean_object* v_B_9_, lean_object* v_k_10_){
_start:
{
lean_object* v_res_11_; 
v_res_11_ = lp_TensorEngine_TensorEngine_Programs_Univ_netPos(v_d_8_, v_B_9_, v_k_10_);
lean_dec(v_k_10_);
lean_dec(v_B_9_);
lean_dec(v_d_8_);
return v_res_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_netMat___redArg(lean_object* v_d_12_, lean_object* v_L_13_, lean_object* v_B_14_, lean_object* v_k_15_){
_start:
{
lean_object* v___x_16_; lean_object* v___x_17_; lean_object* v___x_18_; 
v___x_16_ = lean_nat_add(v_d_12_, v_L_13_);
v___x_17_ = lp_TensorEngine_TensorEngine_Programs_Univ_netPos(v_d_12_, v_B_14_, v_k_15_);
v___x_18_ = lean_nat_mod(v___x_17_, v___x_16_);
lean_dec(v___x_16_);
lean_dec(v___x_17_);
return v___x_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_netMat___redArg___boxed(lean_object* v_d_19_, lean_object* v_L_20_, lean_object* v_B_21_, lean_object* v_k_22_){
_start:
{
lean_object* v_res_23_; 
v_res_23_ = lp_TensorEngine_TensorEngine_Programs_Univ_netMat___redArg(v_d_19_, v_L_20_, v_B_21_, v_k_22_);
lean_dec(v_k_22_);
lean_dec(v_B_21_);
lean_dec(v_L_20_);
lean_dec(v_d_19_);
return v_res_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_netMat(lean_object* v_d_24_, lean_object* v_L_25_, lean_object* v_B_26_, lean_object* v_inst_27_, lean_object* v_k_28_){
_start:
{
lean_object* v___x_29_; 
v___x_29_ = lp_TensorEngine_TensorEngine_Programs_Univ_netMat___redArg(v_d_24_, v_L_25_, v_B_26_, v_k_28_);
return v___x_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_netMat___boxed(lean_object* v_d_30_, lean_object* v_L_31_, lean_object* v_B_32_, lean_object* v_inst_33_, lean_object* v_k_34_){
_start:
{
lean_object* v_res_35_; 
v_res_35_ = lp_TensorEngine_TensorEngine_Programs_Univ_netMat(v_d_30_, v_L_31_, v_B_32_, v_inst_33_, v_k_34_);
lean_dec(v_k_34_);
lean_dec(v_B_32_);
lean_dec(v_L_31_);
lean_dec(v_d_30_);
return v_res_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_embed___lam__0(lean_object* v_x_36_, lean_object* v_k_37_, lean_object* v_u_38_, lean_object* v_j_39_){
_start:
{
lean_object* v___x_40_; lean_object* v___x_41_; lean_object* v___f_42_; 
lean_inc(v_j_39_);
v___x_40_ = lean_apply_1(v_x_36_, v_j_39_);
v___x_41_ = lp_TensorEngine_TensorEngine_Programs_Univ_rd(v_k_37_, v_u_38_, v_j_39_);
v___f_42_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_42_, 0, v___x_40_);
lean_closure_set(v___f_42_, 1, v___x_41_);
return v___f_42_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_embed___lam__0___boxed(lean_object* v_x_43_, lean_object* v_k_44_, lean_object* v_u_45_, lean_object* v_j_46_){
_start:
{
lean_object* v_res_47_; 
v_res_47_ = lp_TensorEngine_TensorEngine_Programs_Univ_embed___lam__0(v_x_43_, v_k_44_, v_u_45_, v_j_46_);
lean_dec(v_k_44_);
return v_res_47_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_embed(lean_object* v_d_48_, lean_object* v_x_49_, lean_object* v_k_50_, lean_object* v_u_51_){
_start:
{
lean_object* v___f_52_; lean_object* v___x_53_; lean_object* v___x_54_; 
v___f_52_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Univ_embed___lam__0___boxed), 4, 3);
lean_closure_set(v___f_52_, 0, v_x_49_);
lean_closure_set(v___f_52_, 1, v_k_50_);
lean_closure_set(v___f_52_, 2, v_u_51_);
v___x_53_ = l_List_finRange(v_d_48_);
v___x_54_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_53_, v___f_52_);
return v___x_54_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_batchMlpPhi(lean_object* v_d_55_, lean_object* v_B_56_, lean_object* v_x_57_, lean_object* v_act_58_, lean_object* v_k_59_, lean_object* v_u_60_){
_start:
{
uint8_t v___x_61_; 
v___x_61_ = lean_nat_dec_lt(v_k_59_, v_d_55_);
if (v___x_61_ == 0)
{
lean_object* v___x_62_; uint8_t v___x_63_; 
v___x_62_ = lean_nat_sub(v_k_59_, v_d_55_);
v___x_63_ = lean_nat_dec_lt(v___x_62_, v_B_56_);
if (v___x_63_ == 0)
{
lean_object* v___x_64_; lean_object* v___x_65_; lean_object* v___x_66_; 
lean_dec(v___x_62_);
lean_dec(v_x_57_);
lean_dec(v_d_55_);
v___x_64_ = lean_nat_sub(v_k_59_, v_B_56_);
v___x_65_ = lp_TensorEngine_TensorEngine_Programs_Univ_rd(v_k_59_, v_u_60_, v___x_64_);
lean_dec(v_k_59_);
v___x_66_ = lean_apply_1(v_act_58_, v___x_65_);
return v___x_66_;
}
else
{
lean_object* v___x_67_; lean_object* v___x_68_; lean_object* v___x_69_; 
v___x_67_ = lean_apply_1(v_x_57_, v___x_62_);
v___x_68_ = lp_TensorEngine_TensorEngine_Programs_Univ_embed(v_d_55_, v___x_67_, v_k_59_, v_u_60_);
v___x_69_ = lean_apply_1(v_act_58_, v___x_68_);
return v___x_69_;
}
}
else
{
lean_object* v___x_70_; 
lean_dec(v_u_60_);
lean_dec(v_k_59_);
lean_dec(v_act_58_);
lean_dec(v_x_57_);
lean_dec(v_d_55_);
v___x_70_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_70_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_batchMlpPhi___boxed(lean_object* v_d_71_, lean_object* v_B_72_, lean_object* v_x_73_, lean_object* v_act_74_, lean_object* v_k_75_, lean_object* v_u_76_){
_start:
{
lean_object* v_res_77_; 
v_res_77_ = lp_TensorEngine_TensorEngine_Programs_Univ_batchMlpPhi(v_d_71_, v_B_72_, v_x_73_, v_act_74_, v_k_75_, v_u_76_);
lean_dec(v_B_72_);
return v_res_77_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_streamPhi___lam__0(lean_object* v_B_78_, lean_object* v_d_79_, lean_object* v___x_80_, lean_object* v_k_81_, lean_object* v_u_82_, lean_object* v_act_83_, lean_object* v_l_84_){
_start:
{
lean_object* v___x_85_; lean_object* v___x_86_; lean_object* v___x_87_; lean_object* v___x_88_; lean_object* v___x_89_; 
v___x_85_ = lean_nat_mul(v_l_84_, v_B_78_);
v___x_86_ = lean_nat_add(v_d_79_, v___x_85_);
lean_dec(v___x_85_);
v___x_87_ = lean_nat_add(v___x_86_, v___x_80_);
lean_dec(v___x_86_);
v___x_88_ = lp_TensorEngine_TensorEngine_Programs_Univ_rd(v_k_81_, v_u_82_, v___x_87_);
v___x_89_ = lean_apply_1(v_act_83_, v___x_88_);
return v___x_89_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_streamPhi___lam__0___boxed(lean_object* v_B_90_, lean_object* v_d_91_, lean_object* v___x_92_, lean_object* v_k_93_, lean_object* v_u_94_, lean_object* v_act_95_, lean_object* v_l_96_){
_start:
{
lean_object* v_res_97_; 
v_res_97_ = lp_TensorEngine_TensorEngine_Programs_Univ_streamPhi___lam__0(v_B_90_, v_d_91_, v___x_92_, v_k_93_, v_u_94_, v_act_95_, v_l_96_);
lean_dec(v_l_96_);
lean_dec(v_k_93_);
lean_dec(v___x_92_);
lean_dec(v_d_91_);
lean_dec(v_B_90_);
return v_res_97_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_streamPhi(lean_object* v_d_98_, lean_object* v_B_99_, lean_object* v_x_100_, lean_object* v_act_101_, lean_object* v_k_102_, lean_object* v_u_103_){
_start:
{
uint8_t v___x_104_; 
v___x_104_ = lean_nat_dec_lt(v_k_102_, v_d_98_);
if (v___x_104_ == 0)
{
lean_object* v___x_105_; lean_object* v___x_106_; lean_object* v___f_107_; lean_object* v___x_108_; lean_object* v___x_109_; lean_object* v___x_110_; lean_object* v___x_111_; lean_object* v___x_112_; lean_object* v___f_113_; 
v___x_105_ = lean_nat_sub(v_k_102_, v_d_98_);
v___x_106_ = lean_nat_mod(v___x_105_, v_B_99_);
lean_inc(v_u_103_);
lean_inc(v_k_102_);
lean_inc(v___x_106_);
lean_inc(v_d_98_);
lean_inc(v_B_99_);
v___f_107_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Univ_streamPhi___lam__0___boxed), 7, 6);
lean_closure_set(v___f_107_, 0, v_B_99_);
lean_closure_set(v___f_107_, 1, v_d_98_);
lean_closure_set(v___f_107_, 2, v___x_106_);
lean_closure_set(v___f_107_, 3, v_k_102_);
lean_closure_set(v___f_107_, 4, v_u_103_);
lean_closure_set(v___f_107_, 5, v_act_101_);
v___x_108_ = lean_apply_1(v_x_100_, v___x_106_);
v___x_109_ = lp_TensorEngine_TensorEngine_Programs_Univ_embed(v_d_98_, v___x_108_, v_k_102_, v_u_103_);
v___x_110_ = lean_nat_div(v___x_105_, v_B_99_);
lean_dec(v_B_99_);
lean_dec(v___x_105_);
v___x_111_ = l_List_range(v___x_110_);
v___x_112_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_111_, v___f_107_);
v___f_113_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_113_, 0, v___x_109_);
lean_closure_set(v___f_113_, 1, v___x_112_);
return v___f_113_;
}
else
{
lean_object* v___x_114_; 
lean_dec(v_u_103_);
lean_dec(v_k_102_);
lean_dec(v_act_101_);
lean_dec(v_x_100_);
lean_dec(v_B_99_);
lean_dec(v_d_98_);
v___x_114_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_114_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Backprop_Defs(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Layered_Defs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Layered_Nets(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Backprop_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Layered_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
