// Lean compiler output
// Module: TensorEngine.Proofs.AdamNet.Exec
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AdamNet.Defs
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
lean_object* lp_mathlib_finProdFinEquiv___redArg(lean_object*);
lean_object* l_List_lengthTR___redArg(lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Exec_0__TensorEngine_Programs_AdamNet_Net_run_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Exec_0__TensorEngine_Programs_AdamNet_Net_run_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Exec_0__TensorEngine_Programs_AdamNet_Net_run_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Exec_0__TensorEngine_Programs_AdamNet_Net_run_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_slot___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_slot___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_slot(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_slot___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_K___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_K___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_K(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_K___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_fbR___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_fbR___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_fbR(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_fbR___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momR___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momR___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momR(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momR___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_oP___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_oP(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_oP___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_iA___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_iA(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_iA___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_iB(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_iB___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_iC(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_iC___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_nMat___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_nMat___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_nMat(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_nMat___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_freshIdx___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_freshIdx___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_freshIdx(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_freshIdx___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Exec_0__TensorEngine_Programs_AdamNet_Net_run_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_){
_start:
{
lean_object* v_zero_4_; uint8_t v_isZero_5_; 
v_zero_4_ = lean_unsigned_to_nat(0u);
v_isZero_5_ = lean_nat_dec_eq(v_x_1_, v_zero_4_);
if (v_isZero_5_ == 1)
{
lean_object* v___x_6_; lean_object* v___x_7_; 
lean_dec(v_h__2_3_);
v___x_6_ = lean_box(0);
v___x_7_ = lean_apply_1(v_h__1_2_, v___x_6_);
return v___x_7_;
}
else
{
lean_object* v_one_8_; lean_object* v_n_9_; lean_object* v___x_10_; 
lean_dec(v_h__1_2_);
v_one_8_ = lean_unsigned_to_nat(1u);
v_n_9_ = lean_nat_sub(v_x_1_, v_one_8_);
v___x_10_ = lean_apply_1(v_h__2_3_, v_n_9_);
return v___x_10_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Exec_0__TensorEngine_Programs_AdamNet_Net_run_match__1_splitter___redArg___boxed(lean_object* v_x_11_, lean_object* v_h__1_12_, lean_object* v_h__2_13_){
_start:
{
lean_object* v_res_14_; 
v_res_14_ = lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Exec_0__TensorEngine_Programs_AdamNet_Net_run_match__1_splitter___redArg(v_x_11_, v_h__1_12_, v_h__2_13_);
lean_dec(v_x_11_);
return v_res_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Exec_0__TensorEngine_Programs_AdamNet_Net_run_match__1_splitter(lean_object* v_motive_15_, lean_object* v_x_16_, lean_object* v_h__1_17_, lean_object* v_h__2_18_){
_start:
{
lean_object* v_zero_19_; uint8_t v_isZero_20_; 
v_zero_19_ = lean_unsigned_to_nat(0u);
v_isZero_20_ = lean_nat_dec_eq(v_x_16_, v_zero_19_);
if (v_isZero_20_ == 1)
{
lean_object* v___x_21_; lean_object* v___x_22_; 
lean_dec(v_h__2_18_);
v___x_21_ = lean_box(0);
v___x_22_ = lean_apply_1(v_h__1_17_, v___x_21_);
return v___x_22_;
}
else
{
lean_object* v_one_23_; lean_object* v_n_24_; lean_object* v___x_25_; 
lean_dec(v_h__1_17_);
v_one_23_ = lean_unsigned_to_nat(1u);
v_n_24_ = lean_nat_sub(v_x_16_, v_one_23_);
v___x_25_ = lean_apply_1(v_h__2_18_, v_n_24_);
return v___x_25_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Exec_0__TensorEngine_Programs_AdamNet_Net_run_match__1_splitter___boxed(lean_object* v_motive_26_, lean_object* v_x_27_, lean_object* v_h__1_28_, lean_object* v_h__2_29_){
_start:
{
lean_object* v_res_30_; 
v_res_30_ = lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Exec_0__TensorEngine_Programs_AdamNet_Net_run_match__1_splitter(v_motive_26_, v_x_27_, v_h__1_28_, v_h__2_29_);
lean_dec(v_x_27_);
return v_res_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_slot___redArg(lean_object* v_inst_31_, lean_object* v_net_32_, lean_object* v_inst_33_, lean_object* v_a_34_, lean_object* v_t_35_){
_start:
{
lean_object* v_N_36_; lean_object* v_idx_37_; lean_object* v___x_38_; lean_object* v___x_39_; lean_object* v___x_40_; lean_object* v___x_41_; lean_object* v___x_42_; lean_object* v___x_43_; 
v_N_36_ = lean_ctor_get(v_net_32_, 0);
lean_inc_ref(v_N_36_);
lean_dec_ref(v_net_32_);
v_idx_37_ = lean_ctor_get(v_N_36_, 0);
lean_inc_ref(v_idx_37_);
lean_dec_ref(v_N_36_);
v___x_38_ = l_List_lengthTR___redArg(v_inst_33_);
v___x_39_ = l_List_lengthTR___redArg(v_inst_31_);
v___x_40_ = lean_nat_mul(v_t_35_, v___x_39_);
lean_dec(v___x_39_);
v___x_41_ = lean_nat_add(v___x_38_, v___x_40_);
lean_dec(v___x_40_);
lean_dec(v___x_38_);
v___x_42_ = lean_apply_1(v_idx_37_, v_a_34_);
v___x_43_ = lean_nat_add(v___x_41_, v___x_42_);
lean_dec(v___x_42_);
lean_dec(v___x_41_);
return v___x_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_slot___redArg___boxed(lean_object* v_inst_44_, lean_object* v_net_45_, lean_object* v_inst_46_, lean_object* v_a_47_, lean_object* v_t_48_){
_start:
{
lean_object* v_res_49_; 
v_res_49_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_slot___redArg(v_inst_44_, v_net_45_, v_inst_46_, v_a_47_, v_t_48_);
lean_dec(v_t_48_);
lean_dec(v_inst_46_);
lean_dec(v_inst_44_);
return v_res_49_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_slot(lean_object* v_Tag_50_, lean_object* v_Mat_51_, lean_object* v_Vec_52_, lean_object* v_inst_53_, lean_object* v_net_54_, lean_object* v_inst_55_, lean_object* v_a_56_, lean_object* v_t_57_){
_start:
{
lean_object* v___x_58_; 
v___x_58_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_slot___redArg(v_inst_53_, v_net_54_, v_inst_55_, v_a_56_, v_t_57_);
return v___x_58_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_slot___boxed(lean_object* v_Tag_59_, lean_object* v_Mat_60_, lean_object* v_Vec_61_, lean_object* v_inst_62_, lean_object* v_net_63_, lean_object* v_inst_64_, lean_object* v_a_65_, lean_object* v_t_66_){
_start:
{
lean_object* v_res_67_; 
v_res_67_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_slot(v_Tag_59_, v_Mat_60_, v_Vec_61_, v_inst_62_, v_net_63_, v_inst_64_, v_a_65_, v_t_66_);
lean_dec(v_t_66_);
lean_dec(v_inst_64_);
lean_dec(v_inst_62_);
return v_res_67_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_K___redArg(lean_object* v_inst_68_, lean_object* v_inst_69_, lean_object* v_T_70_){
_start:
{
lean_object* v___x_71_; lean_object* v___x_72_; lean_object* v___x_73_; lean_object* v___x_74_; lean_object* v___x_75_; lean_object* v___x_76_; 
v___x_71_ = l_List_lengthTR___redArg(v_inst_69_);
v___x_72_ = lean_unsigned_to_nat(1u);
v___x_73_ = lean_nat_add(v_T_70_, v___x_72_);
v___x_74_ = l_List_lengthTR___redArg(v_inst_68_);
v___x_75_ = lean_nat_mul(v___x_73_, v___x_74_);
lean_dec(v___x_74_);
lean_dec(v___x_73_);
v___x_76_ = lean_nat_add(v___x_71_, v___x_75_);
lean_dec(v___x_75_);
lean_dec(v___x_71_);
return v___x_76_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_K___redArg___boxed(lean_object* v_inst_77_, lean_object* v_inst_78_, lean_object* v_T_79_){
_start:
{
lean_object* v_res_80_; 
v_res_80_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_K___redArg(v_inst_77_, v_inst_78_, v_T_79_);
lean_dec(v_T_79_);
lean_dec(v_inst_78_);
lean_dec(v_inst_77_);
return v_res_80_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_K(lean_object* v_Tag_81_, lean_object* v_Mat_82_, lean_object* v_Vec_83_, lean_object* v_inst_84_, lean_object* v_inst_85_, lean_object* v_x_86_, lean_object* v_T_87_){
_start:
{
lean_object* v___x_88_; 
v___x_88_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_K___redArg(v_inst_84_, v_inst_85_, v_T_87_);
return v___x_88_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_K___boxed(lean_object* v_Tag_89_, lean_object* v_Mat_90_, lean_object* v_Vec_91_, lean_object* v_inst_92_, lean_object* v_inst_93_, lean_object* v_x_94_, lean_object* v_T_95_){
_start:
{
lean_object* v_res_96_; 
v_res_96_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_K(v_Tag_89_, v_Mat_90_, v_Vec_91_, v_inst_92_, v_inst_93_, v_x_94_, v_T_95_);
lean_dec(v_T_95_);
lean_dec_ref(v_x_94_);
lean_dec(v_inst_93_);
lean_dec(v_inst_92_);
return v_res_96_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_fbR___redArg(lean_object* v_inst_97_, lean_object* v_net_98_, lean_object* v_inst_99_, lean_object* v_u_100_, lean_object* v_z_101_, lean_object* v_t_102_, lean_object* v_b_103_){
_start:
{
lean_object* v_ins_104_; lean_object* v_mlr_105_; lean_object* v_k_107_; lean_object* v___x_115_; 
v_ins_104_ = lean_ctor_get(v_net_98_, 1);
v_mlr_105_ = lean_ctor_get(v_net_98_, 7);
lean_inc(v_mlr_105_);
lean_inc_ref(v_ins_104_);
lean_inc(v_b_103_);
v___x_115_ = lean_apply_1(v_ins_104_, v_b_103_);
switch(lean_obj_tag(v___x_115_))
{
case 0:
{
lean_object* v_k_116_; 
v_k_116_ = lean_ctor_get(v___x_115_, 0);
lean_inc(v_k_116_);
lean_dec_ref_known(v___x_115_, 2);
v_k_107_ = v_k_116_;
goto v___jp_106_;
}
case 1:
{
lean_object* v_k_117_; 
v_k_117_ = lean_ctor_get(v___x_115_, 0);
lean_inc(v_k_117_);
lean_dec_ref_known(v___x_115_, 2);
v_k_107_ = v_k_117_;
goto v___jp_106_;
}
default: 
{
lean_object* v___x_118_; 
lean_dec_ref(v___x_115_);
lean_dec(v_mlr_105_);
lean_dec(v_b_103_);
lean_dec(v_z_101_);
lean_dec(v_u_100_);
lean_dec_ref(v_net_98_);
v___x_118_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_118_;
}
}
v___jp_106_:
{
lean_object* v___x_108_; lean_object* v___x_109_; lean_object* v___x_110_; lean_object* v___x_111_; lean_object* v___f_112_; lean_object* v___f_113_; lean_object* v___f_114_; 
v___x_108_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_slot___redArg(v_inst_97_, v_net_98_, v_inst_99_, v_b_103_, v_t_102_);
lean_inc(v___x_108_);
v___x_109_ = lean_apply_1(v_u_100_, v___x_108_);
v___x_110_ = lean_apply_1(v_mlr_105_, v_k_107_);
v___x_111_ = lean_apply_1(v_z_101_, v___x_108_);
v___f_112_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_112_, 0, v___x_110_);
lean_closure_set(v___f_112_, 1, v___x_111_);
v___f_113_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_113_, 0, v___f_112_);
v___f_114_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_114_, 0, v___x_109_);
lean_closure_set(v___f_114_, 1, v___f_113_);
return v___f_114_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_fbR___redArg___boxed(lean_object* v_inst_119_, lean_object* v_net_120_, lean_object* v_inst_121_, lean_object* v_u_122_, lean_object* v_z_123_, lean_object* v_t_124_, lean_object* v_b_125_){
_start:
{
lean_object* v_res_126_; 
v_res_126_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_fbR___redArg(v_inst_119_, v_net_120_, v_inst_121_, v_u_122_, v_z_123_, v_t_124_, v_b_125_);
lean_dec(v_t_124_);
lean_dec(v_inst_121_);
lean_dec(v_inst_119_);
return v_res_126_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_fbR(lean_object* v_Tag_127_, lean_object* v_Mat_128_, lean_object* v_Vec_129_, lean_object* v_inst_130_, lean_object* v_net_131_, lean_object* v_inst_132_, lean_object* v_u_133_, lean_object* v_z_134_, lean_object* v_t_135_, lean_object* v_b_136_){
_start:
{
lean_object* v___x_137_; 
v___x_137_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_fbR___redArg(v_inst_130_, v_net_131_, v_inst_132_, v_u_133_, v_z_134_, v_t_135_, v_b_136_);
return v___x_137_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_fbR___boxed(lean_object* v_Tag_138_, lean_object* v_Mat_139_, lean_object* v_Vec_140_, lean_object* v_inst_141_, lean_object* v_net_142_, lean_object* v_inst_143_, lean_object* v_u_144_, lean_object* v_z_145_, lean_object* v_t_146_, lean_object* v_b_147_){
_start:
{
lean_object* v_res_148_; 
v_res_148_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_fbR(v_Tag_138_, v_Mat_139_, v_Vec_140_, v_inst_141_, v_net_142_, v_inst_143_, v_u_144_, v_z_145_, v_t_146_, v_b_147_);
lean_dec(v_t_146_);
lean_dec(v_inst_143_);
lean_dec(v_inst_141_);
return v_res_148_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momR___redArg(lean_object* v_inst_149_, lean_object* v_net_150_, lean_object* v_inst_151_, lean_object* v_z_152_, lean_object* v_t_153_, lean_object* v_b_154_){
_start:
{
lean_object* v_ins_155_; lean_object* v___x_156_; 
v_ins_155_ = lean_ctor_get(v_net_150_, 1);
lean_inc_ref(v_ins_155_);
lean_inc(v_b_154_);
v___x_156_ = lean_apply_1(v_ins_155_, v_b_154_);
if (lean_obj_tag(v___x_156_) == 3)
{
lean_object* v___x_157_; lean_object* v___x_158_; 
lean_dec_ref_known(v___x_156_, 2);
v___x_157_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_slot___redArg(v_inst_149_, v_net_150_, v_inst_151_, v_b_154_, v_t_153_);
v___x_158_ = lean_apply_1(v_z_152_, v___x_157_);
return v___x_158_;
}
else
{
lean_object* v___x_159_; 
lean_dec_ref(v___x_156_);
lean_dec(v_b_154_);
lean_dec(v_z_152_);
lean_dec_ref(v_net_150_);
v___x_159_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_159_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momR___redArg___boxed(lean_object* v_inst_160_, lean_object* v_net_161_, lean_object* v_inst_162_, lean_object* v_z_163_, lean_object* v_t_164_, lean_object* v_b_165_){
_start:
{
lean_object* v_res_166_; 
v_res_166_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momR___redArg(v_inst_160_, v_net_161_, v_inst_162_, v_z_163_, v_t_164_, v_b_165_);
lean_dec(v_t_164_);
lean_dec(v_inst_162_);
lean_dec(v_inst_160_);
return v_res_166_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momR(lean_object* v_Tag_167_, lean_object* v_Mat_168_, lean_object* v_Vec_169_, lean_object* v_inst_170_, lean_object* v_net_171_, lean_object* v_inst_172_, lean_object* v_z_173_, lean_object* v_t_174_, lean_object* v_b_175_){
_start:
{
lean_object* v___x_176_; 
v___x_176_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momR___redArg(v_inst_170_, v_net_171_, v_inst_172_, v_z_173_, v_t_174_, v_b_175_);
return v___x_176_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momR___boxed(lean_object* v_Tag_177_, lean_object* v_Mat_178_, lean_object* v_Vec_179_, lean_object* v_inst_180_, lean_object* v_net_181_, lean_object* v_inst_182_, lean_object* v_z_183_, lean_object* v_t_184_, lean_object* v_b_185_){
_start:
{
lean_object* v_res_186_; 
v_res_186_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momR(v_Tag_177_, v_Mat_178_, v_Vec_179_, v_inst_180_, v_net_181_, v_inst_182_, v_z_183_, v_t_184_, v_b_185_);
lean_dec(v_t_184_);
lean_dec(v_inst_182_);
lean_dec(v_inst_180_);
return v_res_186_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_oP___redArg(lean_object* v_net_187_, lean_object* v_k_188_){
_start:
{
lean_object* v_mgrad_189_; lean_object* v___x_190_; lean_object* v_P_191_; 
v_mgrad_189_ = lean_ctor_get(v_net_187_, 2);
lean_inc_ref(v_mgrad_189_);
lean_dec_ref(v_net_187_);
v___x_190_ = lean_apply_1(v_mgrad_189_, v_k_188_);
v_P_191_ = lean_ctor_get(v___x_190_, 0);
lean_inc(v_P_191_);
lean_dec_ref(v___x_190_);
return v_P_191_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_oP(lean_object* v_Tag_192_, lean_object* v_Mat_193_, lean_object* v_Vec_194_, lean_object* v_inst_195_, lean_object* v_net_196_, lean_object* v_k_197_){
_start:
{
lean_object* v_mgrad_198_; lean_object* v___x_199_; lean_object* v_P_200_; 
v_mgrad_198_ = lean_ctor_get(v_net_196_, 2);
lean_inc_ref(v_mgrad_198_);
lean_dec_ref(v_net_196_);
v___x_199_ = lean_apply_1(v_mgrad_198_, v_k_197_);
v_P_200_ = lean_ctor_get(v___x_199_, 0);
lean_inc(v_P_200_);
lean_dec_ref(v___x_199_);
return v_P_200_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_oP___boxed(lean_object* v_Tag_201_, lean_object* v_Mat_202_, lean_object* v_Vec_203_, lean_object* v_inst_204_, lean_object* v_net_205_, lean_object* v_k_206_){
_start:
{
lean_object* v_res_207_; 
v_res_207_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_oP(v_Tag_201_, v_Mat_202_, v_Vec_203_, v_inst_204_, v_net_205_, v_k_206_);
lean_dec(v_inst_204_);
return v_res_207_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_iA___redArg(lean_object* v_P_208_, lean_object* v_r_209_, lean_object* v_p_210_){
_start:
{
lean_object* v___x_211_; lean_object* v_toFun_212_; lean_object* v___x_214_; uint8_t v_isShared_215_; uint8_t v_isSharedCheck_220_; 
v___x_211_ = lp_mathlib_finProdFinEquiv___redArg(v_P_208_);
v_toFun_212_ = lean_ctor_get(v___x_211_, 0);
v_isSharedCheck_220_ = !lean_is_exclusive(v___x_211_);
if (v_isSharedCheck_220_ == 0)
{
lean_object* v_unused_221_; 
v_unused_221_ = lean_ctor_get(v___x_211_, 1);
lean_dec(v_unused_221_);
v___x_214_ = v___x_211_;
v_isShared_215_ = v_isSharedCheck_220_;
goto v_resetjp_213_;
}
else
{
lean_inc(v_toFun_212_);
lean_dec(v___x_211_);
v___x_214_ = lean_box(0);
v_isShared_215_ = v_isSharedCheck_220_;
goto v_resetjp_213_;
}
v_resetjp_213_:
{
lean_object* v___x_217_; 
if (v_isShared_215_ == 0)
{
lean_ctor_set(v___x_214_, 1, v_p_210_);
lean_ctor_set(v___x_214_, 0, v_r_209_);
v___x_217_ = v___x_214_;
goto v_reusejp_216_;
}
else
{
lean_object* v_reuseFailAlloc_219_; 
v_reuseFailAlloc_219_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_219_, 0, v_r_209_);
lean_ctor_set(v_reuseFailAlloc_219_, 1, v_p_210_);
v___x_217_ = v_reuseFailAlloc_219_;
goto v_reusejp_216_;
}
v_reusejp_216_:
{
lean_object* v___x_218_; 
v___x_218_ = lean_apply_1(v_toFun_212_, v___x_217_);
return v___x_218_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_iA(lean_object* v_t_222_, lean_object* v_P_223_, lean_object* v_r_224_, lean_object* v_p_225_){
_start:
{
lean_object* v___x_226_; 
v___x_226_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_iA___redArg(v_P_223_, v_r_224_, v_p_225_);
return v___x_226_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_iA___boxed(lean_object* v_t_227_, lean_object* v_P_228_, lean_object* v_r_229_, lean_object* v_p_230_){
_start:
{
lean_object* v_res_231_; 
v_res_231_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_iA(v_t_227_, v_P_228_, v_r_229_, v_p_230_);
lean_dec(v_t_227_);
return v_res_231_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_iB(lean_object* v_t_232_, lean_object* v_P_233_, lean_object* v_r_234_, lean_object* v_p_235_){
_start:
{
lean_object* v___x_236_; lean_object* v___x_237_; lean_object* v_toFun_238_; lean_object* v___x_240_; uint8_t v_isShared_241_; uint8_t v_isSharedCheck_247_; 
v___x_236_ = lean_nat_mul(v_t_232_, v_P_233_);
v___x_237_ = lp_mathlib_finProdFinEquiv___redArg(v_P_233_);
v_toFun_238_ = lean_ctor_get(v___x_237_, 0);
v_isSharedCheck_247_ = !lean_is_exclusive(v___x_237_);
if (v_isSharedCheck_247_ == 0)
{
lean_object* v_unused_248_; 
v_unused_248_ = lean_ctor_get(v___x_237_, 1);
lean_dec(v_unused_248_);
v___x_240_ = v___x_237_;
v_isShared_241_ = v_isSharedCheck_247_;
goto v_resetjp_239_;
}
else
{
lean_inc(v_toFun_238_);
lean_dec(v___x_237_);
v___x_240_ = lean_box(0);
v_isShared_241_ = v_isSharedCheck_247_;
goto v_resetjp_239_;
}
v_resetjp_239_:
{
lean_object* v___x_243_; 
if (v_isShared_241_ == 0)
{
lean_ctor_set(v___x_240_, 1, v_p_235_);
lean_ctor_set(v___x_240_, 0, v_r_234_);
v___x_243_ = v___x_240_;
goto v_reusejp_242_;
}
else
{
lean_object* v_reuseFailAlloc_246_; 
v_reuseFailAlloc_246_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_246_, 0, v_r_234_);
lean_ctor_set(v_reuseFailAlloc_246_, 1, v_p_235_);
v___x_243_ = v_reuseFailAlloc_246_;
goto v_reusejp_242_;
}
v_reusejp_242_:
{
lean_object* v___x_244_; lean_object* v___x_245_; 
v___x_244_ = lean_apply_1(v_toFun_238_, v___x_243_);
v___x_245_ = lean_nat_add(v___x_236_, v___x_244_);
lean_dec(v___x_244_);
lean_dec(v___x_236_);
return v___x_245_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_iB___boxed(lean_object* v_t_249_, lean_object* v_P_250_, lean_object* v_r_251_, lean_object* v_p_252_){
_start:
{
lean_object* v_res_253_; 
v_res_253_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_iB(v_t_249_, v_P_250_, v_r_251_, v_p_252_);
lean_dec(v_t_249_);
return v_res_253_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_iC(lean_object* v_t_254_, lean_object* v_P_255_){
_start:
{
lean_object* v___x_256_; lean_object* v___x_257_; 
v___x_256_ = lean_nat_mul(v_t_254_, v_P_255_);
v___x_257_ = lean_nat_add(v___x_256_, v___x_256_);
lean_dec(v___x_256_);
return v___x_257_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_iC___boxed(lean_object* v_t_258_, lean_object* v_P_259_){
_start:
{
lean_object* v_res_260_; 
v_res_260_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_iC(v_t_258_, v_P_259_);
lean_dec(v_P_259_);
lean_dec(v_t_258_);
return v_res_260_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_nMat___redArg(lean_object* v_inst_261_, lean_object* v_inst_262_, lean_object* v_inst_263_, lean_object* v_T_264_){
_start:
{
lean_object* v___x_265_; lean_object* v___x_266_; lean_object* v___x_267_; lean_object* v___x_268_; lean_object* v___x_269_; 
v___x_265_ = l_List_lengthTR___redArg(v_inst_263_);
v___x_266_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_K___redArg(v_inst_261_, v_inst_262_, v_T_264_);
v___x_267_ = lean_nat_add(v___x_265_, v___x_266_);
lean_dec(v___x_266_);
lean_dec(v___x_265_);
v___x_268_ = lean_unsigned_to_nat(1u);
v___x_269_ = lean_nat_add(v___x_267_, v___x_268_);
lean_dec(v___x_267_);
return v___x_269_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_nMat___redArg___boxed(lean_object* v_inst_270_, lean_object* v_inst_271_, lean_object* v_inst_272_, lean_object* v_T_273_){
_start:
{
lean_object* v_res_274_; 
v_res_274_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_nMat___redArg(v_inst_270_, v_inst_271_, v_inst_272_, v_T_273_);
lean_dec(v_T_273_);
lean_dec(v_inst_272_);
lean_dec(v_inst_271_);
lean_dec(v_inst_270_);
return v_res_274_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_nMat(lean_object* v_Tag_275_, lean_object* v_Mat_276_, lean_object* v_Vec_277_, lean_object* v_inst_278_, lean_object* v_net_279_, lean_object* v_inst_280_, lean_object* v_inst_281_, lean_object* v_T_282_){
_start:
{
lean_object* v___x_283_; lean_object* v___x_284_; lean_object* v___x_285_; lean_object* v___x_286_; lean_object* v___x_287_; 
v___x_283_ = l_List_lengthTR___redArg(v_inst_281_);
v___x_284_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_K___redArg(v_inst_278_, v_inst_280_, v_T_282_);
v___x_285_ = lean_nat_add(v___x_283_, v___x_284_);
lean_dec(v___x_284_);
lean_dec(v___x_283_);
v___x_286_ = lean_unsigned_to_nat(1u);
v___x_287_ = lean_nat_add(v___x_285_, v___x_286_);
lean_dec(v___x_285_);
return v___x_287_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_nMat___boxed(lean_object* v_Tag_288_, lean_object* v_Mat_289_, lean_object* v_Vec_290_, lean_object* v_inst_291_, lean_object* v_net_292_, lean_object* v_inst_293_, lean_object* v_inst_294_, lean_object* v_T_295_){
_start:
{
lean_object* v_res_296_; 
v_res_296_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_nMat(v_Tag_288_, v_Mat_289_, v_Vec_290_, v_inst_291_, v_net_292_, v_inst_293_, v_inst_294_, v_T_295_);
lean_dec(v_T_295_);
lean_dec(v_inst_294_);
lean_dec(v_inst_293_);
lean_dec_ref(v_net_292_);
lean_dec(v_inst_291_);
return v_res_296_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_freshIdx___redArg(lean_object* v_inst_297_, lean_object* v_inst_298_, lean_object* v_inst_299_, lean_object* v_T_300_, lean_object* v_j_301_){
_start:
{
lean_object* v___x_302_; lean_object* v___x_303_; uint8_t v___x_304_; 
v___x_302_ = l_List_lengthTR___redArg(v_inst_299_);
v___x_303_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_K___redArg(v_inst_297_, v_inst_298_, v_T_300_);
v___x_304_ = lean_nat_dec_le(v_j_301_, v___x_303_);
if (v___x_304_ == 0)
{
lean_object* v___x_305_; 
v___x_305_ = lean_nat_add(v___x_302_, v___x_303_);
lean_dec(v___x_303_);
lean_dec(v___x_302_);
return v___x_305_;
}
else
{
lean_object* v___x_306_; 
lean_dec(v___x_303_);
v___x_306_ = lean_nat_add(v___x_302_, v_j_301_);
lean_dec(v___x_302_);
return v___x_306_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_freshIdx___redArg___boxed(lean_object* v_inst_307_, lean_object* v_inst_308_, lean_object* v_inst_309_, lean_object* v_T_310_, lean_object* v_j_311_){
_start:
{
lean_object* v_res_312_; 
v_res_312_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_freshIdx___redArg(v_inst_307_, v_inst_308_, v_inst_309_, v_T_310_, v_j_311_);
lean_dec(v_j_311_);
lean_dec(v_T_310_);
lean_dec(v_inst_309_);
lean_dec(v_inst_308_);
lean_dec(v_inst_307_);
return v_res_312_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_freshIdx(lean_object* v_Tag_313_, lean_object* v_Mat_314_, lean_object* v_Vec_315_, lean_object* v_inst_316_, lean_object* v_net_317_, lean_object* v_inst_318_, lean_object* v_inst_319_, lean_object* v_T_320_, lean_object* v_j_321_){
_start:
{
lean_object* v___x_322_; 
v___x_322_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_freshIdx___redArg(v_inst_316_, v_inst_318_, v_inst_319_, v_T_320_, v_j_321_);
return v___x_322_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_freshIdx___boxed(lean_object* v_Tag_323_, lean_object* v_Mat_324_, lean_object* v_Vec_325_, lean_object* v_inst_326_, lean_object* v_net_327_, lean_object* v_inst_328_, lean_object* v_inst_329_, lean_object* v_T_330_, lean_object* v_j_331_){
_start:
{
lean_object* v_res_332_; 
v_res_332_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_freshIdx(v_Tag_323_, v_Mat_324_, v_Vec_325_, v_inst_326_, v_net_327_, v_inst_328_, v_inst_329_, v_T_330_, v_j_331_);
lean_dec(v_j_331_);
lean_dec(v_T_330_);
lean_dec(v_inst_329_);
lean_dec(v_inst_328_);
lean_dec_ref(v_net_327_);
lean_dec(v_inst_326_);
return v_res_332_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Defs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Exec(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
