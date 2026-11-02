// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.PwBlock
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Blocks.Witness public import TensorEngine.Proofs.Programs.NonSmooth.Thm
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
lean_object* lp_mathlib_Equiv_symm___redArg(lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_sub___redArg(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_nat_div(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_outD___redArg(lean_object*, lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_inD___redArg(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMap___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_psubst___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_psubst___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_psubst(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_psubst___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_PwBlock_0__TensorEngine_Blocks_psubst_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_PwBlock_0__TensorEngine_Blocks_psubst_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_PwBlock_0__TensorEngine_Blocks_psubst_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_coordE___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_coordE___redArg___lam__1(lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_coordE___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_coordE___redArg___lam__1, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_coordE___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_coordE___redArg___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_coordE___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_coordE(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_coordE___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zeroE___lam__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zeroE___lam__0___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zeroE___lam__1(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zeroE___lam__1___boxed(lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_zeroE___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_zeroE___lam__0___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_zeroE___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_zeroE___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_zeroE___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_zeroE___lam__1___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_zeroE___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_zeroE___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Blocks_zeroE___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Blocks_zeroE___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Blocks_zeroE___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_zeroE___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_zeroE___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zeroE(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zeroE___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eE(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eE_u03c8___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eE_u03c8(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eE_u03c8___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_flatB___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_flatB(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_flatB___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_psubst___redArg(lean_object* v_x_1_, lean_object* v_x_2_){
_start:
{
switch(lean_obj_tag(v_x_1_))
{
case 0:
{
lean_object* v_j_3_; lean_object* v___x_4_; 
v_j_3_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_j_3_);
lean_dec_ref_known(v_x_1_, 1);
v___x_4_ = lean_apply_1(v_x_2_, v_j_3_);
return v___x_4_;
}
case 1:
{
lean_object* v_r_5_; lean_object* v_g_6_; lean_object* v_args_7_; lean_object* v___x_9_; uint8_t v_isShared_10_; uint8_t v_isSharedCheck_15_; 
v_r_5_ = lean_ctor_get(v_x_1_, 0);
v_g_6_ = lean_ctor_get(v_x_1_, 1);
v_args_7_ = lean_ctor_get(v_x_1_, 2);
v_isSharedCheck_15_ = !lean_is_exclusive(v_x_1_);
if (v_isSharedCheck_15_ == 0)
{
v___x_9_ = v_x_1_;
v_isShared_10_ = v_isSharedCheck_15_;
goto v_resetjp_8_;
}
else
{
lean_inc(v_args_7_);
lean_inc(v_g_6_);
lean_inc(v_r_5_);
lean_dec(v_x_1_);
v___x_9_ = lean_box(0);
v_isShared_10_ = v_isSharedCheck_15_;
goto v_resetjp_8_;
}
v_resetjp_8_:
{
lean_object* v___f_11_; lean_object* v___x_13_; 
v___f_11_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_psubst___redArg___lam__0), 3, 2);
lean_closure_set(v___f_11_, 0, v_args_7_);
lean_closure_set(v___f_11_, 1, v_x_2_);
if (v_isShared_10_ == 0)
{
lean_ctor_set(v___x_9_, 2, v___f_11_);
v___x_13_ = v___x_9_;
goto v_reusejp_12_;
}
else
{
lean_object* v_reuseFailAlloc_14_; 
v_reuseFailAlloc_14_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v_reuseFailAlloc_14_, 0, v_r_5_);
lean_ctor_set(v_reuseFailAlloc_14_, 1, v_g_6_);
lean_ctor_set(v_reuseFailAlloc_14_, 2, v___f_11_);
v___x_13_ = v_reuseFailAlloc_14_;
goto v_reusejp_12_;
}
v_reusejp_12_:
{
return v___x_13_;
}
}
}
default: 
{
lean_object* v_00_u03ba_16_; lean_object* v___x_18_; uint8_t v_isShared_19_; uint8_t v_isSharedCheck_24_; 
v_00_u03ba_16_ = lean_ctor_get(v_x_1_, 0);
v_isSharedCheck_24_ = !lean_is_exclusive(v_x_1_);
if (v_isSharedCheck_24_ == 0)
{
v___x_18_ = v_x_1_;
v_isShared_19_ = v_isSharedCheck_24_;
goto v_resetjp_17_;
}
else
{
lean_inc(v_00_u03ba_16_);
lean_dec(v_x_1_);
v___x_18_ = lean_box(0);
v_isShared_19_ = v_isSharedCheck_24_;
goto v_resetjp_17_;
}
v_resetjp_17_:
{
lean_object* v___x_20_; lean_object* v___x_22_; 
v___x_20_ = lp_TensorEngine_TensorEngine_Blocks_psubst___redArg(v_00_u03ba_16_, v_x_2_);
if (v_isShared_19_ == 0)
{
lean_ctor_set(v___x_18_, 0, v___x_20_);
v___x_22_ = v___x_18_;
goto v_reusejp_21_;
}
else
{
lean_object* v_reuseFailAlloc_23_; 
v_reuseFailAlloc_23_ = lean_alloc_ctor(2, 1, 0);
lean_ctor_set(v_reuseFailAlloc_23_, 0, v___x_20_);
v___x_22_ = v_reuseFailAlloc_23_;
goto v_reusejp_21_;
}
v_reusejp_21_:
{
return v___x_22_;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_psubst___redArg___lam__0(lean_object* v_args_25_, lean_object* v_x_26_, lean_object* v_i_27_){
_start:
{
lean_object* v___x_28_; lean_object* v___x_29_; 
v___x_28_ = lean_apply_1(v_args_25_, v_i_27_);
v___x_29_ = lp_TensorEngine_TensorEngine_Blocks_psubst___redArg(v___x_28_, v_x_26_);
return v___x_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_psubst(lean_object* v_d_30_, lean_object* v_d_x27_31_, lean_object* v_x_32_, lean_object* v_x_33_){
_start:
{
lean_object* v___x_34_; 
v___x_34_ = lp_TensorEngine_TensorEngine_Blocks_psubst___redArg(v_x_32_, v_x_33_);
return v___x_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_psubst___boxed(lean_object* v_d_35_, lean_object* v_d_x27_36_, lean_object* v_x_37_, lean_object* v_x_38_){
_start:
{
lean_object* v_res_39_; 
v_res_39_ = lp_TensorEngine_TensorEngine_Blocks_psubst(v_d_35_, v_d_x27_36_, v_x_37_, v_x_38_);
lean_dec(v_d_x27_36_);
lean_dec(v_d_35_);
return v_res_39_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_PwBlock_0__TensorEngine_Blocks_psubst_match__1_splitter___redArg(lean_object* v_x_40_, lean_object* v_x_41_, lean_object* v_h__1_42_, lean_object* v_h__2_43_, lean_object* v_h__3_44_){
_start:
{
switch(lean_obj_tag(v_x_40_))
{
case 0:
{
lean_object* v_j_45_; lean_object* v___x_46_; 
lean_dec(v_h__3_44_);
lean_dec(v_h__2_43_);
v_j_45_ = lean_ctor_get(v_x_40_, 0);
lean_inc(v_j_45_);
lean_dec_ref_known(v_x_40_, 1);
v___x_46_ = lean_apply_2(v_h__1_42_, v_j_45_, v_x_41_);
return v___x_46_;
}
case 1:
{
lean_object* v_r_47_; lean_object* v_g_48_; lean_object* v_args_49_; lean_object* v___x_50_; 
lean_dec(v_h__3_44_);
lean_dec(v_h__1_42_);
v_r_47_ = lean_ctor_get(v_x_40_, 0);
lean_inc(v_r_47_);
v_g_48_ = lean_ctor_get(v_x_40_, 1);
lean_inc(v_g_48_);
v_args_49_ = lean_ctor_get(v_x_40_, 2);
lean_inc_ref(v_args_49_);
lean_dec_ref_known(v_x_40_, 3);
v___x_50_ = lean_apply_4(v_h__2_43_, v_r_47_, v_g_48_, v_args_49_, v_x_41_);
return v___x_50_;
}
default: 
{
lean_object* v_00_u03ba_51_; lean_object* v___x_52_; 
lean_dec(v_h__2_43_);
lean_dec(v_h__1_42_);
v_00_u03ba_51_ = lean_ctor_get(v_x_40_, 0);
lean_inc_ref(v_00_u03ba_51_);
lean_dec_ref_known(v_x_40_, 1);
v___x_52_ = lean_apply_2(v_h__3_44_, v_00_u03ba_51_, v_x_41_);
return v___x_52_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_PwBlock_0__TensorEngine_Blocks_psubst_match__1_splitter(lean_object* v_d_53_, lean_object* v_d_x27_54_, lean_object* v_motive_55_, lean_object* v_x_56_, lean_object* v_x_57_, lean_object* v_h__1_58_, lean_object* v_h__2_59_, lean_object* v_h__3_60_){
_start:
{
switch(lean_obj_tag(v_x_56_))
{
case 0:
{
lean_object* v_j_61_; lean_object* v___x_62_; 
lean_dec(v_h__3_60_);
lean_dec(v_h__2_59_);
v_j_61_ = lean_ctor_get(v_x_56_, 0);
lean_inc(v_j_61_);
lean_dec_ref_known(v_x_56_, 1);
v___x_62_ = lean_apply_2(v_h__1_58_, v_j_61_, v_x_57_);
return v___x_62_;
}
case 1:
{
lean_object* v_r_63_; lean_object* v_g_64_; lean_object* v_args_65_; lean_object* v___x_66_; 
lean_dec(v_h__3_60_);
lean_dec(v_h__1_58_);
v_r_63_ = lean_ctor_get(v_x_56_, 0);
lean_inc(v_r_63_);
v_g_64_ = lean_ctor_get(v_x_56_, 1);
lean_inc(v_g_64_);
v_args_65_ = lean_ctor_get(v_x_56_, 2);
lean_inc_ref(v_args_65_);
lean_dec_ref_known(v_x_56_, 3);
v___x_66_ = lean_apply_4(v_h__2_59_, v_r_63_, v_g_64_, v_args_65_, v_x_57_);
return v___x_66_;
}
default: 
{
lean_object* v_00_u03ba_67_; lean_object* v___x_68_; 
lean_dec(v_h__2_59_);
lean_dec(v_h__1_58_);
v_00_u03ba_67_ = lean_ctor_get(v_x_56_, 0);
lean_inc_ref(v_00_u03ba_67_);
lean_dec_ref_known(v_x_56_, 1);
v___x_68_ = lean_apply_2(v_h__3_60_, v_00_u03ba_67_, v_x_57_);
return v___x_68_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_PwBlock_0__TensorEngine_Blocks_psubst_match__1_splitter___boxed(lean_object* v_d_69_, lean_object* v_d_x27_70_, lean_object* v_motive_71_, lean_object* v_x_72_, lean_object* v_x_73_, lean_object* v_h__1_74_, lean_object* v_h__2_75_, lean_object* v_h__3_76_){
_start:
{
lean_object* v_res_77_; 
v_res_77_ = lp_TensorEngine___private_TensorEngine_Proofs_Blocks_PwBlock_0__TensorEngine_Blocks_psubst_match__1_splitter(v_d_69_, v_d_x27_70_, v_motive_71_, v_x_72_, v_x_73_, v_h__1_74_, v_h__2_75_, v_h__3_76_);
lean_dec(v_d_x27_70_);
lean_dec(v_d_69_);
return v_res_77_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_coordE___redArg___lam__0(lean_object* v_A_78_, lean_object* v_i_79_, lean_object* v_v_80_){
_start:
{
lean_object* v___x_81_; 
v___x_81_ = lean_apply_2(v_A_78_, v_v_80_, v_i_79_);
return v___x_81_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_coordE___redArg___lam__1(lean_object* v_j_82_){
_start:
{
lean_object* v___x_83_; 
v___x_83_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_83_, 0, v_j_82_);
return v___x_83_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_coordE___redArg(lean_object* v_d_85_, lean_object* v_A_86_, lean_object* v_i_87_){
_start:
{
lean_object* v___f_88_; lean_object* v___f_89_; lean_object* v___x_90_; 
v___f_88_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_coordE___redArg___lam__0), 3, 2);
lean_closure_set(v___f_88_, 0, v_A_86_);
lean_closure_set(v___f_88_, 1, v_i_87_);
v___f_89_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_coordE___redArg___closed__0));
v___x_90_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_90_, 0, v_d_85_);
lean_ctor_set(v___x_90_, 1, v___f_88_);
lean_ctor_set(v___x_90_, 2, v___f_89_);
return v___x_90_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_coordE(lean_object* v_d_91_, lean_object* v_n_92_, lean_object* v_A_93_, lean_object* v_i_94_){
_start:
{
lean_object* v___x_95_; 
v___x_95_ = lp_TensorEngine_TensorEngine_Blocks_coordE___redArg(v_d_91_, v_A_93_, v_i_94_);
return v___x_95_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_coordE___boxed(lean_object* v_d_96_, lean_object* v_n_97_, lean_object* v_A_98_, lean_object* v_i_99_){
_start:
{
lean_object* v_res_100_; 
v_res_100_ = lp_TensorEngine_TensorEngine_Blocks_coordE(v_d_96_, v_n_97_, v_A_98_, v_i_99_);
lean_dec(v_n_97_);
return v_res_100_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zeroE___lam__0(lean_object* v_x_101_){
_start:
{
lean_object* v___x_102_; 
v___x_102_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_102_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zeroE___lam__0___boxed(lean_object* v_x_103_){
_start:
{
lean_object* v_res_104_; 
v_res_104_ = lp_TensorEngine_TensorEngine_Blocks_zeroE___lam__0(v_x_103_);
lean_dec(v_x_103_);
return v_res_104_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zeroE___lam__1(lean_object* v___y_105_){
_start:
{
lean_internal_panic_unreachable();
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zeroE___lam__1___boxed(lean_object* v___y_106_){
_start:
{
lean_object* v_res_107_; 
v_res_107_ = lp_TensorEngine_TensorEngine_Blocks_zeroE___lam__1(v___y_106_);
lean_dec(v___y_106_);
return v_res_107_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zeroE(lean_object* v_d_114_){
_start:
{
lean_object* v___x_115_; 
v___x_115_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_zeroE___closed__2));
return v___x_115_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zeroE___boxed(lean_object* v_d_116_){
_start:
{
lean_object* v_res_117_; 
v_res_117_ = lp_TensorEngine_TensorEngine_Blocks_zeroE(v_d_116_);
lean_dec(v_d_116_);
return v_res_117_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eE(lean_object* v_D_118_, lean_object* v_S_119_, lean_object* v_P_120_, lean_object* v_a_121_){
_start:
{
lean_object* v___x_125_; lean_object* v_fst_126_; lean_object* v_snd_127_; lean_object* v___x_128_; lean_object* v___x_129_; lean_object* v___x_130_; uint8_t v___x_131_; 
lean_inc(v_D_118_);
v___x_125_ = lp_TensorEngine_TensorEngine_Blocks_Spec_sub___redArg(v_D_118_, v_a_121_);
v_fst_126_ = lean_ctor_get(v___x_125_, 0);
lean_inc(v_fst_126_);
v_snd_127_ = lean_ctor_get(v___x_125_, 1);
lean_inc(v_snd_127_);
lean_dec_ref(v___x_125_);
v___x_128_ = lean_nat_mul(v_D_118_, v_D_118_);
v___x_129_ = lean_nat_div(v_a_121_, v___x_128_);
lean_dec(v___x_128_);
lean_inc(v___x_129_);
lean_inc_ref(v_S_119_);
v___x_130_ = lp_TensorEngine_TensorEngine_Blocks_Spec_outD___redArg(v_S_119_, v___x_129_);
v___x_131_ = lean_nat_dec_lt(v_fst_126_, v___x_130_);
lean_dec(v___x_130_);
lean_dec(v_fst_126_);
if (v___x_131_ == 0)
{
lean_dec(v___x_129_);
lean_dec(v_snd_127_);
lean_dec_ref(v_P_120_);
lean_dec_ref(v_S_119_);
lean_dec(v_D_118_);
goto v___jp_122_;
}
else
{
lean_object* v___x_132_; uint8_t v___x_133_; 
lean_inc(v___x_129_);
v___x_132_ = lp_TensorEngine_TensorEngine_Blocks_Spec_inD___redArg(v_S_119_, v___x_129_);
v___x_133_ = lean_nat_dec_lt(v_snd_127_, v___x_132_);
lean_dec(v___x_132_);
if (v___x_133_ == 0)
{
lean_dec(v___x_129_);
lean_dec(v_snd_127_);
lean_dec_ref(v_P_120_);
lean_dec(v_D_118_);
goto v___jp_122_;
}
else
{
lean_object* v_E_134_; lean_object* v___x_135_; lean_object* v___x_136_; lean_object* v___x_137_; lean_object* v___x_138_; lean_object* v___x_139_; lean_object* v___x_140_; lean_object* v___x_141_; 
v_E_134_ = lean_ctor_get(v_P_120_, 0);
lean_inc_ref(v_E_134_);
lean_dec_ref(v_P_120_);
v___x_135_ = lean_nat_mul(v___x_129_, v_D_118_);
v___x_136_ = lean_nat_add(v___x_129_, v___x_135_);
lean_dec(v___x_135_);
v___x_137_ = lean_nat_add(v_a_121_, v_a_121_);
lean_inc(v___x_129_);
v___x_138_ = lean_apply_2(v_E_134_, v___x_129_, v_snd_127_);
v___x_139_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_asmMap___boxed), 5, 3);
lean_closure_set(v___x_139_, 0, v_D_118_);
lean_closure_set(v___x_139_, 1, v___x_129_);
lean_closure_set(v___x_139_, 2, v_a_121_);
v___x_140_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_coordE___boxed), 4, 3);
lean_closure_set(v___x_140_, 0, v___x_137_);
lean_closure_set(v___x_140_, 1, v___x_136_);
lean_closure_set(v___x_140_, 2, v___x_139_);
v___x_141_ = lp_TensorEngine_TensorEngine_Blocks_psubst___redArg(v___x_138_, v___x_140_);
return v___x_141_;
}
}
v___jp_122_:
{
lean_object* v___x_123_; lean_object* v___x_124_; 
v___x_123_ = lean_nat_add(v_a_121_, v_a_121_);
lean_dec(v_a_121_);
v___x_124_ = lp_TensorEngine_TensorEngine_Blocks_zeroE(v___x_123_);
lean_dec(v___x_123_);
return v___x_124_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eE_u03c8___redArg(lean_object* v_D_142_, lean_object* v_P_143_, lean_object* v_b_144_){
_start:
{
lean_object* v___x_145_; lean_object* v___x_146_; lean_object* v___x_147_; uint8_t v___x_148_; 
v___x_145_ = lean_nat_mul(v_D_142_, v_D_142_);
v___x_146_ = lean_nat_mod(v_b_144_, v___x_145_);
v___x_147_ = lean_unsigned_to_nat(0u);
v___x_148_ = lean_nat_dec_eq(v___x_146_, v___x_147_);
lean_dec(v___x_146_);
if (v___x_148_ == 0)
{
lean_object* v___x_149_; lean_object* v___x_150_; 
lean_dec(v___x_145_);
lean_dec_ref(v_P_143_);
lean_dec(v_D_142_);
v___x_149_ = lean_nat_add(v_b_144_, v_b_144_);
lean_dec(v_b_144_);
v___x_150_ = lp_TensorEngine_TensorEngine_Blocks_zeroE(v___x_149_);
lean_dec(v___x_149_);
return v___x_150_;
}
else
{
lean_object* v_E_u03a8_151_; lean_object* v___x_152_; lean_object* v___x_153_; lean_object* v___x_154_; lean_object* v___x_155_; lean_object* v___x_156_; lean_object* v___x_157_; lean_object* v___x_158_; lean_object* v___x_159_; 
v_E_u03a8_151_ = lean_ctor_get(v_P_143_, 1);
lean_inc_ref(v_E_u03a8_151_);
lean_dec_ref(v_P_143_);
v___x_152_ = lean_nat_div(v_b_144_, v___x_145_);
lean_dec(v___x_145_);
v___x_153_ = lean_nat_mul(v___x_152_, v_D_142_);
v___x_154_ = lean_nat_add(v___x_152_, v___x_153_);
lean_dec(v___x_153_);
v___x_155_ = lean_nat_add(v_b_144_, v_b_144_);
lean_inc(v___x_152_);
v___x_156_ = lean_apply_1(v_E_u03a8_151_, v___x_152_);
v___x_157_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_asmMap___boxed), 5, 3);
lean_closure_set(v___x_157_, 0, v_D_142_);
lean_closure_set(v___x_157_, 1, v___x_152_);
lean_closure_set(v___x_157_, 2, v_b_144_);
v___x_158_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_coordE___boxed), 4, 3);
lean_closure_set(v___x_158_, 0, v___x_155_);
lean_closure_set(v___x_158_, 1, v___x_154_);
lean_closure_set(v___x_158_, 2, v___x_157_);
v___x_159_ = lp_TensorEngine_TensorEngine_Blocks_psubst___redArg(v___x_156_, v___x_158_);
return v___x_159_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eE_u03c8(lean_object* v_D_160_, lean_object* v_S_161_, lean_object* v_P_162_, lean_object* v_b_163_){
_start:
{
lean_object* v___x_164_; 
v___x_164_ = lp_TensorEngine_TensorEngine_Blocks_eE_u03c8___redArg(v_D_160_, v_P_162_, v_b_163_);
return v___x_164_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eE_u03c8___boxed(lean_object* v_D_165_, lean_object* v_S_166_, lean_object* v_P_167_, lean_object* v_b_168_){
_start:
{
lean_object* v_res_169_; 
v_res_169_ = lp_TensorEngine_TensorEngine_Blocks_eE_u03c8(v_D_165_, v_S_166_, v_P_167_, v_b_168_);
lean_dec_ref(v_S_166_);
return v_res_169_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_flatB___redArg(lean_object* v_D_170_, lean_object* v_x_171_, lean_object* v_q_172_){
_start:
{
lean_object* v___x_173_; lean_object* v___x_174_; lean_object* v_toFun_175_; lean_object* v___x_176_; lean_object* v_fst_177_; lean_object* v_snd_178_; lean_object* v___x_179_; 
v___x_173_ = lp_mathlib_finProdFinEquiv___redArg(v_D_170_);
v___x_174_ = lp_mathlib_Equiv_symm___redArg(v___x_173_);
v_toFun_175_ = lean_ctor_get(v___x_174_, 0);
lean_inc(v_toFun_175_);
lean_dec_ref(v___x_174_);
v___x_176_ = lean_apply_1(v_toFun_175_, v_q_172_);
v_fst_177_ = lean_ctor_get(v___x_176_, 0);
lean_inc(v_fst_177_);
v_snd_178_ = lean_ctor_get(v___x_176_, 1);
lean_inc(v_snd_178_);
lean_dec_ref(v___x_176_);
v___x_179_ = lean_apply_2(v_x_171_, v_fst_177_, v_snd_178_);
return v___x_179_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_flatB(lean_object* v_D_180_, lean_object* v_K_181_, lean_object* v_x_182_, lean_object* v_q_183_){
_start:
{
lean_object* v___x_184_; 
v___x_184_ = lp_TensorEngine_TensorEngine_Blocks_flatB___redArg(v_D_180_, v_x_182_, v_q_183_);
return v___x_184_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_flatB___boxed(lean_object* v_D_185_, lean_object* v_K_186_, lean_object* v_x_187_, lean_object* v_q_188_){
_start:
{
lean_object* v_res_189_; 
v_res_189_ = lp_TensorEngine_TensorEngine_Blocks_flatB(v_D_185_, v_K_186_, v_x_187_, v_q_188_);
lean_dec(v_K_186_);
return v_res_189_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_Witness(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_Thm(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_PwBlock(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_Witness(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_Thm(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
