// Lean compiler output
// Module: TensorEngine.Ops.Updates
// Imports: public import Init public meta import Init public import TensorEngine.Ops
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
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
lean_object* l_Array_ofFn___redArg(lean_object*, lean_object*);
lean_object* lean_array_get_size(lean_object*);
lean_object* lean_array_fget_borrowed(lean_object*, lean_object*);
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsTranspose___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsTranspose(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsTranspose___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsFrob___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsFrob___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsFrob___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsFrob(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsA___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsA(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsB___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsB(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsC___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsC(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_ofFn(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_array_object lp_TensorEngine_TensorEngine_Ops_Stored_get___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_get___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Ops_Stored_get___redArg___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_get___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_get___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_get(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_get___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___redArg___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___redArg___lam__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsIter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsIter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonalise___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonalise___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonalise(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonalise___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamEma___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamEma___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamEma(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamEma___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasCorrection___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasCorrection(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamUpdate___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamUpdate___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamUpdate___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamUpdate___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamUpdate(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamUpdate___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___redArg___lam__0(lean_object* v_A_1_, lean_object* v_i_2_, lean_object* v_B_3_, lean_object* v_j_4_, lean_object* v_inst_5_, lean_object* v_k_6_){
_start:
{
lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; 
lean_inc(v_k_6_);
v___x_7_ = lean_apply_2(v_A_1_, v_i_2_, v_k_6_);
v___x_8_ = lean_apply_2(v_B_3_, v_k_6_, v_j_4_);
v___x_9_ = lean_apply_2(v_inst_5_, v___x_7_, v___x_8_);
return v___x_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___redArg(lean_object* v_inst_10_, lean_object* v_inst_11_, lean_object* v_inst_12_, lean_object* v_q_13_, lean_object* v_A_14_, lean_object* v_B_15_, lean_object* v_i_16_, lean_object* v_j_17_){
_start:
{
lean_object* v___f_18_; lean_object* v___x_19_; 
v___f_18_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsMatmul___redArg___lam__0), 6, 5);
lean_closure_set(v___f_18_, 0, v_A_14_);
lean_closure_set(v___f_18_, 1, v_i_16_);
lean_closure_set(v___f_18_, 2, v_B_15_);
lean_closure_set(v___f_18_, 3, v_j_17_);
lean_closure_set(v___f_18_, 4, v_inst_12_);
v___x_19_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_10_, v_inst_11_, v_q_13_, v___f_18_);
return v___x_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul(lean_object* v_00_u03b1_20_, lean_object* v_inst_21_, lean_object* v_inst_22_, lean_object* v_inst_23_, lean_object* v_p_24_, lean_object* v_q_25_, lean_object* v_r_26_, lean_object* v_A_27_, lean_object* v_B_28_, lean_object* v_i_29_, lean_object* v_j_30_){
_start:
{
lean_object* v___x_31_; 
v___x_31_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___redArg(v_inst_21_, v_inst_22_, v_inst_23_, v_q_25_, v_A_27_, v_B_28_, v_i_29_, v_j_30_);
return v___x_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___boxed(lean_object* v_00_u03b1_32_, lean_object* v_inst_33_, lean_object* v_inst_34_, lean_object* v_inst_35_, lean_object* v_p_36_, lean_object* v_q_37_, lean_object* v_r_38_, lean_object* v_A_39_, lean_object* v_B_40_, lean_object* v_i_41_, lean_object* v_j_42_){
_start:
{
lean_object* v_res_43_; 
v_res_43_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul(v_00_u03b1_32_, v_inst_33_, v_inst_34_, v_inst_35_, v_p_36_, v_q_37_, v_r_38_, v_A_39_, v_B_40_, v_i_41_, v_j_42_);
lean_dec(v_r_38_);
lean_dec(v_p_36_);
return v_res_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsTranspose___redArg(lean_object* v_A_44_, lean_object* v_j_45_, lean_object* v_i_46_){
_start:
{
lean_object* v___x_47_; 
v___x_47_ = lean_apply_2(v_A_44_, v_i_46_, v_j_45_);
return v___x_47_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsTranspose(lean_object* v_00_u03b1_48_, lean_object* v_p_49_, lean_object* v_q_50_, lean_object* v_A_51_, lean_object* v_j_52_, lean_object* v_i_53_){
_start:
{
lean_object* v___x_54_; 
v___x_54_ = lean_apply_2(v_A_51_, v_i_53_, v_j_52_);
return v___x_54_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsTranspose___boxed(lean_object* v_00_u03b1_55_, lean_object* v_p_56_, lean_object* v_q_57_, lean_object* v_A_58_, lean_object* v_j_59_, lean_object* v_i_60_){
_start:
{
lean_object* v_res_61_; 
v_res_61_ = lp_TensorEngine_TensorEngine_Ops_nsTranspose(v_00_u03b1_55_, v_p_56_, v_q_57_, v_A_58_, v_j_59_, v_i_60_);
lean_dec(v_q_57_);
lean_dec(v_p_56_);
return v_res_61_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsFrob___redArg___lam__0(lean_object* v_g_62_, lean_object* v_i_63_, lean_object* v_inst_64_, lean_object* v_j_65_){
_start:
{
lean_object* v___x_66_; lean_object* v___x_67_; 
v___x_66_ = lean_apply_2(v_g_62_, v_i_63_, v_j_65_);
lean_inc(v___x_66_);
v___x_67_ = lean_apply_2(v_inst_64_, v___x_66_, v___x_66_);
return v___x_67_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsFrob___redArg___lam__1(lean_object* v_g_68_, lean_object* v_inst_69_, lean_object* v_inst_70_, lean_object* v_inst_71_, lean_object* v_q_72_, lean_object* v_i_73_){
_start:
{
lean_object* v___f_74_; lean_object* v___x_75_; 
v___f_74_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsFrob___redArg___lam__0), 4, 3);
lean_closure_set(v___f_74_, 0, v_g_68_);
lean_closure_set(v___f_74_, 1, v_i_73_);
lean_closure_set(v___f_74_, 2, v_inst_69_);
v___x_75_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_70_, v_inst_71_, v_q_72_, v___f_74_);
return v___x_75_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsFrob___redArg(lean_object* v_inst_76_, lean_object* v_inst_77_, lean_object* v_inst_78_, lean_object* v_inst_79_, lean_object* v_p_80_, lean_object* v_q_81_, lean_object* v_g_82_){
_start:
{
lean_object* v_sqrt_83_; lean_object* v___f_84_; lean_object* v___x_85_; lean_object* v___x_86_; 
v_sqrt_83_ = lean_ctor_get(v_inst_79_, 1);
lean_inc(v_sqrt_83_);
lean_dec_ref(v_inst_79_);
lean_inc(v_inst_77_);
lean_inc(v_inst_76_);
v___f_84_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsFrob___redArg___lam__1), 6, 5);
lean_closure_set(v___f_84_, 0, v_g_82_);
lean_closure_set(v___f_84_, 1, v_inst_78_);
lean_closure_set(v___f_84_, 2, v_inst_76_);
lean_closure_set(v___f_84_, 3, v_inst_77_);
lean_closure_set(v___f_84_, 4, v_q_81_);
v___x_85_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_76_, v_inst_77_, v_p_80_, v___f_84_);
v___x_86_ = lean_apply_1(v_sqrt_83_, v___x_85_);
return v___x_86_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsFrob(lean_object* v_00_u03b1_87_, lean_object* v_inst_88_, lean_object* v_inst_89_, lean_object* v_inst_90_, lean_object* v_inst_91_, lean_object* v_p_92_, lean_object* v_q_93_, lean_object* v_g_94_){
_start:
{
lean_object* v___x_95_; 
v___x_95_ = lp_TensorEngine_TensorEngine_Ops_nsFrob___redArg(v_inst_88_, v_inst_89_, v_inst_90_, v_inst_91_, v_p_92_, v_q_93_, v_g_94_);
return v___x_95_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsA___redArg(lean_object* v_inst_96_){
_start:
{
lean_object* v___x_97_; uint8_t v___x_98_; lean_object* v___x_99_; lean_object* v___x_100_; lean_object* v___x_101_; 
v___x_97_ = lean_unsigned_to_nat(34445u);
v___x_98_ = 1;
v___x_99_ = lean_unsigned_to_nat(4u);
v___x_100_ = lean_box(v___x_98_);
v___x_101_ = lean_apply_3(v_inst_96_, v___x_97_, v___x_100_, v___x_99_);
return v___x_101_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsA(lean_object* v_00_u03b1_102_, lean_object* v_inst_103_){
_start:
{
lean_object* v___x_104_; 
v___x_104_ = lp_TensorEngine_TensorEngine_Ops_nsA___redArg(v_inst_103_);
return v___x_104_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsB___redArg(lean_object* v_inst_105_, lean_object* v_inst_106_){
_start:
{
lean_object* v___x_107_; uint8_t v___x_108_; lean_object* v___x_109_; lean_object* v___x_110_; lean_object* v___x_111_; lean_object* v___x_112_; 
v___x_107_ = lean_unsigned_to_nat(47750u);
v___x_108_ = 1;
v___x_109_ = lean_unsigned_to_nat(4u);
v___x_110_ = lean_box(v___x_108_);
v___x_111_ = lean_apply_3(v_inst_105_, v___x_107_, v___x_110_, v___x_109_);
v___x_112_ = lean_apply_1(v_inst_106_, v___x_111_);
return v___x_112_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsB(lean_object* v_00_u03b1_113_, lean_object* v_inst_114_, lean_object* v_inst_115_){
_start:
{
lean_object* v___x_116_; 
v___x_116_ = lp_TensorEngine_TensorEngine_Ops_nsB___redArg(v_inst_114_, v_inst_115_);
return v___x_116_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsC___redArg(lean_object* v_inst_117_){
_start:
{
lean_object* v___x_118_; uint8_t v___x_119_; lean_object* v___x_120_; lean_object* v___x_121_; lean_object* v___x_122_; 
v___x_118_ = lean_unsigned_to_nat(20315u);
v___x_119_ = 1;
v___x_120_ = lean_unsigned_to_nat(4u);
v___x_121_ = lean_box(v___x_119_);
v___x_122_ = lean_apply_3(v_inst_117_, v___x_118_, v___x_121_, v___x_120_);
return v___x_122_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsC(lean_object* v_00_u03b1_123_, lean_object* v_inst_124_){
_start:
{
lean_object* v___x_125_; 
v___x_125_ = lp_TensorEngine_TensorEngine_Ops_nsC___redArg(v_inst_124_);
return v___x_125_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg___lam__0(lean_object* v_f_126_, lean_object* v_q_127_, lean_object* v_i_128_){
_start:
{
lean_object* v___x_129_; lean_object* v___x_130_; 
v___x_129_ = lean_apply_1(v_f_126_, v_i_128_);
v___x_130_ = l_Array_ofFn___redArg(v_q_127_, v___x_129_);
return v___x_130_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(lean_object* v_p_131_, lean_object* v_q_132_, lean_object* v_f_133_){
_start:
{
lean_object* v___f_134_; lean_object* v___x_135_; 
v___f_134_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg___lam__0), 3, 2);
lean_closure_set(v___f_134_, 0, v_f_133_);
lean_closure_set(v___f_134_, 1, v_q_132_);
v___x_135_ = l_Array_ofFn___redArg(v_p_131_, v___f_134_);
return v___x_135_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_ofFn(lean_object* v_00_u03b1_136_, lean_object* v_p_137_, lean_object* v_q_138_, lean_object* v_f_139_){
_start:
{
lean_object* v___x_140_; 
v___x_140_ = lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(v_p_137_, v_q_138_, v_f_139_);
return v___x_140_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_get___redArg(lean_object* v_inst_143_, lean_object* v_x_144_, lean_object* v_i_145_, lean_object* v_j_146_){
_start:
{
lean_object* v___y_148_; lean_object* v___x_152_; uint8_t v___x_153_; 
v___x_152_ = lean_array_get_size(v_x_144_);
v___x_153_ = lean_nat_dec_lt(v_i_145_, v___x_152_);
if (v___x_153_ == 0)
{
lean_object* v___x_154_; 
v___x_154_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Ops_Stored_get___redArg___closed__0));
v___y_148_ = v___x_154_;
goto v___jp_147_;
}
else
{
lean_object* v___x_155_; 
v___x_155_ = lean_array_fget_borrowed(v_x_144_, v_i_145_);
v___y_148_ = v___x_155_;
goto v___jp_147_;
}
v___jp_147_:
{
lean_object* v___x_149_; uint8_t v___x_150_; 
v___x_149_ = lean_array_get_size(v___y_148_);
v___x_150_ = lean_nat_dec_lt(v_j_146_, v___x_149_);
if (v___x_150_ == 0)
{
lean_inc(v_inst_143_);
return v_inst_143_;
}
else
{
lean_object* v___x_151_; 
v___x_151_ = lean_array_fget_borrowed(v___y_148_, v_j_146_);
lean_inc(v___x_151_);
return v___x_151_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_get___redArg___boxed(lean_object* v_inst_156_, lean_object* v_x_157_, lean_object* v_i_158_, lean_object* v_j_159_){
_start:
{
lean_object* v_res_160_; 
v_res_160_ = lp_TensorEngine_TensorEngine_Ops_Stored_get___redArg(v_inst_156_, v_x_157_, v_i_158_, v_j_159_);
lean_dec(v_j_159_);
lean_dec(v_i_158_);
lean_dec_ref(v_x_157_);
lean_dec(v_inst_156_);
return v_res_160_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_get(lean_object* v_00_u03b1_161_, lean_object* v_inst_162_, lean_object* v_p_163_, lean_object* v_q_164_, lean_object* v_x_165_, lean_object* v_i_166_, lean_object* v_j_167_){
_start:
{
lean_object* v___x_168_; 
v___x_168_ = lp_TensorEngine_TensorEngine_Ops_Stored_get___redArg(v_inst_162_, v_x_165_, v_i_166_, v_j_167_);
return v___x_168_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_get___boxed(lean_object* v_00_u03b1_169_, lean_object* v_inst_170_, lean_object* v_p_171_, lean_object* v_q_172_, lean_object* v_x_173_, lean_object* v_i_174_, lean_object* v_j_175_){
_start:
{
lean_object* v_res_176_; 
v_res_176_ = lp_TensorEngine_TensorEngine_Ops_Stored_get(v_00_u03b1_169_, v_inst_170_, v_p_171_, v_q_172_, v_x_173_, v_i_174_, v_j_175_);
lean_dec(v_j_175_);
lean_dec(v_i_174_);
lean_dec_ref(v_x_173_);
lean_dec(v_q_172_);
lean_dec(v_p_171_);
lean_dec(v_inst_170_);
return v_res_176_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___redArg___lam__0(lean_object* v_inst_177_, lean_object* v___x_178_, lean_object* v_inst_179_, lean_object* v_c_180_, lean_object* v_i_181_, lean_object* v_k_182_){
_start:
{
lean_object* v___x_183_; lean_object* v___x_184_; 
v___x_183_ = lp_TensorEngine_TensorEngine_Ops_Stored_get___redArg(v_inst_177_, v___x_178_, v_i_181_, v_k_182_);
v___x_184_ = lean_apply_2(v_inst_179_, v_c_180_, v___x_183_);
return v___x_184_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___redArg___lam__0___boxed(lean_object* v_inst_185_, lean_object* v___x_186_, lean_object* v_inst_187_, lean_object* v_c_188_, lean_object* v_i_189_, lean_object* v_k_190_){
_start:
{
lean_object* v_res_191_; 
v_res_191_ = lp_TensorEngine_TensorEngine_Ops_nsStep___redArg___lam__0(v_inst_185_, v___x_186_, v_inst_187_, v_c_188_, v_i_189_, v_k_190_);
lean_dec(v_k_190_);
lean_dec(v_i_189_);
lean_dec_ref(v___x_186_);
lean_dec(v_inst_185_);
return v_res_191_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___redArg___lam__1(lean_object* v_inst_192_, lean_object* v___x_193_, lean_object* v_inst_194_, lean_object* v_b_195_, lean_object* v_inst_196_, lean_object* v_p_197_, lean_object* v___f_198_, lean_object* v_s_199_, lean_object* v_i_200_, lean_object* v_j_201_){
_start:
{
lean_object* v___x_202_; lean_object* v___x_203_; lean_object* v___x_204_; lean_object* v___x_205_; 
v___x_202_ = lp_TensorEngine_TensorEngine_Ops_Stored_get___redArg(v_inst_192_, v___x_193_, v_i_200_, v_j_201_);
lean_inc(v_inst_194_);
v___x_203_ = lean_apply_2(v_inst_194_, v_b_195_, v___x_202_);
lean_inc(v_inst_196_);
v___x_204_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___redArg(v_inst_192_, v_inst_196_, v_inst_194_, v_p_197_, v___f_198_, v_s_199_, v_i_200_, v_j_201_);
v___x_205_ = lean_apply_2(v_inst_196_, v___x_203_, v___x_204_);
return v___x_205_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___redArg___lam__1___boxed(lean_object* v_inst_206_, lean_object* v___x_207_, lean_object* v_inst_208_, lean_object* v_b_209_, lean_object* v_inst_210_, lean_object* v_p_211_, lean_object* v___f_212_, lean_object* v_s_213_, lean_object* v_i_214_, lean_object* v_j_215_){
_start:
{
lean_object* v_res_216_; 
v_res_216_ = lp_TensorEngine_TensorEngine_Ops_nsStep___redArg___lam__1(v_inst_206_, v___x_207_, v_inst_208_, v_b_209_, v_inst_210_, v_p_211_, v___f_212_, v_s_213_, v_i_214_, v_j_215_);
lean_dec_ref(v___x_207_);
return v_res_216_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___redArg___lam__2(lean_object* v_x_217_, lean_object* v_inst_218_, lean_object* v_a_219_, lean_object* v_inst_220_, lean_object* v_inst_221_, lean_object* v_p_222_, lean_object* v_B_223_, lean_object* v_i_224_, lean_object* v_j_225_){
_start:
{
lean_object* v___x_226_; lean_object* v___x_227_; lean_object* v___x_228_; lean_object* v___x_229_; 
lean_inc(v_x_217_);
lean_inc(v_j_225_);
lean_inc(v_i_224_);
v___x_226_ = lean_apply_2(v_x_217_, v_i_224_, v_j_225_);
lean_inc(v_inst_218_);
v___x_227_ = lean_apply_2(v_inst_218_, v_a_219_, v___x_226_);
lean_inc(v_inst_221_);
v___x_228_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___redArg(v_inst_220_, v_inst_221_, v_inst_218_, v_p_222_, v_B_223_, v_x_217_, v_i_224_, v_j_225_);
v___x_229_ = lean_apply_2(v_inst_221_, v___x_227_, v___x_228_);
return v___x_229_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___redArg(lean_object* v_inst_230_, lean_object* v_inst_231_, lean_object* v_inst_232_, lean_object* v_p_233_, lean_object* v_q_234_, lean_object* v_a_235_, lean_object* v_b_236_, lean_object* v_c_237_, lean_object* v_x_238_){
_start:
{
lean_object* v___x_239_; lean_object* v___x_240_; lean_object* v___x_241_; lean_object* v___f_242_; lean_object* v_s_243_; lean_object* v___f_244_; lean_object* v___x_245_; lean_object* v_B_246_; lean_object* v___f_247_; lean_object* v___x_248_; 
lean_inc_n(v_x_238_, 2);
lean_inc_n(v_q_234_, 2);
lean_inc_n(v_p_233_, 13);
v___x_239_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsTranspose___boxed), 6, 4);
lean_closure_set(v___x_239_, 0, lean_box(0));
lean_closure_set(v___x_239_, 1, v_p_233_);
lean_closure_set(v___x_239_, 2, v_q_234_);
lean_closure_set(v___x_239_, 3, v_x_238_);
lean_inc_n(v_inst_232_, 3);
lean_inc_n(v_inst_231_, 2);
lean_inc_n(v_inst_230_, 5);
v___x_240_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsMatmul___boxed), 11, 9);
lean_closure_set(v___x_240_, 0, lean_box(0));
lean_closure_set(v___x_240_, 1, v_inst_230_);
lean_closure_set(v___x_240_, 2, v_inst_231_);
lean_closure_set(v___x_240_, 3, v_inst_232_);
lean_closure_set(v___x_240_, 4, v_p_233_);
lean_closure_set(v___x_240_, 5, v_q_234_);
lean_closure_set(v___x_240_, 6, v_p_233_);
lean_closure_set(v___x_240_, 7, v_x_238_);
lean_closure_set(v___x_240_, 8, v___x_239_);
v___x_241_ = lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(v_p_233_, v_p_233_, v___x_240_);
lean_inc_ref_n(v___x_241_, 2);
v___f_242_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsStep___redArg___lam__0___boxed), 6, 4);
lean_closure_set(v___f_242_, 0, v_inst_230_);
lean_closure_set(v___f_242_, 1, v___x_241_);
lean_closure_set(v___f_242_, 2, v_inst_232_);
lean_closure_set(v___f_242_, 3, v_c_237_);
v_s_243_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_Stored_get___boxed), 7, 5);
lean_closure_set(v_s_243_, 0, lean_box(0));
lean_closure_set(v_s_243_, 1, v_inst_230_);
lean_closure_set(v_s_243_, 2, v_p_233_);
lean_closure_set(v_s_243_, 3, v_p_233_);
lean_closure_set(v_s_243_, 4, v___x_241_);
v___f_244_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsStep___redArg___lam__1___boxed), 10, 8);
lean_closure_set(v___f_244_, 0, v_inst_230_);
lean_closure_set(v___f_244_, 1, v___x_241_);
lean_closure_set(v___f_244_, 2, v_inst_232_);
lean_closure_set(v___f_244_, 3, v_b_236_);
lean_closure_set(v___f_244_, 4, v_inst_231_);
lean_closure_set(v___f_244_, 5, v_p_233_);
lean_closure_set(v___f_244_, 6, v___f_242_);
lean_closure_set(v___f_244_, 7, v_s_243_);
v___x_245_ = lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(v_p_233_, v_p_233_, v___f_244_);
v_B_246_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_Stored_get___boxed), 7, 5);
lean_closure_set(v_B_246_, 0, lean_box(0));
lean_closure_set(v_B_246_, 1, v_inst_230_);
lean_closure_set(v_B_246_, 2, v_p_233_);
lean_closure_set(v_B_246_, 3, v_p_233_);
lean_closure_set(v_B_246_, 4, v___x_245_);
v___f_247_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsStep___redArg___lam__2), 9, 7);
lean_closure_set(v___f_247_, 0, v_x_238_);
lean_closure_set(v___f_247_, 1, v_inst_232_);
lean_closure_set(v___f_247_, 2, v_a_235_);
lean_closure_set(v___f_247_, 3, v_inst_230_);
lean_closure_set(v___f_247_, 4, v_inst_231_);
lean_closure_set(v___f_247_, 5, v_p_233_);
lean_closure_set(v___f_247_, 6, v_B_246_);
v___x_248_ = lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(v_p_233_, v_q_234_, v___f_247_);
return v___x_248_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep(lean_object* v_00_u03b1_249_, lean_object* v_inst_250_, lean_object* v_inst_251_, lean_object* v_inst_252_, lean_object* v_p_253_, lean_object* v_q_254_, lean_object* v_a_255_, lean_object* v_b_256_, lean_object* v_c_257_, lean_object* v_x_258_){
_start:
{
lean_object* v___x_259_; 
v___x_259_ = lp_TensorEngine_TensorEngine_Ops_nsStep___redArg(v_inst_250_, v_inst_251_, v_inst_252_, v_p_253_, v_q_254_, v_a_255_, v_b_256_, v_c_257_, v_x_258_);
return v___x_259_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsIter___redArg(lean_object* v_inst_260_, lean_object* v_inst_261_, lean_object* v_inst_262_, lean_object* v_p_263_, lean_object* v_q_264_, lean_object* v_a_265_, lean_object* v_b_266_, lean_object* v_c_267_, lean_object* v_x_268_, lean_object* v_x_269_){
_start:
{
lean_object* v_zero_270_; uint8_t v_isZero_271_; 
v_zero_270_ = lean_unsigned_to_nat(0u);
v_isZero_271_ = lean_nat_dec_eq(v_x_268_, v_zero_270_);
if (v_isZero_271_ == 1)
{
lean_dec(v_x_268_);
lean_dec(v_c_267_);
lean_dec(v_b_266_);
lean_dec(v_a_265_);
lean_dec(v_q_264_);
lean_dec(v_p_263_);
lean_dec(v_inst_262_);
lean_dec(v_inst_261_);
lean_dec(v_inst_260_);
return v_x_269_;
}
else
{
lean_object* v_one_272_; lean_object* v_n_273_; lean_object* v___x_274_; lean_object* v___x_275_; 
v_one_272_ = lean_unsigned_to_nat(1u);
v_n_273_ = lean_nat_sub(v_x_268_, v_one_272_);
lean_dec(v_x_268_);
lean_inc_n(v_q_264_, 2);
lean_inc_n(v_p_263_, 2);
lean_inc_n(v_inst_260_, 2);
v___x_274_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_Stored_get___boxed), 7, 5);
lean_closure_set(v___x_274_, 0, lean_box(0));
lean_closure_set(v___x_274_, 1, v_inst_260_);
lean_closure_set(v___x_274_, 2, v_p_263_);
lean_closure_set(v___x_274_, 3, v_q_264_);
lean_closure_set(v___x_274_, 4, v_x_269_);
lean_inc(v_c_267_);
lean_inc(v_b_266_);
lean_inc(v_a_265_);
lean_inc(v_inst_262_);
lean_inc(v_inst_261_);
v___x_275_ = lp_TensorEngine_TensorEngine_Ops_nsStep___redArg(v_inst_260_, v_inst_261_, v_inst_262_, v_p_263_, v_q_264_, v_a_265_, v_b_266_, v_c_267_, v___x_274_);
v_x_268_ = v_n_273_;
v_x_269_ = v___x_275_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsIter(lean_object* v_00_u03b1_277_, lean_object* v_inst_278_, lean_object* v_inst_279_, lean_object* v_inst_280_, lean_object* v_p_281_, lean_object* v_q_282_, lean_object* v_a_283_, lean_object* v_b_284_, lean_object* v_c_285_, lean_object* v_x_286_, lean_object* v_x_287_){
_start:
{
lean_object* v___x_288_; 
v___x_288_ = lp_TensorEngine_TensorEngine_Ops_nsIter___redArg(v_inst_278_, v_inst_279_, v_inst_280_, v_p_281_, v_q_282_, v_a_283_, v_b_284_, v_c_285_, v_x_286_, v_x_287_);
return v___x_288_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___redArg___lam__0(lean_object* v_g_289_, lean_object* v_inst_290_, lean_object* v_d_291_, lean_object* v_i_292_, lean_object* v_j_293_){
_start:
{
lean_object* v___x_294_; lean_object* v___x_295_; 
v___x_294_ = lean_apply_2(v_g_289_, v_i_292_, v_j_293_);
v___x_295_ = lean_apply_2(v_inst_290_, v___x_294_, v_d_291_);
return v___x_295_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___redArg(lean_object* v_inst_296_, lean_object* v_inst_297_, lean_object* v_inst_298_, lean_object* v_inst_299_, lean_object* v_inst_300_, lean_object* v_inst_301_, lean_object* v_inst_302_, lean_object* v_m_303_, lean_object* v_n_304_, lean_object* v_steps_305_, lean_object* v_eps_306_, lean_object* v_g_307_){
_start:
{
lean_object* v___x_308_; lean_object* v_d_309_; lean_object* v___f_310_; uint8_t v___x_311_; lean_object* v___x_312_; lean_object* v_x_313_; 
lean_inc(v_g_307_);
lean_inc_n(v_n_304_, 3);
lean_inc_n(v_m_303_, 3);
lean_inc(v_inst_298_);
lean_inc_n(v_inst_297_, 2);
lean_inc_n(v_inst_296_, 2);
v___x_308_ = lp_TensorEngine_TensorEngine_Ops_nsFrob___redArg(v_inst_296_, v_inst_297_, v_inst_298_, v_inst_302_, v_m_303_, v_n_304_, v_g_307_);
v_d_309_ = lean_apply_2(v_inst_297_, v___x_308_, v_eps_306_);
v___f_310_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___redArg___lam__0), 5, 3);
lean_closure_set(v___f_310_, 0, v_g_307_);
lean_closure_set(v___f_310_, 1, v_inst_299_);
lean_closure_set(v___f_310_, 2, v_d_309_);
v___x_311_ = lean_nat_dec_lt(v_n_304_, v_m_303_);
v___x_312_ = lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(v_m_303_, v_n_304_, v___f_310_);
v_x_313_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_Stored_get___boxed), 7, 5);
lean_closure_set(v_x_313_, 0, lean_box(0));
lean_closure_set(v_x_313_, 1, v_inst_296_);
lean_closure_set(v_x_313_, 2, v_m_303_);
lean_closure_set(v_x_313_, 3, v_n_304_);
lean_closure_set(v_x_313_, 4, v___x_312_);
if (v___x_311_ == 0)
{
lean_object* v___x_314_; lean_object* v___x_315_; lean_object* v___x_316_; lean_object* v___x_317_; lean_object* v___x_318_; 
lean_inc_n(v_inst_301_, 2);
v___x_314_ = lp_TensorEngine_TensorEngine_Ops_nsA___redArg(v_inst_301_);
v___x_315_ = lp_TensorEngine_TensorEngine_Ops_nsB___redArg(v_inst_301_, v_inst_300_);
v___x_316_ = lp_TensorEngine_TensorEngine_Ops_nsC___redArg(v_inst_301_);
lean_inc(v_n_304_);
lean_inc(v_m_303_);
v___x_317_ = lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(v_m_303_, v_n_304_, v_x_313_);
v___x_318_ = lp_TensorEngine_TensorEngine_Ops_nsIter___redArg(v_inst_296_, v_inst_297_, v_inst_298_, v_m_303_, v_n_304_, v___x_314_, v___x_315_, v___x_316_, v_steps_305_, v___x_317_);
return v___x_318_;
}
else
{
lean_object* v___x_319_; lean_object* v___x_320_; lean_object* v___x_321_; lean_object* v___x_322_; lean_object* v___x_323_; lean_object* v___x_324_; lean_object* v___x_325_; lean_object* v___x_326_; lean_object* v___x_327_; 
lean_inc_n(v_inst_301_, 2);
v___x_319_ = lp_TensorEngine_TensorEngine_Ops_nsA___redArg(v_inst_301_);
v___x_320_ = lp_TensorEngine_TensorEngine_Ops_nsB___redArg(v_inst_301_, v_inst_300_);
v___x_321_ = lp_TensorEngine_TensorEngine_Ops_nsC___redArg(v_inst_301_);
lean_inc_n(v_n_304_, 5);
lean_inc_n(v_m_303_, 5);
v___x_322_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsTranspose___boxed), 6, 4);
lean_closure_set(v___x_322_, 0, lean_box(0));
lean_closure_set(v___x_322_, 1, v_m_303_);
lean_closure_set(v___x_322_, 2, v_n_304_);
lean_closure_set(v___x_322_, 3, v_x_313_);
v___x_323_ = lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(v_n_304_, v_m_303_, v___x_322_);
lean_inc(v_inst_296_);
v___x_324_ = lp_TensorEngine_TensorEngine_Ops_nsIter___redArg(v_inst_296_, v_inst_297_, v_inst_298_, v_n_304_, v_m_303_, v___x_319_, v___x_320_, v___x_321_, v_steps_305_, v___x_323_);
v___x_325_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_Stored_get___boxed), 7, 5);
lean_closure_set(v___x_325_, 0, lean_box(0));
lean_closure_set(v___x_325_, 1, v_inst_296_);
lean_closure_set(v___x_325_, 2, v_n_304_);
lean_closure_set(v___x_325_, 3, v_m_303_);
lean_closure_set(v___x_325_, 4, v___x_324_);
v___x_326_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsTranspose___boxed), 6, 4);
lean_closure_set(v___x_326_, 0, lean_box(0));
lean_closure_set(v___x_326_, 1, v_n_304_);
lean_closure_set(v___x_326_, 2, v_m_303_);
lean_closure_set(v___x_326_, 3, v___x_325_);
v___x_327_ = lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(v_m_303_, v_n_304_, v___x_326_);
return v___x_327_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored(lean_object* v_00_u03b1_328_, lean_object* v_inst_329_, lean_object* v_inst_330_, lean_object* v_inst_331_, lean_object* v_inst_332_, lean_object* v_inst_333_, lean_object* v_inst_334_, lean_object* v_inst_335_, lean_object* v_m_336_, lean_object* v_n_337_, lean_object* v_steps_338_, lean_object* v_eps_339_, lean_object* v_g_340_){
_start:
{
lean_object* v___x_341_; 
v___x_341_ = lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___redArg(v_inst_329_, v_inst_330_, v_inst_331_, v_inst_332_, v_inst_333_, v_inst_334_, v_inst_335_, v_m_336_, v_n_337_, v_steps_338_, v_eps_339_, v_g_340_);
return v___x_341_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonalise___redArg(lean_object* v_inst_342_, lean_object* v_inst_343_, lean_object* v_inst_344_, lean_object* v_inst_345_, lean_object* v_inst_346_, lean_object* v_inst_347_, lean_object* v_inst_348_, lean_object* v_m_349_, lean_object* v_n_350_, lean_object* v_steps_351_, lean_object* v_eps_352_, lean_object* v_g_353_, lean_object* v_i_354_, lean_object* v_j_355_){
_start:
{
lean_object* v___x_356_; lean_object* v___x_357_; 
lean_inc(v_inst_342_);
v___x_356_ = lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___redArg(v_inst_342_, v_inst_343_, v_inst_344_, v_inst_345_, v_inst_346_, v_inst_347_, v_inst_348_, v_m_349_, v_n_350_, v_steps_351_, v_eps_352_, v_g_353_);
v___x_357_ = lp_TensorEngine_TensorEngine_Ops_Stored_get___redArg(v_inst_342_, v___x_356_, v_i_354_, v_j_355_);
lean_dec_ref(v___x_356_);
lean_dec(v_inst_342_);
return v___x_357_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonalise___redArg___boxed(lean_object* v_inst_358_, lean_object* v_inst_359_, lean_object* v_inst_360_, lean_object* v_inst_361_, lean_object* v_inst_362_, lean_object* v_inst_363_, lean_object* v_inst_364_, lean_object* v_m_365_, lean_object* v_n_366_, lean_object* v_steps_367_, lean_object* v_eps_368_, lean_object* v_g_369_, lean_object* v_i_370_, lean_object* v_j_371_){
_start:
{
lean_object* v_res_372_; 
v_res_372_ = lp_TensorEngine_TensorEngine_Ops_orthogonalise___redArg(v_inst_358_, v_inst_359_, v_inst_360_, v_inst_361_, v_inst_362_, v_inst_363_, v_inst_364_, v_m_365_, v_n_366_, v_steps_367_, v_eps_368_, v_g_369_, v_i_370_, v_j_371_);
lean_dec(v_j_371_);
lean_dec(v_i_370_);
return v_res_372_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonalise(lean_object* v_00_u03b1_373_, lean_object* v_inst_374_, lean_object* v_inst_375_, lean_object* v_inst_376_, lean_object* v_inst_377_, lean_object* v_inst_378_, lean_object* v_inst_379_, lean_object* v_inst_380_, lean_object* v_m_381_, lean_object* v_n_382_, lean_object* v_steps_383_, lean_object* v_eps_384_, lean_object* v_g_385_, lean_object* v_i_386_, lean_object* v_j_387_){
_start:
{
lean_object* v___x_388_; 
v___x_388_ = lp_TensorEngine_TensorEngine_Ops_orthogonalise___redArg(v_inst_374_, v_inst_375_, v_inst_376_, v_inst_377_, v_inst_378_, v_inst_379_, v_inst_380_, v_m_381_, v_n_382_, v_steps_383_, v_eps_384_, v_g_385_, v_i_386_, v_j_387_);
return v___x_388_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonalise___boxed(lean_object* v_00_u03b1_389_, lean_object* v_inst_390_, lean_object* v_inst_391_, lean_object* v_inst_392_, lean_object* v_inst_393_, lean_object* v_inst_394_, lean_object* v_inst_395_, lean_object* v_inst_396_, lean_object* v_m_397_, lean_object* v_n_398_, lean_object* v_steps_399_, lean_object* v_eps_400_, lean_object* v_g_401_, lean_object* v_i_402_, lean_object* v_j_403_){
_start:
{
lean_object* v_res_404_; 
v_res_404_ = lp_TensorEngine_TensorEngine_Ops_orthogonalise(v_00_u03b1_389_, v_inst_390_, v_inst_391_, v_inst_392_, v_inst_393_, v_inst_394_, v_inst_395_, v_inst_396_, v_m_397_, v_n_398_, v_steps_399_, v_eps_400_, v_g_401_, v_i_402_, v_j_403_);
lean_dec(v_j_403_);
lean_dec(v_i_402_);
return v_res_404_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamEma___redArg(lean_object* v_inst_405_, lean_object* v_inst_406_, lean_object* v_inst_407_, lean_object* v_b_408_, lean_object* v_inc_409_, lean_object* v_x_410_){
_start:
{
lean_object* v_zero_411_; uint8_t v_isZero_412_; 
v_zero_411_ = lean_unsigned_to_nat(0u);
v_isZero_412_ = lean_nat_dec_eq(v_x_410_, v_zero_411_);
if (v_isZero_412_ == 1)
{
lean_dec(v_inc_409_);
lean_dec(v_b_408_);
lean_dec(v_inst_407_);
lean_dec(v_inst_406_);
lean_inc(v_inst_405_);
return v_inst_405_;
}
else
{
lean_object* v_one_413_; lean_object* v_n_414_; lean_object* v___x_415_; lean_object* v___x_416_; lean_object* v___x_417_; lean_object* v___x_418_; lean_object* v___x_419_; 
v_one_413_ = lean_unsigned_to_nat(1u);
v_n_414_ = lean_nat_sub(v_x_410_, v_one_413_);
lean_inc(v_inc_409_);
lean_inc(v_b_408_);
lean_inc(v_inst_407_);
lean_inc(v_inst_406_);
v___x_415_ = lp_TensorEngine_TensorEngine_Ops_adamEma___redArg(v_inst_405_, v_inst_406_, v_inst_407_, v_b_408_, v_inc_409_, v_n_414_);
v___x_416_ = lean_apply_2(v_inst_407_, v_b_408_, v___x_415_);
v___x_417_ = lean_nat_add(v_n_414_, v_one_413_);
lean_dec(v_n_414_);
v___x_418_ = lean_apply_1(v_inc_409_, v___x_417_);
v___x_419_ = lean_apply_2(v_inst_406_, v___x_416_, v___x_418_);
return v___x_419_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamEma___redArg___boxed(lean_object* v_inst_420_, lean_object* v_inst_421_, lean_object* v_inst_422_, lean_object* v_b_423_, lean_object* v_inc_424_, lean_object* v_x_425_){
_start:
{
lean_object* v_res_426_; 
v_res_426_ = lp_TensorEngine_TensorEngine_Ops_adamEma___redArg(v_inst_420_, v_inst_421_, v_inst_422_, v_b_423_, v_inc_424_, v_x_425_);
lean_dec(v_x_425_);
lean_dec(v_inst_420_);
return v_res_426_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamEma(lean_object* v_00_u03b1_427_, lean_object* v_inst_428_, lean_object* v_inst_429_, lean_object* v_inst_430_, lean_object* v_b_431_, lean_object* v_inc_432_, lean_object* v_x_433_){
_start:
{
lean_object* v___x_434_; 
v___x_434_ = lp_TensorEngine_TensorEngine_Ops_adamEma___redArg(v_inst_428_, v_inst_429_, v_inst_430_, v_b_431_, v_inc_432_, v_x_433_);
return v___x_434_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamEma___boxed(lean_object* v_00_u03b1_435_, lean_object* v_inst_436_, lean_object* v_inst_437_, lean_object* v_inst_438_, lean_object* v_b_439_, lean_object* v_inc_440_, lean_object* v_x_441_){
_start:
{
lean_object* v_res_442_; 
v_res_442_ = lp_TensorEngine_TensorEngine_Ops_adamEma(v_00_u03b1_435_, v_inst_436_, v_inst_437_, v_inst_438_, v_b_439_, v_inc_440_, v_x_441_);
lean_dec(v_x_441_);
lean_dec(v_inst_436_);
return v_res_442_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasCorrection___redArg(lean_object* v_inst_443_, lean_object* v_inst_444_, lean_object* v_inst_445_, lean_object* v_b_446_, lean_object* v_t_447_){
_start:
{
lean_object* v_ofNat_448_; lean_object* v_rpow_449_; lean_object* v___x_450_; lean_object* v___x_451_; lean_object* v___x_452_; 
v_ofNat_448_ = lean_ctor_get(v_inst_445_, 0);
lean_inc(v_ofNat_448_);
v_rpow_449_ = lean_ctor_get(v_inst_445_, 6);
lean_inc(v_rpow_449_);
lean_dec_ref(v_inst_445_);
v___x_450_ = lean_apply_1(v_ofNat_448_, v_t_447_);
v___x_451_ = lean_apply_2(v_rpow_449_, v_b_446_, v___x_450_);
v___x_452_ = lean_apply_2(v_inst_443_, v_inst_444_, v___x_451_);
return v___x_452_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasCorrection(lean_object* v_00_u03b1_453_, lean_object* v_inst_454_, lean_object* v_inst_455_, lean_object* v_inst_456_, lean_object* v_b_457_, lean_object* v_t_458_){
_start:
{
lean_object* v___x_459_; 
v___x_459_ = lp_TensorEngine_TensorEngine_Ops_biasCorrection___redArg(v_inst_454_, v_inst_455_, v_inst_456_, v_b_457_, v_t_458_);
return v___x_459_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamUpdate___redArg___lam__0(lean_object* v_inst_460_, lean_object* v_inst_461_, lean_object* v_b1_462_, lean_object* v_g_463_, lean_object* v_inst_464_, lean_object* v_k_465_){
_start:
{
lean_object* v___x_466_; lean_object* v___x_467_; lean_object* v___x_468_; 
v___x_466_ = lean_apply_2(v_inst_460_, v_inst_461_, v_b1_462_);
v___x_467_ = lean_apply_1(v_g_463_, v_k_465_);
v___x_468_ = lean_apply_2(v_inst_464_, v___x_466_, v___x_467_);
return v___x_468_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamUpdate___redArg___lam__1(lean_object* v_inst_469_, lean_object* v_inst_470_, lean_object* v_b2_471_, lean_object* v_g_472_, lean_object* v_inst_473_, lean_object* v_k_474_){
_start:
{
lean_object* v___x_475_; lean_object* v___x_476_; lean_object* v___x_477_; lean_object* v___x_478_; 
v___x_475_ = lean_apply_2(v_inst_469_, v_inst_470_, v_b2_471_);
v___x_476_ = lean_apply_1(v_g_472_, v_k_474_);
lean_inc(v_inst_473_);
lean_inc(v___x_476_);
v___x_477_ = lean_apply_2(v_inst_473_, v___x_475_, v___x_476_);
v___x_478_ = lean_apply_2(v_inst_473_, v___x_477_, v___x_476_);
return v___x_478_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamUpdate___redArg(lean_object* v_inst_479_, lean_object* v_inst_480_, lean_object* v_inst_481_, lean_object* v_inst_482_, lean_object* v_inst_483_, lean_object* v_inst_484_, lean_object* v_inst_485_, lean_object* v_b1_486_, lean_object* v_b2_487_, lean_object* v_eps_488_, lean_object* v_g_489_, lean_object* v_t_490_){
_start:
{
lean_object* v_sqrt_491_; lean_object* v___f_492_; lean_object* v___x_493_; lean_object* v___f_494_; lean_object* v___x_495_; lean_object* v___x_496_; lean_object* v___x_497_; lean_object* v___x_498_; lean_object* v___x_499_; lean_object* v___x_500_; lean_object* v___x_501_; lean_object* v___x_502_; 
v_sqrt_491_ = lean_ctor_get(v_inst_485_, 1);
lean_inc(v_sqrt_491_);
lean_inc_n(v_inst_483_, 3);
lean_inc(v_g_489_);
lean_inc_n(v_b1_486_, 2);
lean_inc_n(v_inst_480_, 3);
lean_inc_n(v_inst_482_, 3);
v___f_492_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_adamUpdate___redArg___lam__0), 6, 5);
lean_closure_set(v___f_492_, 0, v_inst_482_);
lean_closure_set(v___f_492_, 1, v_inst_480_);
lean_closure_set(v___f_492_, 2, v_b1_486_);
lean_closure_set(v___f_492_, 3, v_g_489_);
lean_closure_set(v___f_492_, 4, v_inst_483_);
lean_inc_n(v_inst_481_, 2);
v___x_493_ = lp_TensorEngine_TensorEngine_Ops_adamEma___redArg(v_inst_479_, v_inst_481_, v_inst_483_, v_b1_486_, v___f_492_, v_t_490_);
lean_inc_n(v_b2_487_, 2);
v___f_494_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_adamUpdate___redArg___lam__1), 6, 5);
lean_closure_set(v___f_494_, 0, v_inst_482_);
lean_closure_set(v___f_494_, 1, v_inst_480_);
lean_closure_set(v___f_494_, 2, v_b2_487_);
lean_closure_set(v___f_494_, 3, v_g_489_);
lean_closure_set(v___f_494_, 4, v_inst_483_);
lean_inc(v_t_490_);
lean_inc_ref(v_inst_485_);
v___x_495_ = lp_TensorEngine_TensorEngine_Ops_biasCorrection___redArg(v_inst_482_, v_inst_480_, v_inst_485_, v_b1_486_, v_t_490_);
lean_inc_n(v_inst_484_, 2);
v___x_496_ = lean_apply_2(v_inst_484_, v___x_493_, v___x_495_);
v___x_497_ = lp_TensorEngine_TensorEngine_Ops_adamEma___redArg(v_inst_479_, v_inst_481_, v_inst_483_, v_b2_487_, v___f_494_, v_t_490_);
v___x_498_ = lp_TensorEngine_TensorEngine_Ops_biasCorrection___redArg(v_inst_482_, v_inst_480_, v_inst_485_, v_b2_487_, v_t_490_);
v___x_499_ = lean_apply_2(v_inst_484_, v___x_497_, v___x_498_);
v___x_500_ = lean_apply_1(v_sqrt_491_, v___x_499_);
v___x_501_ = lean_apply_2(v_inst_481_, v___x_500_, v_eps_488_);
v___x_502_ = lean_apply_2(v_inst_484_, v___x_496_, v___x_501_);
return v___x_502_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamUpdate___redArg___boxed(lean_object* v_inst_503_, lean_object* v_inst_504_, lean_object* v_inst_505_, lean_object* v_inst_506_, lean_object* v_inst_507_, lean_object* v_inst_508_, lean_object* v_inst_509_, lean_object* v_b1_510_, lean_object* v_b2_511_, lean_object* v_eps_512_, lean_object* v_g_513_, lean_object* v_t_514_){
_start:
{
lean_object* v_res_515_; 
v_res_515_ = lp_TensorEngine_TensorEngine_Ops_adamUpdate___redArg(v_inst_503_, v_inst_504_, v_inst_505_, v_inst_506_, v_inst_507_, v_inst_508_, v_inst_509_, v_b1_510_, v_b2_511_, v_eps_512_, v_g_513_, v_t_514_);
lean_dec(v_inst_503_);
return v_res_515_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamUpdate(lean_object* v_00_u03b1_516_, lean_object* v_inst_517_, lean_object* v_inst_518_, lean_object* v_inst_519_, lean_object* v_inst_520_, lean_object* v_inst_521_, lean_object* v_inst_522_, lean_object* v_inst_523_, lean_object* v_b1_524_, lean_object* v_b2_525_, lean_object* v_eps_526_, lean_object* v_g_527_, lean_object* v_t_528_){
_start:
{
lean_object* v___x_529_; 
v___x_529_ = lp_TensorEngine_TensorEngine_Ops_adamUpdate___redArg(v_inst_517_, v_inst_518_, v_inst_519_, v_inst_520_, v_inst_521_, v_inst_522_, v_inst_523_, v_b1_524_, v_b2_525_, v_eps_526_, v_g_527_, v_t_528_);
return v___x_529_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamUpdate___boxed(lean_object* v_00_u03b1_530_, lean_object* v_inst_531_, lean_object* v_inst_532_, lean_object* v_inst_533_, lean_object* v_inst_534_, lean_object* v_inst_535_, lean_object* v_inst_536_, lean_object* v_inst_537_, lean_object* v_b1_538_, lean_object* v_b2_539_, lean_object* v_eps_540_, lean_object* v_g_541_, lean_object* v_t_542_){
_start:
{
lean_object* v_res_543_; 
v_res_543_ = lp_TensorEngine_TensorEngine_Ops_adamUpdate(v_00_u03b1_530_, v_inst_531_, v_inst_532_, v_inst_533_, v_inst_534_, v_inst_535_, v_inst_536_, v_inst_537_, v_b1_538_, v_b2_539_, v_eps_540_, v_g_541_, v_t_542_);
lean_dec(v_inst_531_);
return v_res_543_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Ops_Updates(uint8_t builtin) {
lean_object * res;
if (_G_initialized) return lean_io_result_mk_ok(lean_box(0));
_G_initialized = true;
lean_initialize_runtime_module();
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Ops(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
