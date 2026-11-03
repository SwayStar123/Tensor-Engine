// Lean compiler output
// Module: TensorEngine.Soundness.Basic
// Imports: public import Init public meta import Init public import TensorEngine.OpsReal public import TensorEngine.Soundness.Statement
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
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
uint8_t lp_TensorEngine_TensorEngine_Soundness_instDecidableEqKind(uint8_t, uint8_t);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rank___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rank___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rank(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rank___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_hidL___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_hidL___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_hidL(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_hidL___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Basic_0__TensorEngine_Soundness_xstarQ_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Basic_0__TensorEngine_Soundness_xstarQ_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Basic_0__TensorEngine_Soundness_xstarQ_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Basic_0__TensorEngine_Soundness_Setup_pre_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Basic_0__TensorEngine_Soundness_Setup_pre_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Basic_0__TensorEngine_Soundness_Setup_pre_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Basic_0__TensorEngine_Soundness_Setup_pre_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_withLinLoss___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_withLinLoss___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_withLinLoss(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_withLinLoss___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rank___redArg(lean_object* v_i_1_){
_start:
{
lean_object* v_fst_2_; lean_object* v_snd_3_; lean_object* v___x_4_; lean_object* v___x_5_; uint8_t v___x_6_; uint8_t v___x_7_; uint8_t v___x_8_; 
v_fst_2_ = lean_ctor_get(v_i_1_, 0);
v_snd_3_ = lean_ctor_get(v_i_1_, 1);
v___x_4_ = lean_unsigned_to_nat(2u);
v___x_5_ = lean_nat_mul(v___x_4_, v_fst_2_);
v___x_6_ = 0;
v___x_7_ = lean_unbox(v_snd_3_);
v___x_8_ = lp_TensorEngine_TensorEngine_Soundness_instDecidableEqKind(v___x_7_, v___x_6_);
if (v___x_8_ == 0)
{
lean_object* v___x_9_; lean_object* v___x_10_; 
v___x_9_ = lean_unsigned_to_nat(1u);
v___x_10_ = lean_nat_add(v___x_5_, v___x_9_);
lean_dec(v___x_5_);
return v___x_10_;
}
else
{
return v___x_5_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rank___redArg___boxed(lean_object* v_i_11_){
_start:
{
lean_object* v_res_12_; 
v_res_12_ = lp_TensorEngine_TensorEngine_Soundness_rank___redArg(v_i_11_);
lean_dec_ref(v_i_11_);
return v_res_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rank(lean_object* v_k_13_, lean_object* v_i_14_){
_start:
{
lean_object* v___x_15_; 
v___x_15_ = lp_TensorEngine_TensorEngine_Soundness_rank___redArg(v_i_14_);
return v___x_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rank___boxed(lean_object* v_k_16_, lean_object* v_i_17_){
_start:
{
lean_object* v_res_18_; 
v_res_18_ = lp_TensorEngine_TensorEngine_Soundness_rank(v_k_16_, v_i_17_);
lean_dec_ref(v_i_17_);
lean_dec(v_k_16_);
return v_res_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_hidL___redArg(lean_object* v_m_19_){
_start:
{
lean_object* v___x_20_; lean_object* v___x_21_; 
v___x_20_ = lean_unsigned_to_nat(1u);
v___x_21_ = lean_nat_add(v_m_19_, v___x_20_);
return v___x_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_hidL___redArg___boxed(lean_object* v_m_22_){
_start:
{
lean_object* v_res_23_; 
v_res_23_ = lp_TensorEngine_TensorEngine_Soundness_hidL___redArg(v_m_22_);
lean_dec(v_m_22_);
return v_res_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_hidL(lean_object* v_k_24_, lean_object* v_m_25_){
_start:
{
lean_object* v___x_26_; 
v___x_26_ = lp_TensorEngine_TensorEngine_Soundness_hidL___redArg(v_m_25_);
return v___x_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_hidL___boxed(lean_object* v_k_27_, lean_object* v_m_28_){
_start:
{
lean_object* v_res_29_; 
v_res_29_ = lp_TensorEngine_TensorEngine_Soundness_hidL(v_k_27_, v_m_28_);
lean_dec(v_m_28_);
lean_dec(v_k_27_);
return v_res_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Basic_0__TensorEngine_Soundness_xstarQ_match__1_splitter___redArg(lean_object* v_x_30_, lean_object* v_h__1_31_, lean_object* v_h__2_32_){
_start:
{
lean_object* v_snd_33_; uint8_t v___x_34_; 
v_snd_33_ = lean_ctor_get(v_x_30_, 1);
v___x_34_ = lean_unbox(v_snd_33_);
if (v___x_34_ == 0)
{
lean_object* v_fst_35_; lean_object* v___x_36_; 
lean_dec(v_h__2_32_);
v_fst_35_ = lean_ctor_get(v_x_30_, 0);
lean_inc(v_fst_35_);
lean_dec_ref(v_x_30_);
v___x_36_ = lean_apply_1(v_h__1_31_, v_fst_35_);
return v___x_36_;
}
else
{
lean_object* v_fst_37_; lean_object* v___x_38_; 
lean_dec(v_h__1_31_);
v_fst_37_ = lean_ctor_get(v_x_30_, 0);
lean_inc(v_fst_37_);
lean_dec_ref(v_x_30_);
v___x_38_ = lean_apply_1(v_h__2_32_, v_fst_37_);
return v___x_38_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Basic_0__TensorEngine_Soundness_xstarQ_match__1_splitter(lean_object* v_k_39_, lean_object* v_motive_40_, lean_object* v_x_41_, lean_object* v_h__1_42_, lean_object* v_h__2_43_){
_start:
{
lean_object* v_snd_44_; uint8_t v___x_45_; 
v_snd_44_ = lean_ctor_get(v_x_41_, 1);
v___x_45_ = lean_unbox(v_snd_44_);
if (v___x_45_ == 0)
{
lean_object* v_fst_46_; lean_object* v___x_47_; 
lean_dec(v_h__2_43_);
v_fst_46_ = lean_ctor_get(v_x_41_, 0);
lean_inc(v_fst_46_);
lean_dec_ref(v_x_41_);
v___x_47_ = lean_apply_1(v_h__1_42_, v_fst_46_);
return v___x_47_;
}
else
{
lean_object* v_fst_48_; lean_object* v___x_49_; 
lean_dec(v_h__1_42_);
v_fst_48_ = lean_ctor_get(v_x_41_, 0);
lean_inc(v_fst_48_);
lean_dec_ref(v_x_41_);
v___x_49_ = lean_apply_1(v_h__2_43_, v_fst_48_);
return v___x_49_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Basic_0__TensorEngine_Soundness_xstarQ_match__1_splitter___boxed(lean_object* v_k_50_, lean_object* v_motive_51_, lean_object* v_x_52_, lean_object* v_h__1_53_, lean_object* v_h__2_54_){
_start:
{
lean_object* v_res_55_; 
v_res_55_ = lp_TensorEngine___private_TensorEngine_Soundness_Basic_0__TensorEngine_Soundness_xstarQ_match__1_splitter(v_k_50_, v_motive_51_, v_x_52_, v_h__1_53_, v_h__2_54_);
lean_dec(v_k_50_);
return v_res_55_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Basic_0__TensorEngine_Soundness_Setup_pre_match__1_splitter___redArg(lean_object* v_x_56_, lean_object* v_h__1_57_, lean_object* v_h__2_58_){
_start:
{
lean_object* v_zero_59_; uint8_t v_isZero_60_; 
v_zero_59_ = lean_unsigned_to_nat(0u);
v_isZero_60_ = lean_nat_dec_eq(v_x_56_, v_zero_59_);
if (v_isZero_60_ == 1)
{
lean_object* v___x_61_; lean_object* v___x_62_; 
lean_dec(v_h__2_58_);
v___x_61_ = lean_box(0);
v___x_62_ = lean_apply_1(v_h__1_57_, v___x_61_);
return v___x_62_;
}
else
{
lean_object* v_one_63_; lean_object* v_n_64_; lean_object* v___x_65_; 
lean_dec(v_h__1_57_);
v_one_63_ = lean_unsigned_to_nat(1u);
v_n_64_ = lean_nat_sub(v_x_56_, v_one_63_);
v___x_65_ = lean_apply_1(v_h__2_58_, v_n_64_);
return v___x_65_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Basic_0__TensorEngine_Soundness_Setup_pre_match__1_splitter___redArg___boxed(lean_object* v_x_66_, lean_object* v_h__1_67_, lean_object* v_h__2_68_){
_start:
{
lean_object* v_res_69_; 
v_res_69_ = lp_TensorEngine___private_TensorEngine_Soundness_Basic_0__TensorEngine_Soundness_Setup_pre_match__1_splitter___redArg(v_x_66_, v_h__1_67_, v_h__2_68_);
lean_dec(v_x_66_);
return v_res_69_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Basic_0__TensorEngine_Soundness_Setup_pre_match__1_splitter(lean_object* v_motive_70_, lean_object* v_x_71_, lean_object* v_h__1_72_, lean_object* v_h__2_73_){
_start:
{
lean_object* v_zero_74_; uint8_t v_isZero_75_; 
v_zero_74_ = lean_unsigned_to_nat(0u);
v_isZero_75_ = lean_nat_dec_eq(v_x_71_, v_zero_74_);
if (v_isZero_75_ == 1)
{
lean_object* v___x_76_; lean_object* v___x_77_; 
lean_dec(v_h__2_73_);
v___x_76_ = lean_box(0);
v___x_77_ = lean_apply_1(v_h__1_72_, v___x_76_);
return v___x_77_;
}
else
{
lean_object* v_one_78_; lean_object* v_n_79_; lean_object* v___x_80_; 
lean_dec(v_h__1_72_);
v_one_78_ = lean_unsigned_to_nat(1u);
v_n_79_ = lean_nat_sub(v_x_71_, v_one_78_);
v___x_80_ = lean_apply_1(v_h__2_73_, v_n_79_);
return v___x_80_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Basic_0__TensorEngine_Soundness_Setup_pre_match__1_splitter___boxed(lean_object* v_motive_81_, lean_object* v_x_82_, lean_object* v_h__1_83_, lean_object* v_h__2_84_){
_start:
{
lean_object* v_res_85_; 
v_res_85_ = lp_TensorEngine___private_TensorEngine_Soundness_Basic_0__TensorEngine_Soundness_Setup_pre_match__1_splitter(v_motive_81_, v_x_82_, v_h__1_83_, v_h__2_84_);
lean_dec(v_x_82_);
return v_res_85_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_withLinLoss___redArg___lam__0(lean_object* v_s_86_, lean_object* v_y_87_){
_start:
{
lean_object* v___f_88_; 
v___f_88_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_88_, 0, v_s_86_);
lean_closure_set(v___f_88_, 1, v_y_87_);
return v___f_88_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_withLinLoss___redArg(lean_object* v_S_89_, lean_object* v_s_90_){
_start:
{
lean_object* v_x_91_; lean_object* v_00_u03c6_92_; uint8_t v_opt_93_; lean_object* v_c_94_; lean_object* v_00_u03b5_u2080_95_; lean_object* v___x_97_; uint8_t v_isShared_98_; uint8_t v_isSharedCheck_103_; 
v_x_91_ = lean_ctor_get(v_S_89_, 0);
v_00_u03c6_92_ = lean_ctor_get(v_S_89_, 1);
v_opt_93_ = lean_ctor_get_uint8(v_S_89_, sizeof(void*)*5);
v_c_94_ = lean_ctor_get(v_S_89_, 3);
v_00_u03b5_u2080_95_ = lean_ctor_get(v_S_89_, 4);
v_isSharedCheck_103_ = !lean_is_exclusive(v_S_89_);
if (v_isSharedCheck_103_ == 0)
{
lean_object* v_unused_104_; 
v_unused_104_ = lean_ctor_get(v_S_89_, 2);
lean_dec(v_unused_104_);
v___x_97_ = v_S_89_;
v_isShared_98_ = v_isSharedCheck_103_;
goto v_resetjp_96_;
}
else
{
lean_inc(v_00_u03b5_u2080_95_);
lean_inc(v_c_94_);
lean_inc(v_00_u03c6_92_);
lean_inc(v_x_91_);
lean_dec(v_S_89_);
v___x_97_ = lean_box(0);
v_isShared_98_ = v_isSharedCheck_103_;
goto v_resetjp_96_;
}
v_resetjp_96_:
{
lean_object* v___f_99_; lean_object* v___x_101_; 
v___f_99_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_Setup_withLinLoss___redArg___lam__0), 2, 1);
lean_closure_set(v___f_99_, 0, v_s_90_);
if (v_isShared_98_ == 0)
{
lean_ctor_set(v___x_97_, 2, v___f_99_);
v___x_101_ = v___x_97_;
goto v_reusejp_100_;
}
else
{
lean_object* v_reuseFailAlloc_102_; 
v_reuseFailAlloc_102_ = lean_alloc_ctor(0, 5, 1);
lean_ctor_set(v_reuseFailAlloc_102_, 0, v_x_91_);
lean_ctor_set(v_reuseFailAlloc_102_, 1, v_00_u03c6_92_);
lean_ctor_set(v_reuseFailAlloc_102_, 2, v___f_99_);
lean_ctor_set(v_reuseFailAlloc_102_, 3, v_c_94_);
lean_ctor_set(v_reuseFailAlloc_102_, 4, v_00_u03b5_u2080_95_);
lean_ctor_set_uint8(v_reuseFailAlloc_102_, sizeof(void*)*5, v_opt_93_);
v___x_101_ = v_reuseFailAlloc_102_;
goto v_reusejp_100_;
}
v_reusejp_100_:
{
return v___x_101_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_withLinLoss(lean_object* v_k_105_, lean_object* v_d_106_, lean_object* v_S_107_, lean_object* v_s_108_){
_start:
{
lean_object* v___x_109_; 
v___x_109_ = lp_TensorEngine_TensorEngine_Soundness_Setup_withLinLoss___redArg(v_S_107_, v_s_108_);
return v___x_109_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_withLinLoss___boxed(lean_object* v_k_110_, lean_object* v_d_111_, lean_object* v_S_112_, lean_object* v_s_113_){
_start:
{
lean_object* v_res_114_; 
v_res_114_ = lp_TensorEngine_TensorEngine_Soundness_Setup_withLinLoss(v_k_110_, v_d_111_, v_S_112_, v_s_113_);
lean_dec(v_d_111_);
lean_dec(v_k_110_);
return v_res_114_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_OpsReal(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_Statement(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Soundness_Basic(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_OpsReal(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Soundness_Statement(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
