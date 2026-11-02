// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.MoeTrainExec
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Blocks.MoeTrainTie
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
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_wblk___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_finProdFinEquiv___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hix___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hix___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hix(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hix___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtW0___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtW0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hix___redArg(lean_object* v_df_1_, lean_object* v_N_2_, lean_object* v_j_3_, lean_object* v_e_4_, lean_object* v_c_5_){
_start:
{
lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v_toFun_8_; lean_object* v___x_10_; uint8_t v_isShared_11_; uint8_t v_isSharedCheck_27_; 
v___x_6_ = lean_nat_mul(v_N_2_, v_df_1_);
v___x_7_ = lp_mathlib_finProdFinEquiv___redArg(v_df_1_);
v_toFun_8_ = lean_ctor_get(v___x_7_, 0);
v_isSharedCheck_27_ = !lean_is_exclusive(v___x_7_);
if (v_isSharedCheck_27_ == 0)
{
lean_object* v_unused_28_; 
v_unused_28_ = lean_ctor_get(v___x_7_, 1);
lean_dec(v_unused_28_);
v___x_10_ = v___x_7_;
v_isShared_11_ = v_isSharedCheck_27_;
goto v_resetjp_9_;
}
else
{
lean_inc(v_toFun_8_);
lean_dec(v___x_7_);
v___x_10_ = lean_box(0);
v_isShared_11_ = v_isSharedCheck_27_;
goto v_resetjp_9_;
}
v_resetjp_9_:
{
lean_object* v___x_12_; lean_object* v_toFun_13_; lean_object* v___x_15_; uint8_t v_isShared_16_; uint8_t v_isSharedCheck_25_; 
v___x_12_ = lp_mathlib_finProdFinEquiv___redArg(v___x_6_);
v_toFun_13_ = lean_ctor_get(v___x_12_, 0);
v_isSharedCheck_25_ = !lean_is_exclusive(v___x_12_);
if (v_isSharedCheck_25_ == 0)
{
lean_object* v_unused_26_; 
v_unused_26_ = lean_ctor_get(v___x_12_, 1);
lean_dec(v_unused_26_);
v___x_15_ = v___x_12_;
v_isShared_16_ = v_isSharedCheck_25_;
goto v_resetjp_14_;
}
else
{
lean_inc(v_toFun_13_);
lean_dec(v___x_12_);
v___x_15_ = lean_box(0);
v_isShared_16_ = v_isSharedCheck_25_;
goto v_resetjp_14_;
}
v_resetjp_14_:
{
lean_object* v___x_18_; 
if (v_isShared_16_ == 0)
{
lean_ctor_set(v___x_15_, 1, v_c_5_);
lean_ctor_set(v___x_15_, 0, v_e_4_);
v___x_18_ = v___x_15_;
goto v_reusejp_17_;
}
else
{
lean_object* v_reuseFailAlloc_24_; 
v_reuseFailAlloc_24_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_24_, 0, v_e_4_);
lean_ctor_set(v_reuseFailAlloc_24_, 1, v_c_5_);
v___x_18_ = v_reuseFailAlloc_24_;
goto v_reusejp_17_;
}
v_reusejp_17_:
{
lean_object* v___x_19_; lean_object* v___x_21_; 
v___x_19_ = lean_apply_1(v_toFun_8_, v___x_18_);
if (v_isShared_11_ == 0)
{
lean_ctor_set(v___x_10_, 1, v___x_19_);
lean_ctor_set(v___x_10_, 0, v_j_3_);
v___x_21_ = v___x_10_;
goto v_reusejp_20_;
}
else
{
lean_object* v_reuseFailAlloc_23_; 
v_reuseFailAlloc_23_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_23_, 0, v_j_3_);
lean_ctor_set(v_reuseFailAlloc_23_, 1, v___x_19_);
v___x_21_ = v_reuseFailAlloc_23_;
goto v_reusejp_20_;
}
v_reusejp_20_:
{
lean_object* v___x_22_; 
v___x_22_ = lean_apply_1(v_toFun_13_, v___x_21_);
return v___x_22_;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hix___redArg___boxed(lean_object* v_df_29_, lean_object* v_N_30_, lean_object* v_j_31_, lean_object* v_e_32_, lean_object* v_c_33_){
_start:
{
lean_object* v_res_34_; 
v_res_34_ = lp_TensorEngine_TensorEngine_Blocks_hix___redArg(v_df_29_, v_N_30_, v_j_31_, v_e_32_, v_c_33_);
lean_dec(v_N_30_);
return v_res_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hix(lean_object* v_df_35_, lean_object* v_N_36_, lean_object* v_m_37_, lean_object* v_j_38_, lean_object* v_e_39_, lean_object* v_c_40_){
_start:
{
lean_object* v___x_41_; lean_object* v___x_42_; lean_object* v_toFun_43_; lean_object* v___x_45_; uint8_t v_isShared_46_; uint8_t v_isSharedCheck_62_; 
v___x_41_ = lean_nat_mul(v_N_36_, v_df_35_);
v___x_42_ = lp_mathlib_finProdFinEquiv___redArg(v_df_35_);
v_toFun_43_ = lean_ctor_get(v___x_42_, 0);
v_isSharedCheck_62_ = !lean_is_exclusive(v___x_42_);
if (v_isSharedCheck_62_ == 0)
{
lean_object* v_unused_63_; 
v_unused_63_ = lean_ctor_get(v___x_42_, 1);
lean_dec(v_unused_63_);
v___x_45_ = v___x_42_;
v_isShared_46_ = v_isSharedCheck_62_;
goto v_resetjp_44_;
}
else
{
lean_inc(v_toFun_43_);
lean_dec(v___x_42_);
v___x_45_ = lean_box(0);
v_isShared_46_ = v_isSharedCheck_62_;
goto v_resetjp_44_;
}
v_resetjp_44_:
{
lean_object* v___x_47_; lean_object* v_toFun_48_; lean_object* v___x_50_; uint8_t v_isShared_51_; uint8_t v_isSharedCheck_60_; 
v___x_47_ = lp_mathlib_finProdFinEquiv___redArg(v___x_41_);
v_toFun_48_ = lean_ctor_get(v___x_47_, 0);
v_isSharedCheck_60_ = !lean_is_exclusive(v___x_47_);
if (v_isSharedCheck_60_ == 0)
{
lean_object* v_unused_61_; 
v_unused_61_ = lean_ctor_get(v___x_47_, 1);
lean_dec(v_unused_61_);
v___x_50_ = v___x_47_;
v_isShared_51_ = v_isSharedCheck_60_;
goto v_resetjp_49_;
}
else
{
lean_inc(v_toFun_48_);
lean_dec(v___x_47_);
v___x_50_ = lean_box(0);
v_isShared_51_ = v_isSharedCheck_60_;
goto v_resetjp_49_;
}
v_resetjp_49_:
{
lean_object* v___x_53_; 
if (v_isShared_51_ == 0)
{
lean_ctor_set(v___x_50_, 1, v_c_40_);
lean_ctor_set(v___x_50_, 0, v_e_39_);
v___x_53_ = v___x_50_;
goto v_reusejp_52_;
}
else
{
lean_object* v_reuseFailAlloc_59_; 
v_reuseFailAlloc_59_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_59_, 0, v_e_39_);
lean_ctor_set(v_reuseFailAlloc_59_, 1, v_c_40_);
v___x_53_ = v_reuseFailAlloc_59_;
goto v_reusejp_52_;
}
v_reusejp_52_:
{
lean_object* v___x_54_; lean_object* v___x_56_; 
v___x_54_ = lean_apply_1(v_toFun_43_, v___x_53_);
if (v_isShared_46_ == 0)
{
lean_ctor_set(v___x_45_, 1, v___x_54_);
lean_ctor_set(v___x_45_, 0, v_j_38_);
v___x_56_ = v___x_45_;
goto v_reusejp_55_;
}
else
{
lean_object* v_reuseFailAlloc_58_; 
v_reuseFailAlloc_58_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_58_, 0, v_j_38_);
lean_ctor_set(v_reuseFailAlloc_58_, 1, v___x_54_);
v___x_56_ = v_reuseFailAlloc_58_;
goto v_reusejp_55_;
}
v_reusejp_55_:
{
lean_object* v___x_57_; 
v___x_57_ = lean_apply_1(v_toFun_48_, v___x_56_);
return v___x_57_;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hix___boxed(lean_object* v_df_64_, lean_object* v_N_65_, lean_object* v_m_66_, lean_object* v_j_67_, lean_object* v_e_68_, lean_object* v_c_69_){
_start:
{
lean_object* v_res_70_; 
v_res_70_ = lp_TensorEngine_TensorEngine_Blocks_hix(v_df_64_, v_N_65_, v_m_66_, v_j_67_, v_e_68_, v_c_69_);
lean_dec(v_m_66_);
lean_dec(v_N_65_);
return v_res_70_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtW0___redArg(lean_object* v_ds_71_, lean_object* v_df_72_, lean_object* v_N_73_, lean_object* v_m_74_, lean_object* v_Wd_75_){
_start:
{
lean_object* v___x_76_; lean_object* v___x_77_; lean_object* v___x_78_; lean_object* v___x_79_; lean_object* v___x_80_; lean_object* v___x_81_; lean_object* v___x_82_; lean_object* v___x_83_; lean_object* v___x_84_; lean_object* v___x_85_; lean_object* v___x_86_; 
v___x_76_ = lean_nat_mul(v_N_73_, v_df_72_);
v___x_77_ = lean_nat_add(v_ds_71_, v___x_76_);
lean_dec(v___x_76_);
v___x_78_ = lean_nat_add(v___x_77_, v_N_73_);
lean_dec(v___x_77_);
v___x_79_ = lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg(v_ds_71_, v_df_72_, v_N_73_);
v___x_80_ = lean_unsigned_to_nat(1u);
lean_inc_n(v_Wd_75_, 2);
lean_inc_n(v_m_74_, 2);
lean_inc_ref_n(v___x_79_, 2);
lean_inc_n(v___x_78_, 2);
v___x_81_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_wblk___boxed), 7, 5);
lean_closure_set(v___x_81_, 0, v___x_78_);
lean_closure_set(v___x_81_, 1, v___x_79_);
lean_closure_set(v___x_81_, 2, v_m_74_);
lean_closure_set(v___x_81_, 3, v_Wd_75_);
lean_closure_set(v___x_81_, 4, v___x_80_);
v___x_82_ = lean_unsigned_to_nat(2u);
v___x_83_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_wblk___boxed), 7, 5);
lean_closure_set(v___x_83_, 0, v___x_78_);
lean_closure_set(v___x_83_, 1, v___x_79_);
lean_closure_set(v___x_83_, 2, v_m_74_);
lean_closure_set(v___x_83_, 3, v_Wd_75_);
lean_closure_set(v___x_83_, 4, v___x_82_);
v___x_84_ = lean_unsigned_to_nat(3u);
v___x_85_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_wblk___boxed), 7, 5);
lean_closure_set(v___x_85_, 0, v___x_78_);
lean_closure_set(v___x_85_, 1, v___x_79_);
lean_closure_set(v___x_85_, 2, v_m_74_);
lean_closure_set(v___x_85_, 3, v_Wd_75_);
lean_closure_set(v___x_85_, 4, v___x_84_);
v___x_86_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_86_, 0, v___x_81_);
lean_ctor_set(v___x_86_, 1, v___x_83_);
lean_ctor_set(v___x_86_, 2, v___x_85_);
return v___x_86_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtW0(lean_object* v_ds_87_, lean_object* v_df_88_, lean_object* v_N_89_, lean_object* v_hds_90_, lean_object* v_m_91_, lean_object* v_Wd_92_){
_start:
{
lean_object* v___x_93_; 
v___x_93_ = lp_TensorEngine_TensorEngine_Blocks_mtW0___redArg(v_ds_87_, v_df_88_, v_N_89_, v_m_91_, v_Wd_92_);
return v___x_93_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_MoeTrainTie(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_MoeTrainExec(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_MoeTrainTie(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
