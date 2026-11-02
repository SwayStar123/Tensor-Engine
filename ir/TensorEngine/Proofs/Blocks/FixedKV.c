// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.FixedKV
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.Blocks.AttnWitness public import TensorEngine.Proofs.Blocks.CondLLN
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
lean_object* l_instDecidableEqFin___boxed(lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
uint8_t l_instDecidableEqProd___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_mathlib_finProdFinEquiv___redArg(lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_mathlib_Finset_image___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Equiv_symm___redArg(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_attnR0___redArg(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_mqaT___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mqaT___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mqaT___redArg___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mqaT___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mqaT(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_flatS___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_flatS___lam__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_flatS(lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_mqaK0___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_mqaK0___redArg___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mqaK0___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mqaK0___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mqaK0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mqaK0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mqaX0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mqaX0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_mqaT___redArg___lam__0(lean_object* v_dh_1_, lean_object* v_m_2_, lean_object* v_a_3_, lean_object* v_b_4_){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; uint8_t v___x_8_; 
lean_inc(v_dh_1_);
v___x_5_ = lean_alloc_closure((void*)(l_instDecidableEqFin___boxed), 3, 1);
lean_closure_set(v___x_5_, 0, v_dh_1_);
v___x_6_ = lean_nat_mul(v_m_2_, v_dh_1_);
lean_dec(v_dh_1_);
v___x_7_ = lean_alloc_closure((void*)(l_instDecidableEqFin___boxed), 3, 1);
lean_closure_set(v___x_7_, 0, v___x_6_);
v___x_8_ = l_instDecidableEqProd___redArg(v___x_5_, v___x_7_, v_a_3_, v_b_4_);
return v___x_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mqaT___redArg___lam__0___boxed(lean_object* v_dh_9_, lean_object* v_m_10_, lean_object* v_a_11_, lean_object* v_b_12_){
_start:
{
uint8_t v_res_13_; lean_object* v_r_14_; 
v_res_13_ = lp_TensorEngine_TensorEngine_Blocks_mqaT___redArg___lam__0(v_dh_9_, v_m_10_, v_a_11_, v_b_12_);
lean_dec(v_m_10_);
v_r_14_ = lean_box(v_res_13_);
return v_r_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mqaT___redArg___lam__1(lean_object* v_i_15_, lean_object* v_dh_16_, lean_object* v_j_x27_17_){
_start:
{
lean_object* v_fst_18_; lean_object* v_snd_19_; lean_object* v___x_21_; uint8_t v_isShared_22_; uint8_t v_isSharedCheck_37_; 
v_fst_18_ = lean_ctor_get(v_i_15_, 0);
v_snd_19_ = lean_ctor_get(v_i_15_, 1);
v_isSharedCheck_37_ = !lean_is_exclusive(v_i_15_);
if (v_isSharedCheck_37_ == 0)
{
v___x_21_ = v_i_15_;
v_isShared_22_ = v_isSharedCheck_37_;
goto v_resetjp_20_;
}
else
{
lean_inc(v_snd_19_);
lean_inc(v_fst_18_);
lean_dec(v_i_15_);
v___x_21_ = lean_box(0);
v_isShared_22_ = v_isSharedCheck_37_;
goto v_resetjp_20_;
}
v_resetjp_20_:
{
lean_object* v___x_23_; lean_object* v_toFun_24_; lean_object* v___x_26_; uint8_t v_isShared_27_; uint8_t v_isSharedCheck_35_; 
v___x_23_ = lp_mathlib_finProdFinEquiv___redArg(v_dh_16_);
v_toFun_24_ = lean_ctor_get(v___x_23_, 0);
v_isSharedCheck_35_ = !lean_is_exclusive(v___x_23_);
if (v_isSharedCheck_35_ == 0)
{
lean_object* v_unused_36_; 
v_unused_36_ = lean_ctor_get(v___x_23_, 1);
lean_dec(v_unused_36_);
v___x_26_ = v___x_23_;
v_isShared_27_ = v_isSharedCheck_35_;
goto v_resetjp_25_;
}
else
{
lean_inc(v_toFun_24_);
lean_dec(v___x_23_);
v___x_26_ = lean_box(0);
v_isShared_27_ = v_isSharedCheck_35_;
goto v_resetjp_25_;
}
v_resetjp_25_:
{
lean_object* v___x_29_; 
if (v_isShared_22_ == 0)
{
lean_ctor_set(v___x_21_, 1, v_fst_18_);
lean_ctor_set(v___x_21_, 0, v_j_x27_17_);
v___x_29_ = v___x_21_;
goto v_reusejp_28_;
}
else
{
lean_object* v_reuseFailAlloc_34_; 
v_reuseFailAlloc_34_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_34_, 0, v_j_x27_17_);
lean_ctor_set(v_reuseFailAlloc_34_, 1, v_fst_18_);
v___x_29_ = v_reuseFailAlloc_34_;
goto v_reusejp_28_;
}
v_reusejp_28_:
{
lean_object* v___x_30_; lean_object* v___x_32_; 
v___x_30_ = lean_apply_1(v_toFun_24_, v___x_29_);
if (v_isShared_27_ == 0)
{
lean_ctor_set(v___x_26_, 1, v___x_30_);
lean_ctor_set(v___x_26_, 0, v_snd_19_);
v___x_32_ = v___x_26_;
goto v_reusejp_31_;
}
else
{
lean_object* v_reuseFailAlloc_33_; 
v_reuseFailAlloc_33_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_33_, 0, v_snd_19_);
lean_ctor_set(v_reuseFailAlloc_33_, 1, v___x_30_);
v___x_32_ = v_reuseFailAlloc_33_;
goto v_reusejp_31_;
}
v_reusejp_31_:
{
return v___x_32_;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mqaT___redArg(lean_object* v_dh_38_, lean_object* v_m_39_, lean_object* v_i_40_){
_start:
{
lean_object* v___f_41_; lean_object* v___f_42_; lean_object* v___x_43_; lean_object* v___x_44_; 
lean_inc(v_m_39_);
lean_inc(v_dh_38_);
v___f_41_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_mqaT___redArg___lam__0___boxed), 4, 2);
lean_closure_set(v___f_41_, 0, v_dh_38_);
lean_closure_set(v___f_41_, 1, v_m_39_);
v___f_42_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_mqaT___redArg___lam__1), 3, 2);
lean_closure_set(v___f_42_, 0, v_i_40_);
lean_closure_set(v___f_42_, 1, v_dh_38_);
v___x_43_ = l_List_finRange(v_m_39_);
v___x_44_ = lp_mathlib_Finset_image___redArg(v___f_41_, v___f_42_, v___x_43_);
return v___x_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mqaT(lean_object* v_dh_45_, lean_object* v_m_46_, lean_object* v_hdh_47_, lean_object* v_i_48_){
_start:
{
lean_object* v___x_49_; 
v___x_49_ = lp_TensorEngine_TensorEngine_Blocks_mqaT___redArg(v_dh_45_, v_m_46_, v_i_48_);
return v___x_49_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_flatS___lam__0(lean_object* v_00_u03ba_50_, lean_object* v_p_51_, lean_object* v_c_52_){
_start:
{
lean_object* v___x_53_; lean_object* v___x_54_; 
v___x_53_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_53_, 0, v_p_51_);
lean_ctor_set(v___x_53_, 1, v_c_52_);
v___x_54_ = lean_apply_1(v_00_u03ba_50_, v___x_53_);
return v___x_54_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_flatS___lam__1(lean_object* v_dh_55_, lean_object* v_00_u03be_56_, lean_object* v_t_57_, lean_object* v_c_58_){
_start:
{
lean_object* v___x_59_; lean_object* v_toFun_60_; lean_object* v___x_62_; uint8_t v_isShared_63_; uint8_t v_isSharedCheck_69_; 
v___x_59_ = lp_mathlib_finProdFinEquiv___redArg(v_dh_55_);
v_toFun_60_ = lean_ctor_get(v___x_59_, 0);
v_isSharedCheck_69_ = !lean_is_exclusive(v___x_59_);
if (v_isSharedCheck_69_ == 0)
{
lean_object* v_unused_70_; 
v_unused_70_ = lean_ctor_get(v___x_59_, 1);
lean_dec(v_unused_70_);
v___x_62_ = v___x_59_;
v_isShared_63_ = v_isSharedCheck_69_;
goto v_resetjp_61_;
}
else
{
lean_inc(v_toFun_60_);
lean_dec(v___x_59_);
v___x_62_ = lean_box(0);
v_isShared_63_ = v_isSharedCheck_69_;
goto v_resetjp_61_;
}
v_resetjp_61_:
{
lean_object* v___x_65_; 
if (v_isShared_63_ == 0)
{
lean_ctor_set(v___x_62_, 1, v_c_58_);
lean_ctor_set(v___x_62_, 0, v_t_57_);
v___x_65_ = v___x_62_;
goto v_reusejp_64_;
}
else
{
lean_object* v_reuseFailAlloc_68_; 
v_reuseFailAlloc_68_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_68_, 0, v_t_57_);
lean_ctor_set(v_reuseFailAlloc_68_, 1, v_c_58_);
v___x_65_ = v_reuseFailAlloc_68_;
goto v_reusejp_64_;
}
v_reusejp_64_:
{
lean_object* v___x_66_; lean_object* v___x_67_; 
v___x_66_ = lean_apply_1(v_toFun_60_, v___x_65_);
v___x_67_ = lean_apply_1(v_00_u03be_56_, v___x_66_);
return v___x_67_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_flatS(lean_object* v_dh_71_, lean_object* v_S_72_, lean_object* v_00_u03ba_73_, lean_object* v_00_u03be_74_){
_start:
{
lean_object* v___f_75_; lean_object* v___f_76_; lean_object* v___x_77_; 
v___f_75_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_flatS___lam__0), 3, 1);
lean_closure_set(v___f_75_, 0, v_00_u03ba_73_);
v___f_76_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_flatS___lam__1), 4, 2);
lean_closure_set(v___f_76_, 0, v_dh_71_);
lean_closure_set(v___f_76_, 1, v_00_u03be_74_);
v___x_77_ = lean_apply_2(v_S_72_, v___f_75_, v___f_76_);
return v___x_77_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_mqaK0___redArg___closed__0(void){
_start:
{
lean_object* v___x_78_; lean_object* v___x_79_; lean_object* v___x_80_; 
v___x_78_ = lean_unsigned_to_nat(2u);
v___x_79_ = lean_unsigned_to_nat(0u);
v___x_80_ = lean_nat_mod(v___x_79_, v___x_78_);
return v___x_80_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mqaK0___redArg(lean_object* v_i_81_){
_start:
{
lean_object* v_fst_82_; lean_object* v_snd_83_; lean_object* v___x_84_; lean_object* v___x_85_; uint8_t v___x_86_; 
v_fst_82_ = lean_ctor_get(v_i_81_, 0);
v_snd_83_ = lean_ctor_get(v_i_81_, 1);
v___x_84_ = lean_unsigned_to_nat(0u);
v___x_85_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_mqaK0___redArg___closed__0, &lp_TensorEngine_TensorEngine_Blocks_mqaK0___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Blocks_mqaK0___redArg___closed__0);
v___x_86_ = lean_nat_dec_eq(v_fst_82_, v___x_85_);
if (v___x_86_ == 0)
{
lean_object* v___x_87_; 
v___x_87_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_87_;
}
else
{
uint8_t v___x_88_; 
v___x_88_ = lean_nat_dec_eq(v_snd_83_, v___x_84_);
if (v___x_88_ == 0)
{
lean_object* v___x_89_; 
v___x_89_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_89_;
}
else
{
lean_object* v___x_90_; 
v___x_90_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_90_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mqaK0___redArg___boxed(lean_object* v_i_91_){
_start:
{
lean_object* v_res_92_; 
v_res_92_ = lp_TensorEngine_TensorEngine_Blocks_mqaK0___redArg(v_i_91_);
lean_dec_ref(v_i_91_);
return v_res_92_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mqaK0(lean_object* v_dh_93_, lean_object* v_hdh_94_, lean_object* v_i_95_){
_start:
{
lean_object* v___x_96_; 
v___x_96_ = lp_TensorEngine_TensorEngine_Blocks_mqaK0___redArg(v_i_95_);
return v___x_96_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mqaK0___boxed(lean_object* v_dh_97_, lean_object* v_hdh_98_, lean_object* v_i_99_){
_start:
{
lean_object* v_res_100_; 
v_res_100_ = lp_TensorEngine_TensorEngine_Blocks_mqaK0(v_dh_97_, v_hdh_98_, v_i_99_);
lean_dec_ref(v_i_99_);
lean_dec(v_dh_97_);
return v_res_100_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mqaX0___redArg(lean_object* v_dh_101_, lean_object* v_i_102_){
_start:
{
lean_object* v___x_103_; lean_object* v___x_104_; lean_object* v_toFun_105_; lean_object* v___x_106_; lean_object* v_fst_107_; lean_object* v_snd_108_; lean_object* v___x_109_; 
v___x_103_ = lp_mathlib_finProdFinEquiv___redArg(v_dh_101_);
v___x_104_ = lp_mathlib_Equiv_symm___redArg(v___x_103_);
v_toFun_105_ = lean_ctor_get(v___x_104_, 0);
lean_inc(v_toFun_105_);
lean_dec_ref(v___x_104_);
v___x_106_ = lean_apply_1(v_toFun_105_, v_i_102_);
v_fst_107_ = lean_ctor_get(v___x_106_, 0);
lean_inc(v_fst_107_);
v_snd_108_ = lean_ctor_get(v___x_106_, 1);
lean_inc(v_snd_108_);
lean_dec_ref(v___x_106_);
v___x_109_ = lp_TensorEngine_TensorEngine_Blocks_attnR0___redArg(v_fst_107_, v_snd_108_);
lean_dec(v_snd_108_);
lean_dec(v_fst_107_);
return v___x_109_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mqaX0(lean_object* v_dh_110_, lean_object* v_hdh_111_, lean_object* v_i_112_){
_start:
{
lean_object* v___x_113_; 
v___x_113_ = lp_TensorEngine_TensorEngine_Blocks_mqaX0___redArg(v_dh_110_, v_i_112_);
return v___x_113_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_AttnWitness(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_CondLLN(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_FixedKV(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_AttnWitness(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_CondLLN(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
