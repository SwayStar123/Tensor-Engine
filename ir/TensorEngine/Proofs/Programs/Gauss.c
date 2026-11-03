// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Gauss
// Imports: public import Init public meta import Init public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Independence.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Probability.Distributions.Gaussian.Real public import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Independence public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.Programs.Defs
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
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_mathlib_Pi_single___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_coefOf___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_coefOf___redArg___lam__0___boxed(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_coefOf___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_coefOf___redArg___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_coefOf___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_coefOf(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_rowMap___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_rowMap___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_rowMap___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_rowMap(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_rowMap___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_projPerp___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_projPerp(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_projPerp___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restMap___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restMap___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restMap___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restMap(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restMap___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_coefOf___redArg___lam__0(lean_object* v___x_1_, lean_object* v_i_2_){
_start:
{
lean_inc(v___x_1_);
return v___x_1_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_coefOf___redArg___lam__0___boxed(lean_object* v___x_3_, lean_object* v_i_4_){
_start:
{
lean_object* v_res_5_; 
v_res_5_ = lp_TensorEngine_TensorEngine_Programs_coefOf___redArg___lam__0(v___x_3_, v_i_4_);
lean_dec(v_i_4_);
lean_dec(v___x_3_);
return v_res_5_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_coefOf___redArg___closed__0(void){
_start:
{
lean_object* v___x_6_; lean_object* v___f_7_; 
v___x_6_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___f_7_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_coefOf___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_7_, 0, v___x_6_);
return v___f_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_coefOf___redArg(lean_object* v_inst_8_, lean_object* v_L_9_, lean_object* v_i_10_, lean_object* v_a_11_){
_start:
{
lean_object* v___f_12_; lean_object* v___x_13_; lean_object* v___x_14_; lean_object* v___x_15_; 
v___f_12_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_coefOf___redArg___closed__0, &lp_TensorEngine_TensorEngine_Programs_coefOf___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_coefOf___redArg___closed__0);
v___x_13_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___x_14_ = lean_alloc_closure((void*)(lp_mathlib_Pi_single___boxed), 7, 6);
lean_closure_set(v___x_14_, 0, lean_box(0));
lean_closure_set(v___x_14_, 1, lean_box(0));
lean_closure_set(v___x_14_, 2, v___f_12_);
lean_closure_set(v___x_14_, 3, v_inst_8_);
lean_closure_set(v___x_14_, 4, v_a_11_);
lean_closure_set(v___x_14_, 5, v___x_13_);
v___x_15_ = lean_apply_2(v_L_9_, v___x_14_, v_i_10_);
return v___x_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_coefOf(lean_object* v_A_16_, lean_object* v_inst_17_, lean_object* v_00_u03b9_18_, lean_object* v_L_19_, lean_object* v_i_20_, lean_object* v_a_21_){
_start:
{
lean_object* v___x_22_; 
v___x_22_ = lp_TensorEngine_TensorEngine_Programs_coefOf___redArg(v_inst_17_, v_L_19_, v_i_20_, v_a_21_);
return v___x_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_rowMap___redArg___lam__0(lean_object* v_i_23_, lean_object* v_w0_24_, lean_object* v_W_25_, lean_object* v_v_26_, lean_object* v_j_27_){
_start:
{
lean_object* v___x_28_; lean_object* v___x_29_; lean_object* v___x_30_; lean_object* v___x_31_; lean_object* v___f_32_; 
lean_inc(v_j_27_);
v___x_28_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_28_, 0, v_i_23_);
lean_ctor_set(v___x_28_, 1, v_j_27_);
v___x_29_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_29_, 0, v_w0_24_);
lean_ctor_set(v___x_29_, 1, v___x_28_);
v___x_30_ = lean_apply_1(v_W_25_, v___x_29_);
v___x_31_ = lean_apply_1(v_v_26_, v_j_27_);
v___f_32_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_32_, 0, v___x_30_);
lean_closure_set(v___f_32_, 1, v___x_31_);
return v___f_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_rowMap___redArg___lam__1(lean_object* v_w0_33_, lean_object* v_v_34_, lean_object* v_n_35_, lean_object* v_W_36_, lean_object* v_i_37_){
_start:
{
lean_object* v___f_38_; lean_object* v___x_39_; lean_object* v___x_40_; 
v___f_38_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_rowMap___redArg___lam__0), 5, 4);
lean_closure_set(v___f_38_, 0, v_i_37_);
lean_closure_set(v___f_38_, 1, v_w0_33_);
lean_closure_set(v___f_38_, 2, v_W_36_);
lean_closure_set(v___f_38_, 3, v_v_34_);
v___x_39_ = l_List_finRange(v_n_35_);
v___x_40_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_39_, v___f_38_);
return v___x_40_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_rowMap___redArg(lean_object* v_n_41_, lean_object* v_w0_42_, lean_object* v_v_43_){
_start:
{
lean_object* v___f_44_; 
v___f_44_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_rowMap___redArg___lam__1), 5, 3);
lean_closure_set(v___f_44_, 0, v_w0_42_);
lean_closure_set(v___f_44_, 1, v_v_43_);
lean_closure_set(v___f_44_, 2, v_n_41_);
return v___f_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_rowMap(lean_object* v_M_45_, lean_object* v_n_46_, lean_object* v_w0_47_, lean_object* v_v_48_){
_start:
{
lean_object* v___f_49_; 
v___f_49_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_rowMap___redArg___lam__1), 5, 3);
lean_closure_set(v___f_49_, 0, v_w0_47_);
lean_closure_set(v___f_49_, 1, v_v_48_);
lean_closure_set(v___f_49_, 2, v_n_46_);
return v___f_49_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_rowMap___boxed(lean_object* v_M_50_, lean_object* v_n_51_, lean_object* v_w0_52_, lean_object* v_v_53_){
_start:
{
lean_object* v_res_54_; 
v_res_54_ = lp_TensorEngine_TensorEngine_Programs_rowMap(v_M_50_, v_n_51_, v_w0_52_, v_v_53_);
lean_dec(v_M_50_);
return v_res_54_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_projPerp___redArg(lean_object* v_v_55_, lean_object* v_l_56_, lean_object* v_j_57_){
_start:
{
lean_object* v___y_59_; uint8_t v___x_65_; 
v___x_65_ = lean_nat_dec_eq(v_l_56_, v_j_57_);
if (v___x_65_ == 0)
{
lean_object* v___x_66_; 
v___x_66_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___y_59_ = v___x_66_;
goto v___jp_58_;
}
else
{
lean_object* v___x_67_; 
v___x_67_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___y_59_ = v___x_67_;
goto v___jp_58_;
}
v___jp_58_:
{
lean_object* v___x_60_; lean_object* v___x_61_; lean_object* v___f_62_; lean_object* v___f_63_; lean_object* v___f_64_; 
lean_inc(v_v_55_);
v___x_60_ = lean_apply_1(v_v_55_, v_l_56_);
v___x_61_ = lean_apply_1(v_v_55_, v_j_57_);
v___f_62_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_62_, 0, v___x_60_);
lean_closure_set(v___f_62_, 1, v___x_61_);
v___f_63_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_63_, 0, v___f_62_);
lean_inc(v___y_59_);
v___f_64_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_64_, 0, v___y_59_);
lean_closure_set(v___f_64_, 1, v___f_63_);
return v___f_64_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_projPerp(lean_object* v_n_68_, lean_object* v_v_69_, lean_object* v_l_70_, lean_object* v_j_71_){
_start:
{
lean_object* v___x_72_; 
v___x_72_ = lp_TensorEngine_TensorEngine_Programs_projPerp___redArg(v_v_69_, v_l_70_, v_j_71_);
return v___x_72_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_projPerp___boxed(lean_object* v_n_73_, lean_object* v_v_74_, lean_object* v_l_75_, lean_object* v_j_76_){
_start:
{
lean_object* v_res_77_; 
v_res_77_ = lp_TensorEngine_TensorEngine_Programs_projPerp(v_n_73_, v_v_74_, v_l_75_, v_j_76_);
lean_dec(v_n_73_);
return v_res_77_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restMap___redArg___lam__0(lean_object* v_snd_78_, lean_object* v_w0_79_, lean_object* v_W_80_, lean_object* v_v_81_, lean_object* v_l_82_){
_start:
{
lean_object* v_fst_83_; lean_object* v_snd_84_; lean_object* v___x_86_; uint8_t v_isShared_87_; uint8_t v_isSharedCheck_95_; 
v_fst_83_ = lean_ctor_get(v_snd_78_, 0);
v_snd_84_ = lean_ctor_get(v_snd_78_, 1);
v_isSharedCheck_95_ = !lean_is_exclusive(v_snd_78_);
if (v_isSharedCheck_95_ == 0)
{
v___x_86_ = v_snd_78_;
v_isShared_87_ = v_isSharedCheck_95_;
goto v_resetjp_85_;
}
else
{
lean_inc(v_snd_84_);
lean_inc(v_fst_83_);
lean_dec(v_snd_78_);
v___x_86_ = lean_box(0);
v_isShared_87_ = v_isSharedCheck_95_;
goto v_resetjp_85_;
}
v_resetjp_85_:
{
lean_object* v___x_89_; 
lean_inc(v_l_82_);
if (v_isShared_87_ == 0)
{
lean_ctor_set(v___x_86_, 1, v_l_82_);
v___x_89_ = v___x_86_;
goto v_reusejp_88_;
}
else
{
lean_object* v_reuseFailAlloc_94_; 
v_reuseFailAlloc_94_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_94_, 0, v_fst_83_);
lean_ctor_set(v_reuseFailAlloc_94_, 1, v_l_82_);
v___x_89_ = v_reuseFailAlloc_94_;
goto v_reusejp_88_;
}
v_reusejp_88_:
{
lean_object* v___x_90_; lean_object* v___x_91_; lean_object* v___x_92_; lean_object* v___f_93_; 
v___x_90_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_90_, 0, v_w0_79_);
lean_ctor_set(v___x_90_, 1, v___x_89_);
v___x_91_ = lean_apply_1(v_W_80_, v___x_90_);
v___x_92_ = lp_TensorEngine_TensorEngine_Programs_projPerp___redArg(v_v_81_, v_l_82_, v_snd_84_);
v___f_93_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_93_, 0, v___x_91_);
lean_closure_set(v___f_93_, 1, v___x_92_);
return v___f_93_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restMap___redArg___lam__1(lean_object* v_w0_96_, lean_object* v_v_97_, lean_object* v_n_98_, lean_object* v_W_99_, lean_object* v_c_100_){
_start:
{
lean_object* v_fst_101_; lean_object* v_snd_102_; uint8_t v___x_103_; 
v_fst_101_ = lean_ctor_get(v_c_100_, 0);
v_snd_102_ = lean_ctor_get(v_c_100_, 1);
v___x_103_ = lean_nat_dec_eq(v_fst_101_, v_w0_96_);
if (v___x_103_ == 0)
{
lean_object* v___x_104_; 
lean_dec(v_n_98_);
lean_dec(v_v_97_);
lean_dec(v_w0_96_);
v___x_104_ = lean_apply_1(v_W_99_, v_c_100_);
return v___x_104_;
}
else
{
lean_object* v___f_105_; lean_object* v___x_106_; lean_object* v___x_107_; 
lean_inc(v_snd_102_);
lean_dec_ref(v_c_100_);
v___f_105_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_restMap___redArg___lam__0), 5, 4);
lean_closure_set(v___f_105_, 0, v_snd_102_);
lean_closure_set(v___f_105_, 1, v_w0_96_);
lean_closure_set(v___f_105_, 2, v_W_99_);
lean_closure_set(v___f_105_, 3, v_v_97_);
v___x_106_ = l_List_finRange(v_n_98_);
v___x_107_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_106_, v___f_105_);
return v___x_107_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restMap___redArg(lean_object* v_n_108_, lean_object* v_w0_109_, lean_object* v_v_110_){
_start:
{
lean_object* v___f_111_; 
v___f_111_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_restMap___redArg___lam__1), 5, 3);
lean_closure_set(v___f_111_, 0, v_w0_109_);
lean_closure_set(v___f_111_, 1, v_v_110_);
lean_closure_set(v___f_111_, 2, v_n_108_);
return v___f_111_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restMap(lean_object* v_M_112_, lean_object* v_n_113_, lean_object* v_w0_114_, lean_object* v_v_115_){
_start:
{
lean_object* v___f_116_; 
v___f_116_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_restMap___redArg___lam__1), 5, 3);
lean_closure_set(v___f_116_, 0, v_w0_114_);
lean_closure_set(v___f_116_, 1, v_v_115_);
lean_closure_set(v___f_116_, 2, v_n_113_);
return v___f_116_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restMap___boxed(lean_object* v_M_117_, lean_object* v_n_118_, lean_object* v_w0_119_, lean_object* v_v_120_){
_start:
{
lean_object* v_res_121_; 
v_res_121_ = lp_TensorEngine_TensorEngine_Programs_restMap(v_M_117_, v_n_118_, v_w0_119_, v_v_120_);
lean_dec(v_M_117_);
return v_res_121_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Independence_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_HasGaussianLaw_Independence(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Defs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Gauss(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Independence_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_HasGaussianLaw_Independence(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
