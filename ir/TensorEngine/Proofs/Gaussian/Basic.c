// Lean compiler output
// Module: TensorEngine.Proofs.Gaussian.Basic
// Imports: public import Init public meta import Init public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Independence.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Probability.Distributions.Gaussian.Real public import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Independence public import Mathlib.MeasureTheory.Constructions.Pi public import Mathlib.Analysis.Matrix.MeasurableSpace public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.OpsReal public import TensorEngine.Proofs.Gaussian.Defs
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
lean_object* lp_mathlib___private_Mathlib_Basic_Real_Basic_0__Real_mul(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_instAddCommMonoid;
lean_object* l_List_finRange(lean_object*);
lean_object* lp_mathlib_Equiv_refl(lean_object*);
lean_object* lp_mathlib_dotProduct___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Multiset_map___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* l_List_foldrTR___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_GaussianCond_form___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_GaussianCond_form_spec__0_spec__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_, .m_arity = 3, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_GaussianCond_form_spec__0_spec__0___closed__0 = (const lean_object*)&lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_GaussianCond_form_spec__0_spec__0___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_GaussianCond_form_spec__0_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_GaussianCond_form_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_GaussianCond_form___lam__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_GaussianCond_form(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_GaussianCond_form_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg___lam__2(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg___lam__3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg___lam__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_mathlib___private_Mathlib_Basic_Real_Basic_0__Real_mul, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_GaussianCond_sandwich(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_GaussianCond_sandwich___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_GaussianCond_form___lam__0(lean_object* v_00_u03b1_1_, lean_object* v_p_2_, lean_object* v_W_3_, lean_object* v_q_4_){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___f_7_; 
lean_inc(v_q_4_);
lean_inc(v_p_2_);
v___x_5_ = lean_apply_2(v_00_u03b1_1_, v_p_2_, v_q_4_);
v___x_6_ = lean_apply_2(v_W_3_, v_p_2_, v_q_4_);
v___f_7_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_7_, 0, v___x_5_);
lean_closure_set(v___f_7_, 1, v___x_6_);
return v___f_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_GaussianCond_form_spec__0_spec__0(lean_object* v_s_9_){
_start:
{
lean_object* v___f_10_; lean_object* v___x_11_; lean_object* v___x_12_; 
v___f_10_ = ((lean_object*)(lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_GaussianCond_form_spec__0_spec__0___closed__0));
v___x_11_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___x_12_ = l_List_foldrTR___redArg(v___f_10_, v___x_11_, v_s_9_);
return v___x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_GaussianCond_form_spec__0___redArg(lean_object* v_s_13_, lean_object* v_f_14_){
_start:
{
lean_object* v___x_15_; lean_object* v___x_16_; 
v___x_15_ = lp_mathlib_Multiset_map___redArg(v_f_14_, v_s_13_);
v___x_16_ = lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_GaussianCond_form_spec__0_spec__0(v___x_15_);
return v___x_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_GaussianCond_form___lam__1(lean_object* v_00_u03b1_17_, lean_object* v_W_18_, lean_object* v_m_19_, lean_object* v_p_20_){
_start:
{
lean_object* v___f_21_; lean_object* v___x_22_; lean_object* v___x_23_; 
v___f_21_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_GaussianCond_form___lam__0), 4, 3);
lean_closure_set(v___f_21_, 0, v_00_u03b1_17_);
lean_closure_set(v___f_21_, 1, v_p_20_);
lean_closure_set(v___f_21_, 2, v_W_18_);
v___x_22_ = l_List_finRange(v_m_19_);
v___x_23_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_GaussianCond_form_spec__0___redArg(v___x_22_, v___f_21_);
return v___x_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_GaussianCond_form(lean_object* v_n_24_, lean_object* v_m_25_, lean_object* v_00_u03b1_26_, lean_object* v_W_27_){
_start:
{
lean_object* v___f_28_; lean_object* v___x_29_; lean_object* v___x_30_; 
v___f_28_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_GaussianCond_form___lam__1), 4, 3);
lean_closure_set(v___f_28_, 0, v_00_u03b1_26_);
lean_closure_set(v___f_28_, 1, v_W_27_);
lean_closure_set(v___f_28_, 2, v_m_25_);
v___x_29_ = l_List_finRange(v_n_24_);
v___x_30_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_GaussianCond_form_spec__0___redArg(v___x_29_, v___f_28_);
return v___x_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_GaussianCond_form_spec__0(lean_object* v_00_u03b9_31_, lean_object* v_s_32_, lean_object* v_f_33_){
_start:
{
lean_object* v___x_34_; 
v___x_34_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_GaussianCond_form_spec__0___redArg(v_s_32_, v_f_33_);
return v___x_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg___lam__0(lean_object* v_V_35_, lean_object* v_a_36_, lean_object* v_j_37_){
_start:
{
lean_object* v___x_38_; 
v___x_38_ = lean_apply_2(v_V_35_, v_j_37_, v_a_36_);
return v___x_38_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg___lam__1(lean_object* v_U_39_, lean_object* v_a_40_, lean_object* v_j_41_){
_start:
{
lean_object* v___x_42_; 
v___x_42_ = lean_apply_2(v_U_39_, v_a_40_, v_j_41_);
return v___x_42_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg___lam__2(lean_object* v___x_43_, lean_object* v_W_44_, lean_object* v_j_45_, lean_object* v_j_46_){
_start:
{
lean_object* v_toFun_47_; lean_object* v___x_48_; 
v_toFun_47_ = lean_ctor_get(v___x_43_, 0);
lean_inc(v_toFun_47_);
lean_dec_ref(v___x_43_);
v___x_48_ = lean_apply_3(v_toFun_47_, v_W_44_, v_j_46_, v_j_45_);
return v___x_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg___lam__3(lean_object* v___x_49_, lean_object* v_W_50_, lean_object* v___x_51_, lean_object* v___x_52_, lean_object* v___x_53_, lean_object* v___f_54_, lean_object* v_j_55_){
_start:
{
lean_object* v___f_56_; lean_object* v___x_57_; 
v___f_56_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg___lam__2), 4, 3);
lean_closure_set(v___f_56_, 0, v___x_49_);
lean_closure_set(v___f_56_, 1, v_W_50_);
lean_closure_set(v___f_56_, 2, v_j_55_);
v___x_57_ = lp_mathlib_dotProduct___redArg(v___x_51_, v___x_52_, v___x_53_, v___f_54_, v___f_56_);
return v___x_57_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg___lam__3___boxed(lean_object* v___x_58_, lean_object* v_W_59_, lean_object* v___x_60_, lean_object* v___x_61_, lean_object* v___x_62_, lean_object* v___f_63_, lean_object* v_j_64_){
_start:
{
lean_object* v_res_65_; 
v_res_65_ = lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg___lam__3(v___x_58_, v_W_59_, v___x_60_, v___x_61_, v___x_62_, v___f_63_, v_j_64_);
lean_dec_ref(v___x_62_);
return v_res_65_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg___closed__1(void){
_start:
{
lean_object* v___x_67_; 
v___x_67_ = lp_mathlib_Equiv_refl(lean_box(0));
return v___x_67_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg(lean_object* v_n_68_, lean_object* v_m_69_, lean_object* v_U_70_, lean_object* v_V_71_, lean_object* v_W_72_, lean_object* v_a_73_, lean_object* v_a_74_){
_start:
{
lean_object* v___f_75_; lean_object* v___f_76_; lean_object* v___x_77_; lean_object* v___x_78_; lean_object* v___x_79_; lean_object* v___x_80_; lean_object* v___x_81_; lean_object* v___f_82_; lean_object* v___x_83_; 
v___f_75_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg___lam__0), 3, 2);
lean_closure_set(v___f_75_, 0, v_V_71_);
lean_closure_set(v___f_75_, 1, v_a_74_);
v___f_76_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg___lam__1), 3, 2);
lean_closure_set(v___f_76_, 0, v_U_70_);
lean_closure_set(v___f_76_, 1, v_a_73_);
v___x_77_ = ((lean_object*)(lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg___closed__0));
v___x_78_ = lp_mathlib_Real_instAddCommMonoid;
v___x_79_ = l_List_finRange(v_m_69_);
v___x_80_ = l_List_finRange(v_n_68_);
v___x_81_ = lean_obj_once(&lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg___closed__1, &lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg___closed__1_once, _init_lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg___closed__1);
v___f_82_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg___lam__3___boxed), 7, 6);
lean_closure_set(v___f_82_, 0, v___x_81_);
lean_closure_set(v___f_82_, 1, v_W_72_);
lean_closure_set(v___f_82_, 2, v___x_80_);
lean_closure_set(v___f_82_, 3, v___x_77_);
lean_closure_set(v___f_82_, 4, v___x_78_);
lean_closure_set(v___f_82_, 5, v___f_76_);
v___x_83_ = lp_mathlib_dotProduct___redArg(v___x_79_, v___x_77_, v___x_78_, v___f_82_, v___f_75_);
return v___x_83_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_GaussianCond_sandwich(lean_object* v_n_84_, lean_object* v_m_85_, lean_object* v_00_u03b9_86_, lean_object* v_00_u03ba_87_, lean_object* v_inst_88_, lean_object* v_inst_89_, lean_object* v_U_90_, lean_object* v_V_91_, lean_object* v_W_92_, lean_object* v_a_93_, lean_object* v_a_94_){
_start:
{
lean_object* v___x_95_; 
v___x_95_ = lp_TensorEngine_TensorEngine_GaussianCond_sandwich___redArg(v_n_84_, v_m_85_, v_U_90_, v_V_91_, v_W_92_, v_a_93_, v_a_94_);
return v___x_95_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_GaussianCond_sandwich___boxed(lean_object* v_n_96_, lean_object* v_m_97_, lean_object* v_00_u03b9_98_, lean_object* v_00_u03ba_99_, lean_object* v_inst_100_, lean_object* v_inst_101_, lean_object* v_U_102_, lean_object* v_V_103_, lean_object* v_W_104_, lean_object* v_a_105_, lean_object* v_a_106_){
_start:
{
lean_object* v_res_107_; 
v_res_107_ = lp_TensorEngine_TensorEngine_GaussianCond_sandwich(v_n_96_, v_m_97_, v_00_u03b9_98_, v_00_u03ba_99_, v_inst_100_, v_inst_101_, v_U_102_, v_V_103_, v_W_104_, v_a_105_, v_a_106_);
lean_dec(v_inst_101_);
lean_dec(v_inst_100_);
return v_res_107_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Independence_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_HasGaussianLaw_Independence(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Constructions_Pi(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Matrix_MeasurableSpace(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_OpsReal(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Gaussian_Defs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Gaussian_Basic(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_MeasureTheory_Constructions_Pi(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Analysis_Matrix_MeasurableSpace(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_OpsReal(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Gaussian_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
