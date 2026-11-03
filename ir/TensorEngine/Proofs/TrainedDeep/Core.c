// Lean compiler output
// Module: TensorEngine.Proofs.TrainedDeep.Core
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.RuleCheck.Link4Claims public import TensorEngine.Proofs.TrainedDeep.GainsRay public import TensorEngine.Proofs.TrainedDeep.ModelBasic public import TensorEngine.Proofs.TrainedDeep.Stream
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
lean_object* lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(lean_object*);
lean_object* l_Rat_neg(lean_object*);
lean_object* l_Rat_div(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_width(lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__3_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__7_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__8_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__11;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__12;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__13;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__14_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__15;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__17;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__18;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf(lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__9(void){
_start:
{
lean_object* v___x_26_; lean_object* v___x_27_; 
v___x_26_ = lean_unsigned_to_nat(1u);
v___x_27_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_26_);
return v___x_27_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__10(void){
_start:
{
lean_object* v___x_28_; lean_object* v___x_29_; 
v___x_28_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__9, &lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__9);
v___x_29_ = l_Rat_neg(v___x_28_);
return v___x_29_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__11(void){
_start:
{
lean_object* v___x_30_; lean_object* v___x_31_; 
v___x_30_ = lean_unsigned_to_nat(2u);
v___x_31_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_30_);
return v___x_31_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__12(void){
_start:
{
lean_object* v___x_32_; lean_object* v___x_33_; lean_object* v___x_34_; 
v___x_32_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__11, &lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__11);
v___x_33_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__10, &lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__10);
v___x_34_ = l_Rat_div(v___x_33_, v___x_32_);
return v___x_34_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__13(void){
_start:
{
lean_object* v___x_35_; lean_object* v___x_36_; 
v___x_35_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__12, &lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__12);
v___x_36_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_width(v___x_35_);
return v___x_36_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__15(void){
_start:
{
lean_object* v___x_40_; lean_object* v___x_41_; lean_object* v___x_42_; 
v___x_40_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__14));
v___x_41_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__13, &lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__13);
v___x_42_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_42_, 0, v___x_41_);
lean_ctor_set(v___x_42_, 1, v___x_40_);
return v___x_42_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__16(void){
_start:
{
lean_object* v___x_43_; lean_object* v___x_44_; lean_object* v___x_45_; 
v___x_43_ = lean_box(0);
v___x_44_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__15, &lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__15);
v___x_45_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_45_, 0, v___x_44_);
lean_ctor_set(v___x_45_, 1, v___x_43_);
return v___x_45_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__17(void){
_start:
{
lean_object* v___x_46_; lean_object* v___x_47_; lean_object* v___x_48_; 
v___x_46_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__16, &lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__16);
v___x_47_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__8));
v___x_48_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_48_, 0, v___x_47_);
lean_ctor_set(v___x_48_, 1, v___x_46_);
return v___x_48_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__18(void){
_start:
{
lean_object* v___x_49_; lean_object* v___x_50_; lean_object* v___x_51_; 
v___x_49_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__17, &lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__17_once, _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__17);
v___x_50_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__8));
v___x_51_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_51_, 0, v___x_50_);
lean_ctor_set(v___x_51_, 1, v___x_49_);
return v___x_51_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf(lean_object* v_own_52_){
_start:
{
lean_object* v___x_53_; lean_object* v___x_54_; lean_object* v___x_55_; lean_object* v___x_56_; lean_object* v___x_57_; lean_object* v___x_58_; lean_object* v___x_59_; lean_object* v___x_60_; lean_object* v___x_61_; lean_object* v___x_62_; lean_object* v___x_63_; lean_object* v___x_64_; lean_object* v___x_65_; lean_object* v___x_66_; lean_object* v___x_67_; lean_object* v___x_68_; lean_object* v___x_69_; lean_object* v___x_70_; lean_object* v___x_71_; lean_object* v___x_72_; 
v___x_53_ = lean_box(0);
v___x_54_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__2));
v___x_55_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__3));
v___x_56_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__5));
v___x_57_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__6));
v___x_58_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__8));
v___x_59_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_59_, 0, v_own_52_);
lean_inc_ref_n(v___x_59_, 2);
v___x_60_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_60_, 0, v___x_59_);
lean_ctor_set(v___x_60_, 1, v___x_57_);
v___x_61_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_61_, 0, v___x_53_);
lean_ctor_set(v___x_61_, 1, v___x_60_);
v___x_62_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_62_, 0, v___x_59_);
lean_ctor_set(v___x_62_, 1, v___x_55_);
v___x_63_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_63_, 0, v___x_59_);
lean_ctor_set(v___x_63_, 1, v___x_62_);
v___x_64_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_64_, 0, v___x_53_);
lean_ctor_set(v___x_64_, 1, v___x_63_);
v___x_65_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__18, &lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__18_once, _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_valsOf___closed__18);
v___x_66_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_66_, 0, v___x_64_);
lean_ctor_set(v___x_66_, 1, v___x_65_);
lean_inc_ref(v___x_61_);
v___x_67_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_67_, 0, v___x_61_);
lean_ctor_set(v___x_67_, 1, v___x_66_);
v___x_68_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_68_, 0, v___x_61_);
lean_ctor_set(v___x_68_, 1, v___x_67_);
v___x_69_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_69_, 0, v___x_58_);
lean_ctor_set(v___x_69_, 1, v___x_68_);
v___x_70_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_70_, 0, v___x_58_);
lean_ctor_set(v___x_70_, 1, v___x_69_);
v___x_71_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_71_, 0, v___x_56_);
lean_ctor_set(v___x_71_, 1, v___x_70_);
v___x_72_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_72_, 0, v___x_54_);
lean_ctor_set(v___x_72_, 1, v___x_71_);
return v___x_72_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Link4Claims(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_GainsRay(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_ModelBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_Stream(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_Core(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Link4Claims(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_GainsRay(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_ModelBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_Stream(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
