// Lean compiler output
// Module: TensorEngine.Proofs.TrainedDeep.Model
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.SweepConv public import TensorEngine.Proofs.TrainedDeep.ModelBasic public import TensorEngine.Proofs.TrainedDeep.ModelRule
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
lean_object* lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalRPow_spec__0(lean_object*);
lean_object* l_Rat_neg(lean_object*);
lean_object* l_Rat_div(lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual;
lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_depth(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_delta(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__2_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__3_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "prop"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__5_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__6;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__11;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 1, .m_capacity = 1, .m_length = 0, .m_data = ""};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__12_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__13_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___boxed(lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__6(void){
_start:
{
lean_object* v___x_15_; lean_object* v___x_16_; 
v___x_15_ = lean_unsigned_to_nat(1u);
v___x_16_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalRPow_spec__0(v___x_15_);
return v___x_16_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__7(void){
_start:
{
lean_object* v___x_17_; lean_object* v___x_18_; 
v___x_17_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__6, &lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__6);
v___x_18_ = l_Rat_neg(v___x_17_);
return v___x_18_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__8(void){
_start:
{
lean_object* v___x_19_; lean_object* v___x_20_; 
v___x_19_ = lean_unsigned_to_nat(2u);
v___x_20_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalRPow_spec__0(v___x_19_);
return v___x_20_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__9(void){
_start:
{
lean_object* v___x_21_; lean_object* v___x_22_; lean_object* v___x_23_; 
v___x_21_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__8, &lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__8);
v___x_22_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__7, &lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__7);
v___x_23_ = l_Rat_div(v___x_22_, v___x_21_);
return v___x_23_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__10(void){
_start:
{
lean_object* v___x_24_; lean_object* v___x_25_; 
v___x_24_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__9, &lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__9);
v___x_25_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_depth(v___x_24_);
return v___x_25_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__11(void){
_start:
{
lean_object* v___x_26_; lean_object* v___x_27_; 
v___x_26_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__10, &lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__10);
v___x_27_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_27_, 0, v___x_26_);
return v___x_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf(lean_object* v_coherence_31_){
_start:
{
lean_object* v___x_32_; lean_object* v___x_33_; lean_object* v___x_34_; lean_object* v___x_35_; lean_object* v___x_36_; lean_object* v___x_37_; lean_object* v___x_38_; lean_object* v___x_39_; lean_object* v___x_40_; lean_object* v___x_41_; lean_object* v___x_42_; 
v___x_32_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual;
v___x_33_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__1));
v___x_34_ = lean_box(0);
v___x_35_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__4));
v___x_36_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions(v_coherence_31_);
v___x_37_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__5));
v___x_38_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__11, &lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__11);
v___x_39_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__12));
v___x_40_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_40_, 0, v___x_36_);
lean_ctor_set(v___x_40_, 1, v___x_37_);
lean_ctor_set(v___x_40_, 2, v___x_38_);
lean_ctor_set(v___x_40_, 3, v___x_34_);
lean_ctor_set(v___x_40_, 4, v___x_39_);
lean_ctor_set(v___x_40_, 5, v___x_34_);
v___x_41_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___closed__13));
v___x_42_ = lp_TensorEngine_TensorEngine_Rules_delta(v___x_32_, v___x_33_, v___x_35_, v___x_34_, v___x_40_, v___x_41_);
if (lean_obj_tag(v___x_42_) == 0)
{
lean_dec_ref_known(v___x_42_, 1);
return v___x_34_;
}
else
{
lean_object* v_a_43_; lean_object* v___x_45_; uint8_t v_isShared_46_; uint8_t v_isSharedCheck_51_; 
v_a_43_ = lean_ctor_get(v___x_42_, 0);
v_isSharedCheck_51_ = !lean_is_exclusive(v___x_42_);
if (v_isSharedCheck_51_ == 0)
{
v___x_45_ = v___x_42_;
v_isShared_46_ = v_isSharedCheck_51_;
goto v_resetjp_44_;
}
else
{
lean_inc(v_a_43_);
lean_dec(v___x_42_);
v___x_45_ = lean_box(0);
v_isShared_46_ = v_isSharedCheck_51_;
goto v_resetjp_44_;
}
v_resetjp_44_:
{
lean_object* v_fst_47_; lean_object* v___x_49_; 
v_fst_47_ = lean_ctor_get(v_a_43_, 0);
lean_inc(v_fst_47_);
lean_dec(v_a_43_);
if (v_isShared_46_ == 0)
{
lean_ctor_set(v___x_45_, 0, v_fst_47_);
v___x_49_ = v___x_45_;
goto v_reusejp_48_;
}
else
{
lean_object* v_reuseFailAlloc_50_; 
v_reuseFailAlloc_50_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_50_, 0, v_fst_47_);
v___x_49_ = v_reuseFailAlloc_50_;
goto v_reusejp_48_;
}
v_reusejp_48_:
{
return v___x_49_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf___boxed(lean_object* v_coherence_52_){
_start:
{
lean_object* v_res_53_; 
v_res_53_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_propDeltaHalf(v_coherence_52_);
lean_dec_ref(v_coherence_52_);
return v_res_53_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_SweepConv(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_ModelBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_ModelRule(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_Model(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_SweepConv(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_ModelBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_ModelRule(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
