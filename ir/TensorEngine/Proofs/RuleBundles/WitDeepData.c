// Lean compiler output
// Module: TensorEngine.Proofs.RuleBundles.WitDeepData
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.RuleBundles.Deep public import TensorEngine.Proofs.RuleBundles.WitAttend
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
lean_object* l_instDecidableEqString___boxed(lean_object*, lean_object*);
lean_object* lp_mathlib_Multiset_ndinsert___redArg(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lean_nat_mod(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Bundles_dnA___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "width"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_dnA___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Bundles_dnA___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Bundles_dnA___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "depth"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_dnA___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Bundles_dnA___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Bundles_dnA___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Bundles_dnA___closed__1_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_dnA___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Bundles_dnA___closed__2_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Bundles_dnA___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_dnA___closed__3;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_dnA;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_dnr(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_dnr___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepData_0__TensorEngine_Rules_Exp_get_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepData_0__TensorEngine_Rules_Exp_get_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_dnT(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_dnT___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_dnd(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_dnd___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_dnn(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_dnn___boxed(lean_object*);
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepData_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepData_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepData_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepData_0__TensorEngine_Rules_streamChg_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Bundles_dnA___closed__3(void){
_start:
{
lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; 
v___x_6_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Bundles_dnA___closed__2));
v___x_7_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Bundles_dnA___closed__0));
v___x_8_ = lean_alloc_closure((void*)(l_instDecidableEqString___boxed), 2, 0);
v___x_9_ = lp_mathlib_Multiset_ndinsert___redArg(v___x_8_, v___x_7_, v___x_6_);
return v___x_9_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Bundles_dnA(void){
_start:
{
lean_object* v___x_10_; 
v___x_10_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Bundles_dnA___closed__3, &lp_TensorEngine_TensorEngine_Rules_Bundles_dnA___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Bundles_dnA___closed__3);
return v___x_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_dnr(lean_object* v_x_11_){
_start:
{
lean_object* v___x_12_; 
v___x_12_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_dnr___boxed(lean_object* v_x_13_){
_start:
{
lean_object* v_res_14_; 
v_res_14_ = lp_TensorEngine_TensorEngine_Rules_Bundles_dnr(v_x_13_);
lean_dec_ref(v_x_13_);
return v_res_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepData_0__TensorEngine_Rules_Exp_get_match__1_splitter___redArg(lean_object* v_x_15_, lean_object* v_h__1_16_, lean_object* v_h__2_17_){
_start:
{
if (lean_obj_tag(v_x_15_) == 0)
{
lean_object* v___x_18_; lean_object* v___x_19_; 
lean_dec(v_h__1_16_);
v___x_18_ = lean_box(0);
v___x_19_ = lean_apply_1(v_h__2_17_, v___x_18_);
return v___x_19_;
}
else
{
lean_object* v_val_20_; lean_object* v___x_21_; 
lean_dec(v_h__2_17_);
v_val_20_ = lean_ctor_get(v_x_15_, 0);
lean_inc(v_val_20_);
lean_dec_ref_known(v_x_15_, 1);
v___x_21_ = lean_apply_1(v_h__1_16_, v_val_20_);
return v___x_21_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepData_0__TensorEngine_Rules_Exp_get_match__1_splitter(lean_object* v_motive_22_, lean_object* v_x_23_, lean_object* v_h__1_24_, lean_object* v_h__2_25_){
_start:
{
if (lean_obj_tag(v_x_23_) == 0)
{
lean_object* v___x_26_; lean_object* v___x_27_; 
lean_dec(v_h__1_24_);
v___x_26_ = lean_box(0);
v___x_27_ = lean_apply_1(v_h__2_25_, v___x_26_);
return v___x_27_;
}
else
{
lean_object* v_val_28_; lean_object* v___x_29_; 
lean_dec(v_h__2_25_);
v_val_28_ = lean_ctor_get(v_x_23_, 0);
lean_inc(v_val_28_);
lean_dec_ref_known(v_x_23_, 1);
v___x_29_ = lean_apply_1(v_h__1_24_, v_val_28_);
return v___x_29_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_dnT(lean_object* v_x_30_){
_start:
{
lean_object* v___x_31_; 
v___x_31_ = lean_unsigned_to_nat(1u);
return v___x_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_dnT___boxed(lean_object* v_x_32_){
_start:
{
lean_object* v_res_33_; 
v_res_33_ = lp_TensorEngine_TensorEngine_Rules_Bundles_dnT(v_x_32_);
lean_dec(v_x_32_);
return v_res_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_dnd(lean_object* v_x_34_){
_start:
{
lean_object* v___x_35_; 
v___x_35_ = lean_unsigned_to_nat(1u);
return v___x_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_dnd___boxed(lean_object* v_x_36_){
_start:
{
lean_object* v_res_37_; 
v_res_37_ = lp_TensorEngine_TensorEngine_Rules_Bundles_dnd(v_x_36_);
lean_dec(v_x_36_);
return v_res_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_dnn(lean_object* v_x_38_){
_start:
{
lean_object* v___x_39_; 
v___x_39_ = lean_unsigned_to_nat(1u);
return v___x_39_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_dnn___boxed(lean_object* v_x_40_){
_start:
{
lean_object* v_res_41_; 
v_res_41_ = lp_TensorEngine_TensorEngine_Rules_Bundles_dnn(v_x_40_);
lean_dec(v_x_40_);
return v_res_41_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepData_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0(void){
_start:
{
lean_object* v___x_42_; lean_object* v___x_43_; lean_object* v___x_44_; 
v___x_42_ = lean_unsigned_to_nat(3u);
v___x_43_ = lean_unsigned_to_nat(2u);
v___x_44_ = lean_nat_mod(v___x_43_, v___x_42_);
return v___x_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepData_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg(lean_object* v_x_45_, lean_object* v_h__1_46_, lean_object* v_h__2_47_){
_start:
{
lean_object* v___x_48_; uint8_t v___x_49_; 
v___x_48_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepData_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0, &lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepData_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepData_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0);
v___x_49_ = lean_nat_dec_eq(v_x_45_, v___x_48_);
if (v___x_49_ == 0)
{
lean_object* v___x_50_; 
lean_dec(v_h__1_46_);
v___x_50_ = lean_apply_2(v_h__2_47_, v_x_45_, lean_box(0));
return v___x_50_;
}
else
{
lean_object* v___x_51_; lean_object* v___x_52_; 
lean_dec(v_h__2_47_);
lean_dec(v_x_45_);
v___x_51_ = lean_box(0);
v___x_52_ = lean_apply_1(v_h__1_46_, v___x_51_);
return v___x_52_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepData_0__TensorEngine_Rules_streamChg_match__1_splitter(lean_object* v_motive_53_, lean_object* v_x_54_, lean_object* v_h__1_55_, lean_object* v_h__2_56_){
_start:
{
lean_object* v___x_57_; uint8_t v___x_58_; 
v___x_57_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepData_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0, &lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepData_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepData_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0);
v___x_58_ = lean_nat_dec_eq(v_x_54_, v___x_57_);
if (v___x_58_ == 0)
{
lean_object* v___x_59_; 
lean_dec(v_h__1_55_);
v___x_59_ = lean_apply_2(v_h__2_56_, v_x_54_, lean_box(0));
return v___x_59_;
}
else
{
lean_object* v___x_60_; lean_object* v___x_61_; 
lean_dec(v_h__2_56_);
lean_dec(v_x_54_);
v___x_60_ = lean_box(0);
v___x_61_ = lean_apply_1(v_h__1_55_, v___x_60_);
return v___x_61_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_Deep(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_WitAttend(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_WitDeepData(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_Deep(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_WitAttend(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Rules_Bundles_dnA = _init_lp_TensorEngine_TensorEngine_Rules_Bundles_dnA();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Bundles_dnA);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
