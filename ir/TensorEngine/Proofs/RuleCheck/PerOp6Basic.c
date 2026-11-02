// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.PerOp6Basic
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.PerOp5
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
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* lean_array_to_list(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_sumOpt(lean_object*);
lean_object* l_List_foldl___at___00Array_appendList_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Rules_ownTerms_spec__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_array_object lp_TensorEngine_TensorEngine_Rules_ownTerms___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_ownTerms___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_ownTerms___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_ownTerms(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_PerOp6Basic_0__TensorEngine_Rules_ownTerms_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_PerOp6Basic_0__TensorEngine_Rules_ownTerms_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Rules_ownTerms_spec__0(lean_object* v_k_1_, lean_object* v_x_2_, lean_object* v_mu_3_, lean_object* v_y_4_, lean_object* v_a_5_, lean_object* v_a_6_){
_start:
{
if (lean_obj_tag(v_a_5_) == 0)
{
lean_object* v___x_7_; 
lean_dec(v_y_4_);
lean_dec(v_mu_3_);
lean_dec(v_x_2_);
lean_dec(v_k_1_);
v___x_7_ = lean_array_to_list(v_a_6_);
return v___x_7_;
}
else
{
lean_object* v_head_8_; lean_object* v_tail_9_; lean_object* v___x_11_; uint8_t v_isShared_12_; uint8_t v_isSharedCheck_34_; 
v_head_8_ = lean_ctor_get(v_a_5_, 0);
v_tail_9_ = lean_ctor_get(v_a_5_, 1);
v_isSharedCheck_34_ = !lean_is_exclusive(v_a_5_);
if (v_isSharedCheck_34_ == 0)
{
v___x_11_ = v_a_5_;
v_isShared_12_ = v_isSharedCheck_34_;
goto v_resetjp_10_;
}
else
{
lean_inc(v_tail_9_);
lean_inc(v_head_8_);
lean_dec(v_a_5_);
v___x_11_ = lean_box(0);
v_isShared_12_ = v_isSharedCheck_34_;
goto v_resetjp_10_;
}
v_resetjp_10_:
{
lean_object* v___x_13_; lean_object* v___x_14_; lean_object* v___x_15_; lean_object* v___x_16_; lean_object* v___x_18_; 
lean_inc(v_k_1_);
v___x_13_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_13_, 0, v_k_1_);
v___x_14_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_14_, 0, v_head_8_);
lean_inc(v_x_2_);
v___x_15_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_15_, 0, v_x_2_);
v___x_16_ = lean_box(0);
if (v_isShared_12_ == 0)
{
lean_ctor_set(v___x_11_, 1, v___x_16_);
lean_ctor_set(v___x_11_, 0, v___x_15_);
v___x_18_ = v___x_11_;
goto v_reusejp_17_;
}
else
{
lean_object* v_reuseFailAlloc_33_; 
v_reuseFailAlloc_33_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_33_, 0, v___x_15_);
lean_ctor_set(v_reuseFailAlloc_33_, 1, v___x_16_);
v___x_18_ = v_reuseFailAlloc_33_;
goto v_reusejp_17_;
}
v_reusejp_17_:
{
lean_object* v___x_19_; lean_object* v___x_20_; lean_object* v___x_21_; lean_object* v___x_22_; lean_object* v___x_23_; lean_object* v___x_24_; lean_object* v___x_25_; lean_object* v___x_26_; lean_object* v___x_27_; lean_object* v___x_28_; lean_object* v___x_29_; lean_object* v___x_30_; lean_object* v___x_31_; 
lean_inc_ref(v___x_14_);
v___x_19_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_19_, 0, v___x_14_);
lean_ctor_set(v___x_19_, 1, v___x_18_);
lean_inc_n(v_mu_3_, 2);
v___x_20_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_20_, 0, v_mu_3_);
lean_ctor_set(v___x_20_, 1, v___x_19_);
lean_inc_ref(v___x_13_);
v___x_21_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_21_, 0, v___x_13_);
lean_ctor_set(v___x_21_, 1, v___x_20_);
v___x_22_ = lp_TensorEngine_TensorEngine_Rules_sumOpt(v___x_21_);
lean_inc(v_y_4_);
v___x_23_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_23_, 0, v_y_4_);
v___x_24_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_24_, 0, v___x_23_);
lean_ctor_set(v___x_24_, 1, v___x_16_);
v___x_25_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_25_, 0, v___x_14_);
lean_ctor_set(v___x_25_, 1, v___x_24_);
v___x_26_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_26_, 0, v_mu_3_);
lean_ctor_set(v___x_26_, 1, v___x_25_);
v___x_27_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_27_, 0, v___x_13_);
lean_ctor_set(v___x_27_, 1, v___x_26_);
v___x_28_ = lp_TensorEngine_TensorEngine_Rules_sumOpt(v___x_27_);
v___x_29_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_29_, 0, v___x_28_);
lean_ctor_set(v___x_29_, 1, v___x_16_);
v___x_30_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_30_, 0, v___x_22_);
lean_ctor_set(v___x_30_, 1, v___x_29_);
v___x_31_ = l_List_foldl___at___00Array_appendList_spec__0___redArg(v_a_6_, v___x_30_);
v_a_5_ = v_tail_9_;
v_a_6_ = v___x_31_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_ownTerms(lean_object* v_k_37_, lean_object* v_mu_38_, lean_object* v_ods_39_, lean_object* v_x_40_, lean_object* v_y_41_){
_start:
{
if (lean_obj_tag(v_mu_38_) == 0)
{
lean_object* v___x_42_; 
lean_dec(v_y_41_);
lean_dec(v_x_40_);
lean_dec(v_ods_39_);
lean_dec(v_k_37_);
v___x_42_ = lean_box(0);
return v___x_42_;
}
else
{
lean_object* v___x_43_; lean_object* v___x_44_; 
v___x_43_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_ownTerms___closed__0));
v___x_44_ = lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Rules_ownTerms_spec__0(v_k_37_, v_x_40_, v_mu_38_, v_y_41_, v_ods_39_, v___x_43_);
return v___x_44_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_PerOp6Basic_0__TensorEngine_Rules_ownTerms_match__1_splitter___redArg(lean_object* v_mu_45_, lean_object* v_h__1_46_, lean_object* v_h__2_47_){
_start:
{
if (lean_obj_tag(v_mu_45_) == 0)
{
lean_object* v___x_48_; lean_object* v___x_49_; 
lean_dec(v_h__2_47_);
v___x_48_ = lean_box(0);
v___x_49_ = lean_apply_1(v_h__1_46_, v___x_48_);
return v___x_49_;
}
else
{
lean_object* v_val_50_; lean_object* v___x_51_; 
lean_dec(v_h__1_46_);
v_val_50_ = lean_ctor_get(v_mu_45_, 0);
lean_inc(v_val_50_);
lean_dec_ref_known(v_mu_45_, 1);
v___x_51_ = lean_apply_1(v_h__2_47_, v_val_50_);
return v___x_51_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_PerOp6Basic_0__TensorEngine_Rules_ownTerms_match__1_splitter(lean_object* v_motive_52_, lean_object* v_mu_53_, lean_object* v_h__1_54_, lean_object* v_h__2_55_){
_start:
{
if (lean_obj_tag(v_mu_53_) == 0)
{
lean_object* v___x_56_; lean_object* v___x_57_; 
lean_dec(v_h__2_55_);
v___x_56_ = lean_box(0);
v___x_57_ = lean_apply_1(v_h__1_54_, v___x_56_);
return v___x_57_;
}
else
{
lean_object* v_val_58_; lean_object* v___x_59_; 
lean_dec(v_h__1_54_);
v_val_58_ = lean_ctor_get(v_mu_53_, 0);
lean_inc(v_val_58_);
lean_dec_ref_known(v_mu_53_, 1);
v___x_59_ = lean_apply_1(v_h__2_55_, v_val_58_);
return v___x_59_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_PerOp5(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_PerOp6Basic(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_PerOp5(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
