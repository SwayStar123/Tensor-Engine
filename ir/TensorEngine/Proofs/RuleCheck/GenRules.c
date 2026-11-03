// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.GenRules
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.Exp public import TensorEngine.Rules.Gen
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
lean_object* lp_mathlib_Nat_cast___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__1(lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LINEAR__LOOKUP;
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_smul(lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RMS__NORM__OUTPUT;
lean_object* lp_TensorEngine_TensorEngine_Rules_Claim_exponent(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_need___redArg(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_L2__NORM__OUTPUT;
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_add(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_lookupFanIn_spec__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "fan_in"};
static const lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_lookupFanIn_spec__0___closed__0 = (const lean_object*)&lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_lookupFanIn_spec__0___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_lookupFanIn_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_lookupFanIn_spec__0___boxed(lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_lookupFanIn___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_lookupFanIn___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_lookupFanIn;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_fans(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 23, .m_capacity = 23, .m_length = 22, .m_data = "l2 shift: not one term"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "l2"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "attrs[over]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "gain"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__6_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_l2Shift(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_normOutput___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 26, .m_capacity = 26, .m_length = 25, .m_data = "norm output: not one term"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_normOutput___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_normOutput___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_normOutput___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_normOutput___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_normOutput___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_normOutput___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_normOutput___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 22, .m_capacity = 22, .m_length = 21, .m_data = "the norm gain's sigma"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_normOutput___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_normOutput___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_normOutput(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_residualFactor___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "op.param"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_residualFactor___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_residualFactor___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_residualFactor___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 17, .m_capacity = 17, .m_length = 16, .m_data = "the step's sigma"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_residualFactor___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_residualFactor___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_residualFactor(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_residualFactor___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_eval_match__3_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_eval_match__3_splitter___redArg___boxed(lean_object**);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_eval_match__3_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_eval_match__3_splitter___boxed(lean_object**);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_eval_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_eval_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_evalArgs_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_evalArgs_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_holds_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_holds_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_evalCase_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_evalCase_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_var_match__3_splitter___redArg(uint8_t, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_var_match__3_splitter___redArg___boxed(lean_object**);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_var_match__3_splitter(lean_object*, uint8_t, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_var_match__3_splitter___boxed(lean_object**);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_attr_match__1_splitter___redArg(uint8_t, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_attr_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_attr_match__1_splitter(lean_object*, uint8_t, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_attr_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_str_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_str_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_flag_match__1_splitter___redArg(uint8_t, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_flag_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_flag_match__1_splitter(lean_object*, uint8_t, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_flag_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_combinations_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_combinations_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_requireAll_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_requireAll_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__List_lookup_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__List_lookup_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__List_filter_match__1_splitter___redArg(uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__List_filter_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__List_filter_match__1_splitter(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__List_filter_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Claim_termValue_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Claim_termValue_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Exp_maxList_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Exp_maxList_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_need_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_need_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_l2Shift_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_l2Shift_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_normOutput_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_normOutput_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_lookupFanIn_spec__0(lean_object* v_x_2_){
_start:
{
if (lean_obj_tag(v_x_2_) == 0)
{
lean_object* v___x_3_; 
v___x_3_ = lean_box(0);
return v___x_3_;
}
else
{
lean_object* v_head_4_; lean_object* v_tail_5_; lean_object* v_fst_6_; lean_object* v___x_7_; uint8_t v___x_8_; 
v_head_4_ = lean_ctor_get(v_x_2_, 0);
v_tail_5_ = lean_ctor_get(v_x_2_, 1);
v_fst_6_ = lean_ctor_get(v_head_4_, 0);
v___x_7_ = ((lean_object*)(lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_lookupFanIn_spec__0___closed__0));
v___x_8_ = lean_string_dec_eq(v_fst_6_, v___x_7_);
if (v___x_8_ == 0)
{
v_x_2_ = v_tail_5_;
goto _start;
}
else
{
lean_object* v___x_10_; 
lean_inc(v_head_4_);
v___x_10_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_10_, 0, v_head_4_);
return v___x_10_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_lookupFanIn_spec__0___boxed(lean_object* v_x_11_){
_start:
{
lean_object* v_res_12_; 
v_res_12_ = lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_lookupFanIn_spec__0(v_x_11_);
lean_dec(v_x_11_);
return v_res_12_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_lookupFanIn___closed__0(void){
_start:
{
lean_object* v___x_13_; lean_object* v___x_14_; 
v___x_13_ = lean_unsigned_to_nat(0u);
v___x_14_ = lp_mathlib_Nat_cast___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__1(v___x_13_);
return v___x_14_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_lookupFanIn(void){
_start:
{
lean_object* v___x_15_; lean_object* v_constants_16_; lean_object* v___x_17_; 
v___x_15_ = lp_TensorEngine_TensorEngine_Rules_Claims_LINEAR__LOOKUP;
v_constants_16_ = lean_ctor_get(v___x_15_, 2);
v___x_17_ = lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_lookupFanIn_spec__0(v_constants_16_);
if (lean_obj_tag(v___x_17_) == 0)
{
lean_object* v___x_18_; 
v___x_18_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_lookupFanIn___closed__0, &lp_TensorEngine_TensorEngine_Rules_lookupFanIn___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_lookupFanIn___closed__0);
return v___x_18_;
}
else
{
lean_object* v_val_19_; lean_object* v_snd_20_; 
v_val_19_ = lean_ctor_get(v___x_17_, 0);
lean_inc(v_val_19_);
lean_dec_ref_known(v___x_17_, 1);
v_snd_20_ = lean_ctor_get(v_val_19_, 1);
lean_inc(v_snd_20_);
lean_dec(v_val_19_);
return v_snd_20_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_fans(lean_object* v_op_21_){
_start:
{
lean_object* v_paramFanIn_22_; lean_object* v_paramFanOut_23_; uint8_t v_transpose_24_; uint8_t v_selects_25_; lean_object* v_fst_27_; lean_object* v_snd_28_; 
v_paramFanIn_22_ = lean_ctor_get(v_op_21_, 3);
lean_inc(v_paramFanIn_22_);
v_paramFanOut_23_ = lean_ctor_get(v_op_21_, 4);
lean_inc(v_paramFanOut_23_);
v_transpose_24_ = lean_ctor_get_uint8(v_op_21_, sizeof(void*)*37);
v_selects_25_ = lean_ctor_get_uint8(v_op_21_, sizeof(void*)*37 + 5);
lean_dec_ref(v_op_21_);
if (v_transpose_24_ == 0)
{
v_fst_27_ = v_paramFanIn_22_;
v_snd_28_ = v_paramFanOut_23_;
goto v___jp_26_;
}
else
{
v_fst_27_ = v_paramFanOut_23_;
v_snd_28_ = v_paramFanIn_22_;
goto v___jp_26_;
}
v___jp_26_:
{
if (v_selects_25_ == 0)
{
lean_object* v___x_29_; 
v___x_29_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_29_, 0, v_fst_27_);
lean_ctor_set(v___x_29_, 1, v_snd_28_);
return v___x_29_;
}
else
{
lean_object* v___x_30_; lean_object* v___x_31_; lean_object* v___x_32_; 
v___x_30_ = lp_TensorEngine_TensorEngine_Rules_lookupFanIn;
v___x_31_ = lp_TensorEngine_TensorEngine_Rules_Exp_smul(v___x_30_, v_fst_27_);
v___x_32_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_32_, 0, v___x_31_);
lean_ctor_set(v___x_32_, 1, v_snd_28_);
return v___x_32_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_l2Shift(lean_object* v_op_43_, lean_object* v_a_44_){
_start:
{
lean_object* v_normKind_47_; lean_object* v_over_48_; lean_object* v___x_49_; uint8_t v___x_50_; 
v_normKind_47_ = lean_ctor_get(v_op_43_, 9);
lean_inc_ref(v_normKind_47_);
v_over_48_ = lean_ctor_get(v_op_43_, 10);
lean_inc(v_over_48_);
lean_dec_ref(v_op_43_);
v___x_49_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__2));
v___x_50_ = lean_string_dec_eq(v_normKind_47_, v___x_49_);
lean_dec_ref(v_normKind_47_);
if (v___x_50_ == 0)
{
lean_object* v___x_51_; lean_object* v___x_52_; lean_object* v___x_53_; 
lean_dec(v_over_48_);
v___x_51_ = lean_box(0);
v___x_52_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_52_, 0, v___x_51_);
lean_ctor_set(v___x_52_, 1, v_a_44_);
v___x_53_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_53_, 0, v___x_52_);
return v___x_53_;
}
else
{
lean_object* v___x_54_; lean_object* v___x_55_; 
v___x_54_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__3));
v___x_55_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_over_48_, v___x_54_, v_a_44_);
if (lean_obj_tag(v___x_55_) == 0)
{
return v___x_55_;
}
else
{
lean_object* v_a_56_; lean_object* v_fst_57_; lean_object* v_snd_58_; lean_object* v___x_60_; uint8_t v_isShared_61_; uint8_t v_isSharedCheck_100_; 
v_a_56_ = lean_ctor_get(v___x_55_, 0);
lean_inc(v_a_56_);
lean_dec_ref_known(v___x_55_, 1);
v_fst_57_ = lean_ctor_get(v_a_56_, 0);
v_snd_58_ = lean_ctor_get(v_a_56_, 1);
v_isSharedCheck_100_ = !lean_is_exclusive(v_a_56_);
if (v_isSharedCheck_100_ == 0)
{
v___x_60_ = v_a_56_;
v_isShared_61_ = v_isSharedCheck_100_;
goto v_resetjp_59_;
}
else
{
lean_inc(v_snd_58_);
lean_inc(v_fst_57_);
lean_dec(v_a_56_);
v___x_60_ = lean_box(0);
v_isShared_61_ = v_isSharedCheck_100_;
goto v_resetjp_59_;
}
v_resetjp_59_:
{
lean_object* v___x_62_; lean_object* v___x_63_; lean_object* v___x_64_; lean_object* v___x_65_; lean_object* v___x_67_; 
v___x_62_ = lp_TensorEngine_TensorEngine_Rules_Claims_L2__NORM__OUTPUT;
v___x_63_ = lean_box(0);
v___x_64_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__5));
v___x_65_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__6));
if (v_isShared_61_ == 0)
{
lean_ctor_set(v___x_60_, 1, v_fst_57_);
lean_ctor_set(v___x_60_, 0, v___x_65_);
v___x_67_ = v___x_60_;
goto v_reusejp_66_;
}
else
{
lean_object* v_reuseFailAlloc_99_; 
v_reuseFailAlloc_99_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_99_, 0, v___x_65_);
lean_ctor_set(v_reuseFailAlloc_99_, 1, v_fst_57_);
v___x_67_ = v_reuseFailAlloc_99_;
goto v_reusejp_66_;
}
v_reusejp_66_:
{
lean_object* v___x_68_; lean_object* v___x_69_; lean_object* v___x_70_; 
v___x_68_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_68_, 0, v___x_67_);
lean_ctor_set(v___x_68_, 1, v___x_63_);
v___x_69_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_69_, 0, v___x_64_);
lean_ctor_set(v___x_69_, 1, v___x_68_);
v___x_70_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_62_, v___x_69_, v_snd_58_);
lean_dec_ref_known(v___x_69_, 2);
if (lean_obj_tag(v___x_70_) == 0)
{
lean_object* v_a_71_; lean_object* v___x_73_; uint8_t v_isShared_74_; uint8_t v_isSharedCheck_78_; 
v_a_71_ = lean_ctor_get(v___x_70_, 0);
v_isSharedCheck_78_ = !lean_is_exclusive(v___x_70_);
if (v_isSharedCheck_78_ == 0)
{
v___x_73_ = v___x_70_;
v_isShared_74_ = v_isSharedCheck_78_;
goto v_resetjp_72_;
}
else
{
lean_inc(v_a_71_);
lean_dec(v___x_70_);
v___x_73_ = lean_box(0);
v_isShared_74_ = v_isSharedCheck_78_;
goto v_resetjp_72_;
}
v_resetjp_72_:
{
lean_object* v___x_76_; 
if (v_isShared_74_ == 0)
{
v___x_76_ = v___x_73_;
goto v_reusejp_75_;
}
else
{
lean_object* v_reuseFailAlloc_77_; 
v_reuseFailAlloc_77_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_77_, 0, v_a_71_);
v___x_76_ = v_reuseFailAlloc_77_;
goto v_reusejp_75_;
}
v_reusejp_75_:
{
return v___x_76_;
}
}
}
else
{
lean_object* v_a_79_; lean_object* v___x_81_; uint8_t v_isShared_82_; uint8_t v_isSharedCheck_98_; 
v_a_79_ = lean_ctor_get(v___x_70_, 0);
v_isSharedCheck_98_ = !lean_is_exclusive(v___x_70_);
if (v_isSharedCheck_98_ == 0)
{
v___x_81_ = v___x_70_;
v_isShared_82_ = v_isSharedCheck_98_;
goto v_resetjp_80_;
}
else
{
lean_inc(v_a_79_);
lean_dec(v___x_70_);
v___x_81_ = lean_box(0);
v_isShared_82_ = v_isSharedCheck_98_;
goto v_resetjp_80_;
}
v_resetjp_80_:
{
lean_object* v_fst_83_; 
v_fst_83_ = lean_ctor_get(v_a_79_, 0);
lean_inc(v_fst_83_);
if (lean_obj_tag(v_fst_83_) == 1)
{
lean_object* v_tail_84_; 
v_tail_84_ = lean_ctor_get(v_fst_83_, 1);
if (lean_obj_tag(v_tail_84_) == 0)
{
lean_object* v_snd_85_; lean_object* v___x_87_; uint8_t v_isShared_88_; uint8_t v_isSharedCheck_96_; 
v_snd_85_ = lean_ctor_get(v_a_79_, 1);
v_isSharedCheck_96_ = !lean_is_exclusive(v_a_79_);
if (v_isSharedCheck_96_ == 0)
{
lean_object* v_unused_97_; 
v_unused_97_ = lean_ctor_get(v_a_79_, 0);
lean_dec(v_unused_97_);
v___x_87_ = v_a_79_;
v_isShared_88_ = v_isSharedCheck_96_;
goto v_resetjp_86_;
}
else
{
lean_inc(v_snd_85_);
lean_dec(v_a_79_);
v___x_87_ = lean_box(0);
v_isShared_88_ = v_isSharedCheck_96_;
goto v_resetjp_86_;
}
v_resetjp_86_:
{
lean_object* v_head_89_; lean_object* v___x_91_; 
v_head_89_ = lean_ctor_get(v_fst_83_, 0);
lean_inc(v_head_89_);
lean_dec_ref_known(v_fst_83_, 2);
if (v_isShared_88_ == 0)
{
lean_ctor_set(v___x_87_, 0, v_head_89_);
v___x_91_ = v___x_87_;
goto v_reusejp_90_;
}
else
{
lean_object* v_reuseFailAlloc_95_; 
v_reuseFailAlloc_95_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_95_, 0, v_head_89_);
lean_ctor_set(v_reuseFailAlloc_95_, 1, v_snd_85_);
v___x_91_ = v_reuseFailAlloc_95_;
goto v_reusejp_90_;
}
v_reusejp_90_:
{
lean_object* v___x_93_; 
if (v_isShared_82_ == 0)
{
lean_ctor_set(v___x_81_, 0, v___x_91_);
v___x_93_ = v___x_81_;
goto v_reusejp_92_;
}
else
{
lean_object* v_reuseFailAlloc_94_; 
v_reuseFailAlloc_94_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_94_, 0, v___x_91_);
v___x_93_ = v_reuseFailAlloc_94_;
goto v_reusejp_92_;
}
v_reusejp_92_:
{
return v___x_93_;
}
}
}
}
else
{
lean_dec_ref_known(v_fst_83_, 2);
lean_del_object(v___x_81_);
lean_dec(v_a_79_);
goto v___jp_45_;
}
}
else
{
lean_dec(v_fst_83_);
lean_del_object(v___x_81_);
lean_dec(v_a_79_);
goto v___jp_45_;
}
}
}
}
}
}
}
v___jp_45_:
{
lean_object* v___x_46_; 
v___x_46_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__1));
return v___x_46_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_normOutput(lean_object* v_op_105_, lean_object* v_p_106_, lean_object* v_a_107_){
_start:
{
lean_object* v_gain_111_; lean_object* v___y_112_; 
if (lean_obj_tag(v_p_106_) == 0)
{
lean_object* v___x_151_; 
v___x_151_ = lean_box(0);
v_gain_111_ = v___x_151_;
v___y_112_ = v_a_107_;
goto v___jp_110_;
}
else
{
lean_object* v_val_152_; lean_object* v_sigma_153_; lean_object* v___x_154_; lean_object* v___x_155_; 
v_val_152_ = lean_ctor_get(v_p_106_, 0);
lean_inc(v_val_152_);
lean_dec_ref_known(v_p_106_, 1);
v_sigma_153_ = lean_ctor_get(v_val_152_, 0);
lean_inc(v_sigma_153_);
lean_dec(v_val_152_);
v___x_154_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_normOutput___closed__2));
v___x_155_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_sigma_153_, v___x_154_, v_a_107_);
if (lean_obj_tag(v___x_155_) == 0)
{
lean_dec_ref(v_op_105_);
return v___x_155_;
}
else
{
lean_object* v_a_156_; lean_object* v_fst_157_; lean_object* v_snd_158_; 
v_a_156_ = lean_ctor_get(v___x_155_, 0);
lean_inc(v_a_156_);
lean_dec_ref_known(v___x_155_, 1);
v_fst_157_ = lean_ctor_get(v_a_156_, 0);
lean_inc(v_fst_157_);
v_snd_158_ = lean_ctor_get(v_a_156_, 1);
lean_inc(v_snd_158_);
lean_dec(v_a_156_);
v_gain_111_ = v_fst_157_;
v___y_112_ = v_snd_158_;
goto v___jp_110_;
}
}
v___jp_108_:
{
lean_object* v___x_109_; 
v___x_109_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_normOutput___closed__1));
return v___x_109_;
}
v___jp_110_:
{
lean_object* v___x_113_; lean_object* v___x_114_; lean_object* v___x_115_; lean_object* v___x_116_; lean_object* v___x_117_; lean_object* v___x_118_; 
v___x_113_ = lp_TensorEngine_TensorEngine_Rules_Claims_RMS__NORM__OUTPUT;
v___x_114_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_l2Shift___closed__4));
v___x_115_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_115_, 0, v___x_114_);
lean_ctor_set(v___x_115_, 1, v_gain_111_);
v___x_116_ = lean_box(0);
v___x_117_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_117_, 0, v___x_115_);
lean_ctor_set(v___x_117_, 1, v___x_116_);
v___x_118_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_113_, v___x_117_, v___y_112_);
lean_dec_ref_known(v___x_117_, 2);
if (lean_obj_tag(v___x_118_) == 0)
{
lean_object* v_a_119_; lean_object* v___x_121_; uint8_t v_isShared_122_; uint8_t v_isSharedCheck_126_; 
lean_dec_ref(v_op_105_);
v_a_119_ = lean_ctor_get(v___x_118_, 0);
v_isSharedCheck_126_ = !lean_is_exclusive(v___x_118_);
if (v_isSharedCheck_126_ == 0)
{
v___x_121_ = v___x_118_;
v_isShared_122_ = v_isSharedCheck_126_;
goto v_resetjp_120_;
}
else
{
lean_inc(v_a_119_);
lean_dec(v___x_118_);
v___x_121_ = lean_box(0);
v_isShared_122_ = v_isSharedCheck_126_;
goto v_resetjp_120_;
}
v_resetjp_120_:
{
lean_object* v___x_124_; 
if (v_isShared_122_ == 0)
{
v___x_124_ = v___x_121_;
goto v_reusejp_123_;
}
else
{
lean_object* v_reuseFailAlloc_125_; 
v_reuseFailAlloc_125_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_125_, 0, v_a_119_);
v___x_124_ = v_reuseFailAlloc_125_;
goto v_reusejp_123_;
}
v_reusejp_123_:
{
return v___x_124_;
}
}
}
else
{
lean_object* v_a_127_; lean_object* v_fst_128_; 
v_a_127_ = lean_ctor_get(v___x_118_, 0);
lean_inc(v_a_127_);
lean_dec_ref_known(v___x_118_, 1);
v_fst_128_ = lean_ctor_get(v_a_127_, 0);
lean_inc(v_fst_128_);
if (lean_obj_tag(v_fst_128_) == 1)
{
lean_object* v_tail_129_; 
v_tail_129_ = lean_ctor_get(v_fst_128_, 1);
if (lean_obj_tag(v_tail_129_) == 0)
{
lean_object* v_snd_130_; lean_object* v_head_131_; lean_object* v___x_132_; 
v_snd_130_ = lean_ctor_get(v_a_127_, 1);
lean_inc(v_snd_130_);
lean_dec(v_a_127_);
v_head_131_ = lean_ctor_get(v_fst_128_, 0);
lean_inc(v_head_131_);
lean_dec_ref_known(v_fst_128_, 2);
v___x_132_ = lp_TensorEngine_TensorEngine_Rules_l2Shift(v_op_105_, v_snd_130_);
if (lean_obj_tag(v___x_132_) == 0)
{
lean_dec(v_head_131_);
return v___x_132_;
}
else
{
lean_object* v_a_133_; lean_object* v___x_135_; uint8_t v_isShared_136_; uint8_t v_isSharedCheck_150_; 
v_a_133_ = lean_ctor_get(v___x_132_, 0);
v_isSharedCheck_150_ = !lean_is_exclusive(v___x_132_);
if (v_isSharedCheck_150_ == 0)
{
v___x_135_ = v___x_132_;
v_isShared_136_ = v_isSharedCheck_150_;
goto v_resetjp_134_;
}
else
{
lean_inc(v_a_133_);
lean_dec(v___x_132_);
v___x_135_ = lean_box(0);
v_isShared_136_ = v_isSharedCheck_150_;
goto v_resetjp_134_;
}
v_resetjp_134_:
{
lean_object* v_fst_137_; lean_object* v_snd_138_; lean_object* v___x_140_; uint8_t v_isShared_141_; uint8_t v_isSharedCheck_149_; 
v_fst_137_ = lean_ctor_get(v_a_133_, 0);
v_snd_138_ = lean_ctor_get(v_a_133_, 1);
v_isSharedCheck_149_ = !lean_is_exclusive(v_a_133_);
if (v_isSharedCheck_149_ == 0)
{
v___x_140_ = v_a_133_;
v_isShared_141_ = v_isSharedCheck_149_;
goto v_resetjp_139_;
}
else
{
lean_inc(v_snd_138_);
lean_inc(v_fst_137_);
lean_dec(v_a_133_);
v___x_140_ = lean_box(0);
v_isShared_141_ = v_isSharedCheck_149_;
goto v_resetjp_139_;
}
v_resetjp_139_:
{
lean_object* v___x_142_; lean_object* v___x_144_; 
v___x_142_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_head_131_, v_fst_137_);
if (v_isShared_141_ == 0)
{
lean_ctor_set(v___x_140_, 0, v___x_142_);
v___x_144_ = v___x_140_;
goto v_reusejp_143_;
}
else
{
lean_object* v_reuseFailAlloc_148_; 
v_reuseFailAlloc_148_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_148_, 0, v___x_142_);
lean_ctor_set(v_reuseFailAlloc_148_, 1, v_snd_138_);
v___x_144_ = v_reuseFailAlloc_148_;
goto v_reusejp_143_;
}
v_reusejp_143_:
{
lean_object* v___x_146_; 
if (v_isShared_136_ == 0)
{
lean_ctor_set(v___x_135_, 0, v___x_144_);
v___x_146_ = v___x_135_;
goto v_reusejp_145_;
}
else
{
lean_object* v_reuseFailAlloc_147_; 
v_reuseFailAlloc_147_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_147_, 0, v___x_144_);
v___x_146_ = v_reuseFailAlloc_147_;
goto v_reusejp_145_;
}
v_reusejp_145_:
{
return v___x_146_;
}
}
}
}
}
}
else
{
lean_dec_ref_known(v_fst_128_, 2);
lean_dec(v_a_127_);
lean_dec_ref(v_op_105_);
goto v___jp_108_;
}
}
else
{
lean_dec(v_fst_128_);
lean_dec(v_a_127_);
lean_dec_ref(v_op_105_);
goto v___jp_108_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_residualFactor(lean_object* v_op_161_, lean_object* v_p_162_, lean_object* v_factor_163_, lean_object* v_a_164_){
_start:
{
uint8_t v_normalized_165_; 
v_normalized_165_ = lean_ctor_get_uint8(v_op_161_, sizeof(void*)*37 + 2);
if (v_normalized_165_ == 0)
{
lean_object* v___x_166_; lean_object* v___x_167_; 
lean_dec(v_p_162_);
v___x_166_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_166_, 0, v_factor_163_);
lean_ctor_set(v___x_166_, 1, v_a_164_);
v___x_167_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_167_, 0, v___x_166_);
return v___x_167_;
}
else
{
lean_object* v___x_168_; lean_object* v___x_169_; 
v___x_168_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_residualFactor___closed__0));
v___x_169_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_p_162_, v___x_168_, v_a_164_);
if (lean_obj_tag(v___x_169_) == 0)
{
lean_object* v_a_170_; lean_object* v___x_172_; uint8_t v_isShared_173_; uint8_t v_isSharedCheck_177_; 
lean_dec(v_factor_163_);
v_a_170_ = lean_ctor_get(v___x_169_, 0);
v_isSharedCheck_177_ = !lean_is_exclusive(v___x_169_);
if (v_isSharedCheck_177_ == 0)
{
v___x_172_ = v___x_169_;
v_isShared_173_ = v_isSharedCheck_177_;
goto v_resetjp_171_;
}
else
{
lean_inc(v_a_170_);
lean_dec(v___x_169_);
v___x_172_ = lean_box(0);
v_isShared_173_ = v_isSharedCheck_177_;
goto v_resetjp_171_;
}
v_resetjp_171_:
{
lean_object* v___x_175_; 
if (v_isShared_173_ == 0)
{
v___x_175_ = v___x_172_;
goto v_reusejp_174_;
}
else
{
lean_object* v_reuseFailAlloc_176_; 
v_reuseFailAlloc_176_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_176_, 0, v_a_170_);
v___x_175_ = v_reuseFailAlloc_176_;
goto v_reusejp_174_;
}
v_reusejp_174_:
{
return v___x_175_;
}
}
}
else
{
lean_object* v_a_178_; lean_object* v_fst_179_; lean_object* v_snd_180_; lean_object* v_sigma_181_; lean_object* v___x_182_; lean_object* v___x_183_; 
v_a_178_ = lean_ctor_get(v___x_169_, 0);
lean_inc(v_a_178_);
lean_dec_ref_known(v___x_169_, 1);
v_fst_179_ = lean_ctor_get(v_a_178_, 0);
lean_inc(v_fst_179_);
v_snd_180_ = lean_ctor_get(v_a_178_, 1);
lean_inc(v_snd_180_);
lean_dec(v_a_178_);
v_sigma_181_ = lean_ctor_get(v_fst_179_, 0);
lean_inc(v_sigma_181_);
lean_dec(v_fst_179_);
v___x_182_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_residualFactor___closed__1));
v___x_183_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_sigma_181_, v___x_182_, v_snd_180_);
if (lean_obj_tag(v___x_183_) == 0)
{
lean_dec(v_factor_163_);
return v___x_183_;
}
else
{
lean_object* v_a_184_; lean_object* v___x_186_; uint8_t v_isShared_187_; uint8_t v_isSharedCheck_201_; 
v_a_184_ = lean_ctor_get(v___x_183_, 0);
v_isSharedCheck_201_ = !lean_is_exclusive(v___x_183_);
if (v_isSharedCheck_201_ == 0)
{
v___x_186_ = v___x_183_;
v_isShared_187_ = v_isSharedCheck_201_;
goto v_resetjp_185_;
}
else
{
lean_inc(v_a_184_);
lean_dec(v___x_183_);
v___x_186_ = lean_box(0);
v_isShared_187_ = v_isSharedCheck_201_;
goto v_resetjp_185_;
}
v_resetjp_185_:
{
lean_object* v_fst_188_; lean_object* v_snd_189_; lean_object* v___x_191_; uint8_t v_isShared_192_; uint8_t v_isSharedCheck_200_; 
v_fst_188_ = lean_ctor_get(v_a_184_, 0);
v_snd_189_ = lean_ctor_get(v_a_184_, 1);
v_isSharedCheck_200_ = !lean_is_exclusive(v_a_184_);
if (v_isSharedCheck_200_ == 0)
{
v___x_191_ = v_a_184_;
v_isShared_192_ = v_isSharedCheck_200_;
goto v_resetjp_190_;
}
else
{
lean_inc(v_snd_189_);
lean_inc(v_fst_188_);
lean_dec(v_a_184_);
v___x_191_ = lean_box(0);
v_isShared_192_ = v_isSharedCheck_200_;
goto v_resetjp_190_;
}
v_resetjp_190_:
{
lean_object* v___x_193_; lean_object* v___x_195_; 
v___x_193_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_factor_163_, v_fst_188_);
if (v_isShared_192_ == 0)
{
lean_ctor_set(v___x_191_, 0, v___x_193_);
v___x_195_ = v___x_191_;
goto v_reusejp_194_;
}
else
{
lean_object* v_reuseFailAlloc_199_; 
v_reuseFailAlloc_199_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_199_, 0, v___x_193_);
lean_ctor_set(v_reuseFailAlloc_199_, 1, v_snd_189_);
v___x_195_ = v_reuseFailAlloc_199_;
goto v_reusejp_194_;
}
v_reusejp_194_:
{
lean_object* v___x_197_; 
if (v_isShared_187_ == 0)
{
lean_ctor_set(v___x_186_, 0, v___x_195_);
v___x_197_ = v___x_186_;
goto v_reusejp_196_;
}
else
{
lean_object* v_reuseFailAlloc_198_; 
v_reuseFailAlloc_198_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_198_, 0, v___x_195_);
v___x_197_ = v_reuseFailAlloc_198_;
goto v_reusejp_196_;
}
v_reusejp_196_:
{
return v___x_197_;
}
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_residualFactor___boxed(lean_object* v_op_202_, lean_object* v_p_203_, lean_object* v_factor_204_, lean_object* v_a_205_){
_start:
{
lean_object* v_res_206_; 
v_res_206_ = lp_TensorEngine_TensorEngine_Rules_residualFactor(v_op_202_, v_p_203_, v_factor_204_, v_a_205_);
lean_dec_ref(v_op_202_);
return v_res_206_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_eval_match__3_splitter___redArg(lean_object* v_x_207_, lean_object* v_h__1_208_, lean_object* v_h__2_209_, lean_object* v_h__3_210_, lean_object* v_h__4_211_, lean_object* v_h__5_212_, lean_object* v_h__6_213_, lean_object* v_h__7_214_, lean_object* v_h__8_215_, lean_object* v_h__9_216_, lean_object* v_h__10_217_, lean_object* v_h__11_218_, lean_object* v_h__12_219_, lean_object* v_h__13_220_, lean_object* v_h__14_221_, lean_object* v_h__15_222_, lean_object* v_h__16_223_, lean_object* v_h__17_224_, lean_object* v_h__18_225_, lean_object* v_h__19_226_, lean_object* v_h__20_227_, lean_object* v_h__21_228_, lean_object* v_h__22_229_, lean_object* v_h__23_230_, lean_object* v_h__24_231_, lean_object* v_h__25_232_, lean_object* v_h__26_233_, lean_object* v_h__27_234_, lean_object* v_h__28_235_){
_start:
{
switch(lean_obj_tag(v_x_207_))
{
case 0:
{
lean_object* v_i_236_; lean_object* v___x_237_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
v_i_236_ = lean_ctor_get(v_x_207_, 0);
lean_inc(v_i_236_);
lean_dec_ref_known(v_x_207_, 1);
v___x_237_ = lean_apply_1(v_h__1_208_, v_i_236_);
return v___x_237_;
}
case 1:
{
lean_object* v_i_238_; lean_object* v___x_239_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__1_208_);
v_i_238_ = lean_ctor_get(v_x_207_, 0);
lean_inc(v_i_238_);
lean_dec_ref_known(v_x_207_, 1);
v___x_239_ = lean_apply_1(v_h__2_209_, v_i_238_);
return v___x_239_;
}
case 2:
{
uint8_t v_v_240_; lean_object* v___x_241_; lean_object* v___x_242_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v_v_240_ = lean_ctor_get_uint8(v_x_207_, 0);
lean_dec_ref_known(v_x_207_, 0);
v___x_241_ = lean_box(v_v_240_);
v___x_242_ = lean_apply_1(v_h__3_210_, v___x_241_);
return v___x_242_;
}
case 3:
{
uint8_t v_a_243_; lean_object* v___x_244_; lean_object* v___x_245_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v_a_243_ = lean_ctor_get_uint8(v_x_207_, 0);
lean_dec_ref_known(v_x_207_, 0);
v___x_244_ = lean_box(v_a_243_);
v___x_245_ = lean_apply_1(v_h__4_211_, v___x_244_);
return v___x_245_;
}
case 4:
{
lean_object* v___x_246_; lean_object* v___x_247_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v___x_246_ = lean_box(0);
v___x_247_ = lean_apply_1(v_h__5_212_, v___x_246_);
return v___x_247_;
}
case 5:
{
lean_object* v___x_248_; lean_object* v___x_249_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v___x_248_ = lean_box(0);
v___x_249_ = lean_apply_1(v_h__6_213_, v___x_248_);
return v___x_249_;
}
case 6:
{
lean_object* v_a_250_; lean_object* v_b_251_; lean_object* v___x_252_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v_a_250_ = lean_ctor_get(v_x_207_, 0);
lean_inc(v_a_250_);
v_b_251_ = lean_ctor_get(v_x_207_, 1);
lean_inc(v_b_251_);
lean_dec_ref_known(v_x_207_, 2);
v___x_252_ = lean_apply_2(v_h__7_214_, v_a_250_, v_b_251_);
return v___x_252_;
}
case 7:
{
lean_object* v_a_253_; lean_object* v_b_254_; lean_object* v___x_255_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v_a_253_ = lean_ctor_get(v_x_207_, 0);
lean_inc(v_a_253_);
v_b_254_ = lean_ctor_get(v_x_207_, 1);
lean_inc(v_b_254_);
lean_dec_ref_known(v_x_207_, 2);
v___x_255_ = lean_apply_2(v_h__8_215_, v_a_253_, v_b_254_);
return v___x_255_;
}
case 8:
{
lean_object* v_c_256_; lean_object* v_name_257_; lean_object* v_e_258_; lean_object* v___x_259_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v_c_256_ = lean_ctor_get(v_x_207_, 0);
lean_inc_ref(v_c_256_);
v_name_257_ = lean_ctor_get(v_x_207_, 1);
lean_inc_ref(v_name_257_);
v_e_258_ = lean_ctor_get(v_x_207_, 2);
lean_inc(v_e_258_);
lean_dec_ref_known(v_x_207_, 3);
v___x_259_ = lean_apply_3(v_h__9_216_, v_c_256_, v_name_257_, v_e_258_);
return v___x_259_;
}
case 9:
{
lean_object* v_a_260_; lean_object* v_b_261_; lean_object* v___x_262_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v_a_260_ = lean_ctor_get(v_x_207_, 0);
lean_inc(v_a_260_);
v_b_261_ = lean_ctor_get(v_x_207_, 1);
lean_inc(v_b_261_);
lean_dec_ref_known(v_x_207_, 2);
v___x_262_ = lean_apply_2(v_h__10_217_, v_a_260_, v_b_261_);
return v___x_262_;
}
case 10:
{
lean_object* v_e_263_; lean_object* v___x_264_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v_e_263_ = lean_ctor_get(v_x_207_, 0);
lean_inc(v_e_263_);
lean_dec_ref_known(v_x_207_, 1);
v___x_264_ = lean_apply_1(v_h__11_218_, v_e_263_);
return v___x_264_;
}
case 11:
{
lean_object* v_a_265_; lean_object* v_b_266_; lean_object* v___x_267_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v_a_265_ = lean_ctor_get(v_x_207_, 0);
lean_inc(v_a_265_);
v_b_266_ = lean_ctor_get(v_x_207_, 1);
lean_inc(v_b_266_);
lean_dec_ref_known(v_x_207_, 2);
v___x_267_ = lean_apply_2(v_h__12_219_, v_a_265_, v_b_266_);
return v___x_267_;
}
case 12:
{
lean_object* v_a_268_; lean_object* v_b_269_; lean_object* v___x_270_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v_a_268_ = lean_ctor_get(v_x_207_, 0);
lean_inc(v_a_268_);
v_b_269_ = lean_ctor_get(v_x_207_, 1);
lean_inc(v_b_269_);
lean_dec_ref_known(v_x_207_, 2);
v___x_270_ = lean_apply_2(v_h__13_220_, v_a_268_, v_b_269_);
return v___x_270_;
}
case 13:
{
lean_object* v_c_271_; lean_object* v_args_272_; uint8_t v_present_273_; lean_object* v___x_274_; lean_object* v___x_275_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v_c_271_ = lean_ctor_get(v_x_207_, 0);
lean_inc_ref(v_c_271_);
v_args_272_ = lean_ctor_get(v_x_207_, 1);
lean_inc(v_args_272_);
v_present_273_ = lean_ctor_get_uint8(v_x_207_, sizeof(void*)*2);
lean_dec_ref_known(v_x_207_, 2);
v___x_274_ = lean_box(v_present_273_);
v___x_275_ = lean_apply_3(v_h__14_221_, v_c_271_, v_args_272_, v___x_274_);
return v___x_275_;
}
case 14:
{
lean_object* v_e_276_; lean_object* v_i_277_; lean_object* v_count_278_; lean_object* v___x_279_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v_e_276_ = lean_ctor_get(v_x_207_, 0);
lean_inc(v_e_276_);
v_i_277_ = lean_ctor_get(v_x_207_, 1);
lean_inc(v_i_277_);
v_count_278_ = lean_ctor_get(v_x_207_, 2);
lean_inc(v_count_278_);
lean_dec_ref_known(v_x_207_, 3);
v___x_279_ = lean_apply_3(v_h__15_222_, v_e_276_, v_i_277_, v_count_278_);
return v___x_279_;
}
case 15:
{
lean_object* v_c_280_; lean_object* v_a_281_; lean_object* v_b_282_; lean_object* v___x_283_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v_c_280_ = lean_ctor_get(v_x_207_, 0);
lean_inc_ref(v_c_280_);
v_a_281_ = lean_ctor_get(v_x_207_, 1);
lean_inc(v_a_281_);
v_b_282_ = lean_ctor_get(v_x_207_, 2);
lean_inc(v_b_282_);
lean_dec_ref_known(v_x_207_, 3);
v___x_283_ = lean_apply_3(v_h__16_223_, v_c_280_, v_a_281_, v_b_282_);
return v___x_283_;
}
case 16:
{
lean_object* v_s_284_; lean_object* v_cases_285_; lean_object* v___x_286_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v_s_284_ = lean_ctor_get(v_x_207_, 0);
lean_inc_ref(v_s_284_);
v_cases_285_ = lean_ctor_get(v_x_207_, 1);
lean_inc(v_cases_285_);
lean_dec_ref_known(v_x_207_, 2);
v___x_286_ = lean_apply_2(v_h__17_224_, v_s_284_, v_cases_285_);
return v___x_286_;
}
case 17:
{
lean_object* v_e_287_; lean_object* v_what_288_; lean_object* v___x_289_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v_e_287_ = lean_ctor_get(v_x_207_, 0);
lean_inc(v_e_287_);
v_what_288_ = lean_ctor_get(v_x_207_, 1);
lean_inc_ref(v_what_288_);
lean_dec_ref_known(v_x_207_, 2);
v___x_289_ = lean_apply_2(v_h__18_225_, v_e_287_, v_what_288_);
return v___x_289_;
}
case 18:
{
lean_object* v_name_290_; lean_object* v_value_291_; lean_object* v_body_292_; lean_object* v___x_293_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v_name_290_ = lean_ctor_get(v_x_207_, 0);
lean_inc_ref(v_name_290_);
v_value_291_ = lean_ctor_get(v_x_207_, 1);
lean_inc(v_value_291_);
v_body_292_ = lean_ctor_get(v_x_207_, 2);
lean_inc(v_body_292_);
lean_dec_ref_known(v_x_207_, 3);
v___x_293_ = lean_apply_3(v_h__19_226_, v_name_290_, v_value_291_, v_body_292_);
return v___x_293_;
}
case 19:
{
lean_object* v_name_294_; lean_object* v___x_295_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v_name_294_ = lean_ctor_get(v_x_207_, 0);
lean_inc_ref(v_name_294_);
lean_dec_ref_known(v_x_207_, 1);
v___x_295_ = lean_apply_1(v_h__20_227_, v_name_294_);
return v___x_295_;
}
case 20:
{
lean_object* v_e_296_; lean_object* v___x_297_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v_e_296_ = lean_ctor_get(v_x_207_, 0);
lean_inc(v_e_296_);
lean_dec_ref_known(v_x_207_, 1);
v___x_297_ = lean_apply_1(v_h__21_228_, v_e_296_);
return v___x_297_;
}
case 21:
{
lean_object* v_what_298_; lean_object* v___x_299_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v_what_298_ = lean_ctor_get(v_x_207_, 0);
lean_inc_ref(v_what_298_);
lean_dec_ref_known(v_x_207_, 1);
v___x_299_ = lean_apply_1(v_h__22_229_, v_what_298_);
return v___x_299_;
}
case 22:
{
lean_object* v_operand_300_; lean_object* v_gain_301_; uint8_t v_saturates_302_; lean_object* v___x_303_; lean_object* v___x_304_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v_operand_300_ = lean_ctor_get(v_x_207_, 0);
lean_inc(v_operand_300_);
v_gain_301_ = lean_ctor_get(v_x_207_, 1);
lean_inc(v_gain_301_);
v_saturates_302_ = lean_ctor_get_uint8(v_x_207_, sizeof(void*)*2);
lean_dec_ref_known(v_x_207_, 2);
v___x_303_ = lean_box(v_saturates_302_);
v___x_304_ = lean_apply_3(v_h__23_230_, v_operand_300_, v_gain_301_, v___x_303_);
return v___x_304_;
}
case 23:
{
lean_object* v_channel_305_; lean_object* v_e_306_; lean_object* v___x_307_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v_channel_305_ = lean_ctor_get(v_x_207_, 0);
lean_inc_ref(v_channel_305_);
v_e_306_ = lean_ctor_get(v_x_207_, 1);
lean_inc(v_e_306_);
lean_dec_ref_known(v_x_207_, 2);
v___x_307_ = lean_apply_2(v_h__24_231_, v_channel_305_, v_e_306_);
return v___x_307_;
}
case 24:
{
lean_object* v_effect_308_; lean_object* v_next_309_; lean_object* v___x_310_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v_effect_308_ = lean_ctor_get(v_x_207_, 0);
lean_inc(v_effect_308_);
v_next_309_ = lean_ctor_get(v_x_207_, 1);
lean_inc(v_next_309_);
lean_dec_ref_known(v_x_207_, 2);
v___x_310_ = lean_apply_2(v_h__25_232_, v_effect_308_, v_next_309_);
return v___x_310_;
}
case 25:
{
lean_object* v_fanIn_311_; lean_object* v_fanOut_312_; lean_object* v_how_313_; lean_object* v_positions_314_; lean_object* v_rank_315_; lean_object* v___x_316_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__27_234_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v_fanIn_311_ = lean_ctor_get(v_x_207_, 0);
lean_inc(v_fanIn_311_);
v_fanOut_312_ = lean_ctor_get(v_x_207_, 1);
lean_inc(v_fanOut_312_);
v_how_313_ = lean_ctor_get(v_x_207_, 2);
lean_inc_ref(v_how_313_);
v_positions_314_ = lean_ctor_get(v_x_207_, 3);
lean_inc(v_positions_314_);
v_rank_315_ = lean_ctor_get(v_x_207_, 4);
lean_inc(v_rank_315_);
lean_dec_ref_known(v_x_207_, 5);
v___x_316_ = lean_apply_5(v_h__26_233_, v_fanIn_311_, v_fanOut_312_, v_how_313_, v_positions_314_, v_rank_315_);
return v___x_316_;
}
case 26:
{
lean_object* v_size_317_; lean_object* v_how_318_; lean_object* v___x_319_; 
lean_dec(v_h__28_235_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v_size_317_ = lean_ctor_get(v_x_207_, 0);
lean_inc(v_size_317_);
v_how_318_ = lean_ctor_get(v_x_207_, 1);
lean_inc_ref(v_how_318_);
lean_dec_ref_known(v_x_207_, 2);
v___x_319_ = lean_apply_2(v_h__27_234_, v_size_317_, v_how_318_);
return v___x_319_;
}
default: 
{
lean_object* v_fanIn_320_; lean_object* v_fanOut_321_; lean_object* v_share_322_; lean_object* v___x_323_; 
lean_dec(v_h__27_234_);
lean_dec(v_h__26_233_);
lean_dec(v_h__25_232_);
lean_dec(v_h__24_231_);
lean_dec(v_h__23_230_);
lean_dec(v_h__22_229_);
lean_dec(v_h__21_228_);
lean_dec(v_h__20_227_);
lean_dec(v_h__19_226_);
lean_dec(v_h__18_225_);
lean_dec(v_h__17_224_);
lean_dec(v_h__16_223_);
lean_dec(v_h__15_222_);
lean_dec(v_h__14_221_);
lean_dec(v_h__13_220_);
lean_dec(v_h__12_219_);
lean_dec(v_h__11_218_);
lean_dec(v_h__10_217_);
lean_dec(v_h__9_216_);
lean_dec(v_h__8_215_);
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v_fanIn_320_ = lean_ctor_get(v_x_207_, 0);
lean_inc(v_fanIn_320_);
v_fanOut_321_ = lean_ctor_get(v_x_207_, 1);
lean_inc(v_fanOut_321_);
v_share_322_ = lean_ctor_get(v_x_207_, 2);
lean_inc(v_share_322_);
lean_dec_ref_known(v_x_207_, 3);
v___x_323_ = lean_apply_3(v_h__28_235_, v_fanIn_320_, v_fanOut_321_, v_share_322_);
return v___x_323_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_eval_match__3_splitter___redArg___boxed(lean_object** _args){
lean_object* v_x_324_ = _args[0];
lean_object* v_h__1_325_ = _args[1];
lean_object* v_h__2_326_ = _args[2];
lean_object* v_h__3_327_ = _args[3];
lean_object* v_h__4_328_ = _args[4];
lean_object* v_h__5_329_ = _args[5];
lean_object* v_h__6_330_ = _args[6];
lean_object* v_h__7_331_ = _args[7];
lean_object* v_h__8_332_ = _args[8];
lean_object* v_h__9_333_ = _args[9];
lean_object* v_h__10_334_ = _args[10];
lean_object* v_h__11_335_ = _args[11];
lean_object* v_h__12_336_ = _args[12];
lean_object* v_h__13_337_ = _args[13];
lean_object* v_h__14_338_ = _args[14];
lean_object* v_h__15_339_ = _args[15];
lean_object* v_h__16_340_ = _args[16];
lean_object* v_h__17_341_ = _args[17];
lean_object* v_h__18_342_ = _args[18];
lean_object* v_h__19_343_ = _args[19];
lean_object* v_h__20_344_ = _args[20];
lean_object* v_h__21_345_ = _args[21];
lean_object* v_h__22_346_ = _args[22];
lean_object* v_h__23_347_ = _args[23];
lean_object* v_h__24_348_ = _args[24];
lean_object* v_h__25_349_ = _args[25];
lean_object* v_h__26_350_ = _args[26];
lean_object* v_h__27_351_ = _args[27];
lean_object* v_h__28_352_ = _args[28];
_start:
{
lean_object* v_res_353_; 
v_res_353_ = lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_eval_match__3_splitter___redArg(v_x_324_, v_h__1_325_, v_h__2_326_, v_h__3_327_, v_h__4_328_, v_h__5_329_, v_h__6_330_, v_h__7_331_, v_h__8_332_, v_h__9_333_, v_h__10_334_, v_h__11_335_, v_h__12_336_, v_h__13_337_, v_h__14_338_, v_h__15_339_, v_h__16_340_, v_h__17_341_, v_h__18_342_, v_h__19_343_, v_h__20_344_, v_h__21_345_, v_h__22_346_, v_h__23_347_, v_h__24_348_, v_h__25_349_, v_h__26_350_, v_h__27_351_, v_h__28_352_);
return v_res_353_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_eval_match__3_splitter(lean_object* v_motive_354_, lean_object* v_x_355_, lean_object* v_h__1_356_, lean_object* v_h__2_357_, lean_object* v_h__3_358_, lean_object* v_h__4_359_, lean_object* v_h__5_360_, lean_object* v_h__6_361_, lean_object* v_h__7_362_, lean_object* v_h__8_363_, lean_object* v_h__9_364_, lean_object* v_h__10_365_, lean_object* v_h__11_366_, lean_object* v_h__12_367_, lean_object* v_h__13_368_, lean_object* v_h__14_369_, lean_object* v_h__15_370_, lean_object* v_h__16_371_, lean_object* v_h__17_372_, lean_object* v_h__18_373_, lean_object* v_h__19_374_, lean_object* v_h__20_375_, lean_object* v_h__21_376_, lean_object* v_h__22_377_, lean_object* v_h__23_378_, lean_object* v_h__24_379_, lean_object* v_h__25_380_, lean_object* v_h__26_381_, lean_object* v_h__27_382_, lean_object* v_h__28_383_){
_start:
{
switch(lean_obj_tag(v_x_355_))
{
case 0:
{
lean_object* v_i_384_; lean_object* v___x_385_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
v_i_384_ = lean_ctor_get(v_x_355_, 0);
lean_inc(v_i_384_);
lean_dec_ref_known(v_x_355_, 1);
v___x_385_ = lean_apply_1(v_h__1_356_, v_i_384_);
return v___x_385_;
}
case 1:
{
lean_object* v_i_386_; lean_object* v___x_387_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__1_356_);
v_i_386_ = lean_ctor_get(v_x_355_, 0);
lean_inc(v_i_386_);
lean_dec_ref_known(v_x_355_, 1);
v___x_387_ = lean_apply_1(v_h__2_357_, v_i_386_);
return v___x_387_;
}
case 2:
{
uint8_t v_v_388_; lean_object* v___x_389_; lean_object* v___x_390_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v_v_388_ = lean_ctor_get_uint8(v_x_355_, 0);
lean_dec_ref_known(v_x_355_, 0);
v___x_389_ = lean_box(v_v_388_);
v___x_390_ = lean_apply_1(v_h__3_358_, v___x_389_);
return v___x_390_;
}
case 3:
{
uint8_t v_a_391_; lean_object* v___x_392_; lean_object* v___x_393_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v_a_391_ = lean_ctor_get_uint8(v_x_355_, 0);
lean_dec_ref_known(v_x_355_, 0);
v___x_392_ = lean_box(v_a_391_);
v___x_393_ = lean_apply_1(v_h__4_359_, v___x_392_);
return v___x_393_;
}
case 4:
{
lean_object* v___x_394_; lean_object* v___x_395_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v___x_394_ = lean_box(0);
v___x_395_ = lean_apply_1(v_h__5_360_, v___x_394_);
return v___x_395_;
}
case 5:
{
lean_object* v___x_396_; lean_object* v___x_397_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v___x_396_ = lean_box(0);
v___x_397_ = lean_apply_1(v_h__6_361_, v___x_396_);
return v___x_397_;
}
case 6:
{
lean_object* v_a_398_; lean_object* v_b_399_; lean_object* v___x_400_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v_a_398_ = lean_ctor_get(v_x_355_, 0);
lean_inc(v_a_398_);
v_b_399_ = lean_ctor_get(v_x_355_, 1);
lean_inc(v_b_399_);
lean_dec_ref_known(v_x_355_, 2);
v___x_400_ = lean_apply_2(v_h__7_362_, v_a_398_, v_b_399_);
return v___x_400_;
}
case 7:
{
lean_object* v_a_401_; lean_object* v_b_402_; lean_object* v___x_403_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v_a_401_ = lean_ctor_get(v_x_355_, 0);
lean_inc(v_a_401_);
v_b_402_ = lean_ctor_get(v_x_355_, 1);
lean_inc(v_b_402_);
lean_dec_ref_known(v_x_355_, 2);
v___x_403_ = lean_apply_2(v_h__8_363_, v_a_401_, v_b_402_);
return v___x_403_;
}
case 8:
{
lean_object* v_c_404_; lean_object* v_name_405_; lean_object* v_e_406_; lean_object* v___x_407_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v_c_404_ = lean_ctor_get(v_x_355_, 0);
lean_inc_ref(v_c_404_);
v_name_405_ = lean_ctor_get(v_x_355_, 1);
lean_inc_ref(v_name_405_);
v_e_406_ = lean_ctor_get(v_x_355_, 2);
lean_inc(v_e_406_);
lean_dec_ref_known(v_x_355_, 3);
v___x_407_ = lean_apply_3(v_h__9_364_, v_c_404_, v_name_405_, v_e_406_);
return v___x_407_;
}
case 9:
{
lean_object* v_a_408_; lean_object* v_b_409_; lean_object* v___x_410_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v_a_408_ = lean_ctor_get(v_x_355_, 0);
lean_inc(v_a_408_);
v_b_409_ = lean_ctor_get(v_x_355_, 1);
lean_inc(v_b_409_);
lean_dec_ref_known(v_x_355_, 2);
v___x_410_ = lean_apply_2(v_h__10_365_, v_a_408_, v_b_409_);
return v___x_410_;
}
case 10:
{
lean_object* v_e_411_; lean_object* v___x_412_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v_e_411_ = lean_ctor_get(v_x_355_, 0);
lean_inc(v_e_411_);
lean_dec_ref_known(v_x_355_, 1);
v___x_412_ = lean_apply_1(v_h__11_366_, v_e_411_);
return v___x_412_;
}
case 11:
{
lean_object* v_a_413_; lean_object* v_b_414_; lean_object* v___x_415_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v_a_413_ = lean_ctor_get(v_x_355_, 0);
lean_inc(v_a_413_);
v_b_414_ = lean_ctor_get(v_x_355_, 1);
lean_inc(v_b_414_);
lean_dec_ref_known(v_x_355_, 2);
v___x_415_ = lean_apply_2(v_h__12_367_, v_a_413_, v_b_414_);
return v___x_415_;
}
case 12:
{
lean_object* v_a_416_; lean_object* v_b_417_; lean_object* v___x_418_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v_a_416_ = lean_ctor_get(v_x_355_, 0);
lean_inc(v_a_416_);
v_b_417_ = lean_ctor_get(v_x_355_, 1);
lean_inc(v_b_417_);
lean_dec_ref_known(v_x_355_, 2);
v___x_418_ = lean_apply_2(v_h__13_368_, v_a_416_, v_b_417_);
return v___x_418_;
}
case 13:
{
lean_object* v_c_419_; lean_object* v_args_420_; uint8_t v_present_421_; lean_object* v___x_422_; lean_object* v___x_423_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v_c_419_ = lean_ctor_get(v_x_355_, 0);
lean_inc_ref(v_c_419_);
v_args_420_ = lean_ctor_get(v_x_355_, 1);
lean_inc(v_args_420_);
v_present_421_ = lean_ctor_get_uint8(v_x_355_, sizeof(void*)*2);
lean_dec_ref_known(v_x_355_, 2);
v___x_422_ = lean_box(v_present_421_);
v___x_423_ = lean_apply_3(v_h__14_369_, v_c_419_, v_args_420_, v___x_422_);
return v___x_423_;
}
case 14:
{
lean_object* v_e_424_; lean_object* v_i_425_; lean_object* v_count_426_; lean_object* v___x_427_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v_e_424_ = lean_ctor_get(v_x_355_, 0);
lean_inc(v_e_424_);
v_i_425_ = lean_ctor_get(v_x_355_, 1);
lean_inc(v_i_425_);
v_count_426_ = lean_ctor_get(v_x_355_, 2);
lean_inc(v_count_426_);
lean_dec_ref_known(v_x_355_, 3);
v___x_427_ = lean_apply_3(v_h__15_370_, v_e_424_, v_i_425_, v_count_426_);
return v___x_427_;
}
case 15:
{
lean_object* v_c_428_; lean_object* v_a_429_; lean_object* v_b_430_; lean_object* v___x_431_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v_c_428_ = lean_ctor_get(v_x_355_, 0);
lean_inc_ref(v_c_428_);
v_a_429_ = lean_ctor_get(v_x_355_, 1);
lean_inc(v_a_429_);
v_b_430_ = lean_ctor_get(v_x_355_, 2);
lean_inc(v_b_430_);
lean_dec_ref_known(v_x_355_, 3);
v___x_431_ = lean_apply_3(v_h__16_371_, v_c_428_, v_a_429_, v_b_430_);
return v___x_431_;
}
case 16:
{
lean_object* v_s_432_; lean_object* v_cases_433_; lean_object* v___x_434_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v_s_432_ = lean_ctor_get(v_x_355_, 0);
lean_inc_ref(v_s_432_);
v_cases_433_ = lean_ctor_get(v_x_355_, 1);
lean_inc(v_cases_433_);
lean_dec_ref_known(v_x_355_, 2);
v___x_434_ = lean_apply_2(v_h__17_372_, v_s_432_, v_cases_433_);
return v___x_434_;
}
case 17:
{
lean_object* v_e_435_; lean_object* v_what_436_; lean_object* v___x_437_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v_e_435_ = lean_ctor_get(v_x_355_, 0);
lean_inc(v_e_435_);
v_what_436_ = lean_ctor_get(v_x_355_, 1);
lean_inc_ref(v_what_436_);
lean_dec_ref_known(v_x_355_, 2);
v___x_437_ = lean_apply_2(v_h__18_373_, v_e_435_, v_what_436_);
return v___x_437_;
}
case 18:
{
lean_object* v_name_438_; lean_object* v_value_439_; lean_object* v_body_440_; lean_object* v___x_441_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v_name_438_ = lean_ctor_get(v_x_355_, 0);
lean_inc_ref(v_name_438_);
v_value_439_ = lean_ctor_get(v_x_355_, 1);
lean_inc(v_value_439_);
v_body_440_ = lean_ctor_get(v_x_355_, 2);
lean_inc(v_body_440_);
lean_dec_ref_known(v_x_355_, 3);
v___x_441_ = lean_apply_3(v_h__19_374_, v_name_438_, v_value_439_, v_body_440_);
return v___x_441_;
}
case 19:
{
lean_object* v_name_442_; lean_object* v___x_443_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v_name_442_ = lean_ctor_get(v_x_355_, 0);
lean_inc_ref(v_name_442_);
lean_dec_ref_known(v_x_355_, 1);
v___x_443_ = lean_apply_1(v_h__20_375_, v_name_442_);
return v___x_443_;
}
case 20:
{
lean_object* v_e_444_; lean_object* v___x_445_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v_e_444_ = lean_ctor_get(v_x_355_, 0);
lean_inc(v_e_444_);
lean_dec_ref_known(v_x_355_, 1);
v___x_445_ = lean_apply_1(v_h__21_376_, v_e_444_);
return v___x_445_;
}
case 21:
{
lean_object* v_what_446_; lean_object* v___x_447_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v_what_446_ = lean_ctor_get(v_x_355_, 0);
lean_inc_ref(v_what_446_);
lean_dec_ref_known(v_x_355_, 1);
v___x_447_ = lean_apply_1(v_h__22_377_, v_what_446_);
return v___x_447_;
}
case 22:
{
lean_object* v_operand_448_; lean_object* v_gain_449_; uint8_t v_saturates_450_; lean_object* v___x_451_; lean_object* v___x_452_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v_operand_448_ = lean_ctor_get(v_x_355_, 0);
lean_inc(v_operand_448_);
v_gain_449_ = lean_ctor_get(v_x_355_, 1);
lean_inc(v_gain_449_);
v_saturates_450_ = lean_ctor_get_uint8(v_x_355_, sizeof(void*)*2);
lean_dec_ref_known(v_x_355_, 2);
v___x_451_ = lean_box(v_saturates_450_);
v___x_452_ = lean_apply_3(v_h__23_378_, v_operand_448_, v_gain_449_, v___x_451_);
return v___x_452_;
}
case 23:
{
lean_object* v_channel_453_; lean_object* v_e_454_; lean_object* v___x_455_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v_channel_453_ = lean_ctor_get(v_x_355_, 0);
lean_inc_ref(v_channel_453_);
v_e_454_ = lean_ctor_get(v_x_355_, 1);
lean_inc(v_e_454_);
lean_dec_ref_known(v_x_355_, 2);
v___x_455_ = lean_apply_2(v_h__24_379_, v_channel_453_, v_e_454_);
return v___x_455_;
}
case 24:
{
lean_object* v_effect_456_; lean_object* v_next_457_; lean_object* v___x_458_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v_effect_456_ = lean_ctor_get(v_x_355_, 0);
lean_inc(v_effect_456_);
v_next_457_ = lean_ctor_get(v_x_355_, 1);
lean_inc(v_next_457_);
lean_dec_ref_known(v_x_355_, 2);
v___x_458_ = lean_apply_2(v_h__25_380_, v_effect_456_, v_next_457_);
return v___x_458_;
}
case 25:
{
lean_object* v_fanIn_459_; lean_object* v_fanOut_460_; lean_object* v_how_461_; lean_object* v_positions_462_; lean_object* v_rank_463_; lean_object* v___x_464_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__27_382_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v_fanIn_459_ = lean_ctor_get(v_x_355_, 0);
lean_inc(v_fanIn_459_);
v_fanOut_460_ = lean_ctor_get(v_x_355_, 1);
lean_inc(v_fanOut_460_);
v_how_461_ = lean_ctor_get(v_x_355_, 2);
lean_inc_ref(v_how_461_);
v_positions_462_ = lean_ctor_get(v_x_355_, 3);
lean_inc(v_positions_462_);
v_rank_463_ = lean_ctor_get(v_x_355_, 4);
lean_inc(v_rank_463_);
lean_dec_ref_known(v_x_355_, 5);
v___x_464_ = lean_apply_5(v_h__26_381_, v_fanIn_459_, v_fanOut_460_, v_how_461_, v_positions_462_, v_rank_463_);
return v___x_464_;
}
case 26:
{
lean_object* v_size_465_; lean_object* v_how_466_; lean_object* v___x_467_; 
lean_dec(v_h__28_383_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v_size_465_ = lean_ctor_get(v_x_355_, 0);
lean_inc(v_size_465_);
v_how_466_ = lean_ctor_get(v_x_355_, 1);
lean_inc_ref(v_how_466_);
lean_dec_ref_known(v_x_355_, 2);
v___x_467_ = lean_apply_2(v_h__27_382_, v_size_465_, v_how_466_);
return v___x_467_;
}
default: 
{
lean_object* v_fanIn_468_; lean_object* v_fanOut_469_; lean_object* v_share_470_; lean_object* v___x_471_; 
lean_dec(v_h__27_382_);
lean_dec(v_h__26_381_);
lean_dec(v_h__25_380_);
lean_dec(v_h__24_379_);
lean_dec(v_h__23_378_);
lean_dec(v_h__22_377_);
lean_dec(v_h__21_376_);
lean_dec(v_h__20_375_);
lean_dec(v_h__19_374_);
lean_dec(v_h__18_373_);
lean_dec(v_h__17_372_);
lean_dec(v_h__16_371_);
lean_dec(v_h__15_370_);
lean_dec(v_h__14_369_);
lean_dec(v_h__13_368_);
lean_dec(v_h__12_367_);
lean_dec(v_h__11_366_);
lean_dec(v_h__10_365_);
lean_dec(v_h__9_364_);
lean_dec(v_h__8_363_);
lean_dec(v_h__7_362_);
lean_dec(v_h__6_361_);
lean_dec(v_h__5_360_);
lean_dec(v_h__4_359_);
lean_dec(v_h__3_358_);
lean_dec(v_h__2_357_);
lean_dec(v_h__1_356_);
v_fanIn_468_ = lean_ctor_get(v_x_355_, 0);
lean_inc(v_fanIn_468_);
v_fanOut_469_ = lean_ctor_get(v_x_355_, 1);
lean_inc(v_fanOut_469_);
v_share_470_ = lean_ctor_get(v_x_355_, 2);
lean_inc(v_share_470_);
lean_dec_ref_known(v_x_355_, 3);
v___x_471_ = lean_apply_3(v_h__28_383_, v_fanIn_468_, v_fanOut_469_, v_share_470_);
return v___x_471_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_eval_match__3_splitter___boxed(lean_object** _args){
lean_object* v_motive_472_ = _args[0];
lean_object* v_x_473_ = _args[1];
lean_object* v_h__1_474_ = _args[2];
lean_object* v_h__2_475_ = _args[3];
lean_object* v_h__3_476_ = _args[4];
lean_object* v_h__4_477_ = _args[5];
lean_object* v_h__5_478_ = _args[6];
lean_object* v_h__6_479_ = _args[7];
lean_object* v_h__7_480_ = _args[8];
lean_object* v_h__8_481_ = _args[9];
lean_object* v_h__9_482_ = _args[10];
lean_object* v_h__10_483_ = _args[11];
lean_object* v_h__11_484_ = _args[12];
lean_object* v_h__12_485_ = _args[13];
lean_object* v_h__13_486_ = _args[14];
lean_object* v_h__14_487_ = _args[15];
lean_object* v_h__15_488_ = _args[16];
lean_object* v_h__16_489_ = _args[17];
lean_object* v_h__17_490_ = _args[18];
lean_object* v_h__18_491_ = _args[19];
lean_object* v_h__19_492_ = _args[20];
lean_object* v_h__20_493_ = _args[21];
lean_object* v_h__21_494_ = _args[22];
lean_object* v_h__22_495_ = _args[23];
lean_object* v_h__23_496_ = _args[24];
lean_object* v_h__24_497_ = _args[25];
lean_object* v_h__25_498_ = _args[26];
lean_object* v_h__26_499_ = _args[27];
lean_object* v_h__27_500_ = _args[28];
lean_object* v_h__28_501_ = _args[29];
_start:
{
lean_object* v_res_502_; 
v_res_502_ = lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_eval_match__3_splitter(v_motive_472_, v_x_473_, v_h__1_474_, v_h__2_475_, v_h__3_476_, v_h__4_477_, v_h__5_478_, v_h__6_479_, v_h__7_480_, v_h__8_481_, v_h__9_482_, v_h__10_483_, v_h__11_484_, v_h__12_485_, v_h__13_486_, v_h__14_487_, v_h__15_488_, v_h__16_489_, v_h__17_490_, v_h__18_491_, v_h__19_492_, v_h__20_493_, v_h__21_494_, v_h__22_495_, v_h__23_496_, v_h__24_497_, v_h__25_498_, v_h__26_499_, v_h__27_500_, v_h__28_501_);
return v_res_502_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_eval_match__1_splitter___redArg(lean_object* v_count_503_, lean_object* v_h__1_504_, lean_object* v_h__2_505_){
_start:
{
if (lean_obj_tag(v_count_503_) == 1)
{
lean_object* v_val_506_; lean_object* v___x_507_; 
lean_dec(v_h__2_505_);
v_val_506_ = lean_ctor_get(v_count_503_, 0);
lean_inc(v_val_506_);
lean_dec_ref_known(v_count_503_, 1);
v___x_507_ = lean_apply_1(v_h__1_504_, v_val_506_);
return v___x_507_;
}
else
{
lean_object* v___x_508_; 
lean_dec(v_h__1_504_);
v___x_508_ = lean_apply_2(v_h__2_505_, v_count_503_, lean_box(0));
return v___x_508_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_eval_match__1_splitter(lean_object* v_motive_509_, lean_object* v_count_510_, lean_object* v_h__1_511_, lean_object* v_h__2_512_){
_start:
{
if (lean_obj_tag(v_count_510_) == 1)
{
lean_object* v_val_513_; lean_object* v___x_514_; 
lean_dec(v_h__2_512_);
v_val_513_ = lean_ctor_get(v_count_510_, 0);
lean_inc(v_val_513_);
lean_dec_ref_known(v_count_510_, 1);
v___x_514_ = lean_apply_1(v_h__1_511_, v_val_513_);
return v___x_514_;
}
else
{
lean_object* v___x_515_; 
lean_dec(v_h__1_511_);
v___x_515_ = lean_apply_2(v_h__2_512_, v_count_510_, lean_box(0));
return v___x_515_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_evalArgs_match__1_splitter___redArg(lean_object* v_x_516_, lean_object* v_h__1_517_, lean_object* v_h__2_518_){
_start:
{
if (lean_obj_tag(v_x_516_) == 0)
{
lean_object* v___x_519_; lean_object* v___x_520_; 
lean_dec(v_h__2_518_);
v___x_519_ = lean_box(0);
v___x_520_ = lean_apply_1(v_h__1_517_, v___x_519_);
return v___x_520_;
}
else
{
lean_object* v_name_521_; lean_object* v_e_522_; lean_object* v_rest_523_; lean_object* v___x_524_; 
lean_dec(v_h__1_517_);
v_name_521_ = lean_ctor_get(v_x_516_, 0);
lean_inc_ref(v_name_521_);
v_e_522_ = lean_ctor_get(v_x_516_, 1);
lean_inc(v_e_522_);
v_rest_523_ = lean_ctor_get(v_x_516_, 2);
lean_inc(v_rest_523_);
lean_dec_ref_known(v_x_516_, 3);
v___x_524_ = lean_apply_3(v_h__2_518_, v_name_521_, v_e_522_, v_rest_523_);
return v___x_524_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_evalArgs_match__1_splitter(lean_object* v_motive_525_, lean_object* v_x_526_, lean_object* v_h__1_527_, lean_object* v_h__2_528_){
_start:
{
if (lean_obj_tag(v_x_526_) == 0)
{
lean_object* v___x_529_; lean_object* v___x_530_; 
lean_dec(v_h__2_528_);
v___x_529_ = lean_box(0);
v___x_530_ = lean_apply_1(v_h__1_527_, v___x_529_);
return v___x_530_;
}
else
{
lean_object* v_name_531_; lean_object* v_e_532_; lean_object* v_rest_533_; lean_object* v___x_534_; 
lean_dec(v_h__1_527_);
v_name_531_ = lean_ctor_get(v_x_526_, 0);
lean_inc_ref(v_name_531_);
v_e_532_ = lean_ctor_get(v_x_526_, 1);
lean_inc(v_e_532_);
v_rest_533_ = lean_ctor_get(v_x_526_, 2);
lean_inc(v_rest_533_);
lean_dec_ref_known(v_x_526_, 3);
v___x_534_ = lean_apply_3(v_h__2_528_, v_name_531_, v_e_532_, v_rest_533_);
return v___x_534_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_holds_match__1_splitter___redArg(lean_object* v_x_535_, lean_object* v_h__1_536_, lean_object* v_h__2_537_, lean_object* v_h__3_538_, lean_object* v_h__4_539_, lean_object* v_h__5_540_, lean_object* v_h__6_541_, lean_object* v_h__7_542_){
_start:
{
switch(lean_obj_tag(v_x_535_))
{
case 0:
{
lean_object* v_e_543_; lean_object* v___x_544_; 
lean_dec(v_h__7_542_);
lean_dec(v_h__6_541_);
lean_dec(v_h__5_540_);
lean_dec(v_h__4_539_);
lean_dec(v_h__3_538_);
lean_dec(v_h__2_537_);
v_e_543_ = lean_ctor_get(v_x_535_, 0);
lean_inc(v_e_543_);
lean_dec_ref_known(v_x_535_, 1);
v___x_544_ = lean_apply_1(v_h__1_536_, v_e_543_);
return v___x_544_;
}
case 1:
{
uint8_t v_f_545_; lean_object* v___x_546_; lean_object* v___x_547_; 
lean_dec(v_h__7_542_);
lean_dec(v_h__6_541_);
lean_dec(v_h__5_540_);
lean_dec(v_h__4_539_);
lean_dec(v_h__3_538_);
lean_dec(v_h__1_536_);
v_f_545_ = lean_ctor_get_uint8(v_x_535_, 0);
lean_dec_ref_known(v_x_535_, 0);
v___x_546_ = lean_box(v_f_545_);
v___x_547_ = lean_apply_1(v_h__2_537_, v___x_546_);
return v___x_547_;
}
case 2:
{
lean_object* v_s_548_; lean_object* v_values_549_; lean_object* v___x_550_; 
lean_dec(v_h__7_542_);
lean_dec(v_h__6_541_);
lean_dec(v_h__5_540_);
lean_dec(v_h__4_539_);
lean_dec(v_h__2_537_);
lean_dec(v_h__1_536_);
v_s_548_ = lean_ctor_get(v_x_535_, 0);
lean_inc_ref(v_s_548_);
v_values_549_ = lean_ctor_get(v_x_535_, 1);
lean_inc(v_values_549_);
lean_dec_ref_known(v_x_535_, 2);
v___x_550_ = lean_apply_2(v_h__3_538_, v_s_548_, v_values_549_);
return v___x_550_;
}
case 3:
{
lean_object* v_a_551_; lean_object* v_b_552_; lean_object* v___x_553_; 
lean_dec(v_h__7_542_);
lean_dec(v_h__6_541_);
lean_dec(v_h__5_540_);
lean_dec(v_h__3_538_);
lean_dec(v_h__2_537_);
lean_dec(v_h__1_536_);
v_a_551_ = lean_ctor_get(v_x_535_, 0);
lean_inc(v_a_551_);
v_b_552_ = lean_ctor_get(v_x_535_, 1);
lean_inc(v_b_552_);
lean_dec_ref_known(v_x_535_, 2);
v___x_553_ = lean_apply_2(v_h__4_539_, v_a_551_, v_b_552_);
return v___x_553_;
}
case 4:
{
lean_object* v_c_554_; lean_object* v___x_555_; 
lean_dec(v_h__7_542_);
lean_dec(v_h__6_541_);
lean_dec(v_h__4_539_);
lean_dec(v_h__3_538_);
lean_dec(v_h__2_537_);
lean_dec(v_h__1_536_);
v_c_554_ = lean_ctor_get(v_x_535_, 0);
lean_inc_ref(v_c_554_);
lean_dec_ref_known(v_x_535_, 1);
v___x_555_ = lean_apply_1(v_h__5_540_, v_c_554_);
return v___x_555_;
}
case 5:
{
lean_object* v_a_556_; lean_object* v_b_557_; lean_object* v___x_558_; 
lean_dec(v_h__7_542_);
lean_dec(v_h__5_540_);
lean_dec(v_h__4_539_);
lean_dec(v_h__3_538_);
lean_dec(v_h__2_537_);
lean_dec(v_h__1_536_);
v_a_556_ = lean_ctor_get(v_x_535_, 0);
lean_inc_ref(v_a_556_);
v_b_557_ = lean_ctor_get(v_x_535_, 1);
lean_inc_ref(v_b_557_);
lean_dec_ref_known(v_x_535_, 2);
v___x_558_ = lean_apply_2(v_h__6_541_, v_a_556_, v_b_557_);
return v___x_558_;
}
default: 
{
lean_object* v_a_559_; lean_object* v_b_560_; lean_object* v___x_561_; 
lean_dec(v_h__6_541_);
lean_dec(v_h__5_540_);
lean_dec(v_h__4_539_);
lean_dec(v_h__3_538_);
lean_dec(v_h__2_537_);
lean_dec(v_h__1_536_);
v_a_559_ = lean_ctor_get(v_x_535_, 0);
lean_inc_ref(v_a_559_);
v_b_560_ = lean_ctor_get(v_x_535_, 1);
lean_inc_ref(v_b_560_);
lean_dec_ref_known(v_x_535_, 2);
v___x_561_ = lean_apply_2(v_h__7_542_, v_a_559_, v_b_560_);
return v___x_561_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_holds_match__1_splitter(lean_object* v_motive_562_, lean_object* v_x_563_, lean_object* v_h__1_564_, lean_object* v_h__2_565_, lean_object* v_h__3_566_, lean_object* v_h__4_567_, lean_object* v_h__5_568_, lean_object* v_h__6_569_, lean_object* v_h__7_570_){
_start:
{
switch(lean_obj_tag(v_x_563_))
{
case 0:
{
lean_object* v_e_571_; lean_object* v___x_572_; 
lean_dec(v_h__7_570_);
lean_dec(v_h__6_569_);
lean_dec(v_h__5_568_);
lean_dec(v_h__4_567_);
lean_dec(v_h__3_566_);
lean_dec(v_h__2_565_);
v_e_571_ = lean_ctor_get(v_x_563_, 0);
lean_inc(v_e_571_);
lean_dec_ref_known(v_x_563_, 1);
v___x_572_ = lean_apply_1(v_h__1_564_, v_e_571_);
return v___x_572_;
}
case 1:
{
uint8_t v_f_573_; lean_object* v___x_574_; lean_object* v___x_575_; 
lean_dec(v_h__7_570_);
lean_dec(v_h__6_569_);
lean_dec(v_h__5_568_);
lean_dec(v_h__4_567_);
lean_dec(v_h__3_566_);
lean_dec(v_h__1_564_);
v_f_573_ = lean_ctor_get_uint8(v_x_563_, 0);
lean_dec_ref_known(v_x_563_, 0);
v___x_574_ = lean_box(v_f_573_);
v___x_575_ = lean_apply_1(v_h__2_565_, v___x_574_);
return v___x_575_;
}
case 2:
{
lean_object* v_s_576_; lean_object* v_values_577_; lean_object* v___x_578_; 
lean_dec(v_h__7_570_);
lean_dec(v_h__6_569_);
lean_dec(v_h__5_568_);
lean_dec(v_h__4_567_);
lean_dec(v_h__2_565_);
lean_dec(v_h__1_564_);
v_s_576_ = lean_ctor_get(v_x_563_, 0);
lean_inc_ref(v_s_576_);
v_values_577_ = lean_ctor_get(v_x_563_, 1);
lean_inc(v_values_577_);
lean_dec_ref_known(v_x_563_, 2);
v___x_578_ = lean_apply_2(v_h__3_566_, v_s_576_, v_values_577_);
return v___x_578_;
}
case 3:
{
lean_object* v_a_579_; lean_object* v_b_580_; lean_object* v___x_581_; 
lean_dec(v_h__7_570_);
lean_dec(v_h__6_569_);
lean_dec(v_h__5_568_);
lean_dec(v_h__3_566_);
lean_dec(v_h__2_565_);
lean_dec(v_h__1_564_);
v_a_579_ = lean_ctor_get(v_x_563_, 0);
lean_inc(v_a_579_);
v_b_580_ = lean_ctor_get(v_x_563_, 1);
lean_inc(v_b_580_);
lean_dec_ref_known(v_x_563_, 2);
v___x_581_ = lean_apply_2(v_h__4_567_, v_a_579_, v_b_580_);
return v___x_581_;
}
case 4:
{
lean_object* v_c_582_; lean_object* v___x_583_; 
lean_dec(v_h__7_570_);
lean_dec(v_h__6_569_);
lean_dec(v_h__4_567_);
lean_dec(v_h__3_566_);
lean_dec(v_h__2_565_);
lean_dec(v_h__1_564_);
v_c_582_ = lean_ctor_get(v_x_563_, 0);
lean_inc_ref(v_c_582_);
lean_dec_ref_known(v_x_563_, 1);
v___x_583_ = lean_apply_1(v_h__5_568_, v_c_582_);
return v___x_583_;
}
case 5:
{
lean_object* v_a_584_; lean_object* v_b_585_; lean_object* v___x_586_; 
lean_dec(v_h__7_570_);
lean_dec(v_h__5_568_);
lean_dec(v_h__4_567_);
lean_dec(v_h__3_566_);
lean_dec(v_h__2_565_);
lean_dec(v_h__1_564_);
v_a_584_ = lean_ctor_get(v_x_563_, 0);
lean_inc_ref(v_a_584_);
v_b_585_ = lean_ctor_get(v_x_563_, 1);
lean_inc_ref(v_b_585_);
lean_dec_ref_known(v_x_563_, 2);
v___x_586_ = lean_apply_2(v_h__6_569_, v_a_584_, v_b_585_);
return v___x_586_;
}
default: 
{
lean_object* v_a_587_; lean_object* v_b_588_; lean_object* v___x_589_; 
lean_dec(v_h__6_569_);
lean_dec(v_h__5_568_);
lean_dec(v_h__4_567_);
lean_dec(v_h__3_566_);
lean_dec(v_h__2_565_);
lean_dec(v_h__1_564_);
v_a_587_ = lean_ctor_get(v_x_563_, 0);
lean_inc_ref(v_a_587_);
v_b_588_ = lean_ctor_get(v_x_563_, 1);
lean_inc_ref(v_b_588_);
lean_dec_ref_known(v_x_563_, 2);
v___x_589_ = lean_apply_2(v_h__7_570_, v_a_587_, v_b_588_);
return v___x_589_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_evalCase_match__1_splitter___redArg(lean_object* v_x_590_, lean_object* v_h__1_591_, lean_object* v_h__2_592_){
_start:
{
if (lean_obj_tag(v_x_590_) == 0)
{
lean_object* v___x_593_; lean_object* v___x_594_; 
lean_dec(v_h__2_592_);
v___x_593_ = lean_box(0);
v___x_594_ = lean_apply_1(v_h__1_591_, v___x_593_);
return v___x_594_;
}
else
{
lean_object* v_values_595_; lean_object* v_e_596_; lean_object* v_rest_597_; lean_object* v___x_598_; 
lean_dec(v_h__1_591_);
v_values_595_ = lean_ctor_get(v_x_590_, 0);
lean_inc(v_values_595_);
v_e_596_ = lean_ctor_get(v_x_590_, 1);
lean_inc(v_e_596_);
v_rest_597_ = lean_ctor_get(v_x_590_, 2);
lean_inc(v_rest_597_);
lean_dec_ref_known(v_x_590_, 3);
v___x_598_ = lean_apply_3(v_h__2_592_, v_values_595_, v_e_596_, v_rest_597_);
return v___x_598_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_evalCase_match__1_splitter(lean_object* v_motive_599_, lean_object* v_x_600_, lean_object* v_h__1_601_, lean_object* v_h__2_602_){
_start:
{
if (lean_obj_tag(v_x_600_) == 0)
{
lean_object* v___x_603_; lean_object* v___x_604_; 
lean_dec(v_h__2_602_);
v___x_603_ = lean_box(0);
v___x_604_ = lean_apply_1(v_h__1_601_, v___x_603_);
return v___x_604_;
}
else
{
lean_object* v_values_605_; lean_object* v_e_606_; lean_object* v_rest_607_; lean_object* v___x_608_; 
lean_dec(v_h__1_601_);
v_values_605_ = lean_ctor_get(v_x_600_, 0);
lean_inc(v_values_605_);
v_e_606_ = lean_ctor_get(v_x_600_, 1);
lean_inc(v_e_606_);
v_rest_607_ = lean_ctor_get(v_x_600_, 2);
lean_inc(v_rest_607_);
lean_dec_ref_known(v_x_600_, 3);
v___x_608_ = lean_apply_3(v_h__2_602_, v_values_605_, v_e_606_, v_rest_607_);
return v___x_608_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_var_match__3_splitter___redArg(uint8_t v_x_609_, lean_object* v_h__1_610_, lean_object* v_h__2_611_, lean_object* v_h__3_612_, lean_object* v_h__4_613_, lean_object* v_h__5_614_, lean_object* v_h__6_615_, lean_object* v_h__7_616_, lean_object* v_h__8_617_, lean_object* v_h__9_618_, lean_object* v_h__10_619_, lean_object* v_h__11_620_, lean_object* v_h__12_621_, lean_object* v_h__13_622_, lean_object* v_h__14_623_, lean_object* v_h__15_624_, lean_object* v_h__16_625_, lean_object* v_h__17_626_){
_start:
{
switch(v_x_609_)
{
case 0:
{
lean_object* v___x_627_; lean_object* v___x_628_; 
lean_dec(v_h__17_626_);
lean_dec(v_h__16_625_);
lean_dec(v_h__15_624_);
lean_dec(v_h__14_623_);
lean_dec(v_h__13_622_);
lean_dec(v_h__12_621_);
lean_dec(v_h__11_620_);
lean_dec(v_h__10_619_);
lean_dec(v_h__9_618_);
lean_dec(v_h__8_617_);
lean_dec(v_h__7_616_);
lean_dec(v_h__6_615_);
lean_dec(v_h__5_614_);
lean_dec(v_h__4_613_);
lean_dec(v_h__3_612_);
lean_dec(v_h__2_611_);
v___x_627_ = lean_box(0);
v___x_628_ = lean_apply_1(v_h__1_610_, v___x_627_);
return v___x_628_;
}
case 1:
{
lean_object* v___x_629_; lean_object* v___x_630_; 
lean_dec(v_h__17_626_);
lean_dec(v_h__16_625_);
lean_dec(v_h__15_624_);
lean_dec(v_h__14_623_);
lean_dec(v_h__13_622_);
lean_dec(v_h__12_621_);
lean_dec(v_h__11_620_);
lean_dec(v_h__10_619_);
lean_dec(v_h__9_618_);
lean_dec(v_h__8_617_);
lean_dec(v_h__7_616_);
lean_dec(v_h__6_615_);
lean_dec(v_h__5_614_);
lean_dec(v_h__4_613_);
lean_dec(v_h__3_612_);
lean_dec(v_h__1_610_);
v___x_629_ = lean_box(0);
v___x_630_ = lean_apply_1(v_h__2_611_, v___x_629_);
return v___x_630_;
}
case 2:
{
lean_object* v___x_631_; lean_object* v___x_632_; 
lean_dec(v_h__17_626_);
lean_dec(v_h__16_625_);
lean_dec(v_h__15_624_);
lean_dec(v_h__14_623_);
lean_dec(v_h__13_622_);
lean_dec(v_h__12_621_);
lean_dec(v_h__11_620_);
lean_dec(v_h__10_619_);
lean_dec(v_h__9_618_);
lean_dec(v_h__8_617_);
lean_dec(v_h__7_616_);
lean_dec(v_h__6_615_);
lean_dec(v_h__5_614_);
lean_dec(v_h__4_613_);
lean_dec(v_h__2_611_);
lean_dec(v_h__1_610_);
v___x_631_ = lean_box(0);
v___x_632_ = lean_apply_1(v_h__3_612_, v___x_631_);
return v___x_632_;
}
case 3:
{
lean_object* v___x_633_; lean_object* v___x_634_; 
lean_dec(v_h__17_626_);
lean_dec(v_h__16_625_);
lean_dec(v_h__15_624_);
lean_dec(v_h__14_623_);
lean_dec(v_h__13_622_);
lean_dec(v_h__12_621_);
lean_dec(v_h__11_620_);
lean_dec(v_h__10_619_);
lean_dec(v_h__9_618_);
lean_dec(v_h__8_617_);
lean_dec(v_h__7_616_);
lean_dec(v_h__6_615_);
lean_dec(v_h__5_614_);
lean_dec(v_h__3_612_);
lean_dec(v_h__2_611_);
lean_dec(v_h__1_610_);
v___x_633_ = lean_box(0);
v___x_634_ = lean_apply_1(v_h__4_613_, v___x_633_);
return v___x_634_;
}
case 4:
{
lean_object* v___x_635_; lean_object* v___x_636_; 
lean_dec(v_h__17_626_);
lean_dec(v_h__16_625_);
lean_dec(v_h__15_624_);
lean_dec(v_h__14_623_);
lean_dec(v_h__13_622_);
lean_dec(v_h__12_621_);
lean_dec(v_h__11_620_);
lean_dec(v_h__10_619_);
lean_dec(v_h__9_618_);
lean_dec(v_h__8_617_);
lean_dec(v_h__7_616_);
lean_dec(v_h__6_615_);
lean_dec(v_h__4_613_);
lean_dec(v_h__3_612_);
lean_dec(v_h__2_611_);
lean_dec(v_h__1_610_);
v___x_635_ = lean_box(0);
v___x_636_ = lean_apply_1(v_h__5_614_, v___x_635_);
return v___x_636_;
}
case 5:
{
lean_object* v___x_637_; lean_object* v___x_638_; 
lean_dec(v_h__17_626_);
lean_dec(v_h__16_625_);
lean_dec(v_h__15_624_);
lean_dec(v_h__14_623_);
lean_dec(v_h__13_622_);
lean_dec(v_h__12_621_);
lean_dec(v_h__11_620_);
lean_dec(v_h__10_619_);
lean_dec(v_h__9_618_);
lean_dec(v_h__8_617_);
lean_dec(v_h__7_616_);
lean_dec(v_h__5_614_);
lean_dec(v_h__4_613_);
lean_dec(v_h__3_612_);
lean_dec(v_h__2_611_);
lean_dec(v_h__1_610_);
v___x_637_ = lean_box(0);
v___x_638_ = lean_apply_1(v_h__6_615_, v___x_637_);
return v___x_638_;
}
case 6:
{
lean_object* v___x_639_; lean_object* v___x_640_; 
lean_dec(v_h__17_626_);
lean_dec(v_h__16_625_);
lean_dec(v_h__15_624_);
lean_dec(v_h__14_623_);
lean_dec(v_h__13_622_);
lean_dec(v_h__12_621_);
lean_dec(v_h__11_620_);
lean_dec(v_h__10_619_);
lean_dec(v_h__9_618_);
lean_dec(v_h__8_617_);
lean_dec(v_h__6_615_);
lean_dec(v_h__5_614_);
lean_dec(v_h__4_613_);
lean_dec(v_h__3_612_);
lean_dec(v_h__2_611_);
lean_dec(v_h__1_610_);
v___x_639_ = lean_box(0);
v___x_640_ = lean_apply_1(v_h__7_616_, v___x_639_);
return v___x_640_;
}
case 7:
{
lean_object* v___x_641_; lean_object* v___x_642_; 
lean_dec(v_h__17_626_);
lean_dec(v_h__16_625_);
lean_dec(v_h__15_624_);
lean_dec(v_h__14_623_);
lean_dec(v_h__13_622_);
lean_dec(v_h__12_621_);
lean_dec(v_h__11_620_);
lean_dec(v_h__10_619_);
lean_dec(v_h__9_618_);
lean_dec(v_h__7_616_);
lean_dec(v_h__6_615_);
lean_dec(v_h__5_614_);
lean_dec(v_h__4_613_);
lean_dec(v_h__3_612_);
lean_dec(v_h__2_611_);
lean_dec(v_h__1_610_);
v___x_641_ = lean_box(0);
v___x_642_ = lean_apply_1(v_h__8_617_, v___x_641_);
return v___x_642_;
}
case 8:
{
lean_object* v___x_643_; lean_object* v___x_644_; 
lean_dec(v_h__17_626_);
lean_dec(v_h__16_625_);
lean_dec(v_h__15_624_);
lean_dec(v_h__14_623_);
lean_dec(v_h__13_622_);
lean_dec(v_h__12_621_);
lean_dec(v_h__11_620_);
lean_dec(v_h__10_619_);
lean_dec(v_h__8_617_);
lean_dec(v_h__7_616_);
lean_dec(v_h__6_615_);
lean_dec(v_h__5_614_);
lean_dec(v_h__4_613_);
lean_dec(v_h__3_612_);
lean_dec(v_h__2_611_);
lean_dec(v_h__1_610_);
v___x_643_ = lean_box(0);
v___x_644_ = lean_apply_1(v_h__9_618_, v___x_643_);
return v___x_644_;
}
case 9:
{
lean_object* v___x_645_; lean_object* v___x_646_; 
lean_dec(v_h__17_626_);
lean_dec(v_h__16_625_);
lean_dec(v_h__15_624_);
lean_dec(v_h__14_623_);
lean_dec(v_h__13_622_);
lean_dec(v_h__12_621_);
lean_dec(v_h__11_620_);
lean_dec(v_h__9_618_);
lean_dec(v_h__8_617_);
lean_dec(v_h__7_616_);
lean_dec(v_h__6_615_);
lean_dec(v_h__5_614_);
lean_dec(v_h__4_613_);
lean_dec(v_h__3_612_);
lean_dec(v_h__2_611_);
lean_dec(v_h__1_610_);
v___x_645_ = lean_box(0);
v___x_646_ = lean_apply_1(v_h__10_619_, v___x_645_);
return v___x_646_;
}
case 10:
{
lean_object* v___x_647_; lean_object* v___x_648_; 
lean_dec(v_h__17_626_);
lean_dec(v_h__16_625_);
lean_dec(v_h__15_624_);
lean_dec(v_h__14_623_);
lean_dec(v_h__13_622_);
lean_dec(v_h__12_621_);
lean_dec(v_h__10_619_);
lean_dec(v_h__9_618_);
lean_dec(v_h__8_617_);
lean_dec(v_h__7_616_);
lean_dec(v_h__6_615_);
lean_dec(v_h__5_614_);
lean_dec(v_h__4_613_);
lean_dec(v_h__3_612_);
lean_dec(v_h__2_611_);
lean_dec(v_h__1_610_);
v___x_647_ = lean_box(0);
v___x_648_ = lean_apply_1(v_h__11_620_, v___x_647_);
return v___x_648_;
}
case 11:
{
lean_object* v___x_649_; lean_object* v___x_650_; 
lean_dec(v_h__17_626_);
lean_dec(v_h__16_625_);
lean_dec(v_h__15_624_);
lean_dec(v_h__14_623_);
lean_dec(v_h__13_622_);
lean_dec(v_h__11_620_);
lean_dec(v_h__10_619_);
lean_dec(v_h__9_618_);
lean_dec(v_h__8_617_);
lean_dec(v_h__7_616_);
lean_dec(v_h__6_615_);
lean_dec(v_h__5_614_);
lean_dec(v_h__4_613_);
lean_dec(v_h__3_612_);
lean_dec(v_h__2_611_);
lean_dec(v_h__1_610_);
v___x_649_ = lean_box(0);
v___x_650_ = lean_apply_1(v_h__12_621_, v___x_649_);
return v___x_650_;
}
case 12:
{
lean_object* v___x_651_; lean_object* v___x_652_; 
lean_dec(v_h__17_626_);
lean_dec(v_h__16_625_);
lean_dec(v_h__15_624_);
lean_dec(v_h__14_623_);
lean_dec(v_h__12_621_);
lean_dec(v_h__11_620_);
lean_dec(v_h__10_619_);
lean_dec(v_h__9_618_);
lean_dec(v_h__8_617_);
lean_dec(v_h__7_616_);
lean_dec(v_h__6_615_);
lean_dec(v_h__5_614_);
lean_dec(v_h__4_613_);
lean_dec(v_h__3_612_);
lean_dec(v_h__2_611_);
lean_dec(v_h__1_610_);
v___x_651_ = lean_box(0);
v___x_652_ = lean_apply_1(v_h__13_622_, v___x_651_);
return v___x_652_;
}
case 13:
{
lean_object* v___x_653_; lean_object* v___x_654_; 
lean_dec(v_h__17_626_);
lean_dec(v_h__16_625_);
lean_dec(v_h__15_624_);
lean_dec(v_h__13_622_);
lean_dec(v_h__12_621_);
lean_dec(v_h__11_620_);
lean_dec(v_h__10_619_);
lean_dec(v_h__9_618_);
lean_dec(v_h__8_617_);
lean_dec(v_h__7_616_);
lean_dec(v_h__6_615_);
lean_dec(v_h__5_614_);
lean_dec(v_h__4_613_);
lean_dec(v_h__3_612_);
lean_dec(v_h__2_611_);
lean_dec(v_h__1_610_);
v___x_653_ = lean_box(0);
v___x_654_ = lean_apply_1(v_h__14_623_, v___x_653_);
return v___x_654_;
}
case 14:
{
lean_object* v___x_655_; lean_object* v___x_656_; 
lean_dec(v_h__17_626_);
lean_dec(v_h__16_625_);
lean_dec(v_h__14_623_);
lean_dec(v_h__13_622_);
lean_dec(v_h__12_621_);
lean_dec(v_h__11_620_);
lean_dec(v_h__10_619_);
lean_dec(v_h__9_618_);
lean_dec(v_h__8_617_);
lean_dec(v_h__7_616_);
lean_dec(v_h__6_615_);
lean_dec(v_h__5_614_);
lean_dec(v_h__4_613_);
lean_dec(v_h__3_612_);
lean_dec(v_h__2_611_);
lean_dec(v_h__1_610_);
v___x_655_ = lean_box(0);
v___x_656_ = lean_apply_1(v_h__15_624_, v___x_655_);
return v___x_656_;
}
case 15:
{
lean_object* v___x_657_; lean_object* v___x_658_; 
lean_dec(v_h__17_626_);
lean_dec(v_h__15_624_);
lean_dec(v_h__14_623_);
lean_dec(v_h__13_622_);
lean_dec(v_h__12_621_);
lean_dec(v_h__11_620_);
lean_dec(v_h__10_619_);
lean_dec(v_h__9_618_);
lean_dec(v_h__8_617_);
lean_dec(v_h__7_616_);
lean_dec(v_h__6_615_);
lean_dec(v_h__5_614_);
lean_dec(v_h__4_613_);
lean_dec(v_h__3_612_);
lean_dec(v_h__2_611_);
lean_dec(v_h__1_610_);
v___x_657_ = lean_box(0);
v___x_658_ = lean_apply_1(v_h__16_625_, v___x_657_);
return v___x_658_;
}
default: 
{
lean_object* v___x_659_; lean_object* v___x_660_; 
lean_dec(v_h__16_625_);
lean_dec(v_h__15_624_);
lean_dec(v_h__14_623_);
lean_dec(v_h__13_622_);
lean_dec(v_h__12_621_);
lean_dec(v_h__11_620_);
lean_dec(v_h__10_619_);
lean_dec(v_h__9_618_);
lean_dec(v_h__8_617_);
lean_dec(v_h__7_616_);
lean_dec(v_h__6_615_);
lean_dec(v_h__5_614_);
lean_dec(v_h__4_613_);
lean_dec(v_h__3_612_);
lean_dec(v_h__2_611_);
lean_dec(v_h__1_610_);
v___x_659_ = lean_box(0);
v___x_660_ = lean_apply_1(v_h__17_626_, v___x_659_);
return v___x_660_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_var_match__3_splitter___redArg___boxed(lean_object** _args){
lean_object* v_x_661_ = _args[0];
lean_object* v_h__1_662_ = _args[1];
lean_object* v_h__2_663_ = _args[2];
lean_object* v_h__3_664_ = _args[3];
lean_object* v_h__4_665_ = _args[4];
lean_object* v_h__5_666_ = _args[5];
lean_object* v_h__6_667_ = _args[6];
lean_object* v_h__7_668_ = _args[7];
lean_object* v_h__8_669_ = _args[8];
lean_object* v_h__9_670_ = _args[9];
lean_object* v_h__10_671_ = _args[10];
lean_object* v_h__11_672_ = _args[11];
lean_object* v_h__12_673_ = _args[12];
lean_object* v_h__13_674_ = _args[13];
lean_object* v_h__14_675_ = _args[14];
lean_object* v_h__15_676_ = _args[15];
lean_object* v_h__16_677_ = _args[16];
lean_object* v_h__17_678_ = _args[17];
_start:
{
uint8_t v_x_159__boxed_679_; lean_object* v_res_680_; 
v_x_159__boxed_679_ = lean_unbox(v_x_661_);
v_res_680_ = lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_var_match__3_splitter___redArg(v_x_159__boxed_679_, v_h__1_662_, v_h__2_663_, v_h__3_664_, v_h__4_665_, v_h__5_666_, v_h__6_667_, v_h__7_668_, v_h__8_669_, v_h__9_670_, v_h__10_671_, v_h__11_672_, v_h__12_673_, v_h__13_674_, v_h__14_675_, v_h__15_676_, v_h__16_677_, v_h__17_678_);
return v_res_680_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_var_match__3_splitter(lean_object* v_motive_681_, uint8_t v_x_682_, lean_object* v_h__1_683_, lean_object* v_h__2_684_, lean_object* v_h__3_685_, lean_object* v_h__4_686_, lean_object* v_h__5_687_, lean_object* v_h__6_688_, lean_object* v_h__7_689_, lean_object* v_h__8_690_, lean_object* v_h__9_691_, lean_object* v_h__10_692_, lean_object* v_h__11_693_, lean_object* v_h__12_694_, lean_object* v_h__13_695_, lean_object* v_h__14_696_, lean_object* v_h__15_697_, lean_object* v_h__16_698_, lean_object* v_h__17_699_){
_start:
{
switch(v_x_682_)
{
case 0:
{
lean_object* v___x_700_; lean_object* v___x_701_; 
lean_dec(v_h__17_699_);
lean_dec(v_h__16_698_);
lean_dec(v_h__15_697_);
lean_dec(v_h__14_696_);
lean_dec(v_h__13_695_);
lean_dec(v_h__12_694_);
lean_dec(v_h__11_693_);
lean_dec(v_h__10_692_);
lean_dec(v_h__9_691_);
lean_dec(v_h__8_690_);
lean_dec(v_h__7_689_);
lean_dec(v_h__6_688_);
lean_dec(v_h__5_687_);
lean_dec(v_h__4_686_);
lean_dec(v_h__3_685_);
lean_dec(v_h__2_684_);
v___x_700_ = lean_box(0);
v___x_701_ = lean_apply_1(v_h__1_683_, v___x_700_);
return v___x_701_;
}
case 1:
{
lean_object* v___x_702_; lean_object* v___x_703_; 
lean_dec(v_h__17_699_);
lean_dec(v_h__16_698_);
lean_dec(v_h__15_697_);
lean_dec(v_h__14_696_);
lean_dec(v_h__13_695_);
lean_dec(v_h__12_694_);
lean_dec(v_h__11_693_);
lean_dec(v_h__10_692_);
lean_dec(v_h__9_691_);
lean_dec(v_h__8_690_);
lean_dec(v_h__7_689_);
lean_dec(v_h__6_688_);
lean_dec(v_h__5_687_);
lean_dec(v_h__4_686_);
lean_dec(v_h__3_685_);
lean_dec(v_h__1_683_);
v___x_702_ = lean_box(0);
v___x_703_ = lean_apply_1(v_h__2_684_, v___x_702_);
return v___x_703_;
}
case 2:
{
lean_object* v___x_704_; lean_object* v___x_705_; 
lean_dec(v_h__17_699_);
lean_dec(v_h__16_698_);
lean_dec(v_h__15_697_);
lean_dec(v_h__14_696_);
lean_dec(v_h__13_695_);
lean_dec(v_h__12_694_);
lean_dec(v_h__11_693_);
lean_dec(v_h__10_692_);
lean_dec(v_h__9_691_);
lean_dec(v_h__8_690_);
lean_dec(v_h__7_689_);
lean_dec(v_h__6_688_);
lean_dec(v_h__5_687_);
lean_dec(v_h__4_686_);
lean_dec(v_h__2_684_);
lean_dec(v_h__1_683_);
v___x_704_ = lean_box(0);
v___x_705_ = lean_apply_1(v_h__3_685_, v___x_704_);
return v___x_705_;
}
case 3:
{
lean_object* v___x_706_; lean_object* v___x_707_; 
lean_dec(v_h__17_699_);
lean_dec(v_h__16_698_);
lean_dec(v_h__15_697_);
lean_dec(v_h__14_696_);
lean_dec(v_h__13_695_);
lean_dec(v_h__12_694_);
lean_dec(v_h__11_693_);
lean_dec(v_h__10_692_);
lean_dec(v_h__9_691_);
lean_dec(v_h__8_690_);
lean_dec(v_h__7_689_);
lean_dec(v_h__6_688_);
lean_dec(v_h__5_687_);
lean_dec(v_h__3_685_);
lean_dec(v_h__2_684_);
lean_dec(v_h__1_683_);
v___x_706_ = lean_box(0);
v___x_707_ = lean_apply_1(v_h__4_686_, v___x_706_);
return v___x_707_;
}
case 4:
{
lean_object* v___x_708_; lean_object* v___x_709_; 
lean_dec(v_h__17_699_);
lean_dec(v_h__16_698_);
lean_dec(v_h__15_697_);
lean_dec(v_h__14_696_);
lean_dec(v_h__13_695_);
lean_dec(v_h__12_694_);
lean_dec(v_h__11_693_);
lean_dec(v_h__10_692_);
lean_dec(v_h__9_691_);
lean_dec(v_h__8_690_);
lean_dec(v_h__7_689_);
lean_dec(v_h__6_688_);
lean_dec(v_h__4_686_);
lean_dec(v_h__3_685_);
lean_dec(v_h__2_684_);
lean_dec(v_h__1_683_);
v___x_708_ = lean_box(0);
v___x_709_ = lean_apply_1(v_h__5_687_, v___x_708_);
return v___x_709_;
}
case 5:
{
lean_object* v___x_710_; lean_object* v___x_711_; 
lean_dec(v_h__17_699_);
lean_dec(v_h__16_698_);
lean_dec(v_h__15_697_);
lean_dec(v_h__14_696_);
lean_dec(v_h__13_695_);
lean_dec(v_h__12_694_);
lean_dec(v_h__11_693_);
lean_dec(v_h__10_692_);
lean_dec(v_h__9_691_);
lean_dec(v_h__8_690_);
lean_dec(v_h__7_689_);
lean_dec(v_h__5_687_);
lean_dec(v_h__4_686_);
lean_dec(v_h__3_685_);
lean_dec(v_h__2_684_);
lean_dec(v_h__1_683_);
v___x_710_ = lean_box(0);
v___x_711_ = lean_apply_1(v_h__6_688_, v___x_710_);
return v___x_711_;
}
case 6:
{
lean_object* v___x_712_; lean_object* v___x_713_; 
lean_dec(v_h__17_699_);
lean_dec(v_h__16_698_);
lean_dec(v_h__15_697_);
lean_dec(v_h__14_696_);
lean_dec(v_h__13_695_);
lean_dec(v_h__12_694_);
lean_dec(v_h__11_693_);
lean_dec(v_h__10_692_);
lean_dec(v_h__9_691_);
lean_dec(v_h__8_690_);
lean_dec(v_h__6_688_);
lean_dec(v_h__5_687_);
lean_dec(v_h__4_686_);
lean_dec(v_h__3_685_);
lean_dec(v_h__2_684_);
lean_dec(v_h__1_683_);
v___x_712_ = lean_box(0);
v___x_713_ = lean_apply_1(v_h__7_689_, v___x_712_);
return v___x_713_;
}
case 7:
{
lean_object* v___x_714_; lean_object* v___x_715_; 
lean_dec(v_h__17_699_);
lean_dec(v_h__16_698_);
lean_dec(v_h__15_697_);
lean_dec(v_h__14_696_);
lean_dec(v_h__13_695_);
lean_dec(v_h__12_694_);
lean_dec(v_h__11_693_);
lean_dec(v_h__10_692_);
lean_dec(v_h__9_691_);
lean_dec(v_h__7_689_);
lean_dec(v_h__6_688_);
lean_dec(v_h__5_687_);
lean_dec(v_h__4_686_);
lean_dec(v_h__3_685_);
lean_dec(v_h__2_684_);
lean_dec(v_h__1_683_);
v___x_714_ = lean_box(0);
v___x_715_ = lean_apply_1(v_h__8_690_, v___x_714_);
return v___x_715_;
}
case 8:
{
lean_object* v___x_716_; lean_object* v___x_717_; 
lean_dec(v_h__17_699_);
lean_dec(v_h__16_698_);
lean_dec(v_h__15_697_);
lean_dec(v_h__14_696_);
lean_dec(v_h__13_695_);
lean_dec(v_h__12_694_);
lean_dec(v_h__11_693_);
lean_dec(v_h__10_692_);
lean_dec(v_h__8_690_);
lean_dec(v_h__7_689_);
lean_dec(v_h__6_688_);
lean_dec(v_h__5_687_);
lean_dec(v_h__4_686_);
lean_dec(v_h__3_685_);
lean_dec(v_h__2_684_);
lean_dec(v_h__1_683_);
v___x_716_ = lean_box(0);
v___x_717_ = lean_apply_1(v_h__9_691_, v___x_716_);
return v___x_717_;
}
case 9:
{
lean_object* v___x_718_; lean_object* v___x_719_; 
lean_dec(v_h__17_699_);
lean_dec(v_h__16_698_);
lean_dec(v_h__15_697_);
lean_dec(v_h__14_696_);
lean_dec(v_h__13_695_);
lean_dec(v_h__12_694_);
lean_dec(v_h__11_693_);
lean_dec(v_h__9_691_);
lean_dec(v_h__8_690_);
lean_dec(v_h__7_689_);
lean_dec(v_h__6_688_);
lean_dec(v_h__5_687_);
lean_dec(v_h__4_686_);
lean_dec(v_h__3_685_);
lean_dec(v_h__2_684_);
lean_dec(v_h__1_683_);
v___x_718_ = lean_box(0);
v___x_719_ = lean_apply_1(v_h__10_692_, v___x_718_);
return v___x_719_;
}
case 10:
{
lean_object* v___x_720_; lean_object* v___x_721_; 
lean_dec(v_h__17_699_);
lean_dec(v_h__16_698_);
lean_dec(v_h__15_697_);
lean_dec(v_h__14_696_);
lean_dec(v_h__13_695_);
lean_dec(v_h__12_694_);
lean_dec(v_h__10_692_);
lean_dec(v_h__9_691_);
lean_dec(v_h__8_690_);
lean_dec(v_h__7_689_);
lean_dec(v_h__6_688_);
lean_dec(v_h__5_687_);
lean_dec(v_h__4_686_);
lean_dec(v_h__3_685_);
lean_dec(v_h__2_684_);
lean_dec(v_h__1_683_);
v___x_720_ = lean_box(0);
v___x_721_ = lean_apply_1(v_h__11_693_, v___x_720_);
return v___x_721_;
}
case 11:
{
lean_object* v___x_722_; lean_object* v___x_723_; 
lean_dec(v_h__17_699_);
lean_dec(v_h__16_698_);
lean_dec(v_h__15_697_);
lean_dec(v_h__14_696_);
lean_dec(v_h__13_695_);
lean_dec(v_h__11_693_);
lean_dec(v_h__10_692_);
lean_dec(v_h__9_691_);
lean_dec(v_h__8_690_);
lean_dec(v_h__7_689_);
lean_dec(v_h__6_688_);
lean_dec(v_h__5_687_);
lean_dec(v_h__4_686_);
lean_dec(v_h__3_685_);
lean_dec(v_h__2_684_);
lean_dec(v_h__1_683_);
v___x_722_ = lean_box(0);
v___x_723_ = lean_apply_1(v_h__12_694_, v___x_722_);
return v___x_723_;
}
case 12:
{
lean_object* v___x_724_; lean_object* v___x_725_; 
lean_dec(v_h__17_699_);
lean_dec(v_h__16_698_);
lean_dec(v_h__15_697_);
lean_dec(v_h__14_696_);
lean_dec(v_h__12_694_);
lean_dec(v_h__11_693_);
lean_dec(v_h__10_692_);
lean_dec(v_h__9_691_);
lean_dec(v_h__8_690_);
lean_dec(v_h__7_689_);
lean_dec(v_h__6_688_);
lean_dec(v_h__5_687_);
lean_dec(v_h__4_686_);
lean_dec(v_h__3_685_);
lean_dec(v_h__2_684_);
lean_dec(v_h__1_683_);
v___x_724_ = lean_box(0);
v___x_725_ = lean_apply_1(v_h__13_695_, v___x_724_);
return v___x_725_;
}
case 13:
{
lean_object* v___x_726_; lean_object* v___x_727_; 
lean_dec(v_h__17_699_);
lean_dec(v_h__16_698_);
lean_dec(v_h__15_697_);
lean_dec(v_h__13_695_);
lean_dec(v_h__12_694_);
lean_dec(v_h__11_693_);
lean_dec(v_h__10_692_);
lean_dec(v_h__9_691_);
lean_dec(v_h__8_690_);
lean_dec(v_h__7_689_);
lean_dec(v_h__6_688_);
lean_dec(v_h__5_687_);
lean_dec(v_h__4_686_);
lean_dec(v_h__3_685_);
lean_dec(v_h__2_684_);
lean_dec(v_h__1_683_);
v___x_726_ = lean_box(0);
v___x_727_ = lean_apply_1(v_h__14_696_, v___x_726_);
return v___x_727_;
}
case 14:
{
lean_object* v___x_728_; lean_object* v___x_729_; 
lean_dec(v_h__17_699_);
lean_dec(v_h__16_698_);
lean_dec(v_h__14_696_);
lean_dec(v_h__13_695_);
lean_dec(v_h__12_694_);
lean_dec(v_h__11_693_);
lean_dec(v_h__10_692_);
lean_dec(v_h__9_691_);
lean_dec(v_h__8_690_);
lean_dec(v_h__7_689_);
lean_dec(v_h__6_688_);
lean_dec(v_h__5_687_);
lean_dec(v_h__4_686_);
lean_dec(v_h__3_685_);
lean_dec(v_h__2_684_);
lean_dec(v_h__1_683_);
v___x_728_ = lean_box(0);
v___x_729_ = lean_apply_1(v_h__15_697_, v___x_728_);
return v___x_729_;
}
case 15:
{
lean_object* v___x_730_; lean_object* v___x_731_; 
lean_dec(v_h__17_699_);
lean_dec(v_h__15_697_);
lean_dec(v_h__14_696_);
lean_dec(v_h__13_695_);
lean_dec(v_h__12_694_);
lean_dec(v_h__11_693_);
lean_dec(v_h__10_692_);
lean_dec(v_h__9_691_);
lean_dec(v_h__8_690_);
lean_dec(v_h__7_689_);
lean_dec(v_h__6_688_);
lean_dec(v_h__5_687_);
lean_dec(v_h__4_686_);
lean_dec(v_h__3_685_);
lean_dec(v_h__2_684_);
lean_dec(v_h__1_683_);
v___x_730_ = lean_box(0);
v___x_731_ = lean_apply_1(v_h__16_698_, v___x_730_);
return v___x_731_;
}
default: 
{
lean_object* v___x_732_; lean_object* v___x_733_; 
lean_dec(v_h__16_698_);
lean_dec(v_h__15_697_);
lean_dec(v_h__14_696_);
lean_dec(v_h__13_695_);
lean_dec(v_h__12_694_);
lean_dec(v_h__11_693_);
lean_dec(v_h__10_692_);
lean_dec(v_h__9_691_);
lean_dec(v_h__8_690_);
lean_dec(v_h__7_689_);
lean_dec(v_h__6_688_);
lean_dec(v_h__5_687_);
lean_dec(v_h__4_686_);
lean_dec(v_h__3_685_);
lean_dec(v_h__2_684_);
lean_dec(v_h__1_683_);
v___x_732_ = lean_box(0);
v___x_733_ = lean_apply_1(v_h__17_699_, v___x_732_);
return v___x_733_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_var_match__3_splitter___boxed(lean_object** _args){
lean_object* v_motive_734_ = _args[0];
lean_object* v_x_735_ = _args[1];
lean_object* v_h__1_736_ = _args[2];
lean_object* v_h__2_737_ = _args[3];
lean_object* v_h__3_738_ = _args[4];
lean_object* v_h__4_739_ = _args[5];
lean_object* v_h__5_740_ = _args[6];
lean_object* v_h__6_741_ = _args[7];
lean_object* v_h__7_742_ = _args[8];
lean_object* v_h__8_743_ = _args[9];
lean_object* v_h__9_744_ = _args[10];
lean_object* v_h__10_745_ = _args[11];
lean_object* v_h__11_746_ = _args[12];
lean_object* v_h__12_747_ = _args[13];
lean_object* v_h__13_748_ = _args[14];
lean_object* v_h__14_749_ = _args[15];
lean_object* v_h__15_750_ = _args[16];
lean_object* v_h__16_751_ = _args[17];
lean_object* v_h__17_752_ = _args[18];
_start:
{
uint8_t v_x_230__boxed_753_; lean_object* v_res_754_; 
v_x_230__boxed_753_ = lean_unbox(v_x_735_);
v_res_754_ = lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_var_match__3_splitter(v_motive_734_, v_x_230__boxed_753_, v_h__1_736_, v_h__2_737_, v_h__3_738_, v_h__4_739_, v_h__5_740_, v_h__6_741_, v_h__7_742_, v_h__8_743_, v_h__9_744_, v_h__10_745_, v_h__11_746_, v_h__12_747_, v_h__13_748_, v_h__14_749_, v_h__15_750_, v_h__16_751_, v_h__17_752_);
return v_res_754_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_attr_match__1_splitter___redArg(uint8_t v_x_755_, lean_object* v_h__1_756_, lean_object* v_h__2_757_, lean_object* v_h__3_758_, lean_object* v_h__4_759_, lean_object* v_h__5_760_, lean_object* v_h__6_761_, lean_object* v_h__7_762_){
_start:
{
switch(v_x_755_)
{
case 0:
{
lean_object* v___x_763_; lean_object* v___x_764_; 
lean_dec(v_h__7_762_);
lean_dec(v_h__6_761_);
lean_dec(v_h__5_760_);
lean_dec(v_h__4_759_);
lean_dec(v_h__3_758_);
lean_dec(v_h__2_757_);
v___x_763_ = lean_box(0);
v___x_764_ = lean_apply_1(v_h__1_756_, v___x_763_);
return v___x_764_;
}
case 1:
{
lean_object* v___x_765_; lean_object* v___x_766_; 
lean_dec(v_h__7_762_);
lean_dec(v_h__6_761_);
lean_dec(v_h__5_760_);
lean_dec(v_h__4_759_);
lean_dec(v_h__3_758_);
lean_dec(v_h__1_756_);
v___x_765_ = lean_box(0);
v___x_766_ = lean_apply_1(v_h__2_757_, v___x_765_);
return v___x_766_;
}
case 2:
{
lean_object* v___x_767_; lean_object* v___x_768_; 
lean_dec(v_h__7_762_);
lean_dec(v_h__6_761_);
lean_dec(v_h__5_760_);
lean_dec(v_h__4_759_);
lean_dec(v_h__2_757_);
lean_dec(v_h__1_756_);
v___x_767_ = lean_box(0);
v___x_768_ = lean_apply_1(v_h__3_758_, v___x_767_);
return v___x_768_;
}
case 3:
{
lean_object* v___x_769_; lean_object* v___x_770_; 
lean_dec(v_h__7_762_);
lean_dec(v_h__6_761_);
lean_dec(v_h__5_760_);
lean_dec(v_h__3_758_);
lean_dec(v_h__2_757_);
lean_dec(v_h__1_756_);
v___x_769_ = lean_box(0);
v___x_770_ = lean_apply_1(v_h__4_759_, v___x_769_);
return v___x_770_;
}
case 4:
{
lean_object* v___x_771_; lean_object* v___x_772_; 
lean_dec(v_h__7_762_);
lean_dec(v_h__6_761_);
lean_dec(v_h__4_759_);
lean_dec(v_h__3_758_);
lean_dec(v_h__2_757_);
lean_dec(v_h__1_756_);
v___x_771_ = lean_box(0);
v___x_772_ = lean_apply_1(v_h__5_760_, v___x_771_);
return v___x_772_;
}
case 5:
{
lean_object* v___x_773_; lean_object* v___x_774_; 
lean_dec(v_h__7_762_);
lean_dec(v_h__5_760_);
lean_dec(v_h__4_759_);
lean_dec(v_h__3_758_);
lean_dec(v_h__2_757_);
lean_dec(v_h__1_756_);
v___x_773_ = lean_box(0);
v___x_774_ = lean_apply_1(v_h__6_761_, v___x_773_);
return v___x_774_;
}
default: 
{
lean_object* v___x_775_; lean_object* v___x_776_; 
lean_dec(v_h__6_761_);
lean_dec(v_h__5_760_);
lean_dec(v_h__4_759_);
lean_dec(v_h__3_758_);
lean_dec(v_h__2_757_);
lean_dec(v_h__1_756_);
v___x_775_ = lean_box(0);
v___x_776_ = lean_apply_1(v_h__7_762_, v___x_775_);
return v___x_776_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_attr_match__1_splitter___redArg___boxed(lean_object* v_x_777_, lean_object* v_h__1_778_, lean_object* v_h__2_779_, lean_object* v_h__3_780_, lean_object* v_h__4_781_, lean_object* v_h__5_782_, lean_object* v_h__6_783_, lean_object* v_h__7_784_){
_start:
{
uint8_t v_x_69__boxed_785_; lean_object* v_res_786_; 
v_x_69__boxed_785_ = lean_unbox(v_x_777_);
v_res_786_ = lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_attr_match__1_splitter___redArg(v_x_69__boxed_785_, v_h__1_778_, v_h__2_779_, v_h__3_780_, v_h__4_781_, v_h__5_782_, v_h__6_783_, v_h__7_784_);
return v_res_786_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_attr_match__1_splitter(lean_object* v_motive_787_, uint8_t v_x_788_, lean_object* v_h__1_789_, lean_object* v_h__2_790_, lean_object* v_h__3_791_, lean_object* v_h__4_792_, lean_object* v_h__5_793_, lean_object* v_h__6_794_, lean_object* v_h__7_795_){
_start:
{
switch(v_x_788_)
{
case 0:
{
lean_object* v___x_796_; lean_object* v___x_797_; 
lean_dec(v_h__7_795_);
lean_dec(v_h__6_794_);
lean_dec(v_h__5_793_);
lean_dec(v_h__4_792_);
lean_dec(v_h__3_791_);
lean_dec(v_h__2_790_);
v___x_796_ = lean_box(0);
v___x_797_ = lean_apply_1(v_h__1_789_, v___x_796_);
return v___x_797_;
}
case 1:
{
lean_object* v___x_798_; lean_object* v___x_799_; 
lean_dec(v_h__7_795_);
lean_dec(v_h__6_794_);
lean_dec(v_h__5_793_);
lean_dec(v_h__4_792_);
lean_dec(v_h__3_791_);
lean_dec(v_h__1_789_);
v___x_798_ = lean_box(0);
v___x_799_ = lean_apply_1(v_h__2_790_, v___x_798_);
return v___x_799_;
}
case 2:
{
lean_object* v___x_800_; lean_object* v___x_801_; 
lean_dec(v_h__7_795_);
lean_dec(v_h__6_794_);
lean_dec(v_h__5_793_);
lean_dec(v_h__4_792_);
lean_dec(v_h__2_790_);
lean_dec(v_h__1_789_);
v___x_800_ = lean_box(0);
v___x_801_ = lean_apply_1(v_h__3_791_, v___x_800_);
return v___x_801_;
}
case 3:
{
lean_object* v___x_802_; lean_object* v___x_803_; 
lean_dec(v_h__7_795_);
lean_dec(v_h__6_794_);
lean_dec(v_h__5_793_);
lean_dec(v_h__3_791_);
lean_dec(v_h__2_790_);
lean_dec(v_h__1_789_);
v___x_802_ = lean_box(0);
v___x_803_ = lean_apply_1(v_h__4_792_, v___x_802_);
return v___x_803_;
}
case 4:
{
lean_object* v___x_804_; lean_object* v___x_805_; 
lean_dec(v_h__7_795_);
lean_dec(v_h__6_794_);
lean_dec(v_h__4_792_);
lean_dec(v_h__3_791_);
lean_dec(v_h__2_790_);
lean_dec(v_h__1_789_);
v___x_804_ = lean_box(0);
v___x_805_ = lean_apply_1(v_h__5_793_, v___x_804_);
return v___x_805_;
}
case 5:
{
lean_object* v___x_806_; lean_object* v___x_807_; 
lean_dec(v_h__7_795_);
lean_dec(v_h__5_793_);
lean_dec(v_h__4_792_);
lean_dec(v_h__3_791_);
lean_dec(v_h__2_790_);
lean_dec(v_h__1_789_);
v___x_806_ = lean_box(0);
v___x_807_ = lean_apply_1(v_h__6_794_, v___x_806_);
return v___x_807_;
}
default: 
{
lean_object* v___x_808_; lean_object* v___x_809_; 
lean_dec(v_h__6_794_);
lean_dec(v_h__5_793_);
lean_dec(v_h__4_792_);
lean_dec(v_h__3_791_);
lean_dec(v_h__2_790_);
lean_dec(v_h__1_789_);
v___x_808_ = lean_box(0);
v___x_809_ = lean_apply_1(v_h__7_795_, v___x_808_);
return v___x_809_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_attr_match__1_splitter___boxed(lean_object* v_motive_810_, lean_object* v_x_811_, lean_object* v_h__1_812_, lean_object* v_h__2_813_, lean_object* v_h__3_814_, lean_object* v_h__4_815_, lean_object* v_h__5_816_, lean_object* v_h__6_817_, lean_object* v_h__7_818_){
_start:
{
uint8_t v_x_100__boxed_819_; lean_object* v_res_820_; 
v_x_100__boxed_819_ = lean_unbox(v_x_811_);
v_res_820_ = lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_attr_match__1_splitter(v_motive_810_, v_x_100__boxed_819_, v_h__1_812_, v_h__2_813_, v_h__3_814_, v_h__4_815_, v_h__5_816_, v_h__6_817_, v_h__7_818_);
return v_res_820_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_str_match__1_splitter___redArg(lean_object* v_x_821_, lean_object* v_h__1_822_, lean_object* v_h__2_823_, lean_object* v_h__3_824_, lean_object* v_h__4_825_, lean_object* v_h__5_826_, lean_object* v_h__6_827_, lean_object* v_h__7_828_){
_start:
{
if (lean_obj_tag(v_x_821_) == 0)
{
uint8_t v_v_829_; 
lean_dec(v_h__1_822_);
v_v_829_ = lean_ctor_get_uint8(v_x_821_, 0);
lean_dec_ref_known(v_x_821_, 0);
switch(v_v_829_)
{
case 0:
{
lean_object* v___x_830_; lean_object* v___x_831_; 
lean_dec(v_h__7_828_);
lean_dec(v_h__6_827_);
lean_dec(v_h__5_826_);
lean_dec(v_h__4_825_);
lean_dec(v_h__3_824_);
v___x_830_ = lean_box(0);
v___x_831_ = lean_apply_1(v_h__2_823_, v___x_830_);
return v___x_831_;
}
case 1:
{
lean_object* v___x_832_; lean_object* v___x_833_; 
lean_dec(v_h__7_828_);
lean_dec(v_h__6_827_);
lean_dec(v_h__5_826_);
lean_dec(v_h__4_825_);
lean_dec(v_h__2_823_);
v___x_832_ = lean_box(0);
v___x_833_ = lean_apply_1(v_h__3_824_, v___x_832_);
return v___x_833_;
}
case 2:
{
lean_object* v___x_834_; lean_object* v___x_835_; 
lean_dec(v_h__7_828_);
lean_dec(v_h__6_827_);
lean_dec(v_h__5_826_);
lean_dec(v_h__3_824_);
lean_dec(v_h__2_823_);
v___x_834_ = lean_box(0);
v___x_835_ = lean_apply_1(v_h__4_825_, v___x_834_);
return v___x_835_;
}
case 3:
{
lean_object* v___x_836_; lean_object* v___x_837_; 
lean_dec(v_h__7_828_);
lean_dec(v_h__6_827_);
lean_dec(v_h__4_825_);
lean_dec(v_h__3_824_);
lean_dec(v_h__2_823_);
v___x_836_ = lean_box(0);
v___x_837_ = lean_apply_1(v_h__5_826_, v___x_836_);
return v___x_837_;
}
case 4:
{
lean_object* v___x_838_; lean_object* v___x_839_; 
lean_dec(v_h__7_828_);
lean_dec(v_h__5_826_);
lean_dec(v_h__4_825_);
lean_dec(v_h__3_824_);
lean_dec(v_h__2_823_);
v___x_838_ = lean_box(0);
v___x_839_ = lean_apply_1(v_h__6_827_, v___x_838_);
return v___x_839_;
}
default: 
{
lean_object* v___x_840_; lean_object* v___x_841_; 
lean_dec(v_h__6_827_);
lean_dec(v_h__5_826_);
lean_dec(v_h__4_825_);
lean_dec(v_h__3_824_);
lean_dec(v_h__2_823_);
v___x_840_ = lean_box(0);
v___x_841_ = lean_apply_1(v_h__7_828_, v___x_840_);
return v___x_841_;
}
}
}
else
{
lean_object* v_s_842_; lean_object* v___x_843_; 
lean_dec(v_h__7_828_);
lean_dec(v_h__6_827_);
lean_dec(v_h__5_826_);
lean_dec(v_h__4_825_);
lean_dec(v_h__3_824_);
lean_dec(v_h__2_823_);
v_s_842_ = lean_ctor_get(v_x_821_, 0);
lean_inc_ref(v_s_842_);
lean_dec_ref_known(v_x_821_, 1);
v___x_843_ = lean_apply_1(v_h__1_822_, v_s_842_);
return v___x_843_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_str_match__1_splitter(lean_object* v_motive_844_, lean_object* v_x_845_, lean_object* v_h__1_846_, lean_object* v_h__2_847_, lean_object* v_h__3_848_, lean_object* v_h__4_849_, lean_object* v_h__5_850_, lean_object* v_h__6_851_, lean_object* v_h__7_852_){
_start:
{
if (lean_obj_tag(v_x_845_) == 0)
{
uint8_t v_v_853_; 
lean_dec(v_h__1_846_);
v_v_853_ = lean_ctor_get_uint8(v_x_845_, 0);
lean_dec_ref_known(v_x_845_, 0);
switch(v_v_853_)
{
case 0:
{
lean_object* v___x_854_; lean_object* v___x_855_; 
lean_dec(v_h__7_852_);
lean_dec(v_h__6_851_);
lean_dec(v_h__5_850_);
lean_dec(v_h__4_849_);
lean_dec(v_h__3_848_);
v___x_854_ = lean_box(0);
v___x_855_ = lean_apply_1(v_h__2_847_, v___x_854_);
return v___x_855_;
}
case 1:
{
lean_object* v___x_856_; lean_object* v___x_857_; 
lean_dec(v_h__7_852_);
lean_dec(v_h__6_851_);
lean_dec(v_h__5_850_);
lean_dec(v_h__4_849_);
lean_dec(v_h__2_847_);
v___x_856_ = lean_box(0);
v___x_857_ = lean_apply_1(v_h__3_848_, v___x_856_);
return v___x_857_;
}
case 2:
{
lean_object* v___x_858_; lean_object* v___x_859_; 
lean_dec(v_h__7_852_);
lean_dec(v_h__6_851_);
lean_dec(v_h__5_850_);
lean_dec(v_h__3_848_);
lean_dec(v_h__2_847_);
v___x_858_ = lean_box(0);
v___x_859_ = lean_apply_1(v_h__4_849_, v___x_858_);
return v___x_859_;
}
case 3:
{
lean_object* v___x_860_; lean_object* v___x_861_; 
lean_dec(v_h__7_852_);
lean_dec(v_h__6_851_);
lean_dec(v_h__4_849_);
lean_dec(v_h__3_848_);
lean_dec(v_h__2_847_);
v___x_860_ = lean_box(0);
v___x_861_ = lean_apply_1(v_h__5_850_, v___x_860_);
return v___x_861_;
}
case 4:
{
lean_object* v___x_862_; lean_object* v___x_863_; 
lean_dec(v_h__7_852_);
lean_dec(v_h__5_850_);
lean_dec(v_h__4_849_);
lean_dec(v_h__3_848_);
lean_dec(v_h__2_847_);
v___x_862_ = lean_box(0);
v___x_863_ = lean_apply_1(v_h__6_851_, v___x_862_);
return v___x_863_;
}
default: 
{
lean_object* v___x_864_; lean_object* v___x_865_; 
lean_dec(v_h__6_851_);
lean_dec(v_h__5_850_);
lean_dec(v_h__4_849_);
lean_dec(v_h__3_848_);
lean_dec(v_h__2_847_);
v___x_864_ = lean_box(0);
v___x_865_ = lean_apply_1(v_h__7_852_, v___x_864_);
return v___x_865_;
}
}
}
else
{
lean_object* v_s_866_; lean_object* v___x_867_; 
lean_dec(v_h__7_852_);
lean_dec(v_h__6_851_);
lean_dec(v_h__5_850_);
lean_dec(v_h__4_849_);
lean_dec(v_h__3_848_);
lean_dec(v_h__2_847_);
v_s_866_ = lean_ctor_get(v_x_845_, 0);
lean_inc_ref(v_s_866_);
lean_dec_ref_known(v_x_845_, 1);
v___x_867_ = lean_apply_1(v_h__1_846_, v_s_866_);
return v___x_867_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_flag_match__1_splitter___redArg(uint8_t v_x_868_, lean_object* v_h__1_869_, lean_object* v_h__2_870_, lean_object* v_h__3_871_, lean_object* v_h__4_872_, lean_object* v_h__5_873_, lean_object* v_h__6_874_, lean_object* v_h__7_875_, lean_object* v_h__8_876_, lean_object* v_h__9_877_){
_start:
{
switch(v_x_868_)
{
case 0:
{
lean_object* v___x_878_; lean_object* v___x_879_; 
lean_dec(v_h__9_877_);
lean_dec(v_h__8_876_);
lean_dec(v_h__7_875_);
lean_dec(v_h__6_874_);
lean_dec(v_h__5_873_);
lean_dec(v_h__4_872_);
lean_dec(v_h__3_871_);
lean_dec(v_h__2_870_);
v___x_878_ = lean_box(0);
v___x_879_ = lean_apply_1(v_h__1_869_, v___x_878_);
return v___x_879_;
}
case 1:
{
lean_object* v___x_880_; lean_object* v___x_881_; 
lean_dec(v_h__9_877_);
lean_dec(v_h__8_876_);
lean_dec(v_h__7_875_);
lean_dec(v_h__6_874_);
lean_dec(v_h__5_873_);
lean_dec(v_h__4_872_);
lean_dec(v_h__3_871_);
lean_dec(v_h__1_869_);
v___x_880_ = lean_box(0);
v___x_881_ = lean_apply_1(v_h__2_870_, v___x_880_);
return v___x_881_;
}
case 2:
{
lean_object* v___x_882_; lean_object* v___x_883_; 
lean_dec(v_h__9_877_);
lean_dec(v_h__8_876_);
lean_dec(v_h__7_875_);
lean_dec(v_h__6_874_);
lean_dec(v_h__5_873_);
lean_dec(v_h__4_872_);
lean_dec(v_h__2_870_);
lean_dec(v_h__1_869_);
v___x_882_ = lean_box(0);
v___x_883_ = lean_apply_1(v_h__3_871_, v___x_882_);
return v___x_883_;
}
case 3:
{
lean_object* v___x_884_; lean_object* v___x_885_; 
lean_dec(v_h__9_877_);
lean_dec(v_h__8_876_);
lean_dec(v_h__7_875_);
lean_dec(v_h__6_874_);
lean_dec(v_h__5_873_);
lean_dec(v_h__3_871_);
lean_dec(v_h__2_870_);
lean_dec(v_h__1_869_);
v___x_884_ = lean_box(0);
v___x_885_ = lean_apply_1(v_h__4_872_, v___x_884_);
return v___x_885_;
}
case 4:
{
lean_object* v___x_886_; lean_object* v___x_887_; 
lean_dec(v_h__9_877_);
lean_dec(v_h__8_876_);
lean_dec(v_h__7_875_);
lean_dec(v_h__6_874_);
lean_dec(v_h__4_872_);
lean_dec(v_h__3_871_);
lean_dec(v_h__2_870_);
lean_dec(v_h__1_869_);
v___x_886_ = lean_box(0);
v___x_887_ = lean_apply_1(v_h__5_873_, v___x_886_);
return v___x_887_;
}
case 5:
{
lean_object* v___x_888_; lean_object* v___x_889_; 
lean_dec(v_h__9_877_);
lean_dec(v_h__8_876_);
lean_dec(v_h__7_875_);
lean_dec(v_h__5_873_);
lean_dec(v_h__4_872_);
lean_dec(v_h__3_871_);
lean_dec(v_h__2_870_);
lean_dec(v_h__1_869_);
v___x_888_ = lean_box(0);
v___x_889_ = lean_apply_1(v_h__6_874_, v___x_888_);
return v___x_889_;
}
case 6:
{
lean_object* v___x_890_; lean_object* v___x_891_; 
lean_dec(v_h__9_877_);
lean_dec(v_h__8_876_);
lean_dec(v_h__6_874_);
lean_dec(v_h__5_873_);
lean_dec(v_h__4_872_);
lean_dec(v_h__3_871_);
lean_dec(v_h__2_870_);
lean_dec(v_h__1_869_);
v___x_890_ = lean_box(0);
v___x_891_ = lean_apply_1(v_h__7_875_, v___x_890_);
return v___x_891_;
}
case 7:
{
lean_object* v___x_892_; lean_object* v___x_893_; 
lean_dec(v_h__9_877_);
lean_dec(v_h__7_875_);
lean_dec(v_h__6_874_);
lean_dec(v_h__5_873_);
lean_dec(v_h__4_872_);
lean_dec(v_h__3_871_);
lean_dec(v_h__2_870_);
lean_dec(v_h__1_869_);
v___x_892_ = lean_box(0);
v___x_893_ = lean_apply_1(v_h__8_876_, v___x_892_);
return v___x_893_;
}
default: 
{
lean_object* v___x_894_; lean_object* v___x_895_; 
lean_dec(v_h__8_876_);
lean_dec(v_h__7_875_);
lean_dec(v_h__6_874_);
lean_dec(v_h__5_873_);
lean_dec(v_h__4_872_);
lean_dec(v_h__3_871_);
lean_dec(v_h__2_870_);
lean_dec(v_h__1_869_);
v___x_894_ = lean_box(0);
v___x_895_ = lean_apply_1(v_h__9_877_, v___x_894_);
return v___x_895_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_flag_match__1_splitter___redArg___boxed(lean_object* v_x_896_, lean_object* v_h__1_897_, lean_object* v_h__2_898_, lean_object* v_h__3_899_, lean_object* v_h__4_900_, lean_object* v_h__5_901_, lean_object* v_h__6_902_, lean_object* v_h__7_903_, lean_object* v_h__8_904_, lean_object* v_h__9_905_){
_start:
{
uint8_t v_x_87__boxed_906_; lean_object* v_res_907_; 
v_x_87__boxed_906_ = lean_unbox(v_x_896_);
v_res_907_ = lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_flag_match__1_splitter___redArg(v_x_87__boxed_906_, v_h__1_897_, v_h__2_898_, v_h__3_899_, v_h__4_900_, v_h__5_901_, v_h__6_902_, v_h__7_903_, v_h__8_904_, v_h__9_905_);
return v_res_907_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_flag_match__1_splitter(lean_object* v_motive_908_, uint8_t v_x_909_, lean_object* v_h__1_910_, lean_object* v_h__2_911_, lean_object* v_h__3_912_, lean_object* v_h__4_913_, lean_object* v_h__5_914_, lean_object* v_h__6_915_, lean_object* v_h__7_916_, lean_object* v_h__8_917_, lean_object* v_h__9_918_){
_start:
{
switch(v_x_909_)
{
case 0:
{
lean_object* v___x_919_; lean_object* v___x_920_; 
lean_dec(v_h__9_918_);
lean_dec(v_h__8_917_);
lean_dec(v_h__7_916_);
lean_dec(v_h__6_915_);
lean_dec(v_h__5_914_);
lean_dec(v_h__4_913_);
lean_dec(v_h__3_912_);
lean_dec(v_h__2_911_);
v___x_919_ = lean_box(0);
v___x_920_ = lean_apply_1(v_h__1_910_, v___x_919_);
return v___x_920_;
}
case 1:
{
lean_object* v___x_921_; lean_object* v___x_922_; 
lean_dec(v_h__9_918_);
lean_dec(v_h__8_917_);
lean_dec(v_h__7_916_);
lean_dec(v_h__6_915_);
lean_dec(v_h__5_914_);
lean_dec(v_h__4_913_);
lean_dec(v_h__3_912_);
lean_dec(v_h__1_910_);
v___x_921_ = lean_box(0);
v___x_922_ = lean_apply_1(v_h__2_911_, v___x_921_);
return v___x_922_;
}
case 2:
{
lean_object* v___x_923_; lean_object* v___x_924_; 
lean_dec(v_h__9_918_);
lean_dec(v_h__8_917_);
lean_dec(v_h__7_916_);
lean_dec(v_h__6_915_);
lean_dec(v_h__5_914_);
lean_dec(v_h__4_913_);
lean_dec(v_h__2_911_);
lean_dec(v_h__1_910_);
v___x_923_ = lean_box(0);
v___x_924_ = lean_apply_1(v_h__3_912_, v___x_923_);
return v___x_924_;
}
case 3:
{
lean_object* v___x_925_; lean_object* v___x_926_; 
lean_dec(v_h__9_918_);
lean_dec(v_h__8_917_);
lean_dec(v_h__7_916_);
lean_dec(v_h__6_915_);
lean_dec(v_h__5_914_);
lean_dec(v_h__3_912_);
lean_dec(v_h__2_911_);
lean_dec(v_h__1_910_);
v___x_925_ = lean_box(0);
v___x_926_ = lean_apply_1(v_h__4_913_, v___x_925_);
return v___x_926_;
}
case 4:
{
lean_object* v___x_927_; lean_object* v___x_928_; 
lean_dec(v_h__9_918_);
lean_dec(v_h__8_917_);
lean_dec(v_h__7_916_);
lean_dec(v_h__6_915_);
lean_dec(v_h__4_913_);
lean_dec(v_h__3_912_);
lean_dec(v_h__2_911_);
lean_dec(v_h__1_910_);
v___x_927_ = lean_box(0);
v___x_928_ = lean_apply_1(v_h__5_914_, v___x_927_);
return v___x_928_;
}
case 5:
{
lean_object* v___x_929_; lean_object* v___x_930_; 
lean_dec(v_h__9_918_);
lean_dec(v_h__8_917_);
lean_dec(v_h__7_916_);
lean_dec(v_h__5_914_);
lean_dec(v_h__4_913_);
lean_dec(v_h__3_912_);
lean_dec(v_h__2_911_);
lean_dec(v_h__1_910_);
v___x_929_ = lean_box(0);
v___x_930_ = lean_apply_1(v_h__6_915_, v___x_929_);
return v___x_930_;
}
case 6:
{
lean_object* v___x_931_; lean_object* v___x_932_; 
lean_dec(v_h__9_918_);
lean_dec(v_h__8_917_);
lean_dec(v_h__6_915_);
lean_dec(v_h__5_914_);
lean_dec(v_h__4_913_);
lean_dec(v_h__3_912_);
lean_dec(v_h__2_911_);
lean_dec(v_h__1_910_);
v___x_931_ = lean_box(0);
v___x_932_ = lean_apply_1(v_h__7_916_, v___x_931_);
return v___x_932_;
}
case 7:
{
lean_object* v___x_933_; lean_object* v___x_934_; 
lean_dec(v_h__9_918_);
lean_dec(v_h__7_916_);
lean_dec(v_h__6_915_);
lean_dec(v_h__5_914_);
lean_dec(v_h__4_913_);
lean_dec(v_h__3_912_);
lean_dec(v_h__2_911_);
lean_dec(v_h__1_910_);
v___x_933_ = lean_box(0);
v___x_934_ = lean_apply_1(v_h__8_917_, v___x_933_);
return v___x_934_;
}
default: 
{
lean_object* v___x_935_; lean_object* v___x_936_; 
lean_dec(v_h__8_917_);
lean_dec(v_h__7_916_);
lean_dec(v_h__6_915_);
lean_dec(v_h__5_914_);
lean_dec(v_h__4_913_);
lean_dec(v_h__3_912_);
lean_dec(v_h__2_911_);
lean_dec(v_h__1_910_);
v___x_935_ = lean_box(0);
v___x_936_ = lean_apply_1(v_h__9_918_, v___x_935_);
return v___x_936_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_flag_match__1_splitter___boxed(lean_object* v_motive_937_, lean_object* v_x_938_, lean_object* v_h__1_939_, lean_object* v_h__2_940_, lean_object* v_h__3_941_, lean_object* v_h__4_942_, lean_object* v_h__5_943_, lean_object* v_h__6_944_, lean_object* v_h__7_945_, lean_object* v_h__8_946_, lean_object* v_h__9_947_){
_start:
{
uint8_t v_x_126__boxed_948_; lean_object* v_res_949_; 
v_x_126__boxed_948_ = lean_unbox(v_x_938_);
v_res_949_ = lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Env_flag_match__1_splitter(v_motive_937_, v_x_126__boxed_948_, v_h__1_939_, v_h__2_940_, v_h__3_941_, v_h__4_942_, v_h__5_943_, v_h__6_944_, v_h__7_945_, v_h__8_946_, v_h__9_947_);
return v_res_949_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_combinations_match__1_splitter___redArg(lean_object* v_x_950_, lean_object* v_h__1_951_, lean_object* v_h__2_952_, lean_object* v_h__3_953_){
_start:
{
if (lean_obj_tag(v_x_950_) == 0)
{
lean_object* v___x_954_; lean_object* v___x_955_; 
lean_dec(v_h__3_953_);
lean_dec(v_h__2_952_);
v___x_954_ = lean_box(0);
v___x_955_ = lean_apply_1(v_h__1_951_, v___x_954_);
return v___x_955_;
}
else
{
lean_object* v_head_956_; lean_object* v_snd_957_; 
lean_dec(v_h__1_951_);
v_head_956_ = lean_ctor_get(v_x_950_, 0);
lean_inc(v_head_956_);
v_snd_957_ = lean_ctor_get(v_head_956_, 1);
if (lean_obj_tag(v_snd_957_) == 0)
{
lean_object* v_tail_958_; lean_object* v_fst_959_; lean_object* v___x_960_; 
lean_dec(v_h__3_953_);
v_tail_958_ = lean_ctor_get(v_x_950_, 1);
lean_inc(v_tail_958_);
lean_dec_ref_known(v_x_950_, 2);
v_fst_959_ = lean_ctor_get(v_head_956_, 0);
lean_inc(v_fst_959_);
lean_dec(v_head_956_);
v___x_960_ = lean_apply_2(v_h__2_952_, v_fst_959_, v_tail_958_);
return v___x_960_;
}
else
{
lean_object* v_tail_961_; lean_object* v_fst_962_; lean_object* v___x_963_; 
lean_inc(v_snd_957_);
lean_dec(v_h__2_952_);
v_tail_961_ = lean_ctor_get(v_x_950_, 1);
lean_inc(v_tail_961_);
lean_dec_ref_known(v_x_950_, 2);
v_fst_962_ = lean_ctor_get(v_head_956_, 0);
lean_inc(v_fst_962_);
lean_dec(v_head_956_);
v___x_963_ = lean_apply_4(v_h__3_953_, v_fst_962_, v_snd_957_, v_tail_961_, lean_box(0));
return v___x_963_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_combinations_match__1_splitter(lean_object* v_motive_964_, lean_object* v_x_965_, lean_object* v_h__1_966_, lean_object* v_h__2_967_, lean_object* v_h__3_968_){
_start:
{
if (lean_obj_tag(v_x_965_) == 0)
{
lean_object* v___x_969_; lean_object* v___x_970_; 
lean_dec(v_h__3_968_);
lean_dec(v_h__2_967_);
v___x_969_ = lean_box(0);
v___x_970_ = lean_apply_1(v_h__1_966_, v___x_969_);
return v___x_970_;
}
else
{
lean_object* v_head_971_; lean_object* v_snd_972_; 
lean_dec(v_h__1_966_);
v_head_971_ = lean_ctor_get(v_x_965_, 0);
lean_inc(v_head_971_);
v_snd_972_ = lean_ctor_get(v_head_971_, 1);
if (lean_obj_tag(v_snd_972_) == 0)
{
lean_object* v_tail_973_; lean_object* v_fst_974_; lean_object* v___x_975_; 
lean_dec(v_h__3_968_);
v_tail_973_ = lean_ctor_get(v_x_965_, 1);
lean_inc(v_tail_973_);
lean_dec_ref_known(v_x_965_, 2);
v_fst_974_ = lean_ctor_get(v_head_971_, 0);
lean_inc(v_fst_974_);
lean_dec(v_head_971_);
v___x_975_ = lean_apply_2(v_h__2_967_, v_fst_974_, v_tail_973_);
return v___x_975_;
}
else
{
lean_object* v_tail_976_; lean_object* v_fst_977_; lean_object* v___x_978_; 
lean_inc(v_snd_972_);
lean_dec(v_h__2_967_);
v_tail_976_ = lean_ctor_get(v_x_965_, 1);
lean_inc(v_tail_976_);
lean_dec_ref_known(v_x_965_, 2);
v_fst_977_ = lean_ctor_get(v_head_971_, 0);
lean_inc(v_fst_977_);
lean_dec(v_head_971_);
v___x_978_ = lean_apply_4(v_h__3_968_, v_fst_977_, v_snd_972_, v_tail_976_, lean_box(0));
return v___x_978_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_requireAll_match__1_splitter___redArg(lean_object* v_x_979_, lean_object* v_h__1_980_, lean_object* v_h__2_981_){
_start:
{
if (lean_obj_tag(v_x_979_) == 0)
{
lean_object* v___x_982_; lean_object* v___x_983_; 
lean_dec(v_h__2_981_);
v___x_982_ = lean_box(0);
v___x_983_ = lean_apply_1(v_h__1_980_, v___x_982_);
return v___x_983_;
}
else
{
lean_object* v_head_984_; lean_object* v_tail_985_; lean_object* v___x_986_; 
lean_dec(v_h__1_980_);
v_head_984_ = lean_ctor_get(v_x_979_, 0);
lean_inc(v_head_984_);
v_tail_985_ = lean_ctor_get(v_x_979_, 1);
lean_inc(v_tail_985_);
lean_dec_ref_known(v_x_979_, 2);
v___x_986_ = lean_apply_2(v_h__2_981_, v_head_984_, v_tail_985_);
return v___x_986_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_requireAll_match__1_splitter(lean_object* v_motive_987_, lean_object* v_x_988_, lean_object* v_h__1_989_, lean_object* v_h__2_990_){
_start:
{
if (lean_obj_tag(v_x_988_) == 0)
{
lean_object* v___x_991_; lean_object* v___x_992_; 
lean_dec(v_h__2_990_);
v___x_991_ = lean_box(0);
v___x_992_ = lean_apply_1(v_h__1_989_, v___x_991_);
return v___x_992_;
}
else
{
lean_object* v_head_993_; lean_object* v_tail_994_; lean_object* v___x_995_; 
lean_dec(v_h__1_989_);
v_head_993_ = lean_ctor_get(v_x_988_, 0);
lean_inc(v_head_993_);
v_tail_994_ = lean_ctor_get(v_x_988_, 1);
lean_inc(v_tail_994_);
lean_dec_ref_known(v_x_988_, 2);
v___x_995_ = lean_apply_2(v_h__2_990_, v_head_993_, v_tail_994_);
return v___x_995_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__List_lookup_match__1_splitter___redArg(lean_object* v_x_996_, lean_object* v_x_997_, lean_object* v_h__1_998_, lean_object* v_h__2_999_){
_start:
{
if (lean_obj_tag(v_x_997_) == 0)
{
lean_object* v___x_1000_; 
lean_dec(v_h__2_999_);
v___x_1000_ = lean_apply_1(v_h__1_998_, v_x_996_);
return v___x_1000_;
}
else
{
lean_object* v_head_1001_; lean_object* v_tail_1002_; lean_object* v_fst_1003_; lean_object* v_snd_1004_; lean_object* v___x_1005_; 
lean_dec(v_h__1_998_);
v_head_1001_ = lean_ctor_get(v_x_997_, 0);
lean_inc(v_head_1001_);
v_tail_1002_ = lean_ctor_get(v_x_997_, 1);
lean_inc(v_tail_1002_);
lean_dec_ref_known(v_x_997_, 2);
v_fst_1003_ = lean_ctor_get(v_head_1001_, 0);
lean_inc(v_fst_1003_);
v_snd_1004_ = lean_ctor_get(v_head_1001_, 1);
lean_inc(v_snd_1004_);
lean_dec(v_head_1001_);
v___x_1005_ = lean_apply_4(v_h__2_999_, v_x_996_, v_fst_1003_, v_snd_1004_, v_tail_1002_);
return v___x_1005_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__List_lookup_match__1_splitter(lean_object* v_00_u03b1_1006_, lean_object* v_00_u03b2_1007_, lean_object* v_motive_1008_, lean_object* v_x_1009_, lean_object* v_x_1010_, lean_object* v_h__1_1011_, lean_object* v_h__2_1012_){
_start:
{
if (lean_obj_tag(v_x_1010_) == 0)
{
lean_object* v___x_1013_; 
lean_dec(v_h__2_1012_);
v___x_1013_ = lean_apply_1(v_h__1_1011_, v_x_1009_);
return v___x_1013_;
}
else
{
lean_object* v_head_1014_; lean_object* v_tail_1015_; lean_object* v_fst_1016_; lean_object* v_snd_1017_; lean_object* v___x_1018_; 
lean_dec(v_h__1_1011_);
v_head_1014_ = lean_ctor_get(v_x_1010_, 0);
lean_inc(v_head_1014_);
v_tail_1015_ = lean_ctor_get(v_x_1010_, 1);
lean_inc(v_tail_1015_);
lean_dec_ref_known(v_x_1010_, 2);
v_fst_1016_ = lean_ctor_get(v_head_1014_, 0);
lean_inc(v_fst_1016_);
v_snd_1017_ = lean_ctor_get(v_head_1014_, 1);
lean_inc(v_snd_1017_);
lean_dec(v_head_1014_);
v___x_1018_ = lean_apply_4(v_h__2_1012_, v_x_1009_, v_fst_1016_, v_snd_1017_, v_tail_1015_);
return v___x_1018_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__List_filter_match__1_splitter___redArg(uint8_t v_x_1019_, lean_object* v_h__1_1020_, lean_object* v_h__2_1021_){
_start:
{
if (v_x_1019_ == 0)
{
lean_object* v___x_1022_; lean_object* v___x_1023_; 
lean_dec(v_h__1_1020_);
v___x_1022_ = lean_box(0);
v___x_1023_ = lean_apply_1(v_h__2_1021_, v___x_1022_);
return v___x_1023_;
}
else
{
lean_object* v___x_1024_; lean_object* v___x_1025_; 
lean_dec(v_h__2_1021_);
v___x_1024_ = lean_box(0);
v___x_1025_ = lean_apply_1(v_h__1_1020_, v___x_1024_);
return v___x_1025_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__List_filter_match__1_splitter___redArg___boxed(lean_object* v_x_1026_, lean_object* v_h__1_1027_, lean_object* v_h__2_1028_){
_start:
{
uint8_t v_x_24__boxed_1029_; lean_object* v_res_1030_; 
v_x_24__boxed_1029_ = lean_unbox(v_x_1026_);
v_res_1030_ = lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__List_filter_match__1_splitter___redArg(v_x_24__boxed_1029_, v_h__1_1027_, v_h__2_1028_);
return v_res_1030_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__List_filter_match__1_splitter(lean_object* v_motive_1031_, uint8_t v_x_1032_, lean_object* v_h__1_1033_, lean_object* v_h__2_1034_){
_start:
{
if (v_x_1032_ == 0)
{
lean_object* v___x_1035_; lean_object* v___x_1036_; 
lean_dec(v_h__1_1033_);
v___x_1035_ = lean_box(0);
v___x_1036_ = lean_apply_1(v_h__2_1034_, v___x_1035_);
return v___x_1036_;
}
else
{
lean_object* v___x_1037_; lean_object* v___x_1038_; 
lean_dec(v_h__2_1034_);
v___x_1037_ = lean_box(0);
v___x_1038_ = lean_apply_1(v_h__1_1033_, v___x_1037_);
return v___x_1038_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__List_filter_match__1_splitter___boxed(lean_object* v_motive_1039_, lean_object* v_x_1040_, lean_object* v_h__1_1041_, lean_object* v_h__2_1042_){
_start:
{
uint8_t v_x_35__boxed_1043_; lean_object* v_res_1044_; 
v_x_35__boxed_1043_ = lean_unbox(v_x_1040_);
v_res_1044_ = lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__List_filter_match__1_splitter(v_motive_1039_, v_x_35__boxed_1043_, v_h__1_1041_, v_h__2_1042_);
return v_res_1044_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Claim_termValue_match__1_splitter___redArg(lean_object* v_x_1045_, lean_object* v_h__1_1046_, lean_object* v_h__2_1047_){
_start:
{
if (lean_obj_tag(v_x_1045_) == 0)
{
lean_object* v___x_1048_; lean_object* v___x_1049_; 
lean_dec(v_h__1_1046_);
v___x_1048_ = lean_box(0);
v___x_1049_ = lean_apply_1(v_h__2_1047_, v___x_1048_);
return v___x_1049_;
}
else
{
lean_object* v_val_1050_; lean_object* v_fst_1051_; lean_object* v_snd_1052_; lean_object* v___x_1053_; 
lean_dec(v_h__2_1047_);
v_val_1050_ = lean_ctor_get(v_x_1045_, 0);
lean_inc(v_val_1050_);
lean_dec_ref_known(v_x_1045_, 1);
v_fst_1051_ = lean_ctor_get(v_val_1050_, 0);
lean_inc(v_fst_1051_);
v_snd_1052_ = lean_ctor_get(v_val_1050_, 1);
lean_inc(v_snd_1052_);
lean_dec(v_val_1050_);
v___x_1053_ = lean_apply_2(v_h__1_1046_, v_fst_1051_, v_snd_1052_);
return v___x_1053_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Claim_termValue_match__1_splitter(lean_object* v_motive_1054_, lean_object* v_x_1055_, lean_object* v_h__1_1056_, lean_object* v_h__2_1057_){
_start:
{
if (lean_obj_tag(v_x_1055_) == 0)
{
lean_object* v___x_1058_; lean_object* v___x_1059_; 
lean_dec(v_h__1_1056_);
v___x_1058_ = lean_box(0);
v___x_1059_ = lean_apply_1(v_h__2_1057_, v___x_1058_);
return v___x_1059_;
}
else
{
lean_object* v_val_1060_; lean_object* v_fst_1061_; lean_object* v_snd_1062_; lean_object* v___x_1063_; 
lean_dec(v_h__2_1057_);
v_val_1060_ = lean_ctor_get(v_x_1055_, 0);
lean_inc(v_val_1060_);
lean_dec_ref_known(v_x_1055_, 1);
v_fst_1061_ = lean_ctor_get(v_val_1060_, 0);
lean_inc(v_fst_1061_);
v_snd_1062_ = lean_ctor_get(v_val_1060_, 1);
lean_inc(v_snd_1062_);
lean_dec(v_val_1060_);
v___x_1063_ = lean_apply_2(v_h__1_1056_, v_fst_1061_, v_snd_1062_);
return v___x_1063_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Exp_maxList_match__1_splitter___redArg(lean_object* v_x_1064_, lean_object* v_h__1_1065_, lean_object* v_h__2_1066_){
_start:
{
if (lean_obj_tag(v_x_1064_) == 0)
{
lean_object* v___x_1067_; lean_object* v___x_1068_; 
lean_dec(v_h__2_1066_);
v___x_1067_ = lean_box(0);
v___x_1068_ = lean_apply_1(v_h__1_1065_, v___x_1067_);
return v___x_1068_;
}
else
{
lean_object* v_head_1069_; lean_object* v_tail_1070_; lean_object* v___x_1071_; 
lean_dec(v_h__1_1065_);
v_head_1069_ = lean_ctor_get(v_x_1064_, 0);
lean_inc(v_head_1069_);
v_tail_1070_ = lean_ctor_get(v_x_1064_, 1);
lean_inc(v_tail_1070_);
lean_dec_ref_known(v_x_1064_, 2);
v___x_1071_ = lean_apply_2(v_h__2_1066_, v_head_1069_, v_tail_1070_);
return v___x_1071_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_Exp_maxList_match__1_splitter(lean_object* v_motive_1072_, lean_object* v_x_1073_, lean_object* v_h__1_1074_, lean_object* v_h__2_1075_){
_start:
{
if (lean_obj_tag(v_x_1073_) == 0)
{
lean_object* v___x_1076_; lean_object* v___x_1077_; 
lean_dec(v_h__2_1075_);
v___x_1076_ = lean_box(0);
v___x_1077_ = lean_apply_1(v_h__1_1074_, v___x_1076_);
return v___x_1077_;
}
else
{
lean_object* v_head_1078_; lean_object* v_tail_1079_; lean_object* v___x_1080_; 
lean_dec(v_h__1_1074_);
v_head_1078_ = lean_ctor_get(v_x_1073_, 0);
lean_inc(v_head_1078_);
v_tail_1079_ = lean_ctor_get(v_x_1073_, 1);
lean_inc(v_tail_1079_);
lean_dec_ref_known(v_x_1073_, 2);
v___x_1080_ = lean_apply_2(v_h__2_1075_, v_head_1078_, v_tail_1079_);
return v___x_1080_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_need_match__1_splitter___redArg(lean_object* v_x_1081_, lean_object* v_h__1_1082_, lean_object* v_h__2_1083_){
_start:
{
if (lean_obj_tag(v_x_1081_) == 0)
{
lean_object* v___x_1084_; lean_object* v___x_1085_; 
lean_dec(v_h__1_1082_);
v___x_1084_ = lean_box(0);
v___x_1085_ = lean_apply_1(v_h__2_1083_, v___x_1084_);
return v___x_1085_;
}
else
{
lean_object* v_val_1086_; lean_object* v___x_1087_; 
lean_dec(v_h__2_1083_);
v_val_1086_ = lean_ctor_get(v_x_1081_, 0);
lean_inc(v_val_1086_);
lean_dec_ref_known(v_x_1081_, 1);
v___x_1087_ = lean_apply_1(v_h__1_1082_, v_val_1086_);
return v___x_1087_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_need_match__1_splitter(lean_object* v_00_u03b1_1088_, lean_object* v_motive_1089_, lean_object* v_x_1090_, lean_object* v_h__1_1091_, lean_object* v_h__2_1092_){
_start:
{
if (lean_obj_tag(v_x_1090_) == 0)
{
lean_object* v___x_1093_; lean_object* v___x_1094_; 
lean_dec(v_h__1_1091_);
v___x_1093_ = lean_box(0);
v___x_1094_ = lean_apply_1(v_h__2_1092_, v___x_1093_);
return v___x_1094_;
}
else
{
lean_object* v_val_1095_; lean_object* v___x_1096_; 
lean_dec(v_h__2_1092_);
v_val_1095_ = lean_ctor_get(v_x_1090_, 0);
lean_inc(v_val_1095_);
lean_dec_ref_known(v_x_1090_, 1);
v___x_1096_ = lean_apply_1(v_h__1_1091_, v_val_1095_);
return v___x_1096_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_l2Shift_match__1_splitter___redArg(lean_object* v_____do__lift_1097_, lean_object* v_h__1_1098_, lean_object* v_h__2_1099_){
_start:
{
if (lean_obj_tag(v_____do__lift_1097_) == 1)
{
lean_object* v_tail_1100_; 
v_tail_1100_ = lean_ctor_get(v_____do__lift_1097_, 1);
if (lean_obj_tag(v_tail_1100_) == 0)
{
lean_object* v_head_1101_; lean_object* v___x_1102_; 
lean_dec(v_h__2_1099_);
v_head_1101_ = lean_ctor_get(v_____do__lift_1097_, 0);
lean_inc(v_head_1101_);
lean_dec_ref_known(v_____do__lift_1097_, 2);
v___x_1102_ = lean_apply_1(v_h__1_1098_, v_head_1101_);
return v___x_1102_;
}
else
{
lean_object* v___x_1103_; 
lean_dec(v_h__1_1098_);
v___x_1103_ = lean_apply_2(v_h__2_1099_, v_____do__lift_1097_, lean_box(0));
return v___x_1103_;
}
}
else
{
lean_object* v___x_1104_; 
lean_dec(v_h__1_1098_);
v___x_1104_ = lean_apply_2(v_h__2_1099_, v_____do__lift_1097_, lean_box(0));
return v___x_1104_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_l2Shift_match__1_splitter(lean_object* v_motive_1105_, lean_object* v_____do__lift_1106_, lean_object* v_h__1_1107_, lean_object* v_h__2_1108_){
_start:
{
if (lean_obj_tag(v_____do__lift_1106_) == 1)
{
lean_object* v_tail_1109_; 
v_tail_1109_ = lean_ctor_get(v_____do__lift_1106_, 1);
if (lean_obj_tag(v_tail_1109_) == 0)
{
lean_object* v_head_1110_; lean_object* v___x_1111_; 
lean_dec(v_h__2_1108_);
v_head_1110_ = lean_ctor_get(v_____do__lift_1106_, 0);
lean_inc(v_head_1110_);
lean_dec_ref_known(v_____do__lift_1106_, 2);
v___x_1111_ = lean_apply_1(v_h__1_1107_, v_head_1110_);
return v___x_1111_;
}
else
{
lean_object* v___x_1112_; 
lean_dec(v_h__1_1107_);
v___x_1112_ = lean_apply_2(v_h__2_1108_, v_____do__lift_1106_, lean_box(0));
return v___x_1112_;
}
}
else
{
lean_object* v___x_1113_; 
lean_dec(v_h__1_1107_);
v___x_1113_ = lean_apply_2(v_h__2_1108_, v_____do__lift_1106_, lean_box(0));
return v___x_1113_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_normOutput_match__1_splitter___redArg(lean_object* v_p_1114_, lean_object* v_h__1_1115_, lean_object* v_h__2_1116_){
_start:
{
if (lean_obj_tag(v_p_1114_) == 0)
{
lean_object* v___x_1117_; lean_object* v___x_1118_; 
lean_dec(v_h__1_1115_);
v___x_1117_ = lean_box(0);
v___x_1118_ = lean_apply_1(v_h__2_1116_, v___x_1117_);
return v___x_1118_;
}
else
{
lean_object* v_val_1119_; lean_object* v___x_1120_; 
lean_dec(v_h__2_1116_);
v_val_1119_ = lean_ctor_get(v_p_1114_, 0);
lean_inc(v_val_1119_);
lean_dec_ref_known(v_p_1114_, 1);
v___x_1120_ = lean_apply_1(v_h__1_1115_, v_val_1119_);
return v___x_1120_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_GenRules_0__TensorEngine_Rules_normOutput_match__1_splitter(lean_object* v_motive_1121_, lean_object* v_p_1122_, lean_object* v_h__1_1123_, lean_object* v_h__2_1124_){
_start:
{
if (lean_obj_tag(v_p_1122_) == 0)
{
lean_object* v___x_1125_; lean_object* v___x_1126_; 
lean_dec(v_h__1_1123_);
v___x_1125_ = lean_box(0);
v___x_1126_ = lean_apply_1(v_h__2_1124_, v___x_1125_);
return v___x_1126_;
}
else
{
lean_object* v_val_1127_; lean_object* v___x_1128_; 
lean_dec(v_h__2_1124_);
v_val_1127_ = lean_ctor_get(v_p_1122_, 0);
lean_inc(v_val_1127_);
lean_dec_ref_known(v_p_1122_, 1);
v___x_1128_ = lean_apply_1(v_h__1_1123_, v_val_1127_);
return v___x_1128_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Exp(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Gen(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_GenRules(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Exp(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Gen(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Rules_lookupFanIn = _init_lp_TensorEngine_TensorEngine_Rules_lookupFanIn();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_lookupFanIn);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
