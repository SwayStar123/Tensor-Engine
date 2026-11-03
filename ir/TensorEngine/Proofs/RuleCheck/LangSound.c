// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.LangSound
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.BridgeGraph public import TensorEngine.Proofs.RuleCheck.WitnessNet public import TensorEngine.Rules.Examples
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
lean_object* lp_mathlib_Nat_cast___at___00ProbabilityTheory_defaultRatCDF_spec__0(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_width(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_linear(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Rat_neg(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_relu(lean_object*, lean_object*, lean_object*);
uint8_t lp_TensorEngine_List_elem___at___00TensorEngine_Rules_opDepthCoherencePolicy_spec__0(lean_object*, lean_object*);
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act;
lean_object* lean_array_to_list(lean_object*);
lean_object* l_List_head_x3f___redArg(lean_object*);
lean_object* lean_array_push(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cases_select(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cases_select___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Args_names(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Args_names___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_LangSound_0__TensorEngine_Rules_Cases_select_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_LangSound_0__TensorEngine_Rules_Cases_select_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterMapTR_go___at___00TensorEngine_Rules_singles_spec__0(lean_object*, lean_object*);
static const lean_array_object lp_TensorEngine_TensorEngine_Rules_singles___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_singles___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_singles___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_singles(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_LangSound_0__TensorEngine_Rules_Args_names_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_LangSound_0__TensorEngine_Rules_Args_names_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_LangSound_0__TensorEngine_Rules_eval_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_LangSound_0__TensorEngine_Rules_eval_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_actForwardCases;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_actBoundedFns;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_GOp_toFOp(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_GOp_toFOp___boxed(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_exOps___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "W_in"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_exOps___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_exOps___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_exOps___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_exOps___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_exOps___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_exOps___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_exOps___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_exOps___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_exOps___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_exOps___closed__4;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_exOps___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "h"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_exOps___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_exOps___closed__5_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_exOps___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_exOps___closed__6;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_exOps___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_exOps___closed__7;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_exOps___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "W_out"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_exOps___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_exOps___closed__8_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_exOps___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_exOps___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_exOps___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_exOps___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_exOps___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_exOps___closed__11;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_exOps___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_exOps___closed__12;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_exOps___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_exOps___closed__13;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_exOps___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_exOps___closed__14;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_exOps___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_exOps___closed__15;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_exOps;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_LangSound_0__TensorEngine_Rules_exQ_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_LangSound_0__TensorEngine_Rules_exQ_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cases_select(lean_object* v_v_1_, lean_object* v_x_2_){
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
lean_object* v_values_4_; lean_object* v_e_5_; lean_object* v_rest_6_; uint8_t v___x_7_; 
v_values_4_ = lean_ctor_get(v_x_2_, 0);
v_e_5_ = lean_ctor_get(v_x_2_, 1);
v_rest_6_ = lean_ctor_get(v_x_2_, 2);
v___x_7_ = lp_TensorEngine_List_elem___at___00TensorEngine_Rules_opDepthCoherencePolicy_spec__0(v_v_1_, v_values_4_);
if (v___x_7_ == 0)
{
v_x_2_ = v_rest_6_;
goto _start;
}
else
{
lean_object* v___x_9_; 
lean_inc(v_e_5_);
v___x_9_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_9_, 0, v_e_5_);
return v___x_9_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cases_select___boxed(lean_object* v_v_10_, lean_object* v_x_11_){
_start:
{
lean_object* v_res_12_; 
v_res_12_ = lp_TensorEngine_TensorEngine_Rules_Cases_select(v_v_10_, v_x_11_);
lean_dec(v_x_11_);
lean_dec_ref(v_v_10_);
return v_res_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Args_names(lean_object* v_x_13_){
_start:
{
if (lean_obj_tag(v_x_13_) == 0)
{
lean_object* v___x_14_; 
v___x_14_ = lean_box(0);
return v___x_14_;
}
else
{
lean_object* v_name_15_; lean_object* v_rest_16_; lean_object* v___x_17_; lean_object* v___x_18_; 
v_name_15_ = lean_ctor_get(v_x_13_, 0);
v_rest_16_ = lean_ctor_get(v_x_13_, 2);
v___x_17_ = lp_TensorEngine_TensorEngine_Rules_Args_names(v_rest_16_);
lean_inc_ref(v_name_15_);
v___x_18_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_18_, 0, v_name_15_);
lean_ctor_set(v___x_18_, 1, v___x_17_);
return v___x_18_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Args_names___boxed(lean_object* v_x_19_){
_start:
{
lean_object* v_res_20_; 
v_res_20_ = lp_TensorEngine_TensorEngine_Rules_Args_names(v_x_19_);
lean_dec(v_x_19_);
return v_res_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_LangSound_0__TensorEngine_Rules_Cases_select_match__1_splitter___redArg(lean_object* v_x_21_, lean_object* v_h__1_22_, lean_object* v_h__2_23_){
_start:
{
if (lean_obj_tag(v_x_21_) == 0)
{
lean_object* v___x_24_; lean_object* v___x_25_; 
lean_dec(v_h__2_23_);
v___x_24_ = lean_box(0);
v___x_25_ = lean_apply_1(v_h__1_22_, v___x_24_);
return v___x_25_;
}
else
{
lean_object* v_values_26_; lean_object* v_e_27_; lean_object* v_rest_28_; lean_object* v___x_29_; 
lean_dec(v_h__1_22_);
v_values_26_ = lean_ctor_get(v_x_21_, 0);
lean_inc(v_values_26_);
v_e_27_ = lean_ctor_get(v_x_21_, 1);
lean_inc(v_e_27_);
v_rest_28_ = lean_ctor_get(v_x_21_, 2);
lean_inc(v_rest_28_);
lean_dec_ref_known(v_x_21_, 3);
v___x_29_ = lean_apply_3(v_h__2_23_, v_values_26_, v_e_27_, v_rest_28_);
return v___x_29_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_LangSound_0__TensorEngine_Rules_Cases_select_match__1_splitter(lean_object* v_motive_30_, lean_object* v_x_31_, lean_object* v_h__1_32_, lean_object* v_h__2_33_){
_start:
{
if (lean_obj_tag(v_x_31_) == 0)
{
lean_object* v___x_34_; lean_object* v___x_35_; 
lean_dec(v_h__2_33_);
v___x_34_ = lean_box(0);
v___x_35_ = lean_apply_1(v_h__1_32_, v___x_34_);
return v___x_35_;
}
else
{
lean_object* v_values_36_; lean_object* v_e_37_; lean_object* v_rest_38_; lean_object* v___x_39_; 
lean_dec(v_h__1_32_);
v_values_36_ = lean_ctor_get(v_x_31_, 0);
lean_inc(v_values_36_);
v_e_37_ = lean_ctor_get(v_x_31_, 1);
lean_inc(v_e_37_);
v_rest_38_ = lean_ctor_get(v_x_31_, 2);
lean_inc(v_rest_38_);
lean_dec_ref_known(v_x_31_, 3);
v___x_39_ = lean_apply_3(v_h__2_33_, v_values_36_, v_e_37_, v_rest_38_);
return v___x_39_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterMapTR_go___at___00TensorEngine_Rules_singles_spec__0(lean_object* v_a_40_, lean_object* v_a_41_){
_start:
{
if (lean_obj_tag(v_a_40_) == 0)
{
lean_object* v___x_42_; 
v___x_42_ = lean_array_to_list(v_a_41_);
return v___x_42_;
}
else
{
lean_object* v_head_43_; lean_object* v_tail_44_; lean_object* v_fst_45_; lean_object* v_snd_46_; lean_object* v___x_48_; uint8_t v_isShared_49_; uint8_t v_isSharedCheck_58_; 
v_head_43_ = lean_ctor_get(v_a_40_, 0);
lean_inc(v_head_43_);
v_tail_44_ = lean_ctor_get(v_a_40_, 1);
lean_inc(v_tail_44_);
lean_dec_ref_known(v_a_40_, 2);
v_fst_45_ = lean_ctor_get(v_head_43_, 0);
v_snd_46_ = lean_ctor_get(v_head_43_, 1);
v_isSharedCheck_58_ = !lean_is_exclusive(v_head_43_);
if (v_isSharedCheck_58_ == 0)
{
v___x_48_ = v_head_43_;
v_isShared_49_ = v_isSharedCheck_58_;
goto v_resetjp_47_;
}
else
{
lean_inc(v_snd_46_);
lean_inc(v_fst_45_);
lean_dec(v_head_43_);
v___x_48_ = lean_box(0);
v_isShared_49_ = v_isSharedCheck_58_;
goto v_resetjp_47_;
}
v_resetjp_47_:
{
lean_object* v___x_50_; 
v___x_50_ = l_List_head_x3f___redArg(v_snd_46_);
lean_dec(v_snd_46_);
if (lean_obj_tag(v___x_50_) == 0)
{
lean_del_object(v___x_48_);
lean_dec(v_fst_45_);
v_a_40_ = v_tail_44_;
goto _start;
}
else
{
lean_object* v_val_52_; lean_object* v___x_54_; 
v_val_52_ = lean_ctor_get(v___x_50_, 0);
lean_inc(v_val_52_);
lean_dec_ref_known(v___x_50_, 1);
if (v_isShared_49_ == 0)
{
lean_ctor_set(v___x_48_, 1, v_val_52_);
v___x_54_ = v___x_48_;
goto v_reusejp_53_;
}
else
{
lean_object* v_reuseFailAlloc_57_; 
v_reuseFailAlloc_57_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_57_, 0, v_fst_45_);
lean_ctor_set(v_reuseFailAlloc_57_, 1, v_val_52_);
v___x_54_ = v_reuseFailAlloc_57_;
goto v_reusejp_53_;
}
v_reusejp_53_:
{
lean_object* v___x_55_; 
v___x_55_ = lean_array_push(v_a_41_, v___x_54_);
v_a_40_ = v_tail_44_;
v_a_41_ = v___x_55_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_singles(lean_object* v_vals_61_){
_start:
{
lean_object* v___x_62_; lean_object* v___x_63_; 
v___x_62_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_singles___closed__0));
v___x_63_ = lp_TensorEngine_List_filterMapTR_go___at___00TensorEngine_Rules_singles_spec__0(v_vals_61_, v___x_62_);
return v___x_63_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_LangSound_0__TensorEngine_Rules_Args_names_match__1_splitter___redArg(lean_object* v_x_64_, lean_object* v_h__1_65_, lean_object* v_h__2_66_){
_start:
{
if (lean_obj_tag(v_x_64_) == 0)
{
lean_object* v___x_67_; lean_object* v___x_68_; 
lean_dec(v_h__2_66_);
v___x_67_ = lean_box(0);
v___x_68_ = lean_apply_1(v_h__1_65_, v___x_67_);
return v___x_68_;
}
else
{
lean_object* v_name_69_; lean_object* v_e_70_; lean_object* v_rest_71_; lean_object* v___x_72_; 
lean_dec(v_h__1_65_);
v_name_69_ = lean_ctor_get(v_x_64_, 0);
lean_inc_ref(v_name_69_);
v_e_70_ = lean_ctor_get(v_x_64_, 1);
lean_inc(v_e_70_);
v_rest_71_ = lean_ctor_get(v_x_64_, 2);
lean_inc(v_rest_71_);
lean_dec_ref_known(v_x_64_, 3);
v___x_72_ = lean_apply_3(v_h__2_66_, v_name_69_, v_e_70_, v_rest_71_);
return v___x_72_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_LangSound_0__TensorEngine_Rules_Args_names_match__1_splitter(lean_object* v_motive_73_, lean_object* v_x_74_, lean_object* v_h__1_75_, lean_object* v_h__2_76_){
_start:
{
if (lean_obj_tag(v_x_74_) == 0)
{
lean_object* v___x_77_; lean_object* v___x_78_; 
lean_dec(v_h__2_76_);
v___x_77_ = lean_box(0);
v___x_78_ = lean_apply_1(v_h__1_75_, v___x_77_);
return v___x_78_;
}
else
{
lean_object* v_name_79_; lean_object* v_e_80_; lean_object* v_rest_81_; lean_object* v___x_82_; 
lean_dec(v_h__1_75_);
v_name_79_ = lean_ctor_get(v_x_74_, 0);
lean_inc_ref(v_name_79_);
v_e_80_ = lean_ctor_get(v_x_74_, 1);
lean_inc(v_e_80_);
v_rest_81_ = lean_ctor_get(v_x_74_, 2);
lean_inc(v_rest_81_);
lean_dec_ref_known(v_x_74_, 3);
v___x_82_ = lean_apply_3(v_h__2_76_, v_name_79_, v_e_80_, v_rest_81_);
return v___x_82_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_LangSound_0__TensorEngine_Rules_eval_match__1_splitter___redArg(lean_object* v_count_83_, lean_object* v_h__1_84_, lean_object* v_h__2_85_){
_start:
{
if (lean_obj_tag(v_count_83_) == 1)
{
lean_object* v_val_86_; lean_object* v___x_87_; 
lean_dec(v_h__2_85_);
v_val_86_ = lean_ctor_get(v_count_83_, 0);
lean_inc(v_val_86_);
lean_dec_ref_known(v_count_83_, 1);
v___x_87_ = lean_apply_1(v_h__1_84_, v_val_86_);
return v___x_87_;
}
else
{
lean_object* v___x_88_; 
lean_dec(v_h__1_84_);
v___x_88_ = lean_apply_2(v_h__2_85_, v_count_83_, lean_box(0));
return v___x_88_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_LangSound_0__TensorEngine_Rules_eval_match__1_splitter(lean_object* v_motive_89_, lean_object* v_count_90_, lean_object* v_h__1_91_, lean_object* v_h__2_92_){
_start:
{
if (lean_obj_tag(v_count_90_) == 1)
{
lean_object* v_val_93_; lean_object* v___x_94_; 
lean_dec(v_h__2_92_);
v_val_93_ = lean_ctor_get(v_count_90_, 0);
lean_inc(v_val_93_);
lean_dec_ref_known(v_count_90_, 1);
v___x_94_ = lean_apply_1(v_h__1_91_, v_val_93_);
return v___x_94_;
}
else
{
lean_object* v___x_95_; 
lean_dec(v_h__1_91_);
v___x_95_ = lean_apply_2(v_h__2_92_, v_count_90_, lean_box(0));
return v___x_95_;
}
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_actForwardCases(void){
_start:
{
lean_object* v___x_96_; lean_object* v_forward_97_; 
v___x_96_ = lp_TensorEngine_TensorEngine_Rules_Gen_act;
v_forward_97_ = lean_ctor_get(v___x_96_, 0);
if (lean_obj_tag(v_forward_97_) == 24)
{
lean_object* v_next_98_; 
v_next_98_ = lean_ctor_get(v_forward_97_, 1);
if (lean_obj_tag(v_next_98_) == 16)
{
lean_object* v_cases_99_; 
v_cases_99_ = lean_ctor_get(v_next_98_, 1);
lean_inc(v_cases_99_);
return v_cases_99_;
}
else
{
lean_object* v___x_100_; 
v___x_100_ = lean_box(0);
return v___x_100_;
}
}
else
{
lean_object* v___x_101_; 
v___x_101_ = lean_box(0);
return v___x_101_;
}
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_actBoundedFns(void){
_start:
{
lean_object* v___x_102_; lean_object* v_forward_103_; 
v___x_102_ = lp_TensorEngine_TensorEngine_Rules_Gen_act;
v_forward_103_ = lean_ctor_get(v___x_102_, 0);
if (lean_obj_tag(v_forward_103_) == 24)
{
lean_object* v_effect_104_; 
v_effect_104_ = lean_ctor_get(v_forward_103_, 0);
if (lean_obj_tag(v_effect_104_) == 15)
{
lean_object* v_c_105_; 
v_c_105_ = lean_ctor_get(v_effect_104_, 0);
if (lean_obj_tag(v_c_105_) == 2)
{
lean_object* v_values_106_; 
v_values_106_ = lean_ctor_get(v_c_105_, 1);
lean_inc(v_values_106_);
return v_values_106_;
}
else
{
lean_object* v___x_107_; 
v___x_107_ = lean_box(0);
return v___x_107_;
}
}
else
{
lean_object* v___x_108_; 
v___x_108_ = lean_box(0);
return v___x_108_;
}
}
else
{
lean_object* v___x_109_; 
v___x_109_ = lean_box(0);
return v___x_109_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_GOp_toFOp(lean_object* v_g_110_){
_start:
{
lean_object* v_op_111_; lean_object* v_inputs_112_; lean_object* v_p_113_; lean_object* v_ctx_114_; lean_object* v___x_115_; 
v_op_111_ = lean_ctor_get(v_g_110_, 0);
v_inputs_112_ = lean_ctor_get(v_g_110_, 1);
v_p_113_ = lean_ctor_get(v_g_110_, 2);
v_ctx_114_ = lean_ctor_get(v_g_110_, 3);
lean_inc_ref(v_ctx_114_);
lean_inc(v_p_113_);
lean_inc(v_inputs_112_);
lean_inc_ref(v_op_111_);
v___x_115_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v___x_115_, 0, v_op_111_);
lean_ctor_set(v___x_115_, 1, v_inputs_112_);
lean_ctor_set(v___x_115_, 2, v_p_113_);
lean_ctor_set(v___x_115_, 3, v_ctx_114_);
return v___x_115_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_GOp_toFOp___boxed(lean_object* v_g_116_){
_start:
{
lean_object* v_res_117_; 
v_res_117_ = lp_TensorEngine_TensorEngine_Rules_GOp_toFOp(v_g_116_);
lean_dec_ref(v_g_116_);
return v_res_117_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__1(void){
_start:
{
lean_object* v___x_119_; lean_object* v___x_120_; 
v___x_119_ = lean_unsigned_to_nat(1u);
v___x_120_ = lp_mathlib_Nat_cast___at___00ProbabilityTheory_defaultRatCDF_spec__0(v___x_119_);
return v___x_120_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__2(void){
_start:
{
lean_object* v___x_121_; lean_object* v___x_122_; 
v___x_121_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_exOps___closed__1, &lp_TensorEngine_TensorEngine_Rules_exOps___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__1);
v___x_122_ = lp_TensorEngine_TensorEngine_Rules_Mlp2_width(v___x_121_);
return v___x_122_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__3(void){
_start:
{
lean_object* v___x_123_; lean_object* v___x_124_; lean_object* v___x_125_; lean_object* v___x_126_; lean_object* v___x_127_; 
v___x_123_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_exOps___closed__2, &lp_TensorEngine_TensorEngine_Rules_exOps___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__2);
v___x_124_ = lean_box(0);
v___x_125_ = lean_unsigned_to_nat(0u);
v___x_126_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_exOps___closed__0));
v___x_127_ = lp_TensorEngine_TensorEngine_Rules_Mlp2_linear(v___x_126_, v___x_125_, v___x_124_, v___x_123_, v___x_124_, v___x_124_, v___x_124_);
return v___x_127_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__4(void){
_start:
{
lean_object* v___x_128_; lean_object* v___x_129_; 
v___x_128_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_exOps___closed__3, &lp_TensorEngine_TensorEngine_Rules_exOps___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__3);
v___x_129_ = lp_TensorEngine_TensorEngine_Rules_GOp_toFOp(v___x_128_);
return v___x_129_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__6(void){
_start:
{
lean_object* v___x_131_; lean_object* v___x_132_; lean_object* v___x_133_; lean_object* v___x_134_; 
v___x_131_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_exOps___closed__2, &lp_TensorEngine_TensorEngine_Rules_exOps___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__2);
v___x_132_ = lean_unsigned_to_nat(1u);
v___x_133_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_exOps___closed__5));
v___x_134_ = lp_TensorEngine_TensorEngine_Rules_Mlp2_relu(v___x_133_, v___x_132_, v___x_131_);
return v___x_134_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__7(void){
_start:
{
lean_object* v___x_135_; lean_object* v___x_136_; 
v___x_135_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_exOps___closed__6, &lp_TensorEngine_TensorEngine_Rules_exOps___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__6);
v___x_136_ = lp_TensorEngine_TensorEngine_Rules_GOp_toFOp(v___x_135_);
return v___x_136_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__9(void){
_start:
{
lean_object* v___x_138_; lean_object* v___x_139_; 
v___x_138_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_exOps___closed__1, &lp_TensorEngine_TensorEngine_Rules_exOps___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__1);
v___x_139_ = l_Rat_neg(v___x_138_);
return v___x_139_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__10(void){
_start:
{
lean_object* v___x_140_; lean_object* v___x_141_; 
v___x_140_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_exOps___closed__9, &lp_TensorEngine_TensorEngine_Rules_exOps___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__9);
v___x_141_ = lp_TensorEngine_TensorEngine_Rules_Mlp2_width(v___x_140_);
return v___x_141_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__11(void){
_start:
{
lean_object* v___x_142_; lean_object* v___x_143_; lean_object* v___x_144_; lean_object* v___x_145_; lean_object* v___x_146_; lean_object* v___x_147_; 
v___x_142_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_exOps___closed__10, &lp_TensorEngine_TensorEngine_Rules_exOps___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__10);
v___x_143_ = lean_box(0);
v___x_144_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_exOps___closed__2, &lp_TensorEngine_TensorEngine_Rules_exOps___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__2);
v___x_145_ = lean_unsigned_to_nat(2u);
v___x_146_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_exOps___closed__8));
v___x_147_ = lp_TensorEngine_TensorEngine_Rules_Mlp2_linear(v___x_146_, v___x_145_, v___x_144_, v___x_143_, v___x_142_, v___x_142_, v___x_143_);
return v___x_147_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__12(void){
_start:
{
lean_object* v___x_148_; lean_object* v___x_149_; 
v___x_148_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_exOps___closed__11, &lp_TensorEngine_TensorEngine_Rules_exOps___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__11);
v___x_149_ = lp_TensorEngine_TensorEngine_Rules_GOp_toFOp(v___x_148_);
return v___x_149_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__13(void){
_start:
{
lean_object* v___x_150_; lean_object* v___x_151_; lean_object* v___x_152_; 
v___x_150_ = lean_box(0);
v___x_151_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_exOps___closed__12, &lp_TensorEngine_TensorEngine_Rules_exOps___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__12);
v___x_152_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_152_, 0, v___x_151_);
lean_ctor_set(v___x_152_, 1, v___x_150_);
return v___x_152_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__14(void){
_start:
{
lean_object* v___x_153_; lean_object* v___x_154_; lean_object* v___x_155_; 
v___x_153_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_exOps___closed__13, &lp_TensorEngine_TensorEngine_Rules_exOps___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__13);
v___x_154_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_exOps___closed__7, &lp_TensorEngine_TensorEngine_Rules_exOps___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__7);
v___x_155_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_155_, 0, v___x_154_);
lean_ctor_set(v___x_155_, 1, v___x_153_);
return v___x_155_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__15(void){
_start:
{
lean_object* v___x_156_; lean_object* v___x_157_; lean_object* v___x_158_; 
v___x_156_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_exOps___closed__14, &lp_TensorEngine_TensorEngine_Rules_exOps___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__14);
v___x_157_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_exOps___closed__4, &lp_TensorEngine_TensorEngine_Rules_exOps___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__4);
v___x_158_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_158_, 0, v___x_157_);
lean_ctor_set(v___x_158_, 1, v___x_156_);
return v___x_158_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_exOps(void){
_start:
{
lean_object* v___x_159_; 
v___x_159_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_exOps___closed__15, &lp_TensorEngine_TensorEngine_Rules_exOps___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_exOps___closed__15);
return v___x_159_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_LangSound_0__TensorEngine_Rules_exQ_match__1_splitter___redArg(lean_object* v_x_160_, lean_object* v_h__1_161_, lean_object* v_h__2_162_, lean_object* v_h__3_163_, lean_object* v_h__4_164_){
_start:
{
lean_object* v___x_165_; uint8_t v___x_166_; 
v___x_165_ = lean_unsigned_to_nat(0u);
v___x_166_ = lean_nat_dec_eq(v_x_160_, v___x_165_);
if (v___x_166_ == 0)
{
lean_object* v___x_167_; uint8_t v___x_168_; 
lean_dec(v_h__1_161_);
v___x_167_ = lean_unsigned_to_nat(1u);
v___x_168_ = lean_nat_dec_eq(v_x_160_, v___x_167_);
if (v___x_168_ == 0)
{
lean_object* v___x_169_; uint8_t v___x_170_; 
lean_dec(v_h__2_162_);
v___x_169_ = lean_unsigned_to_nat(2u);
v___x_170_ = lean_nat_dec_eq(v_x_160_, v___x_169_);
if (v___x_170_ == 0)
{
lean_object* v___x_171_; 
lean_dec(v_h__3_163_);
v___x_171_ = lean_apply_4(v_h__4_164_, v_x_160_, lean_box(0), lean_box(0), lean_box(0));
return v___x_171_;
}
else
{
lean_object* v___x_172_; lean_object* v___x_173_; 
lean_dec(v_h__4_164_);
lean_dec(v_x_160_);
v___x_172_ = lean_box(0);
v___x_173_ = lean_apply_1(v_h__3_163_, v___x_172_);
return v___x_173_;
}
}
else
{
lean_object* v___x_174_; lean_object* v___x_175_; 
lean_dec(v_h__4_164_);
lean_dec(v_h__3_163_);
lean_dec(v_x_160_);
v___x_174_ = lean_box(0);
v___x_175_ = lean_apply_1(v_h__2_162_, v___x_174_);
return v___x_175_;
}
}
else
{
lean_object* v___x_176_; lean_object* v___x_177_; 
lean_dec(v_h__4_164_);
lean_dec(v_h__3_163_);
lean_dec(v_h__2_162_);
lean_dec(v_x_160_);
v___x_176_ = lean_box(0);
v___x_177_ = lean_apply_1(v_h__1_161_, v___x_176_);
return v___x_177_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_LangSound_0__TensorEngine_Rules_exQ_match__1_splitter(lean_object* v_motive_178_, lean_object* v_x_179_, lean_object* v_h__1_180_, lean_object* v_h__2_181_, lean_object* v_h__3_182_, lean_object* v_h__4_183_){
_start:
{
lean_object* v___x_184_; uint8_t v___x_185_; 
v___x_184_ = lean_unsigned_to_nat(0u);
v___x_185_ = lean_nat_dec_eq(v_x_179_, v___x_184_);
if (v___x_185_ == 0)
{
lean_object* v___x_186_; uint8_t v___x_187_; 
lean_dec(v_h__1_180_);
v___x_186_ = lean_unsigned_to_nat(1u);
v___x_187_ = lean_nat_dec_eq(v_x_179_, v___x_186_);
if (v___x_187_ == 0)
{
lean_object* v___x_188_; uint8_t v___x_189_; 
lean_dec(v_h__2_181_);
v___x_188_ = lean_unsigned_to_nat(2u);
v___x_189_ = lean_nat_dec_eq(v_x_179_, v___x_188_);
if (v___x_189_ == 0)
{
lean_object* v___x_190_; 
lean_dec(v_h__3_182_);
v___x_190_ = lean_apply_4(v_h__4_183_, v_x_179_, lean_box(0), lean_box(0), lean_box(0));
return v___x_190_;
}
else
{
lean_object* v___x_191_; lean_object* v___x_192_; 
lean_dec(v_h__4_183_);
lean_dec(v_x_179_);
v___x_191_ = lean_box(0);
v___x_192_ = lean_apply_1(v_h__3_182_, v___x_191_);
return v___x_192_;
}
}
else
{
lean_object* v___x_193_; lean_object* v___x_194_; 
lean_dec(v_h__4_183_);
lean_dec(v_h__3_182_);
lean_dec(v_x_179_);
v___x_193_ = lean_box(0);
v___x_194_ = lean_apply_1(v_h__2_181_, v___x_193_);
return v___x_194_;
}
}
else
{
lean_object* v___x_195_; lean_object* v___x_196_; 
lean_dec(v_h__4_183_);
lean_dec(v_h__3_182_);
lean_dec(v_h__2_181_);
lean_dec(v_x_179_);
v___x_195_ = lean_box(0);
v___x_196_ = lean_apply_1(v_h__1_180_, v___x_195_);
return v___x_196_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_BridgeGraph(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_WitnessNet(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Examples(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LangSound(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_BridgeGraph(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_WitnessNet(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Examples(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Rules_actForwardCases = _init_lp_TensorEngine_TensorEngine_Rules_actForwardCases();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_actForwardCases);
lp_TensorEngine_TensorEngine_Rules_actBoundedFns = _init_lp_TensorEngine_TensorEngine_Rules_actBoundedFns();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_actBoundedFns);
lp_TensorEngine_TensorEngine_Rules_exOps = _init_lp_TensorEngine_TensorEngine_Rules_exOps();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_exOps);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
