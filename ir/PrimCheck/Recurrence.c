// Lean compiler output
// Module: PrimCheck.Recurrence
// Imports: public import Init public meta import Init public import PrimCheck.Parse public import TensorEngine.Ops.Recurrence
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
double lean_float_of_nat(lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* l___private_Init_Data_List_Impl_0__List_takeTR_go___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
double lean_float_mul(double, double);
double lean_float_add(double, double);
double lean_float_sub(double, double);
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
lean_object* lean_string_append(lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_nat(lean_object*);
lean_object* lp_TensorEngine_PrimCheck_matrix(lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_flatten(lean_object*, lean_object*, lean_object*);
lean_object* l_Nat_reprFast(lean_object*);
lean_object* lp_TensorEngine_PrimCheck_vector(lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_mainWith(lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___at___00run_spec__0___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___at___00run_spec__0___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg___lam__1(lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg___lam__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg___lam__2(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg___lam__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__2_spec__3(lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__2_spec__3___boxed(lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__2___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__2___closed__0;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__2(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__2___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg(lean_object*, uint8_t, lean_object*, lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__1___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, uint8_t, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__1___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, uint8_t, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___at___00run_spec__0___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, uint8_t, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___at___00run_spec__0___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___at___00run_spec__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___at___00run_spec__0___lam__0___boxed, .m_arity = 3, .m_num_fixed = 1, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))} };
static const lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___at___00run_spec__0___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___at___00run_spec__0___closed__0_value;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___at___00run_spec__0(lean_object*, lean_object*, lean_object*, uint8_t, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___at___00run_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__0(lean_object*, lean_object*, lean_object*, uint8_t, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__1___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__2___boxed(lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_run___lam__3___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_run___lam__3___closed__0;
LEAN_EXPORT double lp_TensorEngine_run___lam__3(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__3___boxed(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_run___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "deltaRule"};
static const lean_object* lp_TensorEngine_run___closed__0 = (const lean_object*)&lp_TensorEngine_run___closed__0_value;
static const lean_string_object lp_TensorEngine_run___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "unknown op '"};
static const lean_object* lp_TensorEngine_run___closed__1 = (const lean_object*)&lp_TensorEngine_run___closed__1_value;
static const lean_string_object lp_TensorEngine_run___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "'"};
static const lean_object* lp_TensorEngine_run___closed__2 = (const lean_object*)&lp_TensorEngine_run___closed__2_value;
static const lean_string_object lp_TensorEngine_run___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 31, .m_capacity = 31, .m_length = 30, .m_data = "deltaRule: invalid erase flag "};
static const lean_object* lp_TensorEngine_run___closed__3 = (const lean_object*)&lp_TensorEngine_run___closed__3_value;
static const lean_closure_object lp_TensorEngine_run___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_run___lam__1___boxed, .m_arity = 2, .m_num_fixed = 1, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1))} };
static const lean_object* lp_TensorEngine_run___closed__4 = (const lean_object*)&lp_TensorEngine_run___closed__4_value;
static const lean_string_object lp_TensorEngine_run___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 31, .m_capacity = 31, .m_length = 30, .m_data = "deltaRule: invalid decay mode "};
static const lean_object* lp_TensorEngine_run___closed__5 = (const lean_object*)&lp_TensorEngine_run___closed__5_value;
static const lean_closure_object lp_TensorEngine_run___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_run___lam__3___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_run___closed__6 = (const lean_object*)&lp_TensorEngine_run___closed__6_value;
LEAN_EXPORT lean_object* lp_TensorEngine_run(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0(lean_object*, lean_object*, uint8_t, lean_object*, lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_main___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_run___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_main___closed__0 = (const lean_object*)&lp_TensorEngine_main___closed__0_value;
LEAN_EXPORT lean_object* _lean_main();
LEAN_EXPORT lean_object* lp_TensorEngine_main___boxed(lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___at___00run_spec__0___lam__0(lean_object* v___x_1_, lean_object* v_x_2_, lean_object* v_x_3_){
_start:
{
double v___x_4_; 
v___x_4_ = lean_float_of_nat(v___x_1_);
return v___x_4_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___at___00run_spec__0___lam__0___boxed(lean_object* v___x_5_, lean_object* v_x_6_, lean_object* v_x_7_){
_start:
{
double v_res_8_; lean_object* v_r_9_; 
v_res_8_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___at___00run_spec__0___lam__0(v___x_5_, v_x_6_, v_x_7_);
lean_dec(v_x_7_);
lean_dec(v_x_6_);
v_r_9_ = lean_box_float(v_res_8_);
return v_r_9_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg___lam__0(lean_object* v_decay_10_, lean_object* v_state_11_, lean_object* v_i_12_, lean_object* v_j_13_){
_start:
{
lean_object* v___x_14_; lean_object* v___x_15_; double v___x_16_; double v___x_17_; double v___x_18_; 
lean_inc(v_i_12_);
v___x_14_ = lean_apply_1(v_decay_10_, v_i_12_);
v___x_15_ = lean_apply_2(v_state_11_, v_i_12_, v_j_13_);
v___x_16_ = lean_unbox_float(v___x_14_);
lean_dec_ref(v___x_14_);
v___x_17_ = lean_unbox_float(v___x_15_);
lean_dec_ref(v___x_15_);
v___x_18_ = lean_float_mul(v___x_16_, v___x_17_);
return v___x_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg___lam__0___boxed(lean_object* v_decay_19_, lean_object* v_state_20_, lean_object* v_i_21_, lean_object* v_j_22_){
_start:
{
double v_res_23_; lean_object* v_r_24_; 
v_res_23_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg___lam__0(v_decay_19_, v_state_20_, v_i_21_, v_j_22_);
v_r_24_ = lean_box_float(v_res_23_);
return v_r_24_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg___lam__1(lean_object* v_k_25_, double v_beta_26_, lean_object* v_i_27_){
_start:
{
lean_object* v___x_28_; double v___x_29_; double v___x_30_; 
v___x_28_ = lean_apply_1(v_k_25_, v_i_27_);
v___x_29_ = lean_unbox_float(v___x_28_);
lean_dec_ref(v___x_28_);
v___x_30_ = lean_float_mul(v_beta_26_, v___x_29_);
return v___x_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg___lam__1___boxed(lean_object* v_k_31_, lean_object* v_beta_32_, lean_object* v_i_33_){
_start:
{
double v_beta_boxed_34_; double v_res_35_; lean_object* v_r_36_; 
v_beta_boxed_34_ = lean_unbox_float(v_beta_32_);
lean_dec_ref(v_beta_32_);
v_res_35_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg___lam__1(v_k_31_, v_beta_boxed_34_, v_i_33_);
v_r_36_ = lean_box_float(v_res_35_);
return v_r_36_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg___lam__2(lean_object* v_k_37_, lean_object* v_decayed_38_, lean_object* v_j_39_, lean_object* v_c_40_){
_start:
{
lean_object* v___x_41_; lean_object* v___x_42_; double v___x_43_; double v___x_44_; double v___x_45_; 
lean_inc(v_c_40_);
v___x_41_ = lean_apply_1(v_k_37_, v_c_40_);
v___x_42_ = lean_apply_2(v_decayed_38_, v_c_40_, v_j_39_);
v___x_43_ = lean_unbox_float(v___x_41_);
lean_dec_ref(v___x_41_);
v___x_44_ = lean_unbox_float(v___x_42_);
lean_dec_ref(v___x_42_);
v___x_45_ = lean_float_mul(v___x_43_, v___x_44_);
return v___x_45_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg___lam__2___boxed(lean_object* v_k_46_, lean_object* v_decayed_47_, lean_object* v_j_48_, lean_object* v_c_49_){
_start:
{
double v_res_50_; lean_object* v_r_51_; 
v_res_50_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg___lam__2(v_k_46_, v_decayed_47_, v_j_48_, v_c_49_);
v_r_51_ = lean_box_float(v_res_50_);
return v_r_51_;
}
}
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__2_spec__3(lean_object* v_f_52_, double v_x_53_, lean_object* v_x_54_){
_start:
{
if (lean_obj_tag(v_x_54_) == 0)
{
lean_dec_ref(v_f_52_);
return v_x_53_;
}
else
{
lean_object* v_head_55_; lean_object* v_tail_56_; lean_object* v___x_57_; double v___x_58_; double v___x_59_; 
v_head_55_ = lean_ctor_get(v_x_54_, 0);
lean_inc(v_head_55_);
v_tail_56_ = lean_ctor_get(v_x_54_, 1);
lean_inc(v_tail_56_);
lean_dec_ref_known(v_x_54_, 2);
lean_inc_ref(v_f_52_);
v___x_57_ = lean_apply_1(v_f_52_, v_head_55_);
v___x_58_ = lean_unbox_float(v___x_57_);
lean_dec_ref(v___x_57_);
v___x_59_ = lean_float_add(v_x_53_, v___x_58_);
v_x_53_ = v___x_59_;
v_x_54_ = v_tail_56_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__2_spec__3___boxed(lean_object* v_f_61_, lean_object* v_x_62_, lean_object* v_x_63_){
_start:
{
double v_x_5630__boxed_64_; double v_res_65_; lean_object* v_r_66_; 
v_x_5630__boxed_64_ = lean_unbox_float(v_x_62_);
lean_dec_ref(v_x_62_);
v_res_65_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__2_spec__3(v_f_61_, v_x_5630__boxed_64_, v_x_63_);
v_r_66_ = lean_box_float(v_res_65_);
return v_r_66_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__2___closed__0(void){
_start:
{
lean_object* v___x_67_; double v___x_68_; 
v___x_67_ = lean_unsigned_to_nat(0u);
v___x_68_ = lean_float_of_nat(v___x_67_);
return v___x_68_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__2(lean_object* v_n_69_, lean_object* v_f_70_){
_start:
{
double v___x_71_; lean_object* v___x_72_; double v___x_73_; 
v___x_71_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__2___closed__0, &lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__2___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__2___closed__0);
v___x_72_ = l_List_finRange(v_n_69_);
v___x_73_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__2_spec__3(v_f_70_, v___x_71_, v___x_72_);
return v___x_73_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__2___boxed(lean_object* v_n_74_, lean_object* v_f_75_){
_start:
{
double v_res_76_; lean_object* v_r_77_; 
v_res_76_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__2(v_n_74_, v_f_75_);
v_r_77_ = lean_box_float(v_res_76_);
return v_r_77_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg(lean_object* v_dk_78_, uint8_t v_erase_79_, lean_object* v_k_80_, lean_object* v_v_81_, lean_object* v_decay_82_, double v_beta_83_, lean_object* v_state_84_, lean_object* v_i_85_, lean_object* v_j_86_){
_start:
{
lean_object* v_decayed_87_; double v___y_89_; 
lean_inc_ref(v_state_84_);
lean_inc_ref(v_decay_82_);
v_decayed_87_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg___lam__0___boxed), 4, 2);
lean_closure_set(v_decayed_87_, 0, v_decay_82_);
lean_closure_set(v_decayed_87_, 1, v_state_84_);
if (v_erase_79_ == 0)
{
double v___x_95_; 
lean_dec_ref(v_decayed_87_);
lean_dec(v_dk_78_);
lean_inc(v_j_86_);
lean_inc(v_i_85_);
v___x_95_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg___lam__0(v_decay_82_, v_state_84_, v_i_85_, v_j_86_);
v___y_89_ = v___x_95_;
goto v___jp_88_;
}
else
{
lean_object* v___f_96_; double v___x_97_; double v___x_98_; double v___x_99_; double v___x_100_; double v___x_101_; 
lean_inc_n(v_j_86_, 2);
lean_inc_ref_n(v_k_80_, 2);
v___f_96_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg___lam__2___boxed), 4, 3);
lean_closure_set(v___f_96_, 0, v_k_80_);
lean_closure_set(v___f_96_, 1, v_decayed_87_);
lean_closure_set(v___f_96_, 2, v_j_86_);
lean_inc_n(v_i_85_, 2);
v___x_97_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg___lam__0(v_decay_82_, v_state_84_, v_i_85_, v_j_86_);
v___x_98_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg___lam__1(v_k_80_, v_beta_83_, v_i_85_);
v___x_99_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__2(v_dk_78_, v___f_96_);
v___x_100_ = lean_float_mul(v___x_98_, v___x_99_);
v___x_101_ = lean_float_sub(v___x_97_, v___x_100_);
v___y_89_ = v___x_101_;
goto v___jp_88_;
}
v___jp_88_:
{
double v___x_90_; lean_object* v___x_91_; double v___x_92_; double v___x_93_; double v___x_94_; 
v___x_90_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg___lam__1(v_k_80_, v_beta_83_, v_i_85_);
v___x_91_ = lean_apply_1(v_v_81_, v_j_86_);
v___x_92_ = lean_unbox_float(v___x_91_);
lean_dec_ref(v___x_91_);
v___x_93_ = lean_float_mul(v___x_90_, v___x_92_);
v___x_94_ = lean_float_add(v___y_89_, v___x_93_);
return v___x_94_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg___boxed(lean_object* v_dk_102_, lean_object* v_erase_103_, lean_object* v_k_104_, lean_object* v_v_105_, lean_object* v_decay_106_, lean_object* v_beta_107_, lean_object* v_state_108_, lean_object* v_i_109_, lean_object* v_j_110_){
_start:
{
uint8_t v_erase_boxed_111_; double v_beta_boxed_112_; double v_res_113_; lean_object* v_r_114_; 
v_erase_boxed_111_ = lean_unbox(v_erase_103_);
v_beta_boxed_112_ = lean_unbox_float(v_beta_107_);
lean_dec_ref(v_beta_107_);
v_res_113_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg(v_dk_102_, v_erase_boxed_111_, v_k_104_, v_v_105_, v_decay_106_, v_beta_boxed_112_, v_state_108_, v_i_109_, v_j_110_);
v_r_114_ = lean_box_float(v_res_113_);
return v_r_114_;
}
}
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__1___lam__0(lean_object* v_k_115_, lean_object* v_head_116_, lean_object* v_v_117_, lean_object* v_decay_118_, lean_object* v_beta_119_, lean_object* v_dk_120_, uint8_t v_erase_121_, lean_object* v_x_122_, lean_object* v___y_123_, lean_object* v___y_124_){
_start:
{
lean_object* v___x_125_; lean_object* v___x_126_; lean_object* v___x_127_; lean_object* v___x_128_; double v___x_129_; double v___x_130_; 
lean_inc_n(v_head_116_, 3);
v___x_125_ = lean_apply_1(v_k_115_, v_head_116_);
v___x_126_ = lean_apply_1(v_v_117_, v_head_116_);
v___x_127_ = lean_apply_1(v_decay_118_, v_head_116_);
v___x_128_ = lean_apply_1(v_beta_119_, v_head_116_);
v___x_129_ = lean_unbox_float(v___x_128_);
lean_dec_ref(v___x_128_);
v___x_130_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg(v_dk_120_, v_erase_121_, v___x_125_, v___x_126_, v___x_127_, v___x_129_, v_x_122_, v___y_123_, v___y_124_);
return v___x_130_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__1___lam__0___boxed(lean_object* v_k_131_, lean_object* v_head_132_, lean_object* v_v_133_, lean_object* v_decay_134_, lean_object* v_beta_135_, lean_object* v_dk_136_, lean_object* v_erase_137_, lean_object* v_x_138_, lean_object* v___y_139_, lean_object* v___y_140_){
_start:
{
uint8_t v_erase_boxed_141_; double v_res_142_; lean_object* v_r_143_; 
v_erase_boxed_141_ = lean_unbox(v_erase_137_);
v_res_142_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__1___lam__0(v_k_131_, v_head_132_, v_v_133_, v_decay_134_, v_beta_135_, v_dk_136_, v_erase_boxed_141_, v_x_138_, v___y_139_, v___y_140_);
v_r_143_ = lean_box_float(v_res_142_);
return v_r_143_;
}
}
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__1(lean_object* v_k_144_, lean_object* v_v_145_, lean_object* v_decay_146_, lean_object* v_beta_147_, lean_object* v_dk_148_, lean_object* v_dv_149_, uint8_t v_erase_150_, lean_object* v_x_151_, lean_object* v_x_152_, lean_object* v___y_153_, lean_object* v___y_154_){
_start:
{
if (lean_obj_tag(v_x_152_) == 0)
{
lean_object* v___x_155_; double v___x_156_; 
lean_dec(v_dk_148_);
lean_dec_ref(v_beta_147_);
lean_dec_ref(v_decay_146_);
lean_dec_ref(v_v_145_);
lean_dec_ref(v_k_144_);
v___x_155_ = lean_apply_2(v_x_151_, v___y_153_, v___y_154_);
v___x_156_ = lean_unbox_float(v___x_155_);
lean_dec_ref(v___x_155_);
return v___x_156_;
}
else
{
lean_object* v_head_157_; lean_object* v_tail_158_; lean_object* v___x_159_; lean_object* v___f_160_; 
v_head_157_ = lean_ctor_get(v_x_152_, 0);
lean_inc(v_head_157_);
v_tail_158_ = lean_ctor_get(v_x_152_, 1);
lean_inc(v_tail_158_);
lean_dec_ref_known(v_x_152_, 2);
v___x_159_ = lean_box(v_erase_150_);
lean_inc(v_dk_148_);
lean_inc_ref(v_beta_147_);
lean_inc_ref(v_decay_146_);
lean_inc_ref(v_v_145_);
lean_inc_ref(v_k_144_);
v___f_160_ = lean_alloc_closure((void*)(lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__1___lam__0___boxed), 10, 8);
lean_closure_set(v___f_160_, 0, v_k_144_);
lean_closure_set(v___f_160_, 1, v_head_157_);
lean_closure_set(v___f_160_, 2, v_v_145_);
lean_closure_set(v___f_160_, 3, v_decay_146_);
lean_closure_set(v___f_160_, 4, v_beta_147_);
lean_closure_set(v___f_160_, 5, v_dk_148_);
lean_closure_set(v___f_160_, 6, v___x_159_);
lean_closure_set(v___f_160_, 7, v_x_151_);
v_x_151_ = v___f_160_;
v_x_152_ = v_tail_158_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__1___boxed(lean_object* v_k_162_, lean_object* v_v_163_, lean_object* v_decay_164_, lean_object* v_beta_165_, lean_object* v_dk_166_, lean_object* v_dv_167_, lean_object* v_erase_168_, lean_object* v_x_169_, lean_object* v_x_170_, lean_object* v___y_171_, lean_object* v___y_172_){
_start:
{
uint8_t v_erase_boxed_173_; double v_res_174_; lean_object* v_r_175_; 
v_erase_boxed_173_ = lean_unbox(v_erase_168_);
v_res_174_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__1(v_k_162_, v_v_163_, v_decay_164_, v_beta_165_, v_dk_166_, v_dv_167_, v_erase_boxed_173_, v_x_169_, v_x_170_, v___y_171_, v___y_172_);
lean_dec(v_dv_167_);
v_r_175_ = lean_box_float(v_res_174_);
return v_r_175_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___at___00run_spec__0___lam__1(lean_object* v_q_176_, lean_object* v_t_177_, lean_object* v_T_178_, lean_object* v___x_179_, lean_object* v_k_180_, lean_object* v_v_181_, lean_object* v_decay_182_, lean_object* v_beta_183_, lean_object* v_dk_184_, lean_object* v_dv_185_, uint8_t v_erase_186_, lean_object* v_initial_187_, lean_object* v_j_188_, lean_object* v_i_189_){
_start:
{
lean_object* v___x_190_; lean_object* v___x_191_; lean_object* v___x_192_; lean_object* v___x_193_; lean_object* v___x_194_; lean_object* v___x_195_; double v___x_196_; double v___x_197_; double v___x_198_; 
lean_inc(v_i_189_);
lean_inc(v_t_177_);
v___x_190_ = lean_apply_2(v_q_176_, v_t_177_, v_i_189_);
v___x_191_ = lean_unsigned_to_nat(1u);
v___x_192_ = lean_nat_add(v_t_177_, v___x_191_);
lean_dec(v_t_177_);
v___x_193_ = l_List_finRange(v_T_178_);
v___x_194_ = lean_mk_empty_array_with_capacity(v___x_179_);
lean_inc(v___x_193_);
v___x_195_ = l___private_Init_Data_List_Impl_0__List_takeTR_go___redArg(v___x_193_, v___x_193_, v___x_192_, v___x_194_);
lean_dec(v___x_193_);
v___x_196_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__1(v_k_180_, v_v_181_, v_decay_182_, v_beta_183_, v_dk_184_, v_dv_185_, v_erase_186_, v_initial_187_, v___x_195_, v_i_189_, v_j_188_);
v___x_197_ = lean_unbox_float(v___x_190_);
lean_dec_ref(v___x_190_);
v___x_198_ = lean_float_mul(v___x_197_, v___x_196_);
return v___x_198_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___at___00run_spec__0___lam__1___boxed(lean_object* v_q_199_, lean_object* v_t_200_, lean_object* v_T_201_, lean_object* v___x_202_, lean_object* v_k_203_, lean_object* v_v_204_, lean_object* v_decay_205_, lean_object* v_beta_206_, lean_object* v_dk_207_, lean_object* v_dv_208_, lean_object* v_erase_209_, lean_object* v_initial_210_, lean_object* v_j_211_, lean_object* v_i_212_){
_start:
{
uint8_t v_erase_boxed_213_; double v_res_214_; lean_object* v_r_215_; 
v_erase_boxed_213_ = lean_unbox(v_erase_209_);
v_res_214_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___at___00run_spec__0___lam__1(v_q_199_, v_t_200_, v_T_201_, v___x_202_, v_k_203_, v_v_204_, v_decay_205_, v_beta_206_, v_dk_207_, v_dv_208_, v_erase_boxed_213_, v_initial_210_, v_j_211_, v_i_212_);
lean_dec(v_dv_208_);
lean_dec(v___x_202_);
v_r_215_ = lean_box_float(v_res_214_);
return v_r_215_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___at___00run_spec__0(lean_object* v_T_218_, lean_object* v_dk_219_, lean_object* v_dv_220_, uint8_t v_erase_221_, lean_object* v_q_222_, lean_object* v_k_223_, lean_object* v_v_224_, lean_object* v_decay_225_, lean_object* v_beta_226_, lean_object* v_t_227_, lean_object* v_j_228_){
_start:
{
lean_object* v___x_229_; lean_object* v_initial_230_; lean_object* v___x_231_; lean_object* v___f_232_; double v___x_233_; 
v___x_229_ = lean_unsigned_to_nat(0u);
v_initial_230_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___at___00run_spec__0___closed__0));
v___x_231_ = lean_box(v_erase_221_);
lean_inc(v_dk_219_);
v___f_232_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___at___00run_spec__0___lam__1___boxed), 14, 13);
lean_closure_set(v___f_232_, 0, v_q_222_);
lean_closure_set(v___f_232_, 1, v_t_227_);
lean_closure_set(v___f_232_, 2, v_T_218_);
lean_closure_set(v___f_232_, 3, v___x_229_);
lean_closure_set(v___f_232_, 4, v_k_223_);
lean_closure_set(v___f_232_, 5, v_v_224_);
lean_closure_set(v___f_232_, 6, v_decay_225_);
lean_closure_set(v___f_232_, 7, v_beta_226_);
lean_closure_set(v___f_232_, 8, v_dk_219_);
lean_closure_set(v___f_232_, 9, v_dv_220_);
lean_closure_set(v___f_232_, 10, v___x_231_);
lean_closure_set(v___f_232_, 11, v_initial_230_);
lean_closure_set(v___f_232_, 12, v_j_228_);
v___x_233_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__2(v_dk_219_, v___f_232_);
return v___x_233_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___at___00run_spec__0___boxed(lean_object* v_T_234_, lean_object* v_dk_235_, lean_object* v_dv_236_, lean_object* v_erase_237_, lean_object* v_q_238_, lean_object* v_k_239_, lean_object* v_v_240_, lean_object* v_decay_241_, lean_object* v_beta_242_, lean_object* v_t_243_, lean_object* v_j_244_){
_start:
{
uint8_t v_erase_boxed_245_; double v_res_246_; lean_object* v_r_247_; 
v_erase_boxed_245_ = lean_unbox(v_erase_237_);
v_res_246_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___at___00run_spec__0(v_T_234_, v_dk_235_, v_dv_236_, v_erase_boxed_245_, v_q_238_, v_k_239_, v_v_240_, v_decay_241_, v_beta_242_, v_t_243_, v_j_244_);
v_r_247_ = lean_box_float(v_res_246_);
return v_r_247_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__0(lean_object* v_fst_248_, lean_object* v_fst_249_, lean_object* v_fst_250_, uint8_t v___x_251_, lean_object* v_fst_252_, lean_object* v_fst_253_, lean_object* v_fst_254_, lean_object* v_decay_255_, lean_object* v_beta_256_, lean_object* v___y_257_, lean_object* v___y_258_){
_start:
{
double v___x_259_; 
v___x_259_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___at___00run_spec__0(v_fst_248_, v_fst_249_, v_fst_250_, v___x_251_, v_fst_252_, v_fst_253_, v_fst_254_, v_decay_255_, v_beta_256_, v___y_257_, v___y_258_);
return v___x_259_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__0___boxed(lean_object* v_fst_260_, lean_object* v_fst_261_, lean_object* v_fst_262_, lean_object* v___x_263_, lean_object* v_fst_264_, lean_object* v_fst_265_, lean_object* v_fst_266_, lean_object* v_decay_267_, lean_object* v_beta_268_, lean_object* v___y_269_, lean_object* v___y_270_){
_start:
{
uint8_t v___x_5773__boxed_271_; double v_res_272_; lean_object* v_r_273_; 
v___x_5773__boxed_271_ = lean_unbox(v___x_263_);
v_res_272_ = lp_TensorEngine_run___lam__0(v_fst_260_, v_fst_261_, v_fst_262_, v___x_5773__boxed_271_, v_fst_264_, v_fst_265_, v_fst_266_, v_decay_267_, v_beta_268_, v___y_269_, v___y_270_);
v_r_273_ = lean_box_float(v_res_272_);
return v_r_273_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__1(lean_object* v___x_274_, lean_object* v_x_275_){
_start:
{
double v___x_276_; 
v___x_276_ = lean_float_of_nat(v___x_274_);
return v___x_276_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__1___boxed(lean_object* v___x_277_, lean_object* v_x_278_){
_start:
{
double v_res_279_; lean_object* v_r_280_; 
v_res_279_ = lp_TensorEngine_run___lam__1(v___x_277_, v_x_278_);
lean_dec(v_x_278_);
v_r_280_ = lean_box_float(v_res_279_);
return v_r_280_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__2(lean_object* v_fst_281_, lean_object* v_p_282_, lean_object* v_x_283_){
_start:
{
lean_object* v___x_284_; double v___x_285_; 
v___x_284_ = lean_apply_1(v_fst_281_, v_p_282_);
v___x_285_ = lean_unbox_float(v___x_284_);
lean_dec_ref(v___x_284_);
return v___x_285_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__2___boxed(lean_object* v_fst_286_, lean_object* v_p_287_, lean_object* v_x_288_){
_start:
{
double v_res_289_; lean_object* v_r_290_; 
v_res_289_ = lp_TensorEngine_run___lam__2(v_fst_286_, v_p_287_, v_x_288_);
lean_dec(v_x_288_);
v_r_290_ = lean_box_float(v_res_289_);
return v_r_290_;
}
}
static double _init_lp_TensorEngine_run___lam__3___closed__0(void){
_start:
{
lean_object* v___x_291_; double v___x_292_; 
v___x_291_ = lean_unsigned_to_nat(1u);
v___x_292_ = lean_float_of_nat(v___x_291_);
return v___x_292_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__3(lean_object* v_x_293_, lean_object* v_x_294_){
_start:
{
double v___x_295_; 
v___x_295_ = lean_float_once(&lp_TensorEngine_run___lam__3___closed__0, &lp_TensorEngine_run___lam__3___closed__0_once, _init_lp_TensorEngine_run___lam__3___closed__0);
return v___x_295_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__3___boxed(lean_object* v_x_296_, lean_object* v_x_297_){
_start:
{
double v_res_298_; lean_object* v_r_299_; 
v_res_298_ = lp_TensorEngine_run___lam__3(v_x_296_, v_x_297_);
lean_dec(v_x_297_);
lean_dec(v_x_296_);
v_r_299_ = lean_box_float(v_res_298_);
return v_r_299_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run(lean_object* v_x_308_, lean_object* v_a_309_){
_start:
{
lean_object* v___x_310_; uint8_t v___x_311_; 
v___x_310_ = ((lean_object*)(lp_TensorEngine_run___closed__0));
v___x_311_ = lean_string_dec_eq(v_x_308_, v___x_310_);
if (v___x_311_ == 0)
{
lean_object* v___x_312_; lean_object* v___x_313_; lean_object* v___x_314_; lean_object* v___x_315_; lean_object* v___x_316_; 
lean_dec(v_a_309_);
v___x_312_ = ((lean_object*)(lp_TensorEngine_run___closed__1));
v___x_313_ = lean_string_append(v___x_312_, v_x_308_);
v___x_314_ = ((lean_object*)(lp_TensorEngine_run___closed__2));
v___x_315_ = lean_string_append(v___x_313_, v___x_314_);
v___x_316_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_316_, 0, v___x_315_);
return v___x_316_;
}
else
{
lean_object* v___x_317_; 
v___x_317_ = lp_TensorEngine_PrimCheck_nat(v_a_309_);
if (lean_obj_tag(v___x_317_) == 0)
{
lean_object* v_a_318_; lean_object* v___x_320_; uint8_t v_isShared_321_; uint8_t v_isSharedCheck_325_; 
v_a_318_ = lean_ctor_get(v___x_317_, 0);
v_isSharedCheck_325_ = !lean_is_exclusive(v___x_317_);
if (v_isSharedCheck_325_ == 0)
{
v___x_320_ = v___x_317_;
v_isShared_321_ = v_isSharedCheck_325_;
goto v_resetjp_319_;
}
else
{
lean_inc(v_a_318_);
lean_dec(v___x_317_);
v___x_320_ = lean_box(0);
v_isShared_321_ = v_isSharedCheck_325_;
goto v_resetjp_319_;
}
v_resetjp_319_:
{
lean_object* v___x_323_; 
if (v_isShared_321_ == 0)
{
v___x_323_ = v___x_320_;
goto v_reusejp_322_;
}
else
{
lean_object* v_reuseFailAlloc_324_; 
v_reuseFailAlloc_324_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_324_, 0, v_a_318_);
v___x_323_ = v_reuseFailAlloc_324_;
goto v_reusejp_322_;
}
v_reusejp_322_:
{
return v___x_323_;
}
}
}
else
{
lean_object* v_a_326_; lean_object* v_fst_327_; lean_object* v_snd_328_; lean_object* v___x_329_; 
v_a_326_ = lean_ctor_get(v___x_317_, 0);
lean_inc(v_a_326_);
lean_dec_ref_known(v___x_317_, 1);
v_fst_327_ = lean_ctor_get(v_a_326_, 0);
lean_inc(v_fst_327_);
v_snd_328_ = lean_ctor_get(v_a_326_, 1);
lean_inc(v_snd_328_);
lean_dec(v_a_326_);
v___x_329_ = lp_TensorEngine_PrimCheck_nat(v_snd_328_);
if (lean_obj_tag(v___x_329_) == 0)
{
lean_object* v_a_330_; lean_object* v___x_332_; uint8_t v_isShared_333_; uint8_t v_isSharedCheck_337_; 
lean_dec(v_fst_327_);
v_a_330_ = lean_ctor_get(v___x_329_, 0);
v_isSharedCheck_337_ = !lean_is_exclusive(v___x_329_);
if (v_isSharedCheck_337_ == 0)
{
v___x_332_ = v___x_329_;
v_isShared_333_ = v_isSharedCheck_337_;
goto v_resetjp_331_;
}
else
{
lean_inc(v_a_330_);
lean_dec(v___x_329_);
v___x_332_ = lean_box(0);
v_isShared_333_ = v_isSharedCheck_337_;
goto v_resetjp_331_;
}
v_resetjp_331_:
{
lean_object* v___x_335_; 
if (v_isShared_333_ == 0)
{
v___x_335_ = v___x_332_;
goto v_reusejp_334_;
}
else
{
lean_object* v_reuseFailAlloc_336_; 
v_reuseFailAlloc_336_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_336_, 0, v_a_330_);
v___x_335_ = v_reuseFailAlloc_336_;
goto v_reusejp_334_;
}
v_reusejp_334_:
{
return v___x_335_;
}
}
}
else
{
lean_object* v_a_338_; lean_object* v_fst_339_; lean_object* v_snd_340_; lean_object* v___x_341_; 
v_a_338_ = lean_ctor_get(v___x_329_, 0);
lean_inc(v_a_338_);
lean_dec_ref_known(v___x_329_, 1);
v_fst_339_ = lean_ctor_get(v_a_338_, 0);
lean_inc(v_fst_339_);
v_snd_340_ = lean_ctor_get(v_a_338_, 1);
lean_inc(v_snd_340_);
lean_dec(v_a_338_);
v___x_341_ = lp_TensorEngine_PrimCheck_nat(v_snd_340_);
if (lean_obj_tag(v___x_341_) == 0)
{
lean_object* v_a_342_; lean_object* v___x_344_; uint8_t v_isShared_345_; uint8_t v_isSharedCheck_349_; 
lean_dec(v_fst_339_);
lean_dec(v_fst_327_);
v_a_342_ = lean_ctor_get(v___x_341_, 0);
v_isSharedCheck_349_ = !lean_is_exclusive(v___x_341_);
if (v_isSharedCheck_349_ == 0)
{
v___x_344_ = v___x_341_;
v_isShared_345_ = v_isSharedCheck_349_;
goto v_resetjp_343_;
}
else
{
lean_inc(v_a_342_);
lean_dec(v___x_341_);
v___x_344_ = lean_box(0);
v_isShared_345_ = v_isSharedCheck_349_;
goto v_resetjp_343_;
}
v_resetjp_343_:
{
lean_object* v___x_347_; 
if (v_isShared_345_ == 0)
{
v___x_347_ = v___x_344_;
goto v_reusejp_346_;
}
else
{
lean_object* v_reuseFailAlloc_348_; 
v_reuseFailAlloc_348_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_348_, 0, v_a_342_);
v___x_347_ = v_reuseFailAlloc_348_;
goto v_reusejp_346_;
}
v_reusejp_346_:
{
return v___x_347_;
}
}
}
else
{
lean_object* v_a_350_; lean_object* v_fst_351_; lean_object* v_snd_352_; lean_object* v___x_353_; 
v_a_350_ = lean_ctor_get(v___x_341_, 0);
lean_inc(v_a_350_);
lean_dec_ref_known(v___x_341_, 1);
v_fst_351_ = lean_ctor_get(v_a_350_, 0);
lean_inc(v_fst_351_);
v_snd_352_ = lean_ctor_get(v_a_350_, 1);
lean_inc(v_snd_352_);
lean_dec(v_a_350_);
v___x_353_ = lp_TensorEngine_PrimCheck_nat(v_snd_352_);
if (lean_obj_tag(v___x_353_) == 0)
{
lean_object* v_a_354_; lean_object* v___x_356_; uint8_t v_isShared_357_; uint8_t v_isSharedCheck_361_; 
lean_dec(v_fst_351_);
lean_dec(v_fst_339_);
lean_dec(v_fst_327_);
v_a_354_ = lean_ctor_get(v___x_353_, 0);
v_isSharedCheck_361_ = !lean_is_exclusive(v___x_353_);
if (v_isSharedCheck_361_ == 0)
{
v___x_356_ = v___x_353_;
v_isShared_357_ = v_isSharedCheck_361_;
goto v_resetjp_355_;
}
else
{
lean_inc(v_a_354_);
lean_dec(v___x_353_);
v___x_356_ = lean_box(0);
v_isShared_357_ = v_isSharedCheck_361_;
goto v_resetjp_355_;
}
v_resetjp_355_:
{
lean_object* v___x_359_; 
if (v_isShared_357_ == 0)
{
v___x_359_ = v___x_356_;
goto v_reusejp_358_;
}
else
{
lean_object* v_reuseFailAlloc_360_; 
v_reuseFailAlloc_360_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_360_, 0, v_a_354_);
v___x_359_ = v_reuseFailAlloc_360_;
goto v_reusejp_358_;
}
v_reusejp_358_:
{
return v___x_359_;
}
}
}
else
{
lean_object* v_a_362_; lean_object* v_fst_363_; lean_object* v_snd_364_; lean_object* v___x_365_; 
v_a_362_ = lean_ctor_get(v___x_353_, 0);
lean_inc(v_a_362_);
lean_dec_ref_known(v___x_353_, 1);
v_fst_363_ = lean_ctor_get(v_a_362_, 0);
lean_inc(v_fst_363_);
v_snd_364_ = lean_ctor_get(v_a_362_, 1);
lean_inc(v_snd_364_);
lean_dec(v_a_362_);
v___x_365_ = lp_TensorEngine_PrimCheck_nat(v_snd_364_);
if (lean_obj_tag(v___x_365_) == 0)
{
lean_object* v_a_366_; lean_object* v___x_368_; uint8_t v_isShared_369_; uint8_t v_isSharedCheck_373_; 
lean_dec(v_fst_363_);
lean_dec(v_fst_351_);
lean_dec(v_fst_339_);
lean_dec(v_fst_327_);
v_a_366_ = lean_ctor_get(v___x_365_, 0);
v_isSharedCheck_373_ = !lean_is_exclusive(v___x_365_);
if (v_isSharedCheck_373_ == 0)
{
v___x_368_ = v___x_365_;
v_isShared_369_ = v_isSharedCheck_373_;
goto v_resetjp_367_;
}
else
{
lean_inc(v_a_366_);
lean_dec(v___x_365_);
v___x_368_ = lean_box(0);
v_isShared_369_ = v_isSharedCheck_373_;
goto v_resetjp_367_;
}
v_resetjp_367_:
{
lean_object* v___x_371_; 
if (v_isShared_369_ == 0)
{
v___x_371_ = v___x_368_;
goto v_reusejp_370_;
}
else
{
lean_object* v_reuseFailAlloc_372_; 
v_reuseFailAlloc_372_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_372_, 0, v_a_366_);
v___x_371_ = v_reuseFailAlloc_372_;
goto v_reusejp_370_;
}
v_reusejp_370_:
{
return v___x_371_;
}
}
}
else
{
lean_object* v_a_374_; lean_object* v_fst_375_; lean_object* v_snd_376_; lean_object* v___x_377_; 
v_a_374_ = lean_ctor_get(v___x_365_, 0);
lean_inc(v_a_374_);
lean_dec_ref_known(v___x_365_, 1);
v_fst_375_ = lean_ctor_get(v_a_374_, 0);
lean_inc(v_fst_375_);
v_snd_376_ = lean_ctor_get(v_a_374_, 1);
lean_inc(v_snd_376_);
lean_dec(v_a_374_);
v___x_377_ = lp_TensorEngine_PrimCheck_nat(v_snd_376_);
if (lean_obj_tag(v___x_377_) == 0)
{
lean_object* v_a_378_; lean_object* v___x_380_; uint8_t v_isShared_381_; uint8_t v_isSharedCheck_385_; 
lean_dec(v_fst_375_);
lean_dec(v_fst_363_);
lean_dec(v_fst_351_);
lean_dec(v_fst_339_);
lean_dec(v_fst_327_);
v_a_378_ = lean_ctor_get(v___x_377_, 0);
v_isSharedCheck_385_ = !lean_is_exclusive(v___x_377_);
if (v_isSharedCheck_385_ == 0)
{
v___x_380_ = v___x_377_;
v_isShared_381_ = v_isSharedCheck_385_;
goto v_resetjp_379_;
}
else
{
lean_inc(v_a_378_);
lean_dec(v___x_377_);
v___x_380_ = lean_box(0);
v_isShared_381_ = v_isSharedCheck_385_;
goto v_resetjp_379_;
}
v_resetjp_379_:
{
lean_object* v___x_383_; 
if (v_isShared_381_ == 0)
{
v___x_383_ = v___x_380_;
goto v_reusejp_382_;
}
else
{
lean_object* v_reuseFailAlloc_384_; 
v_reuseFailAlloc_384_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_384_, 0, v_a_378_);
v___x_383_ = v_reuseFailAlloc_384_;
goto v_reusejp_382_;
}
v_reusejp_382_:
{
return v___x_383_;
}
}
}
else
{
lean_object* v_a_386_; lean_object* v_fst_387_; lean_object* v_snd_388_; lean_object* v___x_389_; 
v_a_386_ = lean_ctor_get(v___x_377_, 0);
lean_inc(v_a_386_);
lean_dec_ref_known(v___x_377_, 1);
v_fst_387_ = lean_ctor_get(v_a_386_, 0);
lean_inc(v_fst_387_);
v_snd_388_ = lean_ctor_get(v_a_386_, 1);
lean_inc(v_snd_388_);
lean_dec(v_a_386_);
lean_inc(v_fst_339_);
v___x_389_ = lp_TensorEngine_PrimCheck_matrix(v_fst_327_, v_fst_339_, v_snd_388_);
if (lean_obj_tag(v___x_389_) == 0)
{
lean_object* v_a_390_; lean_object* v___x_392_; uint8_t v_isShared_393_; uint8_t v_isSharedCheck_397_; 
lean_dec(v_fst_387_);
lean_dec(v_fst_375_);
lean_dec(v_fst_363_);
lean_dec(v_fst_351_);
lean_dec(v_fst_339_);
lean_dec(v_fst_327_);
v_a_390_ = lean_ctor_get(v___x_389_, 0);
v_isSharedCheck_397_ = !lean_is_exclusive(v___x_389_);
if (v_isSharedCheck_397_ == 0)
{
v___x_392_ = v___x_389_;
v_isShared_393_ = v_isSharedCheck_397_;
goto v_resetjp_391_;
}
else
{
lean_inc(v_a_390_);
lean_dec(v___x_389_);
v___x_392_ = lean_box(0);
v_isShared_393_ = v_isSharedCheck_397_;
goto v_resetjp_391_;
}
v_resetjp_391_:
{
lean_object* v___x_395_; 
if (v_isShared_393_ == 0)
{
v___x_395_ = v___x_392_;
goto v_reusejp_394_;
}
else
{
lean_object* v_reuseFailAlloc_396_; 
v_reuseFailAlloc_396_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_396_, 0, v_a_390_);
v___x_395_ = v_reuseFailAlloc_396_;
goto v_reusejp_394_;
}
v_reusejp_394_:
{
return v___x_395_;
}
}
}
else
{
lean_object* v_a_398_; lean_object* v_fst_399_; lean_object* v_snd_400_; lean_object* v___x_401_; 
v_a_398_ = lean_ctor_get(v___x_389_, 0);
lean_inc(v_a_398_);
lean_dec_ref_known(v___x_389_, 1);
v_fst_399_ = lean_ctor_get(v_a_398_, 0);
lean_inc(v_fst_399_);
v_snd_400_ = lean_ctor_get(v_a_398_, 1);
lean_inc(v_snd_400_);
lean_dec(v_a_398_);
lean_inc(v_fst_339_);
v___x_401_ = lp_TensorEngine_PrimCheck_matrix(v_fst_327_, v_fst_339_, v_snd_400_);
if (lean_obj_tag(v___x_401_) == 0)
{
lean_object* v_a_402_; lean_object* v___x_404_; uint8_t v_isShared_405_; uint8_t v_isSharedCheck_409_; 
lean_dec(v_fst_399_);
lean_dec(v_fst_387_);
lean_dec(v_fst_375_);
lean_dec(v_fst_363_);
lean_dec(v_fst_351_);
lean_dec(v_fst_339_);
lean_dec(v_fst_327_);
v_a_402_ = lean_ctor_get(v___x_401_, 0);
v_isSharedCheck_409_ = !lean_is_exclusive(v___x_401_);
if (v_isSharedCheck_409_ == 0)
{
v___x_404_ = v___x_401_;
v_isShared_405_ = v_isSharedCheck_409_;
goto v_resetjp_403_;
}
else
{
lean_inc(v_a_402_);
lean_dec(v___x_401_);
v___x_404_ = lean_box(0);
v_isShared_405_ = v_isSharedCheck_409_;
goto v_resetjp_403_;
}
v_resetjp_403_:
{
lean_object* v___x_407_; 
if (v_isShared_405_ == 0)
{
v___x_407_ = v___x_404_;
goto v_reusejp_406_;
}
else
{
lean_object* v_reuseFailAlloc_408_; 
v_reuseFailAlloc_408_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_408_, 0, v_a_402_);
v___x_407_ = v_reuseFailAlloc_408_;
goto v_reusejp_406_;
}
v_reusejp_406_:
{
return v___x_407_;
}
}
}
else
{
lean_object* v_a_410_; lean_object* v___x_412_; uint8_t v_isShared_413_; uint8_t v_isSharedCheck_514_; 
v_a_410_ = lean_ctor_get(v___x_401_, 0);
v_isSharedCheck_514_ = !lean_is_exclusive(v___x_401_);
if (v_isSharedCheck_514_ == 0)
{
v___x_412_ = v___x_401_;
v_isShared_413_ = v_isSharedCheck_514_;
goto v_resetjp_411_;
}
else
{
lean_inc(v_a_410_);
lean_dec(v___x_401_);
v___x_412_ = lean_box(0);
v_isShared_413_ = v_isSharedCheck_514_;
goto v_resetjp_411_;
}
v_resetjp_411_:
{
lean_object* v_fst_414_; lean_object* v_snd_415_; lean_object* v___x_416_; 
v_fst_414_ = lean_ctor_get(v_a_410_, 0);
lean_inc(v_fst_414_);
v_snd_415_ = lean_ctor_get(v_a_410_, 1);
lean_inc(v_snd_415_);
lean_dec(v_a_410_);
lean_inc(v_fst_351_);
v___x_416_ = lp_TensorEngine_PrimCheck_matrix(v_fst_327_, v_fst_351_, v_snd_415_);
if (lean_obj_tag(v___x_416_) == 0)
{
lean_object* v_a_417_; lean_object* v___x_419_; uint8_t v_isShared_420_; uint8_t v_isSharedCheck_424_; 
lean_dec(v_fst_414_);
lean_del_object(v___x_412_);
lean_dec(v_fst_399_);
lean_dec(v_fst_387_);
lean_dec(v_fst_375_);
lean_dec(v_fst_363_);
lean_dec(v_fst_351_);
lean_dec(v_fst_339_);
lean_dec(v_fst_327_);
v_a_417_ = lean_ctor_get(v___x_416_, 0);
v_isSharedCheck_424_ = !lean_is_exclusive(v___x_416_);
if (v_isSharedCheck_424_ == 0)
{
v___x_419_ = v___x_416_;
v_isShared_420_ = v_isSharedCheck_424_;
goto v_resetjp_418_;
}
else
{
lean_inc(v_a_417_);
lean_dec(v___x_416_);
v___x_419_ = lean_box(0);
v_isShared_420_ = v_isSharedCheck_424_;
goto v_resetjp_418_;
}
v_resetjp_418_:
{
lean_object* v___x_422_; 
if (v_isShared_420_ == 0)
{
v___x_422_ = v___x_419_;
goto v_reusejp_421_;
}
else
{
lean_object* v_reuseFailAlloc_423_; 
v_reuseFailAlloc_423_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_423_, 0, v_a_417_);
v___x_422_ = v_reuseFailAlloc_423_;
goto v_reusejp_421_;
}
v_reusejp_421_:
{
return v___x_422_;
}
}
}
else
{
lean_object* v_a_425_; lean_object* v___x_427_; uint8_t v_isShared_428_; uint8_t v_isSharedCheck_513_; 
v_a_425_ = lean_ctor_get(v___x_416_, 0);
v_isSharedCheck_513_ = !lean_is_exclusive(v___x_416_);
if (v_isSharedCheck_513_ == 0)
{
v___x_427_ = v___x_416_;
v_isShared_428_ = v_isSharedCheck_513_;
goto v_resetjp_426_;
}
else
{
lean_inc(v_a_425_);
lean_dec(v___x_416_);
v___x_427_ = lean_box(0);
v_isShared_428_ = v_isSharedCheck_513_;
goto v_resetjp_426_;
}
v_resetjp_426_:
{
lean_object* v_fst_429_; lean_object* v_snd_430_; lean_object* v___x_432_; uint8_t v_isShared_433_; uint8_t v_isSharedCheck_512_; 
v_fst_429_ = lean_ctor_get(v_a_425_, 0);
v_snd_430_ = lean_ctor_get(v_a_425_, 1);
v_isSharedCheck_512_ = !lean_is_exclusive(v_a_425_);
if (v_isSharedCheck_512_ == 0)
{
v___x_432_ = v_a_425_;
v_isShared_433_ = v_isSharedCheck_512_;
goto v_resetjp_431_;
}
else
{
lean_inc(v_snd_430_);
lean_inc(v_fst_429_);
lean_dec(v_a_425_);
v___x_432_ = lean_box(0);
v_isShared_433_ = v_isSharedCheck_512_;
goto v_resetjp_431_;
}
v_resetjp_431_:
{
lean_object* v___y_435_; lean_object* v_beta_436_; lean_object* v___y_437_; lean_object* v_decay_457_; lean_object* v___y_458_; lean_object* v___x_474_; uint8_t v___x_475_; 
v___x_474_ = lean_unsigned_to_nat(0u);
v___x_475_ = lean_nat_dec_eq(v_fst_363_, v___x_474_);
if (v___x_475_ == 0)
{
lean_object* v___x_476_; uint8_t v___x_477_; 
v___x_476_ = lean_unsigned_to_nat(1u);
v___x_477_ = lean_nat_dec_eq(v_fst_363_, v___x_476_);
if (v___x_477_ == 0)
{
lean_object* v___x_478_; uint8_t v___x_479_; 
v___x_478_ = lean_unsigned_to_nat(2u);
v___x_479_ = lean_nat_dec_eq(v_fst_363_, v___x_478_);
if (v___x_479_ == 0)
{
lean_object* v___x_480_; lean_object* v___x_481_; lean_object* v___x_482_; lean_object* v___x_484_; 
lean_del_object(v___x_432_);
lean_dec(v_snd_430_);
lean_dec(v_fst_429_);
lean_del_object(v___x_427_);
lean_dec(v_fst_414_);
lean_dec(v_fst_399_);
lean_dec(v_fst_387_);
lean_dec(v_fst_375_);
lean_dec(v_fst_351_);
lean_dec(v_fst_339_);
lean_dec(v_fst_327_);
v___x_480_ = ((lean_object*)(lp_TensorEngine_run___closed__5));
v___x_481_ = l_Nat_reprFast(v_fst_363_);
v___x_482_ = lean_string_append(v___x_480_, v___x_481_);
lean_dec_ref(v___x_481_);
if (v_isShared_413_ == 0)
{
lean_ctor_set_tag(v___x_412_, 0);
lean_ctor_set(v___x_412_, 0, v___x_482_);
v___x_484_ = v___x_412_;
goto v_reusejp_483_;
}
else
{
lean_object* v_reuseFailAlloc_485_; 
v_reuseFailAlloc_485_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_485_, 0, v___x_482_);
v___x_484_ = v_reuseFailAlloc_485_;
goto v_reusejp_483_;
}
v_reusejp_483_:
{
return v___x_484_;
}
}
else
{
lean_object* v___x_486_; 
lean_del_object(v___x_412_);
lean_dec(v_fst_363_);
lean_inc(v_fst_339_);
v___x_486_ = lp_TensorEngine_PrimCheck_matrix(v_fst_327_, v_fst_339_, v_snd_430_);
if (lean_obj_tag(v___x_486_) == 0)
{
lean_object* v_a_487_; lean_object* v___x_489_; uint8_t v_isShared_490_; uint8_t v_isSharedCheck_494_; 
lean_del_object(v___x_432_);
lean_dec(v_fst_429_);
lean_del_object(v___x_427_);
lean_dec(v_fst_414_);
lean_dec(v_fst_399_);
lean_dec(v_fst_387_);
lean_dec(v_fst_375_);
lean_dec(v_fst_351_);
lean_dec(v_fst_339_);
lean_dec(v_fst_327_);
v_a_487_ = lean_ctor_get(v___x_486_, 0);
v_isSharedCheck_494_ = !lean_is_exclusive(v___x_486_);
if (v_isSharedCheck_494_ == 0)
{
v___x_489_ = v___x_486_;
v_isShared_490_ = v_isSharedCheck_494_;
goto v_resetjp_488_;
}
else
{
lean_inc(v_a_487_);
lean_dec(v___x_486_);
v___x_489_ = lean_box(0);
v_isShared_490_ = v_isSharedCheck_494_;
goto v_resetjp_488_;
}
v_resetjp_488_:
{
lean_object* v___x_492_; 
if (v_isShared_490_ == 0)
{
v___x_492_ = v___x_489_;
goto v_reusejp_491_;
}
else
{
lean_object* v_reuseFailAlloc_493_; 
v_reuseFailAlloc_493_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_493_, 0, v_a_487_);
v___x_492_ = v_reuseFailAlloc_493_;
goto v_reusejp_491_;
}
v_reusejp_491_:
{
return v___x_492_;
}
}
}
else
{
lean_object* v_a_495_; lean_object* v_fst_496_; lean_object* v_snd_497_; 
v_a_495_ = lean_ctor_get(v___x_486_, 0);
lean_inc(v_a_495_);
lean_dec_ref_known(v___x_486_, 1);
v_fst_496_ = lean_ctor_get(v_a_495_, 0);
lean_inc(v_fst_496_);
v_snd_497_ = lean_ctor_get(v_a_495_, 1);
lean_inc(v_snd_497_);
lean_dec(v_a_495_);
v_decay_457_ = v_fst_496_;
v___y_458_ = v_snd_497_;
goto v___jp_456_;
}
}
}
else
{
lean_object* v___x_498_; 
lean_del_object(v___x_412_);
lean_dec(v_fst_363_);
lean_inc(v_fst_327_);
v___x_498_ = lp_TensorEngine_PrimCheck_vector(v_fst_327_, v_snd_430_);
if (lean_obj_tag(v___x_498_) == 0)
{
lean_object* v_a_499_; lean_object* v___x_501_; uint8_t v_isShared_502_; uint8_t v_isSharedCheck_506_; 
lean_del_object(v___x_432_);
lean_dec(v_fst_429_);
lean_del_object(v___x_427_);
lean_dec(v_fst_414_);
lean_dec(v_fst_399_);
lean_dec(v_fst_387_);
lean_dec(v_fst_375_);
lean_dec(v_fst_351_);
lean_dec(v_fst_339_);
lean_dec(v_fst_327_);
v_a_499_ = lean_ctor_get(v___x_498_, 0);
v_isSharedCheck_506_ = !lean_is_exclusive(v___x_498_);
if (v_isSharedCheck_506_ == 0)
{
v___x_501_ = v___x_498_;
v_isShared_502_ = v_isSharedCheck_506_;
goto v_resetjp_500_;
}
else
{
lean_inc(v_a_499_);
lean_dec(v___x_498_);
v___x_501_ = lean_box(0);
v_isShared_502_ = v_isSharedCheck_506_;
goto v_resetjp_500_;
}
v_resetjp_500_:
{
lean_object* v___x_504_; 
if (v_isShared_502_ == 0)
{
v___x_504_ = v___x_501_;
goto v_reusejp_503_;
}
else
{
lean_object* v_reuseFailAlloc_505_; 
v_reuseFailAlloc_505_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_505_, 0, v_a_499_);
v___x_504_ = v_reuseFailAlloc_505_;
goto v_reusejp_503_;
}
v_reusejp_503_:
{
return v___x_504_;
}
}
}
else
{
lean_object* v_a_507_; lean_object* v_fst_508_; lean_object* v_snd_509_; lean_object* v___f_510_; 
v_a_507_ = lean_ctor_get(v___x_498_, 0);
lean_inc(v_a_507_);
lean_dec_ref_known(v___x_498_, 1);
v_fst_508_ = lean_ctor_get(v_a_507_, 0);
lean_inc(v_fst_508_);
v_snd_509_ = lean_ctor_get(v_a_507_, 1);
lean_inc(v_snd_509_);
lean_dec(v_a_507_);
v___f_510_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__2___boxed), 3, 1);
lean_closure_set(v___f_510_, 0, v_fst_508_);
v_decay_457_ = v___f_510_;
v___y_458_ = v_snd_509_;
goto v___jp_456_;
}
}
}
else
{
lean_object* v___f_511_; 
lean_del_object(v___x_412_);
lean_dec(v_fst_363_);
v___f_511_ = ((lean_object*)(lp_TensorEngine_run___closed__6));
v_decay_457_ = v___f_511_;
v___y_458_ = v_snd_430_;
goto v___jp_456_;
}
v___jp_434_:
{
lean_object* v___x_438_; uint8_t v___x_439_; 
v___x_438_ = lean_unsigned_to_nat(1u);
v___x_439_ = lean_nat_dec_lt(v___x_438_, v_fst_387_);
if (v___x_439_ == 0)
{
uint8_t v___x_440_; lean_object* v___x_441_; lean_object* v___f_442_; lean_object* v___x_443_; lean_object* v___x_445_; 
v___x_440_ = lean_nat_dec_eq(v_fst_387_, v___x_438_);
lean_dec(v_fst_387_);
v___x_441_ = lean_box(v___x_440_);
lean_inc(v_fst_351_);
lean_inc(v_fst_327_);
v___f_442_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__0___boxed), 11, 9);
lean_closure_set(v___f_442_, 0, v_fst_327_);
lean_closure_set(v___f_442_, 1, v_fst_339_);
lean_closure_set(v___f_442_, 2, v_fst_351_);
lean_closure_set(v___f_442_, 3, v___x_441_);
lean_closure_set(v___f_442_, 4, v_fst_399_);
lean_closure_set(v___f_442_, 5, v_fst_414_);
lean_closure_set(v___f_442_, 6, v_fst_429_);
lean_closure_set(v___f_442_, 7, v___y_435_);
lean_closure_set(v___f_442_, 8, v_beta_436_);
v___x_443_ = lp_TensorEngine_PrimCheck_flatten(v_fst_327_, v_fst_351_, v___f_442_);
if (v_isShared_433_ == 0)
{
lean_ctor_set(v___x_432_, 1, v___y_437_);
lean_ctor_set(v___x_432_, 0, v___x_443_);
v___x_445_ = v___x_432_;
goto v_reusejp_444_;
}
else
{
lean_object* v_reuseFailAlloc_449_; 
v_reuseFailAlloc_449_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_449_, 0, v___x_443_);
lean_ctor_set(v_reuseFailAlloc_449_, 1, v___y_437_);
v___x_445_ = v_reuseFailAlloc_449_;
goto v_reusejp_444_;
}
v_reusejp_444_:
{
lean_object* v___x_447_; 
if (v_isShared_428_ == 0)
{
lean_ctor_set(v___x_427_, 0, v___x_445_);
v___x_447_ = v___x_427_;
goto v_reusejp_446_;
}
else
{
lean_object* v_reuseFailAlloc_448_; 
v_reuseFailAlloc_448_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_448_, 0, v___x_445_);
v___x_447_ = v_reuseFailAlloc_448_;
goto v_reusejp_446_;
}
v_reusejp_446_:
{
return v___x_447_;
}
}
}
else
{
lean_object* v___x_450_; lean_object* v___x_451_; lean_object* v___x_452_; lean_object* v___x_454_; 
lean_dec(v___y_437_);
lean_dec_ref(v_beta_436_);
lean_dec_ref(v___y_435_);
lean_del_object(v___x_432_);
lean_dec(v_fst_429_);
lean_dec(v_fst_414_);
lean_dec(v_fst_399_);
lean_dec(v_fst_351_);
lean_dec(v_fst_339_);
lean_dec(v_fst_327_);
v___x_450_ = ((lean_object*)(lp_TensorEngine_run___closed__3));
v___x_451_ = l_Nat_reprFast(v_fst_387_);
v___x_452_ = lean_string_append(v___x_450_, v___x_451_);
lean_dec_ref(v___x_451_);
if (v_isShared_428_ == 0)
{
lean_ctor_set_tag(v___x_427_, 0);
lean_ctor_set(v___x_427_, 0, v___x_452_);
v___x_454_ = v___x_427_;
goto v_reusejp_453_;
}
else
{
lean_object* v_reuseFailAlloc_455_; 
v_reuseFailAlloc_455_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_455_, 0, v___x_452_);
v___x_454_ = v_reuseFailAlloc_455_;
goto v_reusejp_453_;
}
v_reusejp_453_:
{
return v___x_454_;
}
}
}
v___jp_456_:
{
lean_object* v___x_459_; uint8_t v___x_460_; 
v___x_459_ = lean_unsigned_to_nat(1u);
v___x_460_ = lean_nat_dec_eq(v_fst_375_, v___x_459_);
lean_dec(v_fst_375_);
if (v___x_460_ == 0)
{
lean_object* v___f_461_; 
v___f_461_ = ((lean_object*)(lp_TensorEngine_run___closed__4));
v___y_435_ = v_decay_457_;
v_beta_436_ = v___f_461_;
v___y_437_ = v___y_458_;
goto v___jp_434_;
}
else
{
lean_object* v___x_462_; 
lean_inc(v_fst_327_);
v___x_462_ = lp_TensorEngine_PrimCheck_vector(v_fst_327_, v___y_458_);
if (lean_obj_tag(v___x_462_) == 0)
{
lean_object* v_a_463_; lean_object* v___x_465_; uint8_t v_isShared_466_; uint8_t v_isSharedCheck_470_; 
lean_dec_ref(v_decay_457_);
lean_del_object(v___x_432_);
lean_dec(v_fst_429_);
lean_del_object(v___x_427_);
lean_dec(v_fst_414_);
lean_dec(v_fst_399_);
lean_dec(v_fst_387_);
lean_dec(v_fst_351_);
lean_dec(v_fst_339_);
lean_dec(v_fst_327_);
v_a_463_ = lean_ctor_get(v___x_462_, 0);
v_isSharedCheck_470_ = !lean_is_exclusive(v___x_462_);
if (v_isSharedCheck_470_ == 0)
{
v___x_465_ = v___x_462_;
v_isShared_466_ = v_isSharedCheck_470_;
goto v_resetjp_464_;
}
else
{
lean_inc(v_a_463_);
lean_dec(v___x_462_);
v___x_465_ = lean_box(0);
v_isShared_466_ = v_isSharedCheck_470_;
goto v_resetjp_464_;
}
v_resetjp_464_:
{
lean_object* v___x_468_; 
if (v_isShared_466_ == 0)
{
v___x_468_ = v___x_465_;
goto v_reusejp_467_;
}
else
{
lean_object* v_reuseFailAlloc_469_; 
v_reuseFailAlloc_469_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_469_, 0, v_a_463_);
v___x_468_ = v_reuseFailAlloc_469_;
goto v_reusejp_467_;
}
v_reusejp_467_:
{
return v___x_468_;
}
}
}
else
{
lean_object* v_a_471_; lean_object* v_fst_472_; lean_object* v_snd_473_; 
v_a_471_ = lean_ctor_get(v___x_462_, 0);
lean_inc(v_a_471_);
lean_dec_ref_known(v___x_462_, 1);
v_fst_472_ = lean_ctor_get(v_a_471_, 0);
lean_inc(v_fst_472_);
v_snd_473_ = lean_ctor_get(v_a_471_, 1);
lean_inc(v_snd_473_);
lean_dec(v_a_471_);
v___y_435_ = v_decay_457_;
v_beta_436_ = v_fst_472_;
v___y_437_ = v_snd_473_;
goto v___jp_434_;
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___boxed(lean_object* v_x_515_, lean_object* v_a_516_){
_start:
{
lean_object* v_res_517_; 
v_res_517_ = lp_TensorEngine_run(v_x_515_, v_a_516_);
lean_dec_ref(v_x_515_);
return v_res_517_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0(lean_object* v_dk_518_, lean_object* v_dv_519_, uint8_t v_erase_520_, lean_object* v_k_521_, lean_object* v_v_522_, lean_object* v_decay_523_, double v_beta_524_, lean_object* v_state_525_, lean_object* v_i_526_, lean_object* v_j_527_){
_start:
{
double v___x_528_; 
v___x_528_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___redArg(v_dk_518_, v_erase_520_, v_k_521_, v_v_522_, v_decay_523_, v_beta_524_, v_state_525_, v_i_526_, v_j_527_);
return v___x_528_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0___boxed(lean_object* v_dk_529_, lean_object* v_dv_530_, lean_object* v_erase_531_, lean_object* v_k_532_, lean_object* v_v_533_, lean_object* v_decay_534_, lean_object* v_beta_535_, lean_object* v_state_536_, lean_object* v_i_537_, lean_object* v_j_538_){
_start:
{
uint8_t v_erase_boxed_539_; double v_beta_boxed_540_; double v_res_541_; lean_object* v_r_542_; 
v_erase_boxed_539_ = lean_unbox(v_erase_531_);
v_beta_boxed_540_ = lean_unbox_float(v_beta_535_);
lean_dec_ref(v_beta_535_);
v_res_541_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___at___00TensorEngine_Ops_deltaRuleScan___at___00run_spec__0_spec__0(v_dk_529_, v_dv_530_, v_erase_boxed_539_, v_k_532_, v_v_533_, v_decay_534_, v_beta_boxed_540_, v_state_536_, v_i_537_, v_j_538_);
lean_dec(v_dv_530_);
v_r_542_ = lean_box_float(v_res_541_);
return v_r_542_;
}
}
LEAN_EXPORT lean_object* _lean_main(){
_start:
{
lean_object* v___x_545_; lean_object* v___x_546_; 
v___x_545_ = ((lean_object*)(lp_TensorEngine_main___closed__0));
v___x_546_ = lp_TensorEngine_PrimCheck_mainWith(v___x_545_);
return v___x_546_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_main___boxed(lean_object* v_a_547_){
_start:
{
lean_object* v_res_548_; 
v_res_548_ = _lean_main();
return v_res_548_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_PrimCheck_Parse(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops_Recurrence(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_PrimCheck_Recurrence(uint8_t builtin) {
lean_object * res;
if (_G_initialized) return lean_io_result_mk_ok(lean_box(0));
_G_initialized = true;
lean_initialize_runtime_module();
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_PrimCheck_Parse(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Ops_Recurrence(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
char ** lean_setup_args(int argc, char ** argv);
#if defined(WIN32) || defined(_WIN32)
#include <windows.h>
#endif
lean_object* run_main(int argc, char ** argv) {
    return _lean_main();
}
int main(int argc, char ** argv) {
#if defined(WIN32) || defined(_WIN32)
  SetErrorMode(SEM_FAILCRITICALERRORS);
  SetConsoleOutputCP(CP_UTF8);
#endif
  lean_object* res;
  argv = lean_setup_args(argc, argv);
  res = initialize_TensorEngine_PrimCheck_Recurrence(1 /* builtin */);
  lean_io_mark_end_initialization();
  if (lean_io_result_is_ok(res)) {
    lean_dec_ref(res);
    lean_init_task_manager();
    res = lean_run_main(&run_main, argc, argv);
  }
  lean_finalize_task_manager();
  if (lean_io_result_is_ok(res)) {
    int ret = 0;
    lean_dec_ref(res);
    return ret;
  } else {
    lean_io_result_show_error(res);
    lean_dec_ref(res);
    return 1;
  }
}
#ifdef __cplusplus
}
#endif
