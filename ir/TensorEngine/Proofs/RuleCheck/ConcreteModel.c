// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.ConcreteModel
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.SweepConv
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
lean_object* l_Lean_Name_mkStr4(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_mkAtom(lean_object*);
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* lean_array_push(lean_object*, lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
lean_object* l_Lean_Name_mkStr1(lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ConcreteModel_0__TensorEngine_Rules_chParam_match__1_splitter___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ConcreteModel_0__TensorEngine_Rules_chParam_match__1_splitter___redArg___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ConcreteModel_0__TensorEngine_Rules_chParam_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ConcreteModel_0__TensorEngine_Rules_chParam_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Lean"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Parser"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Tactic"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "tacticSeq"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__4_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__4_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__4_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__4_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__4_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__4_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__3_value),LEAN_SCALAR_PTR_LITERAL(212, 140, 85, 215, 241, 69, 7, 118)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__4_value;
static const lean_array_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 19, .m_capacity = 19, .m_length = 18, .m_data = "tacticSeq1Indented"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__7_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__7_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__7_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__7_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__7_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__7_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__6_value),LEAN_SCALAR_PTR_LITERAL(223, 90, 160, 238, 133, 180, 23, 239)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__7_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "null"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__8_value),LEAN_SCALAR_PTR_LITERAL(24, 58, 49, 223, 146, 207, 197, 136)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__9_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "tacticRfl"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__11_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__11_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__11_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__11_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__11_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__11_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__10_value),LEAN_SCALAR_PTR_LITERAL(201, 188, 173, 198, 169, 252, 183, 45)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__11_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "rfl"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__12_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__13;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__14;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__15;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__17;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__18;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__19;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__21;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1;
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ConcreteModel_0__TensorEngine_Rules_chParam_match__1_splitter___redArg___closed__0(void){
_start:
{
lean_object* v___x_1_; lean_object* v___x_2_; lean_object* v___x_3_; 
v___x_1_ = lean_unsigned_to_nat(3u);
v___x_2_ = lean_unsigned_to_nat(0u);
v___x_3_ = lean_nat_mod(v___x_2_, v___x_1_);
return v___x_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ConcreteModel_0__TensorEngine_Rules_chParam_match__1_splitter___redArg(lean_object* v_x_4_, lean_object* v_h__1_5_, lean_object* v_h__2_6_){
_start:
{
lean_object* v___x_7_; uint8_t v___x_8_; 
v___x_7_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ConcreteModel_0__TensorEngine_Rules_chParam_match__1_splitter___redArg___closed__0, &lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ConcreteModel_0__TensorEngine_Rules_chParam_match__1_splitter___redArg___closed__0_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ConcreteModel_0__TensorEngine_Rules_chParam_match__1_splitter___redArg___closed__0);
v___x_8_ = lean_nat_dec_eq(v_x_4_, v___x_7_);
if (v___x_8_ == 0)
{
lean_object* v___x_9_; 
lean_dec(v_h__1_5_);
v___x_9_ = lean_apply_2(v_h__2_6_, v_x_4_, lean_box(0));
return v___x_9_;
}
else
{
lean_object* v___x_10_; lean_object* v___x_11_; 
lean_dec(v_h__2_6_);
lean_dec(v_x_4_);
v___x_10_ = lean_box(0);
v___x_11_ = lean_apply_1(v_h__1_5_, v___x_10_);
return v___x_11_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ConcreteModel_0__TensorEngine_Rules_chParam_match__1_splitter(lean_object* v_motive_12_, lean_object* v_x_13_, lean_object* v_h__1_14_, lean_object* v_h__2_15_){
_start:
{
lean_object* v___x_16_; uint8_t v___x_17_; 
v___x_16_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ConcreteModel_0__TensorEngine_Rules_chParam_match__1_splitter___redArg___closed__0, &lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ConcreteModel_0__TensorEngine_Rules_chParam_match__1_splitter___redArg___closed__0_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ConcreteModel_0__TensorEngine_Rules_chParam_match__1_splitter___redArg___closed__0);
v___x_17_ = lean_nat_dec_eq(v_x_13_, v___x_16_);
if (v___x_17_ == 0)
{
lean_object* v___x_18_; 
lean_dec(v_h__1_14_);
v___x_18_ = lean_apply_2(v_h__2_15_, v_x_13_, lean_box(0));
return v___x_18_;
}
else
{
lean_object* v___x_19_; lean_object* v___x_20_; 
lean_dec(v_h__2_15_);
lean_dec(v_x_13_);
v___x_19_ = lean_box(0);
v___x_20_ = lean_apply_1(v_h__1_14_, v___x_19_);
return v___x_20_;
}
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__13(void){
_start:
{
lean_object* v___x_48_; lean_object* v___x_49_; 
v___x_48_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__12));
v___x_49_ = l_Lean_mkAtom(v___x_48_);
return v___x_49_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__14(void){
_start:
{
lean_object* v___x_50_; lean_object* v___x_51_; lean_object* v___x_52_; 
v___x_50_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__13, &lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__13);
v___x_51_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__5));
v___x_52_ = lean_array_push(v___x_51_, v___x_50_);
return v___x_52_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__15(void){
_start:
{
lean_object* v___x_53_; lean_object* v___x_54_; lean_object* v___x_55_; lean_object* v___x_56_; 
v___x_53_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__14, &lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__14);
v___x_54_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__11));
v___x_55_ = lean_box(2);
v___x_56_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_56_, 0, v___x_55_);
lean_ctor_set(v___x_56_, 1, v___x_54_);
lean_ctor_set(v___x_56_, 2, v___x_53_);
return v___x_56_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__16(void){
_start:
{
lean_object* v___x_57_; lean_object* v___x_58_; lean_object* v___x_59_; 
v___x_57_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__15, &lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__15);
v___x_58_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__5));
v___x_59_ = lean_array_push(v___x_58_, v___x_57_);
return v___x_59_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__17(void){
_start:
{
lean_object* v___x_60_; lean_object* v___x_61_; lean_object* v___x_62_; lean_object* v___x_63_; 
v___x_60_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__16, &lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__16);
v___x_61_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__9));
v___x_62_ = lean_box(2);
v___x_63_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_63_, 0, v___x_62_);
lean_ctor_set(v___x_63_, 1, v___x_61_);
lean_ctor_set(v___x_63_, 2, v___x_60_);
return v___x_63_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__18(void){
_start:
{
lean_object* v___x_64_; lean_object* v___x_65_; lean_object* v___x_66_; 
v___x_64_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__17, &lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__17_once, _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__17);
v___x_65_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__5));
v___x_66_ = lean_array_push(v___x_65_, v___x_64_);
return v___x_66_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__19(void){
_start:
{
lean_object* v___x_67_; lean_object* v___x_68_; lean_object* v___x_69_; lean_object* v___x_70_; 
v___x_67_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__18, &lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__18_once, _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__18);
v___x_68_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__7));
v___x_69_ = lean_box(2);
v___x_70_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_70_, 0, v___x_69_);
lean_ctor_set(v___x_70_, 1, v___x_68_);
lean_ctor_set(v___x_70_, 2, v___x_67_);
return v___x_70_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__20(void){
_start:
{
lean_object* v___x_71_; lean_object* v___x_72_; lean_object* v___x_73_; 
v___x_71_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__19, &lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__19_once, _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__19);
v___x_72_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__5));
v___x_73_ = lean_array_push(v___x_72_, v___x_71_);
return v___x_73_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__21(void){
_start:
{
lean_object* v___x_74_; lean_object* v___x_75_; lean_object* v___x_76_; lean_object* v___x_77_; 
v___x_74_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__20, &lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__20);
v___x_75_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__4));
v___x_76_ = lean_box(2);
v___x_77_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_77_, 0, v___x_76_);
lean_ctor_set(v___x_77_, 1, v___x_75_);
lean_ctor_set(v___x_77_, 2, v___x_74_);
return v___x_77_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1(void){
_start:
{
lean_object* v___x_78_; 
v___x_78_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__21, &lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1___closed__21);
return v___x_78_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_SweepConv(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ConcreteModel(uint8_t builtin) {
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
lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1 = _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_nodeHyp__relu___auto__1);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
