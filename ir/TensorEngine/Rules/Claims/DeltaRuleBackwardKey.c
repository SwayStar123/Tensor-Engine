// Lean compiler output
// Module: TensorEngine.Rules.Claims.DeltaRuleBackwardKey
// Imports: public import Init public meta import Init public import TensorEngine.Rules.Claim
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
lean_object* l_Nat_cast___at___00Dyadic_toRat_spec__0(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 24, .m_capacity = 24, .m_length = 23, .m_data = "delta_rule_backward_key"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "beta"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__1_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__3;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "q"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__4_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__5;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "v"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__6_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__7;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "g"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__8_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__9;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "value_sum"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__10_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__11;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "memory_sum"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__12_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__13;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__14;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__15;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__17;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__18;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__19;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__21;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "k"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__22 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__22_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__23;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "key_sum"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__24 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__24_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__25;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__26_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__26;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__27_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__27;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__28_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__28;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__29_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__29;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__30_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__30;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__31_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__31;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__32_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__32;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__33_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__33;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__34_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__34;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__35_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__35;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__36_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__36;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__37_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__37;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY;
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__2(void){
_start:
{
lean_object* v___x_3_; lean_object* v___x_4_; 
v___x_3_ = lean_unsigned_to_nat(1u);
v___x_4_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_3_);
return v___x_4_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__3(void){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; 
v___x_5_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__2);
v___x_6_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__1));
v___x_7_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_7_, 0, v___x_6_);
lean_ctor_set(v___x_7_, 1, v___x_5_);
return v___x_7_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__5(void){
_start:
{
lean_object* v___x_9_; lean_object* v___x_10_; lean_object* v___x_11_; 
v___x_9_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__2);
v___x_10_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__4));
v___x_11_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_11_, 0, v___x_10_);
lean_ctor_set(v___x_11_, 1, v___x_9_);
return v___x_11_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__7(void){
_start:
{
lean_object* v___x_13_; lean_object* v___x_14_; lean_object* v___x_15_; 
v___x_13_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__2);
v___x_14_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__6));
v___x_15_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_15_, 0, v___x_14_);
lean_ctor_set(v___x_15_, 1, v___x_13_);
return v___x_15_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__9(void){
_start:
{
lean_object* v___x_17_; lean_object* v___x_18_; lean_object* v___x_19_; 
v___x_17_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__2);
v___x_18_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__8));
v___x_19_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_19_, 0, v___x_18_);
lean_ctor_set(v___x_19_, 1, v___x_17_);
return v___x_19_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__11(void){
_start:
{
lean_object* v___x_21_; lean_object* v___x_22_; lean_object* v___x_23_; 
v___x_21_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__2);
v___x_22_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__10));
v___x_23_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_23_, 0, v___x_22_);
lean_ctor_set(v___x_23_, 1, v___x_21_);
return v___x_23_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__13(void){
_start:
{
lean_object* v___x_25_; lean_object* v___x_26_; lean_object* v___x_27_; 
v___x_25_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__2);
v___x_26_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__12));
v___x_27_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_27_, 0, v___x_26_);
lean_ctor_set(v___x_27_, 1, v___x_25_);
return v___x_27_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__14(void){
_start:
{
lean_object* v___x_28_; lean_object* v___x_29_; lean_object* v___x_30_; 
v___x_28_ = lean_box(0);
v___x_29_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__13, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__13);
v___x_30_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_30_, 0, v___x_29_);
lean_ctor_set(v___x_30_, 1, v___x_28_);
return v___x_30_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__15(void){
_start:
{
lean_object* v___x_31_; lean_object* v___x_32_; lean_object* v___x_33_; 
v___x_31_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__14, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__14);
v___x_32_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__11, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__11);
v___x_33_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_33_, 0, v___x_32_);
lean_ctor_set(v___x_33_, 1, v___x_31_);
return v___x_33_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__16(void){
_start:
{
lean_object* v___x_34_; lean_object* v___x_35_; lean_object* v___x_36_; 
v___x_34_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__15, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__15);
v___x_35_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__9, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__9);
v___x_36_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_36_, 0, v___x_35_);
lean_ctor_set(v___x_36_, 1, v___x_34_);
return v___x_36_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__17(void){
_start:
{
lean_object* v___x_37_; lean_object* v___x_38_; lean_object* v___x_39_; 
v___x_37_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__16, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__16);
v___x_38_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__7, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__7);
v___x_39_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_39_, 0, v___x_38_);
lean_ctor_set(v___x_39_, 1, v___x_37_);
return v___x_39_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__18(void){
_start:
{
lean_object* v___x_40_; lean_object* v___x_41_; lean_object* v___x_42_; 
v___x_40_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__17, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__17_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__17);
v___x_41_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__5, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__5);
v___x_42_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_42_, 0, v___x_41_);
lean_ctor_set(v___x_42_, 1, v___x_40_);
return v___x_42_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__19(void){
_start:
{
lean_object* v___x_43_; lean_object* v___x_44_; lean_object* v___x_45_; 
v___x_43_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__18, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__18_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__18);
v___x_44_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__3, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__3);
v___x_45_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_45_, 0, v___x_44_);
lean_ctor_set(v___x_45_, 1, v___x_43_);
return v___x_45_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__20(void){
_start:
{
lean_object* v___x_46_; lean_object* v___x_47_; 
v___x_46_ = lean_unsigned_to_nat(2u);
v___x_47_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_46_);
return v___x_47_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__21(void){
_start:
{
lean_object* v___x_48_; lean_object* v___x_49_; lean_object* v___x_50_; 
v___x_48_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__20, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__20);
v___x_49_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__1));
v___x_50_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_50_, 0, v___x_49_);
lean_ctor_set(v___x_50_, 1, v___x_48_);
return v___x_50_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__23(void){
_start:
{
lean_object* v___x_52_; lean_object* v___x_53_; lean_object* v___x_54_; 
v___x_52_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__20, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__20);
v___x_53_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__22));
v___x_54_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_54_, 0, v___x_53_);
lean_ctor_set(v___x_54_, 1, v___x_52_);
return v___x_54_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__25(void){
_start:
{
lean_object* v___x_56_; lean_object* v___x_57_; lean_object* v___x_58_; 
v___x_56_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__2);
v___x_57_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__24));
v___x_58_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_58_, 0, v___x_57_);
lean_ctor_set(v___x_58_, 1, v___x_56_);
return v___x_58_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__26(void){
_start:
{
lean_object* v___x_59_; lean_object* v___x_60_; lean_object* v___x_61_; 
v___x_59_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__20, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__20);
v___x_60_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__12));
v___x_61_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_61_, 0, v___x_60_);
lean_ctor_set(v___x_61_, 1, v___x_59_);
return v___x_61_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__27(void){
_start:
{
lean_object* v___x_62_; lean_object* v___x_63_; lean_object* v___x_64_; 
v___x_62_ = lean_box(0);
v___x_63_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__26, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__26_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__26);
v___x_64_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_64_, 0, v___x_63_);
lean_ctor_set(v___x_64_, 1, v___x_62_);
return v___x_64_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__28(void){
_start:
{
lean_object* v___x_65_; lean_object* v___x_66_; lean_object* v___x_67_; 
v___x_65_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__27, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__27_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__27);
v___x_66_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__25, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__25_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__25);
v___x_67_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_67_, 0, v___x_66_);
lean_ctor_set(v___x_67_, 1, v___x_65_);
return v___x_67_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__29(void){
_start:
{
lean_object* v___x_68_; lean_object* v___x_69_; lean_object* v___x_70_; 
v___x_68_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__28, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__28_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__28);
v___x_69_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__11, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__11);
v___x_70_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_70_, 0, v___x_69_);
lean_ctor_set(v___x_70_, 1, v___x_68_);
return v___x_70_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__30(void){
_start:
{
lean_object* v___x_71_; lean_object* v___x_72_; lean_object* v___x_73_; 
v___x_71_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__29, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__29_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__29);
v___x_72_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__9, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__9);
v___x_73_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_73_, 0, v___x_72_);
lean_ctor_set(v___x_73_, 1, v___x_71_);
return v___x_73_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__31(void){
_start:
{
lean_object* v___x_74_; lean_object* v___x_75_; lean_object* v___x_76_; 
v___x_74_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__30, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__30_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__30);
v___x_75_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__7, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__7);
v___x_76_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_76_, 0, v___x_75_);
lean_ctor_set(v___x_76_, 1, v___x_74_);
return v___x_76_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__32(void){
_start:
{
lean_object* v___x_77_; lean_object* v___x_78_; lean_object* v___x_79_; 
v___x_77_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__31, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__31_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__31);
v___x_78_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__23, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__23_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__23);
v___x_79_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_79_, 0, v___x_78_);
lean_ctor_set(v___x_79_, 1, v___x_77_);
return v___x_79_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__33(void){
_start:
{
lean_object* v___x_80_; lean_object* v___x_81_; lean_object* v___x_82_; 
v___x_80_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__32, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__32_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__32);
v___x_81_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__5, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__5);
v___x_82_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_82_, 0, v___x_81_);
lean_ctor_set(v___x_82_, 1, v___x_80_);
return v___x_82_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__34(void){
_start:
{
lean_object* v___x_83_; lean_object* v___x_84_; lean_object* v___x_85_; 
v___x_83_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__33, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__33_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__33);
v___x_84_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__21, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__21);
v___x_85_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_85_, 0, v___x_84_);
lean_ctor_set(v___x_85_, 1, v___x_83_);
return v___x_85_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__35(void){
_start:
{
lean_object* v___x_86_; lean_object* v___x_87_; lean_object* v___x_88_; 
v___x_86_ = lean_box(0);
v___x_87_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__34, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__34_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__34);
v___x_88_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_88_, 0, v___x_87_);
lean_ctor_set(v___x_88_, 1, v___x_86_);
return v___x_88_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__36(void){
_start:
{
lean_object* v___x_89_; lean_object* v___x_90_; lean_object* v___x_91_; 
v___x_89_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__35, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__35_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__35);
v___x_90_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__19, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__19_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__19);
v___x_91_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_91_, 0, v___x_90_);
lean_ctor_set(v___x_91_, 1, v___x_89_);
return v___x_91_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__37(void){
_start:
{
lean_object* v___x_92_; lean_object* v___x_93_; lean_object* v___x_94_; lean_object* v___x_95_; 
v___x_92_ = lean_box(0);
v___x_93_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__36, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__36_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__36);
v___x_94_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__0));
v___x_95_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_95_, 0, v___x_94_);
lean_ctor_set(v___x_95_, 1, v___x_93_);
lean_ctor_set(v___x_95_, 2, v___x_92_);
return v___x_95_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY(void){
_start:
{
lean_object* v___x_96_; 
v___x_96_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__37, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__37_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY___closed__37);
return v___x_96_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claim(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_DeltaRuleBackwardKey(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Rules_Claim(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY = _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
