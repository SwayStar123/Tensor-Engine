// Lean compiler output
// Module: TensorEngine.Rules.Claims.DeltaRuleBackwardBeta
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
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 25, .m_capacity = 25, .m_length = 24, .m_data = "delta_rule_backward_beta"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "q"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__1_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__3;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "k"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__4_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__5;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "v"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__6_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__7;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "g"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__8_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__9;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "key_sum"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__10_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__11;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "value_sum"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__12_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__13;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "memory_sum"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__14_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__15;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__17;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__18;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__19;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__21;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__22;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "beta"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__23 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__23_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__24_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__24;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__25;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__26_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__26;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__27_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__27;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__28_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__28;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__29_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__29;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__30_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__30;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__31_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__31;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__32_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__32;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__33_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__33;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__34_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__34;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__35_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__35;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__36_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__36;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__37_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__37;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__38_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__38;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__39_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__39;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__40_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__40;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA;
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2(void){
_start:
{
lean_object* v___x_3_; lean_object* v___x_4_; 
v___x_3_ = lean_unsigned_to_nat(1u);
v___x_4_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_3_);
return v___x_4_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__3(void){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; 
v___x_5_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2);
v___x_6_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__1));
v___x_7_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_7_, 0, v___x_6_);
lean_ctor_set(v___x_7_, 1, v___x_5_);
return v___x_7_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__5(void){
_start:
{
lean_object* v___x_9_; lean_object* v___x_10_; lean_object* v___x_11_; 
v___x_9_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2);
v___x_10_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__4));
v___x_11_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_11_, 0, v___x_10_);
lean_ctor_set(v___x_11_, 1, v___x_9_);
return v___x_11_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__7(void){
_start:
{
lean_object* v___x_13_; lean_object* v___x_14_; lean_object* v___x_15_; 
v___x_13_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2);
v___x_14_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__6));
v___x_15_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_15_, 0, v___x_14_);
lean_ctor_set(v___x_15_, 1, v___x_13_);
return v___x_15_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__9(void){
_start:
{
lean_object* v___x_17_; lean_object* v___x_18_; lean_object* v___x_19_; 
v___x_17_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2);
v___x_18_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__8));
v___x_19_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_19_, 0, v___x_18_);
lean_ctor_set(v___x_19_, 1, v___x_17_);
return v___x_19_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__11(void){
_start:
{
lean_object* v___x_21_; lean_object* v___x_22_; lean_object* v___x_23_; 
v___x_21_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2);
v___x_22_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__10));
v___x_23_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_23_, 0, v___x_22_);
lean_ctor_set(v___x_23_, 1, v___x_21_);
return v___x_23_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__13(void){
_start:
{
lean_object* v___x_25_; lean_object* v___x_26_; lean_object* v___x_27_; 
v___x_25_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2);
v___x_26_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__12));
v___x_27_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_27_, 0, v___x_26_);
lean_ctor_set(v___x_27_, 1, v___x_25_);
return v___x_27_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__15(void){
_start:
{
lean_object* v___x_29_; lean_object* v___x_30_; lean_object* v___x_31_; 
v___x_29_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2);
v___x_30_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__14));
v___x_31_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_31_, 0, v___x_30_);
lean_ctor_set(v___x_31_, 1, v___x_29_);
return v___x_31_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__16(void){
_start:
{
lean_object* v___x_32_; lean_object* v___x_33_; lean_object* v___x_34_; 
v___x_32_ = lean_box(0);
v___x_33_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__15, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__15);
v___x_34_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_34_, 0, v___x_33_);
lean_ctor_set(v___x_34_, 1, v___x_32_);
return v___x_34_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__17(void){
_start:
{
lean_object* v___x_35_; lean_object* v___x_36_; lean_object* v___x_37_; 
v___x_35_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__16, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__16);
v___x_36_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__13, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__13);
v___x_37_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_37_, 0, v___x_36_);
lean_ctor_set(v___x_37_, 1, v___x_35_);
return v___x_37_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__18(void){
_start:
{
lean_object* v___x_38_; lean_object* v___x_39_; lean_object* v___x_40_; 
v___x_38_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__17, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__17_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__17);
v___x_39_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__11, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__11);
v___x_40_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_40_, 0, v___x_39_);
lean_ctor_set(v___x_40_, 1, v___x_38_);
return v___x_40_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__19(void){
_start:
{
lean_object* v___x_41_; lean_object* v___x_42_; lean_object* v___x_43_; 
v___x_41_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__18, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__18_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__18);
v___x_42_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__9, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__9);
v___x_43_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_43_, 0, v___x_42_);
lean_ctor_set(v___x_43_, 1, v___x_41_);
return v___x_43_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__20(void){
_start:
{
lean_object* v___x_44_; lean_object* v___x_45_; lean_object* v___x_46_; 
v___x_44_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__19, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__19_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__19);
v___x_45_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__7, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__7);
v___x_46_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_46_, 0, v___x_45_);
lean_ctor_set(v___x_46_, 1, v___x_44_);
return v___x_46_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__21(void){
_start:
{
lean_object* v___x_47_; lean_object* v___x_48_; lean_object* v___x_49_; 
v___x_47_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__20, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__20);
v___x_48_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__5, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__5);
v___x_49_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_49_, 0, v___x_48_);
lean_ctor_set(v___x_49_, 1, v___x_47_);
return v___x_49_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__22(void){
_start:
{
lean_object* v___x_50_; lean_object* v___x_51_; lean_object* v___x_52_; 
v___x_50_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__21, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__21);
v___x_51_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__3, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__3);
v___x_52_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_52_, 0, v___x_51_);
lean_ctor_set(v___x_52_, 1, v___x_50_);
return v___x_52_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__24(void){
_start:
{
lean_object* v___x_54_; lean_object* v___x_55_; lean_object* v___x_56_; 
v___x_54_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__2);
v___x_55_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__23));
v___x_56_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_56_, 0, v___x_55_);
lean_ctor_set(v___x_56_, 1, v___x_54_);
return v___x_56_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__25(void){
_start:
{
lean_object* v___x_57_; lean_object* v___x_58_; 
v___x_57_ = lean_unsigned_to_nat(3u);
v___x_58_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_57_);
return v___x_58_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__26(void){
_start:
{
lean_object* v___x_59_; lean_object* v___x_60_; lean_object* v___x_61_; 
v___x_59_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__25, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__25_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__25);
v___x_60_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__4));
v___x_61_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_61_, 0, v___x_60_);
lean_ctor_set(v___x_61_, 1, v___x_59_);
return v___x_61_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__27(void){
_start:
{
lean_object* v___x_62_; lean_object* v___x_63_; 
v___x_62_ = lean_unsigned_to_nat(2u);
v___x_63_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_62_);
return v___x_63_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__28(void){
_start:
{
lean_object* v___x_64_; lean_object* v___x_65_; lean_object* v___x_66_; 
v___x_64_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__27, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__27_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__27);
v___x_65_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__10));
v___x_66_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_66_, 0, v___x_65_);
lean_ctor_set(v___x_66_, 1, v___x_64_);
return v___x_66_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__29(void){
_start:
{
lean_object* v___x_67_; lean_object* v___x_68_; lean_object* v___x_69_; 
v___x_67_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__27, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__27_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__27);
v___x_68_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__14));
v___x_69_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_69_, 0, v___x_68_);
lean_ctor_set(v___x_69_, 1, v___x_67_);
return v___x_69_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__30(void){
_start:
{
lean_object* v___x_70_; lean_object* v___x_71_; lean_object* v___x_72_; 
v___x_70_ = lean_box(0);
v___x_71_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__29, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__29_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__29);
v___x_72_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_72_, 0, v___x_71_);
lean_ctor_set(v___x_72_, 1, v___x_70_);
return v___x_72_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__31(void){
_start:
{
lean_object* v___x_73_; lean_object* v___x_74_; lean_object* v___x_75_; 
v___x_73_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__30, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__30_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__30);
v___x_74_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__13, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__13);
v___x_75_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_75_, 0, v___x_74_);
lean_ctor_set(v___x_75_, 1, v___x_73_);
return v___x_75_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__32(void){
_start:
{
lean_object* v___x_76_; lean_object* v___x_77_; lean_object* v___x_78_; 
v___x_76_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__31, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__31_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__31);
v___x_77_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__28, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__28_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__28);
v___x_78_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_78_, 0, v___x_77_);
lean_ctor_set(v___x_78_, 1, v___x_76_);
return v___x_78_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__33(void){
_start:
{
lean_object* v___x_79_; lean_object* v___x_80_; lean_object* v___x_81_; 
v___x_79_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__32, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__32_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__32);
v___x_80_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__9, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__9);
v___x_81_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_81_, 0, v___x_80_);
lean_ctor_set(v___x_81_, 1, v___x_79_);
return v___x_81_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__34(void){
_start:
{
lean_object* v___x_82_; lean_object* v___x_83_; lean_object* v___x_84_; 
v___x_82_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__33, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__33_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__33);
v___x_83_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__7, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__7);
v___x_84_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_84_, 0, v___x_83_);
lean_ctor_set(v___x_84_, 1, v___x_82_);
return v___x_84_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__35(void){
_start:
{
lean_object* v___x_85_; lean_object* v___x_86_; lean_object* v___x_87_; 
v___x_85_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__34, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__34_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__34);
v___x_86_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__26, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__26_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__26);
v___x_87_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_87_, 0, v___x_86_);
lean_ctor_set(v___x_87_, 1, v___x_85_);
return v___x_87_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__36(void){
_start:
{
lean_object* v___x_88_; lean_object* v___x_89_; lean_object* v___x_90_; 
v___x_88_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__35, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__35_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__35);
v___x_89_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__3, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__3);
v___x_90_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_90_, 0, v___x_89_);
lean_ctor_set(v___x_90_, 1, v___x_88_);
return v___x_90_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__37(void){
_start:
{
lean_object* v___x_91_; lean_object* v___x_92_; lean_object* v___x_93_; 
v___x_91_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__36, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__36_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__36);
v___x_92_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__24, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__24_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__24);
v___x_93_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_93_, 0, v___x_92_);
lean_ctor_set(v___x_93_, 1, v___x_91_);
return v___x_93_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__38(void){
_start:
{
lean_object* v___x_94_; lean_object* v___x_95_; lean_object* v___x_96_; 
v___x_94_ = lean_box(0);
v___x_95_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__37, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__37_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__37);
v___x_96_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_96_, 0, v___x_95_);
lean_ctor_set(v___x_96_, 1, v___x_94_);
return v___x_96_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__39(void){
_start:
{
lean_object* v___x_97_; lean_object* v___x_98_; lean_object* v___x_99_; 
v___x_97_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__38, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__38_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__38);
v___x_98_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__22, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__22_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__22);
v___x_99_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_99_, 0, v___x_98_);
lean_ctor_set(v___x_99_, 1, v___x_97_);
return v___x_99_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__40(void){
_start:
{
lean_object* v___x_100_; lean_object* v___x_101_; lean_object* v___x_102_; lean_object* v___x_103_; 
v___x_100_ = lean_box(0);
v___x_101_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__39, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__39_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__39);
v___x_102_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__0));
v___x_103_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_103_, 0, v___x_102_);
lean_ctor_set(v___x_103_, 1, v___x_101_);
lean_ctor_set(v___x_103_, 2, v___x_100_);
return v___x_103_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA(void){
_start:
{
lean_object* v___x_104_; 
v___x_104_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__40, &lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__40_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA___closed__40);
return v___x_104_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claim(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_DeltaRuleBackwardBeta(uint8_t builtin) {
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
lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA = _init_lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
