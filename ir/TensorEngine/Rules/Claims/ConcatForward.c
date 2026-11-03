// Lean compiler output
// Module: TensorEngine.Rules.Claims.ConcatForward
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
lean_object* l_Rat_neg(lean_object*);
lean_object* l_Rat_div(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "concat_forward"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "a"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__1_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__3;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "size_a"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__4_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__5;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__6;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__7;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "total"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__8_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__11;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__12;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__13;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__14;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "b"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__15_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__16;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "size_b"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__17_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__18;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__19;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__21;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__22;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__23;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD;
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__2(void){
_start:
{
lean_object* v___x_3_; lean_object* v___x_4_; 
v___x_3_ = lean_unsigned_to_nat(1u);
v___x_4_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_3_);
return v___x_4_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__3(void){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; 
v___x_5_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__2);
v___x_6_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__1));
v___x_7_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_7_, 0, v___x_6_);
lean_ctor_set(v___x_7_, 1, v___x_5_);
return v___x_7_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__5(void){
_start:
{
lean_object* v___x_9_; lean_object* v___x_10_; 
v___x_9_ = lean_unsigned_to_nat(2u);
v___x_10_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_9_);
return v___x_10_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__6(void){
_start:
{
lean_object* v___x_11_; lean_object* v___x_12_; lean_object* v___x_13_; 
v___x_11_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__5, &lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__5);
v___x_12_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__2);
v___x_13_ = l_Rat_div(v___x_12_, v___x_11_);
return v___x_13_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__7(void){
_start:
{
lean_object* v___x_14_; lean_object* v___x_15_; lean_object* v___x_16_; 
v___x_14_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__6, &lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__6);
v___x_15_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__4));
v___x_16_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_16_, 0, v___x_15_);
lean_ctor_set(v___x_16_, 1, v___x_14_);
return v___x_16_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__9(void){
_start:
{
lean_object* v___x_18_; lean_object* v___x_19_; 
v___x_18_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__2);
v___x_19_ = l_Rat_neg(v___x_18_);
return v___x_19_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__10(void){
_start:
{
lean_object* v___x_20_; lean_object* v___x_21_; lean_object* v___x_22_; 
v___x_20_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__5, &lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__5);
v___x_21_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__9, &lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__9);
v___x_22_ = l_Rat_div(v___x_21_, v___x_20_);
return v___x_22_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__11(void){
_start:
{
lean_object* v___x_23_; lean_object* v___x_24_; lean_object* v___x_25_; 
v___x_23_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__10, &lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__10);
v___x_24_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__8));
v___x_25_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_25_, 0, v___x_24_);
lean_ctor_set(v___x_25_, 1, v___x_23_);
return v___x_25_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__12(void){
_start:
{
lean_object* v___x_26_; lean_object* v___x_27_; lean_object* v___x_28_; 
v___x_26_ = lean_box(0);
v___x_27_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__11, &lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__11);
v___x_28_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_28_, 0, v___x_27_);
lean_ctor_set(v___x_28_, 1, v___x_26_);
return v___x_28_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__13(void){
_start:
{
lean_object* v___x_29_; lean_object* v___x_30_; lean_object* v___x_31_; 
v___x_29_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__12, &lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__12);
v___x_30_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__7, &lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__7);
v___x_31_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_31_, 0, v___x_30_);
lean_ctor_set(v___x_31_, 1, v___x_29_);
return v___x_31_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__14(void){
_start:
{
lean_object* v___x_32_; lean_object* v___x_33_; lean_object* v___x_34_; 
v___x_32_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__13, &lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__13);
v___x_33_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__3, &lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__3);
v___x_34_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_34_, 0, v___x_33_);
lean_ctor_set(v___x_34_, 1, v___x_32_);
return v___x_34_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__16(void){
_start:
{
lean_object* v___x_36_; lean_object* v___x_37_; lean_object* v___x_38_; 
v___x_36_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__2);
v___x_37_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__15));
v___x_38_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_38_, 0, v___x_37_);
lean_ctor_set(v___x_38_, 1, v___x_36_);
return v___x_38_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__18(void){
_start:
{
lean_object* v___x_40_; lean_object* v___x_41_; lean_object* v___x_42_; 
v___x_40_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__6, &lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__6);
v___x_41_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__17));
v___x_42_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_42_, 0, v___x_41_);
lean_ctor_set(v___x_42_, 1, v___x_40_);
return v___x_42_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__19(void){
_start:
{
lean_object* v___x_43_; lean_object* v___x_44_; lean_object* v___x_45_; 
v___x_43_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__12, &lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__12);
v___x_44_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__18, &lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__18_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__18);
v___x_45_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_45_, 0, v___x_44_);
lean_ctor_set(v___x_45_, 1, v___x_43_);
return v___x_45_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__20(void){
_start:
{
lean_object* v___x_46_; lean_object* v___x_47_; lean_object* v___x_48_; 
v___x_46_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__19, &lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__19_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__19);
v___x_47_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__16, &lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__16);
v___x_48_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_48_, 0, v___x_47_);
lean_ctor_set(v___x_48_, 1, v___x_46_);
return v___x_48_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__21(void){
_start:
{
lean_object* v___x_49_; lean_object* v___x_50_; lean_object* v___x_51_; 
v___x_49_ = lean_box(0);
v___x_50_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__20, &lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__20);
v___x_51_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_51_, 0, v___x_50_);
lean_ctor_set(v___x_51_, 1, v___x_49_);
return v___x_51_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__22(void){
_start:
{
lean_object* v___x_52_; lean_object* v___x_53_; lean_object* v___x_54_; 
v___x_52_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__21, &lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__21);
v___x_53_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__14, &lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__14);
v___x_54_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_54_, 0, v___x_53_);
lean_ctor_set(v___x_54_, 1, v___x_52_);
return v___x_54_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__23(void){
_start:
{
lean_object* v___x_55_; lean_object* v___x_56_; lean_object* v___x_57_; lean_object* v___x_58_; 
v___x_55_ = lean_box(0);
v___x_56_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__22, &lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__22_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__22);
v___x_57_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__0));
v___x_58_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_58_, 0, v___x_57_);
lean_ctor_set(v___x_58_, 1, v___x_56_);
lean_ctor_set(v___x_58_, 2, v___x_55_);
return v___x_58_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD(void){
_start:
{
lean_object* v___x_59_; 
v___x_59_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__23, &lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__23_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD___closed__23);
return v___x_59_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claim(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ConcatForward(uint8_t builtin) {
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
lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD = _init_lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
