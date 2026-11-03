// Lean compiler output
// Module: TensorEngine.Rules.Claims.ActLipschitz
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
lean_object* l_Rat_div(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "act_lipschitz"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "dx"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__1_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__5;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "relu"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__6_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__7;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "tanh"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__8_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__9;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "sigmoid"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__10_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__11;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__12;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__13;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "silu"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__14_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__15;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__17;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__18;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "gelu"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__19_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__21;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__22;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__23;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__24_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__24;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__25;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__26_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__26;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__27_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__27;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__28_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__28;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ;
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__2(void){
_start:
{
lean_object* v___x_3_; lean_object* v___x_4_; 
v___x_3_ = lean_unsigned_to_nat(1u);
v___x_4_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_3_);
return v___x_4_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__3(void){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; 
v___x_5_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__2);
v___x_6_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__1));
v___x_7_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_7_, 0, v___x_6_);
lean_ctor_set(v___x_7_, 1, v___x_5_);
return v___x_7_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__4(void){
_start:
{
lean_object* v___x_8_; lean_object* v___x_9_; lean_object* v___x_10_; 
v___x_8_ = lean_box(0);
v___x_9_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__3, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__3);
v___x_10_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_10_, 0, v___x_9_);
lean_ctor_set(v___x_10_, 1, v___x_8_);
return v___x_10_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__5(void){
_start:
{
lean_object* v___x_11_; lean_object* v___x_12_; lean_object* v___x_13_; 
v___x_11_ = lean_box(0);
v___x_12_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__4, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__4);
v___x_13_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_13_, 0, v___x_12_);
lean_ctor_set(v___x_13_, 1, v___x_11_);
return v___x_13_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__7(void){
_start:
{
lean_object* v___x_15_; lean_object* v___x_16_; lean_object* v___x_17_; 
v___x_15_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__2);
v___x_16_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__6));
v___x_17_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_17_, 0, v___x_16_);
lean_ctor_set(v___x_17_, 1, v___x_15_);
return v___x_17_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__9(void){
_start:
{
lean_object* v___x_19_; lean_object* v___x_20_; lean_object* v___x_21_; 
v___x_19_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__2);
v___x_20_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__8));
v___x_21_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_21_, 0, v___x_20_);
lean_ctor_set(v___x_21_, 1, v___x_19_);
return v___x_21_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__11(void){
_start:
{
lean_object* v___x_23_; lean_object* v___x_24_; 
v___x_23_ = lean_unsigned_to_nat(4u);
v___x_24_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_23_);
return v___x_24_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__12(void){
_start:
{
lean_object* v___x_25_; lean_object* v___x_26_; lean_object* v___x_27_; 
v___x_25_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__11, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__11);
v___x_26_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__2);
v___x_27_ = l_Rat_div(v___x_26_, v___x_25_);
return v___x_27_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__13(void){
_start:
{
lean_object* v___x_28_; lean_object* v___x_29_; lean_object* v___x_30_; 
v___x_28_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__12, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__12);
v___x_29_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__10));
v___x_30_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_30_, 0, v___x_29_);
lean_ctor_set(v___x_30_, 1, v___x_28_);
return v___x_30_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__15(void){
_start:
{
lean_object* v___x_32_; lean_object* v___x_33_; 
v___x_32_ = lean_unsigned_to_nat(3u);
v___x_33_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_32_);
return v___x_33_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__16(void){
_start:
{
lean_object* v___x_34_; lean_object* v___x_35_; 
v___x_34_ = lean_unsigned_to_nat(2u);
v___x_35_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_34_);
return v___x_35_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__17(void){
_start:
{
lean_object* v___x_36_; lean_object* v___x_37_; lean_object* v___x_38_; 
v___x_36_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__16, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__16);
v___x_37_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__15, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__15);
v___x_38_ = l_Rat_div(v___x_37_, v___x_36_);
return v___x_38_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__18(void){
_start:
{
lean_object* v___x_39_; lean_object* v___x_40_; lean_object* v___x_41_; 
v___x_39_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__17, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__17_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__17);
v___x_40_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__14));
v___x_41_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_41_, 0, v___x_40_);
lean_ctor_set(v___x_41_, 1, v___x_39_);
return v___x_41_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__20(void){
_start:
{
lean_object* v___x_43_; lean_object* v___x_44_; 
v___x_43_ = lean_unsigned_to_nat(5u);
v___x_44_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_43_);
return v___x_44_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__21(void){
_start:
{
lean_object* v___x_45_; lean_object* v___x_46_; lean_object* v___x_47_; 
v___x_45_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__11, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__11);
v___x_46_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__20, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__20);
v___x_47_ = l_Rat_div(v___x_46_, v___x_45_);
return v___x_47_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__22(void){
_start:
{
lean_object* v___x_48_; lean_object* v___x_49_; lean_object* v___x_50_; 
v___x_48_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__21, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__21);
v___x_49_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__19));
v___x_50_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_50_, 0, v___x_49_);
lean_ctor_set(v___x_50_, 1, v___x_48_);
return v___x_50_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__23(void){
_start:
{
lean_object* v___x_51_; lean_object* v___x_52_; lean_object* v___x_53_; 
v___x_51_ = lean_box(0);
v___x_52_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__22, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__22_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__22);
v___x_53_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_53_, 0, v___x_52_);
lean_ctor_set(v___x_53_, 1, v___x_51_);
return v___x_53_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__24(void){
_start:
{
lean_object* v___x_54_; lean_object* v___x_55_; lean_object* v___x_56_; 
v___x_54_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__23, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__23_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__23);
v___x_55_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__18, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__18_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__18);
v___x_56_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_56_, 0, v___x_55_);
lean_ctor_set(v___x_56_, 1, v___x_54_);
return v___x_56_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__25(void){
_start:
{
lean_object* v___x_57_; lean_object* v___x_58_; lean_object* v___x_59_; 
v___x_57_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__24, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__24_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__24);
v___x_58_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__13, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__13);
v___x_59_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_59_, 0, v___x_58_);
lean_ctor_set(v___x_59_, 1, v___x_57_);
return v___x_59_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__26(void){
_start:
{
lean_object* v___x_60_; lean_object* v___x_61_; lean_object* v___x_62_; 
v___x_60_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__25, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__25_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__25);
v___x_61_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__9, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__9);
v___x_62_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_62_, 0, v___x_61_);
lean_ctor_set(v___x_62_, 1, v___x_60_);
return v___x_62_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__27(void){
_start:
{
lean_object* v___x_63_; lean_object* v___x_64_; lean_object* v___x_65_; 
v___x_63_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__26, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__26_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__26);
v___x_64_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__7, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__7);
v___x_65_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_65_, 0, v___x_64_);
lean_ctor_set(v___x_65_, 1, v___x_63_);
return v___x_65_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__28(void){
_start:
{
lean_object* v___x_66_; lean_object* v___x_67_; lean_object* v___x_68_; lean_object* v___x_69_; 
v___x_66_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__27, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__27_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__27);
v___x_67_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__5, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__5);
v___x_68_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__0));
v___x_69_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_69_, 0, v___x_68_);
lean_ctor_set(v___x_69_, 1, v___x_67_);
lean_ctor_set(v___x_69_, 2, v___x_66_);
return v___x_69_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ(void){
_start:
{
lean_object* v___x_70_; 
v___x_70_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__28, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__28_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ___closed__28);
return v___x_70_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claim(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ActLipschitz(uint8_t builtin) {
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
lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ = _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
