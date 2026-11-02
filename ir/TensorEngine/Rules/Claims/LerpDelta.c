// Lean compiler output
// Module: TensorEngine.Rules.Claims.LerpDelta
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
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "lerp_delta"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "da"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__1_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__4;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "sigma"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__5_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__6;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "db"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__7_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__11;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "mu"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__12_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__13;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "a"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__14_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__15;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__17;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "b"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__18_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__19;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__21;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "grown"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__22 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__22_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__23;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__24_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__24;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__25;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__26_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__26;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__27_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__27;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__28_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__28;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__29_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__29;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__30_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__30;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__31_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__31;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__32_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__32;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__33_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__33;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA;
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__2(void){
_start:
{
lean_object* v___x_3_; lean_object* v___x_4_; 
v___x_3_ = lean_unsigned_to_nat(1u);
v___x_4_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_3_);
return v___x_4_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__3(void){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; 
v___x_5_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__2);
v___x_6_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__1));
v___x_7_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_7_, 0, v___x_6_);
lean_ctor_set(v___x_7_, 1, v___x_5_);
return v___x_7_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__4(void){
_start:
{
lean_object* v___x_8_; lean_object* v___x_9_; lean_object* v___x_10_; 
v___x_8_ = lean_box(0);
v___x_9_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__3, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__3);
v___x_10_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_10_, 0, v___x_9_);
lean_ctor_set(v___x_10_, 1, v___x_8_);
return v___x_10_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__6(void){
_start:
{
lean_object* v___x_12_; lean_object* v___x_13_; lean_object* v___x_14_; 
v___x_12_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__2);
v___x_13_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__5));
v___x_14_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_14_, 0, v___x_13_);
lean_ctor_set(v___x_14_, 1, v___x_12_);
return v___x_14_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__8(void){
_start:
{
lean_object* v___x_16_; lean_object* v___x_17_; lean_object* v___x_18_; 
v___x_16_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__2);
v___x_17_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__7));
v___x_18_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_18_, 0, v___x_17_);
lean_ctor_set(v___x_18_, 1, v___x_16_);
return v___x_18_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__9(void){
_start:
{
lean_object* v___x_19_; lean_object* v___x_20_; lean_object* v___x_21_; 
v___x_19_ = lean_box(0);
v___x_20_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__8, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__8);
v___x_21_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_21_, 0, v___x_20_);
lean_ctor_set(v___x_21_, 1, v___x_19_);
return v___x_21_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__10(void){
_start:
{
lean_object* v___x_22_; lean_object* v___x_23_; lean_object* v___x_24_; 
v___x_22_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__9, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__9);
v___x_23_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__6, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__6);
v___x_24_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_24_, 0, v___x_23_);
lean_ctor_set(v___x_24_, 1, v___x_22_);
return v___x_24_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__11(void){
_start:
{
lean_object* v___x_25_; lean_object* v___x_26_; lean_object* v___x_27_; 
v___x_25_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__4, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__4);
v___x_26_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__6, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__6);
v___x_27_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_27_, 0, v___x_26_);
lean_ctor_set(v___x_27_, 1, v___x_25_);
return v___x_27_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__13(void){
_start:
{
lean_object* v___x_29_; lean_object* v___x_30_; lean_object* v___x_31_; 
v___x_29_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__2);
v___x_30_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__12));
v___x_31_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_31_, 0, v___x_30_);
lean_ctor_set(v___x_31_, 1, v___x_29_);
return v___x_31_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__15(void){
_start:
{
lean_object* v___x_33_; lean_object* v___x_34_; lean_object* v___x_35_; 
v___x_33_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__2);
v___x_34_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__14));
v___x_35_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_35_, 0, v___x_34_);
lean_ctor_set(v___x_35_, 1, v___x_33_);
return v___x_35_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__16(void){
_start:
{
lean_object* v___x_36_; lean_object* v___x_37_; lean_object* v___x_38_; 
v___x_36_ = lean_box(0);
v___x_37_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__15, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__15);
v___x_38_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_38_, 0, v___x_37_);
lean_ctor_set(v___x_38_, 1, v___x_36_);
return v___x_38_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__17(void){
_start:
{
lean_object* v___x_39_; lean_object* v___x_40_; lean_object* v___x_41_; 
v___x_39_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__16, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__16);
v___x_40_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__13, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__13);
v___x_41_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_41_, 0, v___x_40_);
lean_ctor_set(v___x_41_, 1, v___x_39_);
return v___x_41_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__19(void){
_start:
{
lean_object* v___x_43_; lean_object* v___x_44_; lean_object* v___x_45_; 
v___x_43_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__2);
v___x_44_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__18));
v___x_45_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_45_, 0, v___x_44_);
lean_ctor_set(v___x_45_, 1, v___x_43_);
return v___x_45_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__20(void){
_start:
{
lean_object* v___x_46_; lean_object* v___x_47_; lean_object* v___x_48_; 
v___x_46_ = lean_box(0);
v___x_47_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__19, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__19_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__19);
v___x_48_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_48_, 0, v___x_47_);
lean_ctor_set(v___x_48_, 1, v___x_46_);
return v___x_48_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__21(void){
_start:
{
lean_object* v___x_49_; lean_object* v___x_50_; lean_object* v___x_51_; 
v___x_49_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__20, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__20);
v___x_50_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__13, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__13);
v___x_51_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_51_, 0, v___x_50_);
lean_ctor_set(v___x_51_, 1, v___x_49_);
return v___x_51_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__23(void){
_start:
{
lean_object* v___x_53_; lean_object* v___x_54_; lean_object* v___x_55_; 
v___x_53_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__2);
v___x_54_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__22));
v___x_55_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_55_, 0, v___x_54_);
lean_ctor_set(v___x_55_, 1, v___x_53_);
return v___x_55_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__24(void){
_start:
{
lean_object* v___x_56_; lean_object* v___x_57_; lean_object* v___x_58_; 
v___x_56_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__9, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__9);
v___x_57_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__23, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__23_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__23);
v___x_58_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_58_, 0, v___x_57_);
lean_ctor_set(v___x_58_, 1, v___x_56_);
return v___x_58_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__25(void){
_start:
{
lean_object* v___x_59_; lean_object* v___x_60_; lean_object* v___x_61_; 
v___x_59_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__4, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__4);
v___x_60_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__23, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__23_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__23);
v___x_61_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_61_, 0, v___x_60_);
lean_ctor_set(v___x_61_, 1, v___x_59_);
return v___x_61_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__26(void){
_start:
{
lean_object* v___x_62_; lean_object* v___x_63_; lean_object* v___x_64_; 
v___x_62_ = lean_box(0);
v___x_63_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__25, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__25_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__25);
v___x_64_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_64_, 0, v___x_63_);
lean_ctor_set(v___x_64_, 1, v___x_62_);
return v___x_64_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__27(void){
_start:
{
lean_object* v___x_65_; lean_object* v___x_66_; lean_object* v___x_67_; 
v___x_65_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__26, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__26_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__26);
v___x_66_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__24, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__24_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__24);
v___x_67_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_67_, 0, v___x_66_);
lean_ctor_set(v___x_67_, 1, v___x_65_);
return v___x_67_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__28(void){
_start:
{
lean_object* v___x_68_; lean_object* v___x_69_; lean_object* v___x_70_; 
v___x_68_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__27, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__27_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__27);
v___x_69_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__21, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__21);
v___x_70_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_70_, 0, v___x_69_);
lean_ctor_set(v___x_70_, 1, v___x_68_);
return v___x_70_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__29(void){
_start:
{
lean_object* v___x_71_; lean_object* v___x_72_; lean_object* v___x_73_; 
v___x_71_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__28, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__28_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__28);
v___x_72_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__17, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__17_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__17);
v___x_73_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_73_, 0, v___x_72_);
lean_ctor_set(v___x_73_, 1, v___x_71_);
return v___x_73_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__30(void){
_start:
{
lean_object* v___x_74_; lean_object* v___x_75_; lean_object* v___x_76_; 
v___x_74_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__29, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__29_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__29);
v___x_75_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__11, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__11);
v___x_76_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_76_, 0, v___x_75_);
lean_ctor_set(v___x_76_, 1, v___x_74_);
return v___x_76_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__31(void){
_start:
{
lean_object* v___x_77_; lean_object* v___x_78_; lean_object* v___x_79_; 
v___x_77_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__30, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__30_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__30);
v___x_78_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__10, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__10);
v___x_79_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_79_, 0, v___x_78_);
lean_ctor_set(v___x_79_, 1, v___x_77_);
return v___x_79_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__32(void){
_start:
{
lean_object* v___x_80_; lean_object* v___x_81_; lean_object* v___x_82_; 
v___x_80_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__31, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__31_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__31);
v___x_81_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__4, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__4);
v___x_82_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_82_, 0, v___x_81_);
lean_ctor_set(v___x_82_, 1, v___x_80_);
return v___x_82_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__33(void){
_start:
{
lean_object* v___x_83_; lean_object* v___x_84_; lean_object* v___x_85_; lean_object* v___x_86_; 
v___x_83_ = lean_box(0);
v___x_84_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__32, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__32_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__32);
v___x_85_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__0));
v___x_86_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_86_, 0, v___x_85_);
lean_ctor_set(v___x_86_, 1, v___x_84_);
lean_ctor_set(v___x_86_, 2, v___x_83_);
return v___x_86_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA(void){
_start:
{
lean_object* v___x_87_; 
v___x_87_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__33, &lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__33_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA___closed__33);
return v___x_87_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claim(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_LerpDelta(uint8_t builtin) {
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
lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA = _init_lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
