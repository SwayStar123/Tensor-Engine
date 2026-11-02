// Lean compiler output
// Module: TensorEngine.Rules.Claims.ResidualForward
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
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 17, .m_capacity = 17, .m_length = 16, .m_data = "residual_forward"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "stream"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__1_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__4;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "factor"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__5_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__6;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "depth"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__7_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__10;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "branch"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__11_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__12;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__13;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__14;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__15;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__17;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__18;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD;
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__2(void){
_start:
{
lean_object* v___x_3_; lean_object* v___x_4_; 
v___x_3_ = lean_unsigned_to_nat(1u);
v___x_4_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_3_);
return v___x_4_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__3(void){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; 
v___x_5_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__2);
v___x_6_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__1));
v___x_7_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_7_, 0, v___x_6_);
lean_ctor_set(v___x_7_, 1, v___x_5_);
return v___x_7_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__4(void){
_start:
{
lean_object* v___x_8_; lean_object* v___x_9_; lean_object* v___x_10_; 
v___x_8_ = lean_box(0);
v___x_9_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__3, &lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__3);
v___x_10_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_10_, 0, v___x_9_);
lean_ctor_set(v___x_10_, 1, v___x_8_);
return v___x_10_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__6(void){
_start:
{
lean_object* v___x_12_; lean_object* v___x_13_; lean_object* v___x_14_; 
v___x_12_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__2);
v___x_13_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__5));
v___x_14_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_14_, 0, v___x_13_);
lean_ctor_set(v___x_14_, 1, v___x_12_);
return v___x_14_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__8(void){
_start:
{
lean_object* v___x_16_; lean_object* v___x_17_; 
v___x_16_ = lean_unsigned_to_nat(2u);
v___x_17_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_16_);
return v___x_17_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__9(void){
_start:
{
lean_object* v___x_18_; lean_object* v___x_19_; lean_object* v___x_20_; 
v___x_18_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__8, &lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__8);
v___x_19_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__2);
v___x_20_ = l_Rat_div(v___x_19_, v___x_18_);
return v___x_20_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__10(void){
_start:
{
lean_object* v___x_21_; lean_object* v___x_22_; lean_object* v___x_23_; 
v___x_21_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__9, &lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__9);
v___x_22_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__7));
v___x_23_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_23_, 0, v___x_22_);
lean_ctor_set(v___x_23_, 1, v___x_21_);
return v___x_23_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__12(void){
_start:
{
lean_object* v___x_25_; lean_object* v___x_26_; lean_object* v___x_27_; 
v___x_25_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__2);
v___x_26_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__11));
v___x_27_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_27_, 0, v___x_26_);
lean_ctor_set(v___x_27_, 1, v___x_25_);
return v___x_27_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__13(void){
_start:
{
lean_object* v___x_28_; lean_object* v___x_29_; lean_object* v___x_30_; 
v___x_28_ = lean_box(0);
v___x_29_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__12, &lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__12);
v___x_30_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_30_, 0, v___x_29_);
lean_ctor_set(v___x_30_, 1, v___x_28_);
return v___x_30_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__14(void){
_start:
{
lean_object* v___x_31_; lean_object* v___x_32_; lean_object* v___x_33_; 
v___x_31_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__13, &lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__13);
v___x_32_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__10, &lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__10);
v___x_33_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_33_, 0, v___x_32_);
lean_ctor_set(v___x_33_, 1, v___x_31_);
return v___x_33_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__15(void){
_start:
{
lean_object* v___x_34_; lean_object* v___x_35_; lean_object* v___x_36_; 
v___x_34_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__14, &lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__14);
v___x_35_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__6, &lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__6);
v___x_36_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_36_, 0, v___x_35_);
lean_ctor_set(v___x_36_, 1, v___x_34_);
return v___x_36_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__16(void){
_start:
{
lean_object* v___x_37_; lean_object* v___x_38_; lean_object* v___x_39_; 
v___x_37_ = lean_box(0);
v___x_38_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__15, &lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__15);
v___x_39_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_39_, 0, v___x_38_);
lean_ctor_set(v___x_39_, 1, v___x_37_);
return v___x_39_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__17(void){
_start:
{
lean_object* v___x_40_; lean_object* v___x_41_; lean_object* v___x_42_; 
v___x_40_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__16, &lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__16);
v___x_41_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__4, &lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__4);
v___x_42_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_42_, 0, v___x_41_);
lean_ctor_set(v___x_42_, 1, v___x_40_);
return v___x_42_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__18(void){
_start:
{
lean_object* v___x_43_; lean_object* v___x_44_; lean_object* v___x_45_; lean_object* v___x_46_; 
v___x_43_ = lean_box(0);
v___x_44_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__17, &lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__17_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__17);
v___x_45_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__0));
v___x_46_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_46_, 0, v___x_45_);
lean_ctor_set(v___x_46_, 1, v___x_44_);
lean_ctor_set(v___x_46_, 2, v___x_43_);
return v___x_46_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD(void){
_start:
{
lean_object* v___x_47_; 
v___x_47_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__18, &lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__18_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD___closed__18);
return v___x_47_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claim(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ResidualForward(uint8_t builtin) {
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
lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD = _init_lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
