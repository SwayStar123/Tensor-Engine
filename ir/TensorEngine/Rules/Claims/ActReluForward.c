// Lean compiler output
// Module: TensorEngine.Rules.Claims.ActReluForward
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
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 17, .m_capacity = 17, .m_length = 16, .m_data = "act_relu_forward"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "x"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__1_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__5;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "second_moment"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__6_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__11;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD;
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__2(void){
_start:
{
lean_object* v___x_3_; lean_object* v___x_4_; 
v___x_3_ = lean_unsigned_to_nat(1u);
v___x_4_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_3_);
return v___x_4_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__3(void){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; 
v___x_5_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__2);
v___x_6_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__1));
v___x_7_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_7_, 0, v___x_6_);
lean_ctor_set(v___x_7_, 1, v___x_5_);
return v___x_7_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__4(void){
_start:
{
lean_object* v___x_8_; lean_object* v___x_9_; lean_object* v___x_10_; 
v___x_8_ = lean_box(0);
v___x_9_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__3, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__3);
v___x_10_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_10_, 0, v___x_9_);
lean_ctor_set(v___x_10_, 1, v___x_8_);
return v___x_10_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__5(void){
_start:
{
lean_object* v___x_11_; lean_object* v___x_12_; lean_object* v___x_13_; 
v___x_11_ = lean_box(0);
v___x_12_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__4, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__4);
v___x_13_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_13_, 0, v___x_12_);
lean_ctor_set(v___x_13_, 1, v___x_11_);
return v___x_13_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__7(void){
_start:
{
lean_object* v___x_15_; lean_object* v___x_16_; 
v___x_15_ = lean_unsigned_to_nat(2u);
v___x_16_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_15_);
return v___x_16_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__8(void){
_start:
{
lean_object* v___x_17_; lean_object* v___x_18_; lean_object* v___x_19_; 
v___x_17_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__7, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__7);
v___x_18_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__2);
v___x_19_ = l_Rat_div(v___x_18_, v___x_17_);
return v___x_19_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__9(void){
_start:
{
lean_object* v___x_20_; lean_object* v___x_21_; lean_object* v___x_22_; 
v___x_20_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__8, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__8);
v___x_21_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__6));
v___x_22_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_22_, 0, v___x_21_);
lean_ctor_set(v___x_22_, 1, v___x_20_);
return v___x_22_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__10(void){
_start:
{
lean_object* v___x_23_; lean_object* v___x_24_; lean_object* v___x_25_; 
v___x_23_ = lean_box(0);
v___x_24_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__9, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__9);
v___x_25_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_25_, 0, v___x_24_);
lean_ctor_set(v___x_25_, 1, v___x_23_);
return v___x_25_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__11(void){
_start:
{
lean_object* v___x_26_; lean_object* v___x_27_; lean_object* v___x_28_; lean_object* v___x_29_; 
v___x_26_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__10, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__10);
v___x_27_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__5, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__5);
v___x_28_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__0));
v___x_29_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_29_, 0, v___x_28_);
lean_ctor_set(v___x_29_, 1, v___x_27_);
lean_ctor_set(v___x_29_, 2, v___x_26_);
return v___x_29_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD(void){
_start:
{
lean_object* v___x_30_; 
v___x_30_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__11, &lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD___closed__11);
return v___x_30_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claim(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ActReluForward(uint8_t builtin) {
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
lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD = _init_lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
