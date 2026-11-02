// Lean compiler output
// Module: TensorEngine.Rules.Claims.WeightedSumOrthogonal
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
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 24, .m_capacity = 24, .m_length = 23, .m_data = "weighted_sum_orthogonal"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__1_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__5;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "weight"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__6_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__7;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "x"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__8_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__9;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "factor"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__10_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__11;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__12;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__13;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__14;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__15;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__17;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL;
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__2(void){
_start:
{
lean_object* v___x_3_; lean_object* v___x_4_; 
v___x_3_ = lean_unsigned_to_nat(1u);
v___x_4_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_3_);
return v___x_4_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__3(void){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; 
v___x_5_ = lean_unsigned_to_nat(2u);
v___x_6_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_5_);
return v___x_6_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__4(void){
_start:
{
lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; 
v___x_7_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__3, &lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__3);
v___x_8_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__2);
v___x_9_ = l_Rat_div(v___x_8_, v___x_7_);
return v___x_9_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__5(void){
_start:
{
lean_object* v___x_10_; lean_object* v___x_11_; lean_object* v___x_12_; 
v___x_10_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__4, &lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__4);
v___x_11_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__1));
v___x_12_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_12_, 0, v___x_11_);
lean_ctor_set(v___x_12_, 1, v___x_10_);
return v___x_12_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__7(void){
_start:
{
lean_object* v___x_14_; lean_object* v___x_15_; lean_object* v___x_16_; 
v___x_14_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__2);
v___x_15_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__6));
v___x_16_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_16_, 0, v___x_15_);
lean_ctor_set(v___x_16_, 1, v___x_14_);
return v___x_16_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__9(void){
_start:
{
lean_object* v___x_18_; lean_object* v___x_19_; lean_object* v___x_20_; 
v___x_18_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__2);
v___x_19_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__8));
v___x_20_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_20_, 0, v___x_19_);
lean_ctor_set(v___x_20_, 1, v___x_18_);
return v___x_20_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__11(void){
_start:
{
lean_object* v___x_22_; lean_object* v___x_23_; lean_object* v___x_24_; 
v___x_22_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__2, &lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__2);
v___x_23_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__10));
v___x_24_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_24_, 0, v___x_23_);
lean_ctor_set(v___x_24_, 1, v___x_22_);
return v___x_24_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__12(void){
_start:
{
lean_object* v___x_25_; lean_object* v___x_26_; lean_object* v___x_27_; 
v___x_25_ = lean_box(0);
v___x_26_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__11, &lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__11);
v___x_27_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_27_, 0, v___x_26_);
lean_ctor_set(v___x_27_, 1, v___x_25_);
return v___x_27_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__13(void){
_start:
{
lean_object* v___x_28_; lean_object* v___x_29_; lean_object* v___x_30_; 
v___x_28_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__12, &lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__12);
v___x_29_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__9, &lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__9);
v___x_30_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_30_, 0, v___x_29_);
lean_ctor_set(v___x_30_, 1, v___x_28_);
return v___x_30_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__14(void){
_start:
{
lean_object* v___x_31_; lean_object* v___x_32_; lean_object* v___x_33_; 
v___x_31_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__13, &lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__13);
v___x_32_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__7, &lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__7);
v___x_33_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_33_, 0, v___x_32_);
lean_ctor_set(v___x_33_, 1, v___x_31_);
return v___x_33_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__15(void){
_start:
{
lean_object* v___x_34_; lean_object* v___x_35_; lean_object* v___x_36_; 
v___x_34_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__14, &lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__14);
v___x_35_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__5, &lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__5);
v___x_36_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_36_, 0, v___x_35_);
lean_ctor_set(v___x_36_, 1, v___x_34_);
return v___x_36_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__16(void){
_start:
{
lean_object* v___x_37_; lean_object* v___x_38_; lean_object* v___x_39_; 
v___x_37_ = lean_box(0);
v___x_38_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__15, &lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__15);
v___x_39_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_39_, 0, v___x_38_);
lean_ctor_set(v___x_39_, 1, v___x_37_);
return v___x_39_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__17(void){
_start:
{
lean_object* v___x_40_; lean_object* v___x_41_; lean_object* v___x_42_; lean_object* v___x_43_; 
v___x_40_ = lean_box(0);
v___x_41_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__16, &lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__16);
v___x_42_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__0));
v___x_43_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_43_, 0, v___x_42_);
lean_ctor_set(v___x_43_, 1, v___x_41_);
lean_ctor_set(v___x_43_, 2, v___x_40_);
return v___x_43_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL(void){
_start:
{
lean_object* v___x_44_; 
v___x_44_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__17, &lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__17_once, _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL___closed__17);
return v___x_44_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claim(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_WeightedSumOrthogonal(uint8_t builtin) {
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
lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL = _init_lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
