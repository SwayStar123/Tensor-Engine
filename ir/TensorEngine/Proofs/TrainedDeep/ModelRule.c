// Lean compiler output
// Module: TensorEngine.Proofs.TrainedDeep.ModelRule
// Imports: public import Init public meta import Init public import TensorEngine.Rules.PreNormStack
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
lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_depth(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "residual"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 1, .m_capacity = 1, .m_length = 0, .m_data = ""};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__1_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__4;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "res"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "coordinate"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__6_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__7;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual;
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__2(void){
_start:
{
lean_object* v___x_3_; lean_object* v___x_4_; 
v___x_3_ = lean_unsigned_to_nat(1u);
v___x_4_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_3_);
return v___x_4_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__3(void){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; 
v___x_5_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__2, &lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__2);
v___x_6_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_depth(v___x_5_);
return v___x_6_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__4(void){
_start:
{
lean_object* v___x_7_; lean_object* v___x_8_; 
v___x_7_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__3, &lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__3);
v___x_8_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_8_, 0, v___x_7_);
return v___x_8_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__7(void){
_start:
{
lean_object* v___x_11_; lean_object* v___x_12_; lean_object* v___x_13_; lean_object* v___x_14_; uint8_t v___x_15_; lean_object* v___x_16_; lean_object* v___x_17_; lean_object* v___x_18_; lean_object* v___x_19_; lean_object* v___x_20_; 
v___x_11_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__6));
v___x_12_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__5));
v___x_13_ = lean_unsigned_to_nat(0u);
v___x_14_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__4, &lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__4);
v___x_15_ = 0;
v___x_16_ = lean_box(0);
v___x_17_ = lean_box(0);
v___x_18_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__1));
v___x_19_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__0));
v___x_20_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_20_, 0, v___x_19_);
lean_ctor_set(v___x_20_, 1, v___x_18_);
lean_ctor_set(v___x_20_, 2, v___x_17_);
lean_ctor_set(v___x_20_, 3, v___x_16_);
lean_ctor_set(v___x_20_, 4, v___x_16_);
lean_ctor_set(v___x_20_, 5, v___x_17_);
lean_ctor_set(v___x_20_, 6, v___x_17_);
lean_ctor_set(v___x_20_, 7, v___x_17_);
lean_ctor_set(v___x_20_, 8, v___x_17_);
lean_ctor_set(v___x_20_, 9, v___x_18_);
lean_ctor_set(v___x_20_, 10, v___x_17_);
lean_ctor_set(v___x_20_, 11, v___x_17_);
lean_ctor_set(v___x_20_, 12, v___x_17_);
lean_ctor_set(v___x_20_, 13, v___x_17_);
lean_ctor_set(v___x_20_, 14, v___x_17_);
lean_ctor_set(v___x_20_, 15, v___x_14_);
lean_ctor_set(v___x_20_, 16, v___x_17_);
lean_ctor_set(v___x_20_, 17, v___x_17_);
lean_ctor_set(v___x_20_, 18, v___x_17_);
lean_ctor_set(v___x_20_, 19, v___x_17_);
lean_ctor_set(v___x_20_, 20, v___x_17_);
lean_ctor_set(v___x_20_, 21, v___x_17_);
lean_ctor_set(v___x_20_, 22, v___x_17_);
lean_ctor_set(v___x_20_, 23, v___x_13_);
lean_ctor_set(v___x_20_, 24, v___x_17_);
lean_ctor_set(v___x_20_, 25, v___x_16_);
lean_ctor_set(v___x_20_, 26, v___x_16_);
lean_ctor_set(v___x_20_, 27, v___x_12_);
lean_ctor_set(v___x_20_, 28, v___x_11_);
lean_ctor_set(v___x_20_, 29, v___x_16_);
lean_ctor_set(v___x_20_, 30, v___x_17_);
lean_ctor_set(v___x_20_, 31, v___x_17_);
lean_ctor_set(v___x_20_, 32, v___x_17_);
lean_ctor_set(v___x_20_, 33, v___x_17_);
lean_ctor_set(v___x_20_, 34, v___x_18_);
lean_ctor_set(v___x_20_, 35, v___x_17_);
lean_ctor_set(v___x_20_, 36, v___x_17_);
lean_ctor_set_uint8(v___x_20_, sizeof(void*)*37, v___x_15_);
lean_ctor_set_uint8(v___x_20_, sizeof(void*)*37 + 1, v___x_15_);
lean_ctor_set_uint8(v___x_20_, sizeof(void*)*37 + 2, v___x_15_);
lean_ctor_set_uint8(v___x_20_, sizeof(void*)*37 + 3, v___x_15_);
lean_ctor_set_uint8(v___x_20_, sizeof(void*)*37 + 4, v___x_15_);
lean_ctor_set_uint8(v___x_20_, sizeof(void*)*37 + 5, v___x_15_);
lean_ctor_set_uint8(v___x_20_, sizeof(void*)*37 + 6, v___x_15_);
lean_ctor_set_uint8(v___x_20_, sizeof(void*)*37 + 7, v___x_15_);
lean_ctor_set_uint8(v___x_20_, sizeof(void*)*37 + 8, v___x_15_);
return v___x_20_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual(void){
_start:
{
lean_object* v___x_21_; 
v___x_21_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__7, &lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual___closed__7);
return v___x_21_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_PreNormStack(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_ModelRule(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Rules_PreNormStack(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual = _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_PreNorm_propResidual);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
