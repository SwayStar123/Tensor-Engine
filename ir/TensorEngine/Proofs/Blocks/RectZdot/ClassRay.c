// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.RectZdot.ClassRay
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Blocks.RectZdot.RectRay public import TensorEngine.Proofs.Blocks.RectZdot.RayTransfer public import TensorEngine.Proofs.ElementwiseBasic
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
lean_object* lean_nat_mod(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP___lam__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP___lam__0___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP___lam__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP___lam__1___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP___lam__2(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP___lam__2___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP___lam__3(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP___lam__3___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_rayP___lam__5(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP___lam__5___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_rayP___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_rayP___lam__0___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_rayP___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_rayP___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_rayP___lam__1___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_rayP___closed__1_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_rayP___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_rayP___lam__2___boxed, .m_arity = 2, .m_num_fixed = 1, .m_objs = {((lean_object*)(((size_t)(2) << 1) | 1))} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_rayP___closed__2_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_rayP___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*2, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_rayP___lam__3___boxed, .m_arity = 3, .m_num_fixed = 2, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1)),((lean_object*)(((size_t)(2) << 1) | 1))} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_rayP___closed__3_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_rayP___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_rayP___lam__2___boxed, .m_arity = 2, .m_num_fixed = 1, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1))} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_rayP___closed__4_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_rayP___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_rayP___lam__5___boxed, .m_arity = 2, .m_num_fixed = 1, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1))} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_rayP___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Blocks_rayP___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*8 + 0, .m_other = 8, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(2) << 1) | 1)),((lean_object*)(((size_t)(1) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Blocks_rayP___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Blocks_rayP___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Blocks_rayP___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Blocks_rayP___closed__5_value),((lean_object*)&lp_TensorEngine_TensorEngine_Blocks_rayP___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Blocks_rayP___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_rayP___closed__6_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_rayP___closed__6_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rayU___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rayU(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rayU___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP___lam__0(lean_object* v_x_1_){
_start:
{
lean_object* v___x_2_; 
v___x_2_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_2_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP___lam__0___boxed(lean_object* v_x_3_){
_start:
{
lean_object* v_res_4_; 
v_res_4_ = lp_TensorEngine_TensorEngine_Blocks_rayP___lam__0(v_x_3_);
lean_dec(v_x_3_);
return v_res_4_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP___lam__1(lean_object* v_k_5_, lean_object* v_u_6_){
_start:
{
lean_object* v___x_7_; uint8_t v___x_8_; 
v___x_7_ = lean_unsigned_to_nat(0u);
v___x_8_ = lean_nat_dec_eq(v_k_5_, v___x_7_);
if (v___x_8_ == 0)
{
uint8_t v___x_9_; 
v___x_9_ = lean_nat_dec_lt(v___x_7_, v_k_5_);
if (v___x_9_ == 0)
{
lean_object* v___x_10_; 
lean_dec(v_u_6_);
v___x_10_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_10_;
}
else
{
lean_object* v___x_11_; 
v___x_11_ = lean_apply_1(v_u_6_, v___x_7_);
return v___x_11_;
}
}
else
{
lean_object* v___x_12_; 
lean_dec(v_u_6_);
v___x_12_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_12_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP___lam__1___boxed(lean_object* v_k_13_, lean_object* v_u_14_){
_start:
{
lean_object* v_res_15_; 
v_res_15_ = lp_TensorEngine_TensorEngine_Blocks_rayP___lam__1(v_k_13_, v_u_14_);
lean_dec(v_k_13_);
return v_res_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP___lam__2(lean_object* v___x_16_, lean_object* v_x_17_){
_start:
{
lean_object* v___x_18_; lean_object* v___x_19_; 
v___x_18_ = lean_unsigned_to_nat(0u);
v___x_19_ = lean_nat_mod(v___x_18_, v___x_16_);
return v___x_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP___lam__2___boxed(lean_object* v___x_20_, lean_object* v_x_21_){
_start:
{
lean_object* v_res_22_; 
v_res_22_ = lp_TensorEngine_TensorEngine_Blocks_rayP___lam__2(v___x_20_, v_x_21_);
lean_dec(v_x_21_);
lean_dec(v___x_20_);
return v_res_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP___lam__3(lean_object* v___x_23_, lean_object* v___x_24_, lean_object* v_x_25_){
_start:
{
lean_object* v___x_26_; 
v___x_26_ = lean_nat_mod(v___x_23_, v___x_24_);
return v___x_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP___lam__3___boxed(lean_object* v___x_27_, lean_object* v___x_28_, lean_object* v_x_29_){
_start:
{
lean_object* v_res_30_; 
v_res_30_ = lp_TensorEngine_TensorEngine_Blocks_rayP___lam__3(v___x_27_, v___x_28_, v_x_29_);
lean_dec(v_x_29_);
lean_dec(v___x_28_);
lean_dec(v___x_27_);
return v_res_30_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_rayP___lam__5(lean_object* v___x_31_, lean_object* v_k_32_){
_start:
{
uint8_t v___x_33_; 
v___x_33_ = lean_nat_dec_eq(v_k_32_, v___x_31_);
return v___x_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rayP___lam__5___boxed(lean_object* v___x_34_, lean_object* v_k_35_){
_start:
{
uint8_t v_res_36_; lean_object* v_r_37_; 
v_res_36_ = lp_TensorEngine_TensorEngine_Blocks_rayP___lam__5(v___x_34_, v_k_35_);
lean_dec(v_k_35_);
lean_dec(v___x_34_);
v_r_37_ = lean_box(v_res_36_);
return v_r_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rayU___redArg(lean_object* v_W_59_, lean_object* v_p_60_, lean_object* v_q_61_){
_start:
{
lean_object* v___x_62_; lean_object* v_mat_63_; lean_object* v___x_64_; lean_object* v___x_65_; lean_object* v___x_66_; lean_object* v___x_67_; lean_object* v___x_68_; 
v___x_62_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_rayP));
v_mat_63_ = lean_ctor_get(v___x_62_, 4);
v___x_64_ = lean_unsigned_to_nat(0u);
lean_inc_ref(v_mat_63_);
v___x_65_ = lean_apply_1(v_mat_63_, v___x_64_);
v___x_66_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_66_, 0, v_p_60_);
lean_ctor_set(v___x_66_, 1, v_q_61_);
v___x_67_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_67_, 0, v___x_65_);
lean_ctor_set(v___x_67_, 1, v___x_66_);
v___x_68_ = lean_apply_1(v_W_59_, v___x_67_);
return v___x_68_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rayU(lean_object* v_n_69_, lean_object* v_W_70_, lean_object* v_p_71_, lean_object* v_q_72_){
_start:
{
lean_object* v___x_73_; 
v___x_73_ = lp_TensorEngine_TensorEngine_Blocks_rayU___redArg(v_W_70_, v_p_71_, v_q_72_);
return v___x_73_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rayU___boxed(lean_object* v_n_74_, lean_object* v_W_75_, lean_object* v_p_76_, lean_object* v_q_77_){
_start:
{
lean_object* v_res_78_; 
v_res_78_ = lp_TensorEngine_TensorEngine_Blocks_rayU(v_n_74_, v_W_75_, v_p_76_, v_q_77_);
lean_dec_ref(v_n_74_);
return v_res_78_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_RectZdot_RectRay(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_RectZdot_RayTransfer(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_ElementwiseBasic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_RectZdot_ClassRay(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_RectZdot_RectRay(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_RectZdot_RayTransfer(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_ElementwiseBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
