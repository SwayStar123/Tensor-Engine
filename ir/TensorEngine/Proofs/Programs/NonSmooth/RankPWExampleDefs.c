// Lean compiler output
// Module: TensorEngine.Proofs.Programs.NonSmooth.RankPWExampleDefs
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.NonSmooth.MlpDefs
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
lean_object* l_Fin_cases___redArg(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_cstE___redArg(lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_rowE(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aeMat___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aeMat___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aeMat___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aeMat___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aeMat(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aeMat___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__0___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__2(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__2___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__3(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__3___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__4(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__4___boxed(lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__0___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__2___boxed, .m_arity = 2, .m_num_fixed = 1, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1))} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___closed__1_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*2, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__3___boxed, .m_arity = 3, .m_num_fixed = 2, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(1) << 1) | 1))} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___boxed(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aePhiE___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aePhiE___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aePhiE(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aePhiE___boxed(lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aeMat___closed__0(void){
_start:
{
lean_object* v___x_1_; lean_object* v___x_2_; lean_object* v___x_3_; 
v___x_1_ = lean_unsigned_to_nat(2u);
v___x_2_ = lean_unsigned_to_nat(1u);
v___x_3_ = lean_nat_mod(v___x_2_, v___x_1_);
return v___x_3_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aeMat___closed__1(void){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; 
v___x_4_ = lean_unsigned_to_nat(2u);
v___x_5_ = lean_unsigned_to_nat(0u);
v___x_6_ = lean_nat_mod(v___x_5_, v___x_4_);
return v___x_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aeMat(lean_object* v_k_7_){
_start:
{
lean_object* v___x_8_; uint8_t v___x_9_; 
v___x_8_ = lean_unsigned_to_nat(0u);
v___x_9_ = lean_nat_dec_eq(v_k_7_, v___x_8_);
if (v___x_9_ == 0)
{
lean_object* v___x_10_; 
v___x_10_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aeMat___closed__0, &lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aeMat___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aeMat___closed__0);
return v___x_10_;
}
else
{
lean_object* v___x_11_; 
v___x_11_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aeMat___closed__1, &lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aeMat___closed__1_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aeMat___closed__1);
return v___x_11_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aeMat___boxed(lean_object* v_k_12_){
_start:
{
lean_object* v_res_13_; 
v_res_13_ = lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aeMat(v_k_12_);
lean_dec(v_k_12_);
return v_res_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__0(lean_object* v___y_14_){
_start:
{
lean_internal_panic_unreachable();
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__0___boxed(lean_object* v___y_15_){
_start:
{
lean_object* v_res_16_; 
v_res_16_ = lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__0(v___y_15_);
lean_dec(v___y_15_);
return v_res_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__1(lean_object* v_e_17_, lean_object* v___f_18_, lean_object* v___y_19_){
_start:
{
lean_object* v___x_20_; 
v___x_20_ = l_Fin_cases___redArg(v_e_17_, v___f_18_, v___y_19_);
return v___x_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__1___boxed(lean_object* v_e_21_, lean_object* v___f_22_, lean_object* v___y_23_){
_start:
{
lean_object* v_res_24_; 
v_res_24_ = lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__1(v_e_21_, v___f_22_, v___y_23_);
lean_dec(v___y_23_);
lean_dec_ref(v_e_21_);
return v_res_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__2(lean_object* v___x_25_, lean_object* v_v_26_){
_start:
{
lean_object* v___x_27_; lean_object* v___x_28_; lean_object* v___x_29_; lean_object* v___x_30_; lean_object* v___f_31_; lean_object* v___f_32_; 
v___x_27_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___x_28_ = lean_unsigned_to_nat(0u);
v___x_29_ = lean_nat_mod(v___x_28_, v___x_25_);
v___x_30_ = lean_apply_1(v_v_26_, v___x_29_);
v___f_31_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_31_, 0, v___x_30_);
v___f_32_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_32_, 0, v___x_27_);
lean_closure_set(v___f_32_, 1, v___f_31_);
return v___f_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__2___boxed(lean_object* v___x_33_, lean_object* v_v_34_){
_start:
{
lean_object* v_res_35_; 
v_res_35_ = lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__2(v___x_33_, v_v_34_);
lean_dec(v___x_33_);
return v_res_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__3(lean_object* v___x_36_, lean_object* v___x_37_, lean_object* v_v_38_){
_start:
{
lean_object* v___x_39_; lean_object* v___x_40_; lean_object* v___f_41_; 
v___x_39_ = lean_nat_mod(v___x_36_, v___x_37_);
v___x_40_ = lean_apply_1(v_v_38_, v___x_39_);
v___f_41_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_41_, 0, v___x_40_);
return v___f_41_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__3___boxed(lean_object* v___x_42_, lean_object* v___x_43_, lean_object* v_v_44_){
_start:
{
lean_object* v_res_45_; 
v_res_45_ = lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__3(v___x_42_, v___x_43_, v_v_44_);
lean_dec(v___x_43_);
lean_dec(v___x_42_);
return v_res_45_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__4(lean_object* v___x_46_, lean_object* v___f_47_, lean_object* v___y_48_){
_start:
{
lean_object* v___x_49_; 
v___x_49_ = l_Fin_cases___redArg(v___x_46_, v___f_47_, v___y_48_);
return v___x_49_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__4___boxed(lean_object* v___x_50_, lean_object* v___f_51_, lean_object* v___y_52_){
_start:
{
lean_object* v_res_53_; 
v_res_53_ = lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__4(v___x_50_, v___f_51_, v___y_52_);
lean_dec(v___y_52_);
lean_dec_ref(v___x_50_);
return v_res_53_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg(lean_object* v_e_60_){
_start:
{
lean_object* v___f_61_; lean_object* v___f_62_; lean_object* v___x_63_; lean_object* v___f_64_; lean_object* v___f_65_; lean_object* v___x_66_; lean_object* v___x_67_; lean_object* v___f_68_; lean_object* v___x_69_; 
v___f_61_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___closed__0));
v___f_62_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__1___boxed), 3, 2);
lean_closure_set(v___f_62_, 0, v_e_60_);
lean_closure_set(v___f_62_, 1, v___f_61_);
v___x_63_ = lean_unsigned_to_nat(1u);
v___f_64_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___closed__1));
v___f_65_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___closed__2));
v___x_66_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_66_, 0, v___x_63_);
lean_ctor_set(v___x_66_, 1, v___f_65_);
lean_ctor_set(v___x_66_, 2, v___f_62_);
v___x_67_ = lean_alloc_ctor(2, 1, 0);
lean_ctor_set(v___x_67_, 0, v___x_66_);
v___f_68_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg___lam__4___boxed), 3, 2);
lean_closure_set(v___f_68_, 0, v___x_67_);
lean_closure_set(v___f_68_, 1, v___f_61_);
v___x_69_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_69_, 0, v___x_63_);
lean_ctor_set(v___x_69_, 1, v___f_64_);
lean_ctor_set(v___x_69_, 2, v___f_68_);
return v___x_69_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE(lean_object* v_d_70_, lean_object* v_e_71_){
_start:
{
lean_object* v___x_72_; 
v___x_72_ = lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg(v_e_71_);
return v___x_72_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___boxed(lean_object* v_d_73_, lean_object* v_e_74_){
_start:
{
lean_object* v_res_75_; 
v_res_75_ = lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE(v_d_73_, v_e_74_);
lean_dec(v_d_73_);
return v_res_75_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aePhiE___closed__0(void){
_start:
{
lean_object* v___x_76_; lean_object* v___x_77_; 
v___x_76_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___x_77_ = lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_cstE___redArg(v___x_76_);
return v___x_77_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aePhiE(lean_object* v_a_78_){
_start:
{
lean_object* v___x_79_; uint8_t v___x_80_; 
v___x_79_ = lean_unsigned_to_nat(1u);
v___x_80_ = lean_nat_dec_eq(v_a_78_, v___x_79_);
if (v___x_80_ == 0)
{
lean_object* v___x_81_; uint8_t v___x_82_; 
v___x_81_ = lean_unsigned_to_nat(2u);
v___x_82_ = lean_nat_dec_eq(v_a_78_, v___x_81_);
if (v___x_82_ == 0)
{
lean_object* v___x_83_; 
v___x_83_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aePhiE___closed__0, &lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aePhiE___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aePhiE___closed__0);
return v___x_83_;
}
else
{
lean_object* v___x_84_; lean_object* v___x_85_; lean_object* v___x_86_; 
v___x_84_ = lean_unsigned_to_nat(0u);
v___x_85_ = lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_rowE(v_a_78_, v___x_84_);
v___x_86_ = lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_stepGeE___redArg(v___x_85_);
return v___x_86_;
}
}
else
{
lean_object* v___x_87_; lean_object* v___x_88_; lean_object* v___x_89_; 
v___x_87_ = lean_unsigned_to_nat(0u);
v___x_88_ = lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_rowE(v_a_78_, v___x_87_);
v___x_89_ = lean_alloc_ctor(2, 1, 0);
lean_ctor_set(v___x_89_, 0, v___x_88_);
return v___x_89_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aePhiE___boxed(lean_object* v_a_90_){
_start:
{
lean_object* v_res_91_; 
v_res_91_ = lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_aePhiE(v_a_90_);
lean_dec(v_a_90_);
return v_res_91_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_MlpDefs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_RankPWExampleDefs(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_MlpDefs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
