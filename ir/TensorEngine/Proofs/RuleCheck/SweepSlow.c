// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.SweepSlow
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.Sweep public import TensorEngine.Rules.ExamplesMore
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
uint8_t lp_TensorEngine_TensorEngine_Rules_decEqOptExp(lean_object*, lean_object*);
lean_object* l_instDecidableEqString___boxed(lean_object*, lean_object*);
lean_object* l_instDecidableEqProd___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t l_instDecidableEqList___redArg(lean_object*, lean_object*, lean_object*);
lean_object* l_instDecidableEqBool___boxed(lean_object*, lean_object*);
lean_object* l_instDecidableEqNat___boxed(lean_object*, lean_object*);
uint8_t l_instDecidableEqProd___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t l_Option_instDecidableEq___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqOptExpSC(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqOptExpSC___boxed(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_decEqStreamsSC___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_decEqStreamsSC___closed__0;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqStreamsSC(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqStreamsSC___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqLoopSC___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqLoopSC___lam__0___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Rules_decEqLoopSC___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Rules_decEqLoopSC___lam__0___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Rules_decEqLoopSC___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_decEqLoopSC___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_decEqLoopSC___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_decEqLoopSC___closed__1;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqLoopSC(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqLoopSC___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqOptExpSC(lean_object* v_a_1_, lean_object* v_b_2_){
_start:
{
uint8_t v___x_3_; 
v___x_3_ = lp_TensorEngine_TensorEngine_Rules_decEqOptExp(v_a_1_, v_b_2_);
return v___x_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqOptExpSC___boxed(lean_object* v_a_4_, lean_object* v_b_5_){
_start:
{
uint8_t v_res_6_; lean_object* v_r_7_; 
v_res_6_ = lp_TensorEngine_TensorEngine_Rules_decEqOptExpSC(v_a_4_, v_b_5_);
v_r_7_ = lean_box(v_res_6_);
return v_r_7_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_decEqStreamsSC___closed__0(void){
_start:
{
lean_object* v___x_8_; lean_object* v___x_9_; lean_object* v___x_10_; 
v___x_8_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_decEqOptExpSC___boxed), 2, 0);
v___x_9_ = lean_alloc_closure((void*)(l_instDecidableEqString___boxed), 2, 0);
v___x_10_ = lean_alloc_closure((void*)(l_instDecidableEqProd___boxed), 6, 4);
lean_closure_set(v___x_10_, 0, lean_box(0));
lean_closure_set(v___x_10_, 1, lean_box(0));
lean_closure_set(v___x_10_, 2, v___x_9_);
lean_closure_set(v___x_10_, 3, v___x_8_);
return v___x_10_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqStreamsSC(lean_object* v_a_11_, lean_object* v_b_12_){
_start:
{
lean_object* v___x_13_; uint8_t v___x_14_; 
v___x_13_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_decEqStreamsSC___closed__0, &lp_TensorEngine_TensorEngine_Rules_decEqStreamsSC___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_decEqStreamsSC___closed__0);
v___x_14_ = l_instDecidableEqList___redArg(v___x_13_, v_a_11_, v_b_12_);
return v___x_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqStreamsSC___boxed(lean_object* v_a_15_, lean_object* v_b_16_){
_start:
{
uint8_t v_res_17_; lean_object* v_r_18_; 
v_res_17_ = lp_TensorEngine_TensorEngine_Rules_decEqStreamsSC(v_a_15_, v_b_16_);
v_r_18_ = lean_box(v_res_17_);
return v_r_18_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqLoopSC___lam__0(lean_object* v_a_19_, lean_object* v_b_20_){
_start:
{
lean_object* v___x_21_; lean_object* v___x_22_; uint8_t v___x_23_; 
v___x_21_ = lean_alloc_closure((void*)(l_instDecidableEqBool___boxed), 2, 0);
v___x_22_ = lean_alloc_closure((void*)(l_instDecidableEqNat___boxed), 2, 0);
v___x_23_ = l_instDecidableEqProd___redArg(v___x_21_, v___x_22_, v_a_19_, v_b_20_);
return v___x_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqLoopSC___lam__0___boxed(lean_object* v_a_24_, lean_object* v_b_25_){
_start:
{
uint8_t v_res_26_; lean_object* v_r_27_; 
v_res_26_ = lp_TensorEngine_TensorEngine_Rules_decEqLoopSC___lam__0(v_a_24_, v_b_25_);
v_r_27_ = lean_box(v_res_26_);
return v_r_27_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_decEqLoopSC___closed__1(void){
_start:
{
lean_object* v___f_29_; lean_object* v___x_30_; lean_object* v___x_31_; 
v___f_29_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_decEqLoopSC___closed__0));
v___x_30_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_decEqStreamsSC___boxed), 2, 0);
v___x_31_ = lean_alloc_closure((void*)(l_instDecidableEqProd___boxed), 6, 4);
lean_closure_set(v___x_31_, 0, lean_box(0));
lean_closure_set(v___x_31_, 1, lean_box(0));
lean_closure_set(v___x_31_, 2, v___x_30_);
lean_closure_set(v___x_31_, 3, v___f_29_);
return v___x_31_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqLoopSC(lean_object* v_a_32_, lean_object* v_b_33_){
_start:
{
lean_object* v___x_34_; uint8_t v___x_35_; 
v___x_34_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_decEqLoopSC___closed__1, &lp_TensorEngine_TensorEngine_Rules_decEqLoopSC___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_decEqLoopSC___closed__1);
v___x_35_ = l_Option_instDecidableEq___redArg(v___x_34_, v_a_32_, v_b_33_);
return v___x_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqLoopSC___boxed(lean_object* v_a_36_, lean_object* v_b_37_){
_start:
{
uint8_t v_res_38_; lean_object* v_r_39_; 
v_res_38_ = lp_TensorEngine_TensorEngine_Rules_decEqLoopSC(v_a_36_, v_b_37_);
v_r_39_ = lean_box(v_res_38_);
return v_r_39_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Sweep(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_ExamplesMore(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_SweepSlow(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Sweep(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_ExamplesMore(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
