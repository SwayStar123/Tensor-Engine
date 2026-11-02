// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Training.FlatEdge
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.Training.AdamMove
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
lean_object* lp_mathlib___private_Mathlib_Basic_Real_Basic_0__Real_neg(lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lp_mathlib_Equiv_refl(lean_object*);
lean_object* lp_mathlib_Equiv_piCongrRight___redArg(lean_object*);
static lean_once_cell_t lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Training_rowFlip_spec__1___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Training_rowFlip_spec__1___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Training_rowFlip_spec__1;
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piCongrRight___at___00TensorEngine_Programs_Training_rowFlip_spec__2___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piCongrRight___at___00TensorEngine_Programs_Training_rowFlip_spec__2(lean_object*);
static const lean_closure_object lp_TensorEngine_Equiv_neg___at___00MeasurableEquiv_neg___at___00TensorEngine_Programs_Training_rowFlip_spec__0_spec__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_mathlib___private_Mathlib_Basic_Real_Basic_0__Real_neg, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_Equiv_neg___at___00MeasurableEquiv_neg___at___00TensorEngine_Programs_Training_rowFlip_spec__0_spec__0___closed__0 = (const lean_object*)&lp_TensorEngine_Equiv_neg___at___00MeasurableEquiv_neg___at___00TensorEngine_Programs_Training_rowFlip_spec__0_spec__0___closed__0_value;
static const lean_ctor_object lp_TensorEngine_Equiv_neg___at___00MeasurableEquiv_neg___at___00TensorEngine_Programs_Training_rowFlip_spec__0_spec__0___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_Equiv_neg___at___00MeasurableEquiv_neg___at___00TensorEngine_Programs_Training_rowFlip_spec__0_spec__0___closed__0_value),((lean_object*)&lp_TensorEngine_Equiv_neg___at___00MeasurableEquiv_neg___at___00TensorEngine_Programs_Training_rowFlip_spec__0_spec__0___closed__0_value)}};
static const lean_object* lp_TensorEngine_Equiv_neg___at___00MeasurableEquiv_neg___at___00TensorEngine_Programs_Training_rowFlip_spec__0_spec__0___closed__1 = (const lean_object*)&lp_TensorEngine_Equiv_neg___at___00MeasurableEquiv_neg___at___00TensorEngine_Programs_Training_rowFlip_spec__0_spec__0___closed__1_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_Equiv_neg___at___00MeasurableEquiv_neg___at___00TensorEngine_Programs_Training_rowFlip_spec__0_spec__0 = (const lean_object*)&lp_TensorEngine_Equiv_neg___at___00MeasurableEquiv_neg___at___00TensorEngine_Programs_Training_rowFlip_spec__0_spec__0___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_neg___at___00TensorEngine_Programs_Training_rowFlip_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Training_rowFlip___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Training_rowFlip___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Training_rowFlip(lean_object*);
static lean_object* _init_lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Training_rowFlip_spec__1___closed__0(void){
_start:
{
lean_object* v___x_1_; 
v___x_1_ = lp_mathlib_Equiv_refl(lean_box(0));
return v___x_1_;
}
}
static lean_object* _init_lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Training_rowFlip_spec__1(void){
_start:
{
lean_object* v___x_2_; 
v___x_2_ = lean_obj_once(&lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Training_rowFlip_spec__1___closed__0, &lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Training_rowFlip_spec__1___closed__0_once, _init_lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Training_rowFlip_spec__1___closed__0);
return v___x_2_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piCongrRight___at___00TensorEngine_Programs_Training_rowFlip_spec__2___lam__0(lean_object* v_e_3_, lean_object* v_a_4_){
_start:
{
lean_object* v___x_5_; 
v___x_5_ = lean_apply_1(v_e_3_, v_a_4_);
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piCongrRight___at___00TensorEngine_Programs_Training_rowFlip_spec__2(lean_object* v_e_6_){
_start:
{
lean_object* v___f_7_; lean_object* v___x_8_; 
v___f_7_ = lean_alloc_closure((void*)(lp_TensorEngine_MeasurableEquiv_piCongrRight___at___00TensorEngine_Programs_Training_rowFlip_spec__2___lam__0), 2, 1);
lean_closure_set(v___f_7_, 0, v_e_6_);
v___x_8_ = lp_mathlib_Equiv_piCongrRight___redArg(v___f_7_);
return v___x_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_neg___at___00TensorEngine_Programs_Training_rowFlip_spec__0(lean_object* v_inst_13_){
_start:
{
lean_object* v___x_14_; 
v___x_14_ = ((lean_object*)(lp_TensorEngine_Equiv_neg___at___00MeasurableEquiv_neg___at___00TensorEngine_Programs_Training_rowFlip_spec__0_spec__0));
return v___x_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Training_rowFlip___lam__0(lean_object* v_d_15_, lean_object* v_i_16_){
_start:
{
uint8_t v___x_17_; 
v___x_17_ = lean_nat_dec_eq(v_i_16_, v_d_15_);
if (v___x_17_ == 0)
{
lean_object* v___x_18_; 
v___x_18_ = ((lean_object*)(lp_TensorEngine_Equiv_neg___at___00MeasurableEquiv_neg___at___00TensorEngine_Programs_Training_rowFlip_spec__0_spec__0));
return v___x_18_;
}
else
{
lean_object* v___x_19_; 
v___x_19_ = lean_obj_once(&lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Training_rowFlip_spec__1___closed__0, &lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Training_rowFlip_spec__1___closed__0_once, _init_lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Training_rowFlip_spec__1___closed__0);
return v___x_19_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Training_rowFlip___lam__0___boxed(lean_object* v_d_20_, lean_object* v_i_21_){
_start:
{
lean_object* v_res_22_; 
v_res_22_ = lp_TensorEngine_TensorEngine_Programs_Training_rowFlip___lam__0(v_d_20_, v_i_21_);
lean_dec(v_i_21_);
lean_dec(v_d_20_);
return v_res_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Training_rowFlip(lean_object* v_d_23_){
_start:
{
lean_object* v___f_24_; lean_object* v___x_25_; 
v___f_24_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Training_rowFlip___lam__0___boxed), 2, 1);
lean_closure_set(v___f_24_, 0, v_d_23_);
v___x_25_ = lp_TensorEngine_MeasurableEquiv_piCongrRight___at___00TensorEngine_Programs_Training_rowFlip_spec__2(v___f_24_);
return v___x_25_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Training_AdamMove(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Training_FlatEdge(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Training_AdamMove(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Training_rowFlip_spec__1 = _init_lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Training_rowFlip_spec__1();
lean_mark_persistent(lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Training_rowFlip_spec__1);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
