// Lean compiler output
// Module: TensorEngine.Proofs.AdamSdeLimit.Step
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AdamSde.Moments public import TensorEngine.Proofs.AdamSde.ResponseUniform public import TensorEngine.Proofs.AdamSdeLimit.Coord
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* l_Fin_cases___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00NNReal_instSemiring_spec__2_spec__3_spec__4_spec__5(lean_object*);
lean_object* lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___lam__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___lam__0___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___lam__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___lam__4(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___lam__4___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0(lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___lam__0___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__5;
static lean_once_cell_t lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__6;
static lean_once_cell_t lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__9;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1_spec__3___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1_spec__3___redArg___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1_spec__3___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1_spec__3(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___lam__0(lean_object* v___y_1_){
_start:
{
lean_internal_panic_unreachable();
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___lam__0___boxed(lean_object* v___y_2_){
_start:
{
lean_object* v_res_3_; 
v_res_3_ = lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___lam__0(v___y_2_);
lean_dec(v___y_2_);
return v_res_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___lam__1(lean_object* v___x_4_, lean_object* v___f_5_, lean_object* v___y_6_){
_start:
{
lean_object* v___x_7_; 
v___x_7_ = l_Fin_cases___redArg(v___x_4_, v___f_5_, v___y_6_);
return v___x_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___lam__1___boxed(lean_object* v___x_8_, lean_object* v___f_9_, lean_object* v___y_10_){
_start:
{
lean_object* v_res_11_; 
v_res_11_ = lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___lam__1(v___x_8_, v___f_9_, v___y_10_);
lean_dec(v___y_10_);
lean_dec(v___x_8_);
return v_res_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___lam__4(lean_object* v___f_12_, lean_object* v___f_13_, lean_object* v___y_14_){
_start:
{
lean_object* v___x_15_; 
v___x_15_ = l_Fin_cases___redArg(v___f_12_, v___f_13_, v___y_14_);
return v___x_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___lam__4___boxed(lean_object* v___f_16_, lean_object* v___f_17_, lean_object* v___y_18_){
_start:
{
lean_object* v_res_19_; 
v_res_19_ = lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___lam__4(v___f_16_, v___f_17_, v___y_18_);
lean_dec(v___y_18_);
lean_dec_ref(v___f_16_);
return v_res_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1___lam__0(lean_object* v___x_20_, lean_object* v_x_21_){
_start:
{
lean_inc_ref(v___x_20_);
return v___x_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1___lam__0___boxed(lean_object* v___x_22_, lean_object* v_x_23_){
_start:
{
lean_object* v_res_24_; 
v_res_24_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1___lam__0(v___x_22_, v_x_23_);
lean_dec(v_x_23_);
lean_dec_ref(v___x_22_);
return v_res_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1(lean_object* v_a_25_){
_start:
{
lean_object* v___x_26_; lean_object* v___f_27_; 
v___x_26_ = lp_mathlib_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00NNReal_instSemiring_spec__2_spec__3_spec__4_spec__5(v_a_25_);
v___f_27_ = lean_alloc_closure((void*)(lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1___lam__0___boxed), 2, 1);
lean_closure_set(v___f_27_, 0, v___x_26_);
return v___f_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0(lean_object* v_a_28_){
_start:
{
lean_object* v___x_29_; 
v___x_29_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1(v_a_28_);
return v___x_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0(lean_object* v_a_30_){
_start:
{
lean_object* v___x_31_; 
v___x_31_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1(v_a_30_);
return v___x_31_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__1(void){
_start:
{
lean_object* v___x_33_; lean_object* v___x_34_; 
v___x_33_ = lean_unsigned_to_nat(2u);
v___x_34_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1(v___x_33_);
return v___x_34_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__2(void){
_start:
{
lean_object* v___x_35_; lean_object* v___x_36_; 
v___x_35_ = lean_unsigned_to_nat(4u);
v___x_36_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1(v___x_35_);
return v___x_36_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__3(void){
_start:
{
lean_object* v___x_37_; lean_object* v___x_38_; 
v___x_37_ = lean_unsigned_to_nat(12u);
v___x_38_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1(v___x_37_);
return v___x_38_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__4(void){
_start:
{
lean_object* v___x_39_; lean_object* v___x_40_; 
v___x_39_ = lean_unsigned_to_nat(8u);
v___x_40_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1(v___x_39_);
return v___x_40_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__5(void){
_start:
{
lean_object* v___x_41_; lean_object* v___x_42_; 
v___x_41_ = lean_unsigned_to_nat(30u);
v___x_42_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1(v___x_41_);
return v___x_42_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__6(void){
_start:
{
lean_object* v___x_43_; lean_object* v___x_44_; 
v___x_43_ = lean_unsigned_to_nat(40u);
v___x_44_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1(v___x_43_);
return v___x_44_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__7(void){
_start:
{
lean_object* v___f_45_; lean_object* v___x_46_; lean_object* v___f_47_; 
v___f_45_ = ((lean_object*)(lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__0));
v___x_46_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___f_47_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___lam__1___boxed), 3, 2);
lean_closure_set(v___f_47_, 0, v___x_46_);
lean_closure_set(v___f_47_, 1, v___f_45_);
return v___f_47_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__8(void){
_start:
{
lean_object* v___f_48_; lean_object* v___x_49_; lean_object* v___f_50_; 
v___f_48_ = lean_obj_once(&lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__7, &lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__7_once, _init_lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__7);
v___x_49_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___f_50_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___lam__1___boxed), 3, 2);
lean_closure_set(v___f_50_, 0, v___x_49_);
lean_closure_set(v___f_50_, 1, v___f_48_);
return v___f_50_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__9(void){
_start:
{
lean_object* v___f_51_; lean_object* v___x_52_; lean_object* v___f_53_; 
v___f_51_ = lean_obj_once(&lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__8, &lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__8_once, _init_lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__8);
v___x_52_ = lean_obj_once(&lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__1, &lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__1_once, _init_lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__1);
v___f_53_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___lam__1___boxed), 3, 2);
lean_closure_set(v___f_53_, 0, v___x_52_);
lean_closure_set(v___f_53_, 1, v___f_51_);
return v___f_53_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift(lean_object* v_s_54_, lean_object* v_a_55_){
_start:
{
lean_object* v___x_56_; lean_object* v___x_57_; lean_object* v___x_58_; lean_object* v___x_59_; lean_object* v___f_60_; lean_object* v___x_61_; lean_object* v___x_62_; lean_object* v___x_63_; lean_object* v___f_64_; lean_object* v___f_65_; lean_object* v___x_66_; lean_object* v___x_67_; lean_object* v___x_68_; lean_object* v___f_69_; lean_object* v___x_70_; lean_object* v___f_71_; lean_object* v___f_72_; lean_object* v___x_73_; lean_object* v___x_74_; lean_object* v___f_75_; lean_object* v___f_76_; lean_object* v___x_77_; lean_object* v___x_78_; lean_object* v___x_79_; lean_object* v___f_80_; lean_object* v___f_81_; lean_object* v___f_82_; lean_object* v___f_83_; lean_object* v___f_84_; lean_object* v___f_85_; lean_object* v___f_86_; lean_object* v___f_87_; lean_object* v___f_88_; lean_object* v___x_89_; 
v___x_56_ = lean_unsigned_to_nat(2u);
v___x_57_ = lean_obj_once(&lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__1, &lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__1_once, _init_lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__1);
v___x_58_ = lean_unsigned_to_nat(6u);
lean_inc_n(v_s_54_, 6);
v___x_59_ = lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(v___x_58_, v_s_54_);
v___f_60_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_60_, 0, v___x_57_);
lean_closure_set(v___f_60_, 1, v___x_59_);
v___x_61_ = lean_unsigned_to_nat(4u);
v___x_62_ = lean_obj_once(&lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__2, &lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__2_once, _init_lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__2);
v___x_63_ = lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(v___x_56_, v_s_54_);
lean_inc(v___x_63_);
v___f_64_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_64_, 0, v___x_62_);
lean_closure_set(v___f_64_, 1, v___x_63_);
v___f_65_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_65_, 0, v___f_60_);
lean_closure_set(v___f_65_, 1, v___f_64_);
v___x_66_ = lean_obj_once(&lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__3, &lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__3_once, _init_lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__3);
v___x_67_ = lean_unsigned_to_nat(5u);
v___x_68_ = lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(v___x_67_, v_s_54_);
v___f_69_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_69_, 0, v___x_66_);
lean_closure_set(v___f_69_, 1, v___x_68_);
v___x_70_ = lean_obj_once(&lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__4, &lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__4_once, _init_lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__4);
v___f_71_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_71_, 0, v___x_70_);
lean_closure_set(v___f_71_, 1, v_s_54_);
v___f_72_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_72_, 0, v___f_69_);
lean_closure_set(v___f_72_, 1, v___f_71_);
v___x_73_ = lean_obj_once(&lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__5, &lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__5_once, _init_lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__5);
v___x_74_ = lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(v___x_61_, v_s_54_);
v___f_75_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_75_, 0, v___x_73_);
lean_closure_set(v___f_75_, 1, v___x_74_);
v___f_76_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_76_, 0, v___f_75_);
lean_closure_set(v___f_76_, 1, v___x_62_);
v___x_77_ = lean_obj_once(&lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__6, &lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__6_once, _init_lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__6);
v___x_78_ = lean_unsigned_to_nat(3u);
v___x_79_ = lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(v___x_78_, v_s_54_);
v___f_80_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_80_, 0, v___x_77_);
lean_closure_set(v___f_80_, 1, v___x_79_);
v___f_81_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_81_, 0, v___x_73_);
lean_closure_set(v___f_81_, 1, v___x_63_);
v___f_82_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_82_, 0, v___x_66_);
lean_closure_set(v___f_82_, 1, v_s_54_);
v___f_83_ = lean_obj_once(&lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__9, &lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__9_once, _init_lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___closed__9);
v___f_84_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___lam__4___boxed), 3, 2);
lean_closure_set(v___f_84_, 0, v___f_82_);
lean_closure_set(v___f_84_, 1, v___f_83_);
v___f_85_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___lam__4___boxed), 3, 2);
lean_closure_set(v___f_85_, 0, v___f_81_);
lean_closure_set(v___f_85_, 1, v___f_84_);
v___f_86_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___lam__4___boxed), 3, 2);
lean_closure_set(v___f_86_, 0, v___f_80_);
lean_closure_set(v___f_86_, 1, v___f_85_);
v___f_87_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___lam__4___boxed), 3, 2);
lean_closure_set(v___f_87_, 0, v___f_76_);
lean_closure_set(v___f_87_, 1, v___f_86_);
v___f_88_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___lam__4___boxed), 3, 2);
lean_closure_set(v___f_88_, 0, v___f_72_);
lean_closure_set(v___f_88_, 1, v___f_87_);
v___x_89_ = l_Fin_cases___redArg(v___f_65_, v___f_88_, v_a_55_);
lean_dec_ref(v___f_65_);
return v___x_89_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift___boxed(lean_object* v_s_90_, lean_object* v_a_91_){
_start:
{
lean_object* v_res_92_; 
v_res_92_ = lp_TensorEngine_TensorEngine_AdamSdeLimit_polyShift(v_s_90_, v_a_91_);
lean_dec(v_a_91_);
return v_res_92_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1_spec__3___redArg___lam__0(lean_object* v_x_93_, lean_object* v_x_94_){
_start:
{
lean_inc_ref(v_x_93_);
return v_x_93_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1_spec__3___redArg___lam__0___boxed(lean_object* v_x_95_, lean_object* v_x_96_){
_start:
{
lean_object* v_res_97_; 
v_res_97_ = lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1_spec__3___redArg___lam__0(v_x_95_, v_x_96_);
lean_dec(v_x_96_);
lean_dec_ref(v_x_95_);
return v_res_97_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1_spec__3___redArg(lean_object* v_x_98_){
_start:
{
lean_object* v___f_99_; 
v___f_99_ = lean_alloc_closure((void*)(lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1_spec__3___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_99_, 0, v_x_98_);
return v___f_99_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1_spec__3(lean_object* v_inst_100_, lean_object* v_inst_101_, lean_object* v_x_102_){
_start:
{
lean_object* v___f_103_; 
v___f_103_ = lean_alloc_closure((void*)(lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_AdamSdeLimit_polyShift_spec__0_spec__0_spec__1_spec__3___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_103_, 0, v_x_102_);
return v___f_103_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamSde_Moments(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamSde_ResponseUniform(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamSdeLimit_Coord(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamSdeLimit_Step(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AdamSde_Moments(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamSde_ResponseUniform(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamSdeLimit_Coord(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
