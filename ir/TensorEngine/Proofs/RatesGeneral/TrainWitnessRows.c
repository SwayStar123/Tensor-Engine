// Lean compiler output
// Module: TensorEngine.Proofs.RatesGeneral.TrainWitnessRows
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.General.X.MCalc public import TensorEngine.Proofs.Programs.General.X.MlpTExec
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(lean_object*, lean_object*);
lean_object* lp_mathlib_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00NNReal_instSemiring_spec__2_spec__3_spec__4_spec__5(lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_abs___at___00EReal_abs_spec__0(lean_object*);
uint8_t lp_TensorEngine_TensorEngine_Programs_GenX_tTr(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_tMat(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_tPsi(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_tPhi(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_Mt(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_Mt___boxed(lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_RatesGen_Tt(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_Tt___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_lAct(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_lAct___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_lDact(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_lDact___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_lDl(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_RatesGen_Ph___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_RatesGen_lAct___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_RatesGen_Ph___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_RatesGen_Ph___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_RatesGen_Ph___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_RatesGen_lDact___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_RatesGen_Ph___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_RatesGen_Ph___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_Ph(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_Ps(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_pivV(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_pivV___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0_spec__0_spec__1___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0_spec__0_spec__1___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0_spec__0_spec__1(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0(lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_RatesGen_momV___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_RatesGen_momV___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_momV(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_momV___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0_spec__0_spec__1_spec__3___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0_spec__0_spec__1_spec__3___redArg___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0_spec__0_spec__1_spec__3___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0_spec__0_spec__1_spec__3(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_lL(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_lL___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_lC(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_lC___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_lM(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_lM___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_Zv(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_Xv(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_Xv___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_Mt(lean_object* v_k_1_){
_start:
{
lean_object* v___x_2_; lean_object* v___x_3_; 
v___x_2_ = lean_unsigned_to_nat(1u);
v___x_3_ = lp_TensorEngine_TensorEngine_Programs_GenX_tMat(v___x_2_, v_k_1_);
return v___x_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_Mt___boxed(lean_object* v_k_4_){
_start:
{
lean_object* v_res_5_; 
v_res_5_ = lp_TensorEngine_TensorEngine_RatesGen_Mt(v_k_4_);
lean_dec(v_k_4_);
return v_res_5_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_RatesGen_Tt(lean_object* v_k_6_){
_start:
{
lean_object* v___x_7_; uint8_t v___x_8_; 
v___x_7_ = lean_unsigned_to_nat(1u);
v___x_8_ = lp_TensorEngine_TensorEngine_Programs_GenX_tTr(v___x_7_, v_k_6_);
return v___x_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_Tt___boxed(lean_object* v_k_9_){
_start:
{
uint8_t v_res_10_; lean_object* v_r_11_; 
v_res_10_ = lp_TensorEngine_TensorEngine_RatesGen_Tt(v_k_9_);
lean_dec(v_k_9_);
v_r_11_ = lean_box(v_res_10_);
return v_r_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_lAct(lean_object* v_x_12_){
_start:
{
lean_inc(v_x_12_);
return v_x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_lAct___boxed(lean_object* v_x_13_){
_start:
{
lean_object* v_res_14_; 
v_res_14_ = lp_TensorEngine_TensorEngine_RatesGen_lAct(v_x_13_);
lean_dec(v_x_13_);
return v_res_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_lDact(lean_object* v_x_15_){
_start:
{
lean_object* v___x_16_; 
v___x_16_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_lDact___boxed(lean_object* v_x_17_){
_start:
{
lean_object* v_res_18_; 
v_res_18_ = lp_TensorEngine_TensorEngine_RatesGen_lDact(v_x_17_);
lean_dec(v_x_17_);
return v_res_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_lDl(lean_object* v_y_19_, lean_object* v_f_20_){
_start:
{
lean_object* v___f_21_; lean_object* v___f_22_; 
v___f_21_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_21_, 0, v_y_19_);
v___f_22_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_22_, 0, v_f_20_);
lean_closure_set(v___f_22_, 1, v___f_21_);
return v___f_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_Ph(lean_object* v_y_25_, lean_object* v_00_u03b7_26_, lean_object* v_k_27_, lean_object* v_a_28_, lean_object* v_a_29_){
_start:
{
lean_object* v___x_30_; lean_object* v___x_31_; lean_object* v___x_32_; lean_object* v___x_33_; lean_object* v___x_34_; 
v___x_30_ = ((lean_object*)(lp_TensorEngine_TensorEngine_RatesGen_Ph___closed__0));
v___x_31_ = ((lean_object*)(lp_TensorEngine_TensorEngine_RatesGen_Ph___closed__1));
v___x_32_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_RatesGen_lDl), 2, 1);
lean_closure_set(v___x_32_, 0, v_y_25_);
v___x_33_ = lean_unsigned_to_nat(1u);
v___x_34_ = lp_TensorEngine_TensorEngine_Programs_GenX_tPhi(v___x_30_, v___x_31_, v___x_32_, v_00_u03b7_26_, v___x_33_, v_k_27_, v_a_28_, v_a_29_);
return v___x_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_Ps(lean_object* v_y_35_, lean_object* v_00_u03b7_36_, lean_object* v_k_37_, lean_object* v_a_38_, lean_object* v_a_39_){
_start:
{
lean_object* v___x_40_; lean_object* v___x_41_; lean_object* v___x_42_; lean_object* v___x_43_; lean_object* v___x_44_; 
v___x_40_ = ((lean_object*)(lp_TensorEngine_TensorEngine_RatesGen_Ph___closed__0));
v___x_41_ = ((lean_object*)(lp_TensorEngine_TensorEngine_RatesGen_Ph___closed__1));
v___x_42_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_RatesGen_lDl), 2, 1);
lean_closure_set(v___x_42_, 0, v_y_35_);
v___x_43_ = lean_unsigned_to_nat(1u);
v___x_44_ = lp_TensorEngine_TensorEngine_Programs_GenX_tPsi(v___x_40_, v___x_41_, v___x_42_, v_00_u03b7_36_, v___x_43_, v_k_37_, v_a_38_, v_a_39_);
return v___x_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_pivV(lean_object* v_y_45_, lean_object* v_00_u03b7_46_, lean_object* v_s_47_){
_start:
{
lean_object* v___x_48_; uint8_t v___x_49_; 
v___x_48_ = lean_unsigned_to_nat(6u);
v___x_49_ = lean_nat_dec_eq(v_s_47_, v___x_48_);
if (v___x_49_ == 0)
{
lean_object* v___x_50_; uint8_t v___x_51_; 
v___x_50_ = lean_unsigned_to_nat(8u);
v___x_51_ = lean_nat_dec_eq(v_s_47_, v___x_50_);
if (v___x_51_ == 0)
{
lean_object* v___x_52_; 
lean_dec(v_00_u03b7_46_);
lean_dec(v_y_45_);
v___x_52_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_52_;
}
else
{
lean_object* v___f_53_; lean_object* v___x_54_; 
v___f_53_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_53_, 0, v_00_u03b7_46_);
lean_closure_set(v___f_53_, 1, v_y_45_);
v___x_54_ = lp_mathlib_abs___at___00EReal_abs_spec__0(v___f_53_);
return v___x_54_;
}
}
else
{
lean_object* v___x_55_; 
lean_dec(v_00_u03b7_46_);
v___x_55_ = lp_mathlib_abs___at___00EReal_abs_spec__0(v_y_45_);
return v___x_55_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_pivV___boxed(lean_object* v_y_56_, lean_object* v_00_u03b7_57_, lean_object* v_s_58_){
_start:
{
lean_object* v_res_59_; 
v_res_59_ = lp_TensorEngine_TensorEngine_RatesGen_pivV(v_y_56_, v_00_u03b7_57_, v_s_58_);
lean_dec(v_s_58_);
return v_res_59_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0_spec__0_spec__1___lam__0(lean_object* v___x_60_, lean_object* v_x_61_){
_start:
{
lean_inc_ref(v___x_60_);
return v___x_60_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0_spec__0_spec__1___lam__0___boxed(lean_object* v___x_62_, lean_object* v_x_63_){
_start:
{
lean_object* v_res_64_; 
v_res_64_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0_spec__0_spec__1___lam__0(v___x_62_, v_x_63_);
lean_dec(v_x_63_);
lean_dec_ref(v___x_62_);
return v_res_64_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0_spec__0_spec__1(lean_object* v_a_65_){
_start:
{
lean_object* v___x_66_; lean_object* v___f_67_; 
v___x_66_ = lp_mathlib_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00NNReal_instSemiring_spec__2_spec__3_spec__4_spec__5(v_a_65_);
v___f_67_ = lean_alloc_closure((void*)(lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0_spec__0_spec__1___lam__0___boxed), 2, 1);
lean_closure_set(v___f_67_, 0, v___x_66_);
return v___f_67_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0_spec__0(lean_object* v_a_68_){
_start:
{
lean_object* v___x_69_; 
v___x_69_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0_spec__0_spec__1(v_a_68_);
return v___x_69_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0(lean_object* v_a_70_){
_start:
{
lean_object* v___x_71_; 
v___x_71_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0_spec__0_spec__1(v_a_70_);
return v___x_71_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_RatesGen_momV___closed__0(void){
_start:
{
lean_object* v___x_72_; lean_object* v___x_73_; 
v___x_72_ = lean_unsigned_to_nat(3u);
v___x_73_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0_spec__0_spec__1(v___x_72_);
return v___x_73_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_momV(lean_object* v_y_74_, lean_object* v_00_u03b7_75_, lean_object* v_s_76_){
_start:
{
lean_object* v___x_77_; uint8_t v___x_78_; 
v___x_77_ = lean_unsigned_to_nat(7u);
v___x_78_ = lean_nat_dec_eq(v_s_76_, v___x_77_);
if (v___x_78_ == 0)
{
lean_object* v___x_79_; uint8_t v___x_80_; 
v___x_79_ = lean_unsigned_to_nat(9u);
v___x_80_ = lean_nat_dec_eq(v_s_76_, v___x_79_);
if (v___x_80_ == 0)
{
lean_object* v___x_81_; uint8_t v___x_82_; 
v___x_81_ = lean_unsigned_to_nat(10u);
v___x_82_ = lean_nat_dec_eq(v_s_76_, v___x_81_);
if (v___x_82_ == 0)
{
lean_object* v___x_83_; 
lean_dec(v_00_u03b7_75_);
lean_dec(v_y_74_);
v___x_83_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_83_;
}
else
{
lean_object* v___x_84_; lean_object* v___x_85_; lean_object* v___x_86_; lean_object* v___x_87_; lean_object* v___f_88_; lean_object* v___f_89_; lean_object* v___f_90_; lean_object* v___f_91_; 
v___x_84_ = lean_unsigned_to_nat(2u);
v___x_85_ = lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(v___x_84_, v_y_74_);
v___x_86_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___x_87_ = lean_obj_once(&lp_TensorEngine_TensorEngine_RatesGen_momV___closed__0, &lp_TensorEngine_TensorEngine_RatesGen_momV___closed__0_once, _init_lp_TensorEngine_TensorEngine_RatesGen_momV___closed__0);
v___f_88_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_88_, 0, v___x_87_);
lean_closure_set(v___f_88_, 1, v_00_u03b7_75_);
v___f_89_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_89_, 0, v___f_88_);
v___f_90_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_90_, 0, v___x_86_);
lean_closure_set(v___f_90_, 1, v___f_89_);
v___f_91_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_91_, 0, v___x_85_);
lean_closure_set(v___f_91_, 1, v___f_90_);
return v___f_91_;
}
}
else
{
lean_object* v___x_92_; lean_object* v___f_93_; lean_object* v___f_94_; 
v___x_92_ = lean_obj_once(&lp_TensorEngine_TensorEngine_RatesGen_momV___closed__0, &lp_TensorEngine_TensorEngine_RatesGen_momV___closed__0_once, _init_lp_TensorEngine_TensorEngine_RatesGen_momV___closed__0);
v___f_93_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_93_, 0, v___x_92_);
lean_closure_set(v___f_93_, 1, v_00_u03b7_75_);
v___f_94_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_94_, 0, v___f_93_);
lean_closure_set(v___f_94_, 1, v_y_74_);
return v___f_94_;
}
}
else
{
lean_object* v___x_95_; 
lean_dec(v_00_u03b7_75_);
lean_dec(v_y_74_);
v___x_95_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_95_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_momV___boxed(lean_object* v_y_96_, lean_object* v_00_u03b7_97_, lean_object* v_s_98_){
_start:
{
lean_object* v_res_99_; 
v_res_99_ = lp_TensorEngine_TensorEngine_RatesGen_momV(v_y_96_, v_00_u03b7_97_, v_s_98_);
lean_dec(v_s_98_);
return v_res_99_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0_spec__0_spec__1_spec__3___redArg___lam__0(lean_object* v_x_100_, lean_object* v_x_101_){
_start:
{
lean_inc_ref(v_x_100_);
return v_x_100_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0_spec__0_spec__1_spec__3___redArg___lam__0___boxed(lean_object* v_x_102_, lean_object* v_x_103_){
_start:
{
lean_object* v_res_104_; 
v_res_104_ = lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0_spec__0_spec__1_spec__3___redArg___lam__0(v_x_102_, v_x_103_);
lean_dec(v_x_103_);
lean_dec_ref(v_x_102_);
return v_res_104_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0_spec__0_spec__1_spec__3___redArg(lean_object* v_x_105_){
_start:
{
lean_object* v___f_106_; 
v___f_106_ = lean_alloc_closure((void*)(lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0_spec__0_spec__1_spec__3___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_106_, 0, v_x_105_);
return v___f_106_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0_spec__0_spec__1_spec__3(lean_object* v_inst_107_, lean_object* v_inst_108_, lean_object* v_x_109_){
_start:
{
lean_object* v___f_110_; 
v___f_110_ = lean_alloc_closure((void*)(lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesGen_momV_spec__0_spec__0_spec__1_spec__3___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_110_, 0, v_x_109_);
return v___f_110_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_lL(lean_object* v_y_111_, lean_object* v_00_u03b7_112_, lean_object* v_s_113_, lean_object* v_t_114_){
_start:
{
uint8_t v___x_115_; 
v___x_115_ = lean_nat_dec_eq(v_t_114_, v_s_113_);
if (v___x_115_ == 0)
{
lean_object* v___x_116_; uint8_t v___x_117_; 
lean_dec(v_00_u03b7_112_);
lean_dec(v_y_111_);
v___x_116_ = lean_unsigned_to_nat(8u);
v___x_117_ = lean_nat_dec_eq(v_s_113_, v___x_116_);
if (v___x_117_ == 0)
{
lean_object* v___x_118_; 
v___x_118_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_118_;
}
else
{
lean_object* v___x_119_; uint8_t v___x_120_; 
v___x_119_ = lean_unsigned_to_nat(3u);
v___x_120_ = lean_nat_dec_eq(v_t_114_, v___x_119_);
if (v___x_120_ == 0)
{
lean_object* v___x_121_; 
v___x_121_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_121_;
}
else
{
lean_object* v___x_122_; 
v___x_122_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_122_;
}
}
}
else
{
lean_object* v___x_123_; 
v___x_123_ = lp_TensorEngine_TensorEngine_RatesGen_pivV(v_y_111_, v_00_u03b7_112_, v_s_113_);
return v___x_123_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_lL___boxed(lean_object* v_y_124_, lean_object* v_00_u03b7_125_, lean_object* v_s_126_, lean_object* v_t_127_){
_start:
{
lean_object* v_res_128_; 
v_res_128_ = lp_TensorEngine_TensorEngine_RatesGen_lL(v_y_124_, v_00_u03b7_125_, v_s_126_, v_t_127_);
lean_dec(v_t_127_);
lean_dec(v_s_126_);
return v_res_128_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_lC(lean_object* v_y_129_, lean_object* v_00_u03b7_130_, lean_object* v_s_131_, lean_object* v_t_132_){
_start:
{
lean_object* v___x_133_; uint8_t v___x_134_; 
v___x_133_ = lean_unsigned_to_nat(8u);
v___x_134_ = lean_nat_dec_eq(v_s_131_, v___x_133_);
if (v___x_134_ == 0)
{
lean_object* v___x_135_; 
lean_dec(v_00_u03b7_130_);
lean_dec(v_y_129_);
v___x_135_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_135_;
}
else
{
lean_object* v___x_136_; uint8_t v___x_137_; 
v___x_136_ = lean_unsigned_to_nat(6u);
v___x_137_ = lean_nat_dec_eq(v_t_132_, v___x_136_);
if (v___x_137_ == 0)
{
lean_object* v___x_138_; 
lean_dec(v_00_u03b7_130_);
lean_dec(v_y_129_);
v___x_138_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_138_;
}
else
{
lean_object* v___x_139_; lean_object* v___f_140_; lean_object* v___f_141_; 
v___x_139_ = lp_mathlib_abs___at___00EReal_abs_spec__0(v_y_129_);
v___f_140_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_140_, 0, v_00_u03b7_130_);
lean_closure_set(v___f_140_, 1, v___x_139_);
v___f_141_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_141_, 0, v___f_140_);
return v___f_141_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_lC___boxed(lean_object* v_y_142_, lean_object* v_00_u03b7_143_, lean_object* v_s_144_, lean_object* v_t_145_){
_start:
{
lean_object* v_res_146_; 
v_res_146_ = lp_TensorEngine_TensorEngine_RatesGen_lC(v_y_142_, v_00_u03b7_143_, v_s_144_, v_t_145_);
lean_dec(v_t_145_);
lean_dec(v_s_144_);
return v_res_146_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_lM(lean_object* v_y_147_, lean_object* v_00_u03b7_148_, lean_object* v_s_149_, lean_object* v_t_150_){
_start:
{
uint8_t v___x_151_; 
v___x_151_ = lean_nat_dec_eq(v_t_150_, v_s_149_);
if (v___x_151_ == 0)
{
lean_object* v___x_152_; 
lean_dec(v_00_u03b7_148_);
lean_dec(v_y_147_);
v___x_152_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_152_;
}
else
{
lean_object* v___x_153_; 
v___x_153_ = lp_TensorEngine_TensorEngine_RatesGen_momV(v_y_147_, v_00_u03b7_148_, v_s_149_);
return v___x_153_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_lM___boxed(lean_object* v_y_154_, lean_object* v_00_u03b7_155_, lean_object* v_s_156_, lean_object* v_t_157_){
_start:
{
lean_object* v_res_158_; 
v_res_158_ = lp_TensorEngine_TensorEngine_RatesGen_lM(v_y_154_, v_00_u03b7_155_, v_s_156_, v_t_157_);
lean_dec(v_t_157_);
lean_dec(v_s_156_);
return v_res_158_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_Zv(lean_object* v_y_159_, lean_object* v_00_u03b7_160_, lean_object* v_k_161_, lean_object* v_e_162_){
_start:
{
lean_object* v___x_163_; uint8_t v___x_164_; 
v___x_163_ = lean_unsigned_to_nat(6u);
v___x_164_ = lean_nat_dec_eq(v_k_161_, v___x_163_);
if (v___x_164_ == 0)
{
lean_object* v___x_165_; uint8_t v___x_166_; 
v___x_165_ = lean_unsigned_to_nat(8u);
v___x_166_ = lean_nat_dec_eq(v_k_161_, v___x_165_);
if (v___x_166_ == 0)
{
lean_object* v___x_167_; 
lean_dec(v_00_u03b7_160_);
lean_dec(v_y_159_);
v___x_167_ = lean_apply_1(v_e_162_, v_k_161_);
return v___x_167_;
}
else
{
lean_object* v___x_168_; lean_object* v___x_169_; lean_object* v___f_170_; lean_object* v___x_171_; lean_object* v___x_172_; lean_object* v___f_173_; lean_object* v___f_174_; lean_object* v___x_175_; lean_object* v___x_176_; lean_object* v___f_177_; lean_object* v___f_178_; 
lean_dec(v_k_161_);
v___x_168_ = lean_unsigned_to_nat(3u);
lean_inc_n(v_e_162_, 2);
v___x_169_ = lean_apply_1(v_e_162_, v___x_168_);
v___f_170_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_170_, 0, v_00_u03b7_160_);
lean_closure_set(v___f_170_, 1, v_y_159_);
lean_inc_ref(v___f_170_);
v___x_171_ = lp_mathlib_abs___at___00EReal_abs_spec__0(v___f_170_);
v___x_172_ = lean_apply_1(v_e_162_, v___x_165_);
v___f_173_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_173_, 0, v___x_171_);
lean_closure_set(v___f_173_, 1, v___x_172_);
v___f_174_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_174_, 0, v___x_169_);
lean_closure_set(v___f_174_, 1, v___f_173_);
v___x_175_ = lean_unsigned_to_nat(1u);
v___x_176_ = lean_apply_1(v_e_162_, v___x_175_);
v___f_177_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_177_, 0, v___f_170_);
lean_closure_set(v___f_177_, 1, v___x_176_);
v___f_178_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_178_, 0, v___f_174_);
lean_closure_set(v___f_178_, 1, v___f_177_);
return v___f_178_;
}
}
else
{
lean_object* v___x_179_; lean_object* v___x_180_; lean_object* v___f_181_; 
lean_dec(v_k_161_);
lean_dec(v_00_u03b7_160_);
v___x_179_ = lp_mathlib_abs___at___00EReal_abs_spec__0(v_y_159_);
v___x_180_ = lean_apply_1(v_e_162_, v___x_163_);
v___f_181_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_181_, 0, v___x_179_);
lean_closure_set(v___f_181_, 1, v___x_180_);
return v___f_181_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_Xv(lean_object* v_y_182_, lean_object* v_00_u03b7_183_, lean_object* v_a_184_, lean_object* v_e_185_){
_start:
{
lean_object* v___x_186_; uint8_t v___x_187_; 
v___x_186_ = lean_unsigned_to_nat(3u);
v___x_187_ = lean_nat_dec_eq(v_a_184_, v___x_186_);
if (v___x_187_ == 0)
{
lean_object* v___x_188_; uint8_t v___x_189_; 
v___x_188_ = lean_unsigned_to_nat(6u);
v___x_189_ = lean_nat_dec_eq(v_a_184_, v___x_188_);
if (v___x_189_ == 0)
{
lean_object* v___x_190_; uint8_t v___x_191_; 
v___x_190_ = lean_unsigned_to_nat(8u);
v___x_191_ = lean_nat_dec_eq(v_a_184_, v___x_190_);
if (v___x_191_ == 0)
{
lean_object* v___x_192_; 
lean_dec(v_e_185_);
lean_dec(v_00_u03b7_183_);
lean_dec(v_y_182_);
v___x_192_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_192_;
}
else
{
lean_object* v___x_193_; lean_object* v___x_194_; lean_object* v___x_195_; lean_object* v___x_196_; lean_object* v___f_197_; lean_object* v___f_198_; lean_object* v___f_199_; lean_object* v___f_200_; 
v___x_193_ = lean_unsigned_to_nat(0u);
lean_inc(v_e_185_);
v___x_194_ = lean_apply_1(v_e_185_, v___x_193_);
v___x_195_ = lp_mathlib_abs___at___00EReal_abs_spec__0(v_y_182_);
v___x_196_ = lean_apply_1(v_e_185_, v___x_188_);
v___f_197_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_197_, 0, v___x_195_);
lean_closure_set(v___f_197_, 1, v___x_196_);
v___f_198_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_198_, 0, v_00_u03b7_183_);
lean_closure_set(v___f_198_, 1, v___f_197_);
v___f_199_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_199_, 0, v___f_198_);
v___f_200_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_200_, 0, v___x_194_);
lean_closure_set(v___f_200_, 1, v___f_199_);
return v___f_200_;
}
}
else
{
lean_object* v___x_201_; lean_object* v___x_202_; lean_object* v___f_203_; lean_object* v___f_204_; 
lean_dec(v_00_u03b7_183_);
v___x_201_ = lean_unsigned_to_nat(1u);
v___x_202_ = lean_apply_1(v_e_185_, v___x_201_);
v___f_203_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_203_, 0, v_y_182_);
lean_closure_set(v___f_203_, 1, v___x_202_);
v___f_204_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_204_, 0, v___f_203_);
return v___f_204_;
}
}
else
{
lean_object* v___x_205_; lean_object* v___x_206_; 
lean_dec(v_00_u03b7_183_);
lean_dec(v_y_182_);
v___x_205_ = lean_unsigned_to_nat(0u);
v___x_206_ = lean_apply_1(v_e_185_, v___x_205_);
return v___x_206_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_Xv___boxed(lean_object* v_y_207_, lean_object* v_00_u03b7_208_, lean_object* v_a_209_, lean_object* v_e_210_){
_start:
{
lean_object* v_res_211_; 
v_res_211_ = lp_TensorEngine_TensorEngine_RatesGen_Xv(v_y_207_, v_00_u03b7_208_, v_a_209_, v_e_210_);
lean_dec(v_a_209_);
return v_res_211_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MCalc(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MlpTExec(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RatesGeneral_TrainWitnessRows(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MCalc(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MlpTExec(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
