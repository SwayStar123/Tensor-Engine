// Lean compiler output
// Module: TensorEngine.Proofs.Programs.General.X.MlpDefs
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import TensorEngine.OpsReal.Elementwise public import TensorEngine.Proofs.Programs.General.X.MDefs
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* l_List_finRange(lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_eg(lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
lean_object* l_Fin_cases___redArg(lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_GenX_mlpMat___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpMat___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_GenX_mlpMat___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpMat___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpMat(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpMat___boxed(lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_GenX_mlpTr(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpTr___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_hbarNew(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpPhi(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpPhi___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpPsi(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpPsi___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_GenX_netH1_spec__0_spec__0_spec__1_spec__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_GenX_netH1_spec__0_spec__0_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_GenX_netH1_spec__0_spec__0___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_GenX_netH1_spec__0_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_GenX_netH1_spec__0___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_netH1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_netH1___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_GenX_netH1_spec__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_GenX_netH1_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___lam__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___lam__0___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___lam__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___lam__0___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___closed__2;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetV___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetV___redArg___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetV___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetV(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetV___boxed(lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_mlpMat___closed__0(void){
_start:
{
lean_object* v___x_1_; lean_object* v___x_2_; lean_object* v___x_3_; 
v___x_1_ = lean_unsigned_to_nat(5u);
v___x_2_ = lean_unsigned_to_nat(3u);
v___x_3_ = lean_nat_mod(v___x_2_, v___x_1_);
return v___x_3_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_mlpMat___closed__1(void){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; 
v___x_4_ = lean_unsigned_to_nat(5u);
v___x_5_ = lean_unsigned_to_nat(4u);
v___x_6_ = lean_nat_mod(v___x_5_, v___x_4_);
return v___x_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpMat(lean_object* v_k_7_){
_start:
{
lean_object* v___x_8_; uint8_t v___x_11_; 
v___x_8_ = lean_unsigned_to_nat(5u);
v___x_11_ = lean_nat_dec_eq(v_k_7_, v___x_8_);
if (v___x_11_ == 0)
{
lean_object* v___x_12_; uint8_t v___x_13_; 
v___x_12_ = lean_unsigned_to_nat(6u);
v___x_13_ = lean_nat_dec_eq(v_k_7_, v___x_12_);
if (v___x_13_ == 0)
{
uint8_t v___x_14_; 
v___x_14_ = lean_nat_dec_lt(v_k_7_, v___x_8_);
if (v___x_14_ == 0)
{
lean_object* v___x_15_; 
v___x_15_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_mlpMat___closed__1, &lp_TensorEngine_TensorEngine_Programs_GenX_mlpMat___closed__1_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_mlpMat___closed__1);
return v___x_15_;
}
else
{
lean_inc(v_k_7_);
return v_k_7_;
}
}
else
{
goto v___jp_9_;
}
}
else
{
goto v___jp_9_;
}
v___jp_9_:
{
lean_object* v___x_10_; 
v___x_10_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_mlpMat___closed__0, &lp_TensorEngine_TensorEngine_Programs_GenX_mlpMat___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_mlpMat___closed__0);
return v___x_10_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpMat___boxed(lean_object* v_k_16_){
_start:
{
lean_object* v_res_17_; 
v_res_17_ = lp_TensorEngine_TensorEngine_Programs_GenX_mlpMat(v_k_16_);
lean_dec(v_k_16_);
return v_res_17_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_GenX_mlpTr(lean_object* v_k_18_){
_start:
{
lean_object* v___x_19_; uint8_t v___x_20_; 
v___x_19_ = lean_unsigned_to_nat(5u);
v___x_20_ = lean_nat_dec_eq(v_k_18_, v___x_19_);
return v___x_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpTr___boxed(lean_object* v_k_21_){
_start:
{
uint8_t v_res_22_; lean_object* v_r_23_; 
v_res_22_ = lp_TensorEngine_TensorEngine_Programs_GenX_mlpTr(v_k_21_);
lean_dec(v_k_21_);
v_r_23_ = lean_box(v_res_22_);
return v_r_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_hbarNew(lean_object* v_dact_24_, lean_object* v_00_u03c1_25_, lean_object* v_s_26_, lean_object* v_00_u03b7_27_, lean_object* v_u0_28_, lean_object* v_u1_29_, lean_object* v_u5_30_){
_start:
{
lean_object* v___f_31_; lean_object* v___f_32_; lean_object* v___f_33_; lean_object* v___f_34_; lean_object* v___f_35_; lean_object* v___x_36_; lean_object* v___f_37_; lean_object* v___f_38_; lean_object* v___f_39_; 
lean_inc(v_u0_28_);
lean_inc(v_00_u03c1_25_);
v___f_31_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_31_, 0, v_00_u03c1_25_);
lean_closure_set(v___f_31_, 1, v_u0_28_);
v___f_32_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_32_, 0, v_s_26_);
lean_closure_set(v___f_32_, 1, v_u1_29_);
v___f_33_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_33_, 0, v___f_31_);
lean_closure_set(v___f_33_, 1, v___f_32_);
v___f_34_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_34_, 0, v_00_u03b7_27_);
lean_closure_set(v___f_34_, 1, v_00_u03c1_25_);
v___f_35_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_35_, 0, v___f_34_);
lean_closure_set(v___f_35_, 1, v_u5_30_);
v___x_36_ = lean_apply_1(v_dact_24_, v_u0_28_);
v___f_37_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_37_, 0, v___f_35_);
lean_closure_set(v___f_37_, 1, v___x_36_);
v___f_38_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_38_, 0, v___f_37_);
v___f_39_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_39_, 0, v___f_33_);
lean_closure_set(v___f_39_, 1, v___f_38_);
return v___f_39_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpPhi(lean_object* v_act_40_, lean_object* v_dact_41_, lean_object* v_dl_42_, lean_object* v_00_u03c1_43_, lean_object* v_s_44_, lean_object* v_00_u03b7_45_, lean_object* v_k_46_, lean_object* v_m_47_, lean_object* v_u_48_){
_start:
{
lean_object* v___x_49_; uint8_t v___x_50_; 
v___x_49_ = lean_unsigned_to_nat(3u);
v___x_50_ = lean_nat_dec_eq(v_k_46_, v___x_49_);
if (v___x_50_ == 0)
{
lean_object* v___x_51_; uint8_t v___x_52_; 
v___x_51_ = lean_unsigned_to_nat(5u);
v___x_52_ = lean_nat_dec_eq(v_k_46_, v___x_51_);
if (v___x_52_ == 0)
{
lean_object* v___x_53_; uint8_t v___x_54_; 
lean_dec(v_m_47_);
lean_dec(v_dl_42_);
v___x_53_ = lean_unsigned_to_nat(6u);
v___x_54_ = lean_nat_dec_eq(v_k_46_, v___x_53_);
if (v___x_54_ == 0)
{
lean_object* v___x_55_; 
lean_dec(v_u_48_);
lean_dec(v_00_u03b7_45_);
lean_dec(v_s_44_);
lean_dec(v_00_u03c1_43_);
lean_dec(v_dact_41_);
lean_dec(v_act_40_);
v___x_55_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_55_;
}
else
{
lean_object* v___x_56_; lean_object* v___x_57_; lean_object* v___x_58_; lean_object* v___x_59_; lean_object* v___x_60_; lean_object* v___x_61_; lean_object* v___x_62_; 
v___x_56_ = lean_unsigned_to_nat(0u);
lean_inc_n(v_u_48_, 2);
v___x_57_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_46_, v_u_48_, v___x_56_);
v___x_58_ = lean_unsigned_to_nat(1u);
v___x_59_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_46_, v_u_48_, v___x_58_);
v___x_60_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_46_, v_u_48_, v___x_51_);
v___x_61_ = lp_TensorEngine_TensorEngine_Programs_GenX_hbarNew(v_dact_41_, v_00_u03c1_43_, v_s_44_, v_00_u03b7_45_, v___x_57_, v___x_59_, v___x_60_);
v___x_62_ = lean_apply_1(v_act_40_, v___x_61_);
return v___x_62_;
}
}
else
{
lean_object* v___x_63_; lean_object* v___x_64_; lean_object* v___x_65_; lean_object* v___x_66_; lean_object* v___x_67_; lean_object* v___f_68_; lean_object* v___x_69_; lean_object* v___x_70_; lean_object* v___f_71_; 
lean_dec(v_00_u03b7_45_);
lean_dec(v_s_44_);
lean_dec(v_00_u03c1_43_);
lean_dec(v_act_40_);
v___x_63_ = lean_unsigned_to_nat(4u);
v___x_64_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_46_, v_m_47_, v___x_63_);
v___x_65_ = lean_apply_1(v_dl_42_, v___x_64_);
v___x_66_ = lean_unsigned_to_nat(2u);
lean_inc(v_u_48_);
v___x_67_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_46_, v_u_48_, v___x_66_);
v___f_68_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_68_, 0, v___x_65_);
lean_closure_set(v___f_68_, 1, v___x_67_);
v___x_69_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_46_, v_u_48_, v___x_49_);
v___x_70_ = lean_apply_1(v_dact_41_, v___x_69_);
v___f_71_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_71_, 0, v___f_68_);
lean_closure_set(v___f_71_, 1, v___x_70_);
return v___f_71_;
}
}
else
{
lean_object* v___x_72_; lean_object* v___x_73_; lean_object* v___x_74_; 
lean_dec(v_m_47_);
lean_dec(v_00_u03b7_45_);
lean_dec(v_s_44_);
lean_dec(v_00_u03c1_43_);
lean_dec(v_dl_42_);
lean_dec(v_dact_41_);
v___x_72_ = lean_unsigned_to_nat(0u);
v___x_73_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_46_, v_u_48_, v___x_72_);
v___x_74_ = lean_apply_1(v_act_40_, v___x_73_);
return v___x_74_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpPhi___boxed(lean_object* v_act_75_, lean_object* v_dact_76_, lean_object* v_dl_77_, lean_object* v_00_u03c1_78_, lean_object* v_s_79_, lean_object* v_00_u03b7_80_, lean_object* v_k_81_, lean_object* v_m_82_, lean_object* v_u_83_){
_start:
{
lean_object* v_res_84_; 
v_res_84_ = lp_TensorEngine_TensorEngine_Programs_GenX_mlpPhi(v_act_75_, v_dact_76_, v_dl_77_, v_00_u03c1_78_, v_s_79_, v_00_u03b7_80_, v_k_81_, v_m_82_, v_u_83_);
lean_dec(v_k_81_);
return v_res_84_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpPsi(lean_object* v_act_85_, lean_object* v_dact_86_, lean_object* v_dl_87_, lean_object* v_00_u03c1_88_, lean_object* v_s_89_, lean_object* v_00_u03b7_90_, lean_object* v_k_91_, lean_object* v_m_92_, lean_object* v_u_93_){
_start:
{
lean_object* v___x_94_; uint8_t v___x_95_; 
v___x_94_ = lean_unsigned_to_nat(4u);
v___x_95_ = lean_nat_dec_eq(v_k_91_, v___x_94_);
if (v___x_95_ == 0)
{
lean_object* v___x_96_; uint8_t v___x_97_; 
v___x_96_ = lean_unsigned_to_nat(5u);
v___x_97_ = lean_nat_dec_eq(v_k_91_, v___x_96_);
if (v___x_97_ == 0)
{
lean_object* v___x_98_; uint8_t v___x_99_; 
v___x_98_ = lean_unsigned_to_nat(6u);
v___x_99_ = lean_nat_dec_eq(v_k_91_, v___x_98_);
if (v___x_99_ == 0)
{
lean_object* v___x_100_; uint8_t v___x_101_; 
lean_dec(v_s_89_);
lean_dec(v_00_u03c1_88_);
v___x_100_ = lean_unsigned_to_nat(7u);
v___x_101_ = lean_nat_dec_eq(v_k_91_, v___x_100_);
if (v___x_101_ == 0)
{
lean_object* v___x_102_; 
lean_dec(v_u_93_);
lean_dec(v_m_92_);
lean_dec(v_00_u03b7_90_);
lean_dec(v_dl_87_);
lean_dec(v_dact_86_);
lean_dec(v_act_85_);
v___x_102_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_102_;
}
else
{
lean_object* v___x_103_; lean_object* v___x_104_; lean_object* v___x_105_; lean_object* v___x_106_; lean_object* v___f_107_; lean_object* v___x_108_; lean_object* v___x_109_; lean_object* v___x_110_; lean_object* v___f_111_; lean_object* v___f_112_; lean_object* v___f_113_; lean_object* v___x_114_; lean_object* v___x_115_; lean_object* v___f_116_; lean_object* v___f_117_; lean_object* v___f_118_; lean_object* v___x_119_; lean_object* v___f_120_; lean_object* v___f_121_; lean_object* v___f_122_; lean_object* v___x_123_; lean_object* v___f_124_; 
v___x_103_ = lean_unsigned_to_nat(2u);
lean_inc_n(v_u_93_, 2);
v___x_104_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_91_, v_u_93_, v___x_103_);
lean_inc(v_m_92_);
v___x_105_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_91_, v_m_92_, v___x_94_);
v___x_106_ = lean_apply_1(v_dl_87_, v___x_105_);
lean_inc(v___x_106_);
lean_inc(v_00_u03b7_90_);
v___f_107_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_107_, 0, v_00_u03b7_90_);
lean_closure_set(v___f_107_, 1, v___x_106_);
v___x_108_ = lean_unsigned_to_nat(3u);
v___x_109_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_91_, v_u_93_, v___x_108_);
lean_inc(v_act_85_);
lean_inc(v___x_109_);
v___x_110_ = lean_apply_1(v_act_85_, v___x_109_);
v___f_111_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_111_, 0, v___f_107_);
lean_closure_set(v___f_111_, 1, v___x_110_);
v___f_112_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_112_, 0, v___f_111_);
lean_inc(v___x_104_);
v___f_113_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_113_, 0, v___x_104_);
lean_closure_set(v___f_113_, 1, v___f_112_);
v___x_114_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_91_, v_u_93_, v___x_98_);
v___x_115_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_91_, v_m_92_, v___x_98_);
v___f_116_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_116_, 0, v_00_u03b7_90_);
lean_closure_set(v___f_116_, 1, v___x_115_);
v___f_117_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_117_, 0, v___f_116_);
lean_closure_set(v___f_117_, 1, v___x_106_);
v___f_118_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_118_, 0, v___f_117_);
lean_closure_set(v___f_118_, 1, v___x_104_);
v___x_119_ = lean_apply_1(v_dact_86_, v___x_109_);
v___f_120_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_120_, 0, v___f_118_);
lean_closure_set(v___f_120_, 1, v___x_119_);
v___f_121_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_121_, 0, v___f_120_);
v___f_122_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_122_, 0, v___x_114_);
lean_closure_set(v___f_122_, 1, v___f_121_);
v___x_123_ = lean_apply_1(v_act_85_, v___f_122_);
v___f_124_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_124_, 0, v___f_113_);
lean_closure_set(v___f_124_, 1, v___x_123_);
return v___f_124_;
}
}
else
{
lean_object* v___x_125_; lean_object* v___x_126_; lean_object* v___x_127_; lean_object* v___x_128_; lean_object* v___x_129_; lean_object* v___x_130_; lean_object* v___x_131_; lean_object* v___x_132_; lean_object* v___f_133_; 
lean_dec(v_m_92_);
lean_dec(v_dl_87_);
v___x_125_ = lean_unsigned_to_nat(0u);
lean_inc_n(v_u_93_, 2);
v___x_126_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_91_, v_u_93_, v___x_125_);
lean_inc(v_act_85_);
lean_inc(v___x_126_);
v___x_127_ = lean_apply_1(v_act_85_, v___x_126_);
v___x_128_ = lean_unsigned_to_nat(1u);
v___x_129_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_91_, v_u_93_, v___x_128_);
v___x_130_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_91_, v_u_93_, v___x_96_);
v___x_131_ = lp_TensorEngine_TensorEngine_Programs_GenX_hbarNew(v_dact_86_, v_00_u03c1_88_, v_s_89_, v_00_u03b7_90_, v___x_126_, v___x_129_, v___x_130_);
v___x_132_ = lean_apply_1(v_act_85_, v___x_131_);
v___f_133_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_133_, 0, v___x_127_);
lean_closure_set(v___f_133_, 1, v___x_132_);
return v___f_133_;
}
}
else
{
lean_object* v___x_134_; lean_object* v___x_135_; lean_object* v___x_136_; lean_object* v___x_137_; lean_object* v___f_138_; lean_object* v___x_139_; lean_object* v___x_140_; lean_object* v___x_141_; lean_object* v___f_142_; lean_object* v___f_143_; 
lean_dec(v_00_u03b7_90_);
lean_dec(v_s_89_);
lean_dec(v_00_u03c1_88_);
lean_dec(v_act_85_);
v___x_134_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_91_, v_m_92_, v___x_94_);
v___x_135_ = lean_apply_1(v_dl_87_, v___x_134_);
v___x_136_ = lean_unsigned_to_nat(2u);
lean_inc(v_u_93_);
v___x_137_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_91_, v_u_93_, v___x_136_);
v___f_138_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_138_, 0, v___x_135_);
lean_closure_set(v___f_138_, 1, v___x_137_);
v___x_139_ = lean_unsigned_to_nat(3u);
v___x_140_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_91_, v_u_93_, v___x_139_);
v___x_141_ = lean_apply_1(v_dact_86_, v___x_140_);
v___f_142_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_142_, 0, v___f_138_);
lean_closure_set(v___f_142_, 1, v___x_141_);
lean_inc_ref(v___f_142_);
v___f_143_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_143_, 0, v___f_142_);
lean_closure_set(v___f_143_, 1, v___f_142_);
return v___f_143_;
}
}
else
{
lean_object* v___x_144_; lean_object* v___x_145_; lean_object* v___x_146_; lean_object* v___x_147_; lean_object* v___x_148_; lean_object* v___f_149_; 
lean_dec(v_m_92_);
lean_dec(v_00_u03b7_90_);
lean_dec(v_s_89_);
lean_dec(v_00_u03c1_88_);
lean_dec(v_dl_87_);
lean_dec(v_dact_86_);
v___x_144_ = lean_unsigned_to_nat(2u);
lean_inc(v_u_93_);
v___x_145_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_91_, v_u_93_, v___x_144_);
v___x_146_ = lean_unsigned_to_nat(3u);
v___x_147_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_91_, v_u_93_, v___x_146_);
v___x_148_ = lean_apply_1(v_act_85_, v___x_147_);
v___f_149_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_149_, 0, v___x_145_);
lean_closure_set(v___f_149_, 1, v___x_148_);
return v___f_149_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpPsi___boxed(lean_object* v_act_150_, lean_object* v_dact_151_, lean_object* v_dl_152_, lean_object* v_00_u03c1_153_, lean_object* v_s_154_, lean_object* v_00_u03b7_155_, lean_object* v_k_156_, lean_object* v_m_157_, lean_object* v_u_158_){
_start:
{
lean_object* v_res_159_; 
v_res_159_ = lp_TensorEngine_TensorEngine_Programs_GenX_mlpPsi(v_act_150_, v_dact_151_, v_dl_152_, v_00_u03c1_153_, v_s_154_, v_00_u03b7_155_, v_k_156_, v_m_157_, v_u_158_);
lean_dec(v_k_156_);
return v_res_159_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_GenX_netH1_spec__0_spec__0_spec__1_spec__2(lean_object* v_f_160_, lean_object* v_x_161_, lean_object* v_x_162_){
_start:
{
if (lean_obj_tag(v_x_162_) == 0)
{
lean_dec(v_f_160_);
return v_x_161_;
}
else
{
lean_object* v_head_163_; lean_object* v_tail_164_; lean_object* v___x_165_; lean_object* v___f_166_; 
v_head_163_ = lean_ctor_get(v_x_162_, 0);
lean_inc(v_head_163_);
v_tail_164_ = lean_ctor_get(v_x_162_, 1);
lean_inc(v_tail_164_);
lean_dec_ref_known(v_x_162_, 2);
lean_inc(v_f_160_);
v___x_165_ = lean_apply_1(v_f_160_, v_head_163_);
v___f_166_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_166_, 0, v_x_161_);
lean_closure_set(v___f_166_, 1, v___x_165_);
v_x_161_ = v___f_166_;
v_x_162_ = v_tail_164_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_GenX_netH1_spec__0_spec__0_spec__1(lean_object* v_n_168_, lean_object* v_f_169_){
_start:
{
lean_object* v___x_170_; lean_object* v___x_171_; lean_object* v___x_172_; 
v___x_170_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___x_171_ = l_List_finRange(v_n_168_);
v___x_172_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_GenX_netH1_spec__0_spec__0_spec__1_spec__2(v_f_169_, v___x_170_, v___x_171_);
return v___x_172_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_GenX_netH1_spec__0_spec__0___lam__0(lean_object* v_w_173_, lean_object* v_x_174_, lean_object* v_j_175_){
_start:
{
lean_object* v___x_176_; lean_object* v___x_177_; lean_object* v___f_178_; 
lean_inc(v_j_175_);
v___x_176_ = lean_apply_1(v_w_173_, v_j_175_);
v___x_177_ = lean_apply_1(v_x_174_, v_j_175_);
v___f_178_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_178_, 0, v___x_176_);
lean_closure_set(v___f_178_, 1, v___x_177_);
return v___f_178_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_GenX_netH1_spec__0_spec__0(lean_object* v_n_179_, lean_object* v_w_180_, lean_object* v_x_181_){
_start:
{
lean_object* v___f_182_; lean_object* v___x_183_; 
v___f_182_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_GenX_netH1_spec__0_spec__0___lam__0), 3, 2);
lean_closure_set(v___f_182_, 0, v_w_180_);
lean_closure_set(v___f_182_, 1, v_x_181_);
v___x_183_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_GenX_netH1_spec__0_spec__0_spec__1(v_n_179_, v___f_182_);
return v___x_183_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_GenX_netH1_spec__0___redArg(lean_object* v_n_184_, lean_object* v_factor_185_, lean_object* v_w_186_, lean_object* v_x_187_, lean_object* v_i_188_){
_start:
{
lean_object* v___x_189_; lean_object* v___x_190_; lean_object* v___f_191_; 
v___x_189_ = lean_apply_1(v_w_186_, v_i_188_);
v___x_190_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_GenX_netH1_spec__0_spec__0(v_n_184_, v___x_189_, v_x_187_);
v___f_191_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_191_, 0, v___x_190_);
lean_closure_set(v___f_191_, 1, v_factor_185_);
return v___f_191_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_netH1(lean_object* v_n_192_, lean_object* v_U_193_, lean_object* v_x_194_, lean_object* v_a_195_){
_start:
{
lean_object* v___x_196_; lean_object* v___x_197_; lean_object* v___x_198_; 
v___x_196_ = lean_unsigned_to_nat(2u);
v___x_197_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___x_198_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_GenX_netH1_spec__0___redArg(v___x_196_, v___x_197_, v_U_193_, v_x_194_, v_a_195_);
return v___x_198_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_netH1___boxed(lean_object* v_n_199_, lean_object* v_U_200_, lean_object* v_x_201_, lean_object* v_a_202_){
_start:
{
lean_object* v_res_203_; 
v_res_203_ = lp_TensorEngine_TensorEngine_Programs_GenX_netH1(v_n_199_, v_U_200_, v_x_201_, v_a_202_);
lean_dec(v_n_199_);
return v_res_203_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_GenX_netH1_spec__0(lean_object* v_m_204_, lean_object* v_n_205_, lean_object* v_factor_206_, lean_object* v_w_207_, lean_object* v_x_208_, lean_object* v_i_209_){
_start:
{
lean_object* v___x_210_; 
v___x_210_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_GenX_netH1_spec__0___redArg(v_n_205_, v_factor_206_, v_w_207_, v_x_208_, v_i_209_);
return v___x_210_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_GenX_netH1_spec__0___boxed(lean_object* v_m_211_, lean_object* v_n_212_, lean_object* v_factor_213_, lean_object* v_w_214_, lean_object* v_x_215_, lean_object* v_i_216_){
_start:
{
lean_object* v_res_217_; 
v_res_217_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_GenX_netH1_spec__0(v_m_211_, v_n_212_, v_factor_213_, v_w_214_, v_x_215_, v_i_216_);
lean_dec(v_m_211_);
return v_res_217_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___lam__0(lean_object* v___y_218_){
_start:
{
lean_internal_panic_unreachable();
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___lam__0___boxed(lean_object* v___y_219_){
_start:
{
lean_object* v_res_220_; 
v_res_220_ = lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___lam__0(v___y_219_);
lean_dec(v___y_219_);
return v_res_220_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___lam__1(lean_object* v___x_221_, lean_object* v___f_222_, lean_object* v___y_223_){
_start:
{
lean_object* v___x_224_; 
v___x_224_ = l_Fin_cases___redArg(v___x_221_, v___f_222_, v___y_223_);
return v___x_224_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___lam__1___boxed(lean_object* v___x_225_, lean_object* v___f_226_, lean_object* v___y_227_){
_start:
{
lean_object* v_res_228_; 
v_res_228_ = lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___lam__1(v___x_225_, v___f_226_, v___y_227_);
lean_dec(v___y_227_);
lean_dec(v___x_225_);
return v_res_228_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___closed__1(void){
_start:
{
lean_object* v___x_230_; lean_object* v___x_231_; lean_object* v___x_232_; 
v___x_230_ = lean_unsigned_to_nat(7u);
v___x_231_ = lean_unsigned_to_nat(0u);
v___x_232_ = lean_nat_mod(v___x_231_, v___x_230_);
return v___x_232_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___closed__2(void){
_start:
{
lean_object* v___x_233_; lean_object* v___x_234_; lean_object* v___x_235_; 
v___x_233_ = lean_unsigned_to_nat(7u);
v___x_234_ = lean_unsigned_to_nat(1u);
v___x_235_ = lean_nat_mod(v___x_234_, v___x_233_);
return v___x_235_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg(lean_object* v_G_236_, lean_object* v_i_237_, lean_object* v_a_238_){
_start:
{
lean_object* v___f_239_; lean_object* v___x_240_; lean_object* v___x_241_; lean_object* v___x_242_; lean_object* v___x_243_; lean_object* v___f_244_; lean_object* v___x_245_; 
v___f_239_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___closed__0));
v___x_240_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___closed__1, &lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___closed__1_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___closed__1);
lean_inc(v_G_236_);
lean_inc(v_i_237_);
v___x_241_ = lean_apply_2(v_G_236_, v_i_237_, v___x_240_);
v___x_242_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___closed__2, &lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___closed__2_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___closed__2);
v___x_243_ = lean_apply_2(v_G_236_, v_i_237_, v___x_242_);
v___f_244_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___lam__1___boxed), 3, 2);
lean_closure_set(v___f_244_, 0, v___x_243_);
lean_closure_set(v___f_244_, 1, v___f_239_);
v___x_245_ = l_Fin_cases___redArg(v___x_241_, v___f_244_, v_a_238_);
lean_dec(v___x_241_);
return v___x_245_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg___boxed(lean_object* v_G_246_, lean_object* v_i_247_, lean_object* v_a_248_){
_start:
{
lean_object* v_res_249_; 
v_res_249_ = lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg(v_G_246_, v_i_247_, v_a_248_);
lean_dec(v_a_248_);
return v_res_249_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU(lean_object* v_n_250_, lean_object* v_G_251_, lean_object* v_i_252_, lean_object* v_a_253_){
_start:
{
lean_object* v___x_254_; 
v___x_254_ = lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___redArg(v_G_251_, v_i_252_, v_a_253_);
return v___x_254_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU___boxed(lean_object* v_n_255_, lean_object* v_G_256_, lean_object* v_i_257_, lean_object* v_a_258_){
_start:
{
lean_object* v_res_259_; 
v_res_259_ = lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetU(v_n_255_, v_G_256_, v_i_257_, v_a_258_);
lean_dec(v_a_258_);
lean_dec(v_n_255_);
return v_res_259_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetV___redArg___closed__0(void){
_start:
{
lean_object* v___x_260_; lean_object* v___x_261_; lean_object* v___x_262_; 
v___x_260_ = lean_unsigned_to_nat(7u);
v___x_261_ = lean_unsigned_to_nat(2u);
v___x_262_ = lean_nat_mod(v___x_261_, v___x_260_);
return v___x_262_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetV___redArg(lean_object* v_G_263_, lean_object* v_i_264_){
_start:
{
lean_object* v___x_265_; lean_object* v___x_266_; 
v___x_265_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetV___redArg___closed__0, &lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetV___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetV___redArg___closed__0);
v___x_266_ = lean_apply_2(v_G_263_, v_i_264_, v___x_265_);
return v___x_266_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetV(lean_object* v_n_267_, lean_object* v_G_268_, lean_object* v_i_269_){
_start:
{
lean_object* v___x_270_; 
v___x_270_ = lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetV___redArg(v_G_268_, v_i_269_);
return v___x_270_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetV___boxed(lean_object* v_n_271_, lean_object* v_G_272_, lean_object* v_i_273_){
_start:
{
lean_object* v_res_274_; 
v_res_274_ = lp_TensorEngine_TensorEngine_Programs_GenX_mlpNetV(v_n_271_, v_G_272_, v_i_273_);
lean_dec(v_n_271_);
return v_res_274_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_OpsReal_Elementwise(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MDefs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MlpDefs(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Analysis_Real_Sqrt(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_OpsReal_Elementwise(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MDefs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
