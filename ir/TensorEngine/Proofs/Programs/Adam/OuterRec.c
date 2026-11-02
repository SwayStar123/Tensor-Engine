// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Adam.OuterRec
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.Adam.IdealPL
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
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lean_nat_mod(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_shiftr(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_extV(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_extV___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_famOf___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_famOf(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_evRec___redArg___lam__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_evRec___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_evRec___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_evRec___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_evRec(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_OuterRec_0__TensorEngine_Programs_EventRec_evRec_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_OuterRec_0__TensorEngine_Programs_EventRec_evRec_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_trunc___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_trunc___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_trunc(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_trunc___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_star___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_star(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_pairEv(uint8_t, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_pairEv___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_pairDec(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_pairDec___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_pairForm(lean_object*, lean_object*, lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_pairForm___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_recF___lam__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_recF___lam__0___boxed(lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_AdamMlp_recF___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_AdamMlp_recF___lam__0___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_recF___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AdamMlp_recF___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_AdamMlp_recF___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_AdamMlp_pairEv___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_recF___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AdamMlp_recF___closed__1_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_AdamMlp_recF___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_AdamMlp_pairDec___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_recF___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AdamMlp_recF___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_recF(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_recG(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_extV(lean_object* v_m_1_, lean_object* v_a_2_, lean_object* v_k_3_){
_start:
{
uint8_t v___x_4_; 
v___x_4_ = lean_nat_dec_lt(v_k_3_, v_m_1_);
if (v___x_4_ == 0)
{
lean_object* v___x_5_; 
lean_dec(v_k_3_);
lean_dec(v_a_2_);
v___x_5_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_5_;
}
else
{
lean_object* v___x_6_; 
v___x_6_ = lean_apply_1(v_a_2_, v_k_3_);
return v___x_6_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_extV___boxed(lean_object* v_m_7_, lean_object* v_a_8_, lean_object* v_k_9_){
_start:
{
lean_object* v_res_10_; 
v_res_10_ = lp_TensorEngine_TensorEngine_Programs_EventRec_extV(v_m_7_, v_a_8_, v_k_9_);
lean_dec(v_m_7_);
return v_res_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_famOf___redArg(lean_object* v_n_11_, lean_object* v_ev_12_, lean_object* v_O_13_, lean_object* v_o_14_, lean_object* v_t_15_, lean_object* v_a_16_){
_start:
{
lean_object* v___x_17_; lean_object* v___x_18_; lean_object* v___x_19_; lean_object* v___x_20_; 
lean_inc(v_t_15_);
v___x_17_ = lean_apply_2(v_ev_12_, v_o_14_, v_t_15_);
v___x_18_ = lean_apply_1(v_n_11_, v_t_15_);
v___x_19_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_EventRec_extV___boxed), 3, 2);
lean_closure_set(v___x_19_, 0, v___x_18_);
lean_closure_set(v___x_19_, 1, v_a_16_);
v___x_20_ = lean_apply_2(v_O_13_, v___x_17_, v___x_19_);
return v___x_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_famOf(lean_object* v_00_u03b9_21_, lean_object* v_n_22_, lean_object* v_ev_23_, lean_object* v_O_24_, lean_object* v_o_25_, lean_object* v_t_26_, lean_object* v_a_27_){
_start:
{
lean_object* v___x_28_; 
v___x_28_ = lp_TensorEngine_TensorEngine_Programs_EventRec_famOf___redArg(v_n_22_, v_ev_23_, v_O_24_, v_o_25_, v_t_26_, v_a_27_);
return v___x_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_evRec___redArg___lam__1(lean_object* v_h_29_, lean_object* v_k_30_){
_start:
{
lean_object* v___x_31_; 
v___x_31_ = lean_apply_1(v_h_29_, v_k_30_);
return v___x_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_evRec___redArg___lam__0___boxed(lean_object* v_e_32_, lean_object* v_n_33_, lean_object* v_ev_34_, lean_object* v_dec_35_, lean_object* v_00_u03a6_36_, lean_object* v_e_x27_37_, lean_object* v___y_38_){
_start:
{
lean_object* v_res_39_; 
v_res_39_ = lp_TensorEngine_TensorEngine_Programs_EventRec_evRec___redArg___lam__0(v_e_32_, v_n_33_, v_ev_34_, v_dec_35_, v_00_u03a6_36_, v_e_x27_37_, v___y_38_);
lean_dec(v_e_32_);
return v_res_39_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_evRec___redArg(lean_object* v_n_40_, lean_object* v_ev_41_, lean_object* v_dec_42_, lean_object* v_00_u03a6_43_, lean_object* v_e_44_, lean_object* v_h_45_){
_start:
{
lean_object* v___x_46_; 
lean_inc_ref(v_dec_42_);
lean_inc(v_e_44_);
v___x_46_ = lean_apply_1(v_dec_42_, v_e_44_);
if (lean_obj_tag(v___x_46_) == 0)
{
lean_object* v___x_47_; 
lean_dec(v_h_45_);
lean_dec(v_e_44_);
lean_dec(v_00_u03a6_43_);
lean_dec_ref(v_dec_42_);
lean_dec_ref(v_ev_41_);
lean_dec_ref(v_n_40_);
v___x_47_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_47_;
}
else
{
lean_object* v_val_48_; lean_object* v_fst_49_; lean_object* v_snd_50_; lean_object* v___f_51_; lean_object* v___f_52_; lean_object* v___x_53_; lean_object* v___x_54_; 
v_val_48_ = lean_ctor_get(v___x_46_, 0);
lean_inc(v_val_48_);
lean_dec_ref_known(v___x_46_, 1);
v_fst_49_ = lean_ctor_get(v_val_48_, 0);
lean_inc(v_fst_49_);
v_snd_50_ = lean_ctor_get(v_val_48_, 1);
lean_inc(v_snd_50_);
lean_dec(v_val_48_);
lean_inc(v_00_u03a6_43_);
lean_inc_ref(v_ev_41_);
lean_inc_ref(v_n_40_);
v___f_51_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_EventRec_evRec___redArg___lam__0___boxed), 7, 5);
lean_closure_set(v___f_51_, 0, v_e_44_);
lean_closure_set(v___f_51_, 1, v_n_40_);
lean_closure_set(v___f_51_, 2, v_ev_41_);
lean_closure_set(v___f_51_, 3, v_dec_42_);
lean_closure_set(v___f_51_, 4, v_00_u03a6_43_);
v___f_52_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_EventRec_evRec___redArg___lam__1), 2, 1);
lean_closure_set(v___f_52_, 0, v_h_45_);
v___x_53_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_EventRec_famOf), 7, 4);
lean_closure_set(v___x_53_, 0, lean_box(0));
lean_closure_set(v___x_53_, 1, v_n_40_);
lean_closure_set(v___x_53_, 2, v_ev_41_);
lean_closure_set(v___x_53_, 3, v___f_51_);
v___x_54_ = lean_apply_4(v_00_u03a6_43_, v___x_53_, v_fst_49_, v_snd_50_, v___f_52_);
return v___x_54_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_evRec___redArg___lam__0(lean_object* v_e_55_, lean_object* v_n_56_, lean_object* v_ev_57_, lean_object* v_dec_58_, lean_object* v_00_u03a6_59_, lean_object* v_e_x27_60_, lean_object* v___y_61_){
_start:
{
uint8_t v___x_62_; 
v___x_62_ = lean_nat_dec_lt(v_e_x27_60_, v_e_55_);
if (v___x_62_ == 0)
{
lean_object* v___x_63_; 
lean_dec(v___y_61_);
lean_dec(v_e_x27_60_);
lean_dec(v_00_u03a6_59_);
lean_dec_ref(v_dec_58_);
lean_dec_ref(v_ev_57_);
lean_dec_ref(v_n_56_);
v___x_63_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_63_;
}
else
{
lean_object* v___x_64_; 
v___x_64_ = lp_TensorEngine_TensorEngine_Programs_EventRec_evRec___redArg(v_n_56_, v_ev_57_, v_dec_58_, v_00_u03a6_59_, v_e_x27_60_, v___y_61_);
return v___x_64_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_evRec(lean_object* v_00_u03b9_65_, lean_object* v_n_66_, lean_object* v_ev_67_, lean_object* v_dec_68_, lean_object* v_00_u03a6_69_, lean_object* v_e_70_, lean_object* v_h_71_){
_start:
{
lean_object* v___x_72_; 
v___x_72_ = lp_TensorEngine_TensorEngine_Programs_EventRec_evRec___redArg(v_n_66_, v_ev_67_, v_dec_68_, v_00_u03a6_69_, v_e_70_, v_h_71_);
return v___x_72_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_OuterRec_0__TensorEngine_Programs_EventRec_evRec_match__1_splitter___redArg(lean_object* v_x_73_, lean_object* v_h__1_74_, lean_object* v_h__2_75_){
_start:
{
if (lean_obj_tag(v_x_73_) == 0)
{
lean_object* v___x_76_; lean_object* v___x_77_; 
lean_dec(v_h__1_74_);
v___x_76_ = lean_box(0);
v___x_77_ = lean_apply_1(v_h__2_75_, v___x_76_);
return v___x_77_;
}
else
{
lean_object* v_val_78_; lean_object* v_fst_79_; lean_object* v_snd_80_; lean_object* v___x_81_; 
lean_dec(v_h__2_75_);
v_val_78_ = lean_ctor_get(v_x_73_, 0);
lean_inc(v_val_78_);
lean_dec_ref_known(v_x_73_, 1);
v_fst_79_ = lean_ctor_get(v_val_78_, 0);
lean_inc(v_fst_79_);
v_snd_80_ = lean_ctor_get(v_val_78_, 1);
lean_inc(v_snd_80_);
lean_dec(v_val_78_);
v___x_81_ = lean_apply_2(v_h__1_74_, v_fst_79_, v_snd_80_);
return v___x_81_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_OuterRec_0__TensorEngine_Programs_EventRec_evRec_match__1_splitter(lean_object* v_00_u03b9_82_, lean_object* v_motive_83_, lean_object* v_x_84_, lean_object* v_h__1_85_, lean_object* v_h__2_86_){
_start:
{
if (lean_obj_tag(v_x_84_) == 0)
{
lean_object* v___x_87_; lean_object* v___x_88_; 
lean_dec(v_h__1_85_);
v___x_87_ = lean_box(0);
v___x_88_ = lean_apply_1(v_h__2_86_, v___x_87_);
return v___x_88_;
}
else
{
lean_object* v_val_89_; lean_object* v_fst_90_; lean_object* v_snd_91_; lean_object* v___x_92_; 
lean_dec(v_h__2_86_);
v_val_89_ = lean_ctor_get(v_x_84_, 0);
lean_inc(v_val_89_);
lean_dec_ref_known(v_x_84_, 1);
v_fst_90_ = lean_ctor_get(v_val_89_, 0);
lean_inc(v_fst_90_);
v_snd_91_ = lean_ctor_get(v_val_89_, 1);
lean_inc(v_snd_91_);
lean_dec(v_val_89_);
v___x_92_ = lean_apply_2(v_h__1_85_, v_fst_90_, v_snd_91_);
return v___x_92_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_trunc___redArg(lean_object* v_n_93_, lean_object* v_ev_94_, lean_object* v_dec_95_, lean_object* v_00_u03a6_96_, lean_object* v_e_97_, lean_object* v_e_x27_98_, lean_object* v_a_99_){
_start:
{
uint8_t v___x_100_; 
v___x_100_ = lean_nat_dec_lt(v_e_x27_98_, v_e_97_);
if (v___x_100_ == 0)
{
lean_object* v___x_101_; 
lean_dec(v_a_99_);
lean_dec(v_e_x27_98_);
lean_dec(v_00_u03a6_96_);
lean_dec_ref(v_dec_95_);
lean_dec_ref(v_ev_94_);
lean_dec_ref(v_n_93_);
v___x_101_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_101_;
}
else
{
lean_object* v___x_102_; 
v___x_102_ = lp_TensorEngine_TensorEngine_Programs_EventRec_evRec___redArg(v_n_93_, v_ev_94_, v_dec_95_, v_00_u03a6_96_, v_e_x27_98_, v_a_99_);
return v___x_102_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_trunc___redArg___boxed(lean_object* v_n_103_, lean_object* v_ev_104_, lean_object* v_dec_105_, lean_object* v_00_u03a6_106_, lean_object* v_e_107_, lean_object* v_e_x27_108_, lean_object* v_a_109_){
_start:
{
lean_object* v_res_110_; 
v_res_110_ = lp_TensorEngine_TensorEngine_Programs_EventRec_trunc___redArg(v_n_103_, v_ev_104_, v_dec_105_, v_00_u03a6_106_, v_e_107_, v_e_x27_108_, v_a_109_);
lean_dec(v_e_107_);
return v_res_110_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_trunc(lean_object* v_00_u03b9_111_, lean_object* v_n_112_, lean_object* v_ev_113_, lean_object* v_dec_114_, lean_object* v_00_u03a6_115_, lean_object* v_e_116_, lean_object* v_e_x27_117_, lean_object* v_a_118_){
_start:
{
lean_object* v___x_119_; 
v___x_119_ = lp_TensorEngine_TensorEngine_Programs_EventRec_trunc___redArg(v_n_112_, v_ev_113_, v_dec_114_, v_00_u03a6_115_, v_e_116_, v_e_x27_117_, v_a_118_);
return v___x_119_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_trunc___boxed(lean_object* v_00_u03b9_120_, lean_object* v_n_121_, lean_object* v_ev_122_, lean_object* v_dec_123_, lean_object* v_00_u03a6_124_, lean_object* v_e_125_, lean_object* v_e_x27_126_, lean_object* v_a_127_){
_start:
{
lean_object* v_res_128_; 
v_res_128_ = lp_TensorEngine_TensorEngine_Programs_EventRec_trunc(v_00_u03b9_120_, v_n_121_, v_ev_122_, v_dec_123_, v_00_u03a6_124_, v_e_125_, v_e_x27_126_, v_a_127_);
lean_dec(v_e_125_);
return v_res_128_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_star___redArg(lean_object* v_n_129_, lean_object* v_ev_130_, lean_object* v_dec_131_, lean_object* v_00_u03a6_132_, lean_object* v_a_133_, lean_object* v_t_134_, lean_object* v_a_135_){
_start:
{
lean_object* v___x_136_; lean_object* v___x_137_; 
lean_inc_ref(v_ev_130_);
lean_inc_ref(v_n_129_);
v___x_136_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_EventRec_evRec), 7, 5);
lean_closure_set(v___x_136_, 0, lean_box(0));
lean_closure_set(v___x_136_, 1, v_n_129_);
lean_closure_set(v___x_136_, 2, v_ev_130_);
lean_closure_set(v___x_136_, 3, v_dec_131_);
lean_closure_set(v___x_136_, 4, v_00_u03a6_132_);
v___x_137_ = lp_TensorEngine_TensorEngine_Programs_EventRec_famOf___redArg(v_n_129_, v_ev_130_, v___x_136_, v_a_133_, v_t_134_, v_a_135_);
return v___x_137_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_EventRec_star(lean_object* v_00_u03b9_138_, lean_object* v_n_139_, lean_object* v_ev_140_, lean_object* v_dec_141_, lean_object* v_00_u03a6_142_, lean_object* v_a_143_, lean_object* v_t_144_, lean_object* v_a_145_){
_start:
{
lean_object* v___x_146_; 
v___x_146_ = lp_TensorEngine_TensorEngine_Programs_EventRec_star___redArg(v_n_139_, v_ev_140_, v_dec_141_, v_00_u03a6_142_, v_a_143_, v_t_144_, v_a_145_);
return v___x_146_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_pairEv(uint8_t v_b_147_, lean_object* v_t_148_){
_start:
{
lean_object* v___x_149_; lean_object* v___x_150_; 
v___x_149_ = lean_unsigned_to_nat(2u);
v___x_150_ = lean_nat_mul(v___x_149_, v_t_148_);
if (v_b_147_ == 0)
{
lean_object* v___x_151_; lean_object* v___x_152_; 
v___x_151_ = lean_unsigned_to_nat(1u);
v___x_152_ = lean_nat_add(v___x_150_, v___x_151_);
lean_dec(v___x_150_);
return v___x_152_;
}
else
{
return v___x_150_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_pairEv___boxed(lean_object* v_b_153_, lean_object* v_t_154_){
_start:
{
uint8_t v_b_boxed_155_; lean_object* v_res_156_; 
v_b_boxed_155_ = lean_unbox(v_b_153_);
v_res_156_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_pairEv(v_b_boxed_155_, v_t_154_);
lean_dec(v_t_154_);
return v_res_156_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_pairDec(lean_object* v_q_157_){
_start:
{
lean_object* v___x_158_; lean_object* v___x_159_; lean_object* v___x_160_; uint8_t v___x_161_; lean_object* v___x_162_; lean_object* v___x_163_; lean_object* v___x_164_; lean_object* v___x_165_; lean_object* v___x_166_; 
v___x_158_ = lean_unsigned_to_nat(2u);
v___x_159_ = lean_nat_mod(v_q_157_, v___x_158_);
v___x_160_ = lean_unsigned_to_nat(0u);
v___x_161_ = lean_nat_dec_eq(v___x_159_, v___x_160_);
lean_dec(v___x_159_);
v___x_162_ = lean_unsigned_to_nat(1u);
v___x_163_ = lean_nat_shiftr(v_q_157_, v___x_162_);
v___x_164_ = lean_box(v___x_161_);
v___x_165_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_165_, 0, v___x_164_);
lean_ctor_set(v___x_165_, 1, v___x_163_);
v___x_166_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_166_, 0, v___x_165_);
return v___x_166_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_pairDec___boxed(lean_object* v_q_167_){
_start:
{
lean_object* v_res_168_; 
v_res_168_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_pairDec(v_q_167_);
lean_dec(v_q_167_);
return v_res_168_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_pairForm(lean_object* v_FF_169_, lean_object* v_GG_170_, lean_object* v_F_171_, uint8_t v_b_172_, lean_object* v_t_173_, lean_object* v_a_174_){
_start:
{
if (v_b_172_ == 0)
{
uint8_t v___x_175_; lean_object* v___x_176_; lean_object* v___x_177_; lean_object* v___x_178_; lean_object* v___x_179_; lean_object* v___x_180_; 
lean_dec(v_FF_169_);
v___x_175_ = 1;
v___x_176_ = lean_box(v___x_175_);
lean_inc(v_F_171_);
v___x_177_ = lean_apply_1(v_F_171_, v___x_176_);
v___x_178_ = lean_box(v_b_172_);
v___x_179_ = lean_apply_1(v_F_171_, v___x_178_);
v___x_180_ = lean_apply_4(v_GG_170_, v___x_177_, v___x_179_, v_t_173_, v_a_174_);
return v___x_180_;
}
else
{
lean_object* v___x_181_; lean_object* v___x_182_; uint8_t v___x_183_; lean_object* v___x_184_; lean_object* v___x_185_; lean_object* v___x_186_; 
lean_dec(v_GG_170_);
v___x_181_ = lean_box(v_b_172_);
lean_inc(v_F_171_);
v___x_182_ = lean_apply_1(v_F_171_, v___x_181_);
v___x_183_ = 0;
v___x_184_ = lean_box(v___x_183_);
v___x_185_ = lean_apply_1(v_F_171_, v___x_184_);
v___x_186_ = lean_apply_4(v_FF_169_, v___x_182_, v___x_185_, v_t_173_, v_a_174_);
return v___x_186_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_pairForm___boxed(lean_object* v_FF_187_, lean_object* v_GG_188_, lean_object* v_F_189_, lean_object* v_b_190_, lean_object* v_t_191_, lean_object* v_a_192_){
_start:
{
uint8_t v_b_boxed_193_; lean_object* v_res_194_; 
v_b_boxed_193_ = lean_unbox(v_b_190_);
v_res_194_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_pairForm(v_FF_187_, v_GG_188_, v_F_189_, v_b_boxed_193_, v_t_191_, v_a_192_);
return v_res_194_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_recF___lam__0(lean_object* v_t_195_){
_start:
{
lean_inc(v_t_195_);
return v_t_195_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_recF___lam__0___boxed(lean_object* v_t_196_){
_start:
{
lean_object* v_res_197_; 
v_res_197_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_recF___lam__0(v_t_196_);
lean_dec(v_t_196_);
return v_res_197_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_recF(lean_object* v_FF_201_, lean_object* v_GG_202_, lean_object* v_t_203_, lean_object* v_a_204_){
_start:
{
lean_object* v___f_205_; lean_object* v___x_206_; lean_object* v___x_207_; lean_object* v___x_208_; uint8_t v___x_209_; lean_object* v___x_210_; lean_object* v___x_211_; 
v___f_205_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AdamMlp_recF___closed__0));
v___x_206_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AdamMlp_recF___closed__1));
v___x_207_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AdamMlp_recF___closed__2));
v___x_208_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamMlp_pairForm___boxed), 6, 2);
lean_closure_set(v___x_208_, 0, v_FF_201_);
lean_closure_set(v___x_208_, 1, v_GG_202_);
v___x_209_ = 1;
v___x_210_ = lean_box(v___x_209_);
v___x_211_ = lp_TensorEngine_TensorEngine_Programs_EventRec_star___redArg(v___f_205_, v___x_206_, v___x_207_, v___x_208_, v___x_210_, v_t_203_, v_a_204_);
return v___x_211_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_recG(lean_object* v_FF_212_, lean_object* v_GG_213_, lean_object* v_t_214_, lean_object* v_a_215_){
_start:
{
lean_object* v___f_216_; lean_object* v___x_217_; lean_object* v___x_218_; lean_object* v___x_219_; uint8_t v___x_220_; lean_object* v___x_221_; lean_object* v___x_222_; 
v___f_216_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AdamMlp_recF___closed__0));
v___x_217_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AdamMlp_recF___closed__1));
v___x_218_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AdamMlp_recF___closed__2));
v___x_219_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamMlp_pairForm___boxed), 6, 2);
lean_closure_set(v___x_219_, 0, v_FF_212_);
lean_closure_set(v___x_219_, 1, v_GG_213_);
v___x_220_ = 0;
v___x_221_ = lean_box(v___x_220_);
v___x_222_ = lp_TensorEngine_TensorEngine_Programs_EventRec_star___redArg(v___f_216_, v___x_217_, v___x_218_, v___x_219_, v___x_221_, v_t_214_, v_a_215_);
return v___x_222_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_IdealPL(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_OuterRec(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_IdealPL(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
