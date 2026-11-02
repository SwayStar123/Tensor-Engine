// Lean compiler output
// Module: TensorEngine.Proofs.AttentionAdam.Rows
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AttentionAdam.Layout public import TensorEngine.Proofs.AttentionAdam.Run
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
lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_idx(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_hR___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_hR___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_hR(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_xR(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_xR___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_scR(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_scR___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_yR___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_yR___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_yR(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_yR___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_fR(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_fR___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_gvR___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_gvR___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_gvR(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_gAR(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_gAR___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_hR___lam__0(lean_object* v_c_1_, lean_object* v_p_2_, lean_object* v_S_3_, lean_object* v_d_4_, lean_object* v_u_5_, lean_object* v_a_6_){
_start:
{
lean_object* v_x_7_; lean_object* v___x_8_; lean_object* v___x_9_; lean_object* v___x_10_; lean_object* v___x_11_; lean_object* v___f_12_; 
v_x_7_ = lean_ctor_get(v_c_1_, 2);
lean_inc(v_x_7_);
lean_dec_ref(v_c_1_);
lean_inc(v_a_6_);
v___x_8_ = lean_apply_2(v_x_7_, v_p_2_, v_a_6_);
v___x_9_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_9_, 0, v_a_6_);
v___x_10_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_idx(v_S_3_, v_d_4_, v___x_9_);
lean_dec_ref_known(v___x_9_, 1);
v___x_11_ = lean_apply_1(v_u_5_, v___x_10_);
v___f_12_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_12_, 0, v___x_8_);
lean_closure_set(v___f_12_, 1, v___x_11_);
return v___f_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_hR___lam__0___boxed(lean_object* v_c_13_, lean_object* v_p_14_, lean_object* v_S_15_, lean_object* v_d_16_, lean_object* v_u_17_, lean_object* v_a_18_){
_start:
{
lean_object* v_res_19_; 
v_res_19_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_hR___lam__0(v_c_13_, v_p_14_, v_S_15_, v_d_16_, v_u_17_, v_a_18_);
lean_dec(v_d_16_);
lean_dec(v_S_15_);
return v_res_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_hR(lean_object* v_S_20_, lean_object* v_d_21_, lean_object* v_c_22_, lean_object* v_u_23_, lean_object* v_p_24_){
_start:
{
lean_object* v___f_25_; lean_object* v___x_26_; lean_object* v___x_27_; 
lean_inc(v_d_21_);
v___f_25_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_hR___lam__0___boxed), 6, 5);
lean_closure_set(v___f_25_, 0, v_c_22_);
lean_closure_set(v___f_25_, 1, v_p_24_);
lean_closure_set(v___f_25_, 2, v_S_20_);
lean_closure_set(v___f_25_, 3, v_d_21_);
lean_closure_set(v___f_25_, 4, v_u_23_);
v___x_26_ = l_List_finRange(v_d_21_);
v___x_27_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_26_, v___f_25_);
return v___x_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_xR(lean_object* v_S_28_, lean_object* v_d_29_, lean_object* v_c_30_, lean_object* v_u_31_, lean_object* v_z_32_, lean_object* v_00_u03bc_33_, lean_object* v_t_34_, lean_object* v_p_35_){
_start:
{
lean_object* v_adam_36_; lean_object* v___x_38_; uint8_t v_isShared_39_; uint8_t v_isSharedCheck_52_; 
v_adam_36_ = lean_ctor_get(v_c_30_, 0);
v_isSharedCheck_52_ = !lean_is_exclusive(v_c_30_);
if (v_isSharedCheck_52_ == 0)
{
lean_object* v_unused_53_; lean_object* v_unused_54_; 
v_unused_53_ = lean_ctor_get(v_c_30_, 2);
lean_dec(v_unused_53_);
v_unused_54_ = lean_ctor_get(v_c_30_, 1);
lean_dec(v_unused_54_);
v___x_38_ = v_c_30_;
v_isShared_39_ = v_isSharedCheck_52_;
goto v_resetjp_37_;
}
else
{
lean_inc(v_adam_36_);
lean_dec(v_c_30_);
v___x_38_ = lean_box(0);
v_isShared_39_ = v_isSharedCheck_52_;
goto v_resetjp_37_;
}
v_resetjp_37_:
{
lean_object* v_00_u03b7_40_; lean_object* v___x_41_; lean_object* v___x_42_; lean_object* v___x_43_; lean_object* v___x_45_; 
v_00_u03b7_40_ = lean_ctor_get(v_adam_36_, 3);
lean_inc(v_00_u03b7_40_);
lean_dec_ref(v_adam_36_);
lean_inc(v_p_35_);
lean_inc(v_00_u03bc_33_);
v___x_41_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_41_, 0, v_00_u03bc_33_);
lean_ctor_set(v___x_41_, 1, v_p_35_);
v___x_42_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_idx(v_S_28_, v_d_29_, v___x_41_);
lean_dec_ref_known(v___x_41_, 2);
v___x_43_ = lean_apply_1(v_u_31_, v___x_42_);
if (v_isShared_39_ == 0)
{
lean_ctor_set_tag(v___x_38_, 3);
lean_ctor_set(v___x_38_, 2, v_p_35_);
lean_ctor_set(v___x_38_, 1, v_t_34_);
lean_ctor_set(v___x_38_, 0, v_00_u03bc_33_);
v___x_45_ = v___x_38_;
goto v_reusejp_44_;
}
else
{
lean_object* v_reuseFailAlloc_51_; 
v_reuseFailAlloc_51_ = lean_alloc_ctor(3, 3, 0);
lean_ctor_set(v_reuseFailAlloc_51_, 0, v_00_u03bc_33_);
lean_ctor_set(v_reuseFailAlloc_51_, 1, v_t_34_);
lean_ctor_set(v_reuseFailAlloc_51_, 2, v_p_35_);
v___x_45_ = v_reuseFailAlloc_51_;
goto v_reusejp_44_;
}
v_reusejp_44_:
{
lean_object* v___x_46_; lean_object* v___x_47_; lean_object* v___f_48_; lean_object* v___f_49_; lean_object* v___f_50_; 
v___x_46_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_idx(v_S_28_, v_d_29_, v___x_45_);
lean_dec_ref(v___x_45_);
v___x_47_ = lean_apply_1(v_z_32_, v___x_46_);
v___f_48_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_48_, 0, v_00_u03b7_40_);
lean_closure_set(v___f_48_, 1, v___x_47_);
v___f_49_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_49_, 0, v___f_48_);
v___f_50_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_50_, 0, v___x_43_);
lean_closure_set(v___f_50_, 1, v___f_49_);
return v___f_50_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_xR___boxed(lean_object* v_S_55_, lean_object* v_d_56_, lean_object* v_c_57_, lean_object* v_u_58_, lean_object* v_z_59_, lean_object* v_00_u03bc_60_, lean_object* v_t_61_, lean_object* v_p_62_){
_start:
{
lean_object* v_res_63_; 
v_res_63_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_xR(v_S_55_, v_d_56_, v_c_57_, v_u_58_, v_z_59_, v_00_u03bc_60_, v_t_61_, v_p_62_);
lean_dec(v_d_56_);
lean_dec(v_S_55_);
return v_res_63_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_scR(lean_object* v_S_64_, lean_object* v_d_65_, lean_object* v_z_66_, lean_object* v_t_67_, lean_object* v_p_68_, lean_object* v_q_69_){
_start:
{
lean_object* v___x_70_; lean_object* v___x_71_; lean_object* v___x_72_; 
v___x_70_ = lean_alloc_ctor(4, 3, 0);
lean_ctor_set(v___x_70_, 0, v_t_67_);
lean_ctor_set(v___x_70_, 1, v_p_68_);
lean_ctor_set(v___x_70_, 2, v_q_69_);
v___x_71_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_idx(v_S_64_, v_d_65_, v___x_70_);
lean_dec_ref_known(v___x_70_, 3);
v___x_72_ = lean_apply_1(v_z_66_, v___x_71_);
return v___x_72_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_scR___boxed(lean_object* v_S_73_, lean_object* v_d_74_, lean_object* v_z_75_, lean_object* v_t_76_, lean_object* v_p_77_, lean_object* v_q_78_){
_start:
{
lean_object* v_res_79_; 
v_res_79_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_scR(v_S_73_, v_d_74_, v_z_75_, v_t_76_, v_p_77_, v_q_78_);
lean_dec(v_d_74_);
lean_dec(v_S_73_);
return v_res_79_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_yR___closed__0(void){
_start:
{
lean_object* v___x_80_; lean_object* v___x_81_; lean_object* v___x_82_; 
v___x_80_ = lean_unsigned_to_nat(4u);
v___x_81_ = lean_unsigned_to_nat(3u);
v___x_82_ = lean_nat_mod(v___x_81_, v___x_80_);
return v___x_82_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_yR(lean_object* v_S_83_, lean_object* v_d_84_, lean_object* v_c_85_, lean_object* v_u_86_, lean_object* v_z_87_, lean_object* v_t_88_, lean_object* v_p_89_){
_start:
{
lean_object* v_adam_90_; lean_object* v___x_92_; uint8_t v_isShared_93_; uint8_t v_isSharedCheck_107_; 
v_adam_90_ = lean_ctor_get(v_c_85_, 0);
v_isSharedCheck_107_ = !lean_is_exclusive(v_c_85_);
if (v_isSharedCheck_107_ == 0)
{
lean_object* v_unused_108_; lean_object* v_unused_109_; 
v_unused_108_ = lean_ctor_get(v_c_85_, 2);
lean_dec(v_unused_108_);
v_unused_109_ = lean_ctor_get(v_c_85_, 1);
lean_dec(v_unused_109_);
v___x_92_ = v_c_85_;
v_isShared_93_ = v_isSharedCheck_107_;
goto v_resetjp_91_;
}
else
{
lean_inc(v_adam_90_);
lean_dec(v_c_85_);
v___x_92_ = lean_box(0);
v_isShared_93_ = v_isSharedCheck_107_;
goto v_resetjp_91_;
}
v_resetjp_91_:
{
lean_object* v_00_u03b7_94_; lean_object* v___x_95_; lean_object* v___x_96_; lean_object* v___x_97_; lean_object* v___x_98_; lean_object* v___x_100_; 
v_00_u03b7_94_ = lean_ctor_get(v_adam_90_, 3);
lean_inc(v_00_u03b7_94_);
lean_dec_ref(v_adam_90_);
lean_inc(v_p_89_);
lean_inc(v_t_88_);
v___x_95_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_95_, 0, v_t_88_);
lean_ctor_set(v___x_95_, 1, v_p_89_);
v___x_96_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_idx(v_S_83_, v_d_84_, v___x_95_);
lean_dec_ref_known(v___x_95_, 2);
v___x_97_ = lean_apply_1(v_u_86_, v___x_96_);
v___x_98_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_yR___closed__0, &lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_yR___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_yR___closed__0);
if (v_isShared_93_ == 0)
{
lean_ctor_set_tag(v___x_92_, 3);
lean_ctor_set(v___x_92_, 2, v_p_89_);
lean_ctor_set(v___x_92_, 1, v_t_88_);
lean_ctor_set(v___x_92_, 0, v___x_98_);
v___x_100_ = v___x_92_;
goto v_reusejp_99_;
}
else
{
lean_object* v_reuseFailAlloc_106_; 
v_reuseFailAlloc_106_ = lean_alloc_ctor(3, 3, 0);
lean_ctor_set(v_reuseFailAlloc_106_, 0, v___x_98_);
lean_ctor_set(v_reuseFailAlloc_106_, 1, v_t_88_);
lean_ctor_set(v_reuseFailAlloc_106_, 2, v_p_89_);
v___x_100_ = v_reuseFailAlloc_106_;
goto v_reusejp_99_;
}
v_reusejp_99_:
{
lean_object* v___x_101_; lean_object* v___x_102_; lean_object* v___f_103_; lean_object* v___f_104_; lean_object* v___f_105_; 
v___x_101_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_idx(v_S_83_, v_d_84_, v___x_100_);
lean_dec_ref(v___x_100_);
v___x_102_ = lean_apply_1(v_z_87_, v___x_101_);
v___f_103_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_103_, 0, v_00_u03b7_94_);
lean_closure_set(v___f_103_, 1, v___x_102_);
v___f_104_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_104_, 0, v___f_103_);
v___f_105_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_105_, 0, v___x_97_);
lean_closure_set(v___f_105_, 1, v___f_104_);
return v___f_105_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_yR___boxed(lean_object* v_S_110_, lean_object* v_d_111_, lean_object* v_c_112_, lean_object* v_u_113_, lean_object* v_z_114_, lean_object* v_t_115_, lean_object* v_p_116_){
_start:
{
lean_object* v_res_117_; 
v_res_117_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_yR(v_S_110_, v_d_111_, v_c_112_, v_u_113_, v_z_114_, v_t_115_, v_p_116_);
lean_dec(v_d_111_);
lean_dec(v_S_110_);
return v_res_117_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_fR(lean_object* v_S_118_, lean_object* v_d_119_, lean_object* v_z_120_, lean_object* v_t_121_, lean_object* v_p_122_){
_start:
{
lean_object* v___x_123_; lean_object* v___x_124_; lean_object* v___x_125_; 
v___x_123_ = lean_alloc_ctor(6, 2, 0);
lean_ctor_set(v___x_123_, 0, v_t_121_);
lean_ctor_set(v___x_123_, 1, v_p_122_);
v___x_124_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_idx(v_S_118_, v_d_119_, v___x_123_);
lean_dec_ref_known(v___x_123_, 2);
v___x_125_ = lean_apply_1(v_z_120_, v___x_124_);
return v___x_125_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_fR___boxed(lean_object* v_S_126_, lean_object* v_d_127_, lean_object* v_z_128_, lean_object* v_t_129_, lean_object* v_p_130_){
_start:
{
lean_object* v_res_131_; 
v_res_131_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_fR(v_S_126_, v_d_127_, v_z_128_, v_t_129_, v_p_130_);
lean_dec(v_d_127_);
lean_dec(v_S_126_);
return v_res_131_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_gvR___lam__0(lean_object* v_c_132_, lean_object* v_S_133_, lean_object* v_d_134_, lean_object* v_z_135_, lean_object* v_r_136_, lean_object* v_u_137_, lean_object* v_p_138_){
_start:
{
lean_object* v_dl_139_; lean_object* v___x_140_; lean_object* v___x_141_; lean_object* v___x_142_; lean_object* v___f_143_; 
v_dl_139_ = lean_ctor_get(v_c_132_, 1);
lean_inc_n(v_p_138_, 2);
lean_inc(v_r_136_);
lean_inc(v_z_135_);
v___x_140_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_fR(v_S_133_, v_d_134_, v_z_135_, v_r_136_, v_p_138_);
lean_inc(v_dl_139_);
v___x_141_ = lean_apply_2(v_dl_139_, v_p_138_, v___x_140_);
v___x_142_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_yR(v_S_133_, v_d_134_, v_c_132_, v_u_137_, v_z_135_, v_r_136_, v_p_138_);
v___f_143_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_143_, 0, v___x_141_);
lean_closure_set(v___f_143_, 1, v___x_142_);
return v___f_143_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_gvR___lam__0___boxed(lean_object* v_c_144_, lean_object* v_S_145_, lean_object* v_d_146_, lean_object* v_z_147_, lean_object* v_r_148_, lean_object* v_u_149_, lean_object* v_p_150_){
_start:
{
lean_object* v_res_151_; 
v_res_151_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_gvR___lam__0(v_c_144_, v_S_145_, v_d_146_, v_z_147_, v_r_148_, v_u_149_, v_p_150_);
lean_dec(v_d_146_);
lean_dec(v_S_145_);
return v_res_151_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_gvR(lean_object* v_S_152_, lean_object* v_d_153_, lean_object* v_c_154_, lean_object* v_u_155_, lean_object* v_z_156_, lean_object* v_r_157_){
_start:
{
lean_object* v___f_158_; lean_object* v___x_159_; lean_object* v___x_160_; 
lean_inc(v_S_152_);
v___f_158_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_gvR___lam__0___boxed), 7, 6);
lean_closure_set(v___f_158_, 0, v_c_154_);
lean_closure_set(v___f_158_, 1, v_S_152_);
lean_closure_set(v___f_158_, 2, v_d_153_);
lean_closure_set(v___f_158_, 3, v_z_156_);
lean_closure_set(v___f_158_, 4, v_r_157_);
lean_closure_set(v___f_158_, 5, v_u_155_);
v___x_159_ = l_List_finRange(v_S_152_);
v___x_160_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_159_, v___f_158_);
return v___x_160_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_gAR(lean_object* v_S_161_, lean_object* v_d_162_, lean_object* v_c_163_, lean_object* v_u_164_, lean_object* v_z_165_, lean_object* v_t_166_, lean_object* v_p_167_){
_start:
{
lean_object* v_adam_168_; lean_object* v_dl_169_; lean_object* v_00_u03b7_170_; lean_object* v___x_171_; lean_object* v___x_172_; lean_object* v___x_173_; lean_object* v___x_174_; lean_object* v___x_175_; lean_object* v___x_176_; lean_object* v___x_177_; lean_object* v___x_178_; lean_object* v___f_179_; lean_object* v___f_180_; lean_object* v___f_181_; lean_object* v___f_182_; 
v_adam_168_ = lean_ctor_get(v_c_163_, 0);
lean_inc_ref(v_adam_168_);
v_dl_169_ = lean_ctor_get(v_c_163_, 1);
lean_inc(v_dl_169_);
lean_dec_ref(v_c_163_);
v_00_u03b7_170_ = lean_ctor_get(v_adam_168_, 3);
lean_inc(v_00_u03b7_170_);
lean_dec_ref(v_adam_168_);
lean_inc(v_p_167_);
lean_inc_n(v_t_166_, 2);
lean_inc(v_z_165_);
v___x_171_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_fR(v_S_161_, v_d_162_, v_z_165_, v_t_166_, v_p_167_);
v___x_172_ = lean_apply_2(v_dl_169_, v_p_167_, v___x_171_);
v___x_173_ = lean_alloc_ctor(7, 1, 0);
lean_ctor_set(v___x_173_, 0, v_t_166_);
v___x_174_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_idx(v_S_161_, v_d_162_, v___x_173_);
lean_dec_ref_known(v___x_173_, 1);
v___x_175_ = lean_apply_1(v_u_164_, v___x_174_);
v___x_176_ = lean_alloc_ctor(8, 1, 0);
lean_ctor_set(v___x_176_, 0, v_t_166_);
v___x_177_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_idx(v_S_161_, v_d_162_, v___x_176_);
lean_dec_ref_known(v___x_176_, 1);
v___x_178_ = lean_apply_1(v_z_165_, v___x_177_);
v___f_179_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_179_, 0, v_00_u03b7_170_);
lean_closure_set(v___f_179_, 1, v___x_178_);
v___f_180_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_180_, 0, v___f_179_);
v___f_181_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_181_, 0, v___x_175_);
lean_closure_set(v___f_181_, 1, v___f_180_);
v___f_182_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_182_, 0, v___x_172_);
lean_closure_set(v___f_182_, 1, v___f_181_);
return v___f_182_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_gAR___boxed(lean_object* v_S_183_, lean_object* v_d_184_, lean_object* v_c_185_, lean_object* v_u_186_, lean_object* v_z_187_, lean_object* v_t_188_, lean_object* v_p_189_){
_start:
{
lean_object* v_res_190_; 
v_res_190_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_gAR(v_S_183_, v_d_184_, v_c_185_, v_u_186_, v_z_187_, v_t_188_, v_p_189_);
lean_dec(v_d_184_);
lean_dec(v_S_183_);
return v_res_190_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_Layout(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_Run(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_Rows(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_Layout(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_Run(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
