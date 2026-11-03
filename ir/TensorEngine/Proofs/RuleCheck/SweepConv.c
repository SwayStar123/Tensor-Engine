// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.SweepConv
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.Sweep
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
uint8_t lp_TensorEngine_TensorEngine_Rules_Exp_le(lean_object*, lean_object*);
lean_object* lp_mathlib_Multiset_filter___redArg(lean_object*, lean_object*);
lean_object* l_List_lengthTR___redArg(lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lp_plausible_List_foldr___at___00List_sum___at___00__private_Plausible_Gen_0__Plausible_Gen_sumFst_spec__1_spec__1(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* l_List_reverse___redArg(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Streams_find(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_sweep(uint8_t, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_iterFrom(uint8_t, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_iterFrom___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_SweepConv_0__TensorEngine_Rules_iterFrom_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_SweepConv_0__TensorEngine_Rules_iterFrom_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_SweepConv_0__TensorEngine_Rules_iterFrom_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_SweepConv_0__TensorEngine_Rules_iterFrom_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_keysOf_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_keysOf(lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_pot___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_pot___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_pot(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Phi_spec__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Phi_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_sum___at___00TensorEngine_Rules_Phi_spec__1(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_sum___at___00TensorEngine_Rules_Phi_spec__1___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Phi(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Phi___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_SweepConv_0__TensorEngine_Rules_pot_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_SweepConv_0__TensorEngine_Rules_pot_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_iterFrom(uint8_t v_strict_1_, lean_object* v_ops_2_, lean_object* v_env_3_, lean_object* v_x_4_, lean_object* v_x_5_){
_start:
{
lean_object* v_zero_6_; uint8_t v_isZero_7_; 
v_zero_6_ = lean_unsigned_to_nat(0u);
v_isZero_7_ = lean_nat_dec_eq(v_x_5_, v_zero_6_);
if (v_isZero_7_ == 1)
{
lean_object* v___x_8_; 
lean_dec(v_x_5_);
lean_dec(v_env_3_);
lean_dec(v_ops_2_);
v___x_8_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_8_, 0, v_x_4_);
return v___x_8_;
}
else
{
lean_object* v___x_9_; 
lean_inc(v_env_3_);
lean_inc(v_ops_2_);
v___x_9_ = lp_TensorEngine_TensorEngine_Rules_sweep(v_strict_1_, v_ops_2_, v_env_3_, v_x_4_);
if (lean_obj_tag(v___x_9_) == 0)
{
lean_object* v___x_10_; 
lean_dec(v_x_5_);
lean_dec(v_env_3_);
lean_dec(v_ops_2_);
v___x_10_ = lean_box(0);
return v___x_10_;
}
else
{
lean_object* v_val_11_; lean_object* v_snd_12_; lean_object* v_one_13_; lean_object* v_n_14_; 
v_val_11_ = lean_ctor_get(v___x_9_, 0);
lean_inc(v_val_11_);
lean_dec_ref_known(v___x_9_, 1);
v_snd_12_ = lean_ctor_get(v_val_11_, 1);
lean_inc(v_snd_12_);
lean_dec(v_val_11_);
v_one_13_ = lean_unsigned_to_nat(1u);
v_n_14_ = lean_nat_sub(v_x_5_, v_one_13_);
lean_dec(v_x_5_);
v_x_4_ = v_snd_12_;
v_x_5_ = v_n_14_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_iterFrom___boxed(lean_object* v_strict_16_, lean_object* v_ops_17_, lean_object* v_env_18_, lean_object* v_x_19_, lean_object* v_x_20_){
_start:
{
uint8_t v_strict_boxed_21_; lean_object* v_res_22_; 
v_strict_boxed_21_ = lean_unbox(v_strict_16_);
v_res_22_ = lp_TensorEngine_TensorEngine_Rules_iterFrom(v_strict_boxed_21_, v_ops_17_, v_env_18_, v_x_19_, v_x_20_);
return v_res_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_SweepConv_0__TensorEngine_Rules_iterFrom_match__1_splitter___redArg(lean_object* v_x_23_, lean_object* v_x_24_, lean_object* v_h__1_25_, lean_object* v_h__2_26_){
_start:
{
lean_object* v_zero_27_; uint8_t v_isZero_28_; 
v_zero_27_ = lean_unsigned_to_nat(0u);
v_isZero_28_ = lean_nat_dec_eq(v_x_24_, v_zero_27_);
if (v_isZero_28_ == 1)
{
lean_object* v___x_29_; 
lean_dec(v_h__2_26_);
v___x_29_ = lean_apply_1(v_h__1_25_, v_x_23_);
return v___x_29_;
}
else
{
lean_object* v_one_30_; lean_object* v_n_31_; lean_object* v___x_32_; 
lean_dec(v_h__1_25_);
v_one_30_ = lean_unsigned_to_nat(1u);
v_n_31_ = lean_nat_sub(v_x_24_, v_one_30_);
v___x_32_ = lean_apply_2(v_h__2_26_, v_x_23_, v_n_31_);
return v___x_32_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_SweepConv_0__TensorEngine_Rules_iterFrom_match__1_splitter___redArg___boxed(lean_object* v_x_33_, lean_object* v_x_34_, lean_object* v_h__1_35_, lean_object* v_h__2_36_){
_start:
{
lean_object* v_res_37_; 
v_res_37_ = lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_SweepConv_0__TensorEngine_Rules_iterFrom_match__1_splitter___redArg(v_x_33_, v_x_34_, v_h__1_35_, v_h__2_36_);
lean_dec(v_x_34_);
return v_res_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_SweepConv_0__TensorEngine_Rules_iterFrom_match__1_splitter(lean_object* v_motive_38_, lean_object* v_x_39_, lean_object* v_x_40_, lean_object* v_h__1_41_, lean_object* v_h__2_42_){
_start:
{
lean_object* v_zero_43_; uint8_t v_isZero_44_; 
v_zero_43_ = lean_unsigned_to_nat(0u);
v_isZero_44_ = lean_nat_dec_eq(v_x_40_, v_zero_43_);
if (v_isZero_44_ == 1)
{
lean_object* v___x_45_; 
lean_dec(v_h__2_42_);
v___x_45_ = lean_apply_1(v_h__1_41_, v_x_39_);
return v___x_45_;
}
else
{
lean_object* v_one_46_; lean_object* v_n_47_; lean_object* v___x_48_; 
lean_dec(v_h__1_41_);
v_one_46_ = lean_unsigned_to_nat(1u);
v_n_47_ = lean_nat_sub(v_x_40_, v_one_46_);
v___x_48_ = lean_apply_2(v_h__2_42_, v_x_39_, v_n_47_);
return v___x_48_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_SweepConv_0__TensorEngine_Rules_iterFrom_match__1_splitter___boxed(lean_object* v_motive_49_, lean_object* v_x_50_, lean_object* v_x_51_, lean_object* v_h__1_52_, lean_object* v_h__2_53_){
_start:
{
lean_object* v_res_54_; 
v_res_54_ = lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_SweepConv_0__TensorEngine_Rules_iterFrom_match__1_splitter(v_motive_49_, v_x_50_, v_x_51_, v_h__1_52_, v_h__2_53_);
lean_dec(v_x_51_);
return v_res_54_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_keysOf_spec__0(lean_object* v_a_55_, lean_object* v_a_56_){
_start:
{
if (lean_obj_tag(v_a_55_) == 0)
{
lean_object* v___x_57_; 
v___x_57_ = l_List_reverse___redArg(v_a_56_);
return v___x_57_;
}
else
{
lean_object* v_head_58_; lean_object* v_tail_59_; lean_object* v___x_61_; uint8_t v_isShared_62_; uint8_t v_isSharedCheck_68_; 
v_head_58_ = lean_ctor_get(v_a_55_, 0);
v_tail_59_ = lean_ctor_get(v_a_55_, 1);
v_isSharedCheck_68_ = !lean_is_exclusive(v_a_55_);
if (v_isSharedCheck_68_ == 0)
{
v___x_61_ = v_a_55_;
v_isShared_62_ = v_isSharedCheck_68_;
goto v_resetjp_60_;
}
else
{
lean_inc(v_tail_59_);
lean_inc(v_head_58_);
lean_dec(v_a_55_);
v___x_61_ = lean_box(0);
v_isShared_62_ = v_isSharedCheck_68_;
goto v_resetjp_60_;
}
v_resetjp_60_:
{
lean_object* v_fst_63_; lean_object* v___x_65_; 
v_fst_63_ = lean_ctor_get(v_head_58_, 0);
lean_inc(v_fst_63_);
lean_dec(v_head_58_);
if (v_isShared_62_ == 0)
{
lean_ctor_set(v___x_61_, 1, v_a_56_);
lean_ctor_set(v___x_61_, 0, v_fst_63_);
v___x_65_ = v___x_61_;
goto v_reusejp_64_;
}
else
{
lean_object* v_reuseFailAlloc_67_; 
v_reuseFailAlloc_67_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_67_, 0, v_fst_63_);
lean_ctor_set(v_reuseFailAlloc_67_, 1, v_a_56_);
v___x_65_ = v_reuseFailAlloc_67_;
goto v_reusejp_64_;
}
v_reusejp_64_:
{
v_a_55_ = v_tail_59_;
v_a_56_ = v___x_65_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_keysOf(lean_object* v_S_69_){
_start:
{
lean_object* v___x_70_; lean_object* v___x_71_; 
v___x_70_ = lean_box(0);
v___x_71_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_keysOf_spec__0(v_S_69_, v___x_70_);
return v___x_71_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_pot___lam__0(lean_object* v_val_72_, lean_object* v_a_73_){
_start:
{
uint8_t v___x_74_; 
v___x_74_ = lp_TensorEngine_TensorEngine_Rules_Exp_le(v_a_73_, v_val_72_);
return v___x_74_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_pot___lam__0___boxed(lean_object* v_val_75_, lean_object* v_a_76_){
_start:
{
uint8_t v_res_77_; lean_object* v_r_78_; 
v_res_77_ = lp_TensorEngine_TensorEngine_Rules_pot___lam__0(v_val_75_, v_a_76_);
v_r_78_ = lean_box(v_res_77_);
return v_r_78_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_pot(lean_object* v_V_79_, lean_object* v_x_80_){
_start:
{
if (lean_obj_tag(v_x_80_) == 1)
{
lean_object* v_val_81_; 
v_val_81_ = lean_ctor_get(v_x_80_, 0);
lean_inc(v_val_81_);
lean_dec_ref_known(v_x_80_, 1);
if (lean_obj_tag(v_val_81_) == 1)
{
lean_object* v_val_82_; lean_object* v___f_83_; lean_object* v___x_84_; lean_object* v___x_85_; lean_object* v___x_86_; lean_object* v___x_87_; 
v_val_82_ = lean_ctor_get(v_val_81_, 0);
lean_inc(v_val_82_);
lean_dec_ref_known(v_val_81_, 1);
v___f_83_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_pot___lam__0___boxed), 2, 1);
lean_closure_set(v___f_83_, 0, v_val_82_);
v___x_84_ = lean_unsigned_to_nat(1u);
v___x_85_ = lp_mathlib_Multiset_filter___redArg(v___f_83_, v_V_79_);
v___x_86_ = l_List_lengthTR___redArg(v___x_85_);
lean_dec(v___x_85_);
v___x_87_ = lean_nat_add(v___x_84_, v___x_86_);
lean_dec(v___x_86_);
return v___x_87_;
}
else
{
lean_object* v___x_88_; 
lean_dec(v_val_81_);
lean_dec(v_V_79_);
v___x_88_ = lean_unsigned_to_nat(0u);
return v___x_88_;
}
}
else
{
lean_object* v___x_89_; 
lean_dec(v_x_80_);
lean_dec(v_V_79_);
v___x_89_ = lean_unsigned_to_nat(0u);
return v___x_89_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Phi_spec__0(lean_object* v_S_90_, lean_object* v_V_91_, lean_object* v_a_92_, lean_object* v_a_93_){
_start:
{
if (lean_obj_tag(v_a_92_) == 0)
{
lean_object* v___x_94_; 
lean_dec(v_V_91_);
v___x_94_ = l_List_reverse___redArg(v_a_93_);
return v___x_94_;
}
else
{
lean_object* v_head_95_; lean_object* v_tail_96_; lean_object* v___x_98_; uint8_t v_isShared_99_; uint8_t v_isSharedCheck_106_; 
v_head_95_ = lean_ctor_get(v_a_92_, 0);
v_tail_96_ = lean_ctor_get(v_a_92_, 1);
v_isSharedCheck_106_ = !lean_is_exclusive(v_a_92_);
if (v_isSharedCheck_106_ == 0)
{
v___x_98_ = v_a_92_;
v_isShared_99_ = v_isSharedCheck_106_;
goto v_resetjp_97_;
}
else
{
lean_inc(v_tail_96_);
lean_inc(v_head_95_);
lean_dec(v_a_92_);
v___x_98_ = lean_box(0);
v_isShared_99_ = v_isSharedCheck_106_;
goto v_resetjp_97_;
}
v_resetjp_97_:
{
lean_object* v___x_100_; lean_object* v___x_101_; lean_object* v___x_103_; 
v___x_100_ = lp_TensorEngine_TensorEngine_Rules_Streams_find(v_S_90_, v_head_95_);
lean_dec(v_head_95_);
lean_inc(v_V_91_);
v___x_101_ = lp_TensorEngine_TensorEngine_Rules_pot(v_V_91_, v___x_100_);
if (v_isShared_99_ == 0)
{
lean_ctor_set(v___x_98_, 1, v_a_93_);
lean_ctor_set(v___x_98_, 0, v___x_101_);
v___x_103_ = v___x_98_;
goto v_reusejp_102_;
}
else
{
lean_object* v_reuseFailAlloc_105_; 
v_reuseFailAlloc_105_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_105_, 0, v___x_101_);
lean_ctor_set(v_reuseFailAlloc_105_, 1, v_a_93_);
v___x_103_ = v_reuseFailAlloc_105_;
goto v_reusejp_102_;
}
v_reusejp_102_:
{
v_a_92_ = v_tail_96_;
v_a_93_ = v___x_103_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Phi_spec__0___boxed(lean_object* v_S_107_, lean_object* v_V_108_, lean_object* v_a_109_, lean_object* v_a_110_){
_start:
{
lean_object* v_res_111_; 
v_res_111_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Phi_spec__0(v_S_107_, v_V_108_, v_a_109_, v_a_110_);
lean_dec(v_S_107_);
return v_res_111_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_sum___at___00TensorEngine_Rules_Phi_spec__1(lean_object* v_l_112_){
_start:
{
lean_object* v___x_113_; lean_object* v___x_114_; 
v___x_113_ = lean_unsigned_to_nat(0u);
v___x_114_ = lp_plausible_List_foldr___at___00List_sum___at___00__private_Plausible_Gen_0__Plausible_Gen_sumFst_spec__1_spec__1(v___x_113_, v_l_112_);
return v___x_114_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_sum___at___00TensorEngine_Rules_Phi_spec__1___boxed(lean_object* v_l_115_){
_start:
{
lean_object* v_res_116_; 
v_res_116_ = lp_TensorEngine_List_sum___at___00TensorEngine_Rules_Phi_spec__1(v_l_115_);
lean_dec(v_l_115_);
return v_res_116_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Phi(lean_object* v_V_117_, lean_object* v_K_118_, lean_object* v_S_119_){
_start:
{
lean_object* v___x_120_; lean_object* v___x_121_; lean_object* v___x_122_; 
v___x_120_ = lean_box(0);
v___x_121_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Phi_spec__0(v_S_119_, v_V_117_, v_K_118_, v___x_120_);
v___x_122_ = lp_TensorEngine_List_sum___at___00TensorEngine_Rules_Phi_spec__1(v___x_121_);
lean_dec(v___x_121_);
return v___x_122_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Phi___boxed(lean_object* v_V_123_, lean_object* v_K_124_, lean_object* v_S_125_){
_start:
{
lean_object* v_res_126_; 
v_res_126_ = lp_TensorEngine_TensorEngine_Rules_Phi(v_V_123_, v_K_124_, v_S_125_);
lean_dec(v_S_125_);
return v_res_126_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_SweepConv_0__TensorEngine_Rules_pot_match__1_splitter___redArg(lean_object* v_x_127_, lean_object* v_h__1_128_, lean_object* v_h__2_129_){
_start:
{
if (lean_obj_tag(v_x_127_) == 1)
{
lean_object* v_val_130_; 
v_val_130_ = lean_ctor_get(v_x_127_, 0);
if (lean_obj_tag(v_val_130_) == 1)
{
lean_object* v_val_131_; lean_object* v___x_132_; 
lean_inc_ref(v_val_130_);
lean_dec_ref_known(v_x_127_, 1);
lean_dec(v_h__2_129_);
v_val_131_ = lean_ctor_get(v_val_130_, 0);
lean_inc(v_val_131_);
lean_dec_ref_known(v_val_130_, 1);
v___x_132_ = lean_apply_1(v_h__1_128_, v_val_131_);
return v___x_132_;
}
else
{
lean_object* v___x_133_; 
lean_dec(v_h__1_128_);
v___x_133_ = lean_apply_2(v_h__2_129_, v_x_127_, lean_box(0));
return v___x_133_;
}
}
else
{
lean_object* v___x_134_; 
lean_dec(v_h__1_128_);
v___x_134_ = lean_apply_2(v_h__2_129_, v_x_127_, lean_box(0));
return v___x_134_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_SweepConv_0__TensorEngine_Rules_pot_match__1_splitter(lean_object* v_motive_135_, lean_object* v_x_136_, lean_object* v_h__1_137_, lean_object* v_h__2_138_){
_start:
{
if (lean_obj_tag(v_x_136_) == 1)
{
lean_object* v_val_139_; 
v_val_139_ = lean_ctor_get(v_x_136_, 0);
if (lean_obj_tag(v_val_139_) == 1)
{
lean_object* v_val_140_; lean_object* v___x_141_; 
lean_inc_ref(v_val_139_);
lean_dec_ref_known(v_x_136_, 1);
lean_dec(v_h__2_138_);
v_val_140_ = lean_ctor_get(v_val_139_, 0);
lean_inc(v_val_140_);
lean_dec_ref_known(v_val_139_, 1);
v___x_141_ = lean_apply_1(v_h__1_137_, v_val_140_);
return v___x_141_;
}
else
{
lean_object* v___x_142_; 
lean_dec(v_h__1_137_);
v___x_142_ = lean_apply_2(v_h__2_138_, v_x_136_, lean_box(0));
return v___x_142_;
}
}
else
{
lean_object* v___x_143_; 
lean_dec(v_h__1_137_);
v___x_143_ = lean_apply_2(v_h__2_138_, v_x_136_, lean_box(0));
return v___x_143_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Sweep(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_SweepConv(uint8_t builtin) {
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
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
