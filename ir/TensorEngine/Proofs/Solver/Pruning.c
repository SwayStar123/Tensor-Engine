// Lean compiler output
// Module: TensorEngine.Proofs.Solver.Pruning
// Imports: public import Init public meta import Init public import Mathlib.Algebra.Order.Archimedean.Real.Basic public import Mathlib.Data.Rat.BigOperators public import TensorEngine.Proofs.Solver.Check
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Pruning_0__TensorEngine_Solver_addTerm_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Pruning_0__TensorEngine_Solver_addTerm_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Pruning_0__TensorEngine_Solver_pruningStep_match__6_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Pruning_0__TensorEngine_Solver_pruningStep_match__6_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Pruning_0__TensorEngine_Solver_pruningStep_match__3_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Pruning_0__TensorEngine_Solver_pruningStep_match__3_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Pruning_0__TensorEngine_Solver_pruningStep_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Pruning_0__TensorEngine_Solver_pruningStep_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Pruning_0__TensorEngine_Solver_pruningReplay_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Pruning_0__TensorEngine_Solver_pruningReplay_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Pruning_0__TensorEngine_Solver_addTerm_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_){
_start:
{
if (lean_obj_tag(v_x_1_) == 0)
{
lean_object* v___x_4_; lean_object* v___x_5_; 
lean_dec(v_h__2_3_);
v___x_4_ = lean_box(0);
v___x_5_ = lean_apply_1(v_h__1_2_, v___x_4_);
return v___x_5_;
}
else
{
lean_object* v_head_6_; lean_object* v_tail_7_; lean_object* v___x_8_; 
lean_dec(v_h__1_2_);
v_head_6_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_head_6_);
v_tail_7_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_tail_7_);
lean_dec_ref_known(v_x_1_, 2);
v___x_8_ = lean_apply_2(v_h__2_3_, v_head_6_, v_tail_7_);
return v___x_8_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Pruning_0__TensorEngine_Solver_addTerm_match__1_splitter(lean_object* v_motive_9_, lean_object* v_x_10_, lean_object* v_h__1_11_, lean_object* v_h__2_12_){
_start:
{
if (lean_obj_tag(v_x_10_) == 0)
{
lean_object* v___x_13_; lean_object* v___x_14_; 
lean_dec(v_h__2_12_);
v___x_13_ = lean_box(0);
v___x_14_ = lean_apply_1(v_h__1_11_, v___x_13_);
return v___x_14_;
}
else
{
lean_object* v_head_15_; lean_object* v_tail_16_; lean_object* v___x_17_; 
lean_dec(v_h__1_11_);
v_head_15_ = lean_ctor_get(v_x_10_, 0);
lean_inc(v_head_15_);
v_tail_16_ = lean_ctor_get(v_x_10_, 1);
lean_inc(v_tail_16_);
lean_dec_ref_known(v_x_10_, 2);
v___x_17_ = lean_apply_2(v_h__2_12_, v_head_15_, v_tail_16_);
return v___x_17_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Pruning_0__TensorEngine_Solver_pruningStep_match__6_splitter___redArg(lean_object* v_x_18_, lean_object* v_h__1_19_, lean_object* v_h__2_20_, lean_object* v_h__3_21_, lean_object* v_h__4_22_){
_start:
{
switch(lean_obj_tag(v_x_18_))
{
case 0:
{
lean_object* v_position_23_; lean_object* v_remove_24_; lean_object* v_keep_25_; lean_object* v___x_26_; 
lean_dec(v_h__4_22_);
lean_dec(v_h__3_21_);
lean_dec(v_h__2_20_);
v_position_23_ = lean_ctor_get(v_x_18_, 0);
lean_inc(v_position_23_);
v_remove_24_ = lean_ctor_get(v_x_18_, 1);
lean_inc(v_remove_24_);
v_keep_25_ = lean_ctor_get(v_x_18_, 2);
lean_inc(v_keep_25_);
lean_dec_ref_known(v_x_18_, 3);
v___x_26_ = lean_apply_3(v_h__1_19_, v_position_23_, v_remove_24_, v_keep_25_);
return v___x_26_;
}
case 1:
{
lean_object* v_position_27_; lean_object* v_source_28_; lean_object* v_target_29_; lean_object* v_dual_30_; lean_object* v___x_31_; 
lean_dec(v_h__4_22_);
lean_dec(v_h__3_21_);
lean_dec(v_h__1_19_);
v_position_27_ = lean_ctor_get(v_x_18_, 0);
lean_inc(v_position_27_);
v_source_28_ = lean_ctor_get(v_x_18_, 1);
lean_inc(v_source_28_);
v_target_29_ = lean_ctor_get(v_x_18_, 2);
lean_inc(v_target_29_);
v_dual_30_ = lean_ctor_get(v_x_18_, 3);
lean_inc(v_dual_30_);
lean_dec_ref_known(v_x_18_, 4);
v___x_31_ = lean_apply_4(v_h__2_20_, v_position_27_, v_source_28_, v_target_29_, v_dual_30_);
return v___x_31_;
}
case 2:
{
lean_object* v_position_32_; lean_object* v_target_33_; lean_object* v_dual_34_; lean_object* v___x_35_; 
lean_dec(v_h__4_22_);
lean_dec(v_h__2_20_);
lean_dec(v_h__1_19_);
v_position_32_ = lean_ctor_get(v_x_18_, 0);
lean_inc(v_position_32_);
v_target_33_ = lean_ctor_get(v_x_18_, 1);
lean_inc(v_target_33_);
v_dual_34_ = lean_ctor_get(v_x_18_, 2);
lean_inc(v_dual_34_);
lean_dec_ref_known(v_x_18_, 3);
v___x_35_ = lean_apply_3(v_h__3_21_, v_position_32_, v_target_33_, v_dual_34_);
return v___x_35_;
}
default: 
{
lean_object* v_position_36_; lean_object* v_source_37_; lean_object* v_targets_38_; lean_object* v_duals_39_; lean_object* v___x_40_; 
lean_dec(v_h__3_21_);
lean_dec(v_h__2_20_);
lean_dec(v_h__1_19_);
v_position_36_ = lean_ctor_get(v_x_18_, 0);
lean_inc(v_position_36_);
v_source_37_ = lean_ctor_get(v_x_18_, 1);
lean_inc(v_source_37_);
v_targets_38_ = lean_ctor_get(v_x_18_, 2);
lean_inc(v_targets_38_);
v_duals_39_ = lean_ctor_get(v_x_18_, 3);
lean_inc(v_duals_39_);
lean_dec_ref_known(v_x_18_, 4);
v___x_40_ = lean_apply_4(v_h__4_22_, v_position_36_, v_source_37_, v_targets_38_, v_duals_39_);
return v___x_40_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Pruning_0__TensorEngine_Solver_pruningStep_match__6_splitter(lean_object* v_motive_41_, lean_object* v_x_42_, lean_object* v_h__1_43_, lean_object* v_h__2_44_, lean_object* v_h__3_45_, lean_object* v_h__4_46_){
_start:
{
switch(lean_obj_tag(v_x_42_))
{
case 0:
{
lean_object* v_position_47_; lean_object* v_remove_48_; lean_object* v_keep_49_; lean_object* v___x_50_; 
lean_dec(v_h__4_46_);
lean_dec(v_h__3_45_);
lean_dec(v_h__2_44_);
v_position_47_ = lean_ctor_get(v_x_42_, 0);
lean_inc(v_position_47_);
v_remove_48_ = lean_ctor_get(v_x_42_, 1);
lean_inc(v_remove_48_);
v_keep_49_ = lean_ctor_get(v_x_42_, 2);
lean_inc(v_keep_49_);
lean_dec_ref_known(v_x_42_, 3);
v___x_50_ = lean_apply_3(v_h__1_43_, v_position_47_, v_remove_48_, v_keep_49_);
return v___x_50_;
}
case 1:
{
lean_object* v_position_51_; lean_object* v_source_52_; lean_object* v_target_53_; lean_object* v_dual_54_; lean_object* v___x_55_; 
lean_dec(v_h__4_46_);
lean_dec(v_h__3_45_);
lean_dec(v_h__1_43_);
v_position_51_ = lean_ctor_get(v_x_42_, 0);
lean_inc(v_position_51_);
v_source_52_ = lean_ctor_get(v_x_42_, 1);
lean_inc(v_source_52_);
v_target_53_ = lean_ctor_get(v_x_42_, 2);
lean_inc(v_target_53_);
v_dual_54_ = lean_ctor_get(v_x_42_, 3);
lean_inc(v_dual_54_);
lean_dec_ref_known(v_x_42_, 4);
v___x_55_ = lean_apply_4(v_h__2_44_, v_position_51_, v_source_52_, v_target_53_, v_dual_54_);
return v___x_55_;
}
case 2:
{
lean_object* v_position_56_; lean_object* v_target_57_; lean_object* v_dual_58_; lean_object* v___x_59_; 
lean_dec(v_h__4_46_);
lean_dec(v_h__2_44_);
lean_dec(v_h__1_43_);
v_position_56_ = lean_ctor_get(v_x_42_, 0);
lean_inc(v_position_56_);
v_target_57_ = lean_ctor_get(v_x_42_, 1);
lean_inc(v_target_57_);
v_dual_58_ = lean_ctor_get(v_x_42_, 2);
lean_inc(v_dual_58_);
lean_dec_ref_known(v_x_42_, 3);
v___x_59_ = lean_apply_3(v_h__3_45_, v_position_56_, v_target_57_, v_dual_58_);
return v___x_59_;
}
default: 
{
lean_object* v_position_60_; lean_object* v_source_61_; lean_object* v_targets_62_; lean_object* v_duals_63_; lean_object* v___x_64_; 
lean_dec(v_h__3_45_);
lean_dec(v_h__2_44_);
lean_dec(v_h__1_43_);
v_position_60_ = lean_ctor_get(v_x_42_, 0);
lean_inc(v_position_60_);
v_source_61_ = lean_ctor_get(v_x_42_, 1);
lean_inc(v_source_61_);
v_targets_62_ = lean_ctor_get(v_x_42_, 2);
lean_inc(v_targets_62_);
v_duals_63_ = lean_ctor_get(v_x_42_, 3);
lean_inc(v_duals_63_);
lean_dec_ref_known(v_x_42_, 4);
v___x_64_ = lean_apply_4(v_h__4_46_, v_position_60_, v_source_61_, v_targets_62_, v_duals_63_);
return v___x_64_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Pruning_0__TensorEngine_Solver_pruningStep_match__3_splitter___redArg(lean_object* v_x_65_, lean_object* v_x_66_, lean_object* v_x_67_, lean_object* v_h__1_68_, lean_object* v_h__2_69_){
_start:
{
if (lean_obj_tag(v_x_65_) == 1)
{
if (lean_obj_tag(v_x_66_) == 1)
{
if (lean_obj_tag(v_x_67_) == 1)
{
lean_object* v_val_70_; lean_object* v_val_71_; lean_object* v_val_72_; lean_object* v___x_73_; 
lean_dec(v_h__2_69_);
v_val_70_ = lean_ctor_get(v_x_65_, 0);
lean_inc(v_val_70_);
lean_dec_ref_known(v_x_65_, 1);
v_val_71_ = lean_ctor_get(v_x_66_, 0);
lean_inc(v_val_71_);
lean_dec_ref_known(v_x_66_, 1);
v_val_72_ = lean_ctor_get(v_x_67_, 0);
lean_inc(v_val_72_);
lean_dec_ref_known(v_x_67_, 1);
v___x_73_ = lean_apply_3(v_h__1_68_, v_val_70_, v_val_71_, v_val_72_);
return v___x_73_;
}
else
{
lean_object* v___x_74_; 
lean_dec(v_h__1_68_);
v___x_74_ = lean_apply_4(v_h__2_69_, v_x_65_, v_x_66_, v_x_67_, lean_box(0));
return v___x_74_;
}
}
else
{
lean_object* v___x_75_; 
lean_dec(v_h__1_68_);
v___x_75_ = lean_apply_4(v_h__2_69_, v_x_65_, v_x_66_, v_x_67_, lean_box(0));
return v___x_75_;
}
}
else
{
lean_object* v___x_76_; 
lean_dec(v_h__1_68_);
v___x_76_ = lean_apply_4(v_h__2_69_, v_x_65_, v_x_66_, v_x_67_, lean_box(0));
return v___x_76_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Pruning_0__TensorEngine_Solver_pruningStep_match__3_splitter(lean_object* v_motive_77_, lean_object* v_x_78_, lean_object* v_x_79_, lean_object* v_x_80_, lean_object* v_h__1_81_, lean_object* v_h__2_82_){
_start:
{
if (lean_obj_tag(v_x_78_) == 1)
{
if (lean_obj_tag(v_x_79_) == 1)
{
if (lean_obj_tag(v_x_80_) == 1)
{
lean_object* v_val_83_; lean_object* v_val_84_; lean_object* v_val_85_; lean_object* v___x_86_; 
lean_dec(v_h__2_82_);
v_val_83_ = lean_ctor_get(v_x_78_, 0);
lean_inc(v_val_83_);
lean_dec_ref_known(v_x_78_, 1);
v_val_84_ = lean_ctor_get(v_x_79_, 0);
lean_inc(v_val_84_);
lean_dec_ref_known(v_x_79_, 1);
v_val_85_ = lean_ctor_get(v_x_80_, 0);
lean_inc(v_val_85_);
lean_dec_ref_known(v_x_80_, 1);
v___x_86_ = lean_apply_3(v_h__1_81_, v_val_83_, v_val_84_, v_val_85_);
return v___x_86_;
}
else
{
lean_object* v___x_87_; 
lean_dec(v_h__1_81_);
v___x_87_ = lean_apply_4(v_h__2_82_, v_x_78_, v_x_79_, v_x_80_, lean_box(0));
return v___x_87_;
}
}
else
{
lean_object* v___x_88_; 
lean_dec(v_h__1_81_);
v___x_88_ = lean_apply_4(v_h__2_82_, v_x_78_, v_x_79_, v_x_80_, lean_box(0));
return v___x_88_;
}
}
else
{
lean_object* v___x_89_; 
lean_dec(v_h__1_81_);
v___x_89_ = lean_apply_4(v_h__2_82_, v_x_78_, v_x_79_, v_x_80_, lean_box(0));
return v___x_89_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Pruning_0__TensorEngine_Solver_pruningStep_match__1_splitter___redArg(lean_object* v_x_90_, lean_object* v_h__1_91_, lean_object* v_h__2_92_){
_start:
{
if (lean_obj_tag(v_x_90_) == 0)
{
lean_object* v___x_93_; lean_object* v___x_94_; 
lean_dec(v_h__1_91_);
v___x_93_ = lean_box(0);
v___x_94_ = lean_apply_1(v_h__2_92_, v___x_93_);
return v___x_94_;
}
else
{
lean_object* v_val_95_; lean_object* v___x_96_; 
lean_dec(v_h__2_92_);
v_val_95_ = lean_ctor_get(v_x_90_, 0);
lean_inc(v_val_95_);
lean_dec_ref_known(v_x_90_, 1);
v___x_96_ = lean_apply_1(v_h__1_91_, v_val_95_);
return v___x_96_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Pruning_0__TensorEngine_Solver_pruningStep_match__1_splitter(lean_object* v_motive_97_, lean_object* v_x_98_, lean_object* v_h__1_99_, lean_object* v_h__2_100_){
_start:
{
if (lean_obj_tag(v_x_98_) == 0)
{
lean_object* v___x_101_; lean_object* v___x_102_; 
lean_dec(v_h__1_99_);
v___x_101_ = lean_box(0);
v___x_102_ = lean_apply_1(v_h__2_100_, v___x_101_);
return v___x_102_;
}
else
{
lean_object* v_val_103_; lean_object* v___x_104_; 
lean_dec(v_h__2_100_);
v_val_103_ = lean_ctor_get(v_x_98_, 0);
lean_inc(v_val_103_);
lean_dec_ref_known(v_x_98_, 1);
v___x_104_ = lean_apply_1(v_h__1_99_, v_val_103_);
return v___x_104_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Pruning_0__TensorEngine_Solver_pruningReplay_match__1_splitter___redArg(lean_object* v_x_105_, lean_object* v_x_106_, lean_object* v_h__1_107_, lean_object* v_h__2_108_){
_start:
{
if (lean_obj_tag(v_x_106_) == 0)
{
lean_object* v___x_109_; 
lean_dec(v_h__2_108_);
v___x_109_ = lean_apply_1(v_h__1_107_, v_x_105_);
return v___x_109_;
}
else
{
lean_object* v_head_110_; lean_object* v_tail_111_; lean_object* v___x_112_; 
lean_dec(v_h__1_107_);
v_head_110_ = lean_ctor_get(v_x_106_, 0);
lean_inc(v_head_110_);
v_tail_111_ = lean_ctor_get(v_x_106_, 1);
lean_inc(v_tail_111_);
lean_dec_ref_known(v_x_106_, 2);
v___x_112_ = lean_apply_3(v_h__2_108_, v_x_105_, v_head_110_, v_tail_111_);
return v___x_112_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Pruning_0__TensorEngine_Solver_pruningReplay_match__1_splitter(lean_object* v_motive_113_, lean_object* v_x_114_, lean_object* v_x_115_, lean_object* v_h__1_116_, lean_object* v_h__2_117_){
_start:
{
if (lean_obj_tag(v_x_115_) == 0)
{
lean_object* v___x_118_; 
lean_dec(v_h__2_117_);
v___x_118_ = lean_apply_1(v_h__1_116_, v_x_114_);
return v___x_118_;
}
else
{
lean_object* v_head_119_; lean_object* v_tail_120_; lean_object* v___x_121_; 
lean_dec(v_h__1_116_);
v_head_119_ = lean_ctor_get(v_x_115_, 0);
lean_inc(v_head_119_);
v_tail_120_ = lean_ctor_get(v_x_115_, 1);
lean_inc(v_tail_120_);
lean_dec_ref_known(v_x_115_, 2);
v___x_121_ = lean_apply_3(v_h__2_117_, v_x_114_, v_head_119_, v_tail_120_);
return v___x_121_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_Order_Archimedean_Real_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Data_Rat_BigOperators(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Solver_Check(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Solver_Pruning(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Algebra_Order_Archimedean_Real_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Data_Rat_BigOperators(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Solver_Check(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
