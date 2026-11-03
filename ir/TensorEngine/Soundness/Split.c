// Lean compiler output
// Module: TensorEngine.Soundness.Split
// Imports: public import Init public meta import Init public import TensorEngine.Soundness.Blocks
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
lean_object* lp_TensorEngine_TensorEngine_Soundness_layer___redArg(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Soundness_hidL___redArg(lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lp_mathlib_Equiv_piEquivPiSubtypeProd___redArg(lean_object*);
lean_object* lp_mathlib_Equiv_piCongrLeft___redArg(lean_object*);
lean_object* lp_mathlib_Equiv_refl(lean_object*);
lean_object* lp_mathlib_Equiv_prodCongr___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Equiv_prodComm(lean_object*, lean_object*);
lean_object* lp_mathlib_Equiv_trans___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Equiv_symm___redArg(lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Soundness_splitOut(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_Setup_bpR_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_Setup_bpR_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_Setup_bpR_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_Setup_bpR_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_blkEquiv___redArg___lam__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_blkEquiv___redArg___lam__0___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_blkEquiv___redArg___lam__1(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_blkEquiv___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_blkEquiv___redArg___lam__0___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_blkEquiv___redArg___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_blkEquiv___redArg___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_blkEquiv___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_blkEquiv(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_blkEquiv___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Soundness_hidSplit_spec__0___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Soundness_hidSplit_spec__0___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Soundness_hidSplit_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Soundness_hidSplit_spec__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Soundness_hidSplit_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piCongrLeft___at___00TensorEngine_Soundness_hidSplit_spec__1___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piCongrLeft___at___00TensorEngine_Soundness_hidSplit_spec__1(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Soundness_hidSplit_spec__2___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Soundness_hidSplit_spec__2___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Soundness_hidSplit_spec__2;
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_prodCongr___at___00TensorEngine_Soundness_hidSplit_spec__3(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_MeasurableEquiv_prodComm___at___00TensorEngine_Soundness_hidSplit_spec__4___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_MeasurableEquiv_prodComm___at___00TensorEngine_Soundness_hidSplit_spec__4___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_prodComm___at___00TensorEngine_Soundness_hidSplit_spec__4;
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_trans___at___00TensorEngine_Soundness_hidSplit_spec__5(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_trans___at___00TensorEngine_Soundness_hidSplit_spec__6(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_hidSplit(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_hidSplit___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_symm___at___00TensorEngine_Soundness_hidAsm_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_hidAsm(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_hidAsm___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_symm___at___00TensorEngine_Soundness_outAsm_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_outAsm(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_outAsm___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_Setup_bpR_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_){
_start:
{
lean_object* v_zero_4_; uint8_t v_isZero_5_; 
v_zero_4_ = lean_unsigned_to_nat(0u);
v_isZero_5_ = lean_nat_dec_eq(v_x_1_, v_zero_4_);
if (v_isZero_5_ == 1)
{
lean_object* v___x_6_; lean_object* v___x_7_; 
lean_dec(v_h__2_3_);
v___x_6_ = lean_box(0);
v___x_7_ = lean_apply_1(v_h__1_2_, v___x_6_);
return v___x_7_;
}
else
{
lean_object* v_one_8_; lean_object* v_n_9_; lean_object* v___x_10_; 
lean_dec(v_h__1_2_);
v_one_8_ = lean_unsigned_to_nat(1u);
v_n_9_ = lean_nat_sub(v_x_1_, v_one_8_);
v___x_10_ = lean_apply_1(v_h__2_3_, v_n_9_);
return v___x_10_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_Setup_bpR_match__1_splitter___redArg___boxed(lean_object* v_x_11_, lean_object* v_h__1_12_, lean_object* v_h__2_13_){
_start:
{
lean_object* v_res_14_; 
v_res_14_ = lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_Setup_bpR_match__1_splitter___redArg(v_x_11_, v_h__1_12_, v_h__2_13_);
lean_dec(v_x_11_);
return v_res_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_Setup_bpR_match__1_splitter(lean_object* v_motive_15_, lean_object* v_x_16_, lean_object* v_h__1_17_, lean_object* v_h__2_18_){
_start:
{
lean_object* v_zero_19_; uint8_t v_isZero_20_; 
v_zero_19_ = lean_unsigned_to_nat(0u);
v_isZero_20_ = lean_nat_dec_eq(v_x_16_, v_zero_19_);
if (v_isZero_20_ == 1)
{
lean_object* v___x_21_; lean_object* v___x_22_; 
lean_dec(v_h__2_18_);
v___x_21_ = lean_box(0);
v___x_22_ = lean_apply_1(v_h__1_17_, v___x_21_);
return v___x_22_;
}
else
{
lean_object* v_one_23_; lean_object* v_n_24_; lean_object* v___x_25_; 
lean_dec(v_h__1_17_);
v_one_23_ = lean_unsigned_to_nat(1u);
v_n_24_ = lean_nat_sub(v_x_16_, v_one_23_);
v___x_25_ = lean_apply_1(v_h__2_18_, v_n_24_);
return v___x_25_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_Setup_bpR_match__1_splitter___boxed(lean_object* v_motive_26_, lean_object* v_x_27_, lean_object* v_h__1_28_, lean_object* v_h__2_29_){
_start:
{
lean_object* v_res_30_; 
v_res_30_ = lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_Setup_bpR_match__1_splitter(v_motive_26_, v_x_27_, v_h__1_28_, v_h__2_29_);
lean_dec(v_x_27_);
return v_res_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_blkEquiv___redArg___lam__0(lean_object* v_e_31_){
_start:
{
lean_object* v_val_32_; lean_object* v_val_33_; lean_object* v_snd_34_; 
v_val_32_ = lean_ctor_get(v_e_31_, 0);
v_val_33_ = lean_ctor_get(v_val_32_, 0);
v_snd_34_ = lean_ctor_get(v_val_33_, 1);
lean_inc(v_snd_34_);
return v_snd_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_blkEquiv___redArg___lam__0___boxed(lean_object* v_e_35_){
_start:
{
lean_object* v_res_36_; 
v_res_36_ = lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_blkEquiv___redArg___lam__0(v_e_35_);
lean_dec_ref(v_e_35_);
return v_res_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_blkEquiv___redArg___lam__1(lean_object* v_m_37_, lean_object* v_ij_38_){
_start:
{
lean_object* v_fst_39_; lean_object* v_snd_40_; lean_object* v___x_42_; uint8_t v_isShared_43_; uint8_t v_isSharedCheck_50_; 
v_fst_39_ = lean_ctor_get(v_ij_38_, 0);
v_snd_40_ = lean_ctor_get(v_ij_38_, 1);
v_isSharedCheck_50_ = !lean_is_exclusive(v_ij_38_);
if (v_isSharedCheck_50_ == 0)
{
v___x_42_ = v_ij_38_;
v_isShared_43_ = v_isSharedCheck_50_;
goto v_resetjp_41_;
}
else
{
lean_inc(v_snd_40_);
lean_inc(v_fst_39_);
lean_dec(v_ij_38_);
v___x_42_ = lean_box(0);
v_isShared_43_ = v_isSharedCheck_50_;
goto v_resetjp_41_;
}
v_resetjp_41_:
{
lean_object* v___x_45_; 
if (v_isShared_43_ == 0)
{
v___x_45_ = v___x_42_;
goto v_reusejp_44_;
}
else
{
lean_object* v_reuseFailAlloc_49_; 
v_reuseFailAlloc_49_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_49_, 0, v_fst_39_);
lean_ctor_set(v_reuseFailAlloc_49_, 1, v_snd_40_);
v___x_45_ = v_reuseFailAlloc_49_;
goto v_reusejp_44_;
}
v_reusejp_44_:
{
lean_object* v___x_46_; lean_object* v___x_47_; lean_object* v___x_48_; 
v___x_46_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_46_, 0, v_m_37_);
lean_ctor_set(v___x_46_, 1, v___x_45_);
v___x_47_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_47_, 0, v___x_46_);
v___x_48_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_48_, 0, v___x_47_);
return v___x_48_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_blkEquiv___redArg(lean_object* v_m_52_){
_start:
{
lean_object* v___f_53_; lean_object* v___f_54_; lean_object* v___x_55_; 
v___f_53_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_blkEquiv___redArg___closed__0));
v___f_54_ = lean_alloc_closure((void*)(lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_blkEquiv___redArg___lam__1), 2, 1);
lean_closure_set(v___f_54_, 0, v_m_52_);
v___x_55_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_55_, 0, v___f_53_);
lean_ctor_set(v___x_55_, 1, v___f_54_);
return v___x_55_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_blkEquiv(lean_object* v_k_56_, lean_object* v_d_57_, lean_object* v_n_58_, lean_object* v_m_59_){
_start:
{
lean_object* v___x_60_; 
v___x_60_ = lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_blkEquiv___redArg(v_m_59_);
return v___x_60_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_blkEquiv___boxed(lean_object* v_k_61_, lean_object* v_d_62_, lean_object* v_n_63_, lean_object* v_m_64_){
_start:
{
lean_object* v_res_65_; 
v_res_65_ = lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_blkEquiv(v_k_61_, v_d_62_, v_n_63_, v_m_64_);
lean_dec(v_n_63_);
lean_dec(v_d_62_);
lean_dec(v_k_61_);
return v_res_65_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Soundness_hidSplit_spec__0___redArg___lam__0(lean_object* v_k_66_, lean_object* v_m_67_, lean_object* v_a_68_){
_start:
{
lean_object* v___x_69_; lean_object* v___x_70_; uint8_t v___x_71_; 
v___x_69_ = lp_TensorEngine_TensorEngine_Soundness_layer___redArg(v_k_66_, v_a_68_);
v___x_70_ = lp_TensorEngine_TensorEngine_Soundness_hidL___redArg(v_m_67_);
v___x_71_ = lean_nat_dec_eq(v___x_69_, v___x_70_);
lean_dec(v___x_70_);
lean_dec(v___x_69_);
return v___x_71_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Soundness_hidSplit_spec__0___redArg___lam__0___boxed(lean_object* v_k_72_, lean_object* v_m_73_, lean_object* v_a_74_){
_start:
{
uint8_t v_res_75_; lean_object* v_r_76_; 
v_res_75_ = lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Soundness_hidSplit_spec__0___redArg___lam__0(v_k_72_, v_m_73_, v_a_74_);
lean_dec_ref(v_a_74_);
lean_dec(v_m_73_);
lean_dec(v_k_72_);
v_r_76_ = lean_box(v_res_75_);
return v_r_76_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Soundness_hidSplit_spec__0___redArg(lean_object* v_k_77_, lean_object* v_m_78_){
_start:
{
lean_object* v___f_79_; lean_object* v___x_80_; 
v___f_79_ = lean_alloc_closure((void*)(lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Soundness_hidSplit_spec__0___redArg___lam__0___boxed), 3, 2);
lean_closure_set(v___f_79_, 0, v_k_77_);
lean_closure_set(v___f_79_, 1, v_m_78_);
v___x_80_ = lp_mathlib_Equiv_piEquivPiSubtypeProd___redArg(v___f_79_);
return v___x_80_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Soundness_hidSplit_spec__0(lean_object* v_k_81_, lean_object* v_d_82_, lean_object* v_n_83_, lean_object* v_m_84_, lean_object* v_p_85_){
_start:
{
lean_object* v___x_86_; 
v___x_86_ = lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Soundness_hidSplit_spec__0___redArg(v_k_81_, v_m_84_);
return v___x_86_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Soundness_hidSplit_spec__0___boxed(lean_object* v_k_87_, lean_object* v_d_88_, lean_object* v_n_89_, lean_object* v_m_90_, lean_object* v_p_91_){
_start:
{
lean_object* v_res_92_; 
v_res_92_ = lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Soundness_hidSplit_spec__0(v_k_87_, v_d_88_, v_n_89_, v_m_90_, v_p_91_);
lean_dec(v_n_89_);
lean_dec(v_d_88_);
return v_res_92_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piCongrLeft___at___00TensorEngine_Soundness_hidSplit_spec__1___redArg(lean_object* v_f_93_){
_start:
{
lean_object* v___x_94_; 
v___x_94_ = lp_mathlib_Equiv_piCongrLeft___redArg(v_f_93_);
return v___x_94_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piCongrLeft___at___00TensorEngine_Soundness_hidSplit_spec__1(lean_object* v_00_u03b4_95_, lean_object* v_f_96_){
_start:
{
lean_object* v___x_97_; 
v___x_97_ = lp_mathlib_Equiv_piCongrLeft___redArg(v_f_96_);
return v___x_97_;
}
}
static lean_object* _init_lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Soundness_hidSplit_spec__2___closed__0(void){
_start:
{
lean_object* v___x_98_; 
v___x_98_ = lp_mathlib_Equiv_refl(lean_box(0));
return v___x_98_;
}
}
static lean_object* _init_lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Soundness_hidSplit_spec__2(void){
_start:
{
lean_object* v___x_99_; 
v___x_99_ = lean_obj_once(&lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Soundness_hidSplit_spec__2___closed__0, &lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Soundness_hidSplit_spec__2___closed__0_once, _init_lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Soundness_hidSplit_spec__2___closed__0);
return v___x_99_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_prodCongr___at___00TensorEngine_Soundness_hidSplit_spec__3(lean_object* v_ab_100_, lean_object* v_cd_101_){
_start:
{
lean_object* v___x_102_; 
v___x_102_ = lp_mathlib_Equiv_prodCongr___redArg(v_ab_100_, v_cd_101_);
return v___x_102_;
}
}
static lean_object* _init_lp_TensorEngine_MeasurableEquiv_prodComm___at___00TensorEngine_Soundness_hidSplit_spec__4___closed__0(void){
_start:
{
lean_object* v___x_103_; 
v___x_103_ = lp_mathlib_Equiv_prodComm(lean_box(0), lean_box(0));
return v___x_103_;
}
}
static lean_object* _init_lp_TensorEngine_MeasurableEquiv_prodComm___at___00TensorEngine_Soundness_hidSplit_spec__4(void){
_start:
{
lean_object* v___x_104_; 
v___x_104_ = lean_obj_once(&lp_TensorEngine_MeasurableEquiv_prodComm___at___00TensorEngine_Soundness_hidSplit_spec__4___closed__0, &lp_TensorEngine_MeasurableEquiv_prodComm___at___00TensorEngine_Soundness_hidSplit_spec__4___closed__0_once, _init_lp_TensorEngine_MeasurableEquiv_prodComm___at___00TensorEngine_Soundness_hidSplit_spec__4___closed__0);
return v___x_104_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_trans___at___00TensorEngine_Soundness_hidSplit_spec__5(lean_object* v_ab_105_, lean_object* v_bc_106_){
_start:
{
lean_object* v___x_107_; 
v___x_107_ = lp_mathlib_Equiv_trans___redArg(v_ab_105_, v_bc_106_);
return v___x_107_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_trans___at___00TensorEngine_Soundness_hidSplit_spec__6(lean_object* v_ab_108_, lean_object* v_bc_109_){
_start:
{
lean_object* v___x_110_; 
v___x_110_ = lp_mathlib_Equiv_trans___redArg(v_ab_108_, v_bc_109_);
return v___x_110_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_hidSplit(lean_object* v_k_111_, lean_object* v_d_112_, lean_object* v_n_113_, lean_object* v_m_114_){
_start:
{
lean_object* v___x_115_; lean_object* v___x_116_; lean_object* v___x_117_; lean_object* v___x_118_; lean_object* v___x_119_; lean_object* v___x_120_; lean_object* v___x_121_; lean_object* v___x_122_; 
lean_inc(v_m_114_);
v___x_115_ = lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Soundness_hidSplit_spec__0___redArg(v_k_111_, v_m_114_);
v___x_116_ = lp_TensorEngine___private_TensorEngine_Soundness_Split_0__TensorEngine_Soundness_blkEquiv___redArg(v_m_114_);
v___x_117_ = lp_mathlib_Equiv_piCongrLeft___redArg(v___x_116_);
v___x_118_ = lean_obj_once(&lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Soundness_hidSplit_spec__2___closed__0, &lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Soundness_hidSplit_spec__2___closed__0_once, _init_lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Soundness_hidSplit_spec__2___closed__0);
v___x_119_ = lp_mathlib_Equiv_prodCongr___redArg(v___x_117_, v___x_118_);
v___x_120_ = lean_obj_once(&lp_TensorEngine_MeasurableEquiv_prodComm___at___00TensorEngine_Soundness_hidSplit_spec__4___closed__0, &lp_TensorEngine_MeasurableEquiv_prodComm___at___00TensorEngine_Soundness_hidSplit_spec__4___closed__0_once, _init_lp_TensorEngine_MeasurableEquiv_prodComm___at___00TensorEngine_Soundness_hidSplit_spec__4___closed__0);
v___x_121_ = lp_mathlib_Equiv_trans___redArg(v___x_119_, v___x_120_);
v___x_122_ = lp_mathlib_Equiv_trans___redArg(v___x_115_, v___x_121_);
return v___x_122_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_hidSplit___boxed(lean_object* v_k_123_, lean_object* v_d_124_, lean_object* v_n_125_, lean_object* v_m_126_){
_start:
{
lean_object* v_res_127_; 
v_res_127_ = lp_TensorEngine_TensorEngine_Soundness_hidSplit(v_k_123_, v_d_124_, v_n_125_, v_m_126_);
lean_dec(v_n_125_);
lean_dec(v_d_124_);
return v_res_127_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_symm___at___00TensorEngine_Soundness_hidAsm_spec__0(lean_object* v_ab_128_){
_start:
{
lean_object* v___x_129_; 
v___x_129_ = lp_mathlib_Equiv_symm___redArg(v_ab_128_);
return v___x_129_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_hidAsm(lean_object* v_k_130_, lean_object* v_d_131_, lean_object* v_n_132_, lean_object* v_m_133_, lean_object* v_r_134_, lean_object* v_b_135_, lean_object* v_a_136_){
_start:
{
lean_object* v___x_137_; lean_object* v___x_138_; lean_object* v_toFun_139_; lean_object* v___x_141_; uint8_t v_isShared_142_; uint8_t v_isSharedCheck_147_; 
v___x_137_ = lp_TensorEngine_TensorEngine_Soundness_hidSplit(v_k_130_, v_d_131_, v_n_132_, v_m_133_);
v___x_138_ = lp_mathlib_Equiv_symm___redArg(v___x_137_);
v_toFun_139_ = lean_ctor_get(v___x_138_, 0);
v_isSharedCheck_147_ = !lean_is_exclusive(v___x_138_);
if (v_isSharedCheck_147_ == 0)
{
lean_object* v_unused_148_; 
v_unused_148_ = lean_ctor_get(v___x_138_, 1);
lean_dec(v_unused_148_);
v___x_141_ = v___x_138_;
v_isShared_142_ = v_isSharedCheck_147_;
goto v_resetjp_140_;
}
else
{
lean_inc(v_toFun_139_);
lean_dec(v___x_138_);
v___x_141_ = lean_box(0);
v_isShared_142_ = v_isSharedCheck_147_;
goto v_resetjp_140_;
}
v_resetjp_140_:
{
lean_object* v___x_144_; 
if (v_isShared_142_ == 0)
{
lean_ctor_set(v___x_141_, 1, v_b_135_);
lean_ctor_set(v___x_141_, 0, v_r_134_);
v___x_144_ = v___x_141_;
goto v_reusejp_143_;
}
else
{
lean_object* v_reuseFailAlloc_146_; 
v_reuseFailAlloc_146_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_146_, 0, v_r_134_);
lean_ctor_set(v_reuseFailAlloc_146_, 1, v_b_135_);
v___x_144_ = v_reuseFailAlloc_146_;
goto v_reusejp_143_;
}
v_reusejp_143_:
{
lean_object* v___x_145_; 
v___x_145_ = lean_apply_2(v_toFun_139_, v___x_144_, v_a_136_);
return v___x_145_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_hidAsm___boxed(lean_object* v_k_149_, lean_object* v_d_150_, lean_object* v_n_151_, lean_object* v_m_152_, lean_object* v_r_153_, lean_object* v_b_154_, lean_object* v_a_155_){
_start:
{
lean_object* v_res_156_; 
v_res_156_ = lp_TensorEngine_TensorEngine_Soundness_hidAsm(v_k_149_, v_d_150_, v_n_151_, v_m_152_, v_r_153_, v_b_154_, v_a_155_);
lean_dec(v_n_151_);
lean_dec(v_d_150_);
return v_res_156_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_symm___at___00TensorEngine_Soundness_outAsm_spec__0(lean_object* v_ab_157_){
_start:
{
lean_object* v___x_158_; 
v___x_158_ = lp_mathlib_Equiv_symm___redArg(v_ab_157_);
return v___x_158_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_outAsm(lean_object* v_k_159_, lean_object* v_d_160_, lean_object* v_n_161_, lean_object* v_r_162_, lean_object* v_o_163_, lean_object* v_a_164_){
_start:
{
lean_object* v___x_165_; lean_object* v___x_166_; lean_object* v_toFun_167_; lean_object* v___x_169_; uint8_t v_isShared_170_; uint8_t v_isSharedCheck_175_; 
v___x_165_ = lp_TensorEngine_TensorEngine_Soundness_splitOut(v_k_159_, v_d_160_, v_n_161_);
v___x_166_ = lp_mathlib_Equiv_symm___redArg(v___x_165_);
v_toFun_167_ = lean_ctor_get(v___x_166_, 0);
v_isSharedCheck_175_ = !lean_is_exclusive(v___x_166_);
if (v_isSharedCheck_175_ == 0)
{
lean_object* v_unused_176_; 
v_unused_176_ = lean_ctor_get(v___x_166_, 1);
lean_dec(v_unused_176_);
v___x_169_ = v___x_166_;
v_isShared_170_ = v_isSharedCheck_175_;
goto v_resetjp_168_;
}
else
{
lean_inc(v_toFun_167_);
lean_dec(v___x_166_);
v___x_169_ = lean_box(0);
v_isShared_170_ = v_isSharedCheck_175_;
goto v_resetjp_168_;
}
v_resetjp_168_:
{
lean_object* v___x_172_; 
if (v_isShared_170_ == 0)
{
lean_ctor_set(v___x_169_, 1, v_o_163_);
lean_ctor_set(v___x_169_, 0, v_r_162_);
v___x_172_ = v___x_169_;
goto v_reusejp_171_;
}
else
{
lean_object* v_reuseFailAlloc_174_; 
v_reuseFailAlloc_174_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_174_, 0, v_r_162_);
lean_ctor_set(v_reuseFailAlloc_174_, 1, v_o_163_);
v___x_172_ = v_reuseFailAlloc_174_;
goto v_reusejp_171_;
}
v_reusejp_171_:
{
lean_object* v___x_173_; 
v___x_173_ = lean_apply_2(v_toFun_167_, v___x_172_, v_a_164_);
return v___x_173_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_outAsm___boxed(lean_object* v_k_177_, lean_object* v_d_178_, lean_object* v_n_179_, lean_object* v_r_180_, lean_object* v_o_181_, lean_object* v_a_182_){
_start:
{
lean_object* v_res_183_; 
v_res_183_ = lp_TensorEngine_TensorEngine_Soundness_outAsm(v_k_177_, v_d_178_, v_n_179_, v_r_180_, v_o_181_, v_a_182_);
lean_dec(v_n_179_);
lean_dec(v_d_178_);
lean_dec(v_k_177_);
return v_res_183_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_Blocks(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Soundness_Split(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Soundness_Blocks(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Soundness_hidSplit_spec__2 = _init_lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Soundness_hidSplit_spec__2();
lean_mark_persistent(lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Soundness_hidSplit_spec__2);
lp_TensorEngine_MeasurableEquiv_prodComm___at___00TensorEngine_Soundness_hidSplit_spec__4 = _init_lp_TensorEngine_MeasurableEquiv_prodComm___at___00TensorEngine_Soundness_hidSplit_spec__4();
lean_mark_persistent(lp_TensorEngine_MeasurableEquiv_prodComm___at___00TensorEngine_Soundness_hidSplit_spec__4);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
