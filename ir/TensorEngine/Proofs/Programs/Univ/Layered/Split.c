// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Univ.Layered.Split
// Imports: public import Init public meta import Init public import Mathlib.Probability.ProductMeasure public import TensorEngine.Proofs.Programs.Univ.Defs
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
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lp_mathlib_Equiv_piCongrLeft___redArg(lean_object*);
lean_object* lp_mathlib_Equiv_piEquivPiSubtypeProd___redArg(lean_object*);
lean_object* lp_mathlib_Equiv_symm___redArg(lean_object*);
lean_object* lp_mathlib_Equiv_curry(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Equiv_trans___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Equiv_refl(lean_object*);
lean_object* lp_mathlib_Equiv_prodCongr___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_join___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_join___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_join(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_join___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_blockIdx___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_blockIdx___redArg___lam__1(lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_Univ_blockIdx___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_Univ_blockIdx___redArg___lam__1, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_blockIdx___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_Univ_blockIdx___redArg___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_blockIdx___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_blockIdx(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_blockIdx___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Programs_Univ_splitEquiv_spec__0___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Programs_Univ_splitEquiv_spec__0___redArg___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Programs_Univ_splitEquiv_spec__0___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Programs_Univ_splitEquiv_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Programs_Univ_splitEquiv_spec__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piCongrLeft___at___00TensorEngine_Programs_Univ_splitEquiv_spec__1___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piCongrLeft___at___00TensorEngine_Programs_Univ_splitEquiv_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_symm___at___00TensorEngine_Programs_Univ_splitEquiv_spec__2(lean_object*);
static lean_once_cell_t lp_TensorEngine_MeasurableEquiv_curry___at___00TensorEngine_Programs_Univ_splitEquiv_spec__3___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_MeasurableEquiv_curry___at___00TensorEngine_Programs_Univ_splitEquiv_spec__3___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_curry___at___00TensorEngine_Programs_Univ_splitEquiv_spec__3(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_trans___at___00TensorEngine_Programs_Univ_splitEquiv_spec__4(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Univ_splitEquiv_spec__5___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Univ_splitEquiv_spec__5___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Univ_splitEquiv_spec__5;
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_prodCongr___at___00TensorEngine_Programs_Univ_splitEquiv_spec__6(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_trans___at___00TensorEngine_Programs_Univ_splitEquiv_spec__7(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_splitEquiv___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_splitEquiv___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_splitEquiv(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_splitEquiv___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_join___redArg(lean_object* v_m_1_, lean_object* v_a_2_, lean_object* v_b_3_, lean_object* v_e_4_){
_start:
{
lean_object* v_fst_5_; lean_object* v_snd_6_; uint8_t v___x_7_; 
v_fst_5_ = lean_ctor_get(v_e_4_, 0);
v_snd_6_ = lean_ctor_get(v_e_4_, 1);
v___x_7_ = lean_nat_dec_eq(v_fst_5_, v_m_1_);
if (v___x_7_ == 0)
{
lean_object* v___x_8_; 
lean_dec(v_a_2_);
v___x_8_ = lean_apply_1(v_b_3_, v_e_4_);
return v___x_8_;
}
else
{
lean_object* v_fst_9_; lean_object* v_snd_10_; lean_object* v___x_11_; 
lean_inc(v_snd_6_);
lean_dec_ref(v_e_4_);
lean_dec(v_b_3_);
v_fst_9_ = lean_ctor_get(v_snd_6_, 0);
lean_inc(v_fst_9_);
v_snd_10_ = lean_ctor_get(v_snd_6_, 1);
lean_inc(v_snd_10_);
lean_dec(v_snd_6_);
v___x_11_ = lean_apply_2(v_a_2_, v_fst_9_, v_snd_10_);
return v___x_11_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_join___redArg___boxed(lean_object* v_m_12_, lean_object* v_a_13_, lean_object* v_b_14_, lean_object* v_e_15_){
_start:
{
lean_object* v_res_16_; 
v_res_16_ = lp_TensorEngine_TensorEngine_Programs_Univ_join___redArg(v_m_12_, v_a_13_, v_b_14_, v_e_15_);
lean_dec(v_m_12_);
return v_res_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_join(lean_object* v_M_17_, lean_object* v_n_18_, lean_object* v_m_19_, lean_object* v_a_20_, lean_object* v_b_21_, lean_object* v_e_22_){
_start:
{
lean_object* v___x_23_; 
v___x_23_ = lp_TensorEngine_TensorEngine_Programs_Univ_join___redArg(v_m_19_, v_a_20_, v_b_21_, v_e_22_);
return v___x_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_join___boxed(lean_object* v_M_24_, lean_object* v_n_25_, lean_object* v_m_26_, lean_object* v_a_27_, lean_object* v_b_28_, lean_object* v_e_29_){
_start:
{
lean_object* v_res_30_; 
v_res_30_ = lp_TensorEngine_TensorEngine_Programs_Univ_join(v_M_24_, v_n_25_, v_m_26_, v_a_27_, v_b_28_, v_e_29_);
lean_dec(v_m_26_);
lean_dec(v_n_25_);
lean_dec(v_M_24_);
return v_res_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_blockIdx___redArg___lam__0(lean_object* v_m_31_, lean_object* v_p_32_){
_start:
{
lean_object* v_fst_33_; lean_object* v_snd_34_; lean_object* v___x_36_; uint8_t v_isShared_37_; uint8_t v_isSharedCheck_42_; 
v_fst_33_ = lean_ctor_get(v_p_32_, 0);
v_snd_34_ = lean_ctor_get(v_p_32_, 1);
v_isSharedCheck_42_ = !lean_is_exclusive(v_p_32_);
if (v_isSharedCheck_42_ == 0)
{
v___x_36_ = v_p_32_;
v_isShared_37_ = v_isSharedCheck_42_;
goto v_resetjp_35_;
}
else
{
lean_inc(v_snd_34_);
lean_inc(v_fst_33_);
lean_dec(v_p_32_);
v___x_36_ = lean_box(0);
v_isShared_37_ = v_isSharedCheck_42_;
goto v_resetjp_35_;
}
v_resetjp_35_:
{
lean_object* v___x_39_; 
if (v_isShared_37_ == 0)
{
v___x_39_ = v___x_36_;
goto v_reusejp_38_;
}
else
{
lean_object* v_reuseFailAlloc_41_; 
v_reuseFailAlloc_41_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_41_, 0, v_fst_33_);
lean_ctor_set(v_reuseFailAlloc_41_, 1, v_snd_34_);
v___x_39_ = v_reuseFailAlloc_41_;
goto v_reusejp_38_;
}
v_reusejp_38_:
{
lean_object* v___x_40_; 
v___x_40_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_40_, 0, v_m_31_);
lean_ctor_set(v___x_40_, 1, v___x_39_);
return v___x_40_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_blockIdx___redArg___lam__1(lean_object* v_e_43_){
_start:
{
lean_object* v_snd_44_; lean_object* v_fst_45_; lean_object* v_snd_46_; lean_object* v___x_48_; uint8_t v_isShared_49_; uint8_t v_isSharedCheck_53_; 
v_snd_44_ = lean_ctor_get(v_e_43_, 1);
lean_inc(v_snd_44_);
lean_dec_ref(v_e_43_);
v_fst_45_ = lean_ctor_get(v_snd_44_, 0);
v_snd_46_ = lean_ctor_get(v_snd_44_, 1);
v_isSharedCheck_53_ = !lean_is_exclusive(v_snd_44_);
if (v_isSharedCheck_53_ == 0)
{
v___x_48_ = v_snd_44_;
v_isShared_49_ = v_isSharedCheck_53_;
goto v_resetjp_47_;
}
else
{
lean_inc(v_snd_46_);
lean_inc(v_fst_45_);
lean_dec(v_snd_44_);
v___x_48_ = lean_box(0);
v_isShared_49_ = v_isSharedCheck_53_;
goto v_resetjp_47_;
}
v_resetjp_47_:
{
lean_object* v___x_51_; 
if (v_isShared_49_ == 0)
{
v___x_51_ = v___x_48_;
goto v_reusejp_50_;
}
else
{
lean_object* v_reuseFailAlloc_52_; 
v_reuseFailAlloc_52_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_52_, 0, v_fst_45_);
lean_ctor_set(v_reuseFailAlloc_52_, 1, v_snd_46_);
v___x_51_ = v_reuseFailAlloc_52_;
goto v_reusejp_50_;
}
v_reusejp_50_:
{
return v___x_51_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_blockIdx___redArg(lean_object* v_m_55_){
_start:
{
lean_object* v___f_56_; lean_object* v___f_57_; lean_object* v___x_58_; 
v___f_56_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Univ_blockIdx___redArg___lam__0), 2, 1);
lean_closure_set(v___f_56_, 0, v_m_55_);
v___f_57_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_Univ_blockIdx___redArg___closed__0));
v___x_58_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_58_, 0, v___f_56_);
lean_ctor_set(v___x_58_, 1, v___f_57_);
return v___x_58_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_blockIdx(lean_object* v_M_59_, lean_object* v_n_60_, lean_object* v_m_61_){
_start:
{
lean_object* v___x_62_; 
v___x_62_ = lp_TensorEngine_TensorEngine_Programs_Univ_blockIdx___redArg(v_m_61_);
return v___x_62_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_blockIdx___boxed(lean_object* v_M_63_, lean_object* v_n_64_, lean_object* v_m_65_){
_start:
{
lean_object* v_res_66_; 
v_res_66_ = lp_TensorEngine_TensorEngine_Programs_Univ_blockIdx(v_M_63_, v_n_64_, v_m_65_);
lean_dec(v_n_64_);
lean_dec(v_M_63_);
return v_res_66_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Programs_Univ_splitEquiv_spec__0___redArg___lam__0(lean_object* v_m_67_, lean_object* v_a_68_){
_start:
{
lean_object* v_fst_69_; uint8_t v___x_70_; 
v_fst_69_ = lean_ctor_get(v_a_68_, 0);
v___x_70_ = lean_nat_dec_eq(v_fst_69_, v_m_67_);
return v___x_70_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Programs_Univ_splitEquiv_spec__0___redArg___lam__0___boxed(lean_object* v_m_71_, lean_object* v_a_72_){
_start:
{
uint8_t v_res_73_; lean_object* v_r_74_; 
v_res_73_ = lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Programs_Univ_splitEquiv_spec__0___redArg___lam__0(v_m_71_, v_a_72_);
lean_dec_ref(v_a_72_);
lean_dec(v_m_71_);
v_r_74_ = lean_box(v_res_73_);
return v_r_74_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Programs_Univ_splitEquiv_spec__0___redArg(lean_object* v_m_75_){
_start:
{
lean_object* v___f_76_; lean_object* v___x_77_; 
v___f_76_ = lean_alloc_closure((void*)(lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Programs_Univ_splitEquiv_spec__0___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_76_, 0, v_m_75_);
v___x_77_ = lp_mathlib_Equiv_piEquivPiSubtypeProd___redArg(v___f_76_);
return v___x_77_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Programs_Univ_splitEquiv_spec__0(lean_object* v_M_78_, lean_object* v_m_79_, lean_object* v_p_80_){
_start:
{
lean_object* v___x_81_; 
v___x_81_ = lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Programs_Univ_splitEquiv_spec__0___redArg(v_m_79_);
return v___x_81_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Programs_Univ_splitEquiv_spec__0___boxed(lean_object* v_M_82_, lean_object* v_m_83_, lean_object* v_p_84_){
_start:
{
lean_object* v_res_85_; 
v_res_85_ = lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Programs_Univ_splitEquiv_spec__0(v_M_82_, v_m_83_, v_p_84_);
lean_dec(v_M_82_);
return v_res_85_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piCongrLeft___at___00TensorEngine_Programs_Univ_splitEquiv_spec__1___redArg(lean_object* v_f_86_){
_start:
{
lean_object* v___x_87_; 
v___x_87_ = lp_mathlib_Equiv_piCongrLeft___redArg(v_f_86_);
return v___x_87_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piCongrLeft___at___00TensorEngine_Programs_Univ_splitEquiv_spec__1(lean_object* v_00_u03b4_88_, lean_object* v_f_89_){
_start:
{
lean_object* v___x_90_; 
v___x_90_ = lp_mathlib_Equiv_piCongrLeft___redArg(v_f_89_);
return v___x_90_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_symm___at___00TensorEngine_Programs_Univ_splitEquiv_spec__2(lean_object* v_ab_91_){
_start:
{
lean_object* v___x_92_; 
v___x_92_ = lp_mathlib_Equiv_symm___redArg(v_ab_91_);
return v___x_92_;
}
}
static lean_object* _init_lp_TensorEngine_MeasurableEquiv_curry___at___00TensorEngine_Programs_Univ_splitEquiv_spec__3___closed__0(void){
_start:
{
lean_object* v___x_93_; 
v___x_93_ = lp_mathlib_Equiv_curry(lean_box(0), lean_box(0), lean_box(0));
return v___x_93_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_curry___at___00TensorEngine_Programs_Univ_splitEquiv_spec__3(lean_object* v_00_u03b9_94_, lean_object* v_00_u03ba_95_){
_start:
{
lean_object* v___x_96_; 
v___x_96_ = lean_obj_once(&lp_TensorEngine_MeasurableEquiv_curry___at___00TensorEngine_Programs_Univ_splitEquiv_spec__3___closed__0, &lp_TensorEngine_MeasurableEquiv_curry___at___00TensorEngine_Programs_Univ_splitEquiv_spec__3___closed__0_once, _init_lp_TensorEngine_MeasurableEquiv_curry___at___00TensorEngine_Programs_Univ_splitEquiv_spec__3___closed__0);
return v___x_96_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_trans___at___00TensorEngine_Programs_Univ_splitEquiv_spec__4(lean_object* v_ab_97_, lean_object* v_bc_98_){
_start:
{
lean_object* v___x_99_; 
v___x_99_ = lp_mathlib_Equiv_trans___redArg(v_ab_97_, v_bc_98_);
return v___x_99_;
}
}
static lean_object* _init_lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Univ_splitEquiv_spec__5___closed__0(void){
_start:
{
lean_object* v___x_100_; 
v___x_100_ = lp_mathlib_Equiv_refl(lean_box(0));
return v___x_100_;
}
}
static lean_object* _init_lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Univ_splitEquiv_spec__5(void){
_start:
{
lean_object* v___x_101_; 
v___x_101_ = lean_obj_once(&lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Univ_splitEquiv_spec__5___closed__0, &lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Univ_splitEquiv_spec__5___closed__0_once, _init_lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Univ_splitEquiv_spec__5___closed__0);
return v___x_101_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_prodCongr___at___00TensorEngine_Programs_Univ_splitEquiv_spec__6(lean_object* v_ab_102_, lean_object* v_cd_103_){
_start:
{
lean_object* v___x_104_; 
v___x_104_ = lp_mathlib_Equiv_prodCongr___redArg(v_ab_102_, v_cd_103_);
return v___x_104_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_trans___at___00TensorEngine_Programs_Univ_splitEquiv_spec__7(lean_object* v_ab_105_, lean_object* v_bc_106_){
_start:
{
lean_object* v___x_107_; 
v___x_107_ = lp_mathlib_Equiv_trans___redArg(v_ab_105_, v_bc_106_);
return v___x_107_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_splitEquiv___redArg(lean_object* v_M_108_, lean_object* v_m_109_){
_start:
{
lean_object* v___x_110_; lean_object* v___x_111_; lean_object* v___x_112_; lean_object* v___x_113_; lean_object* v___x_114_; lean_object* v___x_115_; lean_object* v___x_116_; lean_object* v___x_117_; lean_object* v___x_118_; 
lean_inc(v_m_109_);
v___x_110_ = lp_TensorEngine_MeasurableEquiv_piEquivPiSubtypeProd___at___00TensorEngine_Programs_Univ_splitEquiv_spec__0___redArg(v_m_109_);
v___x_111_ = lp_TensorEngine_TensorEngine_Programs_Univ_blockIdx___redArg(v_m_109_);
v___x_112_ = lp_mathlib_Equiv_piCongrLeft___redArg(v___x_111_);
v___x_113_ = lp_mathlib_Equiv_symm___redArg(v___x_112_);
v___x_114_ = lean_obj_once(&lp_TensorEngine_MeasurableEquiv_curry___at___00TensorEngine_Programs_Univ_splitEquiv_spec__3___closed__0, &lp_TensorEngine_MeasurableEquiv_curry___at___00TensorEngine_Programs_Univ_splitEquiv_spec__3___closed__0_once, _init_lp_TensorEngine_MeasurableEquiv_curry___at___00TensorEngine_Programs_Univ_splitEquiv_spec__3___closed__0);
v___x_115_ = lp_mathlib_Equiv_trans___redArg(v___x_113_, v___x_114_);
v___x_116_ = lean_obj_once(&lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Univ_splitEquiv_spec__5___closed__0, &lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Univ_splitEquiv_spec__5___closed__0_once, _init_lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Univ_splitEquiv_spec__5___closed__0);
v___x_117_ = lp_mathlib_Equiv_prodCongr___redArg(v___x_115_, v___x_116_);
v___x_118_ = lp_mathlib_Equiv_trans___redArg(v___x_110_, v___x_117_);
return v___x_118_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_splitEquiv___redArg___boxed(lean_object* v_M_119_, lean_object* v_m_120_){
_start:
{
lean_object* v_res_121_; 
v_res_121_ = lp_TensorEngine_TensorEngine_Programs_Univ_splitEquiv___redArg(v_M_119_, v_m_120_);
lean_dec(v_M_119_);
return v_res_121_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_splitEquiv(lean_object* v_M_122_, lean_object* v_n_123_, lean_object* v_m_124_){
_start:
{
lean_object* v___x_125_; 
v___x_125_ = lp_TensorEngine_TensorEngine_Programs_Univ_splitEquiv___redArg(v_M_122_, v_m_124_);
return v___x_125_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_splitEquiv___boxed(lean_object* v_M_126_, lean_object* v_n_127_, lean_object* v_m_128_){
_start:
{
lean_object* v_res_129_; 
v_res_129_ = lp_TensorEngine_TensorEngine_Programs_Univ_splitEquiv(v_M_126_, v_n_127_, v_m_128_);
lean_dec(v_n_127_);
lean_dec(v_M_126_);
return v_res_129_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_ProductMeasure(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Defs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Layered_Split(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_ProductMeasure(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Univ_splitEquiv_spec__5 = _init_lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Univ_splitEquiv_spec__5();
lean_mark_persistent(lp_TensorEngine_MeasurableEquiv_refl___at___00TensorEngine_Programs_Univ_splitEquiv_spec__5);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
