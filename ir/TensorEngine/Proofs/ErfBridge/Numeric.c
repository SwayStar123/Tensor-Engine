// Lean compiler output
// Module: TensorEngine.Proofs.ErfBridge.Numeric
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.ErfBridge.Chain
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
lean_object* lp_mathlib_Nat_cast___at___00ProbabilityTheory_defaultRatCDF_spec__0(lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* l_Rat_mul(lean_object*, lean_object*);
lean_object* l_Rat_div(lean_object*, lean_object*);
lean_object* l_Rat_add(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__3;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_qstate(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_qstate___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ErfBridge_Numeric_0__TensorEngine_ErfBridge_qstate_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ErfBridge_Numeric_0__TensorEngine_ErfBridge_qstate_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ErfBridge_Numeric_0__TensorEngine_ErfBridge_qstate_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ErfBridge_Numeric_0__TensorEngine_ErfBridge_qstate_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__0(void){
_start:
{
lean_object* v___x_1_; lean_object* v___x_2_; 
v___x_1_ = lean_unsigned_to_nat(1u);
v___x_2_ = lp_mathlib_Nat_cast___at___00ProbabilityTheory_defaultRatCDF_spec__0(v___x_1_);
return v___x_2_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__1(void){
_start:
{
lean_object* v___x_3_; lean_object* v___x_4_; 
v___x_3_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__0, &lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__0_once, _init_lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__0);
v___x_4_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_4_, 0, v___x_3_);
lean_ctor_set(v___x_4_, 1, v___x_3_);
return v___x_4_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__2(void){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; 
v___x_5_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__1, &lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__1_once, _init_lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__1);
v___x_6_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__0, &lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__0_once, _init_lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__0);
v___x_7_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_7_, 0, v___x_6_);
lean_ctor_set(v___x_7_, 1, v___x_5_);
return v___x_7_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__3(void){
_start:
{
lean_object* v___x_8_; lean_object* v___x_9_; 
v___x_8_ = lean_unsigned_to_nat(2u);
v___x_9_ = lp_mathlib_Nat_cast___at___00ProbabilityTheory_defaultRatCDF_spec__0(v___x_8_);
return v___x_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_qstate(lean_object* v_x_10_){
_start:
{
lean_object* v_zero_11_; uint8_t v_isZero_12_; 
v_zero_11_ = lean_unsigned_to_nat(0u);
v_isZero_12_ = lean_nat_dec_eq(v_x_10_, v_zero_11_);
if (v_isZero_12_ == 1)
{
lean_object* v___x_13_; 
v___x_13_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__2, &lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__2_once, _init_lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__2);
return v___x_13_;
}
else
{
lean_object* v_one_14_; lean_object* v_n_15_; lean_object* v___x_16_; lean_object* v_snd_17_; lean_object* v_fst_18_; lean_object* v___x_20_; uint8_t v_isShared_21_; uint8_t v_isSharedCheck_44_; 
v_one_14_ = lean_unsigned_to_nat(1u);
v_n_15_ = lean_nat_sub(v_x_10_, v_one_14_);
v___x_16_ = lp_TensorEngine_TensorEngine_ErfBridge_qstate(v_n_15_);
v_snd_17_ = lean_ctor_get(v___x_16_, 1);
v_fst_18_ = lean_ctor_get(v___x_16_, 0);
v_isSharedCheck_44_ = !lean_is_exclusive(v___x_16_);
if (v_isSharedCheck_44_ == 0)
{
v___x_20_ = v___x_16_;
v_isShared_21_ = v_isSharedCheck_44_;
goto v_resetjp_19_;
}
else
{
lean_inc(v_snd_17_);
lean_inc(v_fst_18_);
lean_dec(v___x_16_);
v___x_20_ = lean_box(0);
v_isShared_21_ = v_isSharedCheck_44_;
goto v_resetjp_19_;
}
v_resetjp_19_:
{
lean_object* v_fst_22_; lean_object* v_snd_23_; lean_object* v___x_25_; uint8_t v_isShared_26_; uint8_t v_isSharedCheck_43_; 
v_fst_22_ = lean_ctor_get(v_snd_17_, 0);
v_snd_23_ = lean_ctor_get(v_snd_17_, 1);
v_isSharedCheck_43_ = !lean_is_exclusive(v_snd_17_);
if (v_isSharedCheck_43_ == 0)
{
v___x_25_ = v_snd_17_;
v_isShared_26_ = v_isSharedCheck_43_;
goto v_resetjp_24_;
}
else
{
lean_inc(v_snd_23_);
lean_inc(v_fst_22_);
lean_dec(v_snd_17_);
v___x_25_ = lean_box(0);
v_isShared_26_ = v_isSharedCheck_43_;
goto v_resetjp_24_;
}
v_resetjp_24_:
{
lean_object* v___x_27_; lean_object* v___x_28_; lean_object* v___x_29_; lean_object* v___x_30_; lean_object* v___x_31_; lean_object* v___x_32_; lean_object* v___x_33_; lean_object* v___x_34_; lean_object* v___x_35_; lean_object* v___x_36_; lean_object* v___x_38_; 
v___x_27_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__0, &lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__0_once, _init_lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__0);
lean_inc(v_fst_22_);
v___x_28_ = l_Rat_mul(v___x_27_, v_fst_22_);
v___x_29_ = lean_unsigned_to_nat(300u);
v___x_30_ = lean_nat_sub(v___x_29_, v_n_15_);
lean_dec(v_n_15_);
v___x_31_ = lp_mathlib_Nat_cast___at___00ProbabilityTheory_defaultRatCDF_spec__0(v___x_30_);
v___x_32_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__3, &lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__3_once, _init_lp_TensorEngine_TensorEngine_ErfBridge_qstate___closed__3);
v___x_33_ = l_Rat_div(v___x_31_, v___x_32_);
lean_dec_ref(v___x_31_);
v___x_34_ = l_Rat_mul(v___x_33_, v_fst_18_);
v___x_35_ = l_Rat_add(v___x_28_, v___x_34_);
v___x_36_ = l_Rat_mul(v_snd_23_, v___x_33_);
lean_dec(v_snd_23_);
if (v_isShared_26_ == 0)
{
lean_ctor_set(v___x_25_, 1, v___x_36_);
lean_ctor_set(v___x_25_, 0, v___x_35_);
v___x_38_ = v___x_25_;
goto v_reusejp_37_;
}
else
{
lean_object* v_reuseFailAlloc_42_; 
v_reuseFailAlloc_42_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_42_, 0, v___x_35_);
lean_ctor_set(v_reuseFailAlloc_42_, 1, v___x_36_);
v___x_38_ = v_reuseFailAlloc_42_;
goto v_reusejp_37_;
}
v_reusejp_37_:
{
lean_object* v___x_40_; 
if (v_isShared_21_ == 0)
{
lean_ctor_set(v___x_20_, 1, v___x_38_);
lean_ctor_set(v___x_20_, 0, v_fst_22_);
v___x_40_ = v___x_20_;
goto v_reusejp_39_;
}
else
{
lean_object* v_reuseFailAlloc_41_; 
v_reuseFailAlloc_41_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_41_, 0, v_fst_22_);
lean_ctor_set(v_reuseFailAlloc_41_, 1, v___x_38_);
v___x_40_ = v_reuseFailAlloc_41_;
goto v_reusejp_39_;
}
v_reusejp_39_:
{
return v___x_40_;
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_qstate___boxed(lean_object* v_x_45_){
_start:
{
lean_object* v_res_46_; 
v_res_46_ = lp_TensorEngine_TensorEngine_ErfBridge_qstate(v_x_45_);
lean_dec(v_x_45_);
return v_res_46_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ErfBridge_Numeric_0__TensorEngine_ErfBridge_qstate_match__1_splitter___redArg(lean_object* v_x_47_, lean_object* v_h__1_48_, lean_object* v_h__2_49_){
_start:
{
lean_object* v_zero_50_; uint8_t v_isZero_51_; 
v_zero_50_ = lean_unsigned_to_nat(0u);
v_isZero_51_ = lean_nat_dec_eq(v_x_47_, v_zero_50_);
if (v_isZero_51_ == 1)
{
lean_object* v___x_52_; lean_object* v___x_53_; 
lean_dec(v_h__2_49_);
v___x_52_ = lean_box(0);
v___x_53_ = lean_apply_1(v_h__1_48_, v___x_52_);
return v___x_53_;
}
else
{
lean_object* v_one_54_; lean_object* v_n_55_; lean_object* v___x_56_; 
lean_dec(v_h__1_48_);
v_one_54_ = lean_unsigned_to_nat(1u);
v_n_55_ = lean_nat_sub(v_x_47_, v_one_54_);
v___x_56_ = lean_apply_1(v_h__2_49_, v_n_55_);
return v___x_56_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ErfBridge_Numeric_0__TensorEngine_ErfBridge_qstate_match__1_splitter___redArg___boxed(lean_object* v_x_57_, lean_object* v_h__1_58_, lean_object* v_h__2_59_){
_start:
{
lean_object* v_res_60_; 
v_res_60_ = lp_TensorEngine___private_TensorEngine_Proofs_ErfBridge_Numeric_0__TensorEngine_ErfBridge_qstate_match__1_splitter___redArg(v_x_57_, v_h__1_58_, v_h__2_59_);
lean_dec(v_x_57_);
return v_res_60_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ErfBridge_Numeric_0__TensorEngine_ErfBridge_qstate_match__1_splitter(lean_object* v_motive_61_, lean_object* v_x_62_, lean_object* v_h__1_63_, lean_object* v_h__2_64_){
_start:
{
lean_object* v_zero_65_; uint8_t v_isZero_66_; 
v_zero_65_ = lean_unsigned_to_nat(0u);
v_isZero_66_ = lean_nat_dec_eq(v_x_62_, v_zero_65_);
if (v_isZero_66_ == 1)
{
lean_object* v___x_67_; lean_object* v___x_68_; 
lean_dec(v_h__2_64_);
v___x_67_ = lean_box(0);
v___x_68_ = lean_apply_1(v_h__1_63_, v___x_67_);
return v___x_68_;
}
else
{
lean_object* v_one_69_; lean_object* v_n_70_; lean_object* v___x_71_; 
lean_dec(v_h__1_63_);
v_one_69_ = lean_unsigned_to_nat(1u);
v_n_70_ = lean_nat_sub(v_x_62_, v_one_69_);
v___x_71_ = lean_apply_1(v_h__2_64_, v_n_70_);
return v___x_71_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ErfBridge_Numeric_0__TensorEngine_ErfBridge_qstate_match__1_splitter___boxed(lean_object* v_motive_72_, lean_object* v_x_73_, lean_object* v_h__1_74_, lean_object* v_h__2_75_){
_start:
{
lean_object* v_res_76_; 
v_res_76_ = lp_TensorEngine___private_TensorEngine_Proofs_ErfBridge_Numeric_0__TensorEngine_ErfBridge_qstate_match__1_splitter(v_motive_72_, v_x_73_, v_h__1_74_, v_h__2_75_);
lean_dec(v_x_73_);
return v_res_76_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_ErfBridge_Chain(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_ErfBridge_Numeric(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_ErfBridge_Chain(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
