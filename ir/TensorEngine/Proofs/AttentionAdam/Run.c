// Lean compiler output
// Module: TensorEngine.Proofs.AttentionAdam.Run
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AttentionAdam.MatrixInvariant public import TensorEngine.Proofs.AttentionLimit.Net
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
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg(lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_AttentionAdam_State_weights___redArg___lam__0___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_State_weights___redArg___lam__0___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_State_weights___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_State_weights___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_State_weights(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_State_weights___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_init___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_init___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_init___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_init(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_init___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Run_0__TensorEngine_Programs_AttentionAdam_run_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Run_0__TensorEngine_Programs_AttentionAdam_run_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Run_0__TensorEngine_Programs_AttentionAdam_run_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Run_0__TensorEngine_Programs_AttentionAdam_run_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_AttentionAdam_State_weights___redArg___lam__0___closed__0(void){
_start:
{
lean_object* v___x_1_; lean_object* v___x_2_; lean_object* v___x_3_; 
v___x_1_ = lean_unsigned_to_nat(1u);
v___x_2_ = lean_unsigned_to_nat(0u);
v___x_3_ = lean_nat_mod(v___x_2_, v___x_1_);
return v___x_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_State_weights___redArg___lam__0(lean_object* v_v_4_, lean_object* v_i_5_){
_start:
{
lean_object* v_weight_6_; lean_object* v___x_7_; lean_object* v___x_8_; 
v_weight_6_ = lean_ctor_get(v_v_4_, 0);
lean_inc(v_weight_6_);
lean_dec_ref(v_v_4_);
v___x_7_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttentionAdam_State_weights___redArg___lam__0___closed__0, &lp_TensorEngine_TensorEngine_Programs_AttentionAdam_State_weights___redArg___lam__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_AttentionAdam_State_weights___redArg___lam__0___closed__0);
v___x_8_ = lean_apply_2(v_weight_6_, v_i_5_, v___x_7_);
return v___x_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_State_weights___redArg(lean_object* v_M_9_){
_start:
{
lean_object* v_WQ_10_; lean_object* v_WK_11_; lean_object* v_WV_12_; lean_object* v_WO_13_; lean_object* v_v_14_; lean_object* v___x_16_; uint8_t v_isShared_17_; uint8_t v_isSharedCheck_26_; 
v_WQ_10_ = lean_ctor_get(v_M_9_, 0);
v_WK_11_ = lean_ctor_get(v_M_9_, 1);
v_WV_12_ = lean_ctor_get(v_M_9_, 2);
v_WO_13_ = lean_ctor_get(v_M_9_, 3);
v_v_14_ = lean_ctor_get(v_M_9_, 4);
v_isSharedCheck_26_ = !lean_is_exclusive(v_M_9_);
if (v_isSharedCheck_26_ == 0)
{
v___x_16_ = v_M_9_;
v_isShared_17_ = v_isSharedCheck_26_;
goto v_resetjp_15_;
}
else
{
lean_inc(v_v_14_);
lean_inc(v_WO_13_);
lean_inc(v_WV_12_);
lean_inc(v_WK_11_);
lean_inc(v_WQ_10_);
lean_dec(v_M_9_);
v___x_16_ = lean_box(0);
v_isShared_17_ = v_isSharedCheck_26_;
goto v_resetjp_15_;
}
v_resetjp_15_:
{
lean_object* v_weight_18_; lean_object* v_weight_19_; lean_object* v_weight_20_; lean_object* v_weight_21_; lean_object* v___f_22_; lean_object* v___x_24_; 
v_weight_18_ = lean_ctor_get(v_WQ_10_, 0);
lean_inc(v_weight_18_);
lean_dec_ref(v_WQ_10_);
v_weight_19_ = lean_ctor_get(v_WK_11_, 0);
lean_inc(v_weight_19_);
lean_dec_ref(v_WK_11_);
v_weight_20_ = lean_ctor_get(v_WV_12_, 0);
lean_inc(v_weight_20_);
lean_dec_ref(v_WV_12_);
v_weight_21_ = lean_ctor_get(v_WO_13_, 0);
lean_inc(v_weight_21_);
lean_dec_ref(v_WO_13_);
v___f_22_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttentionAdam_State_weights___redArg___lam__0), 2, 1);
lean_closure_set(v___f_22_, 0, v_v_14_);
if (v_isShared_17_ == 0)
{
lean_ctor_set(v___x_16_, 4, v___f_22_);
lean_ctor_set(v___x_16_, 3, v_weight_21_);
lean_ctor_set(v___x_16_, 2, v_weight_20_);
lean_ctor_set(v___x_16_, 1, v_weight_19_);
lean_ctor_set(v___x_16_, 0, v_weight_18_);
v___x_24_ = v___x_16_;
goto v_reusejp_23_;
}
else
{
lean_object* v_reuseFailAlloc_25_; 
v_reuseFailAlloc_25_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v_reuseFailAlloc_25_, 0, v_weight_18_);
lean_ctor_set(v_reuseFailAlloc_25_, 1, v_weight_19_);
lean_ctor_set(v_reuseFailAlloc_25_, 2, v_weight_20_);
lean_ctor_set(v_reuseFailAlloc_25_, 3, v_weight_21_);
lean_ctor_set(v_reuseFailAlloc_25_, 4, v___f_22_);
v___x_24_ = v_reuseFailAlloc_25_;
goto v_reusejp_23_;
}
v_reusejp_23_:
{
return v___x_24_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_State_weights(lean_object* v_n_27_, lean_object* v_M_28_){
_start:
{
lean_object* v___x_29_; 
v___x_29_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_State_weights___redArg(v_M_28_);
return v___x_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_State_weights___boxed(lean_object* v_n_30_, lean_object* v_M_31_){
_start:
{
lean_object* v_res_32_; 
v_res_32_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_State_weights(v_n_30_, v_M_31_);
lean_dec(v_n_30_);
return v_res_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_init___redArg___lam__0(lean_object* v_v_33_, lean_object* v_i_34_, lean_object* v_x_35_){
_start:
{
lean_object* v___x_36_; 
v___x_36_ = lean_apply_1(v_v_33_, v_i_34_);
return v___x_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_init___redArg___lam__0___boxed(lean_object* v_v_37_, lean_object* v_i_38_, lean_object* v_x_39_){
_start:
{
lean_object* v_res_40_; 
v_res_40_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_init___redArg___lam__0(v_v_37_, v_i_38_, v_x_39_);
lean_dec(v_x_39_);
return v_res_40_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_init___redArg(lean_object* v_W_41_){
_start:
{
lean_object* v_WQ_42_; lean_object* v_WK_43_; lean_object* v_WV_44_; lean_object* v_WO_45_; lean_object* v_v_46_; lean_object* v___x_48_; uint8_t v_isShared_49_; uint8_t v_isSharedCheck_59_; 
v_WQ_42_ = lean_ctor_get(v_W_41_, 0);
v_WK_43_ = lean_ctor_get(v_W_41_, 1);
v_WV_44_ = lean_ctor_get(v_W_41_, 2);
v_WO_45_ = lean_ctor_get(v_W_41_, 3);
v_v_46_ = lean_ctor_get(v_W_41_, 4);
v_isSharedCheck_59_ = !lean_is_exclusive(v_W_41_);
if (v_isSharedCheck_59_ == 0)
{
v___x_48_ = v_W_41_;
v_isShared_49_ = v_isSharedCheck_59_;
goto v_resetjp_47_;
}
else
{
lean_inc(v_v_46_);
lean_inc(v_WO_45_);
lean_inc(v_WV_44_);
lean_inc(v_WK_43_);
lean_inc(v_WQ_42_);
lean_dec(v_W_41_);
v___x_48_ = lean_box(0);
v_isShared_49_ = v_isSharedCheck_59_;
goto v_resetjp_47_;
}
v_resetjp_47_:
{
lean_object* v___f_50_; lean_object* v___x_51_; lean_object* v___x_52_; lean_object* v___x_53_; lean_object* v___x_54_; lean_object* v___x_55_; lean_object* v___x_57_; 
v___f_50_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttentionAdam_init___redArg___lam__0___boxed), 3, 1);
lean_closure_set(v___f_50_, 0, v_v_46_);
v___x_51_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg(v_WQ_42_);
v___x_52_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg(v_WK_43_);
v___x_53_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg(v_WV_44_);
v___x_54_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg(v_WO_45_);
v___x_55_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg(v___f_50_);
if (v_isShared_49_ == 0)
{
lean_ctor_set(v___x_48_, 4, v___x_55_);
lean_ctor_set(v___x_48_, 3, v___x_54_);
lean_ctor_set(v___x_48_, 2, v___x_53_);
lean_ctor_set(v___x_48_, 1, v___x_52_);
lean_ctor_set(v___x_48_, 0, v___x_51_);
v___x_57_ = v___x_48_;
goto v_reusejp_56_;
}
else
{
lean_object* v_reuseFailAlloc_58_; 
v_reuseFailAlloc_58_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v_reuseFailAlloc_58_, 0, v___x_51_);
lean_ctor_set(v_reuseFailAlloc_58_, 1, v___x_52_);
lean_ctor_set(v_reuseFailAlloc_58_, 2, v___x_53_);
lean_ctor_set(v_reuseFailAlloc_58_, 3, v___x_54_);
lean_ctor_set(v_reuseFailAlloc_58_, 4, v___x_55_);
v___x_57_ = v_reuseFailAlloc_58_;
goto v_reusejp_56_;
}
v_reusejp_56_:
{
return v___x_57_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_init(lean_object* v_n_60_, lean_object* v_W_61_){
_start:
{
lean_object* v___x_62_; 
v___x_62_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_init___redArg(v_W_61_);
return v___x_62_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_init___boxed(lean_object* v_n_63_, lean_object* v_W_64_){
_start:
{
lean_object* v_res_65_; 
v_res_65_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_init(v_n_63_, v_W_64_);
lean_dec(v_n_63_);
return v_res_65_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Run_0__TensorEngine_Programs_AttentionAdam_run_match__1_splitter___redArg(lean_object* v_x_66_, lean_object* v_h__1_67_, lean_object* v_h__2_68_){
_start:
{
lean_object* v_zero_69_; uint8_t v_isZero_70_; 
v_zero_69_ = lean_unsigned_to_nat(0u);
v_isZero_70_ = lean_nat_dec_eq(v_x_66_, v_zero_69_);
if (v_isZero_70_ == 1)
{
lean_object* v___x_71_; lean_object* v___x_72_; 
lean_dec(v_h__2_68_);
v___x_71_ = lean_box(0);
v___x_72_ = lean_apply_1(v_h__1_67_, v___x_71_);
return v___x_72_;
}
else
{
lean_object* v_one_73_; lean_object* v_n_74_; lean_object* v___x_75_; 
lean_dec(v_h__1_67_);
v_one_73_ = lean_unsigned_to_nat(1u);
v_n_74_ = lean_nat_sub(v_x_66_, v_one_73_);
v___x_75_ = lean_apply_1(v_h__2_68_, v_n_74_);
return v___x_75_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Run_0__TensorEngine_Programs_AttentionAdam_run_match__1_splitter___redArg___boxed(lean_object* v_x_76_, lean_object* v_h__1_77_, lean_object* v_h__2_78_){
_start:
{
lean_object* v_res_79_; 
v_res_79_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Run_0__TensorEngine_Programs_AttentionAdam_run_match__1_splitter___redArg(v_x_76_, v_h__1_77_, v_h__2_78_);
lean_dec(v_x_76_);
return v_res_79_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Run_0__TensorEngine_Programs_AttentionAdam_run_match__1_splitter(lean_object* v_motive_80_, lean_object* v_x_81_, lean_object* v_h__1_82_, lean_object* v_h__2_83_){
_start:
{
lean_object* v_zero_84_; uint8_t v_isZero_85_; 
v_zero_84_ = lean_unsigned_to_nat(0u);
v_isZero_85_ = lean_nat_dec_eq(v_x_81_, v_zero_84_);
if (v_isZero_85_ == 1)
{
lean_object* v___x_86_; lean_object* v___x_87_; 
lean_dec(v_h__2_83_);
v___x_86_ = lean_box(0);
v___x_87_ = lean_apply_1(v_h__1_82_, v___x_86_);
return v___x_87_;
}
else
{
lean_object* v_one_88_; lean_object* v_n_89_; lean_object* v___x_90_; 
lean_dec(v_h__1_82_);
v_one_88_ = lean_unsigned_to_nat(1u);
v_n_89_ = lean_nat_sub(v_x_81_, v_one_88_);
v___x_90_ = lean_apply_1(v_h__2_83_, v_n_89_);
return v___x_90_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Run_0__TensorEngine_Programs_AttentionAdam_run_match__1_splitter___boxed(lean_object* v_motive_91_, lean_object* v_x_92_, lean_object* v_h__1_93_, lean_object* v_h__2_94_){
_start:
{
lean_object* v_res_95_; 
v_res_95_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Run_0__TensorEngine_Programs_AttentionAdam_run_match__1_splitter(v_motive_91_, v_x_92_, v_h__1_93_, v_h__2_94_);
lean_dec(v_x_92_);
return v_res_95_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_MatrixInvariant(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Net(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_Run(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_MatrixInvariant(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Net(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
