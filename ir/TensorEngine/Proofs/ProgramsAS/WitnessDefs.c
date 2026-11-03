// Lean compiler output
// Module: TensorEngine.Proofs.ProgramsAS.WitnessDefs
// Imports: public import Init public meta import Init public import TensorEngine.Ops.Elementwise public import TensorEngine.Proofs.Programs.General.Defs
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lp_TensorEngine_TensorEngine_Programs_eg(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1259013419____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(lean_object*, lean_object*);
lean_object* lp_mathlib_abs___at___00EReal_abs_spec__0(lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wMat(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wMat___boxed(lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wTr(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wTr___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wSig(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wSig___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu___at___00TensorEngine_ProgramsAS_Witness_wPhi_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wPhi___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wPhi___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wPhi(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wPhi___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wPsi___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wPsi___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wPsi(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wPsi___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_vMat(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_vMat___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_vPhi(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_vPhi___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wMat(lean_object* v_k_1_){
_start:
{
lean_object* v___x_2_; uint8_t v___x_3_; 
v___x_2_ = lean_unsigned_to_nat(3u);
v___x_3_ = lean_nat_dec_le(v_k_1_, v___x_2_);
if (v___x_3_ == 0)
{
return v___x_2_;
}
else
{
lean_inc(v_k_1_);
return v_k_1_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wMat___boxed(lean_object* v_k_4_){
_start:
{
lean_object* v_res_5_; 
v_res_5_ = lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wMat(v_k_4_);
lean_dec(v_k_4_);
return v_res_5_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wTr(lean_object* v_x_6_){
_start:
{
uint8_t v___x_7_; 
v___x_7_ = 0;
return v___x_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wTr___boxed(lean_object* v_x_8_){
_start:
{
uint8_t v_res_9_; lean_object* v_r_10_; 
v_res_9_ = lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wTr(v_x_8_);
lean_dec(v_x_8_);
v_r_10_ = lean_box(v_res_9_);
return v_r_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wSig(lean_object* v_x_11_){
_start:
{
lean_object* v___x_12_; 
v___x_12_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wSig___boxed(lean_object* v_x_13_){
_start:
{
lean_object* v_res_14_; 
v_res_14_ = lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wSig(v_x_13_);
lean_dec(v_x_13_);
return v_res_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu___at___00TensorEngine_ProgramsAS_Witness_wPhi_spec__0(lean_object* v_x_15_){
_start:
{
lean_object* v___x_16_; lean_object* v___f_17_; 
v___x_16_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___f_17_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1259013419____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_17_, 0, v_x_15_);
lean_closure_set(v___f_17_, 1, v___x_16_);
return v___f_17_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wPhi___redArg(lean_object* v_k_18_, lean_object* v_m_19_){
_start:
{
lean_object* v___x_20_; uint8_t v___x_21_; 
v___x_20_ = lean_unsigned_to_nat(3u);
v___x_21_ = lean_nat_dec_eq(v_k_18_, v___x_20_);
if (v___x_21_ == 0)
{
lean_object* v___x_22_; 
lean_dec(v_m_19_);
v___x_22_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_22_;
}
else
{
lean_object* v___x_23_; lean_object* v___x_24_; lean_object* v___x_25_; lean_object* v___x_26_; lean_object* v___x_27_; lean_object* v___x_28_; lean_object* v___x_29_; lean_object* v___f_30_; lean_object* v___f_31_; lean_object* v___x_32_; 
v___x_23_ = lean_unsigned_to_nat(1u);
lean_inc(v_m_19_);
v___x_24_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_18_, v_m_19_, v___x_23_);
v___x_25_ = lp_TensorEngine_TensorEngine_Ops_relu___at___00TensorEngine_ProgramsAS_Witness_wPhi_spec__0(v___x_24_);
v___x_26_ = lean_unsigned_to_nat(2u);
v___x_27_ = lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(v___x_26_, v___x_25_);
v___x_28_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_18_, v_m_19_, v___x_26_);
v___x_29_ = lp_mathlib_abs___at___00EReal_abs_spec__0(v___x_28_);
v___f_30_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_30_, 0, v___x_29_);
v___f_31_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_31_, 0, v___x_27_);
lean_closure_set(v___f_31_, 1, v___f_30_);
v___x_32_ = lp_TensorEngine_TensorEngine_Ops_relu___at___00TensorEngine_ProgramsAS_Witness_wPhi_spec__0(v___f_31_);
return v___x_32_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wPhi___redArg___boxed(lean_object* v_k_33_, lean_object* v_m_34_){
_start:
{
lean_object* v_res_35_; 
v_res_35_ = lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wPhi___redArg(v_k_33_, v_m_34_);
lean_dec(v_k_33_);
return v_res_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wPhi(lean_object* v_k_36_, lean_object* v_m_37_, lean_object* v_x_38_){
_start:
{
lean_object* v___x_39_; 
v___x_39_ = lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wPhi___redArg(v_k_36_, v_m_37_);
return v___x_39_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wPhi___boxed(lean_object* v_k_40_, lean_object* v_m_41_, lean_object* v_x_42_){
_start:
{
lean_object* v_res_43_; 
v_res_43_ = lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wPhi(v_k_40_, v_m_41_, v_x_42_);
lean_dec(v_x_42_);
lean_dec(v_k_40_);
return v_res_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wPsi___redArg(lean_object* v_k_44_, lean_object* v_u_45_){
_start:
{
lean_object* v___x_46_; uint8_t v___x_47_; 
v___x_46_ = lean_unsigned_to_nat(1u);
v___x_47_ = lean_nat_dec_eq(v_k_44_, v___x_46_);
if (v___x_47_ == 0)
{
lean_object* v___x_48_; uint8_t v___x_49_; 
v___x_48_ = lean_unsigned_to_nat(2u);
v___x_49_ = lean_nat_dec_eq(v_k_44_, v___x_48_);
if (v___x_49_ == 0)
{
lean_object* v___x_50_; 
lean_dec(v_u_45_);
v___x_50_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_50_;
}
else
{
lean_object* v___x_51_; 
v___x_51_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_44_, v_u_45_, v___x_46_);
return v___x_51_;
}
}
else
{
lean_object* v___x_52_; lean_object* v___x_53_; 
v___x_52_ = lean_unsigned_to_nat(0u);
v___x_53_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_44_, v_u_45_, v___x_52_);
return v___x_53_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wPsi___redArg___boxed(lean_object* v_k_54_, lean_object* v_u_55_){
_start:
{
lean_object* v_res_56_; 
v_res_56_ = lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wPsi___redArg(v_k_54_, v_u_55_);
lean_dec(v_k_54_);
return v_res_56_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wPsi(lean_object* v_k_57_, lean_object* v_x_58_, lean_object* v_u_59_){
_start:
{
lean_object* v___x_60_; 
v___x_60_ = lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wPsi___redArg(v_k_57_, v_u_59_);
return v___x_60_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wPsi___boxed(lean_object* v_k_61_, lean_object* v_x_62_, lean_object* v_u_63_){
_start:
{
lean_object* v_res_64_; 
v_res_64_ = lp_TensorEngine_TensorEngine_ProgramsAS_Witness_wPsi(v_k_61_, v_x_62_, v_u_63_);
lean_dec(v_x_62_);
lean_dec(v_k_61_);
return v_res_64_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_vMat(lean_object* v_k_65_){
_start:
{
lean_object* v___x_66_; uint8_t v___x_67_; 
v___x_66_ = lean_unsigned_to_nat(2u);
v___x_67_ = lean_nat_dec_le(v_k_65_, v___x_66_);
if (v___x_67_ == 0)
{
return v___x_66_;
}
else
{
lean_inc(v_k_65_);
return v_k_65_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_vMat___boxed(lean_object* v_k_68_){
_start:
{
lean_object* v_res_69_; 
v_res_69_ = lp_TensorEngine_TensorEngine_ProgramsAS_Witness_vMat(v_k_68_);
lean_dec(v_k_68_);
return v_res_69_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_vPhi(lean_object* v_k_70_, lean_object* v_m_71_, lean_object* v_u_72_){
_start:
{
lean_object* v___x_73_; uint8_t v___x_74_; 
v___x_73_ = lean_unsigned_to_nat(3u);
v___x_74_ = lean_nat_dec_eq(v_k_70_, v___x_73_);
if (v___x_74_ == 0)
{
lean_object* v___x_75_; 
lean_dec(v_u_72_);
lean_dec(v_m_71_);
v___x_75_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_75_;
}
else
{
lean_object* v___x_76_; lean_object* v___x_77_; lean_object* v___x_78_; lean_object* v___x_79_; lean_object* v___x_80_; lean_object* v___x_81_; lean_object* v___f_82_; lean_object* v___f_83_; 
v___x_76_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___x_77_ = lean_unsigned_to_nat(1u);
v___x_78_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_70_, v_m_71_, v___x_77_);
v___x_79_ = lp_TensorEngine_TensorEngine_Ops_relu___at___00TensorEngine_ProgramsAS_Witness_wPhi_spec__0(v___x_78_);
v___x_80_ = lean_unsigned_to_nat(0u);
v___x_81_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_70_, v_u_72_, v___x_80_);
v___f_82_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_82_, 0, v___x_79_);
lean_closure_set(v___f_82_, 1, v___x_81_);
v___f_83_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_83_, 0, v___x_76_);
lean_closure_set(v___f_83_, 1, v___f_82_);
return v___f_83_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_vPhi___boxed(lean_object* v_k_84_, lean_object* v_m_85_, lean_object* v_u_86_){
_start:
{
lean_object* v_res_87_; 
v_res_87_ = lp_TensorEngine_TensorEngine_ProgramsAS_Witness_vPhi(v_k_84_, v_m_85_, v_u_86_);
lean_dec(v_k_84_);
return v_res_87_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops_Elementwise(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_Defs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_ProgramsAS_WitnessDefs(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Ops_Elementwise(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
