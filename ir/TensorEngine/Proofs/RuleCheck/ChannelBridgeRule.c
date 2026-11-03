// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.ChannelBridgeRule
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.ChannelBridgeBasic public import TensorEngine.Proofs.RuleCheck.GenRules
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
lean_object* lp_TensorEngine_TensorEngine_Rules_chName(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_opDepthCoherencePolicy(lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_chParam___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_chParam___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_chParam(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_chParam___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_chHow(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_chHow___boxed(lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_chParam___closed__0(void){
_start:
{
lean_object* v___x_1_; lean_object* v___x_2_; lean_object* v___x_3_; 
v___x_1_ = lean_unsigned_to_nat(3u);
v___x_2_ = lean_unsigned_to_nat(0u);
v___x_3_ = lean_nat_mod(v___x_2_, v___x_1_);
return v___x_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_chParam(lean_object* v_p_4_, lean_object* v_x_5_){
_start:
{
lean_object* v___x_6_; uint8_t v___x_7_; 
v___x_6_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_chParam___closed__0, &lp_TensorEngine_TensorEngine_Rules_chParam___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_chParam___closed__0);
v___x_7_ = lean_nat_dec_eq(v_x_5_, v___x_6_);
if (v___x_7_ == 0)
{
if (lean_obj_tag(v_p_4_) == 0)
{
return v_p_4_;
}
else
{
lean_object* v_val_8_; lean_object* v___x_10_; uint8_t v_isShared_11_; uint8_t v_isSharedCheck_26_; 
v_val_8_ = lean_ctor_get(v_p_4_, 0);
v_isSharedCheck_26_ = !lean_is_exclusive(v_p_4_);
if (v_isSharedCheck_26_ == 0)
{
v___x_10_ = v_p_4_;
v_isShared_11_ = v_isSharedCheck_26_;
goto v_resetjp_9_;
}
else
{
lean_inc(v_val_8_);
lean_dec(v_p_4_);
v___x_10_ = lean_box(0);
v_isShared_11_ = v_isSharedCheck_26_;
goto v_resetjp_9_;
}
v_resetjp_9_:
{
lean_object* v_sigma_12_; lean_object* v_grown_13_; lean_object* v___x_15_; uint8_t v_isShared_16_; uint8_t v_isSharedCheck_24_; 
v_sigma_12_ = lean_ctor_get(v_val_8_, 0);
v_grown_13_ = lean_ctor_get(v_val_8_, 2);
v_isSharedCheck_24_ = !lean_is_exclusive(v_val_8_);
if (v_isSharedCheck_24_ == 0)
{
lean_object* v_unused_25_; 
v_unused_25_ = lean_ctor_get(v_val_8_, 1);
lean_dec(v_unused_25_);
v___x_15_ = v_val_8_;
v_isShared_16_ = v_isSharedCheck_24_;
goto v_resetjp_14_;
}
else
{
lean_inc(v_grown_13_);
lean_inc(v_sigma_12_);
lean_dec(v_val_8_);
v___x_15_ = lean_box(0);
v_isShared_16_ = v_isSharedCheck_24_;
goto v_resetjp_14_;
}
v_resetjp_14_:
{
lean_object* v___x_17_; lean_object* v___x_19_; 
v___x_17_ = lean_box(0);
if (v_isShared_16_ == 0)
{
lean_ctor_set(v___x_15_, 1, v___x_17_);
v___x_19_ = v___x_15_;
goto v_reusejp_18_;
}
else
{
lean_object* v_reuseFailAlloc_23_; 
v_reuseFailAlloc_23_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v_reuseFailAlloc_23_, 0, v_sigma_12_);
lean_ctor_set(v_reuseFailAlloc_23_, 1, v___x_17_);
lean_ctor_set(v_reuseFailAlloc_23_, 2, v_grown_13_);
v___x_19_ = v_reuseFailAlloc_23_;
goto v_reusejp_18_;
}
v_reusejp_18_:
{
lean_object* v___x_21_; 
if (v_isShared_11_ == 0)
{
lean_ctor_set(v___x_10_, 0, v___x_19_);
v___x_21_ = v___x_10_;
goto v_reusejp_20_;
}
else
{
lean_object* v_reuseFailAlloc_22_; 
v_reuseFailAlloc_22_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_22_, 0, v___x_19_);
v___x_21_ = v_reuseFailAlloc_22_;
goto v_reusejp_20_;
}
v_reusejp_20_:
{
return v___x_21_;
}
}
}
}
}
}
else
{
return v_p_4_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_chParam___boxed(lean_object* v_p_27_, lean_object* v_x_28_){
_start:
{
lean_object* v_res_29_; 
v_res_29_ = lp_TensorEngine_TensorEngine_Rules_chParam(v_p_27_, v_x_28_);
lean_dec(v_x_28_);
return v_res_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_chHow(lean_object* v_op_30_, lean_object* v_a_31_, lean_object* v_x_32_){
_start:
{
lean_object* v___x_33_; lean_object* v___x_34_; 
v___x_33_ = lp_TensorEngine_TensorEngine_Rules_chName(v_x_32_);
v___x_34_ = lp_TensorEngine_TensorEngine_Rules_opDepthCoherencePolicy(v_op_30_, v_a_31_, v___x_33_);
lean_dec_ref(v___x_33_);
return v___x_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_chHow___boxed(lean_object* v_op_35_, lean_object* v_a_36_, lean_object* v_x_37_){
_start:
{
lean_object* v_res_38_; 
v_res_38_ = lp_TensorEngine_TensorEngine_Rules_chHow(v_op_35_, v_a_36_, v_x_37_);
lean_dec(v_x_37_);
lean_dec_ref(v_a_36_);
lean_dec_ref(v_op_35_);
return v_res_38_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ChannelBridgeBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_GenRules(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ChannelBridgeRule(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ChannelBridgeBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_GenRules(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
