// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.ChannelBridgeBasic
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.ChannelGraphBasic public import TensorEngine.Proofs.RuleCheck.ConcatBasic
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
lean_object* lean_nat_sub(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_chq(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_chq___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_chv(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_chv___boxed(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_chName___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "shared"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_chName___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_chName___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_chName___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "local"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_chName___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_chName___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_chName___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "prop"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_chName___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_chName___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_chName(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_chName___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_chq(lean_object* v_q_1_, lean_object* v_x_2_, lean_object* v_a_3_){
_start:
{
lean_object* v_zero_4_; uint8_t v_isZero_5_; 
v_zero_4_ = lean_unsigned_to_nat(0u);
v_isZero_5_ = lean_nat_dec_eq(v_x_2_, v_zero_4_);
if (v_isZero_5_ == 1)
{
lean_object* v_snd_6_; lean_object* v_fst_7_; lean_object* v___x_8_; 
v_snd_6_ = lean_ctor_get(v_q_1_, 1);
lean_inc(v_snd_6_);
lean_dec_ref(v_q_1_);
v_fst_7_ = lean_ctor_get(v_snd_6_, 0);
lean_inc(v_fst_7_);
lean_dec(v_snd_6_);
v___x_8_ = lean_apply_1(v_fst_7_, v_a_3_);
return v___x_8_;
}
else
{
lean_object* v_one_9_; lean_object* v_n_10_; uint8_t v_isZero_11_; 
v_one_9_ = lean_unsigned_to_nat(1u);
v_n_10_ = lean_nat_sub(v_x_2_, v_one_9_);
v_isZero_11_ = lean_nat_dec_eq(v_n_10_, v_zero_4_);
if (v_isZero_11_ == 1)
{
lean_object* v_snd_12_; lean_object* v_snd_13_; lean_object* v_fst_14_; lean_object* v___x_15_; 
lean_dec(v_n_10_);
v_snd_12_ = lean_ctor_get(v_q_1_, 1);
lean_inc(v_snd_12_);
lean_dec_ref(v_q_1_);
v_snd_13_ = lean_ctor_get(v_snd_12_, 1);
lean_inc(v_snd_13_);
lean_dec(v_snd_12_);
v_fst_14_ = lean_ctor_get(v_snd_13_, 0);
lean_inc(v_fst_14_);
lean_dec(v_snd_13_);
v___x_15_ = lean_apply_1(v_fst_14_, v_a_3_);
return v___x_15_;
}
else
{
lean_object* v_n_16_; uint8_t v_isZero_17_; lean_object* v_snd_18_; lean_object* v_snd_19_; lean_object* v_snd_20_; lean_object* v___x_21_; 
v_n_16_ = lean_nat_sub(v_n_10_, v_one_9_);
lean_dec(v_n_10_);
v_isZero_17_ = lean_nat_dec_eq(v_n_16_, v_zero_4_);
lean_dec(v_n_16_);
v_snd_18_ = lean_ctor_get(v_q_1_, 1);
lean_inc(v_snd_18_);
lean_dec_ref(v_q_1_);
v_snd_19_ = lean_ctor_get(v_snd_18_, 1);
lean_inc(v_snd_19_);
lean_dec(v_snd_18_);
v_snd_20_ = lean_ctor_get(v_snd_19_, 1);
lean_inc(v_snd_20_);
lean_dec(v_snd_19_);
v___x_21_ = lean_apply_1(v_snd_20_, v_a_3_);
return v___x_21_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_chq___boxed(lean_object* v_q_22_, lean_object* v_x_23_, lean_object* v_a_24_){
_start:
{
lean_object* v_res_25_; 
v_res_25_ = lp_TensorEngine_TensorEngine_Rules_chq(v_q_22_, v_x_23_, v_a_24_);
lean_dec(v_x_23_);
return v_res_25_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_chv(lean_object* v_v_26_, lean_object* v_x_27_){
_start:
{
lean_object* v_zero_28_; uint8_t v_isZero_29_; 
v_zero_28_ = lean_unsigned_to_nat(0u);
v_isZero_29_ = lean_nat_dec_eq(v_x_27_, v_zero_28_);
if (v_isZero_29_ == 1)
{
lean_object* v_snd_30_; lean_object* v_fst_31_; 
v_snd_30_ = lean_ctor_get(v_v_26_, 1);
v_fst_31_ = lean_ctor_get(v_snd_30_, 0);
lean_inc(v_fst_31_);
return v_fst_31_;
}
else
{
lean_object* v_one_32_; lean_object* v_n_33_; uint8_t v_isZero_34_; 
v_one_32_ = lean_unsigned_to_nat(1u);
v_n_33_ = lean_nat_sub(v_x_27_, v_one_32_);
v_isZero_34_ = lean_nat_dec_eq(v_n_33_, v_zero_28_);
if (v_isZero_34_ == 1)
{
lean_object* v_snd_35_; lean_object* v_snd_36_; lean_object* v_fst_37_; 
lean_dec(v_n_33_);
v_snd_35_ = lean_ctor_get(v_v_26_, 1);
v_snd_36_ = lean_ctor_get(v_snd_35_, 1);
v_fst_37_ = lean_ctor_get(v_snd_36_, 0);
lean_inc(v_fst_37_);
return v_fst_37_;
}
else
{
lean_object* v_n_38_; uint8_t v_isZero_39_; lean_object* v_snd_40_; lean_object* v_snd_41_; lean_object* v_snd_42_; 
v_n_38_ = lean_nat_sub(v_n_33_, v_one_32_);
lean_dec(v_n_33_);
v_isZero_39_ = lean_nat_dec_eq(v_n_38_, v_zero_28_);
lean_dec(v_n_38_);
v_snd_40_ = lean_ctor_get(v_v_26_, 1);
v_snd_41_ = lean_ctor_get(v_snd_40_, 1);
v_snd_42_ = lean_ctor_get(v_snd_41_, 1);
lean_inc(v_snd_42_);
return v_snd_42_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_chv___boxed(lean_object* v_v_43_, lean_object* v_x_44_){
_start:
{
lean_object* v_res_45_; 
v_res_45_ = lp_TensorEngine_TensorEngine_Rules_chv(v_v_43_, v_x_44_);
lean_dec(v_x_44_);
lean_dec_ref(v_v_43_);
return v_res_45_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_chName(lean_object* v_x_49_){
_start:
{
lean_object* v_zero_50_; uint8_t v_isZero_51_; 
v_zero_50_ = lean_unsigned_to_nat(0u);
v_isZero_51_ = lean_nat_dec_eq(v_x_49_, v_zero_50_);
if (v_isZero_51_ == 1)
{
lean_object* v___x_52_; 
v___x_52_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_chName___closed__0));
return v___x_52_;
}
else
{
lean_object* v_one_53_; lean_object* v_n_54_; uint8_t v_isZero_55_; 
v_one_53_ = lean_unsigned_to_nat(1u);
v_n_54_ = lean_nat_sub(v_x_49_, v_one_53_);
v_isZero_55_ = lean_nat_dec_eq(v_n_54_, v_zero_50_);
if (v_isZero_55_ == 1)
{
lean_object* v___x_56_; 
lean_dec(v_n_54_);
v___x_56_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_chName___closed__1));
return v___x_56_;
}
else
{
lean_object* v_n_57_; uint8_t v_isZero_58_; lean_object* v___x_59_; 
v_n_57_ = lean_nat_sub(v_n_54_, v_one_53_);
lean_dec(v_n_54_);
v_isZero_58_ = lean_nat_dec_eq(v_n_57_, v_zero_50_);
lean_dec(v_n_57_);
v___x_59_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_chName___closed__2));
return v___x_59_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_chName___boxed(lean_object* v_x_60_){
_start:
{
lean_object* v_res_61_; 
v_res_61_ = lp_TensorEngine_TensorEngine_Rules_chName(v_x_60_);
lean_dec(v_x_60_);
return v_res_61_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ChannelGraphBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ConcatBasic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ChannelBridgeBasic(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ChannelGraphBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ConcatBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
