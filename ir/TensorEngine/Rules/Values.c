// Lean compiler output
// Module: TensorEngine.Rules.Values
// Imports: public import Init public meta import Init public import TensorEngine.Rules.Exp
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
lean_object* l_List_reverse___redArg(lean_object*);
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
lean_object* l_List_replicateTR___redArg(lean_object*, lean_object*);
lean_object* l_List_appendTR___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_Streams_find_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_Streams_find_spec__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Streams_find(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Streams_find___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Rules_Streams_set_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Rules_Streams_set_spec__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Streams_set_spec__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Streams_set(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_MAX__STREAM__ITERATIONS;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_inputVals___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_inputVals___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_inputVals___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_inputVals___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_inputVals___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_inputVals___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_inputVals___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_inputVals___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_inputVals___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_inputVals___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_inputVals___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_inputVals(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_Streams_find_spec__0(lean_object* v_k_1_, lean_object* v_x_2_){
_start:
{
if (lean_obj_tag(v_x_2_) == 0)
{
lean_object* v___x_3_; 
v___x_3_ = lean_box(0);
return v___x_3_;
}
else
{
lean_object* v_head_4_; lean_object* v_tail_5_; lean_object* v_fst_6_; uint8_t v___x_7_; 
v_head_4_ = lean_ctor_get(v_x_2_, 0);
v_tail_5_ = lean_ctor_get(v_x_2_, 1);
v_fst_6_ = lean_ctor_get(v_head_4_, 0);
v___x_7_ = lean_string_dec_eq(v_fst_6_, v_k_1_);
if (v___x_7_ == 0)
{
v_x_2_ = v_tail_5_;
goto _start;
}
else
{
lean_object* v___x_9_; 
lean_inc(v_head_4_);
v___x_9_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_9_, 0, v_head_4_);
return v___x_9_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_Streams_find_spec__0___boxed(lean_object* v_k_10_, lean_object* v_x_11_){
_start:
{
lean_object* v_res_12_; 
v_res_12_ = lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_Streams_find_spec__0(v_k_10_, v_x_11_);
lean_dec(v_x_11_);
lean_dec_ref(v_k_10_);
return v_res_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Streams_find(lean_object* v_S_13_, lean_object* v_k_14_){
_start:
{
lean_object* v___x_15_; 
v___x_15_ = lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_Streams_find_spec__0(v_k_14_, v_S_13_);
if (lean_obj_tag(v___x_15_) == 0)
{
lean_object* v___x_16_; 
v___x_16_ = lean_box(0);
return v___x_16_;
}
else
{
lean_object* v_val_17_; lean_object* v___x_19_; uint8_t v_isShared_20_; uint8_t v_isSharedCheck_25_; 
v_val_17_ = lean_ctor_get(v___x_15_, 0);
v_isSharedCheck_25_ = !lean_is_exclusive(v___x_15_);
if (v_isSharedCheck_25_ == 0)
{
v___x_19_ = v___x_15_;
v_isShared_20_ = v_isSharedCheck_25_;
goto v_resetjp_18_;
}
else
{
lean_inc(v_val_17_);
lean_dec(v___x_15_);
v___x_19_ = lean_box(0);
v_isShared_20_ = v_isSharedCheck_25_;
goto v_resetjp_18_;
}
v_resetjp_18_:
{
lean_object* v_snd_21_; lean_object* v___x_23_; 
v_snd_21_ = lean_ctor_get(v_val_17_, 1);
lean_inc(v_snd_21_);
lean_dec(v_val_17_);
if (v_isShared_20_ == 0)
{
lean_ctor_set(v___x_19_, 0, v_snd_21_);
v___x_23_ = v___x_19_;
goto v_reusejp_22_;
}
else
{
lean_object* v_reuseFailAlloc_24_; 
v_reuseFailAlloc_24_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_24_, 0, v_snd_21_);
v___x_23_ = v_reuseFailAlloc_24_;
goto v_reusejp_22_;
}
v_reusejp_22_:
{
return v___x_23_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Streams_find___boxed(lean_object* v_S_26_, lean_object* v_k_27_){
_start:
{
lean_object* v_res_28_; 
v_res_28_ = lp_TensorEngine_TensorEngine_Rules_Streams_find(v_S_26_, v_k_27_);
lean_dec_ref(v_k_27_);
lean_dec(v_S_26_);
return v_res_28_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Rules_Streams_set_spec__0(lean_object* v_k_29_, lean_object* v_x_30_){
_start:
{
if (lean_obj_tag(v_x_30_) == 0)
{
uint8_t v___x_31_; 
v___x_31_ = 0;
return v___x_31_;
}
else
{
lean_object* v_head_32_; lean_object* v_tail_33_; lean_object* v_fst_34_; uint8_t v___x_35_; 
v_head_32_ = lean_ctor_get(v_x_30_, 0);
v_tail_33_ = lean_ctor_get(v_x_30_, 1);
v_fst_34_ = lean_ctor_get(v_head_32_, 0);
v___x_35_ = lean_string_dec_eq(v_fst_34_, v_k_29_);
if (v___x_35_ == 0)
{
v_x_30_ = v_tail_33_;
goto _start;
}
else
{
return v___x_35_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Rules_Streams_set_spec__0___boxed(lean_object* v_k_37_, lean_object* v_x_38_){
_start:
{
uint8_t v_res_39_; lean_object* v_r_40_; 
v_res_39_ = lp_TensorEngine_List_any___at___00TensorEngine_Rules_Streams_set_spec__0(v_k_37_, v_x_38_);
lean_dec(v_x_38_);
lean_dec_ref(v_k_37_);
v_r_40_ = lean_box(v_res_39_);
return v_r_40_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Streams_set_spec__1(lean_object* v_k_41_, lean_object* v_v_42_, lean_object* v_a_43_, lean_object* v_a_44_){
_start:
{
if (lean_obj_tag(v_a_43_) == 0)
{
lean_object* v___x_45_; 
lean_dec(v_v_42_);
lean_dec_ref(v_k_41_);
v___x_45_ = l_List_reverse___redArg(v_a_44_);
return v___x_45_;
}
else
{
lean_object* v_head_46_; lean_object* v_tail_47_; lean_object* v___x_49_; uint8_t v_isShared_50_; uint8_t v_isSharedCheck_68_; 
v_head_46_ = lean_ctor_get(v_a_43_, 0);
v_tail_47_ = lean_ctor_get(v_a_43_, 1);
v_isSharedCheck_68_ = !lean_is_exclusive(v_a_43_);
if (v_isSharedCheck_68_ == 0)
{
v___x_49_ = v_a_43_;
v_isShared_50_ = v_isSharedCheck_68_;
goto v_resetjp_48_;
}
else
{
lean_inc(v_tail_47_);
lean_inc(v_head_46_);
lean_dec(v_a_43_);
v___x_49_ = lean_box(0);
v_isShared_50_ = v_isSharedCheck_68_;
goto v_resetjp_48_;
}
v_resetjp_48_:
{
lean_object* v___y_52_; lean_object* v_fst_57_; uint8_t v___x_58_; 
v_fst_57_ = lean_ctor_get(v_head_46_, 0);
v___x_58_ = lean_string_dec_eq(v_fst_57_, v_k_41_);
if (v___x_58_ == 0)
{
v___y_52_ = v_head_46_;
goto v___jp_51_;
}
else
{
lean_object* v___x_60_; uint8_t v_isShared_61_; uint8_t v_isSharedCheck_65_; 
v_isSharedCheck_65_ = !lean_is_exclusive(v_head_46_);
if (v_isSharedCheck_65_ == 0)
{
lean_object* v_unused_66_; lean_object* v_unused_67_; 
v_unused_66_ = lean_ctor_get(v_head_46_, 1);
lean_dec(v_unused_66_);
v_unused_67_ = lean_ctor_get(v_head_46_, 0);
lean_dec(v_unused_67_);
v___x_60_ = v_head_46_;
v_isShared_61_ = v_isSharedCheck_65_;
goto v_resetjp_59_;
}
else
{
lean_dec(v_head_46_);
v___x_60_ = lean_box(0);
v_isShared_61_ = v_isSharedCheck_65_;
goto v_resetjp_59_;
}
v_resetjp_59_:
{
lean_object* v___x_63_; 
lean_inc(v_v_42_);
lean_inc_ref(v_k_41_);
if (v_isShared_61_ == 0)
{
lean_ctor_set(v___x_60_, 1, v_v_42_);
lean_ctor_set(v___x_60_, 0, v_k_41_);
v___x_63_ = v___x_60_;
goto v_reusejp_62_;
}
else
{
lean_object* v_reuseFailAlloc_64_; 
v_reuseFailAlloc_64_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_64_, 0, v_k_41_);
lean_ctor_set(v_reuseFailAlloc_64_, 1, v_v_42_);
v___x_63_ = v_reuseFailAlloc_64_;
goto v_reusejp_62_;
}
v_reusejp_62_:
{
v___y_52_ = v___x_63_;
goto v___jp_51_;
}
}
}
v___jp_51_:
{
lean_object* v___x_54_; 
if (v_isShared_50_ == 0)
{
lean_ctor_set(v___x_49_, 1, v_a_44_);
lean_ctor_set(v___x_49_, 0, v___y_52_);
v___x_54_ = v___x_49_;
goto v_reusejp_53_;
}
else
{
lean_object* v_reuseFailAlloc_56_; 
v_reuseFailAlloc_56_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_56_, 0, v___y_52_);
lean_ctor_set(v_reuseFailAlloc_56_, 1, v_a_44_);
v___x_54_ = v_reuseFailAlloc_56_;
goto v_reusejp_53_;
}
v_reusejp_53_:
{
v_a_43_ = v_tail_47_;
v_a_44_ = v___x_54_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Streams_set(lean_object* v_S_69_, lean_object* v_k_70_, lean_object* v_v_71_){
_start:
{
uint8_t v___x_72_; 
v___x_72_ = lp_TensorEngine_List_any___at___00TensorEngine_Rules_Streams_set_spec__0(v_k_70_, v_S_69_);
if (v___x_72_ == 0)
{
lean_object* v___x_73_; lean_object* v___x_74_; lean_object* v___x_75_; lean_object* v___x_76_; 
v___x_73_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_73_, 0, v_k_70_);
lean_ctor_set(v___x_73_, 1, v_v_71_);
v___x_74_ = lean_box(0);
v___x_75_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_75_, 0, v___x_73_);
lean_ctor_set(v___x_75_, 1, v___x_74_);
v___x_76_ = l_List_appendTR___redArg(v_S_69_, v___x_75_);
return v___x_76_;
}
else
{
lean_object* v___x_77_; lean_object* v___x_78_; 
v___x_77_ = lean_box(0);
v___x_78_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Streams_set_spec__1(v_k_70_, v_v_71_, v_S_69_, v___x_77_);
return v___x_78_;
}
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_MAX__STREAM__ITERATIONS(void){
_start:
{
lean_object* v___x_79_; 
v___x_79_ = lean_unsigned_to_nat(20u);
return v___x_79_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_inputVals(lean_object* v_n_88_){
_start:
{
lean_object* v___x_89_; lean_object* v___x_90_; 
v___x_89_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_inputVals___closed__2));
v___x_90_ = l_List_replicateTR___redArg(v_n_88_, v___x_89_);
return v___x_90_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Exp(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Rules_Values(uint8_t builtin) {
lean_object * res;
if (_G_initialized) return lean_io_result_mk_ok(lean_box(0));
_G_initialized = true;
lean_initialize_runtime_module();
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Exp(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Rules_MAX__STREAM__ITERATIONS = _init_lp_TensorEngine_TensorEngine_Rules_MAX__STREAM__ITERATIONS();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_MAX__STREAM__ITERATIONS);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
