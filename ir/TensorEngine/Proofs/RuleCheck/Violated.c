// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.Violated
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.Lower public import TensorEngine.Proofs.RuleCheck.Sizes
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
lean_object* lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(lean_object*);
lean_object* l_Rat_neg(lean_object*);
lean_object* l_Rat_div(lean_object*, lean_object*);
lean_object* l_instDecidableEqString___boxed(lean_object*, lean_object*);
lean_object* l_instDecidableEqRat___boxed(lean_object*, lean_object*);
uint8_t l_instDecidableEqProd___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t l_instDecidableEqList___redArg(lean_object*, lean_object*, lean_object*);
lean_object* l_instDecidableEqList___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_instDecidableEqProd___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t l_Option_instDecidableEq___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_nodeRun_spec__0(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_forward(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_nodeRun_spec__1(lean_object*, lean_object*);
lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_nodeRun_spec__2(lean_object*, lean_object*);
lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_nodeRun_spec__3(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_deltaChannels(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Rules_nodeRun_spec__4(lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_reqsHold___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_reqsHold___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_reqsHold___closed__0_value;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_reqsHold(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_reqsHold___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Violated_0__TensorEngine_Rules_nodeRun_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Violated_0__TensorEngine_Rules_nodeRun_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "residual"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "-"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "depth"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__2_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__5;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__6;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "width"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__7_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__11;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "res"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__12_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "coordinate"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__13_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 1, .m_capacity = 1, .m_length = 0, .m_data = ""};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__14_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__15;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_violatedResidual;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "aligned"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "training"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "1"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*12 + 0, .m_other = 12, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__0_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "shared"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__6_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__11;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__12;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__13;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_violatedCtx;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqExpPairV___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqExpPairV___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqExpPairV___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqExpPairV___lam__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Rules_decEqExpPairV___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Rules_decEqExpPairV___lam__0___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Rules_decEqExpPairV___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_decEqExpPairV___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Rules_decEqExpPairV___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Rules_decEqExpPairV___lam__1___boxed, .m_arity = 3, .m_num_fixed = 1, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_decEqExpPairV___closed__0_value)} };
static const lean_object* lp_TensorEngine_TensorEngine_Rules_decEqExpPairV___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_decEqExpPairV___closed__1_value;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqExpPairV(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqExpPairV___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Rules_decEqViolated___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*2, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_instDecidableEqList___boxed, .m_arity = 4, .m_num_fixed = 2, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_decEqExpPairV___closed__1_value)} };
static const lean_object* lp_TensorEngine_TensorEngine_Rules_decEqViolated___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_decEqViolated___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_decEqViolated___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_decEqViolated___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_decEqViolated___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_decEqViolated___closed__2;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqViolated(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqViolated___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Violated_0__Except_toBool_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Violated_0__Except_toBool_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_reqsHold(lean_object* v_op_3_, lean_object* v_p_4_, lean_object* v_ctx_5_, lean_object* v_vs_6_){
_start:
{
lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; lean_object* v___x_10_; 
v___x_7_ = lean_box(0);
lean_inc(v_vs_6_);
v___x_8_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_nodeRun_spec__0(v_vs_6_, v___x_7_);
v___x_9_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_reqsHold___closed__0));
lean_inc_ref(v_ctx_5_);
lean_inc(v_p_4_);
lean_inc(v___x_8_);
lean_inc_ref(v_op_3_);
v___x_10_ = lp_TensorEngine_TensorEngine_Rules_forward(v_op_3_, v___x_8_, v_p_4_, v_ctx_5_, v___x_9_);
if (lean_obj_tag(v___x_10_) == 1)
{
lean_object* v_a_11_; lean_object* v_snd_12_; lean_object* v___x_13_; lean_object* v___x_14_; lean_object* v___x_15_; lean_object* v___x_16_; 
v_a_11_ = lean_ctor_get(v___x_10_, 0);
lean_inc(v_a_11_);
lean_dec_ref_known(v___x_10_, 1);
v_snd_12_ = lean_ctor_get(v_a_11_, 1);
lean_inc(v_snd_12_);
lean_dec(v_a_11_);
lean_inc_n(v_vs_6_, 2);
v___x_13_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_nodeRun_spec__1(v_vs_6_, v___x_7_);
v___x_14_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_nodeRun_spec__2(v_vs_6_, v___x_7_);
v___x_15_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_nodeRun_spec__3(v_vs_6_, v___x_7_);
v___x_16_ = lp_TensorEngine_TensorEngine_Rules_deltaChannels(v_op_3_, v___x_8_, v___x_13_, v___x_14_, v___x_15_, v_p_4_, v_ctx_5_, v___x_9_);
if (lean_obj_tag(v___x_16_) == 1)
{
lean_object* v_a_17_; lean_object* v_snd_18_; lean_object* v_requires_19_; uint8_t v___x_20_; 
v_a_17_ = lean_ctor_get(v___x_16_, 0);
lean_inc(v_a_17_);
lean_dec_ref_known(v___x_16_, 1);
v_snd_18_ = lean_ctor_get(v_a_17_, 1);
lean_inc(v_snd_18_);
lean_dec(v_a_17_);
v_requires_19_ = lean_ctor_get(v_snd_12_, 0);
lean_inc(v_requires_19_);
lean_dec(v_snd_12_);
v___x_20_ = lp_TensorEngine_List_all___at___00TensorEngine_Rules_nodeRun_spec__4(v_requires_19_);
if (v___x_20_ == 0)
{
lean_dec(v_snd_18_);
return v___x_20_;
}
else
{
lean_object* v_requires_21_; uint8_t v___x_22_; 
v_requires_21_ = lean_ctor_get(v_snd_18_, 0);
lean_inc(v_requires_21_);
lean_dec(v_snd_18_);
v___x_22_ = lp_TensorEngine_List_all___at___00TensorEngine_Rules_nodeRun_spec__4(v_requires_21_);
return v___x_22_;
}
}
else
{
uint8_t v___x_23_; 
lean_dec_ref(v___x_16_);
lean_dec(v_snd_12_);
v___x_23_ = 1;
return v___x_23_;
}
}
else
{
uint8_t v___x_24_; 
lean_dec_ref(v___x_10_);
lean_dec(v___x_8_);
lean_dec(v_vs_6_);
lean_dec_ref(v_ctx_5_);
lean_dec(v_p_4_);
lean_dec_ref(v_op_3_);
v___x_24_ = 1;
return v___x_24_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_reqsHold___boxed(lean_object* v_op_25_, lean_object* v_p_26_, lean_object* v_ctx_27_, lean_object* v_vs_28_){
_start:
{
uint8_t v_res_29_; lean_object* v_r_30_; 
v_res_29_ = lp_TensorEngine_TensorEngine_Rules_reqsHold(v_op_25_, v_p_26_, v_ctx_27_, v_vs_28_);
v_r_30_ = lean_box(v_res_29_);
return v_r_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Violated_0__TensorEngine_Rules_nodeRun_match__1_splitter___redArg(lean_object* v_x_31_, lean_object* v_x_32_, lean_object* v_h__1_33_, lean_object* v_h__2_34_){
_start:
{
if (lean_obj_tag(v_x_31_) == 1)
{
if (lean_obj_tag(v_x_32_) == 1)
{
lean_object* v_a_35_; lean_object* v_a_36_; lean_object* v_fst_37_; lean_object* v_snd_38_; lean_object* v_fst_39_; lean_object* v_snd_40_; lean_object* v_snd_41_; lean_object* v_fst_42_; lean_object* v_fst_43_; lean_object* v_snd_44_; lean_object* v___x_45_; 
v_a_35_ = lean_ctor_get(v_x_31_, 0);
lean_inc(v_a_35_);
lean_dec_ref_known(v_x_31_, 1);
lean_dec(v_h__2_34_);
v_a_36_ = lean_ctor_get(v_x_32_, 0);
lean_inc(v_a_36_);
lean_dec_ref_known(v_x_32_, 1);
v_fst_37_ = lean_ctor_get(v_a_36_, 0);
lean_inc(v_fst_37_);
v_snd_38_ = lean_ctor_get(v_fst_37_, 1);
lean_inc(v_snd_38_);
v_fst_39_ = lean_ctor_get(v_a_35_, 0);
lean_inc(v_fst_39_);
v_snd_40_ = lean_ctor_get(v_a_35_, 1);
lean_inc(v_snd_40_);
lean_dec(v_a_35_);
v_snd_41_ = lean_ctor_get(v_a_36_, 1);
lean_inc(v_snd_41_);
lean_dec(v_a_36_);
v_fst_42_ = lean_ctor_get(v_fst_37_, 0);
lean_inc(v_fst_42_);
lean_dec(v_fst_37_);
v_fst_43_ = lean_ctor_get(v_snd_38_, 0);
lean_inc(v_fst_43_);
v_snd_44_ = lean_ctor_get(v_snd_38_, 1);
lean_inc(v_snd_44_);
lean_dec(v_snd_38_);
v___x_45_ = lean_apply_6(v_h__1_33_, v_fst_39_, v_snd_40_, v_fst_42_, v_fst_43_, v_snd_44_, v_snd_41_);
return v___x_45_;
}
else
{
lean_object* v___x_46_; 
lean_dec(v_h__1_33_);
v___x_46_ = lean_apply_3(v_h__2_34_, v_x_31_, v_x_32_, lean_box(0));
return v___x_46_;
}
}
else
{
lean_object* v___x_47_; 
lean_dec(v_h__1_33_);
v___x_47_ = lean_apply_3(v_h__2_34_, v_x_31_, v_x_32_, lean_box(0));
return v___x_47_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Violated_0__TensorEngine_Rules_nodeRun_match__1_splitter(lean_object* v_motive_48_, lean_object* v_x_49_, lean_object* v_x_50_, lean_object* v_h__1_51_, lean_object* v_h__2_52_){
_start:
{
if (lean_obj_tag(v_x_49_) == 1)
{
if (lean_obj_tag(v_x_50_) == 1)
{
lean_object* v_a_53_; lean_object* v_a_54_; lean_object* v_fst_55_; lean_object* v_snd_56_; lean_object* v_fst_57_; lean_object* v_snd_58_; lean_object* v_snd_59_; lean_object* v_fst_60_; lean_object* v_fst_61_; lean_object* v_snd_62_; lean_object* v___x_63_; 
v_a_53_ = lean_ctor_get(v_x_49_, 0);
lean_inc(v_a_53_);
lean_dec_ref_known(v_x_49_, 1);
lean_dec(v_h__2_52_);
v_a_54_ = lean_ctor_get(v_x_50_, 0);
lean_inc(v_a_54_);
lean_dec_ref_known(v_x_50_, 1);
v_fst_55_ = lean_ctor_get(v_a_54_, 0);
lean_inc(v_fst_55_);
v_snd_56_ = lean_ctor_get(v_fst_55_, 1);
lean_inc(v_snd_56_);
v_fst_57_ = lean_ctor_get(v_a_53_, 0);
lean_inc(v_fst_57_);
v_snd_58_ = lean_ctor_get(v_a_53_, 1);
lean_inc(v_snd_58_);
lean_dec(v_a_53_);
v_snd_59_ = lean_ctor_get(v_a_54_, 1);
lean_inc(v_snd_59_);
lean_dec(v_a_54_);
v_fst_60_ = lean_ctor_get(v_fst_55_, 0);
lean_inc(v_fst_60_);
lean_dec(v_fst_55_);
v_fst_61_ = lean_ctor_get(v_snd_56_, 0);
lean_inc(v_fst_61_);
v_snd_62_ = lean_ctor_get(v_snd_56_, 1);
lean_inc(v_snd_62_);
lean_dec(v_snd_56_);
v___x_63_ = lean_apply_6(v_h__1_51_, v_fst_57_, v_snd_58_, v_fst_60_, v_fst_61_, v_snd_62_, v_snd_59_);
return v___x_63_;
}
else
{
lean_object* v___x_64_; 
lean_dec(v_h__1_51_);
v___x_64_ = lean_apply_3(v_h__2_52_, v_x_49_, v_x_50_, lean_box(0));
return v___x_64_;
}
}
else
{
lean_object* v___x_65_; 
lean_dec(v_h__1_51_);
v___x_65_ = lean_apply_3(v_h__2_52_, v_x_49_, v_x_50_, lean_box(0));
return v___x_65_;
}
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__3(void){
_start:
{
lean_object* v___x_69_; lean_object* v___x_70_; 
v___x_69_ = lean_unsigned_to_nat(1u);
v___x_70_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_69_);
return v___x_70_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__4(void){
_start:
{
lean_object* v___x_71_; lean_object* v___x_72_; lean_object* v___x_73_; 
v___x_71_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__3, &lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__3);
v___x_72_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__2));
v___x_73_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_73_, 0, v___x_72_);
lean_ctor_set(v___x_73_, 1, v___x_71_);
return v___x_73_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__5(void){
_start:
{
lean_object* v___x_74_; lean_object* v___x_75_; lean_object* v___x_76_; 
v___x_74_ = lean_box(0);
v___x_75_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__4, &lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__4);
v___x_76_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_76_, 0, v___x_75_);
lean_ctor_set(v___x_76_, 1, v___x_74_);
return v___x_76_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__6(void){
_start:
{
lean_object* v___x_77_; lean_object* v___x_78_; 
v___x_77_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__5, &lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__5);
v___x_78_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_78_, 0, v___x_77_);
return v___x_78_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__8(void){
_start:
{
lean_object* v___x_80_; lean_object* v___x_81_; lean_object* v___x_82_; 
v___x_80_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__3, &lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__3);
v___x_81_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__7));
v___x_82_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_82_, 0, v___x_81_);
lean_ctor_set(v___x_82_, 1, v___x_80_);
return v___x_82_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__9(void){
_start:
{
lean_object* v___x_83_; lean_object* v___x_84_; lean_object* v___x_85_; 
v___x_83_ = lean_box(0);
v___x_84_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__8, &lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__8);
v___x_85_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_85_, 0, v___x_84_);
lean_ctor_set(v___x_85_, 1, v___x_83_);
return v___x_85_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__10(void){
_start:
{
lean_object* v___x_86_; lean_object* v___x_87_; lean_object* v___x_88_; 
v___x_86_ = lean_box(0);
v___x_87_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__9, &lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__9);
v___x_88_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_88_, 0, v___x_87_);
lean_ctor_set(v___x_88_, 1, v___x_86_);
return v___x_88_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__11(void){
_start:
{
lean_object* v___x_89_; lean_object* v___x_90_; lean_object* v___x_91_; 
v___x_89_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__10, &lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__10);
v___x_90_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__9, &lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__9);
v___x_91_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_91_, 0, v___x_90_);
lean_ctor_set(v___x_91_, 1, v___x_89_);
return v___x_91_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__15(void){
_start:
{
lean_object* v___x_95_; lean_object* v___x_96_; lean_object* v___x_97_; lean_object* v___x_98_; lean_object* v___x_99_; lean_object* v___x_100_; lean_object* v___x_101_; uint8_t v___x_102_; lean_object* v___x_103_; lean_object* v___x_104_; lean_object* v___x_105_; lean_object* v___x_106_; lean_object* v___x_107_; 
v___x_95_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__14));
v___x_96_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__13));
v___x_97_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__12));
v___x_98_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__9, &lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__9);
v___x_99_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__11, &lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__11);
v___x_100_ = lean_unsigned_to_nat(0u);
v___x_101_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__6, &lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__6);
v___x_102_ = 0;
v___x_103_ = lean_box(0);
v___x_104_ = lean_box(0);
v___x_105_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__1));
v___x_106_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__0));
v___x_107_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_107_, 0, v___x_106_);
lean_ctor_set(v___x_107_, 1, v___x_105_);
lean_ctor_set(v___x_107_, 2, v___x_104_);
lean_ctor_set(v___x_107_, 3, v___x_103_);
lean_ctor_set(v___x_107_, 4, v___x_103_);
lean_ctor_set(v___x_107_, 5, v___x_104_);
lean_ctor_set(v___x_107_, 6, v___x_104_);
lean_ctor_set(v___x_107_, 7, v___x_104_);
lean_ctor_set(v___x_107_, 8, v___x_104_);
lean_ctor_set(v___x_107_, 9, v___x_105_);
lean_ctor_set(v___x_107_, 10, v___x_104_);
lean_ctor_set(v___x_107_, 11, v___x_104_);
lean_ctor_set(v___x_107_, 12, v___x_104_);
lean_ctor_set(v___x_107_, 13, v___x_104_);
lean_ctor_set(v___x_107_, 14, v___x_104_);
lean_ctor_set(v___x_107_, 15, v___x_101_);
lean_ctor_set(v___x_107_, 16, v___x_104_);
lean_ctor_set(v___x_107_, 17, v___x_104_);
lean_ctor_set(v___x_107_, 18, v___x_104_);
lean_ctor_set(v___x_107_, 19, v___x_104_);
lean_ctor_set(v___x_107_, 20, v___x_104_);
lean_ctor_set(v___x_107_, 21, v___x_104_);
lean_ctor_set(v___x_107_, 22, v___x_104_);
lean_ctor_set(v___x_107_, 23, v___x_100_);
lean_ctor_set(v___x_107_, 24, v___x_104_);
lean_ctor_set(v___x_107_, 25, v___x_99_);
lean_ctor_set(v___x_107_, 26, v___x_98_);
lean_ctor_set(v___x_107_, 27, v___x_97_);
lean_ctor_set(v___x_107_, 28, v___x_96_);
lean_ctor_set(v___x_107_, 29, v___x_103_);
lean_ctor_set(v___x_107_, 30, v___x_104_);
lean_ctor_set(v___x_107_, 31, v___x_104_);
lean_ctor_set(v___x_107_, 32, v___x_104_);
lean_ctor_set(v___x_107_, 33, v___x_104_);
lean_ctor_set(v___x_107_, 34, v___x_95_);
lean_ctor_set(v___x_107_, 35, v___x_104_);
lean_ctor_set(v___x_107_, 36, v___x_104_);
lean_ctor_set_uint8(v___x_107_, sizeof(void*)*37, v___x_102_);
lean_ctor_set_uint8(v___x_107_, sizeof(void*)*37 + 1, v___x_102_);
lean_ctor_set_uint8(v___x_107_, sizeof(void*)*37 + 2, v___x_102_);
lean_ctor_set_uint8(v___x_107_, sizeof(void*)*37 + 3, v___x_102_);
lean_ctor_set_uint8(v___x_107_, sizeof(void*)*37 + 4, v___x_102_);
lean_ctor_set_uint8(v___x_107_, sizeof(void*)*37 + 5, v___x_102_);
lean_ctor_set_uint8(v___x_107_, sizeof(void*)*37 + 6, v___x_102_);
lean_ctor_set_uint8(v___x_107_, sizeof(void*)*37 + 7, v___x_102_);
lean_ctor_set_uint8(v___x_107_, sizeof(void*)*37 + 8, v___x_102_);
return v___x_107_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_violatedResidual(void){
_start:
{
lean_object* v___x_108_; 
v___x_108_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__15, &lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__15);
return v___x_108_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__7(void){
_start:
{
lean_object* v___x_125_; lean_object* v___x_126_; 
v___x_125_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__3, &lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__3);
v___x_126_ = l_Rat_neg(v___x_125_);
return v___x_126_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__8(void){
_start:
{
lean_object* v___x_127_; lean_object* v___x_128_; 
v___x_127_ = lean_unsigned_to_nat(4u);
v___x_128_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_127_);
return v___x_128_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__9(void){
_start:
{
lean_object* v___x_129_; lean_object* v___x_130_; lean_object* v___x_131_; 
v___x_129_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__8, &lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__8);
v___x_130_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__7, &lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__7);
v___x_131_ = l_Rat_div(v___x_130_, v___x_129_);
return v___x_131_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__10(void){
_start:
{
lean_object* v___x_132_; lean_object* v___x_133_; lean_object* v___x_134_; 
v___x_132_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__9, &lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__9);
v___x_133_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__2));
v___x_134_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_134_, 0, v___x_133_);
lean_ctor_set(v___x_134_, 1, v___x_132_);
return v___x_134_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__11(void){
_start:
{
lean_object* v___x_135_; lean_object* v___x_136_; lean_object* v___x_137_; 
v___x_135_ = lean_box(0);
v___x_136_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__10, &lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__10);
v___x_137_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_137_, 0, v___x_136_);
lean_ctor_set(v___x_137_, 1, v___x_135_);
return v___x_137_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__12(void){
_start:
{
lean_object* v___x_138_; lean_object* v___x_139_; 
v___x_138_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__11, &lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__11);
v___x_139_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_139_, 0, v___x_138_);
return v___x_139_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__13(void){
_start:
{
lean_object* v___x_140_; lean_object* v___x_141_; lean_object* v___x_142_; lean_object* v___x_143_; lean_object* v___x_144_; lean_object* v___x_145_; lean_object* v___x_146_; 
v___x_140_ = lean_box(0);
v___x_141_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_violatedResidual___closed__14));
v___x_142_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__1));
v___x_143_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__12, &lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__12);
v___x_144_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__6));
v___x_145_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__5));
v___x_146_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_146_, 0, v___x_145_);
lean_ctor_set(v___x_146_, 1, v___x_144_);
lean_ctor_set(v___x_146_, 2, v___x_143_);
lean_ctor_set(v___x_146_, 3, v___x_142_);
lean_ctor_set(v___x_146_, 4, v___x_141_);
lean_ctor_set(v___x_146_, 5, v___x_140_);
return v___x_146_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_violatedCtx(void){
_start:
{
lean_object* v___x_147_; 
v___x_147_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__13, &lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_violatedCtx___closed__13);
return v___x_147_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqExpPairV___lam__0(lean_object* v_a_148_, lean_object* v_b_149_){
_start:
{
lean_object* v___x_150_; lean_object* v___x_151_; uint8_t v___x_152_; 
v___x_150_ = lean_alloc_closure((void*)(l_instDecidableEqString___boxed), 2, 0);
v___x_151_ = lean_alloc_closure((void*)(l_instDecidableEqRat___boxed), 2, 0);
v___x_152_ = l_instDecidableEqProd___redArg(v___x_150_, v___x_151_, v_a_148_, v_b_149_);
return v___x_152_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqExpPairV___lam__0___boxed(lean_object* v_a_153_, lean_object* v_b_154_){
_start:
{
uint8_t v_res_155_; lean_object* v_r_156_; 
v_res_155_ = lp_TensorEngine_TensorEngine_Rules_decEqExpPairV___lam__0(v_a_153_, v_b_154_);
v_r_156_ = lean_box(v_res_155_);
return v_r_156_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqExpPairV___lam__1(lean_object* v___f_157_, lean_object* v_a_158_, lean_object* v_b_159_){
_start:
{
uint8_t v___x_160_; 
v___x_160_ = l_instDecidableEqList___redArg(v___f_157_, v_a_158_, v_b_159_);
return v___x_160_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqExpPairV___lam__1___boxed(lean_object* v___f_161_, lean_object* v_a_162_, lean_object* v_b_163_){
_start:
{
uint8_t v_res_164_; lean_object* v_r_165_; 
v_res_164_ = lp_TensorEngine_TensorEngine_Rules_decEqExpPairV___lam__1(v___f_161_, v_a_162_, v_b_163_);
v_r_165_ = lean_box(v_res_164_);
return v_r_165_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqExpPairV(lean_object* v_a_169_, lean_object* v_b_170_){
_start:
{
lean_object* v___f_171_; uint8_t v___x_172_; 
v___f_171_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_decEqExpPairV___closed__1));
v___x_172_ = l_instDecidableEqProd___redArg(v___f_171_, v___f_171_, v_a_169_, v_b_170_);
return v___x_172_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqExpPairV___boxed(lean_object* v_a_173_, lean_object* v_b_174_){
_start:
{
uint8_t v_res_175_; lean_object* v_r_176_; 
v_res_175_ = lp_TensorEngine_TensorEngine_Rules_decEqExpPairV(v_a_173_, v_b_174_);
v_r_176_ = lean_box(v_res_175_);
return v_r_176_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_decEqViolated___closed__1(void){
_start:
{
lean_object* v___x_179_; lean_object* v___x_180_; 
v___x_179_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_decEqExpPairV___boxed), 2, 0);
v___x_180_ = lean_alloc_closure((void*)(l_instDecidableEqList___boxed), 4, 2);
lean_closure_set(v___x_180_, 0, lean_box(0));
lean_closure_set(v___x_180_, 1, v___x_179_);
return v___x_180_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_decEqViolated___closed__2(void){
_start:
{
lean_object* v___x_181_; lean_object* v___x_182_; lean_object* v___x_183_; 
v___x_181_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_decEqViolated___closed__1, &lp_TensorEngine_TensorEngine_Rules_decEqViolated___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_decEqViolated___closed__1);
v___x_182_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_decEqViolated___closed__0));
v___x_183_ = lean_alloc_closure((void*)(l_instDecidableEqProd___boxed), 6, 4);
lean_closure_set(v___x_183_, 0, lean_box(0));
lean_closure_set(v___x_183_, 1, lean_box(0));
lean_closure_set(v___x_183_, 2, v___x_182_);
lean_closure_set(v___x_183_, 3, v___x_181_);
return v___x_183_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqViolated(lean_object* v_a_184_, lean_object* v_b_185_){
_start:
{
lean_object* v___x_186_; uint8_t v___x_187_; 
v___x_186_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_decEqViolated___closed__2, &lp_TensorEngine_TensorEngine_Rules_decEqViolated___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_decEqViolated___closed__2);
v___x_187_ = l_Option_instDecidableEq___redArg(v___x_186_, v_a_184_, v_b_185_);
return v___x_187_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqViolated___boxed(lean_object* v_a_188_, lean_object* v_b_189_){
_start:
{
uint8_t v_res_190_; lean_object* v_r_191_; 
v_res_190_ = lp_TensorEngine_TensorEngine_Rules_decEqViolated(v_a_188_, v_b_189_);
v_r_191_ = lean_box(v_res_190_);
return v_r_191_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Violated_0__Except_toBool_match__1_splitter___redArg(lean_object* v_x_192_, lean_object* v_h__1_193_, lean_object* v_h__2_194_){
_start:
{
if (lean_obj_tag(v_x_192_) == 0)
{
lean_object* v_a_195_; lean_object* v___x_196_; 
lean_dec(v_h__1_193_);
v_a_195_ = lean_ctor_get(v_x_192_, 0);
lean_inc(v_a_195_);
lean_dec_ref_known(v_x_192_, 1);
v___x_196_ = lean_apply_1(v_h__2_194_, v_a_195_);
return v___x_196_;
}
else
{
lean_object* v_a_197_; lean_object* v___x_198_; 
lean_dec(v_h__2_194_);
v_a_197_ = lean_ctor_get(v_x_192_, 0);
lean_inc(v_a_197_);
lean_dec_ref_known(v_x_192_, 1);
v___x_198_ = lean_apply_1(v_h__1_193_, v_a_197_);
return v___x_198_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Violated_0__Except_toBool_match__1_splitter(lean_object* v_00_u03b5_199_, lean_object* v_00_u03b1_200_, lean_object* v_motive_201_, lean_object* v_x_202_, lean_object* v_h__1_203_, lean_object* v_h__2_204_){
_start:
{
if (lean_obj_tag(v_x_202_) == 0)
{
lean_object* v_a_205_; lean_object* v___x_206_; 
lean_dec(v_h__1_203_);
v_a_205_ = lean_ctor_get(v_x_202_, 0);
lean_inc(v_a_205_);
lean_dec_ref_known(v_x_202_, 1);
v___x_206_ = lean_apply_1(v_h__2_204_, v_a_205_);
return v___x_206_;
}
else
{
lean_object* v_a_207_; lean_object* v___x_208_; 
lean_dec(v_h__2_204_);
v_a_207_ = lean_ctor_get(v_x_202_, 0);
lean_inc(v_a_207_);
lean_dec_ref_known(v_x_202_, 1);
v___x_208_ = lean_apply_1(v_h__1_203_, v_a_207_);
return v___x_208_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Lower(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Sizes(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Violated(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Lower(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Sizes(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Rules_violatedResidual = _init_lp_TensorEngine_TensorEngine_Rules_violatedResidual();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_violatedResidual);
lp_TensorEngine_TensorEngine_Rules_violatedCtx = _init_lp_TensorEngine_TensorEngine_Rules_violatedCtx();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_violatedCtx);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
