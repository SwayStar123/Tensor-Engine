// Lean compiler output
// Module: PrimCheck.Attention
// Imports: public import Init public meta import Init public import PrimCheck.Parse public import TensorEngine.Ops.Attention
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
double lean_float_mul(double, double);
double lean_float_of_nat(lean_object*);
lean_object* l_List_finRange(lean_object*);
double lean_float_add(double, double);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
uint8_t lean_float_decLe(double, double);
double lean_float_sub(double, double);
double exp(double);
double lean_float_div(double, double);
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
lean_object* lean_string_append(lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_nat(lean_object*);
lean_object* lp_TensorEngine_PrimCheck_matrix(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_flatten(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_float(lean_object*);
lean_object* lp_TensorEngine_PrimCheck_mainWith(lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00run_spec__0___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00run_spec__0___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0_spec__1(lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0_spec__1___boxed(lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0___closed__0;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00run_spec__0___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00run_spec__0___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00run_spec__1___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00run_spec__1___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00run_spec__1___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00run_spec__1___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5_spec__8_spec__9_spec__10___redArg(lean_object*, lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5_spec__8_spec__9_spec__10___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5_spec__8_spec__9(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5_spec__8_spec__9___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5_spec__8(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5_spec__8___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00run_spec__3___redArg___lam__0(lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00run_spec__3___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00run_spec__3___redArg(lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00run_spec__3___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__3(lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00run_spec__4___redArg___lam__0(lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00run_spec__4___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00run_spec__4___redArg(lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00run_spec__4___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__4(lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__4___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_run___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "contractBackA"};
static const lean_object* lp_TensorEngine_run___closed__0 = (const lean_object*)&lp_TensorEngine_run___closed__0_value;
static const lean_string_object lp_TensorEngine_run___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "contractBackB"};
static const lean_object* lp_TensorEngine_run___closed__1 = (const lean_object*)&lp_TensorEngine_run___closed__1_value;
static const lean_string_object lp_TensorEngine_run___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "softmaxBack"};
static const lean_object* lp_TensorEngine_run___closed__2 = (const lean_object*)&lp_TensorEngine_run___closed__2_value;
static const lean_string_object lp_TensorEngine_run___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "attendBackP"};
static const lean_object* lp_TensorEngine_run___closed__3 = (const lean_object*)&lp_TensorEngine_run___closed__3_value;
static const lean_string_object lp_TensorEngine_run___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "attendBackV"};
static const lean_object* lp_TensorEngine_run___closed__4 = (const lean_object*)&lp_TensorEngine_run___closed__4_value;
static const lean_string_object lp_TensorEngine_run___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "unknown op '"};
static const lean_object* lp_TensorEngine_run___closed__5 = (const lean_object*)&lp_TensorEngine_run___closed__5_value;
static const lean_string_object lp_TensorEngine_run___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "'"};
static const lean_object* lp_TensorEngine_run___closed__6 = (const lean_object*)&lp_TensorEngine_run___closed__6_value;
LEAN_EXPORT lean_object* lp_TensorEngine_run(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00run_spec__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00run_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00run_spec__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00run_spec__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00run_spec__3(lean_object*, lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00run_spec__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00run_spec__4(lean_object*, lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00run_spec__4___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5_spec__8_spec__9_spec__10(lean_object*, lean_object*, lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5_spec__8_spec__9_spec__10___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_main___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_run___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_main___closed__0 = (const lean_object*)&lp_TensorEngine_main___closed__0_value;
LEAN_EXPORT lean_object* _lean_main();
LEAN_EXPORT lean_object* lp_TensorEngine_main___boxed(lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00run_spec__0___redArg___lam__0(lean_object* v_g_1_, lean_object* v_c_2_, lean_object* v_p_3_, lean_object* v_k_4_, lean_object* v_q_5_){
_start:
{
lean_object* v___x_6_; lean_object* v___x_7_; double v___x_8_; double v___x_9_; double v___x_10_; 
lean_inc(v_q_5_);
v___x_6_ = lean_apply_2(v_g_1_, v_q_5_, v_c_2_);
v___x_7_ = lean_apply_2(v_p_3_, v_q_5_, v_k_4_);
v___x_8_ = lean_unbox_float(v___x_6_);
lean_dec_ref(v___x_6_);
v___x_9_ = lean_unbox_float(v___x_7_);
lean_dec_ref(v___x_7_);
v___x_10_ = lean_float_mul(v___x_8_, v___x_9_);
return v___x_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00run_spec__0___redArg___lam__0___boxed(lean_object* v_g_11_, lean_object* v_c_12_, lean_object* v_p_13_, lean_object* v_k_14_, lean_object* v_q_15_){
_start:
{
double v_res_16_; lean_object* v_r_17_; 
v_res_16_ = lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00run_spec__0___redArg___lam__0(v_g_11_, v_c_12_, v_p_13_, v_k_14_, v_q_15_);
v_r_17_ = lean_box_float(v_res_16_);
return v_r_17_;
}
}
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0_spec__1(lean_object* v_f_18_, double v_x_19_, lean_object* v_x_20_){
_start:
{
if (lean_obj_tag(v_x_20_) == 0)
{
lean_dec_ref(v_f_18_);
return v_x_19_;
}
else
{
lean_object* v_head_21_; lean_object* v_tail_22_; lean_object* v___x_23_; double v___x_24_; double v___x_25_; 
v_head_21_ = lean_ctor_get(v_x_20_, 0);
lean_inc(v_head_21_);
v_tail_22_ = lean_ctor_get(v_x_20_, 1);
lean_inc(v_tail_22_);
lean_dec_ref_known(v_x_20_, 2);
lean_inc_ref(v_f_18_);
v___x_23_ = lean_apply_1(v_f_18_, v_head_21_);
v___x_24_ = lean_unbox_float(v___x_23_);
lean_dec_ref(v___x_23_);
v___x_25_ = lean_float_add(v_x_19_, v___x_24_);
v_x_19_ = v___x_25_;
v_x_20_ = v_tail_22_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0_spec__1___boxed(lean_object* v_f_27_, lean_object* v_x_28_, lean_object* v_x_29_){
_start:
{
double v_x_5120__boxed_30_; double v_res_31_; lean_object* v_r_32_; 
v_x_5120__boxed_30_ = lean_unbox_float(v_x_28_);
lean_dec_ref(v_x_28_);
v_res_31_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0_spec__1(v_f_27_, v_x_5120__boxed_30_, v_x_29_);
v_r_32_ = lean_box_float(v_res_31_);
return v_r_32_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0___closed__0(void){
_start:
{
lean_object* v___x_33_; double v___x_34_; 
v___x_33_ = lean_unsigned_to_nat(0u);
v___x_34_ = lean_float_of_nat(v___x_33_);
return v___x_34_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0(lean_object* v_n_35_, lean_object* v_f_36_){
_start:
{
double v___x_37_; lean_object* v___x_38_; double v___x_39_; 
v___x_37_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0___closed__0, &lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0___closed__0);
v___x_38_ = l_List_finRange(v_n_35_);
v___x_39_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0_spec__1(v_f_36_, v___x_37_, v___x_38_);
return v___x_39_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0___boxed(lean_object* v_n_40_, lean_object* v_f_41_){
_start:
{
double v_res_42_; lean_object* v_r_43_; 
v_res_42_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0(v_n_40_, v_f_41_);
v_r_43_ = lean_box_float(v_res_42_);
return v_r_43_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00run_spec__0___redArg(lean_object* v_Tq_44_, lean_object* v_p_45_, lean_object* v_g_46_, lean_object* v_k_47_, lean_object* v_c_48_){
_start:
{
lean_object* v___f_49_; double v___x_50_; 
v___f_49_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00run_spec__0___redArg___lam__0___boxed), 5, 4);
lean_closure_set(v___f_49_, 0, v_g_46_);
lean_closure_set(v___f_49_, 1, v_c_48_);
lean_closure_set(v___f_49_, 2, v_p_45_);
lean_closure_set(v___f_49_, 3, v_k_47_);
v___x_50_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0(v_Tq_44_, v___f_49_);
return v___x_50_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00run_spec__0___redArg___boxed(lean_object* v_Tq_51_, lean_object* v_p_52_, lean_object* v_g_53_, lean_object* v_k_54_, lean_object* v_c_55_){
_start:
{
double v_res_56_; lean_object* v_r_57_; 
v_res_56_ = lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00run_spec__0___redArg(v_Tq_51_, v_p_52_, v_g_53_, v_k_54_, v_c_55_);
v_r_57_ = lean_box_float(v_res_56_);
return v_r_57_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__0(lean_object* v_fst_58_, lean_object* v_fst_59_, lean_object* v_fst_60_, lean_object* v___y_61_, lean_object* v___y_62_){
_start:
{
double v___x_63_; 
v___x_63_ = lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00run_spec__0___redArg(v_fst_58_, v_fst_59_, v_fst_60_, v___y_61_, v___y_62_);
return v___x_63_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__0___boxed(lean_object* v_fst_64_, lean_object* v_fst_65_, lean_object* v_fst_66_, lean_object* v___y_67_, lean_object* v___y_68_){
_start:
{
double v_res_69_; lean_object* v_r_70_; 
v_res_69_ = lp_TensorEngine_run___lam__0(v_fst_64_, v_fst_65_, v_fst_66_, v___y_67_, v___y_68_);
v_r_70_ = lean_box_float(v_res_69_);
return v_r_70_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00run_spec__1___redArg___lam__0(lean_object* v_g_71_, lean_object* v_q_72_, lean_object* v_v_73_, lean_object* v_k_74_, lean_object* v_c_75_){
_start:
{
lean_object* v___x_76_; lean_object* v___x_77_; double v___x_78_; double v___x_79_; double v___x_80_; 
lean_inc(v_c_75_);
v___x_76_ = lean_apply_2(v_g_71_, v_q_72_, v_c_75_);
v___x_77_ = lean_apply_2(v_v_73_, v_k_74_, v_c_75_);
v___x_78_ = lean_unbox_float(v___x_76_);
lean_dec_ref(v___x_76_);
v___x_79_ = lean_unbox_float(v___x_77_);
lean_dec_ref(v___x_77_);
v___x_80_ = lean_float_mul(v___x_78_, v___x_79_);
return v___x_80_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00run_spec__1___redArg___lam__0___boxed(lean_object* v_g_81_, lean_object* v_q_82_, lean_object* v_v_83_, lean_object* v_k_84_, lean_object* v_c_85_){
_start:
{
double v_res_86_; lean_object* v_r_87_; 
v_res_86_ = lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00run_spec__1___redArg___lam__0(v_g_81_, v_q_82_, v_v_83_, v_k_84_, v_c_85_);
v_r_87_ = lean_box_float(v_res_86_);
return v_r_87_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00run_spec__1___redArg(lean_object* v_d_88_, lean_object* v_g_89_, lean_object* v_v_90_, lean_object* v_q_91_, lean_object* v_k_92_){
_start:
{
lean_object* v___f_93_; double v___x_94_; 
v___f_93_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00run_spec__1___redArg___lam__0___boxed), 5, 4);
lean_closure_set(v___f_93_, 0, v_g_89_);
lean_closure_set(v___f_93_, 1, v_q_91_);
lean_closure_set(v___f_93_, 2, v_v_90_);
lean_closure_set(v___f_93_, 3, v_k_92_);
v___x_94_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0(v_d_88_, v___f_93_);
return v___x_94_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00run_spec__1___redArg___boxed(lean_object* v_d_95_, lean_object* v_g_96_, lean_object* v_v_97_, lean_object* v_q_98_, lean_object* v_k_99_){
_start:
{
double v_res_100_; lean_object* v_r_101_; 
v_res_100_ = lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00run_spec__1___redArg(v_d_95_, v_g_96_, v_v_97_, v_q_98_, v_k_99_);
v_r_101_ = lean_box_float(v_res_100_);
return v_r_101_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__1(lean_object* v_fst_102_, lean_object* v_fst_103_, lean_object* v_fst_104_, lean_object* v___y_105_, lean_object* v___y_106_){
_start:
{
double v___x_107_; 
v___x_107_ = lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00run_spec__1___redArg(v_fst_102_, v_fst_103_, v_fst_104_, v___y_105_, v___y_106_);
return v___x_107_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__1___boxed(lean_object* v_fst_108_, lean_object* v_fst_109_, lean_object* v_fst_110_, lean_object* v___y_111_, lean_object* v___y_112_){
_start:
{
double v_res_113_; lean_object* v_r_114_; 
v_res_113_ = lp_TensorEngine_run___lam__1(v_fst_108_, v_fst_109_, v_fst_110_, v___y_111_, v___y_112_);
v_r_114_ = lean_box_float(v_res_113_);
return v_r_114_;
}
}
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5_spec__8_spec__9_spec__10___redArg(lean_object* v_q_115_, lean_object* v_s_116_, double v_x_117_, lean_object* v_x_118_){
_start:
{
if (lean_obj_tag(v_x_118_) == 0)
{
lean_dec_ref(v_s_116_);
return v_x_117_;
}
else
{
lean_object* v_head_119_; lean_object* v_tail_120_; uint8_t v___x_121_; 
v_head_119_ = lean_ctor_get(v_x_118_, 0);
lean_inc(v_head_119_);
v_tail_120_ = lean_ctor_get(v_x_118_, 1);
lean_inc(v_tail_120_);
lean_dec_ref_known(v_x_118_, 2);
v___x_121_ = lean_nat_dec_le(v_head_119_, v_q_115_);
if (v___x_121_ == 0)
{
lean_dec(v_head_119_);
v_x_118_ = v_tail_120_;
goto _start;
}
else
{
lean_object* v___x_123_; double v___x_124_; uint8_t v___x_125_; 
lean_inc_ref(v_s_116_);
v___x_123_ = lean_apply_1(v_s_116_, v_head_119_);
v___x_124_ = lean_unbox_float(v___x_123_);
v___x_125_ = lean_float_decLe(v_x_117_, v___x_124_);
if (v___x_125_ == 0)
{
lean_dec_ref(v___x_123_);
v_x_118_ = v_tail_120_;
goto _start;
}
else
{
double v___x_127_; 
v___x_127_ = lean_unbox_float(v___x_123_);
lean_dec_ref(v___x_123_);
v_x_117_ = v___x_127_;
v_x_118_ = v_tail_120_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5_spec__8_spec__9_spec__10___redArg___boxed(lean_object* v_q_129_, lean_object* v_s_130_, lean_object* v_x_131_, lean_object* v_x_132_){
_start:
{
double v_x_5202__boxed_133_; double v_res_134_; lean_object* v_r_135_; 
v_x_5202__boxed_133_ = lean_unbox_float(v_x_131_);
lean_dec_ref(v_x_131_);
v_res_134_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5_spec__8_spec__9_spec__10___redArg(v_q_129_, v_s_130_, v_x_5202__boxed_133_, v_x_132_);
lean_dec(v_q_129_);
v_r_135_ = lean_box_float(v_res_134_);
return v_r_135_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5_spec__8_spec__9(lean_object* v_T_136_, lean_object* v_q_137_, lean_object* v_s_138_){
_start:
{
lean_object* v___x_139_; lean_object* v___x_140_; double v___x_141_; double v___x_142_; 
lean_inc_ref(v_s_138_);
lean_inc(v_q_137_);
v___x_139_ = lean_apply_1(v_s_138_, v_q_137_);
v___x_140_ = l_List_finRange(v_T_136_);
v___x_141_ = lean_unbox_float(v___x_139_);
lean_dec_ref(v___x_139_);
v___x_142_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5_spec__8_spec__9_spec__10___redArg(v_q_137_, v_s_138_, v___x_141_, v___x_140_);
lean_dec(v_q_137_);
return v___x_142_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5_spec__8_spec__9___boxed(lean_object* v_T_143_, lean_object* v_q_144_, lean_object* v_s_145_){
_start:
{
double v_res_146_; lean_object* v_r_147_; 
v_res_146_ = lp_TensorEngine_TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5_spec__8_spec__9(v_T_143_, v_q_144_, v_s_145_);
v_r_147_ = lean_box_float(v_res_146_);
return v_r_147_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5_spec__8(lean_object* v_T_148_, lean_object* v_q_149_, lean_object* v_s_150_, lean_object* v_k_151_){
_start:
{
uint8_t v___x_152_; 
v___x_152_ = lean_nat_dec_le(v_k_151_, v_q_149_);
if (v___x_152_ == 0)
{
double v___x_153_; 
lean_dec(v_k_151_);
lean_dec_ref(v_s_150_);
lean_dec(v_q_149_);
lean_dec(v_T_148_);
v___x_153_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0___closed__0, &lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0___closed__0);
return v___x_153_;
}
else
{
lean_object* v___x_154_; double v___x_155_; double v___x_156_; double v___x_157_; double v___x_158_; 
lean_inc_ref(v_s_150_);
v___x_154_ = lean_apply_1(v_s_150_, v_k_151_);
v___x_155_ = lp_TensorEngine_TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5_spec__8_spec__9(v_T_148_, v_q_149_, v_s_150_);
v___x_156_ = lean_unbox_float(v___x_154_);
lean_dec_ref(v___x_154_);
v___x_157_ = lean_float_sub(v___x_156_, v___x_155_);
v___x_158_ = exp(v___x_157_);
return v___x_158_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5_spec__8___boxed(lean_object* v_T_159_, lean_object* v_q_160_, lean_object* v_s_161_, lean_object* v_k_162_){
_start:
{
double v_res_163_; lean_object* v_r_164_; 
v_res_163_ = lp_TensorEngine_TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5_spec__8(v_T_159_, v_q_160_, v_s_161_, v_k_162_);
v_r_164_ = lean_box_float(v_res_163_);
return v_r_164_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5___lam__0(lean_object* v_T_165_, lean_object* v_q_166_, lean_object* v_s_167_, lean_object* v___y_168_){
_start:
{
double v___x_169_; 
v___x_169_ = lp_TensorEngine_TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5_spec__8(v_T_165_, v_q_166_, v_s_167_, v___y_168_);
return v___x_169_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5___lam__0___boxed(lean_object* v_T_170_, lean_object* v_q_171_, lean_object* v_s_172_, lean_object* v___y_173_){
_start:
{
double v_res_174_; lean_object* v_r_175_; 
v_res_174_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5___lam__0(v_T_170_, v_q_171_, v_s_172_, v___y_173_);
v_r_175_ = lean_box_float(v_res_174_);
return v_r_175_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5(lean_object* v_T_176_, lean_object* v_q_177_, lean_object* v_s_178_, lean_object* v_k_179_){
_start:
{
lean_object* v___f_180_; double v___x_181_; double v___x_182_; double v___x_183_; 
lean_inc_ref(v_s_178_);
lean_inc(v_q_177_);
lean_inc_n(v_T_176_, 2);
v___f_180_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5___lam__0___boxed), 4, 3);
lean_closure_set(v___f_180_, 0, v_T_176_);
lean_closure_set(v___f_180_, 1, v_q_177_);
lean_closure_set(v___f_180_, 2, v_s_178_);
v___x_181_ = lp_TensorEngine_TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5_spec__8(v_T_176_, v_q_177_, v_s_178_, v_k_179_);
v___x_182_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0(v_T_176_, v___f_180_);
v___x_183_ = lean_float_div(v___x_181_, v___x_182_);
return v___x_183_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5___boxed(lean_object* v_T_184_, lean_object* v_q_185_, lean_object* v_s_186_, lean_object* v_k_187_){
_start:
{
double v_res_188_; lean_object* v_r_189_; 
v_res_188_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5(v_T_184_, v_q_185_, v_s_186_, v_k_187_);
v_r_189_ = lean_box_float(v_res_188_);
return v_r_189_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3___lam__0(lean_object* v_dP_190_, lean_object* v_T_191_, lean_object* v_q_192_, lean_object* v_s_193_, lean_object* v_j_194_){
_start:
{
lean_object* v___x_195_; double v___x_196_; double v___x_197_; double v___x_198_; 
lean_inc(v_j_194_);
v___x_195_ = lean_apply_1(v_dP_190_, v_j_194_);
v___x_196_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5(v_T_191_, v_q_192_, v_s_193_, v_j_194_);
v___x_197_ = lean_unbox_float(v___x_195_);
lean_dec_ref(v___x_195_);
v___x_198_ = lean_float_mul(v___x_197_, v___x_196_);
return v___x_198_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3___lam__0___boxed(lean_object* v_dP_199_, lean_object* v_T_200_, lean_object* v_q_201_, lean_object* v_s_202_, lean_object* v_j_203_){
_start:
{
double v_res_204_; lean_object* v_r_205_; 
v_res_204_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3___lam__0(v_dP_199_, v_T_200_, v_q_201_, v_s_202_, v_j_203_);
v_r_205_ = lean_box_float(v_res_204_);
return v_r_205_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3(lean_object* v_T_206_, lean_object* v_q_207_, lean_object* v_s_208_, lean_object* v_dP_209_, lean_object* v_k_210_){
_start:
{
lean_object* v___f_211_; double v___x_212_; lean_object* v___x_213_; double v___x_214_; double v___x_215_; double v___x_216_; double v___x_217_; 
lean_inc_ref(v_s_208_);
lean_inc(v_q_207_);
lean_inc_n(v_T_206_, 2);
lean_inc_ref(v_dP_209_);
v___f_211_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3___lam__0___boxed), 5, 4);
lean_closure_set(v___f_211_, 0, v_dP_209_);
lean_closure_set(v___f_211_, 1, v_T_206_);
lean_closure_set(v___f_211_, 2, v_q_207_);
lean_closure_set(v___f_211_, 3, v_s_208_);
lean_inc(v_k_210_);
v___x_212_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5(v_T_206_, v_q_207_, v_s_208_, v_k_210_);
v___x_213_ = lean_apply_1(v_dP_209_, v_k_210_);
v___x_214_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0(v_T_206_, v___f_211_);
v___x_215_ = lean_unbox_float(v___x_213_);
lean_dec_ref(v___x_213_);
v___x_216_ = lean_float_sub(v___x_215_, v___x_214_);
v___x_217_ = lean_float_mul(v___x_212_, v___x_216_);
return v___x_217_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3___boxed(lean_object* v_T_218_, lean_object* v_q_219_, lean_object* v_s_220_, lean_object* v_dP_221_, lean_object* v_k_222_){
_start:
{
double v_res_223_; lean_object* v_r_224_; 
v_res_223_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3(v_T_218_, v_q_219_, v_s_220_, v_dP_221_, v_k_222_);
v_r_224_ = lean_box_float(v_res_223_);
return v_r_224_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2(lean_object* v_T_225_, lean_object* v_s_226_, lean_object* v_dP_227_, lean_object* v_q_228_, lean_object* v_a_229_){
_start:
{
lean_object* v___x_230_; lean_object* v___x_231_; double v___x_232_; 
lean_inc_n(v_q_228_, 2);
v___x_230_ = lean_apply_1(v_s_226_, v_q_228_);
v___x_231_ = lean_apply_1(v_dP_227_, v_q_228_);
v___x_232_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3(v_T_225_, v_q_228_, v___x_230_, v___x_231_, v_a_229_);
return v___x_232_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2___boxed(lean_object* v_T_233_, lean_object* v_s_234_, lean_object* v_dP_235_, lean_object* v_q_236_, lean_object* v_a_237_){
_start:
{
double v_res_238_; lean_object* v_r_239_; 
v_res_238_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2(v_T_233_, v_s_234_, v_dP_235_, v_q_236_, v_a_237_);
v_r_239_ = lean_box_float(v_res_238_);
return v_r_239_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__2(lean_object* v_fst_240_, lean_object* v_fst_241_, lean_object* v_fst_242_, lean_object* v___y_243_, lean_object* v___y_244_){
_start:
{
double v___x_245_; 
v___x_245_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2(v_fst_240_, v_fst_241_, v_fst_242_, v___y_243_, v___y_244_);
return v___x_245_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__2___boxed(lean_object* v_fst_246_, lean_object* v_fst_247_, lean_object* v_fst_248_, lean_object* v___y_249_, lean_object* v___y_250_){
_start:
{
double v_res_251_; lean_object* v_r_252_; 
v_res_251_ = lp_TensorEngine_run___lam__2(v_fst_246_, v_fst_247_, v_fst_248_, v___y_249_, v___y_250_);
v_r_252_ = lean_box_float(v_res_251_);
return v_r_252_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00run_spec__3___redArg___lam__0(lean_object* v_dS_253_, lean_object* v_k_254_, double v_factor_255_, lean_object* v_a_256_, lean_object* v_c_257_, lean_object* v_q_258_){
_start:
{
lean_object* v___x_259_; double v___x_260_; double v___x_261_; lean_object* v___x_262_; double v___x_263_; double v___x_264_; 
lean_inc(v_q_258_);
v___x_259_ = lean_apply_2(v_dS_253_, v_q_258_, v_k_254_);
v___x_260_ = lean_unbox_float(v___x_259_);
lean_dec_ref(v___x_259_);
v___x_261_ = lean_float_mul(v___x_260_, v_factor_255_);
v___x_262_ = lean_apply_2(v_a_256_, v_q_258_, v_c_257_);
v___x_263_ = lean_unbox_float(v___x_262_);
lean_dec_ref(v___x_262_);
v___x_264_ = lean_float_mul(v___x_261_, v___x_263_);
return v___x_264_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00run_spec__3___redArg___lam__0___boxed(lean_object* v_dS_265_, lean_object* v_k_266_, lean_object* v_factor_267_, lean_object* v_a_268_, lean_object* v_c_269_, lean_object* v_q_270_){
_start:
{
double v_factor_boxed_271_; double v_res_272_; lean_object* v_r_273_; 
v_factor_boxed_271_ = lean_unbox_float(v_factor_267_);
lean_dec_ref(v_factor_267_);
v_res_272_ = lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00run_spec__3___redArg___lam__0(v_dS_265_, v_k_266_, v_factor_boxed_271_, v_a_268_, v_c_269_, v_q_270_);
v_r_273_ = lean_box_float(v_res_272_);
return v_r_273_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00run_spec__3___redArg(lean_object* v_Tq_274_, double v_factor_275_, lean_object* v_dS_276_, lean_object* v_a_277_, lean_object* v_k_278_, lean_object* v_c_279_){
_start:
{
lean_object* v___x_280_; lean_object* v___f_281_; double v___x_282_; 
v___x_280_ = lean_box_float(v_factor_275_);
v___f_281_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00run_spec__3___redArg___lam__0___boxed), 6, 5);
lean_closure_set(v___f_281_, 0, v_dS_276_);
lean_closure_set(v___f_281_, 1, v_k_278_);
lean_closure_set(v___f_281_, 2, v___x_280_);
lean_closure_set(v___f_281_, 3, v_a_277_);
lean_closure_set(v___f_281_, 4, v_c_279_);
v___x_282_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0(v_Tq_274_, v___f_281_);
return v___x_282_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00run_spec__3___redArg___boxed(lean_object* v_Tq_283_, lean_object* v_factor_284_, lean_object* v_dS_285_, lean_object* v_a_286_, lean_object* v_k_287_, lean_object* v_c_288_){
_start:
{
double v_factor_boxed_289_; double v_res_290_; lean_object* v_r_291_; 
v_factor_boxed_289_ = lean_unbox_float(v_factor_284_);
lean_dec_ref(v_factor_284_);
v_res_290_ = lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00run_spec__3___redArg(v_Tq_283_, v_factor_boxed_289_, v_dS_285_, v_a_286_, v_k_287_, v_c_288_);
v_r_291_ = lean_box_float(v_res_290_);
return v_r_291_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__3(lean_object* v_fst_292_, double v_fst_293_, lean_object* v_fst_294_, lean_object* v_fst_295_, lean_object* v___y_296_, lean_object* v___y_297_){
_start:
{
double v___x_298_; 
v___x_298_ = lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00run_spec__3___redArg(v_fst_292_, v_fst_293_, v_fst_294_, v_fst_295_, v___y_296_, v___y_297_);
return v___x_298_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__3___boxed(lean_object* v_fst_299_, lean_object* v_fst_300_, lean_object* v_fst_301_, lean_object* v_fst_302_, lean_object* v___y_303_, lean_object* v___y_304_){
_start:
{
double v_fst_5333__boxed_305_; double v_res_306_; lean_object* v_r_307_; 
v_fst_5333__boxed_305_ = lean_unbox_float(v_fst_300_);
lean_dec_ref(v_fst_300_);
v_res_306_ = lp_TensorEngine_run___lam__3(v_fst_299_, v_fst_5333__boxed_305_, v_fst_301_, v_fst_302_, v___y_303_, v___y_304_);
v_r_307_ = lean_box_float(v_res_306_);
return v_r_307_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00run_spec__4___redArg___lam__0(lean_object* v_dS_308_, lean_object* v_q_309_, double v_factor_310_, lean_object* v_b_311_, lean_object* v_c_312_, lean_object* v_k_313_){
_start:
{
lean_object* v___x_314_; double v___x_315_; double v___x_316_; lean_object* v___x_317_; double v___x_318_; double v___x_319_; 
lean_inc(v_k_313_);
v___x_314_ = lean_apply_2(v_dS_308_, v_q_309_, v_k_313_);
v___x_315_ = lean_unbox_float(v___x_314_);
lean_dec_ref(v___x_314_);
v___x_316_ = lean_float_mul(v___x_315_, v_factor_310_);
v___x_317_ = lean_apply_2(v_b_311_, v_k_313_, v_c_312_);
v___x_318_ = lean_unbox_float(v___x_317_);
lean_dec_ref(v___x_317_);
v___x_319_ = lean_float_mul(v___x_316_, v___x_318_);
return v___x_319_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00run_spec__4___redArg___lam__0___boxed(lean_object* v_dS_320_, lean_object* v_q_321_, lean_object* v_factor_322_, lean_object* v_b_323_, lean_object* v_c_324_, lean_object* v_k_325_){
_start:
{
double v_factor_boxed_326_; double v_res_327_; lean_object* v_r_328_; 
v_factor_boxed_326_ = lean_unbox_float(v_factor_322_);
lean_dec_ref(v_factor_322_);
v_res_327_ = lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00run_spec__4___redArg___lam__0(v_dS_320_, v_q_321_, v_factor_boxed_326_, v_b_323_, v_c_324_, v_k_325_);
v_r_328_ = lean_box_float(v_res_327_);
return v_r_328_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00run_spec__4___redArg(lean_object* v_Tk_329_, double v_factor_330_, lean_object* v_dS_331_, lean_object* v_b_332_, lean_object* v_q_333_, lean_object* v_c_334_){
_start:
{
lean_object* v___x_335_; lean_object* v___f_336_; double v___x_337_; 
v___x_335_ = lean_box_float(v_factor_330_);
v___f_336_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00run_spec__4___redArg___lam__0___boxed), 6, 5);
lean_closure_set(v___f_336_, 0, v_dS_331_);
lean_closure_set(v___f_336_, 1, v_q_333_);
lean_closure_set(v___f_336_, 2, v___x_335_);
lean_closure_set(v___f_336_, 3, v_b_332_);
lean_closure_set(v___f_336_, 4, v_c_334_);
v___x_337_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackV___at___00run_spec__0_spec__0(v_Tk_329_, v___f_336_);
return v___x_337_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00run_spec__4___redArg___boxed(lean_object* v_Tk_338_, lean_object* v_factor_339_, lean_object* v_dS_340_, lean_object* v_b_341_, lean_object* v_q_342_, lean_object* v_c_343_){
_start:
{
double v_factor_boxed_344_; double v_res_345_; lean_object* v_r_346_; 
v_factor_boxed_344_ = lean_unbox_float(v_factor_339_);
lean_dec_ref(v_factor_339_);
v_res_345_ = lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00run_spec__4___redArg(v_Tk_338_, v_factor_boxed_344_, v_dS_340_, v_b_341_, v_q_342_, v_c_343_);
v_r_346_ = lean_box_float(v_res_345_);
return v_r_346_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__4(lean_object* v_fst_347_, double v_fst_348_, lean_object* v_fst_349_, lean_object* v_fst_350_, lean_object* v___y_351_, lean_object* v___y_352_){
_start:
{
double v___x_353_; 
v___x_353_ = lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00run_spec__4___redArg(v_fst_347_, v_fst_348_, v_fst_349_, v_fst_350_, v___y_351_, v___y_352_);
return v___x_353_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__4___boxed(lean_object* v_fst_354_, lean_object* v_fst_355_, lean_object* v_fst_356_, lean_object* v_fst_357_, lean_object* v___y_358_, lean_object* v___y_359_){
_start:
{
double v_fst_5371__boxed_360_; double v_res_361_; lean_object* v_r_362_; 
v_fst_5371__boxed_360_ = lean_unbox_float(v_fst_355_);
lean_dec_ref(v_fst_355_);
v_res_361_ = lp_TensorEngine_run___lam__4(v_fst_354_, v_fst_5371__boxed_360_, v_fst_356_, v_fst_357_, v___y_358_, v___y_359_);
v_r_362_ = lean_box_float(v_res_361_);
return v_r_362_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run(lean_object* v_x_370_, lean_object* v_a_371_){
_start:
{
lean_object* v___x_372_; uint8_t v___x_373_; 
v___x_372_ = ((lean_object*)(lp_TensorEngine_run___closed__0));
v___x_373_ = lean_string_dec_eq(v_x_370_, v___x_372_);
if (v___x_373_ == 0)
{
lean_object* v___x_374_; uint8_t v___x_375_; 
v___x_374_ = ((lean_object*)(lp_TensorEngine_run___closed__1));
v___x_375_ = lean_string_dec_eq(v_x_370_, v___x_374_);
if (v___x_375_ == 0)
{
lean_object* v___x_376_; uint8_t v___x_377_; 
v___x_376_ = ((lean_object*)(lp_TensorEngine_run___closed__2));
v___x_377_ = lean_string_dec_eq(v_x_370_, v___x_376_);
if (v___x_377_ == 0)
{
lean_object* v___x_378_; uint8_t v___x_379_; 
v___x_378_ = ((lean_object*)(lp_TensorEngine_run___closed__3));
v___x_379_ = lean_string_dec_eq(v_x_370_, v___x_378_);
if (v___x_379_ == 0)
{
lean_object* v___x_380_; uint8_t v___x_381_; 
v___x_380_ = ((lean_object*)(lp_TensorEngine_run___closed__4));
v___x_381_ = lean_string_dec_eq(v_x_370_, v___x_380_);
if (v___x_381_ == 0)
{
lean_object* v___x_382_; lean_object* v___x_383_; lean_object* v___x_384_; lean_object* v___x_385_; lean_object* v___x_386_; 
lean_dec(v_a_371_);
v___x_382_ = ((lean_object*)(lp_TensorEngine_run___closed__5));
v___x_383_ = lean_string_append(v___x_382_, v_x_370_);
v___x_384_ = ((lean_object*)(lp_TensorEngine_run___closed__6));
v___x_385_ = lean_string_append(v___x_383_, v___x_384_);
v___x_386_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_386_, 0, v___x_385_);
return v___x_386_;
}
else
{
lean_object* v___x_387_; 
v___x_387_ = lp_TensorEngine_PrimCheck_nat(v_a_371_);
if (lean_obj_tag(v___x_387_) == 0)
{
lean_object* v_a_388_; lean_object* v___x_390_; uint8_t v_isShared_391_; uint8_t v_isSharedCheck_395_; 
v_a_388_ = lean_ctor_get(v___x_387_, 0);
v_isSharedCheck_395_ = !lean_is_exclusive(v___x_387_);
if (v_isSharedCheck_395_ == 0)
{
v___x_390_ = v___x_387_;
v_isShared_391_ = v_isSharedCheck_395_;
goto v_resetjp_389_;
}
else
{
lean_inc(v_a_388_);
lean_dec(v___x_387_);
v___x_390_ = lean_box(0);
v_isShared_391_ = v_isSharedCheck_395_;
goto v_resetjp_389_;
}
v_resetjp_389_:
{
lean_object* v___x_393_; 
if (v_isShared_391_ == 0)
{
v___x_393_ = v___x_390_;
goto v_reusejp_392_;
}
else
{
lean_object* v_reuseFailAlloc_394_; 
v_reuseFailAlloc_394_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_394_, 0, v_a_388_);
v___x_393_ = v_reuseFailAlloc_394_;
goto v_reusejp_392_;
}
v_reusejp_392_:
{
return v___x_393_;
}
}
}
else
{
lean_object* v_a_396_; lean_object* v_fst_397_; lean_object* v_snd_398_; lean_object* v___x_399_; 
v_a_396_ = lean_ctor_get(v___x_387_, 0);
lean_inc(v_a_396_);
lean_dec_ref_known(v___x_387_, 1);
v_fst_397_ = lean_ctor_get(v_a_396_, 0);
lean_inc(v_fst_397_);
v_snd_398_ = lean_ctor_get(v_a_396_, 1);
lean_inc(v_snd_398_);
lean_dec(v_a_396_);
v___x_399_ = lp_TensorEngine_PrimCheck_nat(v_snd_398_);
if (lean_obj_tag(v___x_399_) == 0)
{
lean_object* v_a_400_; lean_object* v___x_402_; uint8_t v_isShared_403_; uint8_t v_isSharedCheck_407_; 
lean_dec(v_fst_397_);
v_a_400_ = lean_ctor_get(v___x_399_, 0);
v_isSharedCheck_407_ = !lean_is_exclusive(v___x_399_);
if (v_isSharedCheck_407_ == 0)
{
v___x_402_ = v___x_399_;
v_isShared_403_ = v_isSharedCheck_407_;
goto v_resetjp_401_;
}
else
{
lean_inc(v_a_400_);
lean_dec(v___x_399_);
v___x_402_ = lean_box(0);
v_isShared_403_ = v_isSharedCheck_407_;
goto v_resetjp_401_;
}
v_resetjp_401_:
{
lean_object* v___x_405_; 
if (v_isShared_403_ == 0)
{
v___x_405_ = v___x_402_;
goto v_reusejp_404_;
}
else
{
lean_object* v_reuseFailAlloc_406_; 
v_reuseFailAlloc_406_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_406_, 0, v_a_400_);
v___x_405_ = v_reuseFailAlloc_406_;
goto v_reusejp_404_;
}
v_reusejp_404_:
{
return v___x_405_;
}
}
}
else
{
lean_object* v_a_408_; lean_object* v_fst_409_; lean_object* v_snd_410_; lean_object* v___x_411_; 
v_a_408_ = lean_ctor_get(v___x_399_, 0);
lean_inc(v_a_408_);
lean_dec_ref_known(v___x_399_, 1);
v_fst_409_ = lean_ctor_get(v_a_408_, 0);
lean_inc(v_fst_409_);
v_snd_410_ = lean_ctor_get(v_a_408_, 1);
lean_inc(v_snd_410_);
lean_dec(v_a_408_);
v___x_411_ = lp_TensorEngine_PrimCheck_nat(v_snd_410_);
if (lean_obj_tag(v___x_411_) == 0)
{
lean_object* v_a_412_; lean_object* v___x_414_; uint8_t v_isShared_415_; uint8_t v_isSharedCheck_419_; 
lean_dec(v_fst_409_);
lean_dec(v_fst_397_);
v_a_412_ = lean_ctor_get(v___x_411_, 0);
v_isSharedCheck_419_ = !lean_is_exclusive(v___x_411_);
if (v_isSharedCheck_419_ == 0)
{
v___x_414_ = v___x_411_;
v_isShared_415_ = v_isSharedCheck_419_;
goto v_resetjp_413_;
}
else
{
lean_inc(v_a_412_);
lean_dec(v___x_411_);
v___x_414_ = lean_box(0);
v_isShared_415_ = v_isSharedCheck_419_;
goto v_resetjp_413_;
}
v_resetjp_413_:
{
lean_object* v___x_417_; 
if (v_isShared_415_ == 0)
{
v___x_417_ = v___x_414_;
goto v_reusejp_416_;
}
else
{
lean_object* v_reuseFailAlloc_418_; 
v_reuseFailAlloc_418_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_418_, 0, v_a_412_);
v___x_417_ = v_reuseFailAlloc_418_;
goto v_reusejp_416_;
}
v_reusejp_416_:
{
return v___x_417_;
}
}
}
else
{
lean_object* v_a_420_; lean_object* v_fst_421_; lean_object* v_snd_422_; lean_object* v___x_423_; 
v_a_420_ = lean_ctor_get(v___x_411_, 0);
lean_inc(v_a_420_);
lean_dec_ref_known(v___x_411_, 1);
v_fst_421_ = lean_ctor_get(v_a_420_, 0);
lean_inc(v_fst_421_);
v_snd_422_ = lean_ctor_get(v_a_420_, 1);
lean_inc(v_snd_422_);
lean_dec(v_a_420_);
lean_inc(v_fst_409_);
v___x_423_ = lp_TensorEngine_PrimCheck_matrix(v_fst_397_, v_fst_409_, v_snd_422_);
if (lean_obj_tag(v___x_423_) == 0)
{
lean_object* v_a_424_; lean_object* v___x_426_; uint8_t v_isShared_427_; uint8_t v_isSharedCheck_431_; 
lean_dec(v_fst_421_);
lean_dec(v_fst_409_);
lean_dec(v_fst_397_);
v_a_424_ = lean_ctor_get(v___x_423_, 0);
v_isSharedCheck_431_ = !lean_is_exclusive(v___x_423_);
if (v_isSharedCheck_431_ == 0)
{
v___x_426_ = v___x_423_;
v_isShared_427_ = v_isSharedCheck_431_;
goto v_resetjp_425_;
}
else
{
lean_inc(v_a_424_);
lean_dec(v___x_423_);
v___x_426_ = lean_box(0);
v_isShared_427_ = v_isSharedCheck_431_;
goto v_resetjp_425_;
}
v_resetjp_425_:
{
lean_object* v___x_429_; 
if (v_isShared_427_ == 0)
{
v___x_429_ = v___x_426_;
goto v_reusejp_428_;
}
else
{
lean_object* v_reuseFailAlloc_430_; 
v_reuseFailAlloc_430_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_430_, 0, v_a_424_);
v___x_429_ = v_reuseFailAlloc_430_;
goto v_reusejp_428_;
}
v_reusejp_428_:
{
return v___x_429_;
}
}
}
else
{
lean_object* v_a_432_; lean_object* v_fst_433_; lean_object* v_snd_434_; lean_object* v___x_435_; 
v_a_432_ = lean_ctor_get(v___x_423_, 0);
lean_inc(v_a_432_);
lean_dec_ref_known(v___x_423_, 1);
v_fst_433_ = lean_ctor_get(v_a_432_, 0);
lean_inc(v_fst_433_);
v_snd_434_ = lean_ctor_get(v_a_432_, 1);
lean_inc(v_snd_434_);
lean_dec(v_a_432_);
lean_inc(v_fst_421_);
v___x_435_ = lp_TensorEngine_PrimCheck_matrix(v_fst_397_, v_fst_421_, v_snd_434_);
if (lean_obj_tag(v___x_435_) == 0)
{
lean_object* v_a_436_; lean_object* v___x_438_; uint8_t v_isShared_439_; uint8_t v_isSharedCheck_443_; 
lean_dec(v_fst_433_);
lean_dec(v_fst_421_);
lean_dec(v_fst_409_);
lean_dec(v_fst_397_);
v_a_436_ = lean_ctor_get(v___x_435_, 0);
v_isSharedCheck_443_ = !lean_is_exclusive(v___x_435_);
if (v_isSharedCheck_443_ == 0)
{
v___x_438_ = v___x_435_;
v_isShared_439_ = v_isSharedCheck_443_;
goto v_resetjp_437_;
}
else
{
lean_inc(v_a_436_);
lean_dec(v___x_435_);
v___x_438_ = lean_box(0);
v_isShared_439_ = v_isSharedCheck_443_;
goto v_resetjp_437_;
}
v_resetjp_437_:
{
lean_object* v___x_441_; 
if (v_isShared_439_ == 0)
{
v___x_441_ = v___x_438_;
goto v_reusejp_440_;
}
else
{
lean_object* v_reuseFailAlloc_442_; 
v_reuseFailAlloc_442_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_442_, 0, v_a_436_);
v___x_441_ = v_reuseFailAlloc_442_;
goto v_reusejp_440_;
}
v_reusejp_440_:
{
return v___x_441_;
}
}
}
else
{
lean_object* v_a_444_; lean_object* v___x_446_; uint8_t v_isShared_447_; uint8_t v_isSharedCheck_462_; 
v_a_444_ = lean_ctor_get(v___x_435_, 0);
v_isSharedCheck_462_ = !lean_is_exclusive(v___x_435_);
if (v_isSharedCheck_462_ == 0)
{
v___x_446_ = v___x_435_;
v_isShared_447_ = v_isSharedCheck_462_;
goto v_resetjp_445_;
}
else
{
lean_inc(v_a_444_);
lean_dec(v___x_435_);
v___x_446_ = lean_box(0);
v_isShared_447_ = v_isSharedCheck_462_;
goto v_resetjp_445_;
}
v_resetjp_445_:
{
lean_object* v_fst_448_; lean_object* v_snd_449_; lean_object* v___x_451_; uint8_t v_isShared_452_; uint8_t v_isSharedCheck_461_; 
v_fst_448_ = lean_ctor_get(v_a_444_, 0);
v_snd_449_ = lean_ctor_get(v_a_444_, 1);
v_isSharedCheck_461_ = !lean_is_exclusive(v_a_444_);
if (v_isSharedCheck_461_ == 0)
{
v___x_451_ = v_a_444_;
v_isShared_452_ = v_isSharedCheck_461_;
goto v_resetjp_450_;
}
else
{
lean_inc(v_snd_449_);
lean_inc(v_fst_448_);
lean_dec(v_a_444_);
v___x_451_ = lean_box(0);
v_isShared_452_ = v_isSharedCheck_461_;
goto v_resetjp_450_;
}
v_resetjp_450_:
{
lean_object* v___f_453_; lean_object* v___x_454_; lean_object* v___x_456_; 
v___f_453_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__0___boxed), 5, 3);
lean_closure_set(v___f_453_, 0, v_fst_397_);
lean_closure_set(v___f_453_, 1, v_fst_433_);
lean_closure_set(v___f_453_, 2, v_fst_448_);
v___x_454_ = lp_TensorEngine_PrimCheck_flatten(v_fst_409_, v_fst_421_, v___f_453_);
if (v_isShared_452_ == 0)
{
lean_ctor_set(v___x_451_, 0, v___x_454_);
v___x_456_ = v___x_451_;
goto v_reusejp_455_;
}
else
{
lean_object* v_reuseFailAlloc_460_; 
v_reuseFailAlloc_460_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_460_, 0, v___x_454_);
lean_ctor_set(v_reuseFailAlloc_460_, 1, v_snd_449_);
v___x_456_ = v_reuseFailAlloc_460_;
goto v_reusejp_455_;
}
v_reusejp_455_:
{
lean_object* v___x_458_; 
if (v_isShared_447_ == 0)
{
lean_ctor_set(v___x_446_, 0, v___x_456_);
v___x_458_ = v___x_446_;
goto v_reusejp_457_;
}
else
{
lean_object* v_reuseFailAlloc_459_; 
v_reuseFailAlloc_459_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_459_, 0, v___x_456_);
v___x_458_ = v_reuseFailAlloc_459_;
goto v_reusejp_457_;
}
v_reusejp_457_:
{
return v___x_458_;
}
}
}
}
}
}
}
}
}
}
}
else
{
lean_object* v___x_463_; 
v___x_463_ = lp_TensorEngine_PrimCheck_nat(v_a_371_);
if (lean_obj_tag(v___x_463_) == 0)
{
lean_object* v_a_464_; lean_object* v___x_466_; uint8_t v_isShared_467_; uint8_t v_isSharedCheck_471_; 
v_a_464_ = lean_ctor_get(v___x_463_, 0);
v_isSharedCheck_471_ = !lean_is_exclusive(v___x_463_);
if (v_isSharedCheck_471_ == 0)
{
v___x_466_ = v___x_463_;
v_isShared_467_ = v_isSharedCheck_471_;
goto v_resetjp_465_;
}
else
{
lean_inc(v_a_464_);
lean_dec(v___x_463_);
v___x_466_ = lean_box(0);
v_isShared_467_ = v_isSharedCheck_471_;
goto v_resetjp_465_;
}
v_resetjp_465_:
{
lean_object* v___x_469_; 
if (v_isShared_467_ == 0)
{
v___x_469_ = v___x_466_;
goto v_reusejp_468_;
}
else
{
lean_object* v_reuseFailAlloc_470_; 
v_reuseFailAlloc_470_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_470_, 0, v_a_464_);
v___x_469_ = v_reuseFailAlloc_470_;
goto v_reusejp_468_;
}
v_reusejp_468_:
{
return v___x_469_;
}
}
}
else
{
lean_object* v_a_472_; lean_object* v_fst_473_; lean_object* v_snd_474_; lean_object* v___x_475_; 
v_a_472_ = lean_ctor_get(v___x_463_, 0);
lean_inc(v_a_472_);
lean_dec_ref_known(v___x_463_, 1);
v_fst_473_ = lean_ctor_get(v_a_472_, 0);
lean_inc(v_fst_473_);
v_snd_474_ = lean_ctor_get(v_a_472_, 1);
lean_inc(v_snd_474_);
lean_dec(v_a_472_);
v___x_475_ = lp_TensorEngine_PrimCheck_nat(v_snd_474_);
if (lean_obj_tag(v___x_475_) == 0)
{
lean_object* v_a_476_; lean_object* v___x_478_; uint8_t v_isShared_479_; uint8_t v_isSharedCheck_483_; 
lean_dec(v_fst_473_);
v_a_476_ = lean_ctor_get(v___x_475_, 0);
v_isSharedCheck_483_ = !lean_is_exclusive(v___x_475_);
if (v_isSharedCheck_483_ == 0)
{
v___x_478_ = v___x_475_;
v_isShared_479_ = v_isSharedCheck_483_;
goto v_resetjp_477_;
}
else
{
lean_inc(v_a_476_);
lean_dec(v___x_475_);
v___x_478_ = lean_box(0);
v_isShared_479_ = v_isSharedCheck_483_;
goto v_resetjp_477_;
}
v_resetjp_477_:
{
lean_object* v___x_481_; 
if (v_isShared_479_ == 0)
{
v___x_481_ = v___x_478_;
goto v_reusejp_480_;
}
else
{
lean_object* v_reuseFailAlloc_482_; 
v_reuseFailAlloc_482_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_482_, 0, v_a_476_);
v___x_481_ = v_reuseFailAlloc_482_;
goto v_reusejp_480_;
}
v_reusejp_480_:
{
return v___x_481_;
}
}
}
else
{
lean_object* v_a_484_; lean_object* v_fst_485_; lean_object* v_snd_486_; lean_object* v___x_487_; 
v_a_484_ = lean_ctor_get(v___x_475_, 0);
lean_inc(v_a_484_);
lean_dec_ref_known(v___x_475_, 1);
v_fst_485_ = lean_ctor_get(v_a_484_, 0);
lean_inc(v_fst_485_);
v_snd_486_ = lean_ctor_get(v_a_484_, 1);
lean_inc(v_snd_486_);
lean_dec(v_a_484_);
v___x_487_ = lp_TensorEngine_PrimCheck_nat(v_snd_486_);
if (lean_obj_tag(v___x_487_) == 0)
{
lean_object* v_a_488_; lean_object* v___x_490_; uint8_t v_isShared_491_; uint8_t v_isSharedCheck_495_; 
lean_dec(v_fst_485_);
lean_dec(v_fst_473_);
v_a_488_ = lean_ctor_get(v___x_487_, 0);
v_isSharedCheck_495_ = !lean_is_exclusive(v___x_487_);
if (v_isSharedCheck_495_ == 0)
{
v___x_490_ = v___x_487_;
v_isShared_491_ = v_isSharedCheck_495_;
goto v_resetjp_489_;
}
else
{
lean_inc(v_a_488_);
lean_dec(v___x_487_);
v___x_490_ = lean_box(0);
v_isShared_491_ = v_isSharedCheck_495_;
goto v_resetjp_489_;
}
v_resetjp_489_:
{
lean_object* v___x_493_; 
if (v_isShared_491_ == 0)
{
v___x_493_ = v___x_490_;
goto v_reusejp_492_;
}
else
{
lean_object* v_reuseFailAlloc_494_; 
v_reuseFailAlloc_494_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_494_, 0, v_a_488_);
v___x_493_ = v_reuseFailAlloc_494_;
goto v_reusejp_492_;
}
v_reusejp_492_:
{
return v___x_493_;
}
}
}
else
{
lean_object* v_a_496_; lean_object* v_fst_497_; lean_object* v_snd_498_; lean_object* v___x_499_; 
v_a_496_ = lean_ctor_get(v___x_487_, 0);
lean_inc(v_a_496_);
lean_dec_ref_known(v___x_487_, 1);
v_fst_497_ = lean_ctor_get(v_a_496_, 0);
lean_inc_n(v_fst_497_, 2);
v_snd_498_ = lean_ctor_get(v_a_496_, 1);
lean_inc(v_snd_498_);
lean_dec(v_a_496_);
v___x_499_ = lp_TensorEngine_PrimCheck_matrix(v_fst_473_, v_fst_497_, v_snd_498_);
if (lean_obj_tag(v___x_499_) == 0)
{
lean_object* v_a_500_; lean_object* v___x_502_; uint8_t v_isShared_503_; uint8_t v_isSharedCheck_507_; 
lean_dec(v_fst_497_);
lean_dec(v_fst_485_);
lean_dec(v_fst_473_);
v_a_500_ = lean_ctor_get(v___x_499_, 0);
v_isSharedCheck_507_ = !lean_is_exclusive(v___x_499_);
if (v_isSharedCheck_507_ == 0)
{
v___x_502_ = v___x_499_;
v_isShared_503_ = v_isSharedCheck_507_;
goto v_resetjp_501_;
}
else
{
lean_inc(v_a_500_);
lean_dec(v___x_499_);
v___x_502_ = lean_box(0);
v_isShared_503_ = v_isSharedCheck_507_;
goto v_resetjp_501_;
}
v_resetjp_501_:
{
lean_object* v___x_505_; 
if (v_isShared_503_ == 0)
{
v___x_505_ = v___x_502_;
goto v_reusejp_504_;
}
else
{
lean_object* v_reuseFailAlloc_506_; 
v_reuseFailAlloc_506_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_506_, 0, v_a_500_);
v___x_505_ = v_reuseFailAlloc_506_;
goto v_reusejp_504_;
}
v_reusejp_504_:
{
return v___x_505_;
}
}
}
else
{
lean_object* v_a_508_; lean_object* v_fst_509_; lean_object* v_snd_510_; lean_object* v___x_511_; 
v_a_508_ = lean_ctor_get(v___x_499_, 0);
lean_inc(v_a_508_);
lean_dec_ref_known(v___x_499_, 1);
v_fst_509_ = lean_ctor_get(v_a_508_, 0);
lean_inc(v_fst_509_);
v_snd_510_ = lean_ctor_get(v_a_508_, 1);
lean_inc(v_snd_510_);
lean_dec(v_a_508_);
lean_inc(v_fst_497_);
v___x_511_ = lp_TensorEngine_PrimCheck_matrix(v_fst_485_, v_fst_497_, v_snd_510_);
if (lean_obj_tag(v___x_511_) == 0)
{
lean_object* v_a_512_; lean_object* v___x_514_; uint8_t v_isShared_515_; uint8_t v_isSharedCheck_519_; 
lean_dec(v_fst_509_);
lean_dec(v_fst_497_);
lean_dec(v_fst_485_);
lean_dec(v_fst_473_);
v_a_512_ = lean_ctor_get(v___x_511_, 0);
v_isSharedCheck_519_ = !lean_is_exclusive(v___x_511_);
if (v_isSharedCheck_519_ == 0)
{
v___x_514_ = v___x_511_;
v_isShared_515_ = v_isSharedCheck_519_;
goto v_resetjp_513_;
}
else
{
lean_inc(v_a_512_);
lean_dec(v___x_511_);
v___x_514_ = lean_box(0);
v_isShared_515_ = v_isSharedCheck_519_;
goto v_resetjp_513_;
}
v_resetjp_513_:
{
lean_object* v___x_517_; 
if (v_isShared_515_ == 0)
{
v___x_517_ = v___x_514_;
goto v_reusejp_516_;
}
else
{
lean_object* v_reuseFailAlloc_518_; 
v_reuseFailAlloc_518_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_518_, 0, v_a_512_);
v___x_517_ = v_reuseFailAlloc_518_;
goto v_reusejp_516_;
}
v_reusejp_516_:
{
return v___x_517_;
}
}
}
else
{
lean_object* v_a_520_; lean_object* v___x_522_; uint8_t v_isShared_523_; uint8_t v_isSharedCheck_538_; 
v_a_520_ = lean_ctor_get(v___x_511_, 0);
v_isSharedCheck_538_ = !lean_is_exclusive(v___x_511_);
if (v_isSharedCheck_538_ == 0)
{
v___x_522_ = v___x_511_;
v_isShared_523_ = v_isSharedCheck_538_;
goto v_resetjp_521_;
}
else
{
lean_inc(v_a_520_);
lean_dec(v___x_511_);
v___x_522_ = lean_box(0);
v_isShared_523_ = v_isSharedCheck_538_;
goto v_resetjp_521_;
}
v_resetjp_521_:
{
lean_object* v_fst_524_; lean_object* v_snd_525_; lean_object* v___x_527_; uint8_t v_isShared_528_; uint8_t v_isSharedCheck_537_; 
v_fst_524_ = lean_ctor_get(v_a_520_, 0);
v_snd_525_ = lean_ctor_get(v_a_520_, 1);
v_isSharedCheck_537_ = !lean_is_exclusive(v_a_520_);
if (v_isSharedCheck_537_ == 0)
{
v___x_527_ = v_a_520_;
v_isShared_528_ = v_isSharedCheck_537_;
goto v_resetjp_526_;
}
else
{
lean_inc(v_snd_525_);
lean_inc(v_fst_524_);
lean_dec(v_a_520_);
v___x_527_ = lean_box(0);
v_isShared_528_ = v_isSharedCheck_537_;
goto v_resetjp_526_;
}
v_resetjp_526_:
{
lean_object* v___f_529_; lean_object* v___x_530_; lean_object* v___x_532_; 
v___f_529_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__1___boxed), 5, 3);
lean_closure_set(v___f_529_, 0, v_fst_497_);
lean_closure_set(v___f_529_, 1, v_fst_509_);
lean_closure_set(v___f_529_, 2, v_fst_524_);
v___x_530_ = lp_TensorEngine_PrimCheck_flatten(v_fst_473_, v_fst_485_, v___f_529_);
if (v_isShared_528_ == 0)
{
lean_ctor_set(v___x_527_, 0, v___x_530_);
v___x_532_ = v___x_527_;
goto v_reusejp_531_;
}
else
{
lean_object* v_reuseFailAlloc_536_; 
v_reuseFailAlloc_536_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_536_, 0, v___x_530_);
lean_ctor_set(v_reuseFailAlloc_536_, 1, v_snd_525_);
v___x_532_ = v_reuseFailAlloc_536_;
goto v_reusejp_531_;
}
v_reusejp_531_:
{
lean_object* v___x_534_; 
if (v_isShared_523_ == 0)
{
lean_ctor_set(v___x_522_, 0, v___x_532_);
v___x_534_ = v___x_522_;
goto v_reusejp_533_;
}
else
{
lean_object* v_reuseFailAlloc_535_; 
v_reuseFailAlloc_535_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_535_, 0, v___x_532_);
v___x_534_ = v_reuseFailAlloc_535_;
goto v_reusejp_533_;
}
v_reusejp_533_:
{
return v___x_534_;
}
}
}
}
}
}
}
}
}
}
}
else
{
lean_object* v___x_539_; 
v___x_539_ = lp_TensorEngine_PrimCheck_nat(v_a_371_);
if (lean_obj_tag(v___x_539_) == 0)
{
lean_object* v_a_540_; lean_object* v___x_542_; uint8_t v_isShared_543_; uint8_t v_isSharedCheck_547_; 
v_a_540_ = lean_ctor_get(v___x_539_, 0);
v_isSharedCheck_547_ = !lean_is_exclusive(v___x_539_);
if (v_isSharedCheck_547_ == 0)
{
v___x_542_ = v___x_539_;
v_isShared_543_ = v_isSharedCheck_547_;
goto v_resetjp_541_;
}
else
{
lean_inc(v_a_540_);
lean_dec(v___x_539_);
v___x_542_ = lean_box(0);
v_isShared_543_ = v_isSharedCheck_547_;
goto v_resetjp_541_;
}
v_resetjp_541_:
{
lean_object* v___x_545_; 
if (v_isShared_543_ == 0)
{
v___x_545_ = v___x_542_;
goto v_reusejp_544_;
}
else
{
lean_object* v_reuseFailAlloc_546_; 
v_reuseFailAlloc_546_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_546_, 0, v_a_540_);
v___x_545_ = v_reuseFailAlloc_546_;
goto v_reusejp_544_;
}
v_reusejp_544_:
{
return v___x_545_;
}
}
}
else
{
lean_object* v_a_548_; lean_object* v_fst_549_; lean_object* v_snd_550_; lean_object* v___x_551_; 
v_a_548_ = lean_ctor_get(v___x_539_, 0);
lean_inc(v_a_548_);
lean_dec_ref_known(v___x_539_, 1);
v_fst_549_ = lean_ctor_get(v_a_548_, 0);
lean_inc_n(v_fst_549_, 2);
v_snd_550_ = lean_ctor_get(v_a_548_, 1);
lean_inc(v_snd_550_);
lean_dec(v_a_548_);
v___x_551_ = lp_TensorEngine_PrimCheck_matrix(v_fst_549_, v_fst_549_, v_snd_550_);
if (lean_obj_tag(v___x_551_) == 0)
{
lean_object* v_a_552_; lean_object* v___x_554_; uint8_t v_isShared_555_; uint8_t v_isSharedCheck_559_; 
lean_dec(v_fst_549_);
v_a_552_ = lean_ctor_get(v___x_551_, 0);
v_isSharedCheck_559_ = !lean_is_exclusive(v___x_551_);
if (v_isSharedCheck_559_ == 0)
{
v___x_554_ = v___x_551_;
v_isShared_555_ = v_isSharedCheck_559_;
goto v_resetjp_553_;
}
else
{
lean_inc(v_a_552_);
lean_dec(v___x_551_);
v___x_554_ = lean_box(0);
v_isShared_555_ = v_isSharedCheck_559_;
goto v_resetjp_553_;
}
v_resetjp_553_:
{
lean_object* v___x_557_; 
if (v_isShared_555_ == 0)
{
v___x_557_ = v___x_554_;
goto v_reusejp_556_;
}
else
{
lean_object* v_reuseFailAlloc_558_; 
v_reuseFailAlloc_558_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_558_, 0, v_a_552_);
v___x_557_ = v_reuseFailAlloc_558_;
goto v_reusejp_556_;
}
v_reusejp_556_:
{
return v___x_557_;
}
}
}
else
{
lean_object* v_a_560_; lean_object* v_fst_561_; lean_object* v_snd_562_; lean_object* v___x_563_; 
v_a_560_ = lean_ctor_get(v___x_551_, 0);
lean_inc(v_a_560_);
lean_dec_ref_known(v___x_551_, 1);
v_fst_561_ = lean_ctor_get(v_a_560_, 0);
lean_inc(v_fst_561_);
v_snd_562_ = lean_ctor_get(v_a_560_, 1);
lean_inc(v_snd_562_);
lean_dec(v_a_560_);
lean_inc(v_fst_549_);
v___x_563_ = lp_TensorEngine_PrimCheck_matrix(v_fst_549_, v_fst_549_, v_snd_562_);
if (lean_obj_tag(v___x_563_) == 0)
{
lean_object* v_a_564_; lean_object* v___x_566_; uint8_t v_isShared_567_; uint8_t v_isSharedCheck_571_; 
lean_dec(v_fst_561_);
lean_dec(v_fst_549_);
v_a_564_ = lean_ctor_get(v___x_563_, 0);
v_isSharedCheck_571_ = !lean_is_exclusive(v___x_563_);
if (v_isSharedCheck_571_ == 0)
{
v___x_566_ = v___x_563_;
v_isShared_567_ = v_isSharedCheck_571_;
goto v_resetjp_565_;
}
else
{
lean_inc(v_a_564_);
lean_dec(v___x_563_);
v___x_566_ = lean_box(0);
v_isShared_567_ = v_isSharedCheck_571_;
goto v_resetjp_565_;
}
v_resetjp_565_:
{
lean_object* v___x_569_; 
if (v_isShared_567_ == 0)
{
v___x_569_ = v___x_566_;
goto v_reusejp_568_;
}
else
{
lean_object* v_reuseFailAlloc_570_; 
v_reuseFailAlloc_570_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_570_, 0, v_a_564_);
v___x_569_ = v_reuseFailAlloc_570_;
goto v_reusejp_568_;
}
v_reusejp_568_:
{
return v___x_569_;
}
}
}
else
{
lean_object* v_a_572_; lean_object* v___x_574_; uint8_t v_isShared_575_; uint8_t v_isSharedCheck_590_; 
v_a_572_ = lean_ctor_get(v___x_563_, 0);
v_isSharedCheck_590_ = !lean_is_exclusive(v___x_563_);
if (v_isSharedCheck_590_ == 0)
{
v___x_574_ = v___x_563_;
v_isShared_575_ = v_isSharedCheck_590_;
goto v_resetjp_573_;
}
else
{
lean_inc(v_a_572_);
lean_dec(v___x_563_);
v___x_574_ = lean_box(0);
v_isShared_575_ = v_isSharedCheck_590_;
goto v_resetjp_573_;
}
v_resetjp_573_:
{
lean_object* v_fst_576_; lean_object* v_snd_577_; lean_object* v___x_579_; uint8_t v_isShared_580_; uint8_t v_isSharedCheck_589_; 
v_fst_576_ = lean_ctor_get(v_a_572_, 0);
v_snd_577_ = lean_ctor_get(v_a_572_, 1);
v_isSharedCheck_589_ = !lean_is_exclusive(v_a_572_);
if (v_isSharedCheck_589_ == 0)
{
v___x_579_ = v_a_572_;
v_isShared_580_ = v_isSharedCheck_589_;
goto v_resetjp_578_;
}
else
{
lean_inc(v_snd_577_);
lean_inc(v_fst_576_);
lean_dec(v_a_572_);
v___x_579_ = lean_box(0);
v_isShared_580_ = v_isSharedCheck_589_;
goto v_resetjp_578_;
}
v_resetjp_578_:
{
lean_object* v___f_581_; lean_object* v___x_582_; lean_object* v___x_584_; 
lean_inc_n(v_fst_549_, 2);
v___f_581_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__2___boxed), 5, 3);
lean_closure_set(v___f_581_, 0, v_fst_549_);
lean_closure_set(v___f_581_, 1, v_fst_561_);
lean_closure_set(v___f_581_, 2, v_fst_576_);
v___x_582_ = lp_TensorEngine_PrimCheck_flatten(v_fst_549_, v_fst_549_, v___f_581_);
if (v_isShared_580_ == 0)
{
lean_ctor_set(v___x_579_, 0, v___x_582_);
v___x_584_ = v___x_579_;
goto v_reusejp_583_;
}
else
{
lean_object* v_reuseFailAlloc_588_; 
v_reuseFailAlloc_588_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_588_, 0, v___x_582_);
lean_ctor_set(v_reuseFailAlloc_588_, 1, v_snd_577_);
v___x_584_ = v_reuseFailAlloc_588_;
goto v_reusejp_583_;
}
v_reusejp_583_:
{
lean_object* v___x_586_; 
if (v_isShared_575_ == 0)
{
lean_ctor_set(v___x_574_, 0, v___x_584_);
v___x_586_ = v___x_574_;
goto v_reusejp_585_;
}
else
{
lean_object* v_reuseFailAlloc_587_; 
v_reuseFailAlloc_587_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_587_, 0, v___x_584_);
v___x_586_ = v_reuseFailAlloc_587_;
goto v_reusejp_585_;
}
v_reusejp_585_:
{
return v___x_586_;
}
}
}
}
}
}
}
}
}
else
{
lean_object* v___x_591_; 
v___x_591_ = lp_TensorEngine_PrimCheck_nat(v_a_371_);
if (lean_obj_tag(v___x_591_) == 0)
{
lean_object* v_a_592_; lean_object* v___x_594_; uint8_t v_isShared_595_; uint8_t v_isSharedCheck_599_; 
v_a_592_ = lean_ctor_get(v___x_591_, 0);
v_isSharedCheck_599_ = !lean_is_exclusive(v___x_591_);
if (v_isSharedCheck_599_ == 0)
{
v___x_594_ = v___x_591_;
v_isShared_595_ = v_isSharedCheck_599_;
goto v_resetjp_593_;
}
else
{
lean_inc(v_a_592_);
lean_dec(v___x_591_);
v___x_594_ = lean_box(0);
v_isShared_595_ = v_isSharedCheck_599_;
goto v_resetjp_593_;
}
v_resetjp_593_:
{
lean_object* v___x_597_; 
if (v_isShared_595_ == 0)
{
v___x_597_ = v___x_594_;
goto v_reusejp_596_;
}
else
{
lean_object* v_reuseFailAlloc_598_; 
v_reuseFailAlloc_598_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_598_, 0, v_a_592_);
v___x_597_ = v_reuseFailAlloc_598_;
goto v_reusejp_596_;
}
v_reusejp_596_:
{
return v___x_597_;
}
}
}
else
{
lean_object* v_a_600_; lean_object* v_fst_601_; lean_object* v_snd_602_; lean_object* v___x_603_; 
v_a_600_ = lean_ctor_get(v___x_591_, 0);
lean_inc(v_a_600_);
lean_dec_ref_known(v___x_591_, 1);
v_fst_601_ = lean_ctor_get(v_a_600_, 0);
lean_inc(v_fst_601_);
v_snd_602_ = lean_ctor_get(v_a_600_, 1);
lean_inc(v_snd_602_);
lean_dec(v_a_600_);
v___x_603_ = lp_TensorEngine_PrimCheck_nat(v_snd_602_);
if (lean_obj_tag(v___x_603_) == 0)
{
lean_object* v_a_604_; lean_object* v___x_606_; uint8_t v_isShared_607_; uint8_t v_isSharedCheck_611_; 
lean_dec(v_fst_601_);
v_a_604_ = lean_ctor_get(v___x_603_, 0);
v_isSharedCheck_611_ = !lean_is_exclusive(v___x_603_);
if (v_isSharedCheck_611_ == 0)
{
v___x_606_ = v___x_603_;
v_isShared_607_ = v_isSharedCheck_611_;
goto v_resetjp_605_;
}
else
{
lean_inc(v_a_604_);
lean_dec(v___x_603_);
v___x_606_ = lean_box(0);
v_isShared_607_ = v_isSharedCheck_611_;
goto v_resetjp_605_;
}
v_resetjp_605_:
{
lean_object* v___x_609_; 
if (v_isShared_607_ == 0)
{
v___x_609_ = v___x_606_;
goto v_reusejp_608_;
}
else
{
lean_object* v_reuseFailAlloc_610_; 
v_reuseFailAlloc_610_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_610_, 0, v_a_604_);
v___x_609_ = v_reuseFailAlloc_610_;
goto v_reusejp_608_;
}
v_reusejp_608_:
{
return v___x_609_;
}
}
}
else
{
lean_object* v_a_612_; lean_object* v_fst_613_; lean_object* v_snd_614_; lean_object* v___x_615_; 
v_a_612_ = lean_ctor_get(v___x_603_, 0);
lean_inc(v_a_612_);
lean_dec_ref_known(v___x_603_, 1);
v_fst_613_ = lean_ctor_get(v_a_612_, 0);
lean_inc(v_fst_613_);
v_snd_614_ = lean_ctor_get(v_a_612_, 1);
lean_inc(v_snd_614_);
lean_dec(v_a_612_);
v___x_615_ = lp_TensorEngine_PrimCheck_nat(v_snd_614_);
if (lean_obj_tag(v___x_615_) == 0)
{
lean_object* v_a_616_; lean_object* v___x_618_; uint8_t v_isShared_619_; uint8_t v_isSharedCheck_623_; 
lean_dec(v_fst_613_);
lean_dec(v_fst_601_);
v_a_616_ = lean_ctor_get(v___x_615_, 0);
v_isSharedCheck_623_ = !lean_is_exclusive(v___x_615_);
if (v_isSharedCheck_623_ == 0)
{
v___x_618_ = v___x_615_;
v_isShared_619_ = v_isSharedCheck_623_;
goto v_resetjp_617_;
}
else
{
lean_inc(v_a_616_);
lean_dec(v___x_615_);
v___x_618_ = lean_box(0);
v_isShared_619_ = v_isSharedCheck_623_;
goto v_resetjp_617_;
}
v_resetjp_617_:
{
lean_object* v___x_621_; 
if (v_isShared_619_ == 0)
{
v___x_621_ = v___x_618_;
goto v_reusejp_620_;
}
else
{
lean_object* v_reuseFailAlloc_622_; 
v_reuseFailAlloc_622_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_622_, 0, v_a_616_);
v___x_621_ = v_reuseFailAlloc_622_;
goto v_reusejp_620_;
}
v_reusejp_620_:
{
return v___x_621_;
}
}
}
else
{
lean_object* v_a_624_; lean_object* v_fst_625_; lean_object* v_snd_626_; lean_object* v___x_627_; 
v_a_624_ = lean_ctor_get(v___x_615_, 0);
lean_inc(v_a_624_);
lean_dec_ref_known(v___x_615_, 1);
v_fst_625_ = lean_ctor_get(v_a_624_, 0);
lean_inc(v_fst_625_);
v_snd_626_ = lean_ctor_get(v_a_624_, 1);
lean_inc(v_snd_626_);
lean_dec(v_a_624_);
v___x_627_ = lp_TensorEngine_PrimCheck_float(v_snd_626_);
if (lean_obj_tag(v___x_627_) == 0)
{
lean_object* v_a_628_; lean_object* v___x_630_; uint8_t v_isShared_631_; uint8_t v_isSharedCheck_635_; 
lean_dec(v_fst_625_);
lean_dec(v_fst_613_);
lean_dec(v_fst_601_);
v_a_628_ = lean_ctor_get(v___x_627_, 0);
v_isSharedCheck_635_ = !lean_is_exclusive(v___x_627_);
if (v_isSharedCheck_635_ == 0)
{
v___x_630_ = v___x_627_;
v_isShared_631_ = v_isSharedCheck_635_;
goto v_resetjp_629_;
}
else
{
lean_inc(v_a_628_);
lean_dec(v___x_627_);
v___x_630_ = lean_box(0);
v_isShared_631_ = v_isSharedCheck_635_;
goto v_resetjp_629_;
}
v_resetjp_629_:
{
lean_object* v___x_633_; 
if (v_isShared_631_ == 0)
{
v___x_633_ = v___x_630_;
goto v_reusejp_632_;
}
else
{
lean_object* v_reuseFailAlloc_634_; 
v_reuseFailAlloc_634_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_634_, 0, v_a_628_);
v___x_633_ = v_reuseFailAlloc_634_;
goto v_reusejp_632_;
}
v_reusejp_632_:
{
return v___x_633_;
}
}
}
else
{
lean_object* v_a_636_; lean_object* v_fst_637_; lean_object* v_snd_638_; lean_object* v___x_639_; 
v_a_636_ = lean_ctor_get(v___x_627_, 0);
lean_inc(v_a_636_);
lean_dec_ref_known(v___x_627_, 1);
v_fst_637_ = lean_ctor_get(v_a_636_, 0);
lean_inc(v_fst_637_);
v_snd_638_ = lean_ctor_get(v_a_636_, 1);
lean_inc(v_snd_638_);
lean_dec(v_a_636_);
lean_inc(v_fst_613_);
v___x_639_ = lp_TensorEngine_PrimCheck_matrix(v_fst_601_, v_fst_613_, v_snd_638_);
if (lean_obj_tag(v___x_639_) == 0)
{
lean_object* v_a_640_; lean_object* v___x_642_; uint8_t v_isShared_643_; uint8_t v_isSharedCheck_647_; 
lean_dec(v_fst_637_);
lean_dec(v_fst_625_);
lean_dec(v_fst_613_);
lean_dec(v_fst_601_);
v_a_640_ = lean_ctor_get(v___x_639_, 0);
v_isSharedCheck_647_ = !lean_is_exclusive(v___x_639_);
if (v_isSharedCheck_647_ == 0)
{
v___x_642_ = v___x_639_;
v_isShared_643_ = v_isSharedCheck_647_;
goto v_resetjp_641_;
}
else
{
lean_inc(v_a_640_);
lean_dec(v___x_639_);
v___x_642_ = lean_box(0);
v_isShared_643_ = v_isSharedCheck_647_;
goto v_resetjp_641_;
}
v_resetjp_641_:
{
lean_object* v___x_645_; 
if (v_isShared_643_ == 0)
{
v___x_645_ = v___x_642_;
goto v_reusejp_644_;
}
else
{
lean_object* v_reuseFailAlloc_646_; 
v_reuseFailAlloc_646_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_646_, 0, v_a_640_);
v___x_645_ = v_reuseFailAlloc_646_;
goto v_reusejp_644_;
}
v_reusejp_644_:
{
return v___x_645_;
}
}
}
else
{
lean_object* v_a_648_; lean_object* v_fst_649_; lean_object* v_snd_650_; lean_object* v___x_651_; 
v_a_648_ = lean_ctor_get(v___x_639_, 0);
lean_inc(v_a_648_);
lean_dec_ref_known(v___x_639_, 1);
v_fst_649_ = lean_ctor_get(v_a_648_, 0);
lean_inc(v_fst_649_);
v_snd_650_ = lean_ctor_get(v_a_648_, 1);
lean_inc(v_snd_650_);
lean_dec(v_a_648_);
lean_inc(v_fst_625_);
v___x_651_ = lp_TensorEngine_PrimCheck_matrix(v_fst_601_, v_fst_625_, v_snd_650_);
if (lean_obj_tag(v___x_651_) == 0)
{
lean_object* v_a_652_; lean_object* v___x_654_; uint8_t v_isShared_655_; uint8_t v_isSharedCheck_659_; 
lean_dec(v_fst_649_);
lean_dec(v_fst_637_);
lean_dec(v_fst_625_);
lean_dec(v_fst_613_);
lean_dec(v_fst_601_);
v_a_652_ = lean_ctor_get(v___x_651_, 0);
v_isSharedCheck_659_ = !lean_is_exclusive(v___x_651_);
if (v_isSharedCheck_659_ == 0)
{
v___x_654_ = v___x_651_;
v_isShared_655_ = v_isSharedCheck_659_;
goto v_resetjp_653_;
}
else
{
lean_inc(v_a_652_);
lean_dec(v___x_651_);
v___x_654_ = lean_box(0);
v_isShared_655_ = v_isSharedCheck_659_;
goto v_resetjp_653_;
}
v_resetjp_653_:
{
lean_object* v___x_657_; 
if (v_isShared_655_ == 0)
{
v___x_657_ = v___x_654_;
goto v_reusejp_656_;
}
else
{
lean_object* v_reuseFailAlloc_658_; 
v_reuseFailAlloc_658_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_658_, 0, v_a_652_);
v___x_657_ = v_reuseFailAlloc_658_;
goto v_reusejp_656_;
}
v_reusejp_656_:
{
return v___x_657_;
}
}
}
else
{
lean_object* v_a_660_; lean_object* v___x_662_; uint8_t v_isShared_663_; uint8_t v_isSharedCheck_678_; 
v_a_660_ = lean_ctor_get(v___x_651_, 0);
v_isSharedCheck_678_ = !lean_is_exclusive(v___x_651_);
if (v_isSharedCheck_678_ == 0)
{
v___x_662_ = v___x_651_;
v_isShared_663_ = v_isSharedCheck_678_;
goto v_resetjp_661_;
}
else
{
lean_inc(v_a_660_);
lean_dec(v___x_651_);
v___x_662_ = lean_box(0);
v_isShared_663_ = v_isSharedCheck_678_;
goto v_resetjp_661_;
}
v_resetjp_661_:
{
lean_object* v_fst_664_; lean_object* v_snd_665_; lean_object* v___x_667_; uint8_t v_isShared_668_; uint8_t v_isSharedCheck_677_; 
v_fst_664_ = lean_ctor_get(v_a_660_, 0);
v_snd_665_ = lean_ctor_get(v_a_660_, 1);
v_isSharedCheck_677_ = !lean_is_exclusive(v_a_660_);
if (v_isSharedCheck_677_ == 0)
{
v___x_667_ = v_a_660_;
v_isShared_668_ = v_isSharedCheck_677_;
goto v_resetjp_666_;
}
else
{
lean_inc(v_snd_665_);
lean_inc(v_fst_664_);
lean_dec(v_a_660_);
v___x_667_ = lean_box(0);
v_isShared_668_ = v_isSharedCheck_677_;
goto v_resetjp_666_;
}
v_resetjp_666_:
{
lean_object* v___f_669_; lean_object* v___x_670_; lean_object* v___x_672_; 
v___f_669_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__3___boxed), 6, 4);
lean_closure_set(v___f_669_, 0, v_fst_601_);
lean_closure_set(v___f_669_, 1, v_fst_637_);
lean_closure_set(v___f_669_, 2, v_fst_649_);
lean_closure_set(v___f_669_, 3, v_fst_664_);
v___x_670_ = lp_TensorEngine_PrimCheck_flatten(v_fst_613_, v_fst_625_, v___f_669_);
if (v_isShared_668_ == 0)
{
lean_ctor_set(v___x_667_, 0, v___x_670_);
v___x_672_ = v___x_667_;
goto v_reusejp_671_;
}
else
{
lean_object* v_reuseFailAlloc_676_; 
v_reuseFailAlloc_676_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_676_, 0, v___x_670_);
lean_ctor_set(v_reuseFailAlloc_676_, 1, v_snd_665_);
v___x_672_ = v_reuseFailAlloc_676_;
goto v_reusejp_671_;
}
v_reusejp_671_:
{
lean_object* v___x_674_; 
if (v_isShared_663_ == 0)
{
lean_ctor_set(v___x_662_, 0, v___x_672_);
v___x_674_ = v___x_662_;
goto v_reusejp_673_;
}
else
{
lean_object* v_reuseFailAlloc_675_; 
v_reuseFailAlloc_675_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_675_, 0, v___x_672_);
v___x_674_ = v_reuseFailAlloc_675_;
goto v_reusejp_673_;
}
v_reusejp_673_:
{
return v___x_674_;
}
}
}
}
}
}
}
}
}
}
}
}
else
{
lean_object* v___x_679_; 
v___x_679_ = lp_TensorEngine_PrimCheck_nat(v_a_371_);
if (lean_obj_tag(v___x_679_) == 0)
{
lean_object* v_a_680_; lean_object* v___x_682_; uint8_t v_isShared_683_; uint8_t v_isSharedCheck_687_; 
v_a_680_ = lean_ctor_get(v___x_679_, 0);
v_isSharedCheck_687_ = !lean_is_exclusive(v___x_679_);
if (v_isSharedCheck_687_ == 0)
{
v___x_682_ = v___x_679_;
v_isShared_683_ = v_isSharedCheck_687_;
goto v_resetjp_681_;
}
else
{
lean_inc(v_a_680_);
lean_dec(v___x_679_);
v___x_682_ = lean_box(0);
v_isShared_683_ = v_isSharedCheck_687_;
goto v_resetjp_681_;
}
v_resetjp_681_:
{
lean_object* v___x_685_; 
if (v_isShared_683_ == 0)
{
v___x_685_ = v___x_682_;
goto v_reusejp_684_;
}
else
{
lean_object* v_reuseFailAlloc_686_; 
v_reuseFailAlloc_686_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_686_, 0, v_a_680_);
v___x_685_ = v_reuseFailAlloc_686_;
goto v_reusejp_684_;
}
v_reusejp_684_:
{
return v___x_685_;
}
}
}
else
{
lean_object* v_a_688_; lean_object* v_fst_689_; lean_object* v_snd_690_; lean_object* v___x_691_; 
v_a_688_ = lean_ctor_get(v___x_679_, 0);
lean_inc(v_a_688_);
lean_dec_ref_known(v___x_679_, 1);
v_fst_689_ = lean_ctor_get(v_a_688_, 0);
lean_inc(v_fst_689_);
v_snd_690_ = lean_ctor_get(v_a_688_, 1);
lean_inc(v_snd_690_);
lean_dec(v_a_688_);
v___x_691_ = lp_TensorEngine_PrimCheck_nat(v_snd_690_);
if (lean_obj_tag(v___x_691_) == 0)
{
lean_object* v_a_692_; lean_object* v___x_694_; uint8_t v_isShared_695_; uint8_t v_isSharedCheck_699_; 
lean_dec(v_fst_689_);
v_a_692_ = lean_ctor_get(v___x_691_, 0);
v_isSharedCheck_699_ = !lean_is_exclusive(v___x_691_);
if (v_isSharedCheck_699_ == 0)
{
v___x_694_ = v___x_691_;
v_isShared_695_ = v_isSharedCheck_699_;
goto v_resetjp_693_;
}
else
{
lean_inc(v_a_692_);
lean_dec(v___x_691_);
v___x_694_ = lean_box(0);
v_isShared_695_ = v_isSharedCheck_699_;
goto v_resetjp_693_;
}
v_resetjp_693_:
{
lean_object* v___x_697_; 
if (v_isShared_695_ == 0)
{
v___x_697_ = v___x_694_;
goto v_reusejp_696_;
}
else
{
lean_object* v_reuseFailAlloc_698_; 
v_reuseFailAlloc_698_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_698_, 0, v_a_692_);
v___x_697_ = v_reuseFailAlloc_698_;
goto v_reusejp_696_;
}
v_reusejp_696_:
{
return v___x_697_;
}
}
}
else
{
lean_object* v_a_700_; lean_object* v_fst_701_; lean_object* v_snd_702_; lean_object* v___x_703_; 
v_a_700_ = lean_ctor_get(v___x_691_, 0);
lean_inc(v_a_700_);
lean_dec_ref_known(v___x_691_, 1);
v_fst_701_ = lean_ctor_get(v_a_700_, 0);
lean_inc(v_fst_701_);
v_snd_702_ = lean_ctor_get(v_a_700_, 1);
lean_inc(v_snd_702_);
lean_dec(v_a_700_);
v___x_703_ = lp_TensorEngine_PrimCheck_nat(v_snd_702_);
if (lean_obj_tag(v___x_703_) == 0)
{
lean_object* v_a_704_; lean_object* v___x_706_; uint8_t v_isShared_707_; uint8_t v_isSharedCheck_711_; 
lean_dec(v_fst_701_);
lean_dec(v_fst_689_);
v_a_704_ = lean_ctor_get(v___x_703_, 0);
v_isSharedCheck_711_ = !lean_is_exclusive(v___x_703_);
if (v_isSharedCheck_711_ == 0)
{
v___x_706_ = v___x_703_;
v_isShared_707_ = v_isSharedCheck_711_;
goto v_resetjp_705_;
}
else
{
lean_inc(v_a_704_);
lean_dec(v___x_703_);
v___x_706_ = lean_box(0);
v_isShared_707_ = v_isSharedCheck_711_;
goto v_resetjp_705_;
}
v_resetjp_705_:
{
lean_object* v___x_709_; 
if (v_isShared_707_ == 0)
{
v___x_709_ = v___x_706_;
goto v_reusejp_708_;
}
else
{
lean_object* v_reuseFailAlloc_710_; 
v_reuseFailAlloc_710_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_710_, 0, v_a_704_);
v___x_709_ = v_reuseFailAlloc_710_;
goto v_reusejp_708_;
}
v_reusejp_708_:
{
return v___x_709_;
}
}
}
else
{
lean_object* v_a_712_; lean_object* v_fst_713_; lean_object* v_snd_714_; lean_object* v___x_715_; 
v_a_712_ = lean_ctor_get(v___x_703_, 0);
lean_inc(v_a_712_);
lean_dec_ref_known(v___x_703_, 1);
v_fst_713_ = lean_ctor_get(v_a_712_, 0);
lean_inc(v_fst_713_);
v_snd_714_ = lean_ctor_get(v_a_712_, 1);
lean_inc(v_snd_714_);
lean_dec(v_a_712_);
v___x_715_ = lp_TensorEngine_PrimCheck_float(v_snd_714_);
if (lean_obj_tag(v___x_715_) == 0)
{
lean_object* v_a_716_; lean_object* v___x_718_; uint8_t v_isShared_719_; uint8_t v_isSharedCheck_723_; 
lean_dec(v_fst_713_);
lean_dec(v_fst_701_);
lean_dec(v_fst_689_);
v_a_716_ = lean_ctor_get(v___x_715_, 0);
v_isSharedCheck_723_ = !lean_is_exclusive(v___x_715_);
if (v_isSharedCheck_723_ == 0)
{
v___x_718_ = v___x_715_;
v_isShared_719_ = v_isSharedCheck_723_;
goto v_resetjp_717_;
}
else
{
lean_inc(v_a_716_);
lean_dec(v___x_715_);
v___x_718_ = lean_box(0);
v_isShared_719_ = v_isSharedCheck_723_;
goto v_resetjp_717_;
}
v_resetjp_717_:
{
lean_object* v___x_721_; 
if (v_isShared_719_ == 0)
{
v___x_721_ = v___x_718_;
goto v_reusejp_720_;
}
else
{
lean_object* v_reuseFailAlloc_722_; 
v_reuseFailAlloc_722_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_722_, 0, v_a_716_);
v___x_721_ = v_reuseFailAlloc_722_;
goto v_reusejp_720_;
}
v_reusejp_720_:
{
return v___x_721_;
}
}
}
else
{
lean_object* v_a_724_; lean_object* v_fst_725_; lean_object* v_snd_726_; lean_object* v___x_727_; 
v_a_724_ = lean_ctor_get(v___x_715_, 0);
lean_inc(v_a_724_);
lean_dec_ref_known(v___x_715_, 1);
v_fst_725_ = lean_ctor_get(v_a_724_, 0);
lean_inc(v_fst_725_);
v_snd_726_ = lean_ctor_get(v_a_724_, 1);
lean_inc(v_snd_726_);
lean_dec(v_a_724_);
lean_inc(v_fst_701_);
v___x_727_ = lp_TensorEngine_PrimCheck_matrix(v_fst_689_, v_fst_701_, v_snd_726_);
if (lean_obj_tag(v___x_727_) == 0)
{
lean_object* v_a_728_; lean_object* v___x_730_; uint8_t v_isShared_731_; uint8_t v_isSharedCheck_735_; 
lean_dec(v_fst_725_);
lean_dec(v_fst_713_);
lean_dec(v_fst_701_);
lean_dec(v_fst_689_);
v_a_728_ = lean_ctor_get(v___x_727_, 0);
v_isSharedCheck_735_ = !lean_is_exclusive(v___x_727_);
if (v_isSharedCheck_735_ == 0)
{
v___x_730_ = v___x_727_;
v_isShared_731_ = v_isSharedCheck_735_;
goto v_resetjp_729_;
}
else
{
lean_inc(v_a_728_);
lean_dec(v___x_727_);
v___x_730_ = lean_box(0);
v_isShared_731_ = v_isSharedCheck_735_;
goto v_resetjp_729_;
}
v_resetjp_729_:
{
lean_object* v___x_733_; 
if (v_isShared_731_ == 0)
{
v___x_733_ = v___x_730_;
goto v_reusejp_732_;
}
else
{
lean_object* v_reuseFailAlloc_734_; 
v_reuseFailAlloc_734_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_734_, 0, v_a_728_);
v___x_733_ = v_reuseFailAlloc_734_;
goto v_reusejp_732_;
}
v_reusejp_732_:
{
return v___x_733_;
}
}
}
else
{
lean_object* v_a_736_; lean_object* v_fst_737_; lean_object* v_snd_738_; lean_object* v___x_739_; 
v_a_736_ = lean_ctor_get(v___x_727_, 0);
lean_inc(v_a_736_);
lean_dec_ref_known(v___x_727_, 1);
v_fst_737_ = lean_ctor_get(v_a_736_, 0);
lean_inc(v_fst_737_);
v_snd_738_ = lean_ctor_get(v_a_736_, 1);
lean_inc(v_snd_738_);
lean_dec(v_a_736_);
lean_inc(v_fst_713_);
v___x_739_ = lp_TensorEngine_PrimCheck_matrix(v_fst_701_, v_fst_713_, v_snd_738_);
if (lean_obj_tag(v___x_739_) == 0)
{
lean_object* v_a_740_; lean_object* v___x_742_; uint8_t v_isShared_743_; uint8_t v_isSharedCheck_747_; 
lean_dec(v_fst_737_);
lean_dec(v_fst_725_);
lean_dec(v_fst_713_);
lean_dec(v_fst_701_);
lean_dec(v_fst_689_);
v_a_740_ = lean_ctor_get(v___x_739_, 0);
v_isSharedCheck_747_ = !lean_is_exclusive(v___x_739_);
if (v_isSharedCheck_747_ == 0)
{
v___x_742_ = v___x_739_;
v_isShared_743_ = v_isSharedCheck_747_;
goto v_resetjp_741_;
}
else
{
lean_inc(v_a_740_);
lean_dec(v___x_739_);
v___x_742_ = lean_box(0);
v_isShared_743_ = v_isSharedCheck_747_;
goto v_resetjp_741_;
}
v_resetjp_741_:
{
lean_object* v___x_745_; 
if (v_isShared_743_ == 0)
{
v___x_745_ = v___x_742_;
goto v_reusejp_744_;
}
else
{
lean_object* v_reuseFailAlloc_746_; 
v_reuseFailAlloc_746_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_746_, 0, v_a_740_);
v___x_745_ = v_reuseFailAlloc_746_;
goto v_reusejp_744_;
}
v_reusejp_744_:
{
return v___x_745_;
}
}
}
else
{
lean_object* v_a_748_; lean_object* v___x_750_; uint8_t v_isShared_751_; uint8_t v_isSharedCheck_766_; 
v_a_748_ = lean_ctor_get(v___x_739_, 0);
v_isSharedCheck_766_ = !lean_is_exclusive(v___x_739_);
if (v_isSharedCheck_766_ == 0)
{
v___x_750_ = v___x_739_;
v_isShared_751_ = v_isSharedCheck_766_;
goto v_resetjp_749_;
}
else
{
lean_inc(v_a_748_);
lean_dec(v___x_739_);
v___x_750_ = lean_box(0);
v_isShared_751_ = v_isSharedCheck_766_;
goto v_resetjp_749_;
}
v_resetjp_749_:
{
lean_object* v_fst_752_; lean_object* v_snd_753_; lean_object* v___x_755_; uint8_t v_isShared_756_; uint8_t v_isSharedCheck_765_; 
v_fst_752_ = lean_ctor_get(v_a_748_, 0);
v_snd_753_ = lean_ctor_get(v_a_748_, 1);
v_isSharedCheck_765_ = !lean_is_exclusive(v_a_748_);
if (v_isSharedCheck_765_ == 0)
{
v___x_755_ = v_a_748_;
v_isShared_756_ = v_isSharedCheck_765_;
goto v_resetjp_754_;
}
else
{
lean_inc(v_snd_753_);
lean_inc(v_fst_752_);
lean_dec(v_a_748_);
v___x_755_ = lean_box(0);
v_isShared_756_ = v_isSharedCheck_765_;
goto v_resetjp_754_;
}
v_resetjp_754_:
{
lean_object* v___f_757_; lean_object* v___x_758_; lean_object* v___x_760_; 
v___f_757_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__4___boxed), 6, 4);
lean_closure_set(v___f_757_, 0, v_fst_701_);
lean_closure_set(v___f_757_, 1, v_fst_725_);
lean_closure_set(v___f_757_, 2, v_fst_737_);
lean_closure_set(v___f_757_, 3, v_fst_752_);
v___x_758_ = lp_TensorEngine_PrimCheck_flatten(v_fst_689_, v_fst_713_, v___f_757_);
if (v_isShared_756_ == 0)
{
lean_ctor_set(v___x_755_, 0, v___x_758_);
v___x_760_ = v___x_755_;
goto v_reusejp_759_;
}
else
{
lean_object* v_reuseFailAlloc_764_; 
v_reuseFailAlloc_764_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_764_, 0, v___x_758_);
lean_ctor_set(v_reuseFailAlloc_764_, 1, v_snd_753_);
v___x_760_ = v_reuseFailAlloc_764_;
goto v_reusejp_759_;
}
v_reusejp_759_:
{
lean_object* v___x_762_; 
if (v_isShared_751_ == 0)
{
lean_ctor_set(v___x_750_, 0, v___x_760_);
v___x_762_ = v___x_750_;
goto v_reusejp_761_;
}
else
{
lean_object* v_reuseFailAlloc_763_; 
v_reuseFailAlloc_763_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_763_, 0, v___x_760_);
v___x_762_ = v_reuseFailAlloc_763_;
goto v_reusejp_761_;
}
v_reusejp_761_:
{
return v___x_762_;
}
}
}
}
}
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___boxed(lean_object* v_x_767_, lean_object* v_a_768_){
_start:
{
lean_object* v_res_769_; 
v_res_769_ = lp_TensorEngine_run(v_x_767_, v_a_768_);
lean_dec_ref(v_x_767_);
return v_res_769_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00run_spec__0(lean_object* v_Tq_770_, lean_object* v_Tk_771_, lean_object* v_d_772_, lean_object* v_p_773_, lean_object* v_g_774_, lean_object* v_k_775_, lean_object* v_c_776_){
_start:
{
double v___x_777_; 
v___x_777_ = lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00run_spec__0___redArg(v_Tq_770_, v_p_773_, v_g_774_, v_k_775_, v_c_776_);
return v___x_777_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00run_spec__0___boxed(lean_object* v_Tq_778_, lean_object* v_Tk_779_, lean_object* v_d_780_, lean_object* v_p_781_, lean_object* v_g_782_, lean_object* v_k_783_, lean_object* v_c_784_){
_start:
{
double v_res_785_; lean_object* v_r_786_; 
v_res_785_ = lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00run_spec__0(v_Tq_778_, v_Tk_779_, v_d_780_, v_p_781_, v_g_782_, v_k_783_, v_c_784_);
lean_dec(v_d_780_);
lean_dec(v_Tk_779_);
v_r_786_ = lean_box_float(v_res_785_);
return v_r_786_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00run_spec__1(lean_object* v_Tq_787_, lean_object* v_Tk_788_, lean_object* v_d_789_, lean_object* v_g_790_, lean_object* v_v_791_, lean_object* v_q_792_, lean_object* v_k_793_){
_start:
{
double v___x_794_; 
v___x_794_ = lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00run_spec__1___redArg(v_d_789_, v_g_790_, v_v_791_, v_q_792_, v_k_793_);
return v___x_794_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00run_spec__1___boxed(lean_object* v_Tq_795_, lean_object* v_Tk_796_, lean_object* v_d_797_, lean_object* v_g_798_, lean_object* v_v_799_, lean_object* v_q_800_, lean_object* v_k_801_){
_start:
{
double v_res_802_; lean_object* v_r_803_; 
v_res_802_ = lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00run_spec__1(v_Tq_795_, v_Tk_796_, v_d_797_, v_g_798_, v_v_799_, v_q_800_, v_k_801_);
lean_dec(v_Tk_796_);
lean_dec(v_Tq_795_);
v_r_803_ = lean_box_float(v_res_802_);
return v_r_803_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00run_spec__3(lean_object* v_Tq_804_, lean_object* v_Tk_805_, lean_object* v_d_806_, double v_factor_807_, lean_object* v_dS_808_, lean_object* v_a_809_, lean_object* v_k_810_, lean_object* v_c_811_){
_start:
{
double v___x_812_; 
v___x_812_ = lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00run_spec__3___redArg(v_Tq_804_, v_factor_807_, v_dS_808_, v_a_809_, v_k_810_, v_c_811_);
return v___x_812_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00run_spec__3___boxed(lean_object* v_Tq_813_, lean_object* v_Tk_814_, lean_object* v_d_815_, lean_object* v_factor_816_, lean_object* v_dS_817_, lean_object* v_a_818_, lean_object* v_k_819_, lean_object* v_c_820_){
_start:
{
double v_factor_boxed_821_; double v_res_822_; lean_object* v_r_823_; 
v_factor_boxed_821_ = lean_unbox_float(v_factor_816_);
lean_dec_ref(v_factor_816_);
v_res_822_ = lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00run_spec__3(v_Tq_813_, v_Tk_814_, v_d_815_, v_factor_boxed_821_, v_dS_817_, v_a_818_, v_k_819_, v_c_820_);
lean_dec(v_d_815_);
lean_dec(v_Tk_814_);
v_r_823_ = lean_box_float(v_res_822_);
return v_r_823_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00run_spec__4(lean_object* v_Tq_824_, lean_object* v_Tk_825_, lean_object* v_d_826_, double v_factor_827_, lean_object* v_dS_828_, lean_object* v_b_829_, lean_object* v_q_830_, lean_object* v_c_831_){
_start:
{
double v___x_832_; 
v___x_832_ = lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00run_spec__4___redArg(v_Tk_825_, v_factor_827_, v_dS_828_, v_b_829_, v_q_830_, v_c_831_);
return v___x_832_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00run_spec__4___boxed(lean_object* v_Tq_833_, lean_object* v_Tk_834_, lean_object* v_d_835_, lean_object* v_factor_836_, lean_object* v_dS_837_, lean_object* v_b_838_, lean_object* v_q_839_, lean_object* v_c_840_){
_start:
{
double v_factor_boxed_841_; double v_res_842_; lean_object* v_r_843_; 
v_factor_boxed_841_ = lean_unbox_float(v_factor_836_);
lean_dec_ref(v_factor_836_);
v_res_842_ = lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00run_spec__4(v_Tq_833_, v_Tk_834_, v_d_835_, v_factor_boxed_841_, v_dS_837_, v_b_838_, v_q_839_, v_c_840_);
lean_dec(v_d_835_);
lean_dec(v_Tq_833_);
v_r_843_ = lean_box_float(v_res_842_);
return v_r_843_;
}
}
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5_spec__8_spec__9_spec__10(lean_object* v_T_844_, lean_object* v_q_845_, lean_object* v_s_846_, double v_x_847_, lean_object* v_x_848_){
_start:
{
double v___x_849_; 
v___x_849_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5_spec__8_spec__9_spec__10___redArg(v_q_845_, v_s_846_, v_x_847_, v_x_848_);
return v___x_849_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5_spec__8_spec__9_spec__10___boxed(lean_object* v_T_850_, lean_object* v_q_851_, lean_object* v_s_852_, lean_object* v_x_853_, lean_object* v_x_854_){
_start:
{
double v_x_6215__boxed_855_; double v_res_856_; lean_object* v_r_857_; 
v_x_6215__boxed_855_ = lean_unbox_float(v_x_853_);
lean_dec_ref(v_x_853_);
v_res_856_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00run_spec__2_spec__3_spec__5_spec__8_spec__9_spec__10(v_T_850_, v_q_851_, v_s_852_, v_x_6215__boxed_855_, v_x_854_);
lean_dec(v_q_851_);
lean_dec(v_T_850_);
v_r_857_ = lean_box_float(v_res_856_);
return v_r_857_;
}
}
LEAN_EXPORT lean_object* _lean_main(){
_start:
{
lean_object* v___x_860_; lean_object* v___x_861_; 
v___x_860_ = ((lean_object*)(lp_TensorEngine_main___closed__0));
v___x_861_ = lp_TensorEngine_PrimCheck_mainWith(v___x_860_);
return v___x_861_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_main___boxed(lean_object* v_a_862_){
_start:
{
lean_object* v_res_863_; 
v_res_863_ = _lean_main();
return v_res_863_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_PrimCheck_Parse(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops_Attention(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_PrimCheck_Attention(uint8_t builtin) {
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
res = initialize_TensorEngine_PrimCheck_Parse(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Ops_Attention(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
char ** lean_setup_args(int argc, char ** argv);
#if defined(WIN32) || defined(_WIN32)
#include <windows.h>
#endif
lean_object* run_main(int argc, char ** argv) {
    return _lean_main();
}
int main(int argc, char ** argv) {
#if defined(WIN32) || defined(_WIN32)
  SetErrorMode(SEM_FAILCRITICALERRORS);
  SetConsoleOutputCP(CP_UTF8);
#endif
  lean_object* res;
  argv = lean_setup_args(argc, argv);
  res = initialize_TensorEngine_PrimCheck_Attention(1 /* builtin */);
  lean_io_mark_end_initialization();
  if (lean_io_result_is_ok(res)) {
    lean_dec_ref(res);
    lean_init_task_manager();
    res = lean_run_main(&run_main, argc, argv);
  }
  lean_finalize_task_manager();
  if (lean_io_result_is_ok(res)) {
    int ret = 0;
    lean_dec_ref(res);
    return ret;
  } else {
    lean_io_result_show_error(res);
    lean_dec_ref(res);
    return 1;
  }
}
#ifdef __cplusplus
}
#endif
