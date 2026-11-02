// Lean compiler output
// Module: PrimCheck.Norm
// Imports: public import Init public meta import Init public import PrimCheck.Parse public import TensorEngine.Ops.Norm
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
double sqrt(double);
double lean_float_div(double, double);
double lean_float_sub(double, double);
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
lean_object* lean_string_append(lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_nat(lean_object*);
lean_object* lp_TensorEngine_PrimCheck_float(lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_vector(lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_values(lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_mainWith(lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0_spec__1_spec__5(lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0_spec__1_spec__5___boxed(lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0_spec__1___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0_spec__1___closed__0;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0_spec__1___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0___boxed(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___closed__0;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__0(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0___at___00TensorEngine_Ops_l2normGainVjp___at___00run_spec__1_spec__5_spec__12___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0___at___00TensorEngine_Ops_l2normGainVjp___at___00run_spec__1_spec__5_spec__12___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0___at___00TensorEngine_Ops_l2normGainVjp___at___00run_spec__1_spec__5_spec__12(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0___at___00TensorEngine_Ops_l2normGainVjp___at___00run_spec__1_spec__5_spec__12___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___at___00TensorEngine_Ops_l2normGainVjp___at___00run_spec__1_spec__5(lean_object*, lean_object*, lean_object*, lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___at___00TensorEngine_Ops_l2normGainVjp___at___00run_spec__1_spec__5___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnormVjp___at___00run_spec__2_spec__4(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnormVjp___at___00run_spec__2_spec__4___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___at___00run_spec__2(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___at___00run_spec__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__2(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___at___00run_spec__2___at___00TensorEngine_Ops_rmsnormGainVjp___at___00run_spec__3_spec__9(lean_object*, lean_object*, lean_object*, lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___at___00run_spec__2___at___00TensorEngine_Ops_rmsnormGainVjp___at___00run_spec__3_spec__9___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__3(lean_object*, lean_object*, lean_object*, lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_l2norm___at___00run_spec__4(lean_object*, double, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2norm___at___00run_spec__4___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__4(lean_object*, double, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__4___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_l2normGain___at___00run_spec__5(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2normGain___at___00run_spec__5___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__5(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__5___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_run___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "l2norm"};
static const lean_object* lp_TensorEngine_run___closed__0 = (const lean_object*)&lp_TensorEngine_run___closed__0_value;
static const lean_string_object lp_TensorEngine_run___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "rmsnorm_vjp"};
static const lean_object* lp_TensorEngine_run___closed__1 = (const lean_object*)&lp_TensorEngine_run___closed__1_value;
static const lean_string_object lp_TensorEngine_run___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "l2norm_vjp"};
static const lean_object* lp_TensorEngine_run___closed__2 = (const lean_object*)&lp_TensorEngine_run___closed__2_value;
static const lean_string_object lp_TensorEngine_run___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "unknown op '"};
static const lean_object* lp_TensorEngine_run___closed__3 = (const lean_object*)&lp_TensorEngine_run___closed__3_value;
static const lean_string_object lp_TensorEngine_run___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "'"};
static const lean_object* lp_TensorEngine_run___closed__4 = (const lean_object*)&lp_TensorEngine_run___closed__4_value;
LEAN_EXPORT lean_object* lp_TensorEngine_run(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_l2normGainVjp___at___00run_spec__1(lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2normGainVjp___at___00run_spec__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rmsnormGainVjp___at___00run_spec__3(lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnormGainVjp___at___00run_spec__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_main___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_run___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_main___closed__0 = (const lean_object*)&lp_TensorEngine_main___closed__0_value;
LEAN_EXPORT lean_object* _lean_main();
LEAN_EXPORT lean_object* lp_TensorEngine_main___boxed(lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1___lam__0(lean_object* v_w_1_, lean_object* v_x_2_, lean_object* v_j_3_){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; double v___x_6_; double v___x_7_; double v___x_8_; 
lean_inc(v_j_3_);
v___x_4_ = lean_apply_1(v_w_1_, v_j_3_);
v___x_5_ = lean_apply_1(v_x_2_, v_j_3_);
v___x_6_ = lean_unbox_float(v___x_4_);
lean_dec_ref(v___x_4_);
v___x_7_ = lean_unbox_float(v___x_5_);
lean_dec_ref(v___x_5_);
v___x_8_ = lean_float_mul(v___x_6_, v___x_7_);
return v___x_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1___lam__0___boxed(lean_object* v_w_9_, lean_object* v_x_10_, lean_object* v_j_11_){
_start:
{
double v_res_12_; lean_object* v_r_13_; 
v_res_12_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1___lam__0(v_w_9_, v_x_10_, v_j_11_);
v_r_13_ = lean_box_float(v_res_12_);
return v_r_13_;
}
}
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0_spec__1_spec__5(lean_object* v_f_14_, double v_x_15_, lean_object* v_x_16_){
_start:
{
if (lean_obj_tag(v_x_16_) == 0)
{
lean_dec_ref(v_f_14_);
return v_x_15_;
}
else
{
lean_object* v_head_17_; lean_object* v_tail_18_; lean_object* v___x_19_; double v___x_20_; double v___x_21_; 
v_head_17_ = lean_ctor_get(v_x_16_, 0);
lean_inc(v_head_17_);
v_tail_18_ = lean_ctor_get(v_x_16_, 1);
lean_inc(v_tail_18_);
lean_dec_ref_known(v_x_16_, 2);
lean_inc_ref(v_f_14_);
v___x_19_ = lean_apply_1(v_f_14_, v_head_17_);
v___x_20_ = lean_unbox_float(v___x_19_);
lean_dec_ref(v___x_19_);
v___x_21_ = lean_float_add(v_x_15_, v___x_20_);
v_x_15_ = v___x_21_;
v_x_16_ = v_tail_18_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0_spec__1_spec__5___boxed(lean_object* v_f_23_, lean_object* v_x_24_, lean_object* v_x_25_){
_start:
{
double v_x_6304__boxed_26_; double v_res_27_; lean_object* v_r_28_; 
v_x_6304__boxed_26_ = lean_unbox_float(v_x_24_);
lean_dec_ref(v_x_24_);
v_res_27_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0_spec__1_spec__5(v_f_23_, v_x_6304__boxed_26_, v_x_25_);
v_r_28_ = lean_box_float(v_res_27_);
return v_r_28_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0_spec__1___closed__0(void){
_start:
{
lean_object* v___x_29_; double v___x_30_; 
v___x_29_ = lean_unsigned_to_nat(0u);
v___x_30_ = lean_float_of_nat(v___x_29_);
return v___x_30_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0_spec__1(lean_object* v_n_31_, lean_object* v_f_32_){
_start:
{
double v___x_33_; lean_object* v___x_34_; double v___x_35_; 
v___x_33_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0_spec__1___closed__0, &lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0_spec__1___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0_spec__1___closed__0);
v___x_34_ = l_List_finRange(v_n_31_);
v___x_35_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0_spec__1_spec__5(v_f_32_, v___x_33_, v___x_34_);
return v___x_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0_spec__1___boxed(lean_object* v_n_36_, lean_object* v_f_37_){
_start:
{
double v_res_38_; lean_object* v_r_39_; 
v_res_38_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0_spec__1(v_n_36_, v_f_37_);
v_r_39_ = lean_box_float(v_res_38_);
return v_r_39_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1(lean_object* v_n_40_, lean_object* v_w_41_, lean_object* v_x_42_){
_start:
{
lean_object* v___f_43_; double v___x_44_; 
v___f_43_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1___lam__0___boxed), 3, 2);
lean_closure_set(v___f_43_, 0, v_w_41_);
lean_closure_set(v___f_43_, 1, v_x_42_);
v___x_44_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0_spec__1(v_n_40_, v___f_43_);
return v___x_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1___boxed(lean_object* v_n_45_, lean_object* v_w_46_, lean_object* v_x_47_){
_start:
{
double v_res_48_; lean_object* v_r_49_; 
v_res_48_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1(v_n_45_, v_w_46_, v_x_47_);
v_r_49_ = lean_box_float(v_res_48_);
return v_r_49_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0___lam__0(lean_object* v_x_50_, lean_object* v_j_51_){
_start:
{
lean_object* v___x_52_; double v___x_53_; double v___x_54_; double v___x_55_; 
v___x_52_ = lean_apply_1(v_x_50_, v_j_51_);
v___x_53_ = lean_unbox_float(v___x_52_);
v___x_54_ = lean_unbox_float(v___x_52_);
lean_dec_ref(v___x_52_);
v___x_55_ = lean_float_mul(v___x_53_, v___x_54_);
return v___x_55_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0___lam__0___boxed(lean_object* v_x_56_, lean_object* v_j_57_){
_start:
{
double v_res_58_; lean_object* v_r_59_; 
v_res_58_ = lp_TensorEngine_TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0___lam__0(v_x_56_, v_j_57_);
v_r_59_ = lean_box_float(v_res_58_);
return v_r_59_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0(lean_object* v_n_60_, lean_object* v_x_61_){
_start:
{
lean_object* v___f_62_; double v___x_63_; 
v___f_62_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0___lam__0___boxed), 2, 1);
lean_closure_set(v___f_62_, 0, v_x_61_);
v___x_63_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0_spec__1(v_n_60_, v___f_62_);
return v___x_63_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0___boxed(lean_object* v_n_64_, lean_object* v_x_65_){
_start:
{
double v_res_66_; lean_object* v_r_67_; 
v_res_66_ = lp_TensorEngine_TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0(v_n_64_, v_x_65_);
v_r_67_ = lean_box_float(v_res_66_);
return v_r_67_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___closed__0(void){
_start:
{
lean_object* v___x_68_; double v___x_69_; 
v___x_68_ = lean_unsigned_to_nat(1u);
v___x_69_ = lean_float_of_nat(v___x_68_);
return v___x_69_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0(lean_object* v_n_70_, double v_eps_71_, lean_object* v_u_72_, lean_object* v_x_73_, lean_object* v_i_74_){
_start:
{
double v___x_75_; double v___x_76_; double v_r_77_; lean_object* v___x_78_; double v___x_79_; double v___x_80_; double v___x_81_; double v___x_82_; lean_object* v___x_83_; double v___x_84_; double v___x_85_; double v___x_86_; double v___x_87_; double v___x_88_; double v___x_89_; double v___x_90_; 
lean_inc_ref_n(v_x_73_, 2);
lean_inc(v_n_70_);
v___x_75_ = lp_TensorEngine_TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0(v_n_70_, v_x_73_);
v___x_76_ = lean_float_add(v___x_75_, v_eps_71_);
v_r_77_ = sqrt(v___x_76_);
lean_inc_ref(v_u_72_);
lean_inc(v_i_74_);
v___x_78_ = lean_apply_1(v_u_72_, v_i_74_);
v___x_79_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___closed__0, &lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___closed__0);
v___x_80_ = lean_float_div(v___x_79_, v_r_77_);
v___x_81_ = lean_unbox_float(v___x_78_);
lean_dec_ref(v___x_78_);
v___x_82_ = lean_float_mul(v___x_81_, v___x_80_);
v___x_83_ = lean_apply_1(v_x_73_, v_i_74_);
v___x_84_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1(v_n_70_, v_u_72_, v_x_73_);
v___x_85_ = lean_float_mul(v_r_77_, v_r_77_);
v___x_86_ = lean_float_mul(v___x_85_, v_r_77_);
v___x_87_ = lean_float_div(v___x_84_, v___x_86_);
v___x_88_ = lean_unbox_float(v___x_83_);
lean_dec_ref(v___x_83_);
v___x_89_ = lean_float_mul(v___x_88_, v___x_87_);
v___x_90_ = lean_float_sub(v___x_82_, v___x_89_);
return v___x_90_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___boxed(lean_object* v_n_91_, lean_object* v_eps_92_, lean_object* v_u_93_, lean_object* v_x_94_, lean_object* v_i_95_){
_start:
{
double v_eps_boxed_96_; double v_res_97_; lean_object* v_r_98_; 
v_eps_boxed_96_ = lean_unbox_float(v_eps_92_);
lean_dec_ref(v_eps_92_);
v_res_97_ = lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0(v_n_91_, v_eps_boxed_96_, v_u_93_, v_x_94_, v_i_95_);
v_r_98_ = lean_box_float(v_res_97_);
return v_r_98_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__0(lean_object* v_fst_99_, double v_fst_100_, lean_object* v_fst_101_, lean_object* v_fst_102_, lean_object* v___y_103_){
_start:
{
double v___x_104_; 
v___x_104_ = lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0(v_fst_99_, v_fst_100_, v_fst_101_, v_fst_102_, v___y_103_);
return v___x_104_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__0___boxed(lean_object* v_fst_105_, lean_object* v_fst_106_, lean_object* v_fst_107_, lean_object* v_fst_108_, lean_object* v___y_109_){
_start:
{
double v_fst_6387__boxed_110_; double v_res_111_; lean_object* v_r_112_; 
v_fst_6387__boxed_110_ = lean_unbox_float(v_fst_106_);
lean_dec_ref(v_fst_106_);
v_res_111_ = lp_TensorEngine_run___lam__0(v_fst_105_, v_fst_6387__boxed_110_, v_fst_107_, v_fst_108_, v___y_109_);
v_r_112_ = lean_box_float(v_res_111_);
return v_r_112_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0___at___00TensorEngine_Ops_l2normGainVjp___at___00run_spec__1_spec__5_spec__12___lam__0(lean_object* v_dy_113_, lean_object* v_g_114_, lean_object* v_x_115_, lean_object* v_j_116_){
_start:
{
lean_object* v___x_117_; lean_object* v___x_118_; double v___x_119_; double v___x_120_; double v___x_121_; lean_object* v___x_122_; double v___x_123_; double v___x_124_; 
lean_inc_n(v_j_116_, 2);
v___x_117_ = lean_apply_1(v_dy_113_, v_j_116_);
v___x_118_ = lean_apply_1(v_g_114_, v_j_116_);
v___x_119_ = lean_unbox_float(v___x_117_);
lean_dec_ref(v___x_117_);
v___x_120_ = lean_unbox_float(v___x_118_);
lean_dec_ref(v___x_118_);
v___x_121_ = lean_float_mul(v___x_119_, v___x_120_);
v___x_122_ = lean_apply_1(v_x_115_, v_j_116_);
v___x_123_ = lean_unbox_float(v___x_122_);
lean_dec_ref(v___x_122_);
v___x_124_ = lean_float_mul(v___x_121_, v___x_123_);
return v___x_124_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0___at___00TensorEngine_Ops_l2normGainVjp___at___00run_spec__1_spec__5_spec__12___lam__0___boxed(lean_object* v_dy_125_, lean_object* v_g_126_, lean_object* v_x_127_, lean_object* v_j_128_){
_start:
{
double v_res_129_; lean_object* v_r_130_; 
v_res_129_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0___at___00TensorEngine_Ops_l2normGainVjp___at___00run_spec__1_spec__5_spec__12___lam__0(v_dy_125_, v_g_126_, v_x_127_, v_j_128_);
v_r_130_ = lean_box_float(v_res_129_);
return v_r_130_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0___at___00TensorEngine_Ops_l2normGainVjp___at___00run_spec__1_spec__5_spec__12(lean_object* v_dy_131_, lean_object* v_g_132_, lean_object* v_x_133_, lean_object* v_n_134_){
_start:
{
lean_object* v___f_135_; double v___x_136_; 
v___f_135_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0___at___00TensorEngine_Ops_l2normGainVjp___at___00run_spec__1_spec__5_spec__12___lam__0___boxed), 4, 3);
lean_closure_set(v___f_135_, 0, v_dy_131_);
lean_closure_set(v___f_135_, 1, v_g_132_);
lean_closure_set(v___f_135_, 2, v_x_133_);
v___x_136_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0_spec__1(v_n_134_, v___f_135_);
return v___x_136_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0___at___00TensorEngine_Ops_l2normGainVjp___at___00run_spec__1_spec__5_spec__12___boxed(lean_object* v_dy_137_, lean_object* v_g_138_, lean_object* v_x_139_, lean_object* v_n_140_){
_start:
{
double v_res_141_; lean_object* v_r_142_; 
v_res_141_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0___at___00TensorEngine_Ops_l2normGainVjp___at___00run_spec__1_spec__5_spec__12(v_dy_137_, v_g_138_, v_x_139_, v_n_140_);
v_r_142_ = lean_box_float(v_res_141_);
return v_r_142_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___at___00TensorEngine_Ops_l2normGainVjp___at___00run_spec__1_spec__5(lean_object* v_dy_143_, lean_object* v_g_144_, lean_object* v_x_145_, lean_object* v_n_146_, double v_eps_147_, lean_object* v_i_148_){
_start:
{
double v___x_149_; double v___x_150_; double v_r_151_; lean_object* v___x_152_; lean_object* v___x_153_; double v___x_154_; double v___x_155_; double v___x_156_; double v___x_157_; double v___x_158_; double v___x_159_; lean_object* v___x_160_; double v___x_161_; double v___x_162_; double v___x_163_; double v___x_164_; double v___x_165_; double v___x_166_; double v___x_167_; 
lean_inc_ref_n(v_x_145_, 2);
lean_inc(v_n_146_);
v___x_149_ = lp_TensorEngine_TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0(v_n_146_, v_x_145_);
v___x_150_ = lean_float_add(v___x_149_, v_eps_147_);
v_r_151_ = sqrt(v___x_150_);
lean_inc_ref(v_dy_143_);
lean_inc_n(v_i_148_, 2);
v___x_152_ = lean_apply_1(v_dy_143_, v_i_148_);
lean_inc_ref(v_g_144_);
v___x_153_ = lean_apply_1(v_g_144_, v_i_148_);
v___x_154_ = lean_unbox_float(v___x_152_);
lean_dec_ref(v___x_152_);
v___x_155_ = lean_unbox_float(v___x_153_);
lean_dec_ref(v___x_153_);
v___x_156_ = lean_float_mul(v___x_154_, v___x_155_);
v___x_157_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___closed__0, &lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___closed__0);
v___x_158_ = lean_float_div(v___x_157_, v_r_151_);
v___x_159_ = lean_float_mul(v___x_156_, v___x_158_);
v___x_160_ = lean_apply_1(v_x_145_, v_i_148_);
v___x_161_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0___at___00TensorEngine_Ops_l2normGainVjp___at___00run_spec__1_spec__5_spec__12(v_dy_143_, v_g_144_, v_x_145_, v_n_146_);
v___x_162_ = lean_float_mul(v_r_151_, v_r_151_);
v___x_163_ = lean_float_mul(v___x_162_, v_r_151_);
v___x_164_ = lean_float_div(v___x_161_, v___x_163_);
v___x_165_ = lean_unbox_float(v___x_160_);
lean_dec_ref(v___x_160_);
v___x_166_ = lean_float_mul(v___x_165_, v___x_164_);
v___x_167_ = lean_float_sub(v___x_159_, v___x_166_);
return v___x_167_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___at___00TensorEngine_Ops_l2normGainVjp___at___00run_spec__1_spec__5___boxed(lean_object* v_dy_168_, lean_object* v_g_169_, lean_object* v_x_170_, lean_object* v_n_171_, lean_object* v_eps_172_, lean_object* v_i_173_){
_start:
{
double v_eps_boxed_174_; double v_res_175_; lean_object* v_r_176_; 
v_eps_boxed_174_ = lean_unbox_float(v_eps_172_);
lean_dec_ref(v_eps_172_);
v_res_175_ = lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___at___00TensorEngine_Ops_l2normGainVjp___at___00run_spec__1_spec__5(v_dy_168_, v_g_169_, v_x_170_, v_n_171_, v_eps_boxed_174_, v_i_173_);
v_r_176_ = lean_box_float(v_res_175_);
return v_r_176_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__1(lean_object* v_fst_177_, lean_object* v_fst_178_, lean_object* v_fst_179_, lean_object* v_fst_180_, double v_fst_181_, lean_object* v___y_182_){
_start:
{
double v___x_183_; 
v___x_183_ = lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___at___00TensorEngine_Ops_l2normGainVjp___at___00run_spec__1_spec__5(v_fst_177_, v_fst_178_, v_fst_179_, v_fst_180_, v_fst_181_, v___y_182_);
return v___x_183_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__1___boxed(lean_object* v_fst_184_, lean_object* v_fst_185_, lean_object* v_fst_186_, lean_object* v_fst_187_, lean_object* v_fst_188_, lean_object* v___y_189_){
_start:
{
double v_fst_6466__boxed_190_; double v_res_191_; lean_object* v_r_192_; 
v_fst_6466__boxed_190_ = lean_unbox_float(v_fst_188_);
lean_dec_ref(v_fst_188_);
v_res_191_ = lp_TensorEngine_run___lam__1(v_fst_184_, v_fst_185_, v_fst_186_, v_fst_187_, v_fst_6466__boxed_190_, v___y_189_);
v_r_192_ = lean_box_float(v_res_191_);
return v_r_192_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnormVjp___at___00run_spec__2_spec__4(lean_object* v_n_193_, lean_object* v_x_194_){
_start:
{
lean_object* v___f_195_; double v___x_196_; double v___x_197_; double v___x_198_; 
v___f_195_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0___lam__0___boxed), 2, 1);
lean_closure_set(v___f_195_, 0, v_x_194_);
lean_inc(v_n_193_);
v___x_196_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0_spec__1(v_n_193_, v___f_195_);
v___x_197_ = lean_float_of_nat(v_n_193_);
v___x_198_ = lean_float_div(v___x_196_, v___x_197_);
return v___x_198_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnormVjp___at___00run_spec__2_spec__4___boxed(lean_object* v_n_199_, lean_object* v_x_200_){
_start:
{
double v_res_201_; lean_object* v_r_202_; 
v_res_201_ = lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnormVjp___at___00run_spec__2_spec__4(v_n_199_, v_x_200_);
v_r_202_ = lean_box_float(v_res_201_);
return v_r_202_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___at___00run_spec__2(lean_object* v_n_203_, double v_eps_204_, lean_object* v_u_205_, lean_object* v_x_206_, lean_object* v_i_207_){
_start:
{
double v___x_208_; double v___x_209_; double v_r_210_; lean_object* v___x_211_; double v___x_212_; double v___x_213_; double v___x_214_; double v___x_215_; lean_object* v___x_216_; double v___x_217_; double v___x_218_; double v___x_219_; double v___x_220_; double v___x_221_; double v___x_222_; double v___x_223_; double v___x_224_; double v___x_225_; 
lean_inc_ref_n(v_x_206_, 2);
lean_inc_n(v_n_203_, 2);
v___x_208_ = lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnormVjp___at___00run_spec__2_spec__4(v_n_203_, v_x_206_);
v___x_209_ = lean_float_add(v___x_208_, v_eps_204_);
v_r_210_ = sqrt(v___x_209_);
lean_inc_ref(v_u_205_);
lean_inc(v_i_207_);
v___x_211_ = lean_apply_1(v_u_205_, v_i_207_);
v___x_212_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___closed__0, &lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___closed__0);
v___x_213_ = lean_float_div(v___x_212_, v_r_210_);
v___x_214_ = lean_unbox_float(v___x_211_);
lean_dec_ref(v___x_211_);
v___x_215_ = lean_float_mul(v___x_214_, v___x_213_);
v___x_216_ = lean_apply_1(v_x_206_, v_i_207_);
v___x_217_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1(v_n_203_, v_u_205_, v_x_206_);
v___x_218_ = lean_float_of_nat(v_n_203_);
v___x_219_ = lean_float_mul(v_r_210_, v_r_210_);
v___x_220_ = lean_float_mul(v___x_219_, v_r_210_);
v___x_221_ = lean_float_mul(v___x_218_, v___x_220_);
v___x_222_ = lean_float_div(v___x_217_, v___x_221_);
v___x_223_ = lean_unbox_float(v___x_216_);
lean_dec_ref(v___x_216_);
v___x_224_ = lean_float_mul(v___x_223_, v___x_222_);
v___x_225_ = lean_float_sub(v___x_215_, v___x_224_);
return v___x_225_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___at___00run_spec__2___boxed(lean_object* v_n_226_, lean_object* v_eps_227_, lean_object* v_u_228_, lean_object* v_x_229_, lean_object* v_i_230_){
_start:
{
double v_eps_boxed_231_; double v_res_232_; lean_object* v_r_233_; 
v_eps_boxed_231_ = lean_unbox_float(v_eps_227_);
lean_dec_ref(v_eps_227_);
v_res_232_ = lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___at___00run_spec__2(v_n_226_, v_eps_boxed_231_, v_u_228_, v_x_229_, v_i_230_);
v_r_233_ = lean_box_float(v_res_232_);
return v_r_233_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__2(lean_object* v_fst_234_, double v_fst_235_, lean_object* v_fst_236_, lean_object* v_fst_237_, lean_object* v___y_238_){
_start:
{
double v___x_239_; 
v___x_239_ = lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___at___00run_spec__2(v_fst_234_, v_fst_235_, v_fst_236_, v_fst_237_, v___y_238_);
return v___x_239_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__2___boxed(lean_object* v_fst_240_, lean_object* v_fst_241_, lean_object* v_fst_242_, lean_object* v_fst_243_, lean_object* v___y_244_){
_start:
{
double v_fst_6528__boxed_245_; double v_res_246_; lean_object* v_r_247_; 
v_fst_6528__boxed_245_ = lean_unbox_float(v_fst_241_);
lean_dec_ref(v_fst_241_);
v_res_246_ = lp_TensorEngine_run___lam__2(v_fst_240_, v_fst_6528__boxed_245_, v_fst_242_, v_fst_243_, v___y_244_);
v_r_247_ = lean_box_float(v_res_246_);
return v_r_247_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___at___00run_spec__2___at___00TensorEngine_Ops_rmsnormGainVjp___at___00run_spec__3_spec__9(lean_object* v_dy_248_, lean_object* v_g_249_, lean_object* v_x_250_, lean_object* v_n_251_, double v_eps_252_, lean_object* v_i_253_){
_start:
{
double v___x_254_; double v___x_255_; double v_r_256_; lean_object* v___x_257_; lean_object* v___x_258_; double v___x_259_; double v___x_260_; double v___x_261_; double v___x_262_; double v___x_263_; double v___x_264_; lean_object* v___x_265_; double v___x_266_; double v___x_267_; double v___x_268_; double v___x_269_; double v___x_270_; double v___x_271_; double v___x_272_; double v___x_273_; double v___x_274_; 
lean_inc_ref_n(v_x_250_, 2);
lean_inc_n(v_n_251_, 2);
v___x_254_ = lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnormVjp___at___00run_spec__2_spec__4(v_n_251_, v_x_250_);
v___x_255_ = lean_float_add(v___x_254_, v_eps_252_);
v_r_256_ = sqrt(v___x_255_);
lean_inc_ref(v_dy_248_);
lean_inc_n(v_i_253_, 2);
v___x_257_ = lean_apply_1(v_dy_248_, v_i_253_);
lean_inc_ref(v_g_249_);
v___x_258_ = lean_apply_1(v_g_249_, v_i_253_);
v___x_259_ = lean_unbox_float(v___x_257_);
lean_dec_ref(v___x_257_);
v___x_260_ = lean_unbox_float(v___x_258_);
lean_dec_ref(v___x_258_);
v___x_261_ = lean_float_mul(v___x_259_, v___x_260_);
v___x_262_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___closed__0, &lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___closed__0);
v___x_263_ = lean_float_div(v___x_262_, v_r_256_);
v___x_264_ = lean_float_mul(v___x_261_, v___x_263_);
v___x_265_ = lean_apply_1(v_x_250_, v_i_253_);
v___x_266_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__1___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0___at___00TensorEngine_Ops_l2normGainVjp___at___00run_spec__1_spec__5_spec__12(v_dy_248_, v_g_249_, v_x_250_, v_n_251_);
v___x_267_ = lean_float_of_nat(v_n_251_);
v___x_268_ = lean_float_mul(v_r_256_, v_r_256_);
v___x_269_ = lean_float_mul(v___x_268_, v_r_256_);
v___x_270_ = lean_float_mul(v___x_267_, v___x_269_);
v___x_271_ = lean_float_div(v___x_266_, v___x_270_);
v___x_272_ = lean_unbox_float(v___x_265_);
lean_dec_ref(v___x_265_);
v___x_273_ = lean_float_mul(v___x_272_, v___x_271_);
v___x_274_ = lean_float_sub(v___x_264_, v___x_273_);
return v___x_274_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___at___00run_spec__2___at___00TensorEngine_Ops_rmsnormGainVjp___at___00run_spec__3_spec__9___boxed(lean_object* v_dy_275_, lean_object* v_g_276_, lean_object* v_x_277_, lean_object* v_n_278_, lean_object* v_eps_279_, lean_object* v_i_280_){
_start:
{
double v_eps_boxed_281_; double v_res_282_; lean_object* v_r_283_; 
v_eps_boxed_281_ = lean_unbox_float(v_eps_279_);
lean_dec_ref(v_eps_279_);
v_res_282_ = lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___at___00run_spec__2___at___00TensorEngine_Ops_rmsnormGainVjp___at___00run_spec__3_spec__9(v_dy_275_, v_g_276_, v_x_277_, v_n_278_, v_eps_boxed_281_, v_i_280_);
v_r_283_ = lean_box_float(v_res_282_);
return v_r_283_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__3(lean_object* v_fst_284_, lean_object* v_fst_285_, lean_object* v_fst_286_, lean_object* v_fst_287_, double v_fst_288_, lean_object* v___y_289_){
_start:
{
double v___x_290_; 
v___x_290_ = lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___at___00run_spec__2___at___00TensorEngine_Ops_rmsnormGainVjp___at___00run_spec__3_spec__9(v_fst_284_, v_fst_285_, v_fst_286_, v_fst_287_, v_fst_288_, v___y_289_);
return v___x_290_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__3___boxed(lean_object* v_fst_291_, lean_object* v_fst_292_, lean_object* v_fst_293_, lean_object* v_fst_294_, lean_object* v_fst_295_, lean_object* v___y_296_){
_start:
{
double v_fst_6591__boxed_297_; double v_res_298_; lean_object* v_r_299_; 
v_fst_6591__boxed_297_ = lean_unbox_float(v_fst_295_);
lean_dec_ref(v_fst_295_);
v_res_298_ = lp_TensorEngine_run___lam__3(v_fst_291_, v_fst_292_, v_fst_293_, v_fst_294_, v_fst_6591__boxed_297_, v___y_296_);
v_r_299_ = lean_box_float(v_res_298_);
return v_r_299_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_l2norm___at___00run_spec__4(lean_object* v_n_300_, double v_eps_301_, lean_object* v_x_302_, lean_object* v_i_303_){
_start:
{
lean_object* v___x_304_; double v___x_305_; double v___x_306_; double v___x_307_; double v___x_308_; double v___x_309_; double v___x_310_; double v___x_311_; 
lean_inc_ref(v_x_302_);
v___x_304_ = lean_apply_1(v_x_302_, v_i_303_);
v___x_305_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___closed__0, &lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___closed__0);
v___x_306_ = lp_TensorEngine_TensorEngine_Ops_sumSq___at___00TensorEngine_Ops_l2normVjp___at___00run_spec__0_spec__0(v_n_300_, v_x_302_);
v___x_307_ = lean_float_add(v___x_306_, v_eps_301_);
v___x_308_ = sqrt(v___x_307_);
v___x_309_ = lean_float_div(v___x_305_, v___x_308_);
v___x_310_ = lean_unbox_float(v___x_304_);
lean_dec_ref(v___x_304_);
v___x_311_ = lean_float_mul(v___x_310_, v___x_309_);
return v___x_311_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2norm___at___00run_spec__4___boxed(lean_object* v_n_312_, lean_object* v_eps_313_, lean_object* v_x_314_, lean_object* v_i_315_){
_start:
{
double v_eps_boxed_316_; double v_res_317_; lean_object* v_r_318_; 
v_eps_boxed_316_ = lean_unbox_float(v_eps_313_);
lean_dec_ref(v_eps_313_);
v_res_317_ = lp_TensorEngine_TensorEngine_Ops_l2norm___at___00run_spec__4(v_n_312_, v_eps_boxed_316_, v_x_314_, v_i_315_);
v_r_318_ = lean_box_float(v_res_317_);
return v_r_318_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__4(lean_object* v_fst_319_, double v_fst_320_, lean_object* v_fst_321_, lean_object* v___y_322_){
_start:
{
double v___x_323_; 
v___x_323_ = lp_TensorEngine_TensorEngine_Ops_l2norm___at___00run_spec__4(v_fst_319_, v_fst_320_, v_fst_321_, v___y_322_);
return v___x_323_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__4___boxed(lean_object* v_fst_324_, lean_object* v_fst_325_, lean_object* v_fst_326_, lean_object* v___y_327_){
_start:
{
double v_fst_6627__boxed_328_; double v_res_329_; lean_object* v_r_330_; 
v_fst_6627__boxed_328_ = lean_unbox_float(v_fst_325_);
lean_dec_ref(v_fst_325_);
v_res_329_ = lp_TensorEngine_run___lam__4(v_fst_324_, v_fst_6627__boxed_328_, v_fst_326_, v___y_327_);
v_r_330_ = lean_box_float(v_res_329_);
return v_r_330_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_l2normGain___at___00run_spec__5(lean_object* v_n_331_, double v_eps_332_, lean_object* v_g_333_, lean_object* v_x_334_, lean_object* v_i_335_){
_start:
{
double v___x_336_; lean_object* v___x_337_; double v___x_338_; double v___x_339_; 
lean_inc(v_i_335_);
v___x_336_ = lp_TensorEngine_TensorEngine_Ops_l2norm___at___00run_spec__4(v_n_331_, v_eps_332_, v_x_334_, v_i_335_);
v___x_337_ = lean_apply_1(v_g_333_, v_i_335_);
v___x_338_ = lean_unbox_float(v___x_337_);
lean_dec_ref(v___x_337_);
v___x_339_ = lean_float_mul(v___x_336_, v___x_338_);
return v___x_339_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2normGain___at___00run_spec__5___boxed(lean_object* v_n_340_, lean_object* v_eps_341_, lean_object* v_g_342_, lean_object* v_x_343_, lean_object* v_i_344_){
_start:
{
double v_eps_boxed_345_; double v_res_346_; lean_object* v_r_347_; 
v_eps_boxed_345_ = lean_unbox_float(v_eps_341_);
lean_dec_ref(v_eps_341_);
v_res_346_ = lp_TensorEngine_TensorEngine_Ops_l2normGain___at___00run_spec__5(v_n_340_, v_eps_boxed_345_, v_g_342_, v_x_343_, v_i_344_);
v_r_347_ = lean_box_float(v_res_346_);
return v_r_347_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__5(lean_object* v_fst_348_, double v_fst_349_, lean_object* v_fst_350_, lean_object* v_fst_351_, lean_object* v___y_352_){
_start:
{
double v___x_353_; 
v___x_353_ = lp_TensorEngine_TensorEngine_Ops_l2normGain___at___00run_spec__5(v_fst_348_, v_fst_349_, v_fst_350_, v_fst_351_, v___y_352_);
return v___x_353_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__5___boxed(lean_object* v_fst_354_, lean_object* v_fst_355_, lean_object* v_fst_356_, lean_object* v_fst_357_, lean_object* v___y_358_){
_start:
{
double v_fst_6649__boxed_359_; double v_res_360_; lean_object* v_r_361_; 
v_fst_6649__boxed_359_ = lean_unbox_float(v_fst_355_);
lean_dec_ref(v_fst_355_);
v_res_360_ = lp_TensorEngine_run___lam__5(v_fst_354_, v_fst_6649__boxed_359_, v_fst_356_, v_fst_357_, v___y_358_);
v_r_361_ = lean_box_float(v_res_360_);
return v_r_361_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run(lean_object* v_x_367_, lean_object* v_a_368_){
_start:
{
lean_object* v___x_369_; uint8_t v___x_370_; 
v___x_369_ = ((lean_object*)(lp_TensorEngine_run___closed__0));
v___x_370_ = lean_string_dec_eq(v_x_367_, v___x_369_);
if (v___x_370_ == 0)
{
lean_object* v___x_371_; uint8_t v___x_372_; 
v___x_371_ = ((lean_object*)(lp_TensorEngine_run___closed__1));
v___x_372_ = lean_string_dec_eq(v_x_367_, v___x_371_);
if (v___x_372_ == 0)
{
lean_object* v___x_373_; uint8_t v___x_374_; 
v___x_373_ = ((lean_object*)(lp_TensorEngine_run___closed__2));
v___x_374_ = lean_string_dec_eq(v_x_367_, v___x_373_);
if (v___x_374_ == 0)
{
lean_object* v___x_375_; lean_object* v___x_376_; lean_object* v___x_377_; lean_object* v___x_378_; lean_object* v___x_379_; 
lean_dec(v_a_368_);
v___x_375_ = ((lean_object*)(lp_TensorEngine_run___closed__3));
v___x_376_ = lean_string_append(v___x_375_, v_x_367_);
v___x_377_ = ((lean_object*)(lp_TensorEngine_run___closed__4));
v___x_378_ = lean_string_append(v___x_376_, v___x_377_);
v___x_379_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_379_, 0, v___x_378_);
return v___x_379_;
}
else
{
lean_object* v___x_380_; 
v___x_380_ = lp_TensorEngine_PrimCheck_nat(v_a_368_);
if (lean_obj_tag(v___x_380_) == 0)
{
lean_object* v_a_381_; lean_object* v___x_383_; uint8_t v_isShared_384_; uint8_t v_isSharedCheck_388_; 
v_a_381_ = lean_ctor_get(v___x_380_, 0);
v_isSharedCheck_388_ = !lean_is_exclusive(v___x_380_);
if (v_isSharedCheck_388_ == 0)
{
v___x_383_ = v___x_380_;
v_isShared_384_ = v_isSharedCheck_388_;
goto v_resetjp_382_;
}
else
{
lean_inc(v_a_381_);
lean_dec(v___x_380_);
v___x_383_ = lean_box(0);
v_isShared_384_ = v_isSharedCheck_388_;
goto v_resetjp_382_;
}
v_resetjp_382_:
{
lean_object* v___x_386_; 
if (v_isShared_384_ == 0)
{
v___x_386_ = v___x_383_;
goto v_reusejp_385_;
}
else
{
lean_object* v_reuseFailAlloc_387_; 
v_reuseFailAlloc_387_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_387_, 0, v_a_381_);
v___x_386_ = v_reuseFailAlloc_387_;
goto v_reusejp_385_;
}
v_reusejp_385_:
{
return v___x_386_;
}
}
}
else
{
lean_object* v_a_389_; lean_object* v_fst_390_; lean_object* v_snd_391_; lean_object* v___x_392_; 
v_a_389_ = lean_ctor_get(v___x_380_, 0);
lean_inc(v_a_389_);
lean_dec_ref_known(v___x_380_, 1);
v_fst_390_ = lean_ctor_get(v_a_389_, 0);
lean_inc(v_fst_390_);
v_snd_391_ = lean_ctor_get(v_a_389_, 1);
lean_inc(v_snd_391_);
lean_dec(v_a_389_);
v___x_392_ = lp_TensorEngine_PrimCheck_float(v_snd_391_);
if (lean_obj_tag(v___x_392_) == 0)
{
lean_object* v_a_393_; lean_object* v___x_395_; uint8_t v_isShared_396_; uint8_t v_isSharedCheck_400_; 
lean_dec(v_fst_390_);
v_a_393_ = lean_ctor_get(v___x_392_, 0);
v_isSharedCheck_400_ = !lean_is_exclusive(v___x_392_);
if (v_isSharedCheck_400_ == 0)
{
v___x_395_ = v___x_392_;
v_isShared_396_ = v_isSharedCheck_400_;
goto v_resetjp_394_;
}
else
{
lean_inc(v_a_393_);
lean_dec(v___x_392_);
v___x_395_ = lean_box(0);
v_isShared_396_ = v_isSharedCheck_400_;
goto v_resetjp_394_;
}
v_resetjp_394_:
{
lean_object* v___x_398_; 
if (v_isShared_396_ == 0)
{
v___x_398_ = v___x_395_;
goto v_reusejp_397_;
}
else
{
lean_object* v_reuseFailAlloc_399_; 
v_reuseFailAlloc_399_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_399_, 0, v_a_393_);
v___x_398_ = v_reuseFailAlloc_399_;
goto v_reusejp_397_;
}
v_reusejp_397_:
{
return v___x_398_;
}
}
}
else
{
lean_object* v_a_401_; lean_object* v_fst_402_; lean_object* v_snd_403_; lean_object* v___x_404_; 
v_a_401_ = lean_ctor_get(v___x_392_, 0);
lean_inc(v_a_401_);
lean_dec_ref_known(v___x_392_, 1);
v_fst_402_ = lean_ctor_get(v_a_401_, 0);
lean_inc(v_fst_402_);
v_snd_403_ = lean_ctor_get(v_a_401_, 1);
lean_inc(v_snd_403_);
lean_dec(v_a_401_);
v___x_404_ = lp_TensorEngine_PrimCheck_nat(v_snd_403_);
if (lean_obj_tag(v___x_404_) == 0)
{
lean_object* v_a_405_; lean_object* v___x_407_; uint8_t v_isShared_408_; uint8_t v_isSharedCheck_412_; 
lean_dec(v_fst_402_);
lean_dec(v_fst_390_);
v_a_405_ = lean_ctor_get(v___x_404_, 0);
v_isSharedCheck_412_ = !lean_is_exclusive(v___x_404_);
if (v_isSharedCheck_412_ == 0)
{
v___x_407_ = v___x_404_;
v_isShared_408_ = v_isSharedCheck_412_;
goto v_resetjp_406_;
}
else
{
lean_inc(v_a_405_);
lean_dec(v___x_404_);
v___x_407_ = lean_box(0);
v_isShared_408_ = v_isSharedCheck_412_;
goto v_resetjp_406_;
}
v_resetjp_406_:
{
lean_object* v___x_410_; 
if (v_isShared_408_ == 0)
{
v___x_410_ = v___x_407_;
goto v_reusejp_409_;
}
else
{
lean_object* v_reuseFailAlloc_411_; 
v_reuseFailAlloc_411_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_411_, 0, v_a_405_);
v___x_410_ = v_reuseFailAlloc_411_;
goto v_reusejp_409_;
}
v_reusejp_409_:
{
return v___x_410_;
}
}
}
else
{
lean_object* v_a_413_; lean_object* v_fst_414_; lean_object* v_snd_415_; lean_object* v___x_416_; uint8_t v___x_417_; 
v_a_413_ = lean_ctor_get(v___x_404_, 0);
lean_inc(v_a_413_);
lean_dec_ref_known(v___x_404_, 1);
v_fst_414_ = lean_ctor_get(v_a_413_, 0);
lean_inc(v_fst_414_);
v_snd_415_ = lean_ctor_get(v_a_413_, 1);
lean_inc(v_snd_415_);
lean_dec(v_a_413_);
v___x_416_ = lean_unsigned_to_nat(1u);
v___x_417_ = lean_nat_dec_eq(v_fst_414_, v___x_416_);
lean_dec(v_fst_414_);
if (v___x_417_ == 0)
{
lean_object* v___x_418_; 
lean_inc(v_fst_390_);
v___x_418_ = lp_TensorEngine_PrimCheck_vector(v_fst_390_, v_snd_415_);
if (lean_obj_tag(v___x_418_) == 0)
{
lean_object* v_a_419_; lean_object* v___x_421_; uint8_t v_isShared_422_; uint8_t v_isSharedCheck_426_; 
lean_dec(v_fst_402_);
lean_dec(v_fst_390_);
v_a_419_ = lean_ctor_get(v___x_418_, 0);
v_isSharedCheck_426_ = !lean_is_exclusive(v___x_418_);
if (v_isSharedCheck_426_ == 0)
{
v___x_421_ = v___x_418_;
v_isShared_422_ = v_isSharedCheck_426_;
goto v_resetjp_420_;
}
else
{
lean_inc(v_a_419_);
lean_dec(v___x_418_);
v___x_421_ = lean_box(0);
v_isShared_422_ = v_isSharedCheck_426_;
goto v_resetjp_420_;
}
v_resetjp_420_:
{
lean_object* v___x_424_; 
if (v_isShared_422_ == 0)
{
v___x_424_ = v___x_421_;
goto v_reusejp_423_;
}
else
{
lean_object* v_reuseFailAlloc_425_; 
v_reuseFailAlloc_425_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_425_, 0, v_a_419_);
v___x_424_ = v_reuseFailAlloc_425_;
goto v_reusejp_423_;
}
v_reusejp_423_:
{
return v___x_424_;
}
}
}
else
{
lean_object* v_a_427_; lean_object* v_fst_428_; lean_object* v_snd_429_; lean_object* v___x_430_; 
v_a_427_ = lean_ctor_get(v___x_418_, 0);
lean_inc(v_a_427_);
lean_dec_ref_known(v___x_418_, 1);
v_fst_428_ = lean_ctor_get(v_a_427_, 0);
lean_inc(v_fst_428_);
v_snd_429_ = lean_ctor_get(v_a_427_, 1);
lean_inc(v_snd_429_);
lean_dec(v_a_427_);
lean_inc(v_fst_390_);
v___x_430_ = lp_TensorEngine_PrimCheck_vector(v_fst_390_, v_snd_429_);
if (lean_obj_tag(v___x_430_) == 0)
{
lean_object* v_a_431_; lean_object* v___x_433_; uint8_t v_isShared_434_; uint8_t v_isSharedCheck_438_; 
lean_dec(v_fst_428_);
lean_dec(v_fst_402_);
lean_dec(v_fst_390_);
v_a_431_ = lean_ctor_get(v___x_430_, 0);
v_isSharedCheck_438_ = !lean_is_exclusive(v___x_430_);
if (v_isSharedCheck_438_ == 0)
{
v___x_433_ = v___x_430_;
v_isShared_434_ = v_isSharedCheck_438_;
goto v_resetjp_432_;
}
else
{
lean_inc(v_a_431_);
lean_dec(v___x_430_);
v___x_433_ = lean_box(0);
v_isShared_434_ = v_isSharedCheck_438_;
goto v_resetjp_432_;
}
v_resetjp_432_:
{
lean_object* v___x_436_; 
if (v_isShared_434_ == 0)
{
v___x_436_ = v___x_433_;
goto v_reusejp_435_;
}
else
{
lean_object* v_reuseFailAlloc_437_; 
v_reuseFailAlloc_437_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_437_, 0, v_a_431_);
v___x_436_ = v_reuseFailAlloc_437_;
goto v_reusejp_435_;
}
v_reusejp_435_:
{
return v___x_436_;
}
}
}
else
{
lean_object* v_a_439_; lean_object* v___x_441_; uint8_t v_isShared_442_; uint8_t v_isSharedCheck_457_; 
v_a_439_ = lean_ctor_get(v___x_430_, 0);
v_isSharedCheck_457_ = !lean_is_exclusive(v___x_430_);
if (v_isSharedCheck_457_ == 0)
{
v___x_441_ = v___x_430_;
v_isShared_442_ = v_isSharedCheck_457_;
goto v_resetjp_440_;
}
else
{
lean_inc(v_a_439_);
lean_dec(v___x_430_);
v___x_441_ = lean_box(0);
v_isShared_442_ = v_isSharedCheck_457_;
goto v_resetjp_440_;
}
v_resetjp_440_:
{
lean_object* v_fst_443_; lean_object* v_snd_444_; lean_object* v___x_446_; uint8_t v_isShared_447_; uint8_t v_isSharedCheck_456_; 
v_fst_443_ = lean_ctor_get(v_a_439_, 0);
v_snd_444_ = lean_ctor_get(v_a_439_, 1);
v_isSharedCheck_456_ = !lean_is_exclusive(v_a_439_);
if (v_isSharedCheck_456_ == 0)
{
v___x_446_ = v_a_439_;
v_isShared_447_ = v_isSharedCheck_456_;
goto v_resetjp_445_;
}
else
{
lean_inc(v_snd_444_);
lean_inc(v_fst_443_);
lean_dec(v_a_439_);
v___x_446_ = lean_box(0);
v_isShared_447_ = v_isSharedCheck_456_;
goto v_resetjp_445_;
}
v_resetjp_445_:
{
lean_object* v___f_448_; lean_object* v___x_449_; lean_object* v___x_451_; 
lean_inc(v_fst_390_);
v___f_448_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__0___boxed), 5, 4);
lean_closure_set(v___f_448_, 0, v_fst_390_);
lean_closure_set(v___f_448_, 1, v_fst_402_);
lean_closure_set(v___f_448_, 2, v_fst_428_);
lean_closure_set(v___f_448_, 3, v_fst_443_);
v___x_449_ = lp_TensorEngine_PrimCheck_values(v_fst_390_, v___f_448_);
if (v_isShared_447_ == 0)
{
lean_ctor_set(v___x_446_, 0, v___x_449_);
v___x_451_ = v___x_446_;
goto v_reusejp_450_;
}
else
{
lean_object* v_reuseFailAlloc_455_; 
v_reuseFailAlloc_455_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_455_, 0, v___x_449_);
lean_ctor_set(v_reuseFailAlloc_455_, 1, v_snd_444_);
v___x_451_ = v_reuseFailAlloc_455_;
goto v_reusejp_450_;
}
v_reusejp_450_:
{
lean_object* v___x_453_; 
if (v_isShared_442_ == 0)
{
lean_ctor_set(v___x_441_, 0, v___x_451_);
v___x_453_ = v___x_441_;
goto v_reusejp_452_;
}
else
{
lean_object* v_reuseFailAlloc_454_; 
v_reuseFailAlloc_454_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_454_, 0, v___x_451_);
v___x_453_ = v_reuseFailAlloc_454_;
goto v_reusejp_452_;
}
v_reusejp_452_:
{
return v___x_453_;
}
}
}
}
}
}
}
else
{
lean_object* v___x_458_; 
lean_inc(v_fst_390_);
v___x_458_ = lp_TensorEngine_PrimCheck_vector(v_fst_390_, v_snd_415_);
if (lean_obj_tag(v___x_458_) == 0)
{
lean_object* v_a_459_; lean_object* v___x_461_; uint8_t v_isShared_462_; uint8_t v_isSharedCheck_466_; 
lean_dec(v_fst_402_);
lean_dec(v_fst_390_);
v_a_459_ = lean_ctor_get(v___x_458_, 0);
v_isSharedCheck_466_ = !lean_is_exclusive(v___x_458_);
if (v_isSharedCheck_466_ == 0)
{
v___x_461_ = v___x_458_;
v_isShared_462_ = v_isSharedCheck_466_;
goto v_resetjp_460_;
}
else
{
lean_inc(v_a_459_);
lean_dec(v___x_458_);
v___x_461_ = lean_box(0);
v_isShared_462_ = v_isSharedCheck_466_;
goto v_resetjp_460_;
}
v_resetjp_460_:
{
lean_object* v___x_464_; 
if (v_isShared_462_ == 0)
{
v___x_464_ = v___x_461_;
goto v_reusejp_463_;
}
else
{
lean_object* v_reuseFailAlloc_465_; 
v_reuseFailAlloc_465_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_465_, 0, v_a_459_);
v___x_464_ = v_reuseFailAlloc_465_;
goto v_reusejp_463_;
}
v_reusejp_463_:
{
return v___x_464_;
}
}
}
else
{
lean_object* v_a_467_; lean_object* v_fst_468_; lean_object* v_snd_469_; lean_object* v___x_470_; 
v_a_467_ = lean_ctor_get(v___x_458_, 0);
lean_inc(v_a_467_);
lean_dec_ref_known(v___x_458_, 1);
v_fst_468_ = lean_ctor_get(v_a_467_, 0);
lean_inc(v_fst_468_);
v_snd_469_ = lean_ctor_get(v_a_467_, 1);
lean_inc(v_snd_469_);
lean_dec(v_a_467_);
lean_inc(v_fst_390_);
v___x_470_ = lp_TensorEngine_PrimCheck_vector(v_fst_390_, v_snd_469_);
if (lean_obj_tag(v___x_470_) == 0)
{
lean_object* v_a_471_; lean_object* v___x_473_; uint8_t v_isShared_474_; uint8_t v_isSharedCheck_478_; 
lean_dec(v_fst_468_);
lean_dec(v_fst_402_);
lean_dec(v_fst_390_);
v_a_471_ = lean_ctor_get(v___x_470_, 0);
v_isSharedCheck_478_ = !lean_is_exclusive(v___x_470_);
if (v_isSharedCheck_478_ == 0)
{
v___x_473_ = v___x_470_;
v_isShared_474_ = v_isSharedCheck_478_;
goto v_resetjp_472_;
}
else
{
lean_inc(v_a_471_);
lean_dec(v___x_470_);
v___x_473_ = lean_box(0);
v_isShared_474_ = v_isSharedCheck_478_;
goto v_resetjp_472_;
}
v_resetjp_472_:
{
lean_object* v___x_476_; 
if (v_isShared_474_ == 0)
{
v___x_476_ = v___x_473_;
goto v_reusejp_475_;
}
else
{
lean_object* v_reuseFailAlloc_477_; 
v_reuseFailAlloc_477_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_477_, 0, v_a_471_);
v___x_476_ = v_reuseFailAlloc_477_;
goto v_reusejp_475_;
}
v_reusejp_475_:
{
return v___x_476_;
}
}
}
else
{
lean_object* v_a_479_; lean_object* v_fst_480_; lean_object* v_snd_481_; lean_object* v___x_482_; 
v_a_479_ = lean_ctor_get(v___x_470_, 0);
lean_inc(v_a_479_);
lean_dec_ref_known(v___x_470_, 1);
v_fst_480_ = lean_ctor_get(v_a_479_, 0);
lean_inc(v_fst_480_);
v_snd_481_ = lean_ctor_get(v_a_479_, 1);
lean_inc(v_snd_481_);
lean_dec(v_a_479_);
lean_inc(v_fst_390_);
v___x_482_ = lp_TensorEngine_PrimCheck_vector(v_fst_390_, v_snd_481_);
if (lean_obj_tag(v___x_482_) == 0)
{
lean_object* v_a_483_; lean_object* v___x_485_; uint8_t v_isShared_486_; uint8_t v_isSharedCheck_490_; 
lean_dec(v_fst_480_);
lean_dec(v_fst_468_);
lean_dec(v_fst_402_);
lean_dec(v_fst_390_);
v_a_483_ = lean_ctor_get(v___x_482_, 0);
v_isSharedCheck_490_ = !lean_is_exclusive(v___x_482_);
if (v_isSharedCheck_490_ == 0)
{
v___x_485_ = v___x_482_;
v_isShared_486_ = v_isSharedCheck_490_;
goto v_resetjp_484_;
}
else
{
lean_inc(v_a_483_);
lean_dec(v___x_482_);
v___x_485_ = lean_box(0);
v_isShared_486_ = v_isSharedCheck_490_;
goto v_resetjp_484_;
}
v_resetjp_484_:
{
lean_object* v___x_488_; 
if (v_isShared_486_ == 0)
{
v___x_488_ = v___x_485_;
goto v_reusejp_487_;
}
else
{
lean_object* v_reuseFailAlloc_489_; 
v_reuseFailAlloc_489_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_489_, 0, v_a_483_);
v___x_488_ = v_reuseFailAlloc_489_;
goto v_reusejp_487_;
}
v_reusejp_487_:
{
return v___x_488_;
}
}
}
else
{
lean_object* v_a_491_; lean_object* v___x_493_; uint8_t v_isShared_494_; uint8_t v_isSharedCheck_509_; 
v_a_491_ = lean_ctor_get(v___x_482_, 0);
v_isSharedCheck_509_ = !lean_is_exclusive(v___x_482_);
if (v_isSharedCheck_509_ == 0)
{
v___x_493_ = v___x_482_;
v_isShared_494_ = v_isSharedCheck_509_;
goto v_resetjp_492_;
}
else
{
lean_inc(v_a_491_);
lean_dec(v___x_482_);
v___x_493_ = lean_box(0);
v_isShared_494_ = v_isSharedCheck_509_;
goto v_resetjp_492_;
}
v_resetjp_492_:
{
lean_object* v_fst_495_; lean_object* v_snd_496_; lean_object* v___x_498_; uint8_t v_isShared_499_; uint8_t v_isSharedCheck_508_; 
v_fst_495_ = lean_ctor_get(v_a_491_, 0);
v_snd_496_ = lean_ctor_get(v_a_491_, 1);
v_isSharedCheck_508_ = !lean_is_exclusive(v_a_491_);
if (v_isSharedCheck_508_ == 0)
{
v___x_498_ = v_a_491_;
v_isShared_499_ = v_isSharedCheck_508_;
goto v_resetjp_497_;
}
else
{
lean_inc(v_snd_496_);
lean_inc(v_fst_495_);
lean_dec(v_a_491_);
v___x_498_ = lean_box(0);
v_isShared_499_ = v_isSharedCheck_508_;
goto v_resetjp_497_;
}
v_resetjp_497_:
{
lean_object* v___f_500_; lean_object* v___x_501_; lean_object* v___x_503_; 
lean_inc(v_fst_390_);
v___f_500_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__1___boxed), 6, 5);
lean_closure_set(v___f_500_, 0, v_fst_480_);
lean_closure_set(v___f_500_, 1, v_fst_468_);
lean_closure_set(v___f_500_, 2, v_fst_495_);
lean_closure_set(v___f_500_, 3, v_fst_390_);
lean_closure_set(v___f_500_, 4, v_fst_402_);
v___x_501_ = lp_TensorEngine_PrimCheck_values(v_fst_390_, v___f_500_);
if (v_isShared_499_ == 0)
{
lean_ctor_set(v___x_498_, 0, v___x_501_);
v___x_503_ = v___x_498_;
goto v_reusejp_502_;
}
else
{
lean_object* v_reuseFailAlloc_507_; 
v_reuseFailAlloc_507_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_507_, 0, v___x_501_);
lean_ctor_set(v_reuseFailAlloc_507_, 1, v_snd_496_);
v___x_503_ = v_reuseFailAlloc_507_;
goto v_reusejp_502_;
}
v_reusejp_502_:
{
lean_object* v___x_505_; 
if (v_isShared_494_ == 0)
{
lean_ctor_set(v___x_493_, 0, v___x_503_);
v___x_505_ = v___x_493_;
goto v_reusejp_504_;
}
else
{
lean_object* v_reuseFailAlloc_506_; 
v_reuseFailAlloc_506_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_506_, 0, v___x_503_);
v___x_505_ = v_reuseFailAlloc_506_;
goto v_reusejp_504_;
}
v_reusejp_504_:
{
return v___x_505_;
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
else
{
lean_object* v___x_510_; 
v___x_510_ = lp_TensorEngine_PrimCheck_nat(v_a_368_);
if (lean_obj_tag(v___x_510_) == 0)
{
lean_object* v_a_511_; lean_object* v___x_513_; uint8_t v_isShared_514_; uint8_t v_isSharedCheck_518_; 
v_a_511_ = lean_ctor_get(v___x_510_, 0);
v_isSharedCheck_518_ = !lean_is_exclusive(v___x_510_);
if (v_isSharedCheck_518_ == 0)
{
v___x_513_ = v___x_510_;
v_isShared_514_ = v_isSharedCheck_518_;
goto v_resetjp_512_;
}
else
{
lean_inc(v_a_511_);
lean_dec(v___x_510_);
v___x_513_ = lean_box(0);
v_isShared_514_ = v_isSharedCheck_518_;
goto v_resetjp_512_;
}
v_resetjp_512_:
{
lean_object* v___x_516_; 
if (v_isShared_514_ == 0)
{
v___x_516_ = v___x_513_;
goto v_reusejp_515_;
}
else
{
lean_object* v_reuseFailAlloc_517_; 
v_reuseFailAlloc_517_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_517_, 0, v_a_511_);
v___x_516_ = v_reuseFailAlloc_517_;
goto v_reusejp_515_;
}
v_reusejp_515_:
{
return v___x_516_;
}
}
}
else
{
lean_object* v_a_519_; lean_object* v_fst_520_; lean_object* v_snd_521_; lean_object* v___x_522_; 
v_a_519_ = lean_ctor_get(v___x_510_, 0);
lean_inc(v_a_519_);
lean_dec_ref_known(v___x_510_, 1);
v_fst_520_ = lean_ctor_get(v_a_519_, 0);
lean_inc(v_fst_520_);
v_snd_521_ = lean_ctor_get(v_a_519_, 1);
lean_inc(v_snd_521_);
lean_dec(v_a_519_);
v___x_522_ = lp_TensorEngine_PrimCheck_float(v_snd_521_);
if (lean_obj_tag(v___x_522_) == 0)
{
lean_object* v_a_523_; lean_object* v___x_525_; uint8_t v_isShared_526_; uint8_t v_isSharedCheck_530_; 
lean_dec(v_fst_520_);
v_a_523_ = lean_ctor_get(v___x_522_, 0);
v_isSharedCheck_530_ = !lean_is_exclusive(v___x_522_);
if (v_isSharedCheck_530_ == 0)
{
v___x_525_ = v___x_522_;
v_isShared_526_ = v_isSharedCheck_530_;
goto v_resetjp_524_;
}
else
{
lean_inc(v_a_523_);
lean_dec(v___x_522_);
v___x_525_ = lean_box(0);
v_isShared_526_ = v_isSharedCheck_530_;
goto v_resetjp_524_;
}
v_resetjp_524_:
{
lean_object* v___x_528_; 
if (v_isShared_526_ == 0)
{
v___x_528_ = v___x_525_;
goto v_reusejp_527_;
}
else
{
lean_object* v_reuseFailAlloc_529_; 
v_reuseFailAlloc_529_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_529_, 0, v_a_523_);
v___x_528_ = v_reuseFailAlloc_529_;
goto v_reusejp_527_;
}
v_reusejp_527_:
{
return v___x_528_;
}
}
}
else
{
lean_object* v_a_531_; lean_object* v_fst_532_; lean_object* v_snd_533_; lean_object* v___x_534_; 
v_a_531_ = lean_ctor_get(v___x_522_, 0);
lean_inc(v_a_531_);
lean_dec_ref_known(v___x_522_, 1);
v_fst_532_ = lean_ctor_get(v_a_531_, 0);
lean_inc(v_fst_532_);
v_snd_533_ = lean_ctor_get(v_a_531_, 1);
lean_inc(v_snd_533_);
lean_dec(v_a_531_);
v___x_534_ = lp_TensorEngine_PrimCheck_nat(v_snd_533_);
if (lean_obj_tag(v___x_534_) == 0)
{
lean_object* v_a_535_; lean_object* v___x_537_; uint8_t v_isShared_538_; uint8_t v_isSharedCheck_542_; 
lean_dec(v_fst_532_);
lean_dec(v_fst_520_);
v_a_535_ = lean_ctor_get(v___x_534_, 0);
v_isSharedCheck_542_ = !lean_is_exclusive(v___x_534_);
if (v_isSharedCheck_542_ == 0)
{
v___x_537_ = v___x_534_;
v_isShared_538_ = v_isSharedCheck_542_;
goto v_resetjp_536_;
}
else
{
lean_inc(v_a_535_);
lean_dec(v___x_534_);
v___x_537_ = lean_box(0);
v_isShared_538_ = v_isSharedCheck_542_;
goto v_resetjp_536_;
}
v_resetjp_536_:
{
lean_object* v___x_540_; 
if (v_isShared_538_ == 0)
{
v___x_540_ = v___x_537_;
goto v_reusejp_539_;
}
else
{
lean_object* v_reuseFailAlloc_541_; 
v_reuseFailAlloc_541_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_541_, 0, v_a_535_);
v___x_540_ = v_reuseFailAlloc_541_;
goto v_reusejp_539_;
}
v_reusejp_539_:
{
return v___x_540_;
}
}
}
else
{
lean_object* v_a_543_; lean_object* v_fst_544_; lean_object* v_snd_545_; lean_object* v___x_546_; uint8_t v___x_547_; 
v_a_543_ = lean_ctor_get(v___x_534_, 0);
lean_inc(v_a_543_);
lean_dec_ref_known(v___x_534_, 1);
v_fst_544_ = lean_ctor_get(v_a_543_, 0);
lean_inc(v_fst_544_);
v_snd_545_ = lean_ctor_get(v_a_543_, 1);
lean_inc(v_snd_545_);
lean_dec(v_a_543_);
v___x_546_ = lean_unsigned_to_nat(1u);
v___x_547_ = lean_nat_dec_eq(v_fst_544_, v___x_546_);
lean_dec(v_fst_544_);
if (v___x_547_ == 0)
{
lean_object* v___x_548_; 
lean_inc(v_fst_520_);
v___x_548_ = lp_TensorEngine_PrimCheck_vector(v_fst_520_, v_snd_545_);
if (lean_obj_tag(v___x_548_) == 0)
{
lean_object* v_a_549_; lean_object* v___x_551_; uint8_t v_isShared_552_; uint8_t v_isSharedCheck_556_; 
lean_dec(v_fst_532_);
lean_dec(v_fst_520_);
v_a_549_ = lean_ctor_get(v___x_548_, 0);
v_isSharedCheck_556_ = !lean_is_exclusive(v___x_548_);
if (v_isSharedCheck_556_ == 0)
{
v___x_551_ = v___x_548_;
v_isShared_552_ = v_isSharedCheck_556_;
goto v_resetjp_550_;
}
else
{
lean_inc(v_a_549_);
lean_dec(v___x_548_);
v___x_551_ = lean_box(0);
v_isShared_552_ = v_isSharedCheck_556_;
goto v_resetjp_550_;
}
v_resetjp_550_:
{
lean_object* v___x_554_; 
if (v_isShared_552_ == 0)
{
v___x_554_ = v___x_551_;
goto v_reusejp_553_;
}
else
{
lean_object* v_reuseFailAlloc_555_; 
v_reuseFailAlloc_555_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_555_, 0, v_a_549_);
v___x_554_ = v_reuseFailAlloc_555_;
goto v_reusejp_553_;
}
v_reusejp_553_:
{
return v___x_554_;
}
}
}
else
{
lean_object* v_a_557_; lean_object* v_fst_558_; lean_object* v_snd_559_; lean_object* v___x_560_; 
v_a_557_ = lean_ctor_get(v___x_548_, 0);
lean_inc(v_a_557_);
lean_dec_ref_known(v___x_548_, 1);
v_fst_558_ = lean_ctor_get(v_a_557_, 0);
lean_inc(v_fst_558_);
v_snd_559_ = lean_ctor_get(v_a_557_, 1);
lean_inc(v_snd_559_);
lean_dec(v_a_557_);
lean_inc(v_fst_520_);
v___x_560_ = lp_TensorEngine_PrimCheck_vector(v_fst_520_, v_snd_559_);
if (lean_obj_tag(v___x_560_) == 0)
{
lean_object* v_a_561_; lean_object* v___x_563_; uint8_t v_isShared_564_; uint8_t v_isSharedCheck_568_; 
lean_dec(v_fst_558_);
lean_dec(v_fst_532_);
lean_dec(v_fst_520_);
v_a_561_ = lean_ctor_get(v___x_560_, 0);
v_isSharedCheck_568_ = !lean_is_exclusive(v___x_560_);
if (v_isSharedCheck_568_ == 0)
{
v___x_563_ = v___x_560_;
v_isShared_564_ = v_isSharedCheck_568_;
goto v_resetjp_562_;
}
else
{
lean_inc(v_a_561_);
lean_dec(v___x_560_);
v___x_563_ = lean_box(0);
v_isShared_564_ = v_isSharedCheck_568_;
goto v_resetjp_562_;
}
v_resetjp_562_:
{
lean_object* v___x_566_; 
if (v_isShared_564_ == 0)
{
v___x_566_ = v___x_563_;
goto v_reusejp_565_;
}
else
{
lean_object* v_reuseFailAlloc_567_; 
v_reuseFailAlloc_567_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_567_, 0, v_a_561_);
v___x_566_ = v_reuseFailAlloc_567_;
goto v_reusejp_565_;
}
v_reusejp_565_:
{
return v___x_566_;
}
}
}
else
{
lean_object* v_a_569_; lean_object* v___x_571_; uint8_t v_isShared_572_; uint8_t v_isSharedCheck_587_; 
v_a_569_ = lean_ctor_get(v___x_560_, 0);
v_isSharedCheck_587_ = !lean_is_exclusive(v___x_560_);
if (v_isSharedCheck_587_ == 0)
{
v___x_571_ = v___x_560_;
v_isShared_572_ = v_isSharedCheck_587_;
goto v_resetjp_570_;
}
else
{
lean_inc(v_a_569_);
lean_dec(v___x_560_);
v___x_571_ = lean_box(0);
v_isShared_572_ = v_isSharedCheck_587_;
goto v_resetjp_570_;
}
v_resetjp_570_:
{
lean_object* v_fst_573_; lean_object* v_snd_574_; lean_object* v___x_576_; uint8_t v_isShared_577_; uint8_t v_isSharedCheck_586_; 
v_fst_573_ = lean_ctor_get(v_a_569_, 0);
v_snd_574_ = lean_ctor_get(v_a_569_, 1);
v_isSharedCheck_586_ = !lean_is_exclusive(v_a_569_);
if (v_isSharedCheck_586_ == 0)
{
v___x_576_ = v_a_569_;
v_isShared_577_ = v_isSharedCheck_586_;
goto v_resetjp_575_;
}
else
{
lean_inc(v_snd_574_);
lean_inc(v_fst_573_);
lean_dec(v_a_569_);
v___x_576_ = lean_box(0);
v_isShared_577_ = v_isSharedCheck_586_;
goto v_resetjp_575_;
}
v_resetjp_575_:
{
lean_object* v___f_578_; lean_object* v___x_579_; lean_object* v___x_581_; 
lean_inc(v_fst_520_);
v___f_578_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__2___boxed), 5, 4);
lean_closure_set(v___f_578_, 0, v_fst_520_);
lean_closure_set(v___f_578_, 1, v_fst_532_);
lean_closure_set(v___f_578_, 2, v_fst_558_);
lean_closure_set(v___f_578_, 3, v_fst_573_);
v___x_579_ = lp_TensorEngine_PrimCheck_values(v_fst_520_, v___f_578_);
if (v_isShared_577_ == 0)
{
lean_ctor_set(v___x_576_, 0, v___x_579_);
v___x_581_ = v___x_576_;
goto v_reusejp_580_;
}
else
{
lean_object* v_reuseFailAlloc_585_; 
v_reuseFailAlloc_585_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_585_, 0, v___x_579_);
lean_ctor_set(v_reuseFailAlloc_585_, 1, v_snd_574_);
v___x_581_ = v_reuseFailAlloc_585_;
goto v_reusejp_580_;
}
v_reusejp_580_:
{
lean_object* v___x_583_; 
if (v_isShared_572_ == 0)
{
lean_ctor_set(v___x_571_, 0, v___x_581_);
v___x_583_ = v___x_571_;
goto v_reusejp_582_;
}
else
{
lean_object* v_reuseFailAlloc_584_; 
v_reuseFailAlloc_584_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_584_, 0, v___x_581_);
v___x_583_ = v_reuseFailAlloc_584_;
goto v_reusejp_582_;
}
v_reusejp_582_:
{
return v___x_583_;
}
}
}
}
}
}
}
else
{
lean_object* v___x_588_; 
lean_inc(v_fst_520_);
v___x_588_ = lp_TensorEngine_PrimCheck_vector(v_fst_520_, v_snd_545_);
if (lean_obj_tag(v___x_588_) == 0)
{
lean_object* v_a_589_; lean_object* v___x_591_; uint8_t v_isShared_592_; uint8_t v_isSharedCheck_596_; 
lean_dec(v_fst_532_);
lean_dec(v_fst_520_);
v_a_589_ = lean_ctor_get(v___x_588_, 0);
v_isSharedCheck_596_ = !lean_is_exclusive(v___x_588_);
if (v_isSharedCheck_596_ == 0)
{
v___x_591_ = v___x_588_;
v_isShared_592_ = v_isSharedCheck_596_;
goto v_resetjp_590_;
}
else
{
lean_inc(v_a_589_);
lean_dec(v___x_588_);
v___x_591_ = lean_box(0);
v_isShared_592_ = v_isSharedCheck_596_;
goto v_resetjp_590_;
}
v_resetjp_590_:
{
lean_object* v___x_594_; 
if (v_isShared_592_ == 0)
{
v___x_594_ = v___x_591_;
goto v_reusejp_593_;
}
else
{
lean_object* v_reuseFailAlloc_595_; 
v_reuseFailAlloc_595_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_595_, 0, v_a_589_);
v___x_594_ = v_reuseFailAlloc_595_;
goto v_reusejp_593_;
}
v_reusejp_593_:
{
return v___x_594_;
}
}
}
else
{
lean_object* v_a_597_; lean_object* v_fst_598_; lean_object* v_snd_599_; lean_object* v___x_600_; 
v_a_597_ = lean_ctor_get(v___x_588_, 0);
lean_inc(v_a_597_);
lean_dec_ref_known(v___x_588_, 1);
v_fst_598_ = lean_ctor_get(v_a_597_, 0);
lean_inc(v_fst_598_);
v_snd_599_ = lean_ctor_get(v_a_597_, 1);
lean_inc(v_snd_599_);
lean_dec(v_a_597_);
lean_inc(v_fst_520_);
v___x_600_ = lp_TensorEngine_PrimCheck_vector(v_fst_520_, v_snd_599_);
if (lean_obj_tag(v___x_600_) == 0)
{
lean_object* v_a_601_; lean_object* v___x_603_; uint8_t v_isShared_604_; uint8_t v_isSharedCheck_608_; 
lean_dec(v_fst_598_);
lean_dec(v_fst_532_);
lean_dec(v_fst_520_);
v_a_601_ = lean_ctor_get(v___x_600_, 0);
v_isSharedCheck_608_ = !lean_is_exclusive(v___x_600_);
if (v_isSharedCheck_608_ == 0)
{
v___x_603_ = v___x_600_;
v_isShared_604_ = v_isSharedCheck_608_;
goto v_resetjp_602_;
}
else
{
lean_inc(v_a_601_);
lean_dec(v___x_600_);
v___x_603_ = lean_box(0);
v_isShared_604_ = v_isSharedCheck_608_;
goto v_resetjp_602_;
}
v_resetjp_602_:
{
lean_object* v___x_606_; 
if (v_isShared_604_ == 0)
{
v___x_606_ = v___x_603_;
goto v_reusejp_605_;
}
else
{
lean_object* v_reuseFailAlloc_607_; 
v_reuseFailAlloc_607_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_607_, 0, v_a_601_);
v___x_606_ = v_reuseFailAlloc_607_;
goto v_reusejp_605_;
}
v_reusejp_605_:
{
return v___x_606_;
}
}
}
else
{
lean_object* v_a_609_; lean_object* v_fst_610_; lean_object* v_snd_611_; lean_object* v___x_612_; 
v_a_609_ = lean_ctor_get(v___x_600_, 0);
lean_inc(v_a_609_);
lean_dec_ref_known(v___x_600_, 1);
v_fst_610_ = lean_ctor_get(v_a_609_, 0);
lean_inc(v_fst_610_);
v_snd_611_ = lean_ctor_get(v_a_609_, 1);
lean_inc(v_snd_611_);
lean_dec(v_a_609_);
lean_inc(v_fst_520_);
v___x_612_ = lp_TensorEngine_PrimCheck_vector(v_fst_520_, v_snd_611_);
if (lean_obj_tag(v___x_612_) == 0)
{
lean_object* v_a_613_; lean_object* v___x_615_; uint8_t v_isShared_616_; uint8_t v_isSharedCheck_620_; 
lean_dec(v_fst_610_);
lean_dec(v_fst_598_);
lean_dec(v_fst_532_);
lean_dec(v_fst_520_);
v_a_613_ = lean_ctor_get(v___x_612_, 0);
v_isSharedCheck_620_ = !lean_is_exclusive(v___x_612_);
if (v_isSharedCheck_620_ == 0)
{
v___x_615_ = v___x_612_;
v_isShared_616_ = v_isSharedCheck_620_;
goto v_resetjp_614_;
}
else
{
lean_inc(v_a_613_);
lean_dec(v___x_612_);
v___x_615_ = lean_box(0);
v_isShared_616_ = v_isSharedCheck_620_;
goto v_resetjp_614_;
}
v_resetjp_614_:
{
lean_object* v___x_618_; 
if (v_isShared_616_ == 0)
{
v___x_618_ = v___x_615_;
goto v_reusejp_617_;
}
else
{
lean_object* v_reuseFailAlloc_619_; 
v_reuseFailAlloc_619_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_619_, 0, v_a_613_);
v___x_618_ = v_reuseFailAlloc_619_;
goto v_reusejp_617_;
}
v_reusejp_617_:
{
return v___x_618_;
}
}
}
else
{
lean_object* v_a_621_; lean_object* v___x_623_; uint8_t v_isShared_624_; uint8_t v_isSharedCheck_639_; 
v_a_621_ = lean_ctor_get(v___x_612_, 0);
v_isSharedCheck_639_ = !lean_is_exclusive(v___x_612_);
if (v_isSharedCheck_639_ == 0)
{
v___x_623_ = v___x_612_;
v_isShared_624_ = v_isSharedCheck_639_;
goto v_resetjp_622_;
}
else
{
lean_inc(v_a_621_);
lean_dec(v___x_612_);
v___x_623_ = lean_box(0);
v_isShared_624_ = v_isSharedCheck_639_;
goto v_resetjp_622_;
}
v_resetjp_622_:
{
lean_object* v_fst_625_; lean_object* v_snd_626_; lean_object* v___x_628_; uint8_t v_isShared_629_; uint8_t v_isSharedCheck_638_; 
v_fst_625_ = lean_ctor_get(v_a_621_, 0);
v_snd_626_ = lean_ctor_get(v_a_621_, 1);
v_isSharedCheck_638_ = !lean_is_exclusive(v_a_621_);
if (v_isSharedCheck_638_ == 0)
{
v___x_628_ = v_a_621_;
v_isShared_629_ = v_isSharedCheck_638_;
goto v_resetjp_627_;
}
else
{
lean_inc(v_snd_626_);
lean_inc(v_fst_625_);
lean_dec(v_a_621_);
v___x_628_ = lean_box(0);
v_isShared_629_ = v_isSharedCheck_638_;
goto v_resetjp_627_;
}
v_resetjp_627_:
{
lean_object* v___f_630_; lean_object* v___x_631_; lean_object* v___x_633_; 
lean_inc(v_fst_520_);
v___f_630_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__3___boxed), 6, 5);
lean_closure_set(v___f_630_, 0, v_fst_610_);
lean_closure_set(v___f_630_, 1, v_fst_598_);
lean_closure_set(v___f_630_, 2, v_fst_625_);
lean_closure_set(v___f_630_, 3, v_fst_520_);
lean_closure_set(v___f_630_, 4, v_fst_532_);
v___x_631_ = lp_TensorEngine_PrimCheck_values(v_fst_520_, v___f_630_);
if (v_isShared_629_ == 0)
{
lean_ctor_set(v___x_628_, 0, v___x_631_);
v___x_633_ = v___x_628_;
goto v_reusejp_632_;
}
else
{
lean_object* v_reuseFailAlloc_637_; 
v_reuseFailAlloc_637_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_637_, 0, v___x_631_);
lean_ctor_set(v_reuseFailAlloc_637_, 1, v_snd_626_);
v___x_633_ = v_reuseFailAlloc_637_;
goto v_reusejp_632_;
}
v_reusejp_632_:
{
lean_object* v___x_635_; 
if (v_isShared_624_ == 0)
{
lean_ctor_set(v___x_623_, 0, v___x_633_);
v___x_635_ = v___x_623_;
goto v_reusejp_634_;
}
else
{
lean_object* v_reuseFailAlloc_636_; 
v_reuseFailAlloc_636_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_636_, 0, v___x_633_);
v___x_635_ = v_reuseFailAlloc_636_;
goto v_reusejp_634_;
}
v_reusejp_634_:
{
return v___x_635_;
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
else
{
lean_object* v___x_640_; 
v___x_640_ = lp_TensorEngine_PrimCheck_nat(v_a_368_);
if (lean_obj_tag(v___x_640_) == 0)
{
lean_object* v_a_641_; lean_object* v___x_643_; uint8_t v_isShared_644_; uint8_t v_isSharedCheck_648_; 
v_a_641_ = lean_ctor_get(v___x_640_, 0);
v_isSharedCheck_648_ = !lean_is_exclusive(v___x_640_);
if (v_isSharedCheck_648_ == 0)
{
v___x_643_ = v___x_640_;
v_isShared_644_ = v_isSharedCheck_648_;
goto v_resetjp_642_;
}
else
{
lean_inc(v_a_641_);
lean_dec(v___x_640_);
v___x_643_ = lean_box(0);
v_isShared_644_ = v_isSharedCheck_648_;
goto v_resetjp_642_;
}
v_resetjp_642_:
{
lean_object* v___x_646_; 
if (v_isShared_644_ == 0)
{
v___x_646_ = v___x_643_;
goto v_reusejp_645_;
}
else
{
lean_object* v_reuseFailAlloc_647_; 
v_reuseFailAlloc_647_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_647_, 0, v_a_641_);
v___x_646_ = v_reuseFailAlloc_647_;
goto v_reusejp_645_;
}
v_reusejp_645_:
{
return v___x_646_;
}
}
}
else
{
lean_object* v_a_649_; lean_object* v_fst_650_; lean_object* v_snd_651_; lean_object* v___x_652_; 
v_a_649_ = lean_ctor_get(v___x_640_, 0);
lean_inc(v_a_649_);
lean_dec_ref_known(v___x_640_, 1);
v_fst_650_ = lean_ctor_get(v_a_649_, 0);
lean_inc(v_fst_650_);
v_snd_651_ = lean_ctor_get(v_a_649_, 1);
lean_inc(v_snd_651_);
lean_dec(v_a_649_);
v___x_652_ = lp_TensorEngine_PrimCheck_float(v_snd_651_);
if (lean_obj_tag(v___x_652_) == 0)
{
lean_object* v_a_653_; lean_object* v___x_655_; uint8_t v_isShared_656_; uint8_t v_isSharedCheck_660_; 
lean_dec(v_fst_650_);
v_a_653_ = lean_ctor_get(v___x_652_, 0);
v_isSharedCheck_660_ = !lean_is_exclusive(v___x_652_);
if (v_isSharedCheck_660_ == 0)
{
v___x_655_ = v___x_652_;
v_isShared_656_ = v_isSharedCheck_660_;
goto v_resetjp_654_;
}
else
{
lean_inc(v_a_653_);
lean_dec(v___x_652_);
v___x_655_ = lean_box(0);
v_isShared_656_ = v_isSharedCheck_660_;
goto v_resetjp_654_;
}
v_resetjp_654_:
{
lean_object* v___x_658_; 
if (v_isShared_656_ == 0)
{
v___x_658_ = v___x_655_;
goto v_reusejp_657_;
}
else
{
lean_object* v_reuseFailAlloc_659_; 
v_reuseFailAlloc_659_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_659_, 0, v_a_653_);
v___x_658_ = v_reuseFailAlloc_659_;
goto v_reusejp_657_;
}
v_reusejp_657_:
{
return v___x_658_;
}
}
}
else
{
lean_object* v_a_661_; lean_object* v_fst_662_; lean_object* v_snd_663_; lean_object* v___x_664_; 
v_a_661_ = lean_ctor_get(v___x_652_, 0);
lean_inc(v_a_661_);
lean_dec_ref_known(v___x_652_, 1);
v_fst_662_ = lean_ctor_get(v_a_661_, 0);
lean_inc(v_fst_662_);
v_snd_663_ = lean_ctor_get(v_a_661_, 1);
lean_inc(v_snd_663_);
lean_dec(v_a_661_);
v___x_664_ = lp_TensorEngine_PrimCheck_nat(v_snd_663_);
if (lean_obj_tag(v___x_664_) == 0)
{
lean_object* v_a_665_; lean_object* v___x_667_; uint8_t v_isShared_668_; uint8_t v_isSharedCheck_672_; 
lean_dec(v_fst_662_);
lean_dec(v_fst_650_);
v_a_665_ = lean_ctor_get(v___x_664_, 0);
v_isSharedCheck_672_ = !lean_is_exclusive(v___x_664_);
if (v_isSharedCheck_672_ == 0)
{
v___x_667_ = v___x_664_;
v_isShared_668_ = v_isSharedCheck_672_;
goto v_resetjp_666_;
}
else
{
lean_inc(v_a_665_);
lean_dec(v___x_664_);
v___x_667_ = lean_box(0);
v_isShared_668_ = v_isSharedCheck_672_;
goto v_resetjp_666_;
}
v_resetjp_666_:
{
lean_object* v___x_670_; 
if (v_isShared_668_ == 0)
{
v___x_670_ = v___x_667_;
goto v_reusejp_669_;
}
else
{
lean_object* v_reuseFailAlloc_671_; 
v_reuseFailAlloc_671_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_671_, 0, v_a_665_);
v___x_670_ = v_reuseFailAlloc_671_;
goto v_reusejp_669_;
}
v_reusejp_669_:
{
return v___x_670_;
}
}
}
else
{
lean_object* v_a_673_; lean_object* v_fst_674_; lean_object* v_snd_675_; lean_object* v___x_676_; uint8_t v___x_677_; 
v_a_673_ = lean_ctor_get(v___x_664_, 0);
lean_inc(v_a_673_);
lean_dec_ref_known(v___x_664_, 1);
v_fst_674_ = lean_ctor_get(v_a_673_, 0);
lean_inc(v_fst_674_);
v_snd_675_ = lean_ctor_get(v_a_673_, 1);
lean_inc(v_snd_675_);
lean_dec(v_a_673_);
v___x_676_ = lean_unsigned_to_nat(1u);
v___x_677_ = lean_nat_dec_eq(v_fst_674_, v___x_676_);
lean_dec(v_fst_674_);
if (v___x_677_ == 0)
{
lean_object* v___x_678_; 
lean_inc(v_fst_650_);
v___x_678_ = lp_TensorEngine_PrimCheck_vector(v_fst_650_, v_snd_675_);
if (lean_obj_tag(v___x_678_) == 0)
{
lean_object* v_a_679_; lean_object* v___x_681_; uint8_t v_isShared_682_; uint8_t v_isSharedCheck_686_; 
lean_dec(v_fst_662_);
lean_dec(v_fst_650_);
v_a_679_ = lean_ctor_get(v___x_678_, 0);
v_isSharedCheck_686_ = !lean_is_exclusive(v___x_678_);
if (v_isSharedCheck_686_ == 0)
{
v___x_681_ = v___x_678_;
v_isShared_682_ = v_isSharedCheck_686_;
goto v_resetjp_680_;
}
else
{
lean_inc(v_a_679_);
lean_dec(v___x_678_);
v___x_681_ = lean_box(0);
v_isShared_682_ = v_isSharedCheck_686_;
goto v_resetjp_680_;
}
v_resetjp_680_:
{
lean_object* v___x_684_; 
if (v_isShared_682_ == 0)
{
v___x_684_ = v___x_681_;
goto v_reusejp_683_;
}
else
{
lean_object* v_reuseFailAlloc_685_; 
v_reuseFailAlloc_685_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_685_, 0, v_a_679_);
v___x_684_ = v_reuseFailAlloc_685_;
goto v_reusejp_683_;
}
v_reusejp_683_:
{
return v___x_684_;
}
}
}
else
{
lean_object* v_a_687_; lean_object* v___x_689_; uint8_t v_isShared_690_; uint8_t v_isSharedCheck_705_; 
v_a_687_ = lean_ctor_get(v___x_678_, 0);
v_isSharedCheck_705_ = !lean_is_exclusive(v___x_678_);
if (v_isSharedCheck_705_ == 0)
{
v___x_689_ = v___x_678_;
v_isShared_690_ = v_isSharedCheck_705_;
goto v_resetjp_688_;
}
else
{
lean_inc(v_a_687_);
lean_dec(v___x_678_);
v___x_689_ = lean_box(0);
v_isShared_690_ = v_isSharedCheck_705_;
goto v_resetjp_688_;
}
v_resetjp_688_:
{
lean_object* v_fst_691_; lean_object* v_snd_692_; lean_object* v___x_694_; uint8_t v_isShared_695_; uint8_t v_isSharedCheck_704_; 
v_fst_691_ = lean_ctor_get(v_a_687_, 0);
v_snd_692_ = lean_ctor_get(v_a_687_, 1);
v_isSharedCheck_704_ = !lean_is_exclusive(v_a_687_);
if (v_isSharedCheck_704_ == 0)
{
v___x_694_ = v_a_687_;
v_isShared_695_ = v_isSharedCheck_704_;
goto v_resetjp_693_;
}
else
{
lean_inc(v_snd_692_);
lean_inc(v_fst_691_);
lean_dec(v_a_687_);
v___x_694_ = lean_box(0);
v_isShared_695_ = v_isSharedCheck_704_;
goto v_resetjp_693_;
}
v_resetjp_693_:
{
lean_object* v___f_696_; lean_object* v___x_697_; lean_object* v___x_699_; 
lean_inc(v_fst_650_);
v___f_696_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__4___boxed), 4, 3);
lean_closure_set(v___f_696_, 0, v_fst_650_);
lean_closure_set(v___f_696_, 1, v_fst_662_);
lean_closure_set(v___f_696_, 2, v_fst_691_);
v___x_697_ = lp_TensorEngine_PrimCheck_values(v_fst_650_, v___f_696_);
if (v_isShared_695_ == 0)
{
lean_ctor_set(v___x_694_, 0, v___x_697_);
v___x_699_ = v___x_694_;
goto v_reusejp_698_;
}
else
{
lean_object* v_reuseFailAlloc_703_; 
v_reuseFailAlloc_703_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_703_, 0, v___x_697_);
lean_ctor_set(v_reuseFailAlloc_703_, 1, v_snd_692_);
v___x_699_ = v_reuseFailAlloc_703_;
goto v_reusejp_698_;
}
v_reusejp_698_:
{
lean_object* v___x_701_; 
if (v_isShared_690_ == 0)
{
lean_ctor_set(v___x_689_, 0, v___x_699_);
v___x_701_ = v___x_689_;
goto v_reusejp_700_;
}
else
{
lean_object* v_reuseFailAlloc_702_; 
v_reuseFailAlloc_702_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_702_, 0, v___x_699_);
v___x_701_ = v_reuseFailAlloc_702_;
goto v_reusejp_700_;
}
v_reusejp_700_:
{
return v___x_701_;
}
}
}
}
}
}
else
{
lean_object* v___x_706_; 
lean_inc(v_fst_650_);
v___x_706_ = lp_TensorEngine_PrimCheck_vector(v_fst_650_, v_snd_675_);
if (lean_obj_tag(v___x_706_) == 0)
{
lean_object* v_a_707_; lean_object* v___x_709_; uint8_t v_isShared_710_; uint8_t v_isSharedCheck_714_; 
lean_dec(v_fst_662_);
lean_dec(v_fst_650_);
v_a_707_ = lean_ctor_get(v___x_706_, 0);
v_isSharedCheck_714_ = !lean_is_exclusive(v___x_706_);
if (v_isSharedCheck_714_ == 0)
{
v___x_709_ = v___x_706_;
v_isShared_710_ = v_isSharedCheck_714_;
goto v_resetjp_708_;
}
else
{
lean_inc(v_a_707_);
lean_dec(v___x_706_);
v___x_709_ = lean_box(0);
v_isShared_710_ = v_isSharedCheck_714_;
goto v_resetjp_708_;
}
v_resetjp_708_:
{
lean_object* v___x_712_; 
if (v_isShared_710_ == 0)
{
v___x_712_ = v___x_709_;
goto v_reusejp_711_;
}
else
{
lean_object* v_reuseFailAlloc_713_; 
v_reuseFailAlloc_713_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_713_, 0, v_a_707_);
v___x_712_ = v_reuseFailAlloc_713_;
goto v_reusejp_711_;
}
v_reusejp_711_:
{
return v___x_712_;
}
}
}
else
{
lean_object* v_a_715_; lean_object* v_fst_716_; lean_object* v_snd_717_; lean_object* v___x_718_; 
v_a_715_ = lean_ctor_get(v___x_706_, 0);
lean_inc(v_a_715_);
lean_dec_ref_known(v___x_706_, 1);
v_fst_716_ = lean_ctor_get(v_a_715_, 0);
lean_inc(v_fst_716_);
v_snd_717_ = lean_ctor_get(v_a_715_, 1);
lean_inc(v_snd_717_);
lean_dec(v_a_715_);
lean_inc(v_fst_650_);
v___x_718_ = lp_TensorEngine_PrimCheck_vector(v_fst_650_, v_snd_717_);
if (lean_obj_tag(v___x_718_) == 0)
{
lean_object* v_a_719_; lean_object* v___x_721_; uint8_t v_isShared_722_; uint8_t v_isSharedCheck_726_; 
lean_dec(v_fst_716_);
lean_dec(v_fst_662_);
lean_dec(v_fst_650_);
v_a_719_ = lean_ctor_get(v___x_718_, 0);
v_isSharedCheck_726_ = !lean_is_exclusive(v___x_718_);
if (v_isSharedCheck_726_ == 0)
{
v___x_721_ = v___x_718_;
v_isShared_722_ = v_isSharedCheck_726_;
goto v_resetjp_720_;
}
else
{
lean_inc(v_a_719_);
lean_dec(v___x_718_);
v___x_721_ = lean_box(0);
v_isShared_722_ = v_isSharedCheck_726_;
goto v_resetjp_720_;
}
v_resetjp_720_:
{
lean_object* v___x_724_; 
if (v_isShared_722_ == 0)
{
v___x_724_ = v___x_721_;
goto v_reusejp_723_;
}
else
{
lean_object* v_reuseFailAlloc_725_; 
v_reuseFailAlloc_725_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_725_, 0, v_a_719_);
v___x_724_ = v_reuseFailAlloc_725_;
goto v_reusejp_723_;
}
v_reusejp_723_:
{
return v___x_724_;
}
}
}
else
{
lean_object* v_a_727_; lean_object* v___x_729_; uint8_t v_isShared_730_; uint8_t v_isSharedCheck_745_; 
v_a_727_ = lean_ctor_get(v___x_718_, 0);
v_isSharedCheck_745_ = !lean_is_exclusive(v___x_718_);
if (v_isSharedCheck_745_ == 0)
{
v___x_729_ = v___x_718_;
v_isShared_730_ = v_isSharedCheck_745_;
goto v_resetjp_728_;
}
else
{
lean_inc(v_a_727_);
lean_dec(v___x_718_);
v___x_729_ = lean_box(0);
v_isShared_730_ = v_isSharedCheck_745_;
goto v_resetjp_728_;
}
v_resetjp_728_:
{
lean_object* v_fst_731_; lean_object* v_snd_732_; lean_object* v___x_734_; uint8_t v_isShared_735_; uint8_t v_isSharedCheck_744_; 
v_fst_731_ = lean_ctor_get(v_a_727_, 0);
v_snd_732_ = lean_ctor_get(v_a_727_, 1);
v_isSharedCheck_744_ = !lean_is_exclusive(v_a_727_);
if (v_isSharedCheck_744_ == 0)
{
v___x_734_ = v_a_727_;
v_isShared_735_ = v_isSharedCheck_744_;
goto v_resetjp_733_;
}
else
{
lean_inc(v_snd_732_);
lean_inc(v_fst_731_);
lean_dec(v_a_727_);
v___x_734_ = lean_box(0);
v_isShared_735_ = v_isSharedCheck_744_;
goto v_resetjp_733_;
}
v_resetjp_733_:
{
lean_object* v___f_736_; lean_object* v___x_737_; lean_object* v___x_739_; 
lean_inc(v_fst_650_);
v___f_736_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__5___boxed), 5, 4);
lean_closure_set(v___f_736_, 0, v_fst_650_);
lean_closure_set(v___f_736_, 1, v_fst_662_);
lean_closure_set(v___f_736_, 2, v_fst_716_);
lean_closure_set(v___f_736_, 3, v_fst_731_);
v___x_737_ = lp_TensorEngine_PrimCheck_values(v_fst_650_, v___f_736_);
if (v_isShared_735_ == 0)
{
lean_ctor_set(v___x_734_, 0, v___x_737_);
v___x_739_ = v___x_734_;
goto v_reusejp_738_;
}
else
{
lean_object* v_reuseFailAlloc_743_; 
v_reuseFailAlloc_743_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_743_, 0, v___x_737_);
lean_ctor_set(v_reuseFailAlloc_743_, 1, v_snd_732_);
v___x_739_ = v_reuseFailAlloc_743_;
goto v_reusejp_738_;
}
v_reusejp_738_:
{
lean_object* v___x_741_; 
if (v_isShared_730_ == 0)
{
lean_ctor_set(v___x_729_, 0, v___x_739_);
v___x_741_ = v___x_729_;
goto v_reusejp_740_;
}
else
{
lean_object* v_reuseFailAlloc_742_; 
v_reuseFailAlloc_742_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_742_, 0, v___x_739_);
v___x_741_ = v_reuseFailAlloc_742_;
goto v_reusejp_740_;
}
v_reusejp_740_:
{
return v___x_741_;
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
LEAN_EXPORT lean_object* lp_TensorEngine_run___boxed(lean_object* v_x_746_, lean_object* v_a_747_){
_start:
{
lean_object* v_res_748_; 
v_res_748_ = lp_TensorEngine_run(v_x_746_, v_a_747_);
lean_dec_ref(v_x_746_);
return v_res_748_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_l2normGainVjp___at___00run_spec__1(lean_object* v_n_749_, double v_eps_750_, lean_object* v_g_751_, lean_object* v_dy_752_, lean_object* v_x_753_, lean_object* v_a_754_){
_start:
{
double v___x_755_; 
v___x_755_ = lp_TensorEngine_TensorEngine_Ops_l2normVjp___at___00run_spec__0___at___00TensorEngine_Ops_l2normGainVjp___at___00run_spec__1_spec__5(v_dy_752_, v_g_751_, v_x_753_, v_n_749_, v_eps_750_, v_a_754_);
return v___x_755_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2normGainVjp___at___00run_spec__1___boxed(lean_object* v_n_756_, lean_object* v_eps_757_, lean_object* v_g_758_, lean_object* v_dy_759_, lean_object* v_x_760_, lean_object* v_a_761_){
_start:
{
double v_eps_boxed_762_; double v_res_763_; lean_object* v_r_764_; 
v_eps_boxed_762_ = lean_unbox_float(v_eps_757_);
lean_dec_ref(v_eps_757_);
v_res_763_ = lp_TensorEngine_TensorEngine_Ops_l2normGainVjp___at___00run_spec__1(v_n_756_, v_eps_boxed_762_, v_g_758_, v_dy_759_, v_x_760_, v_a_761_);
v_r_764_ = lean_box_float(v_res_763_);
return v_r_764_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rmsnormGainVjp___at___00run_spec__3(lean_object* v_n_765_, double v_eps_766_, lean_object* v_g_767_, lean_object* v_dy_768_, lean_object* v_x_769_, lean_object* v_a_770_){
_start:
{
double v___x_771_; 
v___x_771_ = lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___at___00run_spec__2___at___00TensorEngine_Ops_rmsnormGainVjp___at___00run_spec__3_spec__9(v_dy_768_, v_g_767_, v_x_769_, v_n_765_, v_eps_766_, v_a_770_);
return v___x_771_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnormGainVjp___at___00run_spec__3___boxed(lean_object* v_n_772_, lean_object* v_eps_773_, lean_object* v_g_774_, lean_object* v_dy_775_, lean_object* v_x_776_, lean_object* v_a_777_){
_start:
{
double v_eps_boxed_778_; double v_res_779_; lean_object* v_r_780_; 
v_eps_boxed_778_ = lean_unbox_float(v_eps_773_);
lean_dec_ref(v_eps_773_);
v_res_779_ = lp_TensorEngine_TensorEngine_Ops_rmsnormGainVjp___at___00run_spec__3(v_n_772_, v_eps_boxed_778_, v_g_774_, v_dy_775_, v_x_776_, v_a_777_);
v_r_780_ = lean_box_float(v_res_779_);
return v_r_780_;
}
}
LEAN_EXPORT lean_object* _lean_main(){
_start:
{
lean_object* v___x_783_; lean_object* v___x_784_; 
v___x_783_ = ((lean_object*)(lp_TensorEngine_main___closed__0));
v___x_784_ = lp_TensorEngine_PrimCheck_mainWith(v___x_783_);
return v___x_784_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_main___boxed(lean_object* v_a_785_){
_start:
{
lean_object* v_res_786_; 
v_res_786_ = _lean_main();
return v_res_786_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_PrimCheck_Parse(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops_Norm(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_PrimCheck_Norm(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Ops_Norm(builtin);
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
  res = initialize_TensorEngine_PrimCheck_Norm(1 /* builtin */);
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
