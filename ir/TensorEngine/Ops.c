// Lean compiler output
// Module: TensorEngine.Ops
// Imports: public import Init public meta import Init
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
lean_object* l_Float_sqrt___boxed(lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* l_List_foldl___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
lean_object* l_Float_pow___boxed(lean_object*, lean_object*);
lean_object* l_Float_sin___boxed(lean_object*);
lean_object* l_Float_cos___boxed(lean_object*);
lean_object* l_Fin_addCases___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Float_exp___boxed(lean_object*);
lean_object* l_Float_tanh___boxed(lean_object*);
lean_object* l_Float_ofNat___boxed(lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_Float_ofNat___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_Float_sqrt___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__1_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_Float_exp___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__2_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_Float_cos___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__3_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_Float_sin___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__4_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_Float_tanh___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__5_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_Float_pow___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*7 + 0, .m_other = 7, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__5_value),((lean_object*)&lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__7_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Ops_instScalarFloat = (const lean_object*)&lp_TensorEngine_TensorEngine_Ops_instScalarFloat___closed__7_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearWeightVjp___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearWeightVjp___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearWeightVjp(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearWeightVjp___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearT___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearT___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearT(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearT___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_meanSquare___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_meanSquare___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_meanSquare(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnorm___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnorm(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnormGain___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnormGain(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contract___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contract(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contract___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rowMax___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rowMax___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rowMax___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rowMax(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalExp___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalExp___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalExp(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalExp___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmax___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmax(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attend___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attend___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attend(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendMap___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendMap___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendMap(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendMap___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_ropeInvFreq___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_ropeInvFreq___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_ropeInvFreq(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_ropeInvFreq___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_ropeAngle___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_ropeAngle___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_ropeAngle(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_ropeAngle___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rope___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rope___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rope___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rope___redArg___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rope___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rope(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___redArg___lam__0(lean_object* v_f_17_, lean_object* v_inst_18_, lean_object* v_acc_19_, lean_object* v_j_20_){
_start:
{
lean_object* v___x_21_; lean_object* v___x_22_; 
v___x_21_ = lean_apply_1(v_f_17_, v_j_20_);
v___x_22_ = lean_apply_2(v_inst_18_, v_acc_19_, v___x_21_);
return v___x_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(lean_object* v_inst_23_, lean_object* v_inst_24_, lean_object* v_n_25_, lean_object* v_f_26_){
_start:
{
lean_object* v___f_27_; lean_object* v___x_28_; lean_object* v___x_29_; 
v___f_27_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_sumFin___redArg___lam__0), 4, 2);
lean_closure_set(v___f_27_, 0, v_f_26_);
lean_closure_set(v___f_27_, 1, v_inst_24_);
v___x_28_ = l_List_finRange(v_n_25_);
v___x_29_ = l_List_foldl___redArg(v___f_27_, v_inst_23_, v___x_28_);
return v___x_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin(lean_object* v_00_u03b1_30_, lean_object* v_inst_31_, lean_object* v_inst_32_, lean_object* v_n_33_, lean_object* v_f_34_){
_start:
{
lean_object* v___x_35_; 
v___x_35_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_31_, v_inst_32_, v_n_33_, v_f_34_);
return v___x_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___redArg___lam__0(lean_object* v_w_36_, lean_object* v_x_37_, lean_object* v_inst_38_, lean_object* v_j_39_){
_start:
{
lean_object* v___x_40_; lean_object* v___x_41_; lean_object* v___x_42_; 
lean_inc(v_j_39_);
v___x_40_ = lean_apply_1(v_w_36_, v_j_39_);
v___x_41_ = lean_apply_1(v_x_37_, v_j_39_);
v___x_42_ = lean_apply_2(v_inst_38_, v___x_40_, v___x_41_);
return v___x_42_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___redArg(lean_object* v_inst_43_, lean_object* v_inst_44_, lean_object* v_inst_45_, lean_object* v_n_46_, lean_object* v_w_47_, lean_object* v_x_48_){
_start:
{
lean_object* v___f_49_; lean_object* v___x_50_; 
v___f_49_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_dot___redArg___lam__0), 4, 3);
lean_closure_set(v___f_49_, 0, v_w_47_);
lean_closure_set(v___f_49_, 1, v_x_48_);
lean_closure_set(v___f_49_, 2, v_inst_45_);
v___x_50_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_43_, v_inst_44_, v_n_46_, v___f_49_);
return v___x_50_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot(lean_object* v_00_u03b1_51_, lean_object* v_inst_52_, lean_object* v_inst_53_, lean_object* v_inst_54_, lean_object* v_n_55_, lean_object* v_w_56_, lean_object* v_x_57_){
_start:
{
lean_object* v___x_58_; 
v___x_58_ = lp_TensorEngine_TensorEngine_Ops_dot___redArg(v_inst_52_, v_inst_53_, v_inst_54_, v_n_55_, v_w_56_, v_x_57_);
return v___x_58_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___redArg(lean_object* v_inst_59_, lean_object* v_inst_60_, lean_object* v_inst_61_, lean_object* v_n_62_, lean_object* v_factor_63_, lean_object* v_w_64_, lean_object* v_x_65_, lean_object* v_i_66_){
_start:
{
lean_object* v___x_67_; lean_object* v___x_68_; lean_object* v___x_69_; 
v___x_67_ = lean_apply_1(v_w_64_, v_i_66_);
lean_inc(v_inst_61_);
v___x_68_ = lp_TensorEngine_TensorEngine_Ops_dot___redArg(v_inst_59_, v_inst_60_, v_inst_61_, v_n_62_, v___x_67_, v_x_65_);
v___x_69_ = lean_apply_2(v_inst_61_, v___x_68_, v_factor_63_);
return v___x_69_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear(lean_object* v_00_u03b1_70_, lean_object* v_inst_71_, lean_object* v_inst_72_, lean_object* v_inst_73_, lean_object* v_m_74_, lean_object* v_n_75_, lean_object* v_factor_76_, lean_object* v_w_77_, lean_object* v_x_78_, lean_object* v_i_79_){
_start:
{
lean_object* v___x_80_; 
v___x_80_ = lp_TensorEngine_TensorEngine_Ops_linear___redArg(v_inst_71_, v_inst_72_, v_inst_73_, v_n_75_, v_factor_76_, v_w_77_, v_x_78_, v_i_79_);
return v___x_80_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___boxed(lean_object* v_00_u03b1_81_, lean_object* v_inst_82_, lean_object* v_inst_83_, lean_object* v_inst_84_, lean_object* v_m_85_, lean_object* v_n_86_, lean_object* v_factor_87_, lean_object* v_w_88_, lean_object* v_x_89_, lean_object* v_i_90_){
_start:
{
lean_object* v_res_91_; 
v_res_91_ = lp_TensorEngine_TensorEngine_Ops_linear(v_00_u03b1_81_, v_inst_82_, v_inst_83_, v_inst_84_, v_m_85_, v_n_86_, v_factor_87_, v_w_88_, v_x_89_, v_i_90_);
lean_dec(v_m_85_);
return v_res_91_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearWeightVjp___redArg___lam__0(lean_object* v_00_u03b4_92_, lean_object* v_i_93_, lean_object* v_x_94_, lean_object* v_j_95_, lean_object* v_inst_96_, lean_object* v_q_97_){
_start:
{
lean_object* v___x_98_; lean_object* v___x_99_; lean_object* v___x_100_; 
lean_inc(v_q_97_);
v___x_98_ = lean_apply_2(v_00_u03b4_92_, v_q_97_, v_i_93_);
v___x_99_ = lean_apply_2(v_x_94_, v_q_97_, v_j_95_);
v___x_100_ = lean_apply_2(v_inst_96_, v___x_98_, v___x_99_);
return v___x_100_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearWeightVjp___redArg(lean_object* v_inst_101_, lean_object* v_inst_102_, lean_object* v_inst_103_, lean_object* v_P_104_, lean_object* v_factor_105_, lean_object* v_00_u03b4_106_, lean_object* v_x_107_, lean_object* v_i_108_, lean_object* v_j_109_){
_start:
{
lean_object* v___f_110_; lean_object* v___x_111_; lean_object* v___x_112_; 
lean_inc(v_inst_103_);
v___f_110_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_linearWeightVjp___redArg___lam__0), 6, 5);
lean_closure_set(v___f_110_, 0, v_00_u03b4_106_);
lean_closure_set(v___f_110_, 1, v_i_108_);
lean_closure_set(v___f_110_, 2, v_x_107_);
lean_closure_set(v___f_110_, 3, v_j_109_);
lean_closure_set(v___f_110_, 4, v_inst_103_);
v___x_111_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_101_, v_inst_102_, v_P_104_, v___f_110_);
v___x_112_ = lean_apply_2(v_inst_103_, v___x_111_, v_factor_105_);
return v___x_112_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearWeightVjp(lean_object* v_00_u03b1_113_, lean_object* v_inst_114_, lean_object* v_inst_115_, lean_object* v_inst_116_, lean_object* v_P_117_, lean_object* v_m_118_, lean_object* v_n_119_, lean_object* v_factor_120_, lean_object* v_00_u03b4_121_, lean_object* v_x_122_, lean_object* v_i_123_, lean_object* v_j_124_){
_start:
{
lean_object* v___x_125_; 
v___x_125_ = lp_TensorEngine_TensorEngine_Ops_linearWeightVjp___redArg(v_inst_114_, v_inst_115_, v_inst_116_, v_P_117_, v_factor_120_, v_00_u03b4_121_, v_x_122_, v_i_123_, v_j_124_);
return v___x_125_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearWeightVjp___boxed(lean_object* v_00_u03b1_126_, lean_object* v_inst_127_, lean_object* v_inst_128_, lean_object* v_inst_129_, lean_object* v_P_130_, lean_object* v_m_131_, lean_object* v_n_132_, lean_object* v_factor_133_, lean_object* v_00_u03b4_134_, lean_object* v_x_135_, lean_object* v_i_136_, lean_object* v_j_137_){
_start:
{
lean_object* v_res_138_; 
v_res_138_ = lp_TensorEngine_TensorEngine_Ops_linearWeightVjp(v_00_u03b1_126_, v_inst_127_, v_inst_128_, v_inst_129_, v_P_130_, v_m_131_, v_n_132_, v_factor_133_, v_00_u03b4_134_, v_x_135_, v_i_136_, v_j_137_);
lean_dec(v_n_132_);
lean_dec(v_m_131_);
return v_res_138_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearT___redArg___lam__0(lean_object* v_w_139_, lean_object* v_j_140_, lean_object* v_i_141_){
_start:
{
lean_object* v___x_142_; 
v___x_142_ = lean_apply_2(v_w_139_, v_i_141_, v_j_140_);
return v___x_142_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearT___redArg(lean_object* v_inst_143_, lean_object* v_inst_144_, lean_object* v_inst_145_, lean_object* v_m_146_, lean_object* v_factor_147_, lean_object* v_w_148_, lean_object* v_x_149_, lean_object* v_j_150_){
_start:
{
lean_object* v___f_151_; lean_object* v___x_152_; lean_object* v___x_153_; 
v___f_151_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_linearT___redArg___lam__0), 3, 2);
lean_closure_set(v___f_151_, 0, v_w_148_);
lean_closure_set(v___f_151_, 1, v_j_150_);
lean_inc(v_inst_145_);
v___x_152_ = lp_TensorEngine_TensorEngine_Ops_dot___redArg(v_inst_143_, v_inst_144_, v_inst_145_, v_m_146_, v_x_149_, v___f_151_);
v___x_153_ = lean_apply_2(v_inst_145_, v___x_152_, v_factor_147_);
return v___x_153_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearT(lean_object* v_00_u03b1_154_, lean_object* v_inst_155_, lean_object* v_inst_156_, lean_object* v_inst_157_, lean_object* v_m_158_, lean_object* v_n_159_, lean_object* v_factor_160_, lean_object* v_w_161_, lean_object* v_x_162_, lean_object* v_j_163_){
_start:
{
lean_object* v___x_164_; 
v___x_164_ = lp_TensorEngine_TensorEngine_Ops_linearT___redArg(v_inst_155_, v_inst_156_, v_inst_157_, v_m_158_, v_factor_160_, v_w_161_, v_x_162_, v_j_163_);
return v___x_164_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearT___boxed(lean_object* v_00_u03b1_165_, lean_object* v_inst_166_, lean_object* v_inst_167_, lean_object* v_inst_168_, lean_object* v_m_169_, lean_object* v_n_170_, lean_object* v_factor_171_, lean_object* v_w_172_, lean_object* v_x_173_, lean_object* v_j_174_){
_start:
{
lean_object* v_res_175_; 
v_res_175_ = lp_TensorEngine_TensorEngine_Ops_linearT(v_00_u03b1_165_, v_inst_166_, v_inst_167_, v_inst_168_, v_m_169_, v_n_170_, v_factor_171_, v_w_172_, v_x_173_, v_j_174_);
lean_dec(v_n_170_);
return v_res_175_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_meanSquare___redArg___lam__0(lean_object* v_x_176_, lean_object* v_inst_177_, lean_object* v_j_178_){
_start:
{
lean_object* v___x_179_; lean_object* v___x_180_; 
v___x_179_ = lean_apply_1(v_x_176_, v_j_178_);
lean_inc(v___x_179_);
v___x_180_ = lean_apply_2(v_inst_177_, v___x_179_, v___x_179_);
return v___x_180_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_meanSquare___redArg(lean_object* v_inst_181_, lean_object* v_inst_182_, lean_object* v_inst_183_, lean_object* v_inst_184_, lean_object* v_inst_185_, lean_object* v_n_186_, lean_object* v_x_187_){
_start:
{
lean_object* v_ofNat_188_; lean_object* v___f_189_; lean_object* v___x_190_; lean_object* v___x_191_; lean_object* v___x_192_; 
v_ofNat_188_ = lean_ctor_get(v_inst_185_, 0);
lean_inc(v_ofNat_188_);
lean_dec_ref(v_inst_185_);
v___f_189_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_meanSquare___redArg___lam__0), 3, 2);
lean_closure_set(v___f_189_, 0, v_x_187_);
lean_closure_set(v___f_189_, 1, v_inst_183_);
lean_inc(v_n_186_);
v___x_190_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_181_, v_inst_182_, v_n_186_, v___f_189_);
v___x_191_ = lean_apply_1(v_ofNat_188_, v_n_186_);
v___x_192_ = lean_apply_2(v_inst_184_, v___x_190_, v___x_191_);
return v___x_192_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_meanSquare(lean_object* v_00_u03b1_193_, lean_object* v_inst_194_, lean_object* v_inst_195_, lean_object* v_inst_196_, lean_object* v_inst_197_, lean_object* v_inst_198_, lean_object* v_n_199_, lean_object* v_x_200_){
_start:
{
lean_object* v___x_201_; 
v___x_201_ = lp_TensorEngine_TensorEngine_Ops_meanSquare___redArg(v_inst_194_, v_inst_195_, v_inst_196_, v_inst_197_, v_inst_198_, v_n_199_, v_x_200_);
return v___x_201_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnorm___redArg(lean_object* v_inst_202_, lean_object* v_inst_203_, lean_object* v_inst_204_, lean_object* v_inst_205_, lean_object* v_inst_206_, lean_object* v_inst_207_, lean_object* v_n_208_, lean_object* v_eps_209_, lean_object* v_x_210_, lean_object* v_i_211_){
_start:
{
lean_object* v_sqrt_212_; lean_object* v___x_213_; lean_object* v___x_214_; lean_object* v___x_215_; lean_object* v___x_216_; lean_object* v___x_217_; lean_object* v___x_218_; 
v_sqrt_212_ = lean_ctor_get(v_inst_207_, 1);
lean_inc(v_sqrt_212_);
lean_inc(v_x_210_);
v___x_213_ = lean_apply_1(v_x_210_, v_i_211_);
lean_inc(v_inst_206_);
lean_inc(v_inst_205_);
lean_inc(v_inst_204_);
v___x_214_ = lp_TensorEngine_TensorEngine_Ops_meanSquare___redArg(v_inst_202_, v_inst_204_, v_inst_205_, v_inst_206_, v_inst_207_, v_n_208_, v_x_210_);
v___x_215_ = lean_apply_2(v_inst_204_, v___x_214_, v_eps_209_);
v___x_216_ = lean_apply_1(v_sqrt_212_, v___x_215_);
v___x_217_ = lean_apply_2(v_inst_206_, v_inst_203_, v___x_216_);
v___x_218_ = lean_apply_2(v_inst_205_, v___x_213_, v___x_217_);
return v___x_218_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnorm(lean_object* v_00_u03b1_219_, lean_object* v_inst_220_, lean_object* v_inst_221_, lean_object* v_inst_222_, lean_object* v_inst_223_, lean_object* v_inst_224_, lean_object* v_inst_225_, lean_object* v_n_226_, lean_object* v_eps_227_, lean_object* v_x_228_, lean_object* v_i_229_){
_start:
{
lean_object* v___x_230_; 
v___x_230_ = lp_TensorEngine_TensorEngine_Ops_rmsnorm___redArg(v_inst_220_, v_inst_221_, v_inst_222_, v_inst_223_, v_inst_224_, v_inst_225_, v_n_226_, v_eps_227_, v_x_228_, v_i_229_);
return v___x_230_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnormGain___redArg(lean_object* v_inst_231_, lean_object* v_inst_232_, lean_object* v_inst_233_, lean_object* v_inst_234_, lean_object* v_inst_235_, lean_object* v_inst_236_, lean_object* v_n_237_, lean_object* v_eps_238_, lean_object* v_g_239_, lean_object* v_x_240_, lean_object* v_i_241_){
_start:
{
lean_object* v___x_242_; lean_object* v___x_243_; lean_object* v___x_244_; 
lean_inc(v_i_241_);
lean_inc(v_inst_234_);
v___x_242_ = lp_TensorEngine_TensorEngine_Ops_rmsnorm___redArg(v_inst_231_, v_inst_232_, v_inst_233_, v_inst_234_, v_inst_235_, v_inst_236_, v_n_237_, v_eps_238_, v_x_240_, v_i_241_);
v___x_243_ = lean_apply_1(v_g_239_, v_i_241_);
v___x_244_ = lean_apply_2(v_inst_234_, v___x_242_, v___x_243_);
return v___x_244_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnormGain(lean_object* v_00_u03b1_245_, lean_object* v_inst_246_, lean_object* v_inst_247_, lean_object* v_inst_248_, lean_object* v_inst_249_, lean_object* v_inst_250_, lean_object* v_inst_251_, lean_object* v_n_252_, lean_object* v_eps_253_, lean_object* v_g_254_, lean_object* v_x_255_, lean_object* v_i_256_){
_start:
{
lean_object* v___x_257_; 
v___x_257_ = lp_TensorEngine_TensorEngine_Ops_rmsnormGain___redArg(v_inst_246_, v_inst_247_, v_inst_248_, v_inst_249_, v_inst_250_, v_inst_251_, v_n_252_, v_eps_253_, v_g_254_, v_x_255_, v_i_256_);
return v___x_257_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contract___redArg(lean_object* v_inst_258_, lean_object* v_inst_259_, lean_object* v_inst_260_, lean_object* v_d_261_, lean_object* v_factor_262_, lean_object* v_a_263_, lean_object* v_b_264_, lean_object* v_q_265_, lean_object* v_k_266_){
_start:
{
lean_object* v___x_267_; lean_object* v___x_268_; lean_object* v___x_269_; lean_object* v___x_270_; 
v___x_267_ = lean_apply_1(v_a_263_, v_q_265_);
v___x_268_ = lean_apply_1(v_b_264_, v_k_266_);
lean_inc(v_inst_260_);
v___x_269_ = lp_TensorEngine_TensorEngine_Ops_dot___redArg(v_inst_258_, v_inst_259_, v_inst_260_, v_d_261_, v___x_267_, v___x_268_);
v___x_270_ = lean_apply_2(v_inst_260_, v___x_269_, v_factor_262_);
return v___x_270_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contract(lean_object* v_00_u03b1_271_, lean_object* v_inst_272_, lean_object* v_inst_273_, lean_object* v_inst_274_, lean_object* v_Tq_275_, lean_object* v_Tk_276_, lean_object* v_d_277_, lean_object* v_factor_278_, lean_object* v_a_279_, lean_object* v_b_280_, lean_object* v_q_281_, lean_object* v_k_282_){
_start:
{
lean_object* v___x_283_; 
v___x_283_ = lp_TensorEngine_TensorEngine_Ops_contract___redArg(v_inst_272_, v_inst_273_, v_inst_274_, v_d_277_, v_factor_278_, v_a_279_, v_b_280_, v_q_281_, v_k_282_);
return v___x_283_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contract___boxed(lean_object* v_00_u03b1_284_, lean_object* v_inst_285_, lean_object* v_inst_286_, lean_object* v_inst_287_, lean_object* v_Tq_288_, lean_object* v_Tk_289_, lean_object* v_d_290_, lean_object* v_factor_291_, lean_object* v_a_292_, lean_object* v_b_293_, lean_object* v_q_294_, lean_object* v_k_295_){
_start:
{
lean_object* v_res_296_; 
v_res_296_ = lp_TensorEngine_TensorEngine_Ops_contract(v_00_u03b1_284_, v_inst_285_, v_inst_286_, v_inst_287_, v_Tq_288_, v_Tk_289_, v_d_290_, v_factor_291_, v_a_292_, v_b_293_, v_q_294_, v_k_295_);
lean_dec(v_Tk_289_);
lean_dec(v_Tq_288_);
return v_res_296_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rowMax___redArg___lam__0(lean_object* v_q_297_, lean_object* v_s_298_, lean_object* v_inst_299_, lean_object* v_acc_300_, lean_object* v_k_301_){
_start:
{
uint8_t v___x_302_; 
v___x_302_ = lean_nat_dec_le(v_k_301_, v_q_297_);
if (v___x_302_ == 0)
{
lean_dec(v_k_301_);
lean_dec(v_inst_299_);
lean_dec(v_s_298_);
return v_acc_300_;
}
else
{
lean_object* v___x_303_; lean_object* v___x_304_; 
v___x_303_ = lean_apply_1(v_s_298_, v_k_301_);
v___x_304_ = lean_apply_2(v_inst_299_, v_acc_300_, v___x_303_);
return v___x_304_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rowMax___redArg___lam__0___boxed(lean_object* v_q_305_, lean_object* v_s_306_, lean_object* v_inst_307_, lean_object* v_acc_308_, lean_object* v_k_309_){
_start:
{
lean_object* v_res_310_; 
v_res_310_ = lp_TensorEngine_TensorEngine_Ops_rowMax___redArg___lam__0(v_q_305_, v_s_306_, v_inst_307_, v_acc_308_, v_k_309_);
lean_dec(v_q_305_);
return v_res_310_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rowMax___redArg(lean_object* v_inst_311_, lean_object* v_T_312_, lean_object* v_q_313_, lean_object* v_s_314_){
_start:
{
lean_object* v___f_315_; lean_object* v___x_316_; lean_object* v___x_317_; lean_object* v___x_318_; 
lean_inc(v_s_314_);
lean_inc(v_q_313_);
v___f_315_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_rowMax___redArg___lam__0___boxed), 5, 3);
lean_closure_set(v___f_315_, 0, v_q_313_);
lean_closure_set(v___f_315_, 1, v_s_314_);
lean_closure_set(v___f_315_, 2, v_inst_311_);
v___x_316_ = lean_apply_1(v_s_314_, v_q_313_);
v___x_317_ = l_List_finRange(v_T_312_);
v___x_318_ = l_List_foldl___redArg(v___f_315_, v___x_316_, v___x_317_);
return v___x_318_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rowMax(lean_object* v_00_u03b1_319_, lean_object* v_inst_320_, lean_object* v_T_321_, lean_object* v_q_322_, lean_object* v_s_323_){
_start:
{
lean_object* v___x_324_; 
v___x_324_ = lp_TensorEngine_TensorEngine_Ops_rowMax___redArg(v_inst_320_, v_T_321_, v_q_322_, v_s_323_);
return v___x_324_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalExp___redArg(lean_object* v_inst_325_, lean_object* v_inst_326_, lean_object* v_inst_327_, lean_object* v_inst_328_, lean_object* v_T_329_, lean_object* v_q_330_, lean_object* v_s_331_, lean_object* v_k_332_){
_start:
{
uint8_t v___x_333_; 
v___x_333_ = lean_nat_dec_le(v_k_332_, v_q_330_);
if (v___x_333_ == 0)
{
lean_dec(v_k_332_);
lean_dec(v_s_331_);
lean_dec(v_q_330_);
lean_dec(v_T_329_);
lean_dec_ref(v_inst_328_);
lean_dec(v_inst_327_);
lean_dec(v_inst_326_);
lean_inc(v_inst_325_);
return v_inst_325_;
}
else
{
lean_object* v_exp_334_; lean_object* v___x_335_; lean_object* v___x_336_; lean_object* v___x_337_; lean_object* v___x_338_; 
v_exp_334_ = lean_ctor_get(v_inst_328_, 2);
lean_inc(v_exp_334_);
lean_dec_ref(v_inst_328_);
lean_inc(v_s_331_);
v___x_335_ = lean_apply_1(v_s_331_, v_k_332_);
v___x_336_ = lp_TensorEngine_TensorEngine_Ops_rowMax___redArg(v_inst_327_, v_T_329_, v_q_330_, v_s_331_);
v___x_337_ = lean_apply_2(v_inst_326_, v___x_335_, v___x_336_);
v___x_338_ = lean_apply_1(v_exp_334_, v___x_337_);
return v___x_338_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalExp___redArg___boxed(lean_object* v_inst_339_, lean_object* v_inst_340_, lean_object* v_inst_341_, lean_object* v_inst_342_, lean_object* v_T_343_, lean_object* v_q_344_, lean_object* v_s_345_, lean_object* v_k_346_){
_start:
{
lean_object* v_res_347_; 
v_res_347_ = lp_TensorEngine_TensorEngine_Ops_causalExp___redArg(v_inst_339_, v_inst_340_, v_inst_341_, v_inst_342_, v_T_343_, v_q_344_, v_s_345_, v_k_346_);
lean_dec(v_inst_339_);
return v_res_347_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalExp(lean_object* v_00_u03b1_348_, lean_object* v_inst_349_, lean_object* v_inst_350_, lean_object* v_inst_351_, lean_object* v_inst_352_, lean_object* v_T_353_, lean_object* v_q_354_, lean_object* v_s_355_, lean_object* v_k_356_){
_start:
{
lean_object* v___x_357_; 
v___x_357_ = lp_TensorEngine_TensorEngine_Ops_causalExp___redArg(v_inst_349_, v_inst_350_, v_inst_351_, v_inst_352_, v_T_353_, v_q_354_, v_s_355_, v_k_356_);
return v___x_357_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalExp___boxed(lean_object* v_00_u03b1_358_, lean_object* v_inst_359_, lean_object* v_inst_360_, lean_object* v_inst_361_, lean_object* v_inst_362_, lean_object* v_T_363_, lean_object* v_q_364_, lean_object* v_s_365_, lean_object* v_k_366_){
_start:
{
lean_object* v_res_367_; 
v_res_367_ = lp_TensorEngine_TensorEngine_Ops_causalExp(v_00_u03b1_358_, v_inst_359_, v_inst_360_, v_inst_361_, v_inst_362_, v_T_363_, v_q_364_, v_s_365_, v_k_366_);
lean_dec(v_inst_359_);
return v_res_367_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___redArg(lean_object* v_inst_368_, lean_object* v_inst_369_, lean_object* v_inst_370_, lean_object* v_inst_371_, lean_object* v_inst_372_, lean_object* v_inst_373_, lean_object* v_T_374_, lean_object* v_q_375_, lean_object* v_s_376_, lean_object* v_k_377_){
_start:
{
lean_object* v___x_378_; lean_object* v___x_379_; lean_object* v___x_380_; lean_object* v___x_381_; 
lean_inc(v_s_376_);
lean_inc(v_q_375_);
lean_inc_n(v_T_374_, 2);
lean_inc_ref(v_inst_373_);
lean_inc(v_inst_372_);
lean_inc(v_inst_370_);
v___x_378_ = lp_TensorEngine_TensorEngine_Ops_causalExp___redArg(v_inst_368_, v_inst_370_, v_inst_372_, v_inst_373_, v_T_374_, v_q_375_, v_s_376_, v_k_377_);
lean_inc(v_inst_368_);
v___x_379_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_causalExp___boxed), 9, 8);
lean_closure_set(v___x_379_, 0, lean_box(0));
lean_closure_set(v___x_379_, 1, v_inst_368_);
lean_closure_set(v___x_379_, 2, v_inst_370_);
lean_closure_set(v___x_379_, 3, v_inst_372_);
lean_closure_set(v___x_379_, 4, v_inst_373_);
lean_closure_set(v___x_379_, 5, v_T_374_);
lean_closure_set(v___x_379_, 6, v_q_375_);
lean_closure_set(v___x_379_, 7, v_s_376_);
v___x_380_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_368_, v_inst_369_, v_T_374_, v___x_379_);
v___x_381_ = lean_apply_2(v_inst_371_, v___x_378_, v___x_380_);
return v___x_381_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow(lean_object* v_00_u03b1_382_, lean_object* v_inst_383_, lean_object* v_inst_384_, lean_object* v_inst_385_, lean_object* v_inst_386_, lean_object* v_inst_387_, lean_object* v_inst_388_, lean_object* v_T_389_, lean_object* v_q_390_, lean_object* v_s_391_, lean_object* v_k_392_){
_start:
{
lean_object* v___x_393_; 
v___x_393_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___redArg(v_inst_383_, v_inst_384_, v_inst_385_, v_inst_386_, v_inst_387_, v_inst_388_, v_T_389_, v_q_390_, v_s_391_, v_k_392_);
return v___x_393_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmax___redArg(lean_object* v_inst_394_, lean_object* v_inst_395_, lean_object* v_inst_396_, lean_object* v_inst_397_, lean_object* v_inst_398_, lean_object* v_inst_399_, lean_object* v_T_400_, lean_object* v_s_401_, lean_object* v_q_402_, lean_object* v_a_403_){
_start:
{
lean_object* v___x_404_; lean_object* v___x_405_; 
lean_inc(v_q_402_);
v___x_404_ = lean_apply_1(v_s_401_, v_q_402_);
v___x_405_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___redArg(v_inst_394_, v_inst_395_, v_inst_396_, v_inst_397_, v_inst_398_, v_inst_399_, v_T_400_, v_q_402_, v___x_404_, v_a_403_);
return v___x_405_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmax(lean_object* v_00_u03b1_406_, lean_object* v_inst_407_, lean_object* v_inst_408_, lean_object* v_inst_409_, lean_object* v_inst_410_, lean_object* v_inst_411_, lean_object* v_inst_412_, lean_object* v_T_413_, lean_object* v_s_414_, lean_object* v_q_415_, lean_object* v_a_416_){
_start:
{
lean_object* v___x_417_; 
v___x_417_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmax___redArg(v_inst_407_, v_inst_408_, v_inst_409_, v_inst_410_, v_inst_411_, v_inst_412_, v_T_413_, v_s_414_, v_q_415_, v_a_416_);
return v___x_417_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attend___redArg___lam__0(lean_object* v_p_418_, lean_object* v_v_419_, lean_object* v_inst_420_, lean_object* v_k_421_){
_start:
{
lean_object* v___x_422_; lean_object* v___x_423_; lean_object* v___x_424_; 
lean_inc(v_k_421_);
v___x_422_ = lean_apply_1(v_p_418_, v_k_421_);
v___x_423_ = lean_apply_1(v_v_419_, v_k_421_);
v___x_424_ = lean_apply_2(v_inst_420_, v___x_422_, v___x_423_);
return v___x_424_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attend___redArg(lean_object* v_inst_425_, lean_object* v_inst_426_, lean_object* v_inst_427_, lean_object* v_T_428_, lean_object* v_p_429_, lean_object* v_v_430_){
_start:
{
lean_object* v___f_431_; lean_object* v___x_432_; 
v___f_431_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_attend___redArg___lam__0), 4, 3);
lean_closure_set(v___f_431_, 0, v_p_429_);
lean_closure_set(v___f_431_, 1, v_v_430_);
lean_closure_set(v___f_431_, 2, v_inst_427_);
v___x_432_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_425_, v_inst_426_, v_T_428_, v___f_431_);
return v___x_432_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attend(lean_object* v_00_u03b1_433_, lean_object* v_inst_434_, lean_object* v_inst_435_, lean_object* v_inst_436_, lean_object* v_T_437_, lean_object* v_p_438_, lean_object* v_v_439_){
_start:
{
lean_object* v___x_440_; 
v___x_440_ = lp_TensorEngine_TensorEngine_Ops_attend___redArg(v_inst_434_, v_inst_435_, v_inst_436_, v_T_437_, v_p_438_, v_v_439_);
return v___x_440_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendMap___redArg___lam__0(lean_object* v_v_441_, lean_object* v_c_442_, lean_object* v_k_443_){
_start:
{
lean_object* v___x_444_; 
v___x_444_ = lean_apply_2(v_v_441_, v_k_443_, v_c_442_);
return v___x_444_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendMap___redArg(lean_object* v_inst_445_, lean_object* v_inst_446_, lean_object* v_inst_447_, lean_object* v_Tk_448_, lean_object* v_p_449_, lean_object* v_v_450_, lean_object* v_q_451_, lean_object* v_c_452_){
_start:
{
lean_object* v___f_453_; lean_object* v___x_454_; lean_object* v___x_455_; 
v___f_453_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_attendMap___redArg___lam__0), 3, 2);
lean_closure_set(v___f_453_, 0, v_v_450_);
lean_closure_set(v___f_453_, 1, v_c_452_);
v___x_454_ = lean_apply_1(v_p_449_, v_q_451_);
v___x_455_ = lp_TensorEngine_TensorEngine_Ops_attend___redArg(v_inst_445_, v_inst_446_, v_inst_447_, v_Tk_448_, v___x_454_, v___f_453_);
return v___x_455_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendMap(lean_object* v_00_u03b1_456_, lean_object* v_inst_457_, lean_object* v_inst_458_, lean_object* v_inst_459_, lean_object* v_Tq_460_, lean_object* v_Tk_461_, lean_object* v_d_462_, lean_object* v_p_463_, lean_object* v_v_464_, lean_object* v_q_465_, lean_object* v_c_466_){
_start:
{
lean_object* v___x_467_; 
v___x_467_ = lp_TensorEngine_TensorEngine_Ops_attendMap___redArg(v_inst_457_, v_inst_458_, v_inst_459_, v_Tk_461_, v_p_463_, v_v_464_, v_q_465_, v_c_466_);
return v___x_467_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendMap___boxed(lean_object* v_00_u03b1_468_, lean_object* v_inst_469_, lean_object* v_inst_470_, lean_object* v_inst_471_, lean_object* v_Tq_472_, lean_object* v_Tk_473_, lean_object* v_d_474_, lean_object* v_p_475_, lean_object* v_v_476_, lean_object* v_q_477_, lean_object* v_c_478_){
_start:
{
lean_object* v_res_479_; 
v_res_479_ = lp_TensorEngine_TensorEngine_Ops_attendMap(v_00_u03b1_468_, v_inst_469_, v_inst_470_, v_inst_471_, v_Tq_472_, v_Tk_473_, v_d_474_, v_p_475_, v_v_476_, v_q_477_, v_c_478_);
lean_dec(v_d_474_);
lean_dec(v_Tq_472_);
return v_res_479_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_ropeInvFreq___redArg(lean_object* v_inst_480_, lean_object* v_inst_481_, lean_object* v_inst_482_, lean_object* v_base_483_, lean_object* v_h_484_, lean_object* v_i_485_){
_start:
{
lean_object* v_ofNat_486_; lean_object* v_rpow_487_; lean_object* v___x_488_; lean_object* v___x_489_; lean_object* v___x_490_; lean_object* v___x_491_; lean_object* v___x_492_; lean_object* v___x_493_; lean_object* v___x_494_; lean_object* v___x_495_; 
v_ofNat_486_ = lean_ctor_get(v_inst_482_, 0);
lean_inc_n(v_ofNat_486_, 2);
v_rpow_487_ = lean_ctor_get(v_inst_482_, 6);
lean_inc(v_rpow_487_);
lean_dec_ref(v_inst_482_);
v___x_488_ = lean_unsigned_to_nat(2u);
v___x_489_ = lean_nat_mul(v___x_488_, v_i_485_);
v___x_490_ = lean_apply_1(v_ofNat_486_, v___x_489_);
v___x_491_ = lean_apply_1(v_inst_480_, v___x_490_);
v___x_492_ = lean_nat_add(v_h_484_, v_h_484_);
v___x_493_ = lean_apply_1(v_ofNat_486_, v___x_492_);
v___x_494_ = lean_apply_2(v_inst_481_, v___x_491_, v___x_493_);
v___x_495_ = lean_apply_2(v_rpow_487_, v_base_483_, v___x_494_);
return v___x_495_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_ropeInvFreq___redArg___boxed(lean_object* v_inst_496_, lean_object* v_inst_497_, lean_object* v_inst_498_, lean_object* v_base_499_, lean_object* v_h_500_, lean_object* v_i_501_){
_start:
{
lean_object* v_res_502_; 
v_res_502_ = lp_TensorEngine_TensorEngine_Ops_ropeInvFreq___redArg(v_inst_496_, v_inst_497_, v_inst_498_, v_base_499_, v_h_500_, v_i_501_);
lean_dec(v_i_501_);
lean_dec(v_h_500_);
return v_res_502_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_ropeInvFreq(lean_object* v_00_u03b1_503_, lean_object* v_inst_504_, lean_object* v_inst_505_, lean_object* v_inst_506_, lean_object* v_base_507_, lean_object* v_h_508_, lean_object* v_i_509_){
_start:
{
lean_object* v___x_510_; 
v___x_510_ = lp_TensorEngine_TensorEngine_Ops_ropeInvFreq___redArg(v_inst_504_, v_inst_505_, v_inst_506_, v_base_507_, v_h_508_, v_i_509_);
return v___x_510_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_ropeInvFreq___boxed(lean_object* v_00_u03b1_511_, lean_object* v_inst_512_, lean_object* v_inst_513_, lean_object* v_inst_514_, lean_object* v_base_515_, lean_object* v_h_516_, lean_object* v_i_517_){
_start:
{
lean_object* v_res_518_; 
v_res_518_ = lp_TensorEngine_TensorEngine_Ops_ropeInvFreq(v_00_u03b1_511_, v_inst_512_, v_inst_513_, v_inst_514_, v_base_515_, v_h_516_, v_i_517_);
lean_dec(v_i_517_);
lean_dec(v_h_516_);
return v_res_518_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_ropeAngle___redArg(lean_object* v_inst_519_, lean_object* v_inst_520_, lean_object* v_inst_521_, lean_object* v_inst_522_, lean_object* v_base_523_, lean_object* v_t_524_, lean_object* v_h_525_, lean_object* v_i_526_){
_start:
{
lean_object* v_ofNat_527_; lean_object* v___x_528_; lean_object* v___x_529_; lean_object* v___x_530_; 
v_ofNat_527_ = lean_ctor_get(v_inst_522_, 0);
lean_inc(v_ofNat_527_);
v___x_528_ = lean_apply_1(v_ofNat_527_, v_t_524_);
v___x_529_ = lp_TensorEngine_TensorEngine_Ops_ropeInvFreq___redArg(v_inst_520_, v_inst_521_, v_inst_522_, v_base_523_, v_h_525_, v_i_526_);
v___x_530_ = lean_apply_2(v_inst_519_, v___x_528_, v___x_529_);
return v___x_530_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_ropeAngle___redArg___boxed(lean_object* v_inst_531_, lean_object* v_inst_532_, lean_object* v_inst_533_, lean_object* v_inst_534_, lean_object* v_base_535_, lean_object* v_t_536_, lean_object* v_h_537_, lean_object* v_i_538_){
_start:
{
lean_object* v_res_539_; 
v_res_539_ = lp_TensorEngine_TensorEngine_Ops_ropeAngle___redArg(v_inst_531_, v_inst_532_, v_inst_533_, v_inst_534_, v_base_535_, v_t_536_, v_h_537_, v_i_538_);
lean_dec(v_i_538_);
lean_dec(v_h_537_);
return v_res_539_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_ropeAngle(lean_object* v_00_u03b1_540_, lean_object* v_inst_541_, lean_object* v_inst_542_, lean_object* v_inst_543_, lean_object* v_inst_544_, lean_object* v_base_545_, lean_object* v_t_546_, lean_object* v_h_547_, lean_object* v_i_548_){
_start:
{
lean_object* v___x_549_; 
v___x_549_ = lp_TensorEngine_TensorEngine_Ops_ropeAngle___redArg(v_inst_541_, v_inst_542_, v_inst_543_, v_inst_544_, v_base_545_, v_t_546_, v_h_547_, v_i_548_);
return v___x_549_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_ropeAngle___boxed(lean_object* v_00_u03b1_550_, lean_object* v_inst_551_, lean_object* v_inst_552_, lean_object* v_inst_553_, lean_object* v_inst_554_, lean_object* v_base_555_, lean_object* v_t_556_, lean_object* v_h_557_, lean_object* v_i_558_){
_start:
{
lean_object* v_res_559_; 
v_res_559_ = lp_TensorEngine_TensorEngine_Ops_ropeAngle(v_00_u03b1_550_, v_inst_551_, v_inst_552_, v_inst_553_, v_inst_554_, v_base_555_, v_t_556_, v_h_557_, v_i_558_);
lean_dec(v_i_558_);
lean_dec(v_h_557_);
return v_res_559_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rope___redArg___lam__0(lean_object* v_inst_560_, lean_object* v_x_561_, lean_object* v_inst_562_, lean_object* v_inst_563_, lean_object* v_inst_564_, lean_object* v_base_565_, lean_object* v_t_566_, lean_object* v_h_567_, lean_object* v_inst_568_, lean_object* v_i_569_){
_start:
{
lean_object* v_cos_570_; lean_object* v_sin_571_; lean_object* v___x_572_; lean_object* v___x_573_; lean_object* v___x_574_; lean_object* v___x_575_; lean_object* v___x_576_; lean_object* v___x_577_; lean_object* v___x_578_; lean_object* v___x_579_; lean_object* v___x_580_; 
v_cos_570_ = lean_ctor_get(v_inst_560_, 3);
lean_inc(v_cos_570_);
v_sin_571_ = lean_ctor_get(v_inst_560_, 4);
lean_inc(v_sin_571_);
lean_inc(v_x_561_);
lean_inc(v_i_569_);
v___x_572_ = lean_apply_1(v_x_561_, v_i_569_);
lean_inc_n(v_inst_562_, 2);
v___x_573_ = lp_TensorEngine_TensorEngine_Ops_ropeAngle___redArg(v_inst_562_, v_inst_563_, v_inst_564_, v_inst_560_, v_base_565_, v_t_566_, v_h_567_, v_i_569_);
lean_inc(v___x_573_);
v___x_574_ = lean_apply_1(v_cos_570_, v___x_573_);
v___x_575_ = lean_apply_2(v_inst_562_, v___x_572_, v___x_574_);
v___x_576_ = lean_nat_add(v_h_567_, v_i_569_);
lean_dec(v_i_569_);
v___x_577_ = lean_apply_1(v_x_561_, v___x_576_);
v___x_578_ = lean_apply_1(v_sin_571_, v___x_573_);
v___x_579_ = lean_apply_2(v_inst_562_, v___x_577_, v___x_578_);
v___x_580_ = lean_apply_2(v_inst_568_, v___x_575_, v___x_579_);
return v___x_580_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rope___redArg___lam__0___boxed(lean_object* v_inst_581_, lean_object* v_x_582_, lean_object* v_inst_583_, lean_object* v_inst_584_, lean_object* v_inst_585_, lean_object* v_base_586_, lean_object* v_t_587_, lean_object* v_h_588_, lean_object* v_inst_589_, lean_object* v_i_590_){
_start:
{
lean_object* v_res_591_; 
v_res_591_ = lp_TensorEngine_TensorEngine_Ops_rope___redArg___lam__0(v_inst_581_, v_x_582_, v_inst_583_, v_inst_584_, v_inst_585_, v_base_586_, v_t_587_, v_h_588_, v_inst_589_, v_i_590_);
lean_dec(v_h_588_);
return v_res_591_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rope___redArg___lam__1(lean_object* v_inst_592_, lean_object* v_x_593_, lean_object* v_inst_594_, lean_object* v_inst_595_, lean_object* v_inst_596_, lean_object* v_base_597_, lean_object* v_t_598_, lean_object* v_h_599_, lean_object* v_inst_600_, lean_object* v_i_601_){
_start:
{
lean_object* v_cos_602_; lean_object* v_sin_603_; lean_object* v___x_604_; lean_object* v___x_605_; lean_object* v___x_606_; lean_object* v___x_607_; lean_object* v___x_608_; lean_object* v___x_609_; lean_object* v___x_610_; lean_object* v___x_611_; lean_object* v___x_612_; 
v_cos_602_ = lean_ctor_get(v_inst_592_, 3);
lean_inc(v_cos_602_);
v_sin_603_ = lean_ctor_get(v_inst_592_, 4);
lean_inc(v_sin_603_);
lean_inc(v_x_593_);
lean_inc(v_i_601_);
v___x_604_ = lean_apply_1(v_x_593_, v_i_601_);
lean_inc_n(v_inst_594_, 2);
v___x_605_ = lp_TensorEngine_TensorEngine_Ops_ropeAngle___redArg(v_inst_594_, v_inst_595_, v_inst_596_, v_inst_592_, v_base_597_, v_t_598_, v_h_599_, v_i_601_);
lean_inc(v___x_605_);
v___x_606_ = lean_apply_1(v_sin_603_, v___x_605_);
v___x_607_ = lean_apply_2(v_inst_594_, v___x_604_, v___x_606_);
v___x_608_ = lean_nat_add(v_h_599_, v_i_601_);
lean_dec(v_i_601_);
v___x_609_ = lean_apply_1(v_x_593_, v___x_608_);
v___x_610_ = lean_apply_1(v_cos_602_, v___x_605_);
v___x_611_ = lean_apply_2(v_inst_594_, v___x_609_, v___x_610_);
v___x_612_ = lean_apply_2(v_inst_600_, v___x_607_, v___x_611_);
return v___x_612_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rope___redArg___lam__1___boxed(lean_object* v_inst_613_, lean_object* v_x_614_, lean_object* v_inst_615_, lean_object* v_inst_616_, lean_object* v_inst_617_, lean_object* v_base_618_, lean_object* v_t_619_, lean_object* v_h_620_, lean_object* v_inst_621_, lean_object* v_i_622_){
_start:
{
lean_object* v_res_623_; 
v_res_623_ = lp_TensorEngine_TensorEngine_Ops_rope___redArg___lam__1(v_inst_613_, v_x_614_, v_inst_615_, v_inst_616_, v_inst_617_, v_base_618_, v_t_619_, v_h_620_, v_inst_621_, v_i_622_);
lean_dec(v_h_620_);
return v_res_623_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rope___redArg(lean_object* v_inst_624_, lean_object* v_inst_625_, lean_object* v_inst_626_, lean_object* v_inst_627_, lean_object* v_inst_628_, lean_object* v_inst_629_, lean_object* v_base_630_, lean_object* v_t_631_, lean_object* v_h_632_, lean_object* v_x_633_, lean_object* v_i_634_){
_start:
{
lean_object* v___f_635_; lean_object* v___f_636_; lean_object* v___x_637_; 
lean_inc_n(v_h_632_, 2);
lean_inc(v_t_631_);
lean_inc(v_base_630_);
lean_inc(v_inst_628_);
lean_inc(v_inst_627_);
lean_inc(v_inst_626_);
lean_inc(v_x_633_);
lean_inc_ref(v_inst_629_);
v___f_635_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_rope___redArg___lam__0___boxed), 10, 9);
lean_closure_set(v___f_635_, 0, v_inst_629_);
lean_closure_set(v___f_635_, 1, v_x_633_);
lean_closure_set(v___f_635_, 2, v_inst_626_);
lean_closure_set(v___f_635_, 3, v_inst_627_);
lean_closure_set(v___f_635_, 4, v_inst_628_);
lean_closure_set(v___f_635_, 5, v_base_630_);
lean_closure_set(v___f_635_, 6, v_t_631_);
lean_closure_set(v___f_635_, 7, v_h_632_);
lean_closure_set(v___f_635_, 8, v_inst_625_);
v___f_636_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_rope___redArg___lam__1___boxed), 10, 9);
lean_closure_set(v___f_636_, 0, v_inst_629_);
lean_closure_set(v___f_636_, 1, v_x_633_);
lean_closure_set(v___f_636_, 2, v_inst_626_);
lean_closure_set(v___f_636_, 3, v_inst_627_);
lean_closure_set(v___f_636_, 4, v_inst_628_);
lean_closure_set(v___f_636_, 5, v_base_630_);
lean_closure_set(v___f_636_, 6, v_t_631_);
lean_closure_set(v___f_636_, 7, v_h_632_);
lean_closure_set(v___f_636_, 8, v_inst_624_);
v___x_637_ = l_Fin_addCases___redArg(v_h_632_, v___f_635_, v___f_636_, v_i_634_);
lean_dec(v_h_632_);
return v___x_637_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rope(lean_object* v_00_u03b1_638_, lean_object* v_inst_639_, lean_object* v_inst_640_, lean_object* v_inst_641_, lean_object* v_inst_642_, lean_object* v_inst_643_, lean_object* v_inst_644_, lean_object* v_base_645_, lean_object* v_t_646_, lean_object* v_h_647_, lean_object* v_x_648_, lean_object* v_i_649_){
_start:
{
lean_object* v___x_650_; 
v___x_650_ = lp_TensorEngine_TensorEngine_Ops_rope___redArg(v_inst_639_, v_inst_640_, v_inst_641_, v_inst_642_, v_inst_643_, v_inst_644_, v_base_645_, v_t_646_, v_h_647_, v_x_648_, v_i_649_);
return v___x_650_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Ops(uint8_t builtin) {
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
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
