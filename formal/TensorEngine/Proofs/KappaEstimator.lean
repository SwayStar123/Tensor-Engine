/- Proofs of the KappaEstimator claims (`tensor_engine/claims/kappa_estimator.py`): the limit readout's class
   compression and label integration, the class-constant cancellation, the distinct-particle U-statistic, and the
   Richardson weights and remainder bounds of `tp.kappa`. -/
import TensorEngine.Generated.KappaEstimator
import TensorEngine.Proofs.KappaEstimator.Classes
import TensorEngine.Proofs.KappaEstimator.Perm
import TensorEngine.Proofs.KappaEstimator.UStat
import TensorEngine.Proofs.KappaEstimator.UStatVar
import TensorEngine.Proofs.KappaEstimator.Richardson

namespace TensorEngine

theorem limit_readout_class_identities_identity_holds : limit_readout_class_identities_identity :=
  KappaEstimator.limit_readout_class_identities

theorem iid_label_integration_identity_holds : iid_label_integration_identity :=
  KappaEstimator.iid_label_integration

theorem class_perm_cancellation_identity_holds : class_perm_cancellation_identity :=
  KappaEstimator.class_perm_cancellation

theorem ustat_unbiased_identity_holds : ustat_unbiased_identity := KappaEstimator.ustat_unbiased

theorem ustat_variance_identity_holds : ustat_variance_identity := KappaEstimator.ustat_variance

theorem richardson_step_bound_identity_holds : richardson_step_bound_identity := KappaEstimator.richardson_step_bound

theorem particle_bias_weights_identity_holds : particle_bias_weights_identity := KappaEstimator.particle_bias_weights

end TensorEngine
