/- Proofs of the SignLaws claims (`tensor_engine/claims/sign_laws.py`): the arcsine law of two signs of correlated
   Gaussians. -/
import TensorEngine.Generated.SignLaws
import TensorEngine.Proofs.SignLaws.Arcsine

namespace TensorEngine

theorem sign_product_arcsine_identity_holds : sign_product_arcsine_identity := SignLaws.sign_product_arcsine

end TensorEngine
