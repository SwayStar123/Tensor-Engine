/- The rectangular-class Ż theorem for block programs, assembled from `RectZdot/`. Objects: `Defs.lean` (the class-level
   quantities of a block program's embedded limit) and `Ray.lean` (dimension-class programs of arbitrary class sizes).

   A use k (an instruction index) of the dense matrix w ((m dO) × (m dI), executed with the factor κ = 1/√(m dI) in both
   orientations) and the earlier uses t of w in the other orientation. In the embedded limit the Ż term of channel a of
   k is `bZdot`: the embedded row map's Ż terms summed over the input channels b, i.e. the Ż of the Gram-Schmidt residual
   of k's input, not the whole coherent part (which also carries the earlier same-class uses' Ż terms through the
   Cholesky factor).
   * `Channel`, `Coef`: `rect_res_channel`, `rect_zdot_coef` (the Ż term is Σ_t bZdotC_t D_t over the earlier opposite
     uses with class-filtered Gaussian projection coefficients), `rect_zdot_bessel`, `rect_zdot_gia`, `rect_zdot_gia_all`;
   * `Gain`: `rect_zdot_gain`, the coherent gain κ² n_in (n_in / n_out) at fixed block sizes;
   * `Class`, `ClassGauss`: the class-normalised Gram-Schmidt recursion (`rect_zdot_class`, `rect_class_gs`);
   * `Gauss`, `FirstUse`: the Gaussian-row calculus and the rows of a first use of its class, used by the witnesses;
   * `Witness`, `Profile`, `OppPair`: explicit programs attaining the bounds (`rect_zdot_witness`, `rect_zdot_profile`,
     `rect_zdot_two_uses`);
   * `RectRay`, `ClassRay`, `RayTransfer`: arbitrary class sizes (`rect_ray_witness`, `class_ray_witness`,
     `class_ray_witness_block`, `class_ray_transfer`), and `RayReal` (`class_ray_transfer_real`, real ratios). -/
import TensorEngine.Proofs.Blocks.RectZdot.Witness
import TensorEngine.Proofs.Blocks.RectZdot.OppPair
import TensorEngine.Proofs.Blocks.RectZdot.ClassRay
import TensorEngine.Proofs.Blocks.RectZdot.RayReal
