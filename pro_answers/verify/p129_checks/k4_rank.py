import numpy as np, headlaw as hl
R = hl.R_of(hl.cov_C(256), hl.EPS)
H = np.eye(256) - 1.0 / 256
A = H @ R @ H.T
for q2 in (2, 8, 40):
    sv = np.linalg.svd(np.exp(q2 / 64 * A), compute_uv=False)
    print(f"|q|^2={q2}: sigma_k of e^Gamma at k=1,2,10,50,100,200,256:", np.array2string(sv[[0, 1, 9, 49, 99, 199, 255]], precision=3))
    sa = np.linalg.svd(A, compute_uv=False)
print("centred R spectrum sigma_k at same k:", np.array2string(sa[[0, 1, 9, 49, 99, 199, 255]], precision=3))
