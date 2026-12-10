#include <math.h>
#include <string.h>
/* Euler x <- x + eta * sum_terms coef * prod x^A ; onset time = first step index with x_i >= eps0.
   capped: after onset x_i is frozen at min(x_i, K). Returns steps run. */
long long euler(int N, int P, const double *A, const int *row, const double *coef, const double *x0,
                double eps0, double K, int capped, long long maxsteps, double eta, long long *T) {
    double x[16], lx[16], inc[16];
    int done[16];
    int ndone = 0;
    for (int i = 0; i < N; i++) { x[i] = x0[i]; done[i] = 0; T[i] = -1; }
    for (long long k = 1; k <= maxsteps; k++) {
        for (int i = 0; i < N; i++) { lx[i] = log(x[i]); inc[i] = 0.0; }
        for (int p = 0; p < P; p++) {
            double z = 0.0;
            for (int j = 0; j < N; j++) { double a = A[p * N + j]; if (a != 0.0) z += a * lx[j]; }
            inc[row[p]] += coef[p] * exp(z);
        }
        for (int i = 0; i < N; i++) {
            if (done[i]) continue;
            x[i] += eta * inc[i];
            if (x[i] >= eps0) {
                T[i] = k; done[i] = 1; ndone++;
                if (capped && x[i] > K) x[i] = K;
                if (!capped) return k;
            }
        }
        if (ndone == N) return k;
    }
    return maxsteps;
}
