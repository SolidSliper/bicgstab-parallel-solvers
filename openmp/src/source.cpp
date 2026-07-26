#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <chrono>
#include <omp.h>

#define GM       398600.5
#define R        6378000
#define PI       3.14159265358979323846
#define N        160002
#define D        50000
#define TOL      1e-7
#define MAX_ITER 2000

struct Point {
    double x;
    double y;
    double z;
};

double toRadians(double degree)
{
    return degree * PI / 180.0;
}

double scalarMultiply(Point a, Point b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

// ────────────────────────────────────────────────
// BLAS-1 helpers, OpenMP-parallel
// ────────────────────────────────────────────────
double dot(const double* v1, const double* v2, int n) {
    double sum = 0.0;
#pragma omp parallel for reduction(+:sum) schedule(static)
    for (int i = 0; i < n; i++) {
        sum += v1[i] * v2[i];
    }
    return sum;
}

double norm(const double* v, int n) {
    return sqrt(dot(v, v, n));
}

void axpy(double* y, double alpha, const double* x, int n) {
    // y ← y + alpha · x
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        y[i] += alpha * x[i];
    }
}

void copyVec(double* dest, const double* src, int n) {
    // memcpy is already very fast; parallelizing rarely helps for N≈1000
    memcpy(dest, src, n * sizeof(double));
}

void scaleVec(double* v, double alpha, int n) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        v[i] *= alpha;
    }
}

void subVec(double* result, const double* a, const double* b, int n) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        result[i] = a[i] - b[i];
    }
}

// y = A · x    (dense matrix × vector) — dominant cost in BiCGSTAB
void matVec(double* y, double** A, const double* x, int n) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        double s = 0.0;
        const double* Ai = A[i];
        for (int j = 0; j < n; j++) {
            s += Ai[j] * x[j];
        }
        y[i] = s;
    }
}

// ────────────────────────────────────────────────
// BiCGSTAB solver
// ────────────────────────────────────────────────
int biCGSTAB(double** A, const double* b, double* x, int n,
    double tol, int max_iter, double* residuals, int* iter_out)
{
    double* r = (double*)malloc(n * sizeof(double));
    double* r0_hat = (double*)malloc(n * sizeof(double));
    double* p = (double*)malloc(n * sizeof(double));
    double* v = (double*)malloc(n * sizeof(double));
    double* s = (double*)malloc(n * sizeof(double));
    double* t = (double*)malloc(n * sizeof(double));
    double* Ap = (double*)malloc(n * sizeof(double));
    double* As = (double*)malloc(n * sizeof(double));

    if (!r || !r0_hat || !p || !v || !s || !t || !Ap || !As) {
        fprintf(stderr, "Memory allocation failed in BiCGSTAB\n");
        free(r); free(r0_hat); free(p); free(v); free(s); free(t); free(Ap); free(As);
        return -1;
    }

    // x ← 0
    memset(x, 0, n * sizeof(double));

    // r ← b - A x   (initial residual)
    matVec(r, A, x, n);
    subVec(r, b, r, n);

    copyVec(r0_hat, r, n);           // r0_hat = r0 (common choice)
    copyVec(p, r, n);

    double rho_old = 1.0;
    double alpha = 0.0;
    double omega = 1.0;
    double beta;

    int iter = 0;
    double res0 = norm(r, n);
    residuals[0] = res0;
    printf("BiCGSTAB  initial  residual = %.3e\n", res0);

    for (iter = 1; iter <= max_iter; iter++) {
        double rho = dot(r, r0_hat, n);

        if (iter == 1) {
            copyVec(p, r, n);
        }
        else {
            beta = (rho / rho_old) * (alpha / omega);
            // p ← r + β (p - ω v)
#pragma omp parallel for schedule(static)
            for (int i = 0; i < n; i++) {
                p[i] = r[i] + beta * (p[i] - omega * v[i]);
            }
        }

        matVec(v, A, p, n);           // v = A p
        double denom = dot(v, r0_hat, n);

        alpha = rho / denom;

        // s ← r - α v
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) {
            s[i] = r[i] - alpha * v[i];
        }

        double res = norm(s, n);
        residuals[iter] = res;

        if (res < TOL) {
            // x ← x + α p
            axpy(x, alpha, p, n);
            printf("BiCGSTAB converged  iter = %d   residual = %.3e\n", iter, res);
            break;
        }

        matVec(t, A, s, n);           // t = A s

        double tt = dot(t, t, n);

        omega = dot(t, s, n) / tt;

        // x ← x + α p + ω s
        axpy(x, alpha, p, n);
        axpy(x, omega, s, n);

        // r ← s - ω t
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) {
            r[i] = s[i] - omega * t[i];
        }

        res = norm(r, n);
        residuals[iter] = res;

        if (res < TOL) {
            printf("BiCGSTAB converged  iter = %d   residual = %.3e\n", iter, res);
            break;
        }

        rho_old = rho;
    }

    if (iter > max_iter) {
        printf("BiCGSTAB reached max iterations (%d)  final residual = %.3e\n",
            max_iter, norm(r, n));
    }

    *iter_out = iter;

    free(r); free(r0_hat); free(p); free(v); free(s); free(t); free(Ap); free(As);

    return (norm(r, n) < tol * res0) ? 0 : 1;
}

// ────────────────────────────────────────────────
// Main
// ────────────────────────────────────────────────
int main(int argc, char** argv)
{
    int i, j;
    double H, g, grad;
    auto t_start = std::chrono::high_resolution_clock::now();

    printf("OpenMP max threads: %d\n", omp_get_max_threads());

    Point* X = (Point*)malloc(N * sizeof(Point));
    Point* S = (Point*)malloc(N * sizeof(Point));
    Point* nrm = (Point*)malloc(N * sizeof(Point));

    double* BSide = (double*)malloc(N * sizeof(double));
    double* B = (double*)malloc(N * sizeof(double));
    double* L = (double*)malloc(N * sizeof(double));
    double** A = (double**)malloc(N * sizeof(double*));

    if (!X || !S || !nrm || !BSide || !A) {
        fprintf(stderr, "Initial memory allocation failed\n");
        return 1;
    }

    for (i = 0; i < N; i++) {
        A[i] = (double*)malloc(N * sizeof(double));
        if (!A[i]) {
            fprintf(stderr, "Matrix row allocation failed\n");
            return 1;
        }
    }

    // File I/O is sequential — keep serial.
    FILE* file = fopen("BL-160002.dat", "r");
    if (!file) {
        perror("Cannot open BL-160002.dat");
        return 1;
    }

    for (i = 0; i < N; i++) {
        if (fscanf(file, "%lf %lf %lf %lf %lf", &B[i], &L[i], &H, &g, &grad) != 5) {
            fprintf(stderr, "Error reading line %d\n", i + 1);
            break;
        }

        //H = 0;

        double rb = R + H;
        double rs = R - D + H;

        X[i].x = rb * cos(toRadians(B[i])) * cos(toRadians(L[i]));
        X[i].y = rb * cos(toRadians(B[i])) * sin(toRadians(L[i]));
        X[i].z = rb * sin(toRadians(B[i]));

        S[i].x = rs * cos(toRadians(B[i])) * cos(toRadians(L[i]));
        S[i].y = rs * cos(toRadians(B[i])) * sin(toRadians(L[i]));
        S[i].z = rs * sin(toRadians(B[i]));

        nrm[i].x = cos(toRadians(B[i])) * cos(toRadians(L[i]));
        nrm[i].y = cos(toRadians(B[i])) * sin(toRadians(L[i]));
        nrm[i].z = sin(toRadians(B[i]));

        BSide[i] = -g * 0.00001;
        //BSide[i] = -GM / (R * R);
    }
    fclose(file);

    // Build matrix A — rows are independent, parallelize the outer loop.
    // Each iteration writes A[i][0..N-1], reads X[i], nrm[i] and S[0..N-1].
#pragma omp parallel for schedule(static) private(j)
    for (i = 0; i < N; i++) {
        for (j = 0; j < N; j++) {
            Point rVect;
            rVect.x = X[i].x - S[j].x;
            rVect.y = X[i].y - S[j].y;
            rVect.z = X[i].z - S[j].z;

            double r2 = sqrt(rVect.x * rVect.x + rVect.y * rVect.y + rVect.z * rVect.z);
            double r3 = r2 * r2 * r2;

            A[i][j] = -(1.0 / (4.0 * PI * r3)) * scalarMultiply(rVect, nrm[i]);
        }
    }

    double* alpha = (double*)calloc(N, sizeof(double));
    double* residuals = (double*)malloc((MAX_ITER + 1) * sizeof(double));
    int iters;

    int status = biCGSTAB(A, BSide, alpha, N, TOL, MAX_ITER, residuals, &iters);

    auto t_end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(t_end - t_start).count();
    printf("Elapsed time (solve): %.6f s\n", elapsed);

    for (i = 0; i < 5 && i < N; i++) {
        printf("alpha[%3d] = % .15lf\n", i, alpha[i]);
    }
    printf("\n");

    // Post-solve: rebuild A with single-layer kernel and compute u = A·alpha.
    // Outer loop in i is independent; each thread accumulates into its own u[i].
    double* u = (double*)calloc(N, sizeof(double));
#pragma omp parallel for schedule(static) private(j)
    for (i = 0; i < N; i++) {
        double ui = 0.0;
        for (j = 0; j < N; j++) {
            Point rVect;
            rVect.x = X[i].x - S[j].x;
            rVect.y = X[i].y - S[j].y;
            rVect.z = X[i].z - S[j].z;

            double r2 = sqrt(rVect.x * rVect.x + rVect.y * rVect.y + rVect.z * rVect.z);

            A[i][j] = (1.0 / (4.0 * PI * r2));

            ui += A[i][j] * alpha[j];
        }
        u[i] = ui;
    }

    for (i = 0; i < 5; i++) {
        printf("u[%3d] = % .15lf\n", i, u[i]);
    }

    FILE* fout = fopen("solution_x.dat", "w");
    if (!fout) {
        perror("Cannot create solution_x.dat");
    }
    else {
        for (i = 0; i < N; i++) {
            fprintf(fout, "%10.6f %11.6f % .15e\n", B[i], L[i], u[i]);
        }
        fclose(fout);
        printf("Solution saved to solution_x.dat\n");
    }

    printf("\nBiCGSTAB Residuals:\n");
    printf("Iter\t\tResidual\n");
    printf("----\t\t-----------\n");
    for (int k = 0; k <= iters && k <= MAX_ITER; k++) {
        printf("%4d\t\t%.6e\n", k, residuals[k]);
    }
    printf("\n");

    // Cleanup
    free(X); free(S); free(nrm); free(BSide); free(u); free(residuals);
    for (i = 0; i < N; i++) free(A[i]);
    free(A);

    t_end = std::chrono::high_resolution_clock::now();
    elapsed = std::chrono::duration<double>(t_end - t_start).count();
    printf("Elapsed time (total): %.6f s\n", elapsed);

    return 0;
}