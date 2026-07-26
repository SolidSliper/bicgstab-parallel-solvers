#include <mpi.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <chrono>

#define GM       398600.5
#define R        6378000
#define PI       3.14159265358979323846
#define N        902
#define D        500000
#define TOL      1e-7
#define MAX_ITER 1000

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

double dot(const double* v1, const double* v2, int n) {
    double sum = 0.0;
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
    for (int i = 0; i < n; i++) {
        y[i] += alpha * x[i];
    }
}

void copyVec(double* dest, const double* src, int n) {
    memcpy(dest, src, n * sizeof(double));
}

void scaleVec(double* v, double alpha, int n) {
    for (int i = 0; i < n; i++) {
        v[i] *= alpha;
    }
}

void subVec(double* result, const double* a, const double* b, int n) {
    for (int i = 0; i < n; i++) {
        result[i] = a[i] - b[i];
    }
}

// y = A · x    (dense matrix × vector)
void matVec(double* y, double** A, const double* x, int n) {
    for (int i = 0; i < n; i++) {
        y[i] = 0.0;
        for (int j = 0; j < n; j++) {
            y[i] += A[i][j] * x[j];
        }
    }
}

int biCGSTAB_distributed(double* A_local, int nlocal, int col_start,
    const double* b, double* x_local, double tol, int max_iter,
    double* residuals, int* iter_out, MPI_Comm comm)
{
    int nprocs, myrank;
    MPI_Comm_size(comm, &nprocs);
    MPI_Comm_rank(comm, &myrank);

    // buffers
    double* r = (double*)malloc(N * sizeof(double));
    double* r0_hat = (double*)malloc(N * sizeof(double));
    double* p = (double*)malloc(N * sizeof(double));
    double* v = (double*)malloc(N * sizeof(double));
    double* s = (double*)malloc(N * sizeof(double));
    double* t = (double*)malloc(N * sizeof(double));
    double* x_full = (double*)malloc(N * sizeof(double)); // gathered solution
    double* y_partial = (double*)malloc(N * sizeof(double));

    if (!r || !r0_hat || !p || !v || !s || !t || !x_full || !y_partial) {
        if (myrank == 0) fprintf(stderr, "Memory allocation failed in distributed BiCGSTAB\n");
        free(r); free(r0_hat); free(p); free(v); free(s); free(t); free(x_full); free(y_partial);
        return -1;
    }

    // x_local initially zero
    for (int i = 0; i < nlocal; ++i) x_local[i] = 0.0;
    // make global x_full = Allgather(x_local)
    int* recvcounts = (int*)malloc(nprocs * sizeof(int));
    int* displs = (int*)malloc(nprocs * sizeof(int));
    for (int pidx = 0; pidx < nprocs; ++pidx) {
        int start = (N / nprocs) * pidx + (pidx < (N % nprocs) ? pidx : (N % nprocs));
        int cnt = (N / nprocs) + (pidx < (N % nprocs) ? 1 : 0);
        recvcounts[pidx] = cnt;
        displs[pidx] = start;
    }

    MPI_Allgatherv(x_local, nlocal, MPI_DOUBLE, x_full, recvcounts, displs, MPI_DOUBLE, comm);

    // r = b - A*x  but x == 0 so r = b
    for (int i = 0; i < N; ++i) r[i] = b[i];

    // r0_hat = r, p = r
    for (int i = 0; i < N; ++i) { r0_hat[i] = r[i]; p[i] = r[i]; }

    double rho_old = 1.0;
    double alpha = 0.0;
    double omega = 1.0;

    int iter = 0;
    double res0 = norm(r, N);
    residuals[0] = res0;
    if (myrank == 0) printf("BiCGSTAB  initial  residual = %.3e\n", res0);

    for (iter = 1; iter <= max_iter; ++iter) {
        double rho = dot(r, r0_hat, N);

        if (iter == 1) {
            for (int i = 0; i < N; ++i) p[i] = r[i];
        } else {
            double beta = (rho / rho_old) * (alpha / omega);
            for (int i = 0; i < N; ++i) p[i] = r[i] + beta * (p[i] - omega * v[i]);
        }

        // v = A * p  (distributed)
        // compute local contribution y_partial = A_local * p[col_start:col_start+nlocal]
        for (int i = 0; i < N; ++i) y_partial[i] = 0.0;
        for (int j = 0; j < nlocal; ++j) {
            int gj = col_start + j;
            double pj = p[gj];
            for (int i = 0; i < N; ++i) {
                y_partial[i] += A_local[i * nlocal + j] * pj;
            }
        }
        // reduce contributions into v
        MPI_Allreduce(y_partial, v, N, MPI_DOUBLE, MPI_SUM, comm);

        double denom = dot(v, r0_hat, N);

        alpha = rho / denom;

        // s = r - alpha * v
        for (int i = 0; i < N; ++i) s[i] = r[i] - alpha * v[i];

        double res = norm(s, N);
        residuals[iter] = res;
        if (res < tol) {
            // x_local += alpha * p_local
            for (int j = 0; j < nlocal; ++j) {
                int gj = col_start + j;
                x_local[j] += alpha * p[gj];
            }
            // gather solution across processes (user requested)
            MPI_Allgatherv(x_local, nlocal, MPI_DOUBLE, x_full, recvcounts, displs, MPI_DOUBLE, comm);

            if (myrank == 0) printf("BiCGSTAB converged  iter = %d   residual = %.3e\n", iter, res);
            break;
        }

        // t = A * s  (distributed)
        for (int i = 0; i < N; ++i) y_partial[i] = 0.0;
        for (int j = 0; j < nlocal; ++j) {
            int gj = col_start + j;
            double sj = s[gj];
            for (int i = 0; i < N; ++i) {
                y_partial[i] += A_local[i * nlocal + j] * sj;
            }
        }
        MPI_Allreduce(y_partial, t, N, MPI_DOUBLE, MPI_SUM, comm);

        double tt = dot(t, t, N);

        omega = dot(t, s, N) / tt;

        // x += alpha p + omega * s  
        for (int j = 0; j < nlocal; ++j) {
            int gj = col_start + j;
            x_local[j] += alpha * p[gj] + omega * s[gj];
        }

        // r = s - omega * t
        for (int i = 0; i < N; ++i) r[i] = s[i] - omega * t[i];

        res = norm(r, N);
        residuals[iter] = res;
        if (res < TOL) {
            if (myrank == 0) printf("BiCGSTAB converged  iter = %d   residual = %.3e\n", iter, res);
            break;
        }

        rho_old = rho;
    }

    if (iter > max_iter && myrank == 0) {
        printf("BiCGSTAB reached max iterations (%d)  final residual = %.3e\n", max_iter, norm(r, N));
    }

    *iter_out = iter;

    double final_res = norm(r, N);

    free(r); free(r0_hat); free(p); free(v); free(s); free(t); free(x_full); free(y_partial);
    free(recvcounts); free(displs);

    return (final_res < tol * res0) ? 0 : 1;
}

// ────────────────────────────────────────────────
// Main
// ────────────────────────────────────────────────
int main(int argc, char** argv)
{
    int i, j, nprocs, myrank;
    double H, g, grad;
    auto t_start = std::chrono::high_resolution_clock::now();
    Point* X = (Point*)malloc(N * sizeof(Point));
    Point* S = (Point*)malloc(N * sizeof(Point));
    Point* nrm = (Point*)malloc(N * sizeof(Point));  // renamed from n → nrm

    double* BSide = (double*)malloc(N * sizeof(double));
    double* B = (double*)malloc(N * sizeof(double));
    double* L = (double*)malloc(N * sizeof(double));
    // We will allocate a column-distributed local matrix later (A_local).
    if (!X || !S || !nrm || !BSide) {
        fprintf(stderr, "Initial memory allocation failed\n");
        return 1;
    }

    MPI_Init(&argc, &argv);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);

    if (myrank == 0) {
        FILE* file = fopen("BL-902.dat", "r");
        if (!file) {
            perror("Cannot open BL-902.dat");
            MPI_Abort(MPI_COMM_WORLD, 1);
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

            //BSide[i] = - GM / (R * R);
            BSide[i] = -g * 0.00001;
        }
        fclose(file);
    }

    // Broadcast vypocitanych suradnic
    MPI_Bcast((double*)X, 3 * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast((double*)S, 3 * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast((double*)nrm, 3 * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(BSide, N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

	// ulozenie rozmerov a posunov pre rozdelenie stlpcov matice A
    int* counts = (int*)malloc(nprocs * sizeof(int));
    int* displs_cols = (int*)malloc(nprocs * sizeof(int));
    for (int pidx = 0; pidx < nprocs; ++pidx) {
        int start = (N / nprocs) * pidx + (pidx < (N % nprocs) ? pidx : (N % nprocs));
        int cnt = (N / nprocs) + (pidx < (N % nprocs) ? 1 : 0);
        counts[pidx] = cnt;
        displs_cols[pidx] = start;
    }

    int nlocal = counts[myrank];
    int col_start = displs_cols[myrank];

    //// Allocate local matrix A_local of size N x nlocal (row-major with leading dim nlocal)
    double* A_local = (double*)malloc(N * nlocal * sizeof(double));
    if (!A_local) {
        fprintf(stderr, "Matrix local allocation failed on rank %d\n", myrank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Build local columns of A and local right-hand side already in BSide
    for (i = 0; i < N; i++) {
        for (j = 0; j < nlocal; j++) {
            int gj = col_start + j;
            Point rVect;
            rVect.x = X[i].x - S[gj].x;
            rVect.y = X[i].y - S[gj].y;
            rVect.z = X[i].z - S[gj].z;

            double r2 = sqrt(rVect.x * rVect.x + rVect.y * rVect.y + rVect.z * rVect.z);
            double r3 = r2 * r2 * r2;

            A_local[i * nlocal + j] = -(1.0 / (4.0 * PI * r3)) * scalarMultiply(rVect, nrm[i]);
        }
    }

   /* if (myrank == 0) {
        for (i = 0; i < 5 && i < N; i++) {
            for (j = 0; j < (20 < nlocal ? 20 : nlocal); j++) {
                printf("%.15e ", A_local[i * nlocal + j]);
            }
            printf("\n");
        }
    }*/

	// vypocet alpha pomocou biCGSTAB
    double* x_local = (double*)calloc(nlocal, sizeof(double));
    double* residuals = (double*)malloc((MAX_ITER + 1) * sizeof(double));
    int iters = 0;

    int status = biCGSTAB_distributed(A_local, nlocal, col_start, BSide, x_local, TOL, MAX_ITER, residuals, &iters, MPI_COMM_WORLD);

	// vypis rezidualov 
    if (myrank == 0) {
        printf("\nBiCGSTAB Residuals:\n");
        printf("Iter\t\tResidual\n");
        printf("----\t\t-----------\n");
        for (int k = 0; k <= iters && k <= MAX_ITER; k++) {
            printf("%4d\t\t%.6e\n", k, residuals[k]);
        }
        printf("\n");
    }

    // cele alpha pomocou Gatherv
    double* alpha_full = NULL;
    if (myrank == 0) alpha_full = (double*)malloc(N * sizeof(double));
    MPI_Gatherv(x_local, nlocal, MPI_DOUBLE, alpha_full, counts, displs_cols, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (myrank == 0)
    {
        for (i = 0; i < 5 && i < N; i++) {
            printf("alpha[%3d] = % .15lf\n", i, alpha_full[i]);
        }
        printf("\n");
    }

    // vypocet vysledneho u zo kazdeho procesu paralelne
    double* u_partial = (double*)calloc(N, sizeof(double));
    for (i = 0; i < N; i++) u_partial[i] = 0.0;
    for (j = 0; j < nlocal; j++) {
        int gj = col_start + j; 
        double xv = x_local[j];
        for (i = 0; i < N; i++) {
            Point rVect;
            rVect.x = X[i].x - S[gj].x; 
            rVect.y = X[i].y - S[gj].y;
            rVect.z = X[i].z - S[gj].z;

            double r2 = sqrt(rVect.x * rVect.x + rVect.y * rVect.y + rVect.z * rVect.z);

            double A_val = (1.0 / (4.0 * PI * r2));
            u_partial[i] += A_val * xv;
        }
    }

    double* u_gather = NULL;
    if (myrank == 0) u_gather = (double*)malloc(N * nprocs * sizeof(double));
    MPI_Gather(u_partial, N, MPI_DOUBLE, u_gather, N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double* u = NULL;
    if (myrank == 0) {
        u = (double*)calloc(N, sizeof(double));
        for (int pidx = 0; pidx < nprocs; ++pidx) {
            double* block = u_gather + pidx * N;
            for (i = 0; i < N; i++) u[i] += block[i];
        }

        for (i = 0; i < 5 && i < N; i++) {
            printf("u[%3d] = % .15e\n", i, u[i]);
        }

        FILE* fout = fopen("solution_x.dat", "w");
        if (!fout) {
            perror("Cannot create solution_x.dat");
        }
        else {
            for (i = 0; i < N; i++) {
                fprintf(fout, "%10.2f %11.6f % .3e\n", B[i], L[i], u[i]);
            }
            fclose(fout);
            printf("Solution saved to solution_x.dat\n");
        }

        FILE* fres = fopen("residuals.dat", "w");
        if (!fres) {
            perror("Cannot create residuals.dat");
        }
        else {
            fprintf(fres, "Iteration\tResidual\n");
            for (int k = 0; k <= iters && k <= MAX_ITER; k++) {
                fprintf(fres, "%d\t%.15e\n", k, residuals[k]);
            }
            fclose(fres);
            printf("Residuals saved to residuals.dat\n");
        }
    }

    free(X); free(S); free(nrm); free(BSide); free(u_partial); free(A_local); free(x_local); free(residuals);
    free(counts); free(displs_cols);
    if (myrank == 0) {
        free(alpha_full); free(u_gather); free(u);
    }

    MPI_Finalize();

    auto t_end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(t_end - t_start).count();
    if (myrank == 0) printf("Elapsed time: %.6f s\n", elapsed);

    return 0;
}