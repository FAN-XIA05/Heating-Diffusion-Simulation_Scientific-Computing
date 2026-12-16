#include "CSRMatrix.h"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>
#include <numbers>

constexpr double PI = std::numbers::pi; 

// (i-1,j,k) < (i,j-1,k) < (i,j,k-1) < diagonal < (i,j,k+1) < (i,j+1,k) < (i+1,j,k)。
inline int interior_index(int N, int i, int j, int k) {
    const int m = N - 1;
    return ((i - 1) * m + (j - 1)) * m + (k - 1);
}

CSRMatrix assemble_laplacian_3d(int N) {
    const int m = N - 1;
    const double inv_h2 = static_cast<double>(N) * static_cast<double>(N); 
    CSRMatrix L(m * m * m, m * m * m);
    for (int i = 1; i <= m; ++i) {
        for (int j = 1; j <= m; ++j) {
            for (int k = 1; k <= m; ++k) {
                const int row = interior_index(N, i, j, k);
                if (i > 1) L.add(interior_index(N, i - 1, j, k), inv_h2);
                if (j > 1) L.add(interior_index(N, i, j - 1, k), inv_h2);
                if (k > 1) L.add(interior_index(N, i, j, k - 1), inv_h2);
                L.add(row, -6.0 * inv_h2);   
                if (k < m) L.add(interior_index(N, i, j, k + 1), inv_h2);
                if (j < m) L.add(interior_index(N, i, j + 1, k), inv_h2);
                if (i < m) L.add(interior_index(N, i + 1, j, k), inv_h2);
                L.end_row(row);
            }
        }
    }
    return L;
}

std::vector<double> initial_field(int N) {
    const int m = N - 1;
    const double h = 1.0 / N;
    std::vector<double> U(m * m * m);
    for (int i = 1; i <= m; ++i)
        for (int j = 1; j <= m; ++j)
            for (int k = 1; k <= m; ++k)
                U[interior_index(N, i, j, k)] = std::sin(PI * i * h) * std::sin(PI * j * h) * std::sin(PI * k * h);
    return U;
}

double exact_value(double x, double y, double z, double t) {
    return std::exp(-3.0 * PI * PI * t) * std::sin(PI * x) *
           std::sin(PI * y) * std::sin(PI * z);
}

void euler_step(const CSRMatrix& L, double alpha, double dt, std::vector<double>& U) {
    const std::vector<double> LU = L.matvec(U);
    const double c = alpha * dt;
    for (std::size_t a = 0; a < U.size(); ++a) U[a] += c * LU[a];
}


int main() {
    std::cout << std::setprecision(10);

    const double t_end = 1.0 / 24.0;
    const int Ns[2] = {8, 16};
    double E_of[2] = {0.0, 0.0};

    for (int c = 0; c < 2; ++c) {
        const int N = Ns[c];
        const int m = N - 1;
        const double h = 1.0 / N;
        const double dt = h * h / 12.0; 

        const CSRMatrix L = assemble_laplacian_3d(N);
        std::vector<double> U = initial_field(N);

        const long long n_full = static_cast<long long>(std::floor(t_end / dt));
        const double remaining = t_end - n_full * dt;
        for (long long s = 0; s < n_full; ++s) euler_step(L, 1.0, dt, U);
        if (remaining > 1e-12) euler_step(L, 1.0, remaining, U);

        double Emax = 0.0;
        for (int i = 1; i <= m; ++i)
            for (int j = 1; j <= m; ++j)
                for (int k = 1; k <= m; ++k) {
                    const double err = std::fabs(U[interior_index(N, i, j, k)] -
                                                 exact_value(i * h, j * h, k * h, t_end));
                    if (err > Emax) Emax = err;
                }

        E_of[c] = Emax;
        std::cout << "N = " << N << ", dt = " << dt << ", E_N = " << Emax << "\n";
    }

    std::cout << "log2(E_8/E_16) = " << std::log2(E_of[0] / E_of[1]) << "\n";
    return 0;
}
