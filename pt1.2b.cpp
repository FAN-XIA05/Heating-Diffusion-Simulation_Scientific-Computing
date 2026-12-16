#include "CSRMatrix.h"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>
#include <numbers>

constexpr double PI = std::numbers::pi;

int idx(int i, int j, int N) { return (i - 1) * (N - 1) + (j - 1); }

CSRMatrix assemble_laplacian_2d(int N)
{
    double h = 1.0 / N;
    int m = N - 1;
    CSRMatrix L(m * m, m * m);
    for (int i = 1; i <= m; ++i)
        for (int j = 1; j <= m; ++j)
        {
            int r = idx(i, j, N);
            if (i > 1) L.add(idx(i-1, j, N), 1.0 / (h*h));
            if (j > 1) L.add(idx(i, j-1, N), 1.0 / (h*h));
            L.add(r, -4.0 / (h*h));
            if (j < m) L.add(idx(i, j+1, N), 1.0 / (h*h));
            if (i < m) L.add(idx(i+1, j, N), 1.0 / (h*h));
            L.end_row(r);
        }
    return L;
}

double initial(double x, double y)
{
    return (std::sin(PI * x) + 0.3 * std::sin(2.0 * PI * x)) * std::sin(PI * y);
}

int main()
{
    const int N = 16;
    const double h = 1.0 / N;
    const double alpha = 1.0;
    const double dt = h * h / 8.0;
    const double t_end = 1.0 / 16.0;
    const int steps = static_cast<int>(std::round(t_end / dt));   // 128

    CSRMatrix L = assemble_laplacian_2d(N);

    int m = N - 1;
    std::vector<double> U(m * m);
    for (int i = 1; i <= m; ++i)
        for (int j = 1; j <= m; ++j)
            U[idx(i, j, N)] = initial(i * h, j * h);

    for (int step = 0; step < steps; ++step)
    {
        std::vector<double> LU = L.matvec(U);
        for (int k = 0; k < m * m; ++k)
            U[k] += alpha * dt * LU[k];
    }

    // bilinear interpolation at (xs, ys) = (0.37, 0.43)
    const double xs = 0.37, ys = 0.43;
    int i = static_cast<int>(std::floor(xs / h));   // lower-left corner (i, j)
    int j = static_cast<int>(std::floor(ys / h));
    double xi  = (xs - i * h) / h;
    double eta = (ys - j * h) / h;

    double V00 = U[idx(i,   j,   N)];
    double V10 = U[idx(i+1, j,   N)];
    double V01 = U[idx(i,   j+1, N)];
    double V11 = U[idx(i+1, j+1, N)];

    double S = (1 - eta) * ((1 - xi) * V00 + xi * V10)
             + eta  * ((1 - xi) * V01 + xi * V11);

    std::cout << std::scientific << std::setprecision(10);
    std::cout << "S(1) = " << S << "\n";
    return 0;
}