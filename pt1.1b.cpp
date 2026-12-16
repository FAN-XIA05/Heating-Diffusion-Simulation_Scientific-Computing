#include "CSRMatrix.h"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>
#include <numbers>

constexpr double PI = std::numbers::pi; 

CSRMatrix assemble_laplacian_1d(int N)
{
    double h = 1.0 / N;
    int n = N - 1;                 
    CSRMatrix L(n, n);
    for (int i = 0; i < n; ++i)
    {
        if (i > 0)   
        {
            L.add(i - 1, 1.0 / (h * h));
        }
        L.add(i, -2.0 / (h * h));
        if (i < n-1) 
        {
            L.add(i + 1,  1.0 / (h * h));
        }
        L.end_row(i);
    }
    return L;
}

double exact(double x, double t)
{
    return std::exp(-PI * PI * t) * std::sin(PI * x);
}

int main()
{
    const int N = 16;
    const double h = 1.0 / N;
    const double alpha = 1.0;
    const double dt = h * h / 4.0;
    const double t_end = 1.0 / 8.0;
    const int steps = static_cast<int>(std::round(t_end / dt));

    CSRMatrix L = assemble_laplacian_1d(N);

    // initial condition on interior nodes: u(x_i, 0) = sin(pi x_i), x_i = (i+1) h
    int n = N - 1;
    std::vector<double> U(n);
    for (int i = 0; i < n; ++i)
        U[i] = std::sin(PI * (i + 1) * h);

    // forward Euler: U <- U + alpha * dt * (L * U), using the complete old field
    for (int step = 0; step < steps; ++step)
    {
        std::vector<double> LU = L.matvec(U);  
        for (int i = 0; i < n; ++i)
            U[i] += alpha * dt * LU[i];
    }

    double l1 = 0.0, l2 = 0.0, linf = 0.0;
    for (int i = 0; i < n; ++i)
    {
        double x = (i + 1) * h;
        double e = U[i] - exact(x, t_end);
        l1 += std::abs(e);
        l2 += e * e;
        linf = std::max(linf, std::abs(e));
    }
    l1 *= h;
    l2  = std::sqrt(h * l2);

    std::cout << std::scientific << std::setprecision(10);
    std::cout << "N      = " << N      << "\n";
    std::cout << "dt     = " << dt     << "\n";
    std::cout << "steps  = " << steps  << "\n";
    std::cout << "L1     = " << l1     << "\n";
    std::cout << "L2     = " << l2     << "\n";
    std::cout << "Linf   = " << linf   << "\n";
    return 0;
}