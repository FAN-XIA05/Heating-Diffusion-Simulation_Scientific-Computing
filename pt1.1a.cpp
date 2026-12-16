#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

double exact(double t)
{
    return 20.0 + 60.0 * std::exp(-0.2 * t);
}

int main()
{
    const double dt = 0.5;
    const double t_end = 10.0;
    const int steps = static_cast<int>(t_end / dt);  

    std::vector<double> T(steps + 1);
    T[0] = 80.0;

    for (int n = 0; n < steps; ++n)
        T[n + 1] = T[n] + dt * (-0.2 * (T[n] - 20.0));

    double l1 = 0.0, l2 = 0.0, linf = 0.0;
    for (int n = 0; n <= steps; ++n)
    {
        double e = T[n] - exact(n * dt);
        l1   += std::abs(e);
        l2   += e * e;
        linf  = std::max(linf, std::abs(e));
    }
    l1 *= dt;
    l2  = std::sqrt(dt * l2);

    std::cout << std::scientific << std::setprecision(10);
    std::cout << "L1   = " << l1   << "\n";
    std::cout << "L2   = " << l2   << "\n";
    std::cout << "Linf = " << linf << "\n";
    return 0;
}