#include "CSRMatrix.h"
#include <iostream>

// interior node numbering: idx(i,j) = (i-1)*(N-1) + (j-1),  i,j = 1..N-1
int idx(int i, int j, int N)
{
    return (i - 1) * (N - 1) + (j - 1);
}

std::pair<int,int> index_pair(int c, int N)
{
    int m = N - 1;
    return { c / m + 1, c % m + 1 };
}

CSRMatrix assemble_laplacian_2d(int N)
{
    double h = 1.0 / N;
    int m = N - 1;
    int n = m * m;
    CSRMatrix L(n, n);
    for (int i = 1; i <= m; ++i)
        for (int j = 1; j <= m; ++j)
        {
            int r = idx(i, j, N);
            // neighbours in ascending column order
            if (i > 1) L.add(idx(i-1, j, N), 1.0 / (h*h));   // (i-1, j)
            if (j > 1) L.add(idx(i, j-1, N), 1.0 / (h*h));   // (i, j-1)
            L.add(r, -4.0 / (h*h));                          // diagonal
            if (j < m) L.add(idx(i, j+1, N), 1.0 / (h*h));  // (i, j+1)
            if (i < m) L.add(idx(i+1, j, N), 1.0 / (h*h));  // (i+1, j)
            L.end_row(r);
        }
    return L;
}

void print_node_row(const CSRMatrix& L, int i, int j, int N)
{
    int r = idx(i, j, N);
    std::cout << "node (" << i << "," << j << ") row:";
    for (int p = L.row_begin(r); p < L.row_end(r); ++p)
    {
        auto [ci, cj] = index_pair(L.col(p), N);
        std::cout << "  ((" << ci << "," << cj << "), " << L.entry(p) << ")";
    }
    std::cout << "\n";
}

int main()
{
    const int N = 4;
    CSRMatrix L = assemble_laplacian_2d(N);

    print_node_row(L, 2, 2, N);   // centre
    print_node_row(L, 1, 2, N);   // edge
    print_node_row(L, 1, 1, N);   // corner
    return 0;
}