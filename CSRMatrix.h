#pragma once

#include <cassert>
#include <iostream>
#include <vector>

class CSRMatrix
{
    private: 
        int rows;
        int cols;
        std::vector<int> row_ptr;
        std::vector<int> col_idx;
        std::vector<double> values;
    
    public:
        CSRMatrix(int row_count, int col_count)
        {
            assert(row_count >= 0 && col_count >= 0);
            rows = row_count;
            cols = col_count;
            row_ptr = std::vector<int>(rows + 1, 0);
        }

        void add(int col, double value)
        {
            assert(col >= 0 && col < cols);
            if (value != 0.0)
                {
                col_idx.push_back(col);
                values.push_back(value);
                }
        }

        void end_row(int i)
        {
            assert(i >= 0 && i < rows);
            row_ptr[i + 1] = static_cast<int>(values.size());
        }

        int num_rows() const { return rows; }
        int num_cols() const { return cols; }

        int row_begin(int i) const { return row_ptr[i]; }          
        int row_end(int i) const { return row_ptr[i + 1]; }      
        int col(int p) const { return col_idx[p]; }         
        double entry(int p) const { return values[p]; }           

        void print_row(int i) const
        {
            for (int p = row_begin(i); p < row_end(i); ++p)
                std::cout << " (" << col(p) << ", " << entry(p) << ")";
            std::cout << "\n";
        }

        std::vector<double> matvec(const std::vector<double>& x) const
        {
            assert(cols == static_cast<int>(x.size()));
            std::vector<double> y(rows, 0.0);

            for (int i = 0; i < rows; ++i)
                for (int p = row_begin(i); p < row_end(i); ++p)
                    y[i] += values[p] * x[col_idx[p]];

            return y;
        }

        CSRMatrix operator*(double alpha) const
        {
            CSRMatrix C(rows, cols);
            for (int i = 0; i < rows; ++i)
            {
                for (int p = row_begin(i); p < row_end(i); ++p)
                    C.add(col_idx[p], alpha * values[p]);
                C.end_row(i);
            }
            return C;
        }

        CSRMatrix operator+(const CSRMatrix& B) const
        {
            assert(rows == B.rows && cols == B.cols);
            CSRMatrix C(rows, cols);

            for (int i = 0; i < rows; ++i)
            {
                int p = row_ptr[i];
                int q = B.row_ptr[i];
                int a_end = row_ptr[i + 1];
                int b_end = B.row_ptr[i + 1];

                while (p < a_end && q < b_end)
                {
                    if (col_idx[p] < B.col_idx[q])      
                        { C.add(col_idx[p], values[p]); ++p; }
                    else if (B.col_idx[q] < col_idx[p]) 
                        { C.add(B.col_idx[q], B.values[q]); ++q; }
                    else 
                        { C.add(col_idx[p], values[p] + B.values[q]); ++p; ++q; }
                }
                while (p < a_end) 
                    { C.add(col_idx[p], values[p]); ++p; }
                while (q < b_end) 
                    { C.add(B.col_idx[q], B.values[q]); ++q; }
                C.end_row(i);
            }
            return C;
        }

        double get(int row, int col_query) const
        {
            for (int p = row_begin(row); p < row_end(row); ++p)
            {
                if (col_idx[p] == col_query) return values[p];
                if (col_idx[p] > col_query) break;
            }
            return 0.0;
        }
};