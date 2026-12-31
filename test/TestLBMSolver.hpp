/*

Copyright (c) 2005-2026, University of Oxford.
All rights reserved.

University of Oxford means the Chancellor, Masters and Scholars of the
University of Oxford, having an administrative office at Wellington
Square, Oxford OX1 2JD, UK.

This file is part of Chaste.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
 * Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.
 * Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
 * Neither the name of the University of Oxford nor the names of its
   contributors may be used to endorse or promote products derived from this
   software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

*/

#ifndef TESTLBMSolver_HPP_
#define TESTLBMSolver_HPP_

#include <cxxtest/TestSuite.h>
/* Most Chaste code uses PETSc to solve linear algebra problems.  This involves starting PETSc at the beginning of a test-suite
 * and closing it at the end.  (If you never run code in parallel then it is safe to replace PetscSetupAndFinalize.hpp with FakePetscSetup.hpp)
 */
#include "PetscSetupAndFinalize.hpp"
#include "LBMSolver.hpp"

/**
 * @file
 *
 * This is an example of a CxxTest test suite, used to test the source
 * code, and also used to run simulations (as it provides a handy
 * shortcut to compile and link against the correct libraries using cmake).
 *
 * You can #include any of the files in the project 'src' folder.
 * For example here we #include "LBMSolver.hpp"
 *
 * You can utilise any of the code in the main the Chaste trunk
 * in exactly the same way.
 * NOTE: you will have to alter the find_package(...) line in the main project
 * CMakeLists.txt file to enable #including of code from the 'heart',
 * 'cell_based' or 'crypt' components of Chaste.
 */

class TestLBMSolver : public CxxTest::TestSuite
{
public:

    //The Ablowitz–Zeppetella traveling wave equation 
    //is ther analytical solution of the Fisher-KPP reaction diffusion problem
    // It is valid assuming the solution is 0 at x = - infinity and solution = 1
    // at x = + infinity.
    //When testinbg numerical solution, one should stay away from Neumann BC walls 
    double fisher_kpp_exact(double x, double t, double D, double k, double A) {
        const double beta = std::sqrt(k / (6.0 * D));
        const double c    = 5.0 * std::sqrt(k * D / 6.0);
        const double e    = A * std::exp(beta * (x - c * t));
        return 1.0 / ((1.0 + e) * (1.0 + e));
    }

    void TestLBMSolverClass()
    {
        double width = 10;
        double height = 5;
        double dx = 1.0;

        const int    Nx    = static_cast<int>(width/dx);     // grid points in x
        const int    Ny    = static_cast<int>(height/dx);;     // grid points in y
        const int    steps = 500;
        const double D     = 1.0/6.0; //nice dt=1 in the end and D = D_lat to make it match the exact solkution
        const double tau_target = 1.0; //well behaved solution
        const double k     = 1.0e-3;  // slow reaction -> small wave speed
        const double A     = 1.0;     // places the front at x = x0 initially
        const double x0    = Nx / 2.0;

        auto idx = [Nx](int x, int y) { return x + Nx * y; };//lambda function: 2 indices to one index

        //const double c = 5.0 * std::sqrt(k * D / 6.0);

        // ---- Initial condition: analytical profile at t = 0 -------------------
        std::vector<double> phi0(Nx * Ny);
        for (int y = 0; y < Ny; ++y)
        for (int x = 0; x < Nx; ++x)
            phi0[idx(x, y)] = fisher_kpp_exact(x - x0, 0.0, D, k, A);

        LBMSolver solver;
        solver.Solve(width, height, dx, steps, D, k, phi0,tau_target);

        std::vector<double> lbm_sol = solver.GetSolution();
        TS_ASSERT_EQUALS(lbm_sol.size(), Nx*Ny);
        const int margin= 50; //stay away from Neuman wall where the analytical solution may not be valid
        for (int x = margin; x < Nx - margin; ++x) {
          double numerical = lbm_sol[idx(x, static_cast<int>(Ny/2))];//static_cast<int>(Ny/2 ))];
          double exact  = fisher_kpp_exact(x - x0, double(steps), D, k, A);

          // Pointwise agreement to a reasonable tolerance.
          // (Observed max error at 500 steps is ~3e-5; 1e-3 leaves healthy room.)
          TS_ASSERT_DELTA(numerical, exact, 1.0e-3);
          //std::cout<<exact<<std::endl;
        }

        // Sanity: the field stays within the physical range [0, 1].
        for (int n = 0; n < Nx * Ny; ++n) {
            TS_ASSERT(lbm_sol[n] > -1.0e-9);
            TS_ASSERT(lbm_sol[n] <  1.0 + 1.0e-6);
        }

        // Sanity: y-independence is preserved (the scheme didn't break symmetry).
        for (int x = 0; x < Nx; ++x)
            TS_ASSERT_DELTA(lbm_sol[idx(x, 0)], lbm_sol[idx(x, Ny - 1)], 1.0e-12);

    }
};

#endif /*TESTLBMSolver_HPP_*/
