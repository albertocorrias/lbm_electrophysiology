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
#define _USE_MATH_DEFINES
#include <cmath>
#include <cxxtest/TestSuite.h>
/* Most Chaste code uses PETSc to solve linear algebra problems.  This involves starting PETSc at the beginning of a test-suite
 * and closing it at the end.  (If you never run code in parallel then it is safe to replace PetscSetupAndFinalize.hpp with FakePetscSetup.hpp)
 */
#include "PetscSetupAndFinalize.hpp"
#include "ChastePoint.hpp"
#include "LBMSolver.hpp"
#include "AbstractReactionTerm.hpp"

class LinearReaction : public AbstractReactionTerm
{
  private:
    double mk;
  
  public:
    LinearReaction(double k)
    : mk(k)
    {
    }
    double Evaluate(double t, double u)
    {
      return mk*u;
    }
};

class FisherKPPReaction : public AbstractReactionTerm
{
  private:
    double mk;
  
  public:
    FisherKPPReaction(double k)
    : mk(k)
    {
    }
    double Evaluate(double t, double u)
    {
      return ( mk * u * (1.0 - u) );
    }
};

class TestLBMSolver : public CxxTest::TestSuite
{
public:

    double sinusoidal_solution_exact(double x, double t, double D, double k, double L) {
        const double q = M_PI/L;
        const double exp_term = std::exp((k - D*q*q)*t);
        const double cos_term = std::cos(q*x);
        return exp_term*cos_term;
    }
    // The Ablowitz–Zeppetella traveling wave equation 
    // is the analytical solution of the Fisher-KPP reaction diffusion problem
    // It is valid assuming the solution is 0 at x = - infinity and solution = 1
    // at x = + infinity.
    // When testinbg numerical solution, one should stay away from Neumann BC walls 
    double fisher_kpp_exact(double x, double t, double D, double k, double A) {
        const double beta = std::sqrt(k / (6.0 * D));
        const double c    = 5.0 * std::sqrt(k * D / 6.0);
        const double e    = A * std::exp(beta * (x - c * t));
        return 1.0 / ((1.0 + e) * (1.0 + e));
    }

    void TestLBMSolverNonLinear()
    {
        double width = 500;
        double height = 100;
        double dx = 1.0;

        ChastePoint<2> lower_corner(0,0);
        ChastePoint<2> upper_corner(width,height);
        ChasteCuboid<2> geom(lower_corner, upper_corner);
        double simulation_time = 500; 

        const int    Nx    = static_cast<int>(width/dx) + 1;     // grid points in x
        const int    Ny    = static_cast<int>(height/dx) + 1;     // grid points in y
        
        const double D     = 1.0/6.0; //nice dt=1 in the end and D = D_lat to make it match the exact solution
        const double tau_target = 1.0; //well behaved solution
        const double k     = 1.0e-3;  // slow reaction -> small wave speed
        const double A     = 1.0;     // places the front at x = x0 initially
        const double x0    = Nx / 2.0;

        auto idx = [Nx](int x, int y) { return x + Nx * y; };//lambda function: 2 indices to one index
        
        // ---- Initial condition: analytical profile at t = 0 -------------------
        std::vector<double> phi0(Nx * Ny);
        for (int y = 0; y < Ny; ++y)
        {
            for (int x = 0; x < Nx; ++x)
            {
                phi0[idx(x, y)] = fisher_kpp_exact(x - x0, 0.0, D, k, A);
            }
        }      
        FisherKPPReaction* p_fisher_kpp = new FisherKPPReaction(k);
        LBMSolver<2,5> solver(p_fisher_kpp, geom, dx);
        solver.Solve(simulation_time, D, phi0,tau_target);

        std::vector<double> lbm_sol = solver.GetSolution();
        TS_ASSERT_EQUALS(lbm_sol.size(), Nx*Ny);

        const int margin= 10; //stay away from Neuman wall where the analytical solution may not be valid
        for (int x = margin; x < Nx - margin; ++x) 
        {
          double numerical = lbm_sol[idx(x, static_cast<int>(Ny/2))];//check the midline
          double exact  = fisher_kpp_exact(x - x0, simulation_time, D, k, A);
          // Check that they match
          TS_ASSERT_DELTA(numerical, exact, 1e-4);
        }
        // Check y-independence is preserved (the scheme didn't break symmetry).
        for (int x = 0; x < Nx; ++x)
        {
            for (int y = 0; y  < static_cast<int>(Ny/2); ++y)
            {
              TS_ASSERT_DELTA(lbm_sol[idx(x, y)], lbm_sol[idx(x, Ny - y - 1)], 1.0e-12);
            }
        }
        // Sanity: the entire solution stays within the physical range [0, 1].
        for (int n = 0; n < Nx * Ny; ++n) {
            TS_ASSERT(lbm_sol[n] > -1.0e-6);
            TS_ASSERT(lbm_sol[n] <  1.0 + 1.0e-6);
        }

        delete p_fisher_kpp;
    }

    void TestLBMSolverLinear()
    {
        double width = 500;
        double height = 100;
        double dx = 1.0;
        double simulation_time = 1;//500;

        ChastePoint<2> lower_corner(0,0);
        ChastePoint<2> upper_corner(width,height);
        ChasteCuboid<2> geom(lower_corner, upper_corner);
        
        const int    Nx    = static_cast<int>(width/dx) + 1;     // grid points in x
        const int    Ny    = static_cast<int>(height/dx) + 1;     // grid points in y
        
        const double D     = 1.0/6.0; //
        const double tau_target = 1.0; //well behaved solution
        const double k     = 1.0e-3;  // slow reaction -> small wave speed
        auto idx = [Nx](int x, int y) { return x + Nx * y; };//lambda function: 2 indices to one index

        // ---- Initial condition: analytical profile at t = 0 -------------------
        std::vector<double> phi0(Nx * Ny);
        const double q = M_PI/width;
        for (int y = 0; y < Ny; ++y)
        {
            for (int x = 0; x < Nx; ++x)
            {
                phi0[idx(x, y)] =  std::cos(q * (x * dx));
            }
        }
        LinearReaction* p_linear = new LinearReaction(k);
        LBMSolver<2,5> solver(p_linear, geom, dx);
        solver.Solve(simulation_time, D, phi0,tau_target);

        std::vector<double> lbm_sol = solver.GetSolution();
        TS_ASSERT_EQUALS(lbm_sol.size(), Nx*Ny);

        for (int x = 0; x < Nx; ++x) 
        {
          double numerical = lbm_sol[idx(x, static_cast<int>(Ny/2))];//check the midline
          double exact  = sinusoidal_solution_exact(x, simulation_time, D, k,width);
          // Check that they match
          TS_ASSERT_DELTA(numerical, exact, 5e-3);
        }
        //Check y-independence is preserved (the scheme didn't break symmetry).
        for (int x = 0; x < Nx; ++x)
        {
            for (int y = 0; y  < static_cast<int>(Ny/2); ++y)
            {
              TS_ASSERT_DELTA(lbm_sol[idx(x, y)], lbm_sol[idx(x, Ny - y - 1)], 1.0e-12);
            }
        }
        delete p_linear;     
    }
};

#endif /*TESTLBMSolver_HPP_*/
