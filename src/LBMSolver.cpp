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
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include "LBMSolver.hpp"
#include "TimeStepper.hpp"
#include "Exception.hpp"

LBMSolver::LBMSolver(AbstractReactionTerm* pReactionTerm)
    : mpReactionTerm(pReactionTerm)
{
    if (pReactionTerm == nullptr)
    {
        EXCEPTION("Please pass a valid pointer to a reaction term class to the LBM solver");
    }
}

/**
 * D is in cm^2/sec. The one used in lattice units is determined by the choice of tau_target
 */
void LBMSolver::Solve(double width, double height, double dx, double end_time, double D,
                            const std::vector<double>& u0, double tau_target)
{
    // reaction_diffusion_lbm.cpp
    // Simple D2Q5 Lattice Boltzmann solver for a reaction-diffusion PDE
    //   d(u)/dt = D * laplacian(u) + R(u)

    const int    Nx    = static_cast<int>(width/dx);     // grid points in x
    const int    Ny    = static_cast<int>(height/dx);     // grid points in y
    const int Q = 5;

    // D2Q5 weights and velocity set: 0:rest 1:E 2:N 3:W 4:S
    const double w[Q]  = {2.0/6.0, 1.0/6.0, 1.0/6.0, 1.0/6.0, 1.0/6.0};
    const int    ex[Q] = { 0, 1, 0, -1,  0};
    const int    ey[Q] = { 0, 0, 1,  0, -1};
    const double cs2   = 1.0 / 3.0; //cs^2 = 1/3 for D2Q5.

    //Obtain the D in lattice units based on the tau target
    const double D_lat = cs2 * (tau_target - 0.5);  // dimensionless lattice diffusivity
    const double dt = D_lat * dx* dx / D; // [ms]. Once tau is fixed, the D in physical unit will determine the time step
    
    //We calculate the actual end time based on user input and the necessity of having dt as above
    int simulation_steps = std::ceil((end_time/dt) - DBL_EPSILON);
    double adjusted_end_time = dt*simulation_steps;
    TimeStepper stepper(0, adjusted_end_time,dt,true);//forcing constant time step.

    // ---- Allocate distribution functions ---------------------------------
    auto idx = [Nx](int x, int y) { return x + Nx * y; };

    std::vector<double> f (Nx * Ny * Q); //local populations
    std::vector<double> ftmp(Nx * Ny * Q);
    std::vector<double> u = u0; // macroscopic solution

    for (int n = 0; n < Nx * Ny; ++n)
        for (int i = 0; i < Q; ++i)
            f[n * Q + i] = w[i] * u[n];     // start at equilibrium

    // ---- Main LBM loop ----------------
    while ( !stepper.IsTimeAtEnd() )
    {
        double t = stepper.GetTime();

        // (1) Compute macroscopic concentration u = sum_i f_i
        for (int n = 0; n < Nx * Ny; ++n) {
            double s = 0.0;
            for (int i = 0; i < Q; ++i) {
                 s += f[n * Q + i];
            }
            u[n] = s;
        }

        // (2) Collision (BGK) with reaction source term
        for (int n = 0; n < Nx * Ny; ++n) {
            double p = u[n];
            double R = mpReactionTerm->Evaluate(t*dt,p)*dt;        // reaction term
            for (int i = 0; i < Q; ++i) {
                double feq = w[i] * p;           // D2Q5 scalar equilibrium
                double src = w[i] * R;           // weighted source
                f[n * Q + i] += -  (f[n * Q + i] - feq)/tau_target + src;
            }
        }

        // (3) Streaming into ftmp, with no-flux (bounce-back) at walls
        for (int y = 0; y < Ny; ++y)
        {
            for (int x = 0; x < Nx; ++x) 
            {
                for (int i = 0; i < Q; ++i) {
                    int xn = x + ex[i];
                    int yn = y + ey[i];

                    if (xn < 0 || xn >= Nx || yn < 0 || yn >= Ny) {
                        // Neumann / no-flux: bounce the population straight back.
                        // Opposite direction of i:  0->0,1->3,2->4,3->1,4->2
                        static const int opp[Q] = {0, 3, 4, 1, 2};
                        ftmp[idx(x, y) * Q + opp[i]] = f[idx(x, y) * Q + i];
                    } else {
                        ftmp[idx(xn, yn) * Q + i] = f[idx(x, y) * Q + i];
                    }
                }
            }
        }
        f.swap(ftmp);

        stepper.AdvanceOneTimeStep();
    }

    // ---- Recompute final concentration and write output ------------------
    for (int n = 0; n < Nx * Ny; ++n) {
        double s = 0.0;
        for (int i = 0; i < Q; ++i) s += f[n * Q + i];
        u[n] = s;
    }
    mSolution = u;
    
    std::ofstream out("u_final.dat");
    for (int y = 0; y < Ny; ++y) {
        for (int x = 0; x < Nx; ++x)
            out << u[idx(x, y)] << (x + 1 < Nx ? ' ' : '\n');
    }
    out.close();

    std::cout << "Done. Wrote u_final.dat (" << Nx << " x " << Ny << ")\n";
}

std::vector<double> LBMSolver::GetSolution()
{
  return mSolution;
}
