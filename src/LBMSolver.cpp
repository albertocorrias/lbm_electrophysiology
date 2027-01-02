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
#include "DistributedTetrahedralMeshPartitionType.hpp"

template<unsigned SPACE_DIM, unsigned Q_DIM>
LBMSolver<SPACE_DIM,Q_DIM>::LBMSolver(AbstractReactionTerm* pReactionTerm, 
        ChasteCuboid<SPACE_DIM> geometry, double SpaceStep)
    : mpReactionTerm(pReactionTerm),
      mpMesh(new DistributedTetrahedralMesh<2,2>(DistributedTetrahedralMeshPartitionType::DUMB)),
      mSpaceStep(SpaceStep),
      mLx(0),
      mLy(0),
      mLz(0)
{
    if (pReactionTerm == nullptr)
    {
        EXCEPTION("Please pass a valid pointer to a reaction term class to the LBM solver");
    }
    mLx = geometry.GetWidth(0u);
    if (SPACE_DIM > 1)
    {
        mLy = geometry.GetWidth(1u);
    }
    if (SPACE_DIM > 2)
    {
        mLz = geometry.GetWidth(2u);
    }
    mpMesh->ConstructRegularSlabMesh(mSpaceStep,mLx,mLy, mLz);
}

template<unsigned SPACE_DIM, unsigned Q_DIM>
LBMSolver<SPACE_DIM,Q_DIM>::~LBMSolver()
{
    delete mpMesh;
}
/**
 * D is in cm^2/sec. The one used in lattice units is determined by the choice of tau_target
 */
template<unsigned SPACE_DIM, unsigned Q_DIM>
void LBMSolver<SPACE_DIM,Q_DIM>::Solve(double end_time, double D,
                            const std::vector<double>& u0, double tau_target)
{
    // reaction_diffusion_lbm.cpp
    // Simple D2Q5 Lattice Boltzmann solver for a reaction-diffusion PDE
    //   d(u)/dt = D * laplacian(u) + R(u)

    const unsigned    Nx    = std::ceil((mLx/mSpaceStep) - DBL_EPSILON) + 1; //static_cast<unsigned>(mLx/mSpaceStep);     // grid points in x
    const unsigned    Ny    = std::ceil((mLy/mSpaceStep) - DBL_EPSILON) + 1;     // grid points in y

    // D2Q5 weights and velocity set: 0:rest 1:E 2:N 3:W 4:S
    const double w[Q_DIM]  = {2.0/6.0, 1.0/6.0, 1.0/6.0, 1.0/6.0, 1.0/6.0};
    const int   ex[Q_DIM] = { 0, 1, 0, -1,  0};
    const int   ey[Q_DIM] = { 0, 0, 1,  0, -1};
    const double cs2   = 1.0 / 3.0; //cs^2 = 1/3 for D2Q5.

    //Obtain the D in lattice units based on the tau target
    const double D_lat = cs2 * (tau_target - 0.5);  // dimensionless lattice diffusivity
    const double dt = D_lat * mSpaceStep * mSpaceStep / D; // [ms]. Once tau is fixed, the D in physical unit will determine the time step
    
    //We calculate the actual end time based on user input and the necessity of having dt as above
    int simulation_steps = std::ceil((end_time/dt) - DBL_EPSILON);
    double adjusted_end_time = dt*simulation_steps;
    TimeStepper stepper(0, adjusted_end_time,dt,true);//forcing constant time step.

    
    auto idx = [Nx](int x, int y) { return x + Nx * y; };
    // ---- Allocate distribution functions ---------------------------------
    std::vector<double> f (Nx * Ny * Q_DIM); //local populations
    std::vector<double> ftmp(Nx * Ny * Q_DIM);
    std::vector<double> u = u0; // macroscopic solution


    for (auto node_iter = mpMesh->GetNodeIteratorBegin();
            node_iter != mpMesh->GetNodeIteratorEnd();
            ++node_iter)
    {
        unsigned node_index = node_iter->GetIndex();
        for (unsigned i = 0; i < Q_DIM; ++i) {
            f[node_index * Q_DIM + i] = w[i] * u[node_index];     // start at equilibrium
        }
    }

    // ---- Main LBM loop ----------------
    while ( !stepper.IsTimeAtEnd() )
    {
        double t = stepper.GetTime();

        // (1) Compute macroscopic concentration u = sum_i f_i
        for (auto node_iter = mpMesh->GetNodeIteratorBegin();
                node_iter != mpMesh->GetNodeIteratorEnd();
                ++node_iter)
        {
            unsigned node_index = node_iter->GetIndex();
            double s = 0.0;
            for (unsigned i = 0u; i < Q_DIM; ++i) {
                 s += f[node_index * Q_DIM + i];
            }
            u[node_index] = s;
        }

        // (2) Collision (BGK) with reaction source term
        for (auto node_iter = mpMesh->GetNodeIteratorBegin();
                node_iter != mpMesh->GetNodeIteratorEnd();
                ++node_iter)
        {
            unsigned node_index = node_iter->GetIndex();
            double p = u[node_index];
            double R = mpReactionTerm->Evaluate(t*dt,p)*dt;        // reaction term
            for (unsigned i = 0u; i < Q_DIM; ++i) {
                double feq = w[i] * p;           // D2Q5 scalar equilibrium
                double src = w[i] * R;           // weighted source
                f[node_index * Q_DIM + i] += -  (f[node_index * Q_DIM + i] - feq)/tau_target + src;
            }
        }

        // (3) Streaming into ftmp, with no-flux (bounce-back) at walls
        for (auto node_iter = mpMesh->GetNodeIteratorBegin();
            node_iter != mpMesh->GetNodeIteratorEnd();
            ++node_iter)
        {
            unsigned node_index = node_iter->GetIndex();
            auto d = std::div((int)node_index, (int)Nx);
            int x = d.rem;   // node_index % Nx
            int y = d.quot;  // node_index / Nx  

            for (unsigned i = 0u; i < Q_DIM; ++i) {
                int xn = x + ex[i];
                int yn = y + ey[i];

                if (xn < 0 || xn >= (int) Nx || yn < 0 || yn >= (int) Ny) {
                    // Neumann / no-flux: bounce the population straight back.
                    // Opposite direction of i:  0->0,1->3,2->4,3->1,4->2
                    static const int opp[Q_DIM] = {0, 3, 4, 1, 2};
                    ftmp[node_index* Q_DIM + opp[i]] = f[node_index* Q_DIM + i];
                } else {
                    ftmp[idx(xn, yn) * Q_DIM + i] = f[node_index * Q_DIM + i];
                }
            }
        }
        f.swap(ftmp);

        stepper.AdvanceOneTimeStep();
    }

    // ---- Recompute final concentration and write output ------------------
    for (unsigned n = 0u; n < Nx * Ny; ++n) {
        double s = 0.0;
        for (unsigned i = 0u; i < Q_DIM; ++i) s += f[n * Q_DIM + i];
        u[n] = s;
    }
    mSol = u;
    
    std::ofstream out("u_final.dat");
    for (unsigned y = 0u; y < Ny; ++y) {
        for (unsigned x = 0u; x < Nx; ++x)
            out << u[idx(x, y)] << (x + 1 < Nx ? ' ' : '\n');
    }
    out.close();

    std::cout << "Done. Wrote u_final.dat (" << Nx << " x " << Ny << ")\n";
}

template<unsigned SPACE_DIM, unsigned Q_DIM>
std::vector<double> LBMSolver<SPACE_DIM,Q_DIM>::GetSolution()
{
  return mSol;
}

// Explicit instantiation
template class LBMSolver<2,5>; //D2Q5 allowed