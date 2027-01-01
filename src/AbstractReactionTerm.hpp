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

#ifndef ABSTRACTREACTIONTERM_HPP_
#define ABSTRACTREACTIONTERM_HPP_

/**
 * An abstract class to capture the reaction term in a reaction diffusion equation.
 * The euqation is 
 * du/dt = div(D*grad(u)) + R(u,t)
 * 
 * This class describes the term R(u,t)
 */
class AbstractReactionTerm
{

public:
    /**
     * Constructor
     */
    AbstractReactionTerm()
    {}

    /**
     * Virtual destructor, since this class has virtual methods.
     */
    virtual ~AbstractReactionTerm()
    {}

    /**
     * Must be implemented in children classes.
     * Given the solution u at time t, this class 
     * method returns the R(u,t) term in the reaction dioffusion 
     * equation. This method should return the value in units of 
     * [Units of u]/[Units of time] to match the du/dt term on the LHS
     */
    virtual double Evaluate(double t, double u) = 0;
};

#endif /*ABSTRACTREACTIONTERM_HPP_*/
