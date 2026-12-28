# -*- coding: utf-8 -*-
#  ---------------------------------------------------------------------
#
#  _____    _      _              _         __  __ ____  __  __
# | ____|__| | ___| |_      _____(_)___ ___|  \/  |  _ \|  \/  |
# |  _| / _` |/ _ \ \ \ /\ / / _ \ / __/ __| |\/| | |_) | |\/| |
# | |__| (_| |  __/ |\ V  V /  __/ \__ \__ \ |  | |  __/| |  | |
# |_____\__,_|\___|_| \_/\_/ \___|_|___/___/_|  |_|_|   |_|  |_|
#
#
#  Unit of Strength of Materials and Structural Analysis
#  University of Innsbruck,
#  2023 - today
#
#  Matthias Neuner matthias.neuner@uibk.ac.at
#
#  This file is part of EdelweissMeshfree.
#
#  This library is free software; you can redistribute it and/or
#  modify it under the terms of the GNU Lesser General Public
#  License as published by the Free Software Foundation; either
#  version 2.1 of the License, or (at your option) any later version.
#
#  The full text of the license can be found in the file LICENSE.md at
#  the top level directory of EdelweissMeshfree.
#  ---------------------------------------------------------------------
"""The critical time step of the particles' explicit scheme for the tests: the estimate the discrete system gives
(:meth:`~edelweissmeshfree.models.mpmdiscretesystem.MPMDiscreteSystem.criticalTimeStepOfEntitiesWithOwnInertia`)
and the exact one, from the eigenvalues of the assembled tangent."""

import numpy as np
from edelweissfe.timesteppers.timestep import TimeStep
from edelweissfe.utils.residualtangentcheck import residualContributionAndTangent

from edelweissmeshfree.models.mpmdiscretesystem import (
    CriticalTimeStepEstimateFromTheFieldMatrix,
)


def serially(entities, work):
    """The loop over the chunks of independent entities, in one chunk."""

    return [work(entities)]


def estimateOfTheSystem(
    system, weightsOfTheEstimate: np.ndarray | None = None
) -> CriticalTimeStepEstimateFromTheFieldMatrix:
    """The estimate of the particles' critical time step of a discrete system, from the lumped mass and damping it
    assembles, with the given carried weights (None: without)."""

    return system.criticalTimeStepOfEntitiesWithOwnInertia(
        system.assembleLumpedMassOfEntitiesWithOwnInertia(serially),
        system.assembleLumpedDampingOfEntitiesWithOwnInertia(serially),
        serially,
        weightsOfTheEstimate,
    )


def exactCriticalTimeStep(model) -> float:
    """The critical time step of the explicit scheme for the particles' stiffness of the model, connected anew
    (:func:`exactCriticalTimeStepOfTheSystem`)."""

    model.updateConnectivity()
    return exactCriticalTimeStepOfTheSystem(model.buildDiscreteSystem())


def exactCriticalTimeStepOfTheSystem(system, constraints: tuple = ()) -> float:
    """The critical time step of the explicit scheme for the particles' stiffness and the damping of their stabilization
    of a discrete system as it is, and for the tangent of the given constraints of it, from the eigenvalues of the
    assembled system: the largest time increment with :math:`\\lambda_\\mathrm{max}(\\boldsymbol{M}^{-1}(\\Delta t^2
    \\boldsymbol{K} + 2\\Delta t\\, \\boldsymbol{D})) \\le 4` of the central differences on the degrees of freedom with
    an inertia, whatever their lumped damping, and :math:`2/\\lambda_\\mathrm{max}` of forward Euler on those with a
    damping alone. The stiffness a particle describes for a time increment :math:`\\Delta t / 2` is
    :math:`\\boldsymbol{K} + 2 \\boldsymbol{D} / \\Delta t`, so the first limit is that of this stiffness alone."""

    M = np.asarray(system.assembleLumpedMassOfEntitiesWithOwnInertia(serially))
    C = np.asarray(system.assembleLumpedDampingOfEntitiesWithOwnInertia(serially))

    ofTheConstraints = np.zeros((len(M), len(M)))
    for constraint in constraints:
        zero = np.zeros(constraint.nDof)
        _, tangent = residualContributionAndTangent(constraint, zero, zero, TimeStep(0, 0.0, 0.0, 0.0, 0.0, 0.0))
        indices = np.asarray(system.locations[constraint])
        ofTheConstraints[np.ix_(indices, indices)] += tangent

    def stiffnessOver(timeIncrement: float) -> np.ndarray:
        K = ofTheConstraints.copy()
        for particle in system.particles:
            nDof = particle.nDof
            stiffness = np.zeros(nDof * nDof)
            particle.assembleStiffness(stiffness, timeIncrement)
            indices = np.asarray(system.locations.ofEntity[particle])
            K[np.ix_(indices, indices)] += stiffness.reshape(nDof, nDof, order="F")
        return K

    # linear in the inverse of the time increment, for the rate-independent materials of the tests
    overUnitTime, overTwice = stiffnessOver(1.0), stiffnessOver(2.0)
    D = 2.0 * (overUnitTime - overTwice)
    K = 2.0 * overTwice - overUnitTime

    def largestEigenvalue(matrix: np.ndarray, divisor: np.ndarray, dofs: np.ndarray) -> float:
        scaling = 1.0 / np.sqrt(divisor[dofs])
        return np.max(np.abs(np.linalg.eigvals(scaling[:, None] * matrix[np.ix_(dofs, dofs)] * scaling[None, :])))

    criticalTimeStep = np.inf
    secondOrder, firstOrder = M > 0.0, (M == 0.0) & (C > 0.0)
    if secondOrder.any():
        stable, unstable = 0.0, 2.0 / np.sqrt(largestEigenvalue(K, M, secondOrder))
        criticalTimeStep = unstable
        if np.any(D):
            while unstable - stable > 1e-6 * unstable:
                dt = 0.5 * (stable + unstable)
                if largestEigenvalue(dt**2 * K + 2.0 * dt * D, M, secondOrder) <= 4.0:
                    stable = dt
                else:
                    unstable = dt
            criticalTimeStep = stable
    if firstOrder.any():
        criticalTimeStep = min(criticalTimeStep, 2.0 / largestEigenvalue(K, C, firstOrder))
    return criticalTimeStep
