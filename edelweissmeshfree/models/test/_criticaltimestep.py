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


def estimateOfTheSystem(system, carriedWeights: np.ndarray | None = None) -> CriticalTimeStepEstimateFromTheFieldMatrix:
    """The estimate of the particles' critical time step of a discrete system, from the lumped mass and damping it
    assembles, with the given carried weights (None: without)."""

    return system.criticalTimeStepOfEntitiesWithOwnInertia(
        *system.assembleLumpedMassAndDampingOfEntitiesWithOwnInertia(serially),
        serially,
        carriedWeights,
    )


def rowSumsOfAPenaltyConstraint(
    system, constraint, weights: np.ndarray | None = None, massOfTheOthers: np.ndarray | float = 0.0
) -> np.ndarray:
    """The row sums of the mass-scaled stiffness of a penalty constraint of a discrete system at rest, as ``NED`` takes
    them: :math:`r_i = \\sum_j |K^\\mathrm{c}_{ij}|\\, w_j / (w_i \\sqrt{M_i M_j})`, with the weights of an estimate of
    the particles (None: weights of one). ``massOfTheOthers`` is the lumped mass of what is not a particle, e.g. a rigid
    body, a vector of the numbering."""

    M = np.asarray(system.assembleLumpedMassAndDampingOfEntitiesWithOwnInertia(serially)[0]) + massOfTheOthers
    scaling = np.zeros_like(M)
    scaling[M > 0.0] = 1.0 / np.sqrt(M[M > 0.0])
    w = np.ones_like(M) if weights is None else weights
    indices = np.asarray(system.locations[constraint])
    bound = np.zeros(constraint.nDof)
    zero = np.zeros(constraint.nDof)
    constraint.addBoundOfAbsoluteStiffnessTimes(
        zero, zero, (scaling * w)[indices], bound, TimeStep(0, 0.0, 0.0, 0.0, 0.0, 0.0)
    )
    rowSums = np.zeros_like(M)
    np.add.at(rowSums, indices, bound)
    return scaling / w * rowSums


def estimatesWithCarriedWeights(
    system,
    nEstimates: int,
    constraint=None,
    massOfTheOthers: np.ndarray | float = 0.0,
    weights: np.ndarray | None = None,
) -> tuple[list, list, np.ndarray]:
    """Estimates of the particles' critical time step of a discrete system at rest with carried weights, as ``NED``
    takes them one after the other: every estimate takes the weights the last one left, the first one the given ones
    (None: none, zeros), and leaves the next ones with the row sums of the penalty constraint taken with its own weights
    (:func:`rowSumsOfAPenaltyConstraint`, also for ``massOfTheOthers``).

    Returns the estimates, the row sums of the constraint taken with the weights of each (None without a constraint),
    and the weights the last estimate left."""

    M, C = system.assembleLumpedMassAndDampingOfEntitiesWithOwnInertia(serially)
    weights = np.zeros(system.numbering.nDof) if weights is None else weights
    estimates, rowSumsOfTheEstimates = [], []
    for _ in range(nEstimates):
        estimate = system.criticalTimeStepOfEntitiesWithOwnInertia(M, C, serially, weights)
        rowSums = (
            None
            if constraint is None
            else rowSumsOfAPenaltyConstraint(system, constraint, estimate.weightsOfTheRows, massOfTheOthers)
        )
        weights = estimate.weightsForTheNextEstimate(rowSums)
        estimates.append(estimate)
        rowSumsOfTheEstimates.append(rowSums)
    return estimates, rowSumsOfTheEstimates, weights


def exactCriticalTimeStep(model) -> float:
    """The critical time step of the explicit scheme for the particles' stiffness of the model, connected anew
    (:func:`exactCriticalTimeStepOfTheSystem`)."""

    model.updateConnectivity()
    return exactCriticalTimeStepOfTheSystem(model.buildDiscreteSystem())


def exactCriticalTimeStepOfTheSystem(
    system, constraints: tuple = (), massOfTheOthers: np.ndarray | float = 0.0
) -> float:
    """The critical time step of the explicit scheme for the particles' stiffness and the damping of their stabilization
    of a discrete system as it is, and for the tangent of the given constraints of it, from the eigenvalues of the
    assembled system: the largest time increment with :math:`\\lambda_\\mathrm{max}(\\boldsymbol{M}^{-1}(\\Delta t^2
    \\boldsymbol{K} + 2\\Delta t\\, \\boldsymbol{D})) \\le 4` of the central differences on the degrees of freedom with
    an inertia, whatever their lumped damping, and :math:`2/\\lambda_\\mathrm{max}` of forward Euler on those with a
    damping alone. The stiffness a particle describes for a time increment :math:`\\Delta t / 2` is
    :math:`\\boldsymbol{K} + 2 \\boldsymbol{D} / \\Delta t`, so the first limit is that of this stiffness alone.
    ``massOfTheOthers`` is the lumped mass of what is not a particle, as in :func:`rowSumsOfAPenaltyConstraint`."""

    M, C = map(np.asarray, system.assembleLumpedMassAndDampingOfEntitiesWithOwnInertia(serially))
    M = M + massOfTheOthers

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
