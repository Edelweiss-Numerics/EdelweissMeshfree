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
"""The estimate of the critical time step of the particles is safe and tight: the explicit particle scheme, integrated
by hand with the central difference method on fixed kernel functions, is stable at the estimate and unstable at twice
it. The particles bound the row sums of their absolute stiffness by the Cauchy-Schwarz inequality over their nodes,
which costs a little of the increment.
Skipped where Marmot is not built."""

import numpy as np
import pytest
from edelweissfe.timesteppers.timestep import TimeStep

from edelweissmeshfree.models.test._criticaltimestep import (
    estimateOfTheSystem,
    exactCriticalTimeStepOfTheSystem,
    serially,
)
from edelweissmeshfree.models.test._particleplate import NU, RHO, E, H, particlePlate


def _isStable(model, dt: float, nIncrements: int = 400) -> bool:
    """The central difference method by hand on the fixed kernel functions, from a velocity projected from the
    particles' momentum; unstable if the nodal velocity grows by 1e3."""
    system = model.buildDiscreteSystem()
    particles = system.particles
    M = np.asarray(system.assembleLumpedMassOfEntitiesWithOwnInertia(lambda entities, work: [work(entities)]))
    Minv = np.where(M > 0.0, 1.0 / np.where(M > 0.0, M, 1.0), 0.0)
    ofEntity = system.locations.ofEntity

    rng = np.random.default_rng(0)
    momentum = np.zeros_like(M)
    for p in particles:
        p.getResultArray("velocity")[:2] = rng.uniform(-1.0, 1.0, 2)
        pp = np.zeros(p.nDof)
        p.computeLumpedMomentum(pp)
        momentum[ofEntity[p]] += pp
    V = Minv * momentum
    V0 = np.abs(V).max()

    force = np.zeros_like(M)
    for increment in range(nIncrements):
        V -= dt * Minv * force
        dU = dt * V
        force[:] = 0.0
        for p in particles:
            p.updatePhysicsExplicit(np.ascontiguousarray(dU[ofEntity[p]]), increment * dt, dt)
            p.acceptStateAndPosition()
        for p in particles:
            fp = np.zeros(p.nDof)
            p.computePhysicsKernelsExplicit(fp)
            force[ofEntity[p]] += fp
        if not np.abs(V).max() < 1e3 * V0:
            return False
    return True


@pytest.mark.parametrize(
    "particleType, supportFactor, kernelOrder",
    [
        ("DisplacementSQCNIxNSNI/PlaneStrain/Quad", 2.2, 3),
        ("DisplacementSQCNIxNSNI/PlaneStrain/Quad", 1.6, 2),
        # The nonlocal field of this particle gets neither a mass nor a damping with this material: this case checks
        # the displacement block; the nonlocal field, of first and of second order, is tested in
        # solvers/test/ned_gradientenhancedparticles_test.py.
        ("GradientEnhancedFiniteStrainSQCNIxVNSNI/PlaneStrain/Quad", 2.8, 3),
        # the section r-z of a ring, the plate at an inner radius of twice its particles' size
        ("DisplacementSQCNI/Axisymmetric/Quad", 2.8, 3),
        ("GradientEnhancedFiniteStrainSQCNIxVNSNI/Axisymmetric/Quad", 2.8, 3),
    ],
)
def test_the_estimate_is_stable_and_within_a_factor_of_the_critical_time_step(particleType, supportFactor, kernelOrder):
    estimate = estimateOfTheSystem(particlePlate(particleType, supportFactor, kernelOrder).buildDiscreteSystem()).value

    assert _isStable(particlePlate(particleType, supportFactor, kernelOrder), estimate)
    assert not _isStable(particlePlate(particleType, supportFactor, kernelOrder), 2.0 * estimate)


def _plateWithAPenaltySupport(penalty: float):
    """The plate with a support held by a penalty on its left edge
    (:class:`~edelweissmeshfree.constraints.particlepenaltyweakdirichtlet.ParticlePenaltyWeakDirichlet`): its discrete
    system, the lumped mass and damping of the particles, the row sums of the support's mass-scaled stiffness, and the
    exact critical time step of the particles' tangent with the support's springs and without them."""

    from edelweissmeshfree.constraints.particlepenaltyweakdirichtlet import (
        ParticlePenaltyWeakDirichlet,
    )

    model = particlePlate("DisplacementSQCNIxNSNI/PlaneStrain/Quad", 2.2, 3)
    leftColumn = [p for p in model.particles.values() if p.getCenterCoordinates()[0] < 10.0]
    support = ParticlePenaltyWeakDirichlet(
        "support", model, leftColumn, "displacement", {0: 0.0}, penalty, [0, 3], interpolationLinearizedAboutCenter=True
    )
    model.constraints["support"] = support
    model.updateConnectivity()
    system = model.buildDiscreteSystem()

    M = np.asarray(system.assembleLumpedMassOfEntitiesWithOwnInertia(serially))
    C = np.asarray(system.assembleLumpedDampingOfEntitiesWithOwnInertia(serially))
    withMass = M > 0.0
    s = np.zeros_like(M)
    s[withMass] = 1.0 / np.sqrt(M[withMass])

    indices = np.asarray(system.locations[support])
    bound = np.zeros(support.nDof)
    zero = np.zeros(support.nDof)
    support.addBoundOfAbsoluteStiffnessTimes(zero, zero, s[indices], bound, TimeStep(0, 0.0, 0.0, 0.0, 0.0, 0.0))
    rowSums = np.zeros_like(M)
    np.add.at(rowSums, indices, bound)
    rowSums *= s

    return (
        system,
        M,
        C,
        rowSums,
        exactCriticalTimeStepOfTheSystem(system, (support,)),
        exactCriticalTimeStepOfTheSystem(system),
    )


@pytest.mark.parametrize("penalty", [1e3, 1e5, 1e7])
def test_the_rows_of_a_penalty_support_added_to_the_particles_bound_the_exact_eigenvalue(penalty):
    """The row sums of the support's mass-scaled stiffness, added to the particles' rows inside their field matrix
    (:class:`~edelweissmeshfree.models.mpmdiscretesystem.CriticalTimeStepEstimateFromTheFieldMatrix`), bound the largest
    eigenvalue of the particles' tangent with the support's springs, from a support softer than the particles, which
    leaves their estimate as it is, to one far stiffer, which sets it."""

    system, M, C, rowSums, exactWithTheSupport, exactAlone = _plateWithAPenaltySupport(penalty)

    estimate = system.criticalTimeStepOfEntitiesWithOwnInertia(M, C, serially)
    withTheSupport = estimate.criticalTimeStep(rowSums)
    alone = estimate.value

    assert alone <= exactAlone
    assert withTheSupport <= exactWithTheSupport
    assert withTheSupport > 0.25 * exactWithTheSupport
    if exactWithTheSupport < 0.5 * exactAlone:
        assert withTheSupport < alone, "a support that sets the critical time step lowers the estimate"


@pytest.mark.parametrize("penalty", [1e3, 1e5, 1e7])
@pytest.mark.parametrize("supportSinceTheEstimate", [False, True], ids=["support at the estimate", "support since"])
def test_with_carried_weights_the_rows_of_a_penalty_support_bound_the_exact_eigenvalue(
    penalty, supportSinceTheEstimate, monkeypatch
):
    """With weights carried over a few estimates: where the support takes part in the discrete system at the estimate,
    the weights of the field it acts on stay constant per field, and the estimate is the one without carried weights,
    to round-off, alone and with the support's rows. A support that acts on a field whose weights are carried -- one that
    acts since the estimate, as a contact paired anew -- adds its rows times the largest weight of the block over the
    weight of the row, which still bounds the largest eigenvalue with its springs."""

    from edelweissmeshfree.models.mpmdiscretesystem import MPMDiscreteSystem

    if supportSinceTheEstimate:
        monkeypatch.setattr(
            MPMDiscreteSystem,
            "_dofsOfTheFieldsOfTheConstraints",
            lambda system: np.zeros(system.numbering.nDof, dtype=bool),
        )
    system, M, C, rowSums, exactWithTheSupport, exactAlone = _plateWithAPenaltySupport(penalty)
    withoutWeights = system.criticalTimeStepOfEntitiesWithOwnInertia(M, C, serially)
    weights = np.zeros(system.numbering.nDof)
    for _ in range(8):
        estimate = system.criticalTimeStepOfEntitiesWithOwnInertia(M, C, serially, weights)

    assert estimate.value <= exactAlone
    assert estimate.criticalTimeStep(rowSums) <= exactWithTheSupport
    if supportSinceTheEstimate:
        assert estimate.value > 1.05 * withoutWeights.value, "the weights are carried in the field of the support"
    else:
        assert estimate.value == pytest.approx(withoutWeights.value, rel=1e-12)
        assert estimate.criticalTimeStep(rowSums) == pytest.approx(withoutWeights.criticalTimeStep(rowSums), rel=1e-12)


@pytest.mark.parametrize(
    "axisymmetricParticle, planeStrainTwin, supportFactor",
    [
        ("DisplacementSQCNI/Axisymmetric/Quad", "DisplacementSQCNI/PlaneStrain/Quad", 2.2),
        (
            "GradientEnhancedFiniteStrainSQCNIxVNSNI/Axisymmetric/Quad",
            "GradientEnhancedFiniteStrainSQCNIxVNSNI/PlaneStrain/Quad",
            2.8,
        ),
    ],
)
def test_the_estimate_of_axisymmetric_particles_is_as_tight_as_that_of_their_plane_strain_twins(
    axisymmetricParticle, planeStrainTwin, supportFactor
):
    """On a grid of 24 x 24 particles, the section of a thick ring at an inner radius of ten particles, the estimate of
    the critical time step is a lower bound of the exact one (from the eigenvalues of the assembled system), below it by
    the same factor as for the plane strain twin, within a few percent: the ring weight scales the mass and the
    stiffness of a particle alike, and the hoop terms, of the order of :math:`(h / r)^2`, a percent here, of the gradient
    terms of the particle's size, are small next to them. What is lost is the Collatz-Wielandt bound of the absolute
    value of the stiffness with weights constant per field, and the Cauchy-Schwarz bound of the particles' rows. Weights
    carried over a few estimates take a step of the power iteration each and close part of that gap, again for both
    alike."""

    def exactOverEstimates(particleType):
        system = particlePlate(particleType, supportFactor, 3, nX=24, nY=24, innerRadius=10 * H).buildDiscreteSystem()
        exact = exactCriticalTimeStepOfTheSystem(system)
        weights = np.zeros(system.numbering.nDof)
        estimates = [estimateOfTheSystem(system, weights).value for _ in range(20)]
        return [exact / estimate for estimate in (estimates[0], estimates[-1])]

    axisymmetric, planeStrain = exactOverEstimates(axisymmetricParticle), exactOverEstimates(planeStrainTwin)

    for constant, carried in (axisymmetric, planeStrain):
        assert 1.0 <= carried < constant
    np.testing.assert_allclose(axisymmetric, planeStrain, rtol=0.05)


def _scaledMatricesOfTheParticles(system):
    """The bounds of the row sums of the particles' mass-scaled stiffness and damping, with unit weights."""

    M = np.asarray(system.assembleLumpedMassOfEntitiesWithOwnInertia(serially))
    scaling = np.where(M > 0.0, 1.0 / np.sqrt(np.where(M > 0.0, M, 1.0)), 0.0)
    rows = np.zeros((2, len(M)))
    for particle in system.particles:
        indices = np.asarray(system.locations.ofEntity[particle])
        ofTheParticle = [np.zeros((particle.nDof, 1), order="F") for _ in range(2)]
        particle.addBoundOfAbsoluteStiffnessTimes(np.asfortranarray(scaling[indices, None]), *ofTheParticle)
        for row, bound in zip(rows, ofTheParticle):
            row[indices] += bound[:, 0]
    return scaling * rows


@pytest.mark.parametrize("relaxationTimeOverDefault", [1.0, 10.0, 100.0])
def test_the_estimate_contains_the_damping_of_the_stabilization(relaxationTimeOverDefault):
    """The stabilization of V-NSNI is a damping that acts with the velocity of the increment before, so it lowers the
    critical time step. The longer its relaxation time, the more it does: at the default a little, at a hundred times
    the default it sets the critical time step. The estimate follows, and is stable; the estimate from the stiffness
    alone, which is the one without a stabilization, is not where the damping sets the limit."""

    def plate(relaxationTime=None):
        model = particlePlate("DisplacementSQCNIxVNSNI/PlaneStrain/Quad", 2.2, 3)
        if relaxationTime is not None:
            for particle in model.particles.values():
                particle.setProperty("NSNI relaxation time", relaxationTime)
        return model

    edgeOverWaveSpeed = H / np.sqrt(E * (1 - NU) / ((1 + NU) * (1 - 2 * NU)) / RHO)
    relaxationTime = relaxationTimeOverDefault * edgeOverWaveSpeed
    system = plate(relaxationTime).buildDiscreteSystem()

    estimate = estimateOfTheSystem(system).value
    if relaxationTimeOverDefault == 1.0:
        assert estimate == pytest.approx(estimateOfTheSystem(plate().buildDiscreteSystem()).value, rel=1e-9)
    assert estimate <= exactCriticalTimeStepOfTheSystem(system)
    assert _isStable(plate(relaxationTime), estimate)

    k, d = _scaledMatricesOfTheParticles(system)
    assert estimate == pytest.approx(np.min(4.0 / (d + np.sqrt(d**2 + 4.0 * k))), rel=1e-12)

    withoutDamping = estimateOfTheSystem(plate(0.0).buildDiscreteSystem()).value
    assert estimate < withoutDamping
    if relaxationTimeOverDefault == 100.0:
        assert not _isStable(plate(relaxationTime), withoutDamping)
