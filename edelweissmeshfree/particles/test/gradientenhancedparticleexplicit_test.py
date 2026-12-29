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
"""The explicit methods of a gradient-enhanced finite-strain particle with six nonlocal variables (GM7 at finite
strains) reach Python: its fields, its lumped damping, its stiffness and the bound of its absolute stiffness; and its
deactivation (:mod:`~edelweissmeshfree.particles.deactivation`): a deactivated particle keeps its mass, has no force
and no stiffness, refuses an implicit increment, keeps its deactivation in its accepted state and across a restart,
and a particle deactivation deactivates the particles that meet its criterion, once, also as part of the model.

Skipped where Marmot is not built.
"""

import itertools

import numpy as np
import pytest
from edelweissfe.points.node import Node

# GM7/COROTATIONAL: E, nu, k1, k2, k3, k4, k5, c, m, c3, fc, transitionWidth, transitionExponent, stressUnit, density,
# nonlocal viscosity eta, micro-inertia eta^2/4
ETA = 3e-4
PROPERTIES = np.array(
    [2.5e4, 0.18, 1.5e-4, 110, 30, 100, 1e-4, 25.0, 1.0, 4.0, 36.0, 4.0, 0.4, 1.0, 2.4e-9, ETA, ETA**2 / 4]
)
H = 10.0  # the side of the cubic particle


def _particle():
    from edelweissmeshfree.meshfree.approximations.marmot.marmotmeshfreeapproximation import (
        MarmotMeshfreeApproximationWrapper,
    )
    from edelweissmeshfree.meshfree.kernelfunctions.marmot.marmotmeshfreekernelfunction import (
        MarmotMeshfreeKernelFunctionWrapper,
    )
    from edelweissmeshfree.particles.marmot import marmotparticlewrapper

    if marmotparticlewrapper.__file__.endswith(".py"):
        pytest.skip("Marmot is not built")

    vertices = H * np.array([[i, j, k] for k in (0, 1) for j, i in ((0, 0), (0, 1), (1, 1), (1, 0))], dtype=float)
    particle = marmotparticlewrapper.MarmotParticleWrapper(
        "GradientEnhanced6FiniteStrainSQCNIxVNSNI/3D/Hexa",
        1,
        vertices,
        0.0,
        MarmotMeshfreeApproximationWrapper("ReproducingKernel", 3, completenessOrder=1),
        {"material": "GM7/COROTATIONAL", "properties": PROPERTIES},
    )
    particle.assignKernelFunctions(
        [
            MarmotMeshfreeKernelFunctionWrapper(
                Node(label, H * np.array(center)), "BSplineBoxed", supportRadius=1.5 * H, continuityOrder=3
            )
            for label, center in enumerate(itertools.product((-0.5, 0.5, 1.5), repeat=3))
        ]
    )
    particle.initializeYourself()

    return particle


def test_six_nonlocal_variables_are_the_field_strain_symmetric():
    particle = _particle()

    assert particle.baseFields == ["displacement", "strain symmetric"]
    assert particle.nDof == 27 * (3 + 6)


def test_the_lumped_damping_is_the_nonlocal_viscosity_on_the_nonlocal_rows():
    particle = _particle()
    C = np.zeros(particle.nDof)

    particle.computeLumpedDamping(C)

    C = C.reshape(-1, 9)
    assert np.all(C[:, :3] == 0.0)
    # the partition of unity distributes eta V0 over the nodes, for each of the six components
    np.testing.assert_allclose(C[:, 3:].sum(axis=0), ETA * H**3, rtol=1e-12)


def test_the_stiffness_leaves_the_state_unchanged():
    particle = _particle()
    state = np.array(particle._stateVars)
    K = np.zeros(particle.nDof**2)

    particle.assembleStiffness(K)

    np.testing.assert_array_equal(particle._stateVars, state)
    np.testing.assert_array_equal(particle._stateVarsTemp, state)
    K = K.reshape(particle.nDof, particle.nDof, order="F")
    # the displacement block of the elastic stiffness is symmetric and positive semi-definite, a translation is free of
    # stress
    displacement = np.array([i % 9 < 3 for i in range(particle.nDof)])
    Kuu = K[np.ix_(displacement, displacement)]
    translation = np.tile([1.0, 0.0, 0.0], particle.nDof // 9)
    np.testing.assert_allclose(Kuu @ translation, 0.0, atol=1e-8 * np.abs(Kuu).max())


def test_the_bound_of_the_absolute_stiffness_leaves_the_particle_as_it_was():
    """The bound is Marmot's visitor of the stiffness the particle describes, which leaves the particle as it was
    found: in the middle of an increment (advanced, not accepted), its working state and the internal force that
    follows the bound are those before it, with no reset by the host."""
    particle = _particle()
    nDof = particle.nDof
    particle.updatePhysicsExplicit(1e-4 * np.sin(np.arange(nDof)), 1.0, 1.0)
    state = np.array(particle._stateVarsTemp)
    before = np.zeros(nDof)
    particle.computePhysicsKernelsExplicit(before)

    particle.addBoundOfAbsoluteStiffnessTimes(
        np.ones((nDof, 1), order="F"), np.zeros((nDof, 1), order="F"), np.zeros((nDof, 1), order="F")
    )

    after = np.zeros(nDof)
    particle.computePhysicsKernelsExplicit(after)
    np.testing.assert_array_equal(particle._stateVarsTemp, state)
    np.testing.assert_array_equal(after, before)


def _advanced(particle, increment: np.ndarray):
    """Advance the particle by an explicit increment of a unit time increment and accept it."""

    particle.updatePhysicsExplicit(increment, 1.0, 1.0)
    particle.acceptStateAndPosition()


def test_a_deactivated_particle_keeps_its_mass_and_has_no_force_but_stays_in_the_nonlocal_averaging():
    """On the rows of the displacement a deactivated particle has neither a force nor a stiffness; on those of the
    nonlocal field it has both, those of the averaging: if it left it, the field would fall in its neighbors."""

    particle = _particle()
    nDof = particle.nDof
    ofTheNonlocalField = np.arange(nDof) % (3 + 6) >= 3  # per node three displacements and six nonlocal strains
    _advanced(particle, 1e-4 * np.sin(np.arange(nDof)))
    massBefore, forceBefore, forceAfter = np.zeros(nDof), np.zeros(nDof), np.zeros(nDof)
    particle.computeLumpedInertia(massBefore)
    particle.computePhysicsKernelsExplicit(forceBefore)

    assert not particle.deactivated
    particle.deactivate()
    particle.computePhysicsKernelsExplicit(forceAfter)
    np.testing.assert_allclose(forceAfter[ofTheNonlocalField], forceBefore[ofTheNonlocalField], rtol=1e-12, atol=0.0)
    assert np.any(forceBefore[ofTheNonlocalField] != 0.0)

    assert particle.deactivated
    assert particle.getResultArray("deactivated")[0] == 1.0
    particle.updatePhysicsExplicit(1e-4 * np.cos(np.arange(nDof)), 2.0, 1.0)
    force, mass = np.zeros(nDof), np.zeros(nDof)
    particle.computePhysicsKernelsExplicit(force)
    particle.computeLumpedInertia(mass)
    bound, boundOfDamping = np.zeros((nDof, 1), order="F"), np.zeros((nDof, 1), order="F")
    particle.addBoundOfAbsoluteStiffnessTimes(np.ones((nDof, 1), order="F"), bound, boundOfDamping)
    assert np.all(force[~ofTheNonlocalField] == 0.0)
    np.testing.assert_array_equal(mass, massBefore)
    assert np.all(bound[~ofTheNonlocalField] == 0.0) and np.all(boundOfDamping[~ofTheNonlocalField] == 0.0)
    assert np.any(bound[ofTheNonlocalField] > 0.0)


def test_a_deactivated_particle_refuses_an_implicit_increment_without_a_cutback():
    """A cutback would retry the increment smaller, which cannot help: the refusal is an error."""

    particle = _particle()
    particle.deactivate()
    nDof = particle.nDof

    with pytest.raises(RuntimeError, match="deactivated"):
        particle.computeKernels(np.zeros(nDof * nDof), np.zeros(nDof), np.zeros(nDof), np.zeros(nDof), 1.0, 1.0)


def test_a_vnsni_particle_needs_its_relaxation_time_in_an_implicit_increment():
    """The default, the time of a wave through the particle, is made for the explicit scheme: over the time of an
    implicit increment it would leave the particle without a stabilization."""

    particle = _particle()
    nDof = particle.nDof

    def implicitIncrement():
        particle.computeKernels(np.zeros(nDof * nDof), np.zeros(nDof), np.zeros(nDof), np.zeros(nDof), 1.0, 1.0)

    # an error, not a cutback: a smaller increment does not help
    with pytest.raises(RuntimeError, match=f"Particle {particle.number}.*NSNI relaxation time"):
        implicitIncrement()

    particle.setProperty("NSNI relaxation time", 0.1)
    implicitIncrement()


def test_the_deactivation_is_part_of_the_accepted_state_and_survives_a_restart():
    particle = _particle()
    particle.deactivate()

    # the working copy of the state is restored from the accepted one before every increment
    particle.updatePhysicsExplicit(np.zeros(particle.nDof), 1.0, 1.0)
    assert particle.deactivated

    resumed = _particle()
    resumed.readRestartData(np.array(particle.getRestartData()))
    assert resumed.deactivated


def _particlesWithVelocities(velocities: list[float]) -> list:
    """Particles whose accepted state holds the given velocity along z, the state the criterion is tried with."""

    particles = []
    for velocity in velocities:
        particle = _particle()
        particle.getResultArray("velocity")[2] = velocity
        particle.acceptStateAndPosition()
        particles.append(particle)
    return particles


def test_a_particle_deactivation_deactivates_the_particles_that_meet_its_criterion_once():
    from edelweissmeshfree.particles.deactivation import ParticleDeactivation

    slow, fast = _particlesWithVelocities([0.5, 2.0])
    deactivation = ParticleDeactivation("fast", [slow, fast], "velocity", 1.0)

    assert deactivation.deactivateTheParticlesThatMeetTheCriterion() == 1
    assert fast.deactivated and not slow.deactivated
    assert deactivation.deactivateTheParticlesThatMeetTheCriterion() == 0
    assert deactivation.numberOfDeactivatedParticles == 1


def test_the_model_deactivates_the_particles_when_they_accept_their_state():
    from edelweissmeshfree.models.mpmmodel import MPMModel
    from edelweissmeshfree.particles.deactivation import ParticleDeactivation

    model = MPMModel(3)
    slow, fast = _particlesWithVelocities([0.5, 2.0])
    model.particles = {1: slow, 2: fast}
    model.particleDeactivations.append(ParticleDeactivation("fast", [slow, fast], "velocity", 1.0))

    model.acceptTheStateOfTheEntities(0.0)

    assert fast.deactivated and not slow.deactivated


def test_a_particle_deactivation_needs_particles():
    from edelweissmeshfree.particles.deactivation import ParticleDeactivation

    with pytest.raises(ValueError, match="no particle"):
        ParticleDeactivation("none", [], "velocity", 1.0)


def test_a_particle_prepares_itself_from_its_accepted_state():
    """Preparing a particle discards the trial state of an attempt that was not accepted. After an accepted increment
    there is nothing to discard, and the particle stays as it is: its state, its geometry and its next increment are
    those of a particle brought to the accepted state from the state alone."""

    particle, fromTheState = _particle(), _particle()
    nDof = particle.nDof
    trial = 1e-4 * np.cos(np.arange(nDof))
    _advanced(particle, 1e-4 * np.sin(np.arange(nDof)))
    fromTheState.readRestartData(np.array(particle.getRestartData()))

    def assertEqual():
        np.testing.assert_array_equal(particle._stateVarsTemp, fromTheState._stateVarsTemp)
        np.testing.assert_array_equal(particle.getVertexCoordinates(), fromTheState.getVertexCoordinates())
        np.testing.assert_array_equal(particle.getCenterCoordinates(), fromTheState.getCenterCoordinates())

    particle.prepareYourself(1.0, 0.0)
    assertEqual()

    particle.updatePhysicsExplicit(trial, 2.0, 1.0)
    assert np.any(np.asarray(particle._stateVarsTemp) != np.asarray(particle._stateVars))
    particle.prepareYourself(1.0, 0.0)
    assertEqual()

    forces = np.zeros(nDof), np.zeros(nDof)
    for ofTheTwo, force in zip((particle, fromTheState), forces):
        _advanced(ofTheTwo, trial)
        ofTheTwo.prepareYourself(2.0, 0.0)
        ofTheTwo.updateShapeFunctions()
        ofTheTwo.computePhysicsKernelsExplicit(force)
    assertEqual()
    np.testing.assert_array_equal(*forces)
