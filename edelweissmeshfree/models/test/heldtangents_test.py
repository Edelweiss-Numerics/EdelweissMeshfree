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
"""The discrete system of a meshfree model lets its particles hold the tangents of their material, as EdelweissFE's
implicit solvers ask for between the passes of Newton's method
(:class:`~edelweissfe.solvers.base.newtonpasses.NewtonPasses`), and the wrapper of the Marmot particles hands it on.

What the particles do with the tangents is tested in Marmot, and a whole step in the example
``198_nsni_methods_in_softening_test``."""

import numpy as np
import pytest

from edelweissmeshfree.models.test._particleplate import MATERIALS, H, particlePlate

DH_NSNI = "GradientEnhancedFiniteStrainSQCNIxDHNSNI/PlaneStrain/Quad"


def _system(particleType: str):
    """The discrete system of the plate."""

    return particlePlate(particleType, 2.5, 3).buildDiscreteSystem()


def _internalForces(system, amplitude: float) -> np.ndarray:
    """The internal forces of all particles for an uneven increment that damages them."""

    forces = []
    for number, particle in enumerate(system.particles):
        nDof = particle.nDof
        dU = amplitude * np.random.default_rng(number).uniform(-1.0, 1.0, nDof)
        dU[::3] *= 1e-2 * H
        dU[1::3] *= 1e-2 * H
        dU[2::3] = np.abs(dU[2::3]) * 1e-2  # the nonlocal field: above the damage threshold 1e-3
        P = np.zeros(nDof)
        particle.computeKernels(np.zeros(nDof * nDof), P, np.zeros(nDof), dU, 1.0, 1.0)
        forces.append(P)
    return np.concatenate(forces)


@pytest.mark.parametrize("particleType", MATERIALS)
def test_the_system_holds_tangents_if_its_particles_do(particleType):
    # those with a stored stress gradient; V-NSNI takes the tangent of the last accepted state, SQCNI has none
    assert _system(particleType).holdsTangents == ("xNSNI" in particleType or "xDHNSNI" in particleType)


def test_the_property_that_takes_the_last_accepted_tangents_needs_no_passes():
    system = _system(DH_NSNI)
    for particle in system.particles:
        particle.setProperty("NSNI current tangent", 0.0)

    assert not system.holdsTangents


def test_the_particles_hold_the_tangents_the_system_asks_for():
    system = _system(DH_NSNI)
    withOwnTangents = _internalForces(system, 1.0)

    def differsFromThatWithOwnTangents(force: np.ndarray) -> bool:
        return np.linalg.norm(force - withOwnTangents) > 1e-6 * np.linalg.norm(withOwnTangents)

    system.holdTangentsOfAcceptedState()
    assert differsFromThatWithOwnTangents(_internalForces(system, 1.0))

    # renewed at another state, then at this one
    _internalForces(system, 0.5)
    system.holdTangentsOfCurrentState()
    assert differsFromThatWithOwnTangents(_internalForces(system, 1.0))
    system.holdTangentsOfCurrentState()
    np.testing.assert_allclose(
        _internalForces(system, 1.0), withOwnTangents, rtol=0.0, atol=1e-13 * np.abs(withOwnTangents).max()
    )
