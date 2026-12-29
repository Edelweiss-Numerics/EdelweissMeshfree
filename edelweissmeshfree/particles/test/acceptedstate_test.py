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
"""A particle prepares itself for an increment from its accepted state
(:meth:`~edelweissmeshfree.particles.base.baseparticle.BaseParticle.prepareYourself`). One that is there already stays
as it is, any other is brought there. The reference is a twin, the same particle of a second model, that is brought to
the accepted state from the state variables alone, as at a restart.

Skipped where Marmot is not built.
"""

import numpy as np
import pytest

from edelweissmeshfree.models.test._particleplate import MATERIALS, H, particlePlate


def _particleAndTwin(particleType: str):
    """The same particle, at the middle of the plate, of two models."""

    particles = [particlePlate(particleType, 2.0, 3).particles for _ in range(2)]
    number = sorted(particles[0])[len(particles[0]) // 2]
    return particles[0][number], particles[1][number]


def _increment(particle, phase: float) -> np.ndarray:
    return 1e-4 * H * np.sin(np.arange(particle.nDof) + phase)


def _accept(particle, increment: np.ndarray):
    particle.updatePhysicsExplicit(increment, 1.0, 1.0)
    particle.acceptStateAndPosition()


def _tryExplicitly(particle, increment: np.ndarray):
    particle.updatePhysicsExplicit(increment, 2.0, 1.0)


def _tryImplicitly(particle, increment: np.ndarray):
    nDof = particle.nDof
    particle.computeKernels(np.zeros(nDof**2), np.zeros(nDof), np.zeros(nDof), increment, 2.0, 1.0)


def _assertEqual(particle, twin):
    np.testing.assert_array_equal(particle._stateVarsTemp, twin._stateVarsTemp)
    np.testing.assert_array_equal(particle.getVertexCoordinates(), twin.getVertexCoordinates())
    np.testing.assert_array_equal(particle.getCenterCoordinates(), twin.getCenterCoordinates())


@pytest.mark.parametrize(
    "particleType, attempt",
    [(particleType, _tryExplicitly) for particleType in MATERIALS]
    # a V-NSNI particle takes no implicit increment
    + [(particleType, _tryImplicitly) for particleType in MATERIALS if "VNSNI" not in particleType],
)
def test_a_particle_prepares_itself_from_its_accepted_state(particleType, attempt):
    particle, twin = _particleAndTwin(particleType)
    _accept(particle, _increment(particle, 0.0))
    twin.readRestartData(np.array(particle.getRestartData()))

    # after an accepted increment there is nothing to discard
    particle.prepareYourself(1.0, 0.0)
    _assertEqual(particle, twin)

    # the trial state of an attempt that is not accepted is discarded
    attempt(particle, _increment(particle, 1.0))
    assert np.any(np.asarray(particle._stateVarsTemp) != np.asarray(particle._stateVars))
    particle.prepareYourself(1.0, 0.0)
    _assertEqual(particle, twin)

    # and the next increment is the one of the twin
    for p in (particle, twin):
        _accept(p, _increment(p, 2.0))
        p.prepareYourself(2.0, 0.0)
    _assertEqual(particle, twin)


def test_a_deactivated_particle_prepares_itself_from_the_state_of_its_deactivation():
    particle, twin = _particleAndTwin("GradientEnhancedFiniteStrainSQCNIxVNSNI/PlaneStrain/Quad")
    _accept(particle, _increment(particle, 0.0))
    particle.deactivate()
    particle.prepareYourself(1.0, 0.0)

    twin.readRestartData(np.array(particle.getRestartData()))
    assert particle.deactivated and twin.deactivated
    _assertEqual(particle, twin)
