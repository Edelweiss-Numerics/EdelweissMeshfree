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
"""The one assembly of the lumped mass of the particles gives a node without inertia zero: a node whose mass is not
positive, or positive only at round-off, as for a kernel function that the particles reach only where it vanishes. The
explicit dynamic solver ``NED`` divides by this mass, and the implicit dynamic solver integrates the nodes it is positive
at."""

from types import SimpleNamespace

import numpy as np
from edelweissfe.numerics.dofvector import DofVector
from edelweissfe.sets.nodeset import NodeSet

from edelweissmeshfree.models.mpmdiscretesystem import (
    COEFFICIENT_AT_ROUND_OFF,
    MPMDiscreteSystem,
)


class _ParticleOfMass:
    """A stand-in for a particle: it reports the given lumped mass at the one degree of freedom of its node."""

    def __init__(self, mass: float, deactivated: bool = False):
        self.mass = mass
        self.deactivated = deactivated

    def computeLumpedInertia(self, M: np.ndarray):
        M += self.mass


class _LocationsOfOneDofPerParticle:
    """A stand-in for the locations of the particles: one degree of freedom per particle, in their order, of the field
    ``displacement`` unless ``fields`` gives the degrees of freedom of each field."""

    def __init__(self, particles: list, fields: dict[str, slice] | None = None):
        self.particles = particles
        self.cells = []
        self.cellElements = []
        self.ofEntity = {particle: np.array([index], dtype=np.int32) for index, particle in enumerate(particles)}
        self.numbering = SimpleNamespace(
            nDof=len(particles), idcsOfFieldsInDofVector=fields or {"displacement": slice(0, len(particles))}
        )

    def ofEntities(self, particles: list) -> list[np.ndarray]:
        return [self.ofEntity[particle] for particle in particles]

    def constructDofVector(self) -> DofVector:
        return DofVector(len(self.ofEntity), self)


def _lumpedMass(particles: list, fields: dict[str, slice] | None = None) -> DofVector:
    """The lumped mass of the particles, assembled by the system."""

    model = SimpleNamespace(materialPoints={}, particles=dict(enumerate(particles)), cellElements={})
    system = MPMDiscreteSystem(
        model,
        _LocationsOfOneDofPerParticle(particles, fields),
        NodeSet("nodes with persistent field values", []),
        NodeSet("nodes with volatile field values", []),
        None,
    )
    return system.assembleLumpedMassOfEntitiesWithOwnInertia(lambda entities, work: [work(entities)])


def test_a_node_without_inertia_gets_no_mass():
    masses = [1.0, 0.1 * COEFFICIENT_AT_ROUND_OFF, -0.1, 0.25, 10.0 * COEFFICIENT_AT_ROUND_OFF]

    M = _lumpedMass([_ParticleOfMass(mass) for mass in masses])

    np.testing.assert_array_equal(M, [1.0, 0.0, 0.0, 0.25, 10.0 * COEFFICIENT_AT_ROUND_OFF])


def test_a_nonlocal_field_has_no_inertia_where_only_deactivated_particles_reach_unless_no_active_particle_has_it():
    """The inertia of a nonlocal field is zero at a node that only a deactivated particle reaches, that of the
    displacement is not. A field that no active particle has keeps its inertia, whatever other particles are active.
    Every particle has one degree of freedom: particles 0 and 1 of the displacement, 2 and 3 of the nonlocal field."""

    fields = {"displacement": slice(0, 2), "nonlocal damage": slice(2, 4)}

    def lumpedMass(deactivated: list[bool]) -> DofVector:
        return _lumpedMass([_ParticleOfMass(1.0, isDeactivated) for isDeactivated in deactivated], fields)

    np.testing.assert_array_equal(lumpedMass([False, False, False, False]), [1.0, 1.0, 1.0, 1.0])
    np.testing.assert_array_equal(lumpedMass([False, True, False, True]), [1.0, 1.0, 1.0, 0.0])
    np.testing.assert_array_equal(lumpedMass([False, True, True, True]), [1.0, 1.0, 1.0, 1.0])
