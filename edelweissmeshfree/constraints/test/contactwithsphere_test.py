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
"""The contact of the documentation page on constraints, "A penalty contact of your own": this file holds its code, and
checks that it is the contact with an analytical surface."""

import numpy as np
import pytest
from edelweissfe.points.node import Node
from edelweissfe.timesteppers.timestep import TimeStep

from edelweissmeshfree.constraints.base.penaltyspringsexplicit import (
    PenaltySpringsOnPointsOfParticlesExplicit,
)
from edelweissmeshfree.constraints.explicit.particlepenaltyrigidbodycontactexplicit import (
    ParticlePenaltyContactImplicitSurfaceConstraintExplicit,
)
from edelweissmeshfree.constraints.test._residualtangent import ParticleStandIn
from edelweissmeshfree.models.mpmmodel import MPMModel


class ContactWithSphere(PenaltySpringsOnPointsOfParticlesExplicit):
    def __init__(self, name, particles, model, center, radius, penaltyParameter):
        self._center, self._radius = np.asarray(center), radius
        super().__init__(
            name,
            particles,
            model,
            location="center",
            faceIDs=None,
            vertexIDs=None,
            penaltyParameter=penaltyParameter,
            doProximityCheck=True,
            proximityFactor=2.0,
            interpolationLinearizedAboutCenter=False,
        )

    def _distancesToTheSphere(self, coordinates):
        return np.linalg.norm(coordinates - self._center, axis=1) - self._radius

    def _arePointsWithinReach(self, reachOfPoints, time):
        return self._distancesToTheSphere(self._coordinates) < reachOfPoints

    def _gapsOfPoints(self, pointIndices, timeStep):
        return self._distancesToTheSphere(self._coordinates[pointIndices])

    def _gradientsOfTheGaps(self, pointIndices):
        fromTheCenter = self._coordinates[pointIndices] - self._center
        return fromTheCenter / np.linalg.norm(fromTheCenter, axis=1)[:, None]


def test_the_contact_with_a_sphere_is_the_one_with_its_signed_distance():
    """In 2D, with a circle, two particles that penetrate it and one that does not."""

    model = MPMModel(2)
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    nodes = [Node(label, x) for label, x in enumerate(corners, start=1)]
    particles = [
        ParticleStandIn(nodes, center, center + 0.1 * (2.0 * corners - 1.0))
        for center in np.array([[0.4, 0.5], [0.6, 0.7], [0.9, 0.1]])
    ]
    center, radius, penalty = np.array([0.5, 0.5]), 0.3, 1e3

    sphere = ContactWithSphere("sphere", particles, model, center, radius, penalty)
    surface = ParticlePenaltyContactImplicitSurfaceConstraintExplicit(
        "surface",
        particles,
        lambda x: np.linalg.norm(x - center) - radius,
        lambda x: (x - center) / np.linalg.norm(x - center),
        model,
        penaltyParameter=penalty,
    )

    timeStep = TimeStep(1, 0.1, 0.1, 0.1, 0.1, 0.1)
    forces, bounds = [], []
    for contact in (sphere, surface):
        contact.updateConnectivity(model)
        zero = np.zeros(contact.nDof)
        forces.append(np.zeros(contact.nDof))
        bounds.append(np.zeros(contact.nDof))
        contact.computeKernelsExplicit(zero, zero, forces[-1], timeStep)
        contact.addBoundOfAbsoluteStiffnessTimes(zero, zero, np.ones(contact.nDof), bounds[-1], timeStep)

    # the penetrations are 0.3 less the distances from the center, 0.1 and sqrt(0.05)
    assert sphere.reactionForce == pytest.approx(penalty * (0.2 + 0.3 - np.sqrt(0.05)))
    np.testing.assert_allclose(forces[0], forces[1], rtol=1e-12)
    np.testing.assert_allclose(bounds[0], bounds[1], rtol=1e-12)
