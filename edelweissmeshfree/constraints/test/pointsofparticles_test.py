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
"""Tests of what the constraints on points of particles share
(:mod:`edelweissmeshfree.constraints.base.pointsofparticles`): the points at a location of a particle, where the nodes
of the particles sit in the block of a constraint, and how the forces on points of a particle reach them."""

import numpy as np
import pytest
import scipy.sparse
from edelweissfe.journal.journal import Journal
from edelweissfe.points.node import Node

from edelweissmeshfree.constraints.base import pointsofparticles
from edelweissmeshfree.constraints.base.pointsofparticles import (
    PointsOfParticles,
    SpringsOnPoints,
    interpolateToPoints,
    locateTheNodesOfParticles,
    pointsAtLocation,
)
from edelweissmeshfree.constraints.test._residualtangent import (
    KernelFunctionStandIn,
    ParticleStandIn,
)
from edelweissmeshfree.generators.boxhexaparticlegridgenerator import (
    generateBoxHexaParticleGrid,
)
from edelweissmeshfree.models.mpmmodel import MPMModel
from edelweissmeshfree.models.test._particleplate import MATERIALS

RECTANGLE = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]])


@pytest.mark.parametrize(
    "location, ids, expected",
    [
        ("center", {}, [[1.0, 0.5]]),
        ("face", {"faceIDs": 2}, [[2.0, 0.5]]),
        ("face", {"faceIDs": [4, 1]}, [[0.0, 0.5], [1.0, 0.0]]),
        ("vertex", {"vertexIDs": 0}, [[0.0, 0.0]]),
        ("vertex", {"vertexIDs": np.array([2, 1])}, [[2.0, 1.0], [2.0, 0.0]]),
    ],
)
def test_the_points_of_a_particle_at_a_location(location, ids, expected):
    particle = ParticleStandIn([], RECTANGLE.mean(axis=0), RECTANGLE)

    np.testing.assert_array_equal(pointsAtLocation(location, **ids)(particle), expected)


@pytest.mark.parametrize(
    "location, ids, message",
    [
        ("faces", {"faceIDs": [1]}, "must be 'center', 'face' or 'vertex'"),
        ("face", {}, "needs faceIDs"),
        ("face", {"vertexIDs": [1]}, "needs faceIDs"),
        ("face", {"faceIDs": []}, "needs faceIDs"),
        ("face", {"faceIDs": 0}, "needs faceIDs"),
        ("vertex", {}, "needs vertexIDs"),
        ("vertex", {"vertexIDs": []}, "needs vertexIDs"),
        ("vertex", {"vertexIDs": [0.5]}, "needs vertexIDs"),
    ],
)
def test_a_location_that_names_no_point_is_refused(location, ids, message):
    particle = ParticleStandIn([], RECTANGLE.mean(axis=0), RECTANGLE)

    with pytest.raises(ValueError, match=message):
        pointsAtLocation(location, **ids)(particle)


@pytest.mark.parametrize(
    "faceID, centerOfTheFace",
    [
        (1, [11.0, 22.0, 30.0]),  # z min
        (2, [11.0, 22.0, 36.0]),  # z max
        (3, [11.0, 20.0, 33.0]),  # y min, a symmetry plane of example 191
        (4, [12.0, 22.0, 33.0]),  # x max
        (5, [11.0, 24.0, 33.0]),  # y max
        (6, [10.0, 22.0, 33.0]),  # x min, a symmetry plane of example 191
    ],
)
def test_the_faces_of_a_hexahedral_particle_are_numbered_as_in_abaqus(faceID, centerOfTheFace):
    """A real particle of a box grid, 2 x 4 x 6 with its first vertex at (10, 20, 30): a face ID names the face on the
    plane it is meant to hold. Skipped where Marmot is not built."""

    from edelweissmeshfree.particles.marmot import marmotparticlewrapper

    if marmotparticlewrapper.__file__.endswith(".py"):
        pytest.skip("Marmot is not built")
    from edelweissmeshfree.meshfree.approximations.marmot.marmotmeshfreeapproximation import (
        MarmotMeshfreeApproximationWrapper,
    )

    approximation = MarmotMeshfreeApproximationWrapper("ReproducingKernel", 3, completenessOrder=1)

    def particleFactory(number, vertexCoordinates, volume):
        return marmotparticlewrapper.MarmotParticleWrapper(
            "DisplacementSQCNIxNSNI/3D/Hexa",
            number,
            vertexCoordinates,
            0.0,
            approximation,
            MATERIALS["DisplacementSQCNIxNSNI/PlaneStrain/Quad"],
        )

    model = generateBoxHexaParticleGrid(
        MPMModel(3), Journal(), particleFactory, x0=10.0, y0=20.0, z0=30.0, l=2.0, h=4.0, t=6.0, nX=1, nY=1, nZ=1
    )
    [particle] = model.particles.values()

    np.testing.assert_allclose(pointsAtLocation("face", faceID)(particle), [centerOfTheFace], rtol=1e-14)


def test_the_nodes_are_located_once_in_the_order_the_particles_name_them():
    nodes = [Node(label, np.zeros(2)) for label in range(4)]
    kernelFunctions = [KernelFunctionStandIn(node) for node in nodes]
    localIndexOfNode = {}

    localNodes = locateTheNodesOfParticles(
        [[kernelFunctions[2], kernelFunctions[0]], [kernelFunctions[0], kernelFunctions[3]]], localIndexOfNode
    )

    assert [located.tolist() for located in localNodes] == [[0, 1], [1, 2]]
    assert list(localIndexOfNode) == [nodes[2], nodes[0], nodes[3]]


def test_a_particle_without_kernel_functions_takes_no_force_and_names_no_node():
    """The nodes of a particle are indices into the block of the constraint, also if there are none: a force on a point
    of a particle without kernel functions is added to no node, instead of failing at an index array of floats."""

    withoutNodes = ParticleStandIn([], RECTANGLE.mean(axis=0), RECTANGLE)
    withANode = ParticleStandIn([Node(1, np.zeros(2))], RECTANGLE.mean(axis=0), RECTANGLE)
    points = PointsOfParticles([withoutNodes, withANode], 2, "center")
    points.updateNodes()

    interpolations = points.interpolationMatrix(
        np.array([0, 1]), points.coordinates(), lambda particle, x: np.ones(len(particle.kernelFunctions))
    )
    np.testing.assert_array_equal(interpolations.toarray(), [[0.0], [1.0]])

    for forces, expected in (([5.0, 0.0], [0.0, 0.0]), ([0.0, 5.0], [-3.0, -4.0])):
        P = np.zeros(2)
        SpringsOnPoints(interpolations, np.full((2, 2), (0.6, 0.8)), np.array(forces), np.ones(2)).addForcesTo(P)
        np.testing.assert_allclose(P, expected)


def test_the_nodes_follow_the_particles_as_points_made_anew_would():
    """An update looks only at the particles whose kernel functions changed. Whatever they reach -- nodes no particle
    reached before, nodes the block had left, none at all --, the block and the interpolation vectors are those of
    points made anew, and the update says whether the nodes changed."""

    rng = np.random.default_rng(1)
    kernelFunctions = [KernelFunctionStandIn(Node(label, np.zeros(2))) for label in rng.permutation(12)]
    particles = [ParticleStandIn([], RECTANGLE.mean(axis=0), RECTANGLE) for _ in range(4)]
    points = PointsOfParticles(particles, 2, "vertex", vertexIDs=[0, 2])
    pointIndices = np.array([0, 1, 3, 6, 7])
    nodesChanged = []

    def interpolationsOf(points):
        # a vector that tells the nodes and the points apart
        return points.interpolationMatrix(
            pointIndices,
            points.coordinates(),
            lambda particle, x: np.array([1.0 + kf.node.label + 100.0 * x[0] for kf in particle.kernelFunctions]),
        ).toarray()

    for update in range(60):
        for particle in particles:
            if rng.random() < 0.3:
                reached = rng.choice(len(kernelFunctions), size=rng.integers(0, 5), replace=False)
                particle.kernelFunctions = [kernelFunctions[i] for i in reached]
        nodesBefore = points.nodes
        nodesChanged.append(points.updateNodes())

        madeAnew = PointsOfParticles(particles, 2, "vertex", vertexIDs=[0, 2])
        madeAnew.updateNodes()
        assert points.nodes == madeAnew.nodes
        assert [node.label for node in points.nodes] == sorted(
            {kf.node.label for particle in particles for kf in particle.kernelFunctions}
        )
        assert nodesChanged[-1] == (points.nodes != nodesBefore)
        np.testing.assert_array_equal(interpolationsOf(points), interpolationsOf(madeAnew))

    assert any(nodesChanged) and not all(nodesChanged)


@pytest.mark.parametrize("nPoints", [0, 1, 7, 50])
def test_values_interpolated_slice_by_slice_are_those_of_the_whole_product(nPoints, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.setattr(pointsofparticles, "POINTS_PER_SLICE", 7)
    rng = np.random.default_rng(nPoints)
    matrix = scipy.sparse.random(nPoints, 20, density=0.3, format="csr", random_state=rng)
    values = rng.normal(size=(20, 3))

    np.testing.assert_array_equal(interpolateToPoints(matrix, values), matrix @ values)
