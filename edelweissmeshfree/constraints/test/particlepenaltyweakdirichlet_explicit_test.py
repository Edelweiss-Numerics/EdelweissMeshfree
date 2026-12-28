"""Tests of the penalty weak Dirichlet condition of particles in an explicit analysis, where it is a support: it holds
displacement components at zero, measured where the constrained points are now, on both sides."""

import numpy as np
import pytest
from edelweissfe.points.node import Node

from edelweissmeshfree.constraints.particlepenaltyweakdirichtlet import (
    ParticlePenaltyWeakDirichlet,
)
from edelweissmeshfree.constraints.test._residualtangent import ParticleStandIn
from edelweissmeshfree.models.mpmmodel import MPMModel

PENALTY = 1e3
SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])


def _particle() -> ParticleStandIn:
    nodes = [Node(label, x) for label, x in enumerate(SQUARE + np.array([0.1, -0.2]))]
    return ParticleStandIn(nodes, SQUARE.mean(axis=0), SQUARE.copy())


def _support(particle, constrain="center", faceIDs=None) -> ParticlePenaltyWeakDirichlet:
    support = ParticlePenaltyWeakDirichlet(
        "support", MPMModel(2), [particle], "displacement", {0: 0.0}, PENALTY, constrain=constrain, faceIDs=faceIDs
    )
    support.updateConnectivity(None)
    return support


def _evaluate(support) -> np.ndarray:
    """The residual contribution of the support where the particles are now: as the solver does after every motion, the
    connectivity is updated first."""

    support.updateConnectivity(None)
    P = np.zeros(support.nDof)
    support.computeKernelsExplicit(np.zeros(support.nDof), np.zeros(support.nDof), P, None)
    return P.reshape(-1, 2)


@pytest.mark.parametrize("displacement", [0.1, -0.05], ids=["moved away", "pushed in"])
def test_the_support_pulls_a_displaced_point_back_on_both_sides(displacement):
    particle = _particle()
    support = _support(particle)

    particle.center = particle.center + np.array([displacement, 0.3])
    P = _evaluate(support)

    # the residual contribution is the negative of the force, which pulls the point back: its components sum to k u
    # in the constrained direction, and nothing in the free one
    assert P[:, 0].sum() == pytest.approx(PENALTY * displacement)
    np.testing.assert_array_equal(P[:, 1], 0.0)
    np.testing.assert_allclose(P[:, 0], PENALTY * displacement * particle.getInterpolationVector(particle.center))


def test_the_support_at_vertices_holds_each_vertex_where_it_was():
    particle = _particle()
    support = _support(particle, constrain=[0, 3])

    particle.vertices = SQUARE + np.array([[0.02, 0.0], [0.5, 0.0], [0.5, 0.0], [-0.01, 0.0]])
    P = _evaluate(support)

    assert P[:, 0].sum() == pytest.approx(PENALTY * (0.02 - 0.01))


def test_the_support_at_a_face_holds_its_center():
    """Face 4 of the square is its side x = 0, from vertex 3 to vertex 0: one point, its center, is held."""

    particle = _particle()
    support = _support(particle, constrain="faces", faceIDs=[4])

    particle.vertices = SQUARE + np.array([[0.03, 0.0], [0.5, 0.0], [0.5, 0.0], [0.01, 0.0]])
    P = _evaluate(support)

    assert P[:, 0].sum() == pytest.approx(PENALTY * 0.02)
    np.testing.assert_allclose(P[:, 0], PENALTY * 0.02 * particle.getInterpolationVector([0.02, 0.5]))


def test_a_face_tilted_about_its_center_is_held_at_its_vertices_but_free_at_its_center():
    """A symmetry plane holds the normal motion of the face, not the particle's gradient along it: tilting the side x =
    0 about its center, as a particle that shears along the plane does, the hold at the face's center leaves it free;
    the hold at the face's vertices pulls the vertices back, by forces with no resultant but a moment."""

    tilt = np.array([[-0.04, 0.0], [0.0, 0.0], [0.0, 0.0], [0.04, 0.0]])
    atFace, atVertices = _particle(), _particle()
    faceSupport = _support(atFace, constrain="faces", faceIDs=[4])
    vertexSupport = _support(atVertices, constrain=[0, 3])
    atFace.vertices = SQUARE + tilt
    atVertices.vertices = SQUARE + tilt

    np.testing.assert_array_equal(_evaluate(faceSupport), 0.0)
    P = _evaluate(vertexSupport)
    assert P[:, 0].sum() == pytest.approx(0.0, abs=1e-12)
    assert np.abs(P[:, 0]).max() > 0.1 * PENALTY * 0.04


@pytest.mark.parametrize(
    "constrain, faceIDs, message",
    [
        ("faces", None, "needs faceIDs"),
        ("faces", [], "needs faceIDs"),
        ("faces", [0], "needs faceIDs"),
        ("center", [1], "only with constrain 'faces'"),
        ([0, 3], [1], "only with constrain 'faces'"),
    ],
    ids=["no faces", "empty faces", "face 0", "faces with center", "faces with vertices"],
)
def test_faces_are_named_with_constrain_faces_only(constrain, faceIDs, message):
    with pytest.raises(ValueError, match=message):
        _support(_particle(), constrain=constrain, faceIDs=faceIDs)


def test_a_support_acts_in_an_explicit_analysis_and_a_prescribed_change_does_not():
    model = MPMModel(2)

    assert ParticlePenaltyWeakDirichlet(
        "c", model, [_particle()], "displacement", {0: 0.0}, PENALTY
    ).actsInExplicitAnalysis
    assert not ParticlePenaltyWeakDirichlet(
        "c", model, [_particle()], "displacement", {0: 0.0, 1: 0.1}, PENALTY
    ).actsInExplicitAnalysis
    assert not ParticlePenaltyWeakDirichlet(
        "c", model, [_particle()], "rotation", {0: 0.0}, PENALTY
    ).actsInExplicitAnalysis


def test_an_empty_list_of_vertices_is_refused():
    """An empty list of vertices names no point to hold. It is refused, and not taken for the center of the particle."""

    with pytest.raises(ValueError, match="list of vertex indices that is not empty"):
        _support(_particle(), constrain=[])


def test_the_constrained_particles_may_be_given_as_any_iterable():
    """The constraint goes over its particles more than once (their initial positions, their nodes, their forces): it
    keeps them as a list, so that particles given as a generator are held like those of a list."""

    particle = _particle()
    support = ParticlePenaltyWeakDirichlet(
        "support", MPMModel(2), (p for p in [particle]), "displacement", {0: 0.0}, PENALTY
    )
    support.updateConnectivity(None)

    particle.center = particle.center + np.array([0.1, 0.0])
    assert _evaluate(support)[:, 0].sum() == pytest.approx(PENALTY * 0.1)
