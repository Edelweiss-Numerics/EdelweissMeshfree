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
"""The constraints of EdelweissMeshfree follow EdelweissFE's rule: each adds a residual contribution ``P`` and its
tangent ``K = dP/dU``.

- Every constraint that adds a tangent is checked by central differences of its own residual contribution, at a state
  where every switch (contact or not, a multiplier in tension or not) stays on one side under the perturbation. This
  catches a wrong ``K``, and a ``P`` whose sign alone is wrong; a ``P`` and a ``K`` negated together pass it.
- Every constraint reads the nodal values as increments, from ``dU``, and its multipliers, if any, as totals, from
  ``U_np``. The states of the checks come from an increment that starts from a converged state that is not zero, so
  that reading the wrong one shows.
- A constraint for explicit analyses only has no tangent; its residual contribution is compared with that of its
  implicit counterpart in the same state, which the check above covers, and its bound of the stiffness for the
  critical time step with the tangent of the counterpart. It refuses a location without points, and gives a point
  whose gap has no gradient no spring. Its bound over the next increment (``NED``'s ``follow-critical-time-step``)
  holds the spring of a point that could close within it.
- The check above holds at whatever point of a particle a constraint acts. A constraint that acts at a point the user
  names -- the center of the particle, or one of its vertices -- is also checked to measure its condition there.
- Every constraint is restartable: it declares the state it carries, here none.

The particles, cells and material points are stand-ins with fixed shape functions, so that no Marmot is needed.
"""

import numpy as np
import pytest
from edelweissfe.points.node import Node
from edelweissfe.solvers.base.criticaltimestep import NextIncrement
from edelweissfe.surfaces.entitybasedsurface import EntityBasedSurface
from edelweissfe.timesteppers.timestep import TimeStep
from edelweissfe.utils.residualtangentcheck import (
    finiteDifferenceTangent,
    residualContributionAndTangent,
)
from edelweissfe.variables.scalarvariable import ScalarVariable

from edelweissmeshfree.constraints.base.penaltyspringsexplicit import (
    PenaltySpringsOnPointsOfParticlesExplicit,
)
from edelweissmeshfree.constraints.explicit.particlepenaltycartesianboundaryexplicit import (
    ParticleExplicitPenaltyCartesianBoundaryConstraintFactory,
    ParticlePenaltyCartesianBoundaryConstraintExplicit,
)
from edelweissmeshfree.constraints.explicit.particlepenaltyrigidbodycontactexplicit import (
    ParticlePenaltyContactImplicitSurfaceConstraintExplicit,
)
from edelweissmeshfree.constraints.particlelagrangiancartesianboundary import (
    ParticleLagrangianContactCartesianBoundaryConstraint,
    ParticleLagrangianContactCartesianBoundaryConstraintFactory,
)
from edelweissmeshfree.constraints.particlelagrangianequalvalue import (
    ParticleLagrangianEqualValueConstraint,
)
from edelweissmeshfree.constraints.particlelagrangianweakdirichlet import (
    ParticleLagrangianWeakDirichlet,
)
from edelweissmeshfree.constraints.particlemortarweakdirichlet import (
    ParticleMortarWeakDirichlet,
)
from edelweissmeshfree.constraints.particlepenaltycartesianboundary import (
    ParticlePenaltyContactCartesianBoundaryConstraint,
    ParticlePenaltyContactCartesianBoundaryConstraintFactory,
)
from edelweissmeshfree.constraints.particlepenaltyequalvalue import (
    ParticlePenaltyEqualValue,
)
from edelweissmeshfree.constraints.particlepenaltyrigidbodycontact import (
    ParticlePenaltyContactImplicitSurfaceConstraint,
)
from edelweissmeshfree.constraints.particlepenaltyweakdirichtlet import (
    ParticlePenaltyWeakDirichlet,
)
from edelweissmeshfree.constraints.penaltyconstrainmp2node import (
    PenaltyConstrainMP2Node,
)
from edelweissmeshfree.constraints.penaltyequalvalue import PenaltyEqualValue
from edelweissmeshfree.constraints.penaltyweakdirichlet import PenaltyWeakDirichlet
from edelweissmeshfree.constraints.test._residualtangent import (
    CellStandIn,
    MaterialPointStandIn,
    ParticleStandIn,
    assertIncrementsAtNodesAndTotalMultipliersAreRead,
    stateInAnIncrement,
)
from edelweissmeshfree.models.mpmmodel import MPMModel

FIELD = "displacement"
PENALTY = 1e3
TIMESTEP = TimeStep(3, 0.1, 0.6, 0.1, 0.6, 0.6)


def _nodes(*coordinates) -> list[Node]:
    return [Node(label, np.array(x, dtype=float)) for label, x in enumerate(coordinates, start=1)]


def _square(center, halfWidth: float) -> np.ndarray:
    cx, cy = center
    return np.array(
        [
            [cx - halfWidth, cy - halfWidth],
            [cx + halfWidth, cy - halfWidth],
            [cx + halfWidth, cy + halfWidth],
            [cx - halfWidth, cy + halfWidth],
        ]
    )


def _particle(nodes, center) -> ParticleStandIn:
    return ParticleStandIn(nodes, center, _square(center, 0.1))


def _withMultipliers(constraint):
    constraint.assignAdditionalScalarVariables(
        [ScalarVariable("lambda_{:}".format(i)) for i in range(constraint.getNumberOfAdditionalNeededScalarVariables())]
    )
    return constraint


def _connected(constraint, model):
    """The constraint, connected at the model's time."""

    constraint.updateConnectivity(model)
    return constraint


@pytest.fixture
def model():
    return MPMModel(2)


#: A grid of nine nodes, and particles whose kernel functions reach overlapping subsets of them.
GRID = _nodes(*[(x, y) for y in (0.0, 0.5, 1.0) for x in (0.0, 0.5, 1.0)])
PARTICLES = [
    _particle([GRID[0], GRID[1], GRID[3], GRID[4]], (0.2, 0.3)),
    _particle([GRID[1], GRID[2], GRID[4], GRID[5]], (0.7, 0.2)),
    _particle([GRID[3], GRID[4], GRID[6], GRID[7]], (0.35, 0.8)),
    _particle([GRID[4], GRID[5], GRID[7], GRID[8]], (0.8, 0.65)),
]
CELLS = [CellStandIn([GRID[0], GRID[1], GRID[4], GRID[3]]), CellStandIn([GRID[1], GRID[2], GRID[5], GRID[4]])]
MATERIAL_POINTS = [
    MaterialPointStandIn((0.2, 0.25), [CELLS[0]]),
    MaterialPointStandIn((0.5, 0.3), [CELLS[0], CELLS[1]]),
    MaterialPointStandIn((0.85, 0.1), [CELLS[1]]),
]


def _circle(center, radius):
    """The signed distance to a circle, negative inside, and its gradient."""

    center = np.asarray(center, dtype=float)

    def distance(x):
        return np.linalg.norm(x - center) - radius

    def gradient(x):
        return (x - center) / np.linalg.norm(x - center)

    return distance, gradient


#: name -> (a function building the connected constraint from the model, a function giving the state: the increments
#: at the nodes, followed by the totals of the multipliers)
CONSTRAINTS = {
    "PenaltyWeakDirichlet": (
        lambda model: PenaltyWeakDirichlet("c", model, MATERIAL_POINTS, FIELD, {0: 0.1, 1: -0.05}, PENALTY),
        None,
    ),
    "PenaltyEqualValue": (
        lambda model: PenaltyEqualValue("c", model, MATERIAL_POINTS, FIELD, 1, PENALTY),
        None,
    ),
    "PenaltyConstrainMP2Node": (
        lambda model: PenaltyConstrainMP2Node("c", model, MATERIAL_POINTS[1], GRID[8], FIELD, [0, 1], PENALTY),
        None,
    ),
    "ParticlePenaltyWeakDirichlet": (
        lambda model: ParticlePenaltyWeakDirichlet("c", model, PARTICLES[:3], FIELD, {0: 0.1, 1: -0.05}, PENALTY),
        None,
    ),
    "ParticlePenaltyWeakDirichlet at vertices": (
        lambda model: ParticlePenaltyWeakDirichlet(
            "c", model, PARTICLES[1:], FIELD, {1: 0.02}, PENALTY, constrain=[0, 2]
        ),
        None,
    ),
    "ParticlePenaltyWeakDirichlet on faces": (
        lambda model: ParticlePenaltyWeakDirichlet(
            "c",
            model,
            PARTICLES[1:],
            FIELD,
            {0: 0.03},
            PENALTY,
            constrain="faces",
            faceIDs=[2, 4],
            interpolationLinearizedAboutCenter=True,
        ),
        None,
    ),
    "ParticlePenaltyEqualValue": (
        lambda model: ParticlePenaltyEqualValue("c", model, PARTICLES, FIELD, [0, 1], PENALTY),
        None,
    ),
    "ParticleLagrangianWeakDirichlet": (
        lambda model: ParticleLagrangianWeakDirichlet("c", PARTICLES[3], FIELD, {0: 0.1, 1: -0.05}, model),
        None,
    ),
    "ParticleLagrangianWeakDirichlet on a face": (
        lambda model: ParticleLagrangianWeakDirichlet("c", PARTICLES[0], FIELD, {1: 0.03}, model, "face", faceID=2),
        None,
    ),
    "ParticleLagrangianWeakDirichlet at a vertex": (
        lambda model: ParticleLagrangianWeakDirichlet("c", PARTICLES[1], FIELD, {1: 0.02}, model, "vertex", vertexID=2),
        None,
    ),
    "ParticleLagrangianEqualValueConstraint": (
        lambda model: ParticleLagrangianEqualValueConstraint("c", PARTICLES[0], [0, 1], PARTICLES[3], FIELD, model),
        None,
    ),
    "ParticleMortarWeakDirichlet": (
        lambda model: ParticleMortarWeakDirichlet("c", PARTICLES[:3], FIELD, {0: 0.1, 1: 0.02}, model, 1),
        None,
    ),
    # the boundary at x = 0.1 left of the particle at x = 0.2; penetrating by 0.05, with a multiplier in compression
    "ParticleLagrangianContactCartesianBoundaryConstraint in contact": (
        lambda model: ParticleLagrangianContactCartesianBoundaryConstraint("c", PARTICLES[0], 0, 0.1, model),
        lambda constraint: _gapState(constraint, 0, -0.15, 2.0),
    ),
    # the same, separating: the multiplier is held at zero
    "ParticleLagrangianContactCartesianBoundaryConstraint separated": (
        lambda model: ParticleLagrangianContactCartesianBoundaryConstraint("c", PARTICLES[0], 0, 0.1, model),
        lambda constraint: _gapState(constraint, 0, 0.05, 2.0),
    ),
    # the boundary at x = 0.05 left of the particle's first vertex at x = 0.1; penetrating by 0.03
    "ParticleLagrangianContactCartesianBoundaryConstraint at a vertex in contact": (
        lambda model: ParticleLagrangianContactCartesianBoundaryConstraint(
            "c", PARTICLES[0], 0, 0.05, model, location="vertex", vertexID=0
        ),
        lambda constraint: _gapState(constraint, 0, -0.08, 2.0),
    ),
    # the boundary at y = 0.75 above the particle at y = 0.65, penetrating by 0.05
    "ParticlePenaltyContactCartesianBoundaryConstraint": (
        lambda model: ParticlePenaltyContactCartesianBoundaryConstraint(
            "c", PARTICLES[3], 1, 0.75, model, penaltyParameter=PENALTY
        ),
        lambda constraint: _gapState(constraint, 1, 0.15, 0.0),
    ),
    # a circle of radius 0.12 around the particle's first vertex, which lies inside it
    "ParticlePenaltyContactImplicitSurfaceConstraint": (
        lambda model: ParticlePenaltyContactImplicitSurfaceConstraint(
            "c",
            PARTICLES[2],
            *_circle(PARTICLES[2].vertices[0] + (0.05, 0.02), 0.12),
            model,
            location="vertex",
            vertexIDs=[0],
            penaltyParameter=PENALTY,
        ),
        None,
    ),
    # a circle of radius 0.08 around a point next to the particle's center: the center lies inside it by 0.026, at the
    # start of the increment
    "ParticlePenaltyContactImplicitSurfaceConstraint at the center": (
        lambda model: ParticlePenaltyContactImplicitSurfaceConstraint(
            "c",
            PARTICLES[2],
            *_circle(PARTICLES[2].center + (0.05, 0.02), 0.08),
            model,
            location="center",
            penaltyParameter=PENALTY,
        ),
        lambda constraint: np.zeros(constraint.nDof),
    ),
}


def _gapState(constraint, component: int, displacement: float, multiplier: float) -> np.ndarray:
    """A state in which every node moves by the increment ``displacement`` in the constrained ``component``, with the
    multiplier (if any) at the total ``multiplier``."""

    nNodes = len(constraint.nodes)
    state = np.zeros(constraint.nDof)
    state[component : 2 * nNodes : 2] = displacement
    if constraint.nDof > 2 * nNodes:
        state[2 * nNodes :] = multiplier
    return state


def _build(name, model):
    """The connected constraint, and ``U_np`` and ``dU`` of its state."""

    build, state = CONSTRAINTS[name]
    constraint = _connected(_withMultipliers(build(model)), model)
    seed = len(name)
    incrementsAndMultipliers = (
        state(constraint) if state else 0.02 * np.random.default_rng(seed).standard_normal(constraint.nDof)
    )
    return constraint, *stateInAnIncrement(constraint, incrementsAndMultipliers, seed + 1)


@pytest.mark.parametrize("name", CONSTRAINTS)
def test_the_tangent_is_the_derivative_of_the_residual_contribution(name, model):
    constraint, U_np, dU = _build(name, model)

    P, K = residualContributionAndTangent(constraint, U_np, dU, TIMESTEP)
    dP_dU = finiteDifferenceTangent(constraint, U_np, dU, TIMESTEP)

    assert np.abs(K).max() > 0.0, "the check is vacuous without a tangent"
    np.testing.assert_allclose(K, dP_dU, rtol=1e-6, atol=1e-6 * np.abs(K).max())


@pytest.mark.parametrize("name", CONSTRAINTS)
def test_a_constraint_reads_increments_at_the_nodes_and_total_multipliers(name, model):
    constraint, U_np, dU = _build(name, model)

    assertIncrementsAtNodesAndTotalMultipliersAreRead(constraint, U_np, dU, TIMESTEP)


@pytest.mark.parametrize("name", CONSTRAINTS)
def test_a_constraint_carries_no_state_between_increments(name, model):
    constraint, *_ = _build(name, model)

    assert constraint.getRestartData() == {}
    constraint.setRestartData({})


def test_lagrangian_weak_dirichlet_at_a_vertex_is_met_by_a_translation_by_the_prescribed_increment(model):
    """Moving every node by the share of the prescribed increment that falls into the increment moves every point of
    the particle by it, as the shape functions are a partition of unity: the constraint is met at the vertex. The
    tangent is symmetric, as the constraint stems from the potential ``sum(lambda g)``. The reaction force holds the
    multipliers -- the totals -- per component, and balances the force the constraint exerts on the nodes."""

    prescribedStepDelta = {0: 0.1, 1: -0.05}
    constraint = _connected(
        _withMultipliers(
            ParticleLagrangianWeakDirichlet("c", PARTICLES[1], FIELD, prescribedStepDelta, model, "vertex", vertexID=2)
        ),
        model,
    )

    nU = 2 * len(constraint.nodes)
    multipliers = np.array([1.0, 2.0])
    state = np.zeros(constraint.nDof)
    for i, prescribedComponent in prescribedStepDelta.items():
        state[i:nU:2] = prescribedComponent * TIMESTEP.stepProgressIncrement
    state[nU:] = multipliers
    U_np, dU = stateInAnIncrement(constraint, state, 1)

    P, K = residualContributionAndTangent(constraint, U_np, dU, TIMESTEP)

    np.testing.assert_allclose(P[nU:], 0.0, atol=1e-15)
    np.testing.assert_array_equal(K, K.T)
    # the multipliers are ordered as the components in prescribedStepDelta
    np.testing.assert_array_equal(constraint.reactionForce, multipliers)
    np.testing.assert_allclose(P[:nU].reshape(-1, 2).sum(axis=0), constraint.reactionForce, rtol=1e-13)


def test_lagrangian_weak_dirichlet_at_a_vertex_measures_the_field_at_the_vertex(model):
    """With the nodes moved unevenly, the field differs from point to point of the particle: the constraint adds to the
    row of its multiplier the field interpolated at the vertex, less the prescribed increment, not the field at the
    center."""

    particle = PARTICLES[1]
    constraint = _connected(
        _withMultipliers(ParticleLagrangianWeakDirichlet("c", particle, FIELD, {0: 0.1}, model, "vertex", vertexID=2)),
        model,
    )

    nodes = list(constraint.nodes)
    state = np.zeros(constraint.nDof)
    state[0 : 2 * len(nodes) : 2] = [0.1 * node.coordinates[0] ** 2 + 0.05 * node.coordinates[1] for node in nodes]
    U_np, dU = stateInAnIncrement(constraint, state, 1)

    P, _ = residualContributionAndTangent(constraint, U_np, dU, TIMESTEP)

    nodalValues = {node: dU[2 * k] for k, node in enumerate(nodes)}
    atVertex = particle.getInterpolationVector(particle.vertices[2]) @ [
        nodalValues[kf.node] for kf in particle.kernelFunctions
    ]
    atCenter = particle.getInterpolationVector(particle.center) @ [
        nodalValues[kf.node] for kf in particle.kernelFunctions
    ]
    assert atVertex != pytest.approx(atCenter, rel=1e-3), "the check is vacuous if the field is even"
    assert P[-1] == pytest.approx(atVertex - 0.1 * TIMESTEP.stepProgressIncrement, rel=1e-12)


def test_penalty_weak_dirichlet_on_a_face_measures_the_field_at_the_center_of_the_face(model):
    """With the nodes moved unevenly, in an implicit increment: the force of the spring on a face is the penalty times
    the field at the center of the face, with the particle's interpolation linearized about its center, less the
    prescribed increment; not the field at the center of the particle."""

    particle = PARTICLES[1]
    constraint = _connected(
        ParticlePenaltyWeakDirichlet(
            "c",
            model,
            [particle],
            FIELD,
            {0: 0.1},
            PENALTY,
            constrain="faces",
            faceIDs=[2],
            interpolationLinearizedAboutCenter=True,
        ),
        model,
    )

    nodes = list(constraint.nodes)
    state = np.zeros(constraint.nDof)
    state[0::2] = [0.1 * node.coordinates[0] ** 2 + 0.05 * node.coordinates[1] for node in nodes]
    U_np, dU = stateInAnIncrement(constraint, state, 1)

    P, _ = residualContributionAndTangent(constraint, U_np, dU, TIMESTEP)

    nodalValues = [state[2 * nodes.index(kf.node)] for kf in particle.kernelFunctions]
    centerOfTheFace = 0.5 * (particle.vertices[1] + particle.vertices[2])
    atTheFace = particle.getInterpolationVectorLinearizedAboutCenter(centerOfTheFace) @ nodalValues
    atTheCenter = particle.getInterpolationVector(particle.center) @ nodalValues
    assert atTheFace != pytest.approx(atTheCenter, rel=1e-3), "the check is vacuous if the field is even"
    assert P[0::2].sum() == pytest.approx(PENALTY * (atTheFace - 0.1 * TIMESTEP.stepProgressIncrement), rel=1e-12)


def test_lagrangian_cartesian_boundary_at_a_vertex_measures_the_gap_at_the_vertex(model):
    """The boundary at x = 0.05 lies 0.05 left of the particle's first vertex, and 0.15 left of its center. Moved by
    0.08 to the left, the vertex has penetrated the boundary by 0.03, which the constraint adds to the row of its
    multiplier; the center would not have reached it."""

    constraint = _connected(
        _withMultipliers(
            ParticleLagrangianContactCartesianBoundaryConstraint(
                "c", PARTICLES[0], 0, 0.05, model, location="vertex", vertexID=0
            )
        ),
        model,
    )
    U_np, dU = stateInAnIncrement(constraint, _gapState(constraint, 0, -0.08, 2.0), 1)

    P, _ = residualContributionAndTangent(constraint, U_np, dU, TIMESTEP)

    assert P[-1] == pytest.approx(0.03, rel=1e-12)


def test_penalty_surface_contact_at_the_center_measures_the_penetration_at_the_center(model):
    """A circle of radius 0.08 around a point next to the particle's center contains the center, but none of the
    vertices. At the start of an increment the center lies inside it by the radius less its distance from the center
    of the circle, and the constraint's residual contribution sums to the penalty force, penalty x depth, against the
    outward normal at the center."""

    particle = PARTICLES[2]
    circleCenter, radius = particle.center + (0.05, 0.02), 0.08
    constraint = _connected(
        ParticlePenaltyContactImplicitSurfaceConstraint(
            "c", particle, *_circle(circleCenter, radius), model, location="center", penaltyParameter=PENALTY
        ),
        model,
    )

    zero = np.zeros(constraint.nDof)
    P, _ = residualContributionAndTangent(constraint, zero, zero, TIMESTEP)

    distance = np.linalg.norm(particle.center - circleCenter)
    outwardNormal = (particle.center - circleCenter) / distance
    np.testing.assert_allclose(P.reshape(-1, 2).sum(axis=0), -PENALTY * (radius - distance) * outwardNormal, rtol=1e-12)


def _movedParticle(center) -> ParticleStandIn:
    """A particle that started at (0.8, 0.65), on one side of the boundaries below, and has since moved to
    ``center``."""

    particle = _particle([GRID[4], GRID[5], GRID[7], GRID[8]], (0.8, 0.65))
    particle.center[:] = center
    particle.vertices[:] = _square(center, 0.1)
    return particle


def assertTheBoundIsTheOneOfTheTangentOfTheTwin(explicit, implicit):
    """The bound of the stiffness the critical time step of ``NED`` takes from an explicit constraint equals the row
    sums of the absolute value of the tangent of its implicit twin, weighted by random columns: with one penetrating
    point, its one spring :math:`k\\, w \\otimes w` is the tangent. A bound that took another set of points, another
    normal or another stiffness than the force would differ."""

    zero = np.zeros(implicit.nDof)
    _, KImplicit = residualContributionAndTangent(implicit, zero, zero, TIMESTEP)
    weights = np.random.default_rng(3).uniform(0.5, 2.0, explicit.nDof)
    bound = np.zeros(explicit.nDof)
    explicit.addBoundOfAbsoluteStiffnessTimes(zero, zero, weights, bound, TIMESTEP)
    assert bound.max() > 0.0
    np.testing.assert_allclose(bound, np.abs(KImplicit) @ weights, rtol=1e-13)


def _particleArgumentOf(constraintType, particle):
    """What a contact is made with for one particle: an explicit contact holds many particles, an implicit one one."""

    isExplicit = issubclass(constraintType, PenaltySpringsOnPointsOfParticlesExplicit)
    return [particle] if isExplicit else particle


def test_explicit_cartesian_boundary_acts_like_the_implicit_one(model):
    """At the start of an increment (no displacement yet), the explicit penalty boundary adds the residual
    contribution its implicit counterpart adds, so it follows the same sign rule."""

    explicitParticle = _movedParticle((0.8, 0.65))
    explicit = ParticlePenaltyCartesianBoundaryConstraintExplicit(
        "explicit", [explicitParticle], 1, 0.75, model, penaltyParameter=PENALTY
    )
    implicitParticle = _movedParticle((0.8, 0.65))
    implicit = ParticlePenaltyContactCartesianBoundaryConstraint(
        "implicit", implicitParticle, 1, 0.75, model, penaltyParameter=PENALTY
    )
    for particle, constraint in ((explicitParticle, explicit), (implicitParticle, implicit)):
        particle.center[:] = (0.8, 0.8)
        _connected(constraint, model)

    zero = np.zeros(implicit.nDof)
    PImplicit, _ = residualContributionAndTangent(implicit, zero, zero, TIMESTEP)
    PExplicit = np.zeros(explicit.nDof)
    explicit.computeKernelsExplicit(zero, zero, PExplicit, TIMESTEP)

    assert np.abs(PImplicit).max() > 0.0, "the particle must penetrate the boundary"
    np.testing.assert_allclose(PExplicit, PImplicit, rtol=1e-14)
    assertTheBoundIsTheOneOfTheTangentOfTheTwin(explicit, implicit)


def test_explicit_surface_contact_acts_like_the_implicit_one(model):
    """The same for the penalty contact with a surface given by its signed distance."""

    distance, gradient = _circle((0.95, 0.8), 0.2)
    constraints = []
    for constraintType in (
        ParticlePenaltyContactImplicitSurfaceConstraintExplicit,
        ParticlePenaltyContactImplicitSurfaceConstraint,
    ):
        particle = _movedParticle((0.8, 0.65))
        constraints.append(
            _connected(
                constraintType(
                    "c",
                    _particleArgumentOf(constraintType, particle),
                    distance,
                    gradient,
                    model,
                    location="vertex",
                    vertexIDs=[2],
                    penaltyParameter=PENALTY,
                    doProximityCheck=False,
                ),
                model,
            )
        )
    explicit, implicit = constraints

    zero = np.zeros(implicit.nDof)
    PImplicit, _ = residualContributionAndTangent(implicit, zero, zero, TIMESTEP)
    PExplicit = np.zeros(explicit.nDof)
    explicit.computeKernelsExplicit(zero, zero, PExplicit, TIMESTEP)

    assert np.abs(PImplicit).max() > 0.0, "the particle must penetrate the surface"
    np.testing.assert_allclose(PExplicit, PImplicit, rtol=1e-14)
    assertTheBoundIsTheOneOfTheTangentOfTheTwin(explicit, implicit)


@pytest.mark.parametrize(
    "constraintType",
    [ParticlePenaltyCartesianBoundaryConstraintExplicit, ParticlePenaltyContactImplicitSurfaceConstraintExplicit],
)
def test_an_explicit_constraint_refuses_an_implicit_analysis(constraintType, model):
    if constraintType is ParticlePenaltyCartesianBoundaryConstraintExplicit:
        constraint = constraintType("c", [_movedParticle((0.8, 0.65))], 1, 0.75, model)
    else:
        constraint = constraintType("c", [_movedParticle((0.8, 0.65))], *_circle((0.95, 0.8), 0.2), model)
    _connected(constraint, model)

    zero = np.zeros(constraint.nDof)
    with pytest.raises(TypeError, match="explicit"):
        constraint.computeKernels(zero, zero, zero, np.zeros((constraint.nDof, constraint.nDof)), TIMESTEP)


@pytest.mark.parametrize(
    "location, ids",
    [("faces", {}), ("face", {"faceIDs": []}), ("vertex", {"vertexIDs": []})],
    ids=["unknown location", "no face", "no vertex"],
)
def test_an_explicit_contact_refuses_a_location_without_points(location, ids, model):
    """A location at which the particle has no point -- an unknown one, or an empty list of ids -- is refused when the
    contact is made, not left to a contact that acts nowhere."""

    with pytest.raises(ValueError, match="location"):
        ParticlePenaltyContactImplicitSurfaceConstraintExplicit(
            "c", [_movedParticle((0.8, 0.65))], *_circle((0.95, 0.8), 0.2), model, location=location, **ids
        )


@pytest.mark.parametrize("linearized", [False, True], ids=["N", "G"])
@pytest.mark.parametrize("obstacle", ["boundary", "surface"])
def test_an_explicit_contact_of_many_particles_acts_like_one_contact_per_particle(obstacle, linearized, model):
    """One constraint for five particles gives the force, the reaction and the bounds of the stiffness, at the state and
    over the next increment, that five constraints of one particle each give together, node by node: every particle has
    nodes of its own choice, named in an order that is not the one of their labels. The obstacle fills y > 0.5, a
    boundary, or a surface given by its signed distance. Moved, two particles have penetrated it with some of their
    vertices, one closes only within the next increment, one stays apart, and one is out of reach. This one is as far
    from the obstacle as the one that stays apart; only its smaller size takes it out of reach. The boundary also holds
    the particles on its other side: there, the second one starts above it."""

    if obstacle == "boundary":
        contactType, geometry, startOfTheSecond = (
            ParticlePenaltyCartesianBoundaryConstraintExplicit, (1, 0.5), ((0.6, 0.58), (0.01, -0.06)),
        )  # fmt: skip
    else:
        contactType = ParticlePenaltyContactImplicitSurfaceConstraintExplicit
        geometry, startOfTheSecond = (lambda x: 0.5 - x[1], lambda x: np.array([0.0, -1.0])), (
            (0.6, 0.42),
            (0.01, 0.06),
        )
    startsAndMotions = [
        ((0.3, 0.42), (0.0, 0.05)),
        startOfTheSecond,
        ((0.7, 0.42), (0.0, 0.02)),
        ((0.2, 0.34), (0.01, 0.0)),
        ((0.8, 0.34), (0.0, 0.0)),
    ]
    volumes = [0.01, 0.02, 0.01, 0.01, 0.0001]
    nodesOfParticles = [
        [GRID[i] for i in numbers] for numbers in ([4, 0, 3, 1], [5, 1, 8], [2, 7, 4, 5], [3, 0], [8, 7])
    ]

    def moved(makeContacts):
        particles = [
            ParticleStandIn(nodes, center, _square(center, 0.05), volume=volume)
            for nodes, (center, _), volume in zip(nodesOfParticles, startsAndMotions, volumes)
        ]
        contacts = makeContacts(particles)
        for particle, (_, motion) in zip(particles, startsAndMotions):
            particle.center += motion
            particle.vertices += motion
        return [_connected(contact, model) for contact in contacts]

    def contactOf(particles):
        return contactType(
            "c", particles, *geometry, model, "vertex", vertexIDs=[0, 1, 2, 3], penaltyParameter=PENALTY,
            interpolationLinearizedAboutCenter=linearized,
        )  # fmt: skip

    [ofAll] = moved(lambda particles: [contactOf(particles)])
    ofEach = moved(lambda particles: [contactOf([particle]) for particle in particles])
    assert [contact.withinReach for contact in ofEach] == [True, True, True, True, False]
    assert ofAll.nodes == sorted({node for nodes in nodesOfParticles for node in nodes}, key=lambda node: node.label)

    weightsOfNodes = np.random.default_rng(3).uniform(0.5, 2.0, (len(GRID), 2))

    def forceAndBoundsAtTheNodesOfTheGrid(contact):
        zero = np.zeros(contact.nDof)
        nodes = [GRID.index(node) for node in contact.nodes]
        towardsTheObstacle = NextIncrement(
            np.tile((0.0, 0.02), len(nodes)), np.tile((0.001, 0.0), len(nodes)), TIMESTEP
        )
        force, bound, boundOverTheNextIncrement = np.zeros((3, contact.nDof))
        contact.computeKernelsExplicit(zero, zero, force, TIMESTEP)
        contact.addBoundOfAbsoluteStiffnessTimes(zero, zero, weightsOfNodes[nodes].ravel(), bound, TIMESTEP)
        contact.addBoundOfAbsoluteStiffnessTimes(
            zero, zero, weightsOfNodes[nodes].ravel(), boundOverTheNextIncrement, TIMESTEP, towardsTheObstacle
        )
        atTheGrid = np.zeros((3, len(GRID), 2))
        atTheGrid[:, nodes] = np.reshape((force, bound, boundOverTheNextIncrement), (3, -1, 2))
        return atTheGrid

    activeContacts = [contact for contact in ofEach if contact.active]
    sumOverTheParticles = np.sum([forceAndBoundsAtTheNodesOfTheGrid(contact) for contact in activeContacts], axis=0)
    ofAllAtTheGrid = force, bound, boundOverTheNextIncrement = forceAndBoundsAtTheNodesOfTheGrid(ofAll)
    assert np.any(force) and boundOverTheNextIncrement.sum() > bound.sum() > 0.0
    np.testing.assert_allclose(ofAllAtTheGrid, sumOverTheParticles, rtol=1e-12, atol=1e-9)
    assert ofAll.reactionForce == pytest.approx(sum(contact.reactionForce for contact in activeContacts), rel=1e-12)


def test_an_explicit_contact_evaluates_only_the_particles_within_reach_and_once(model):
    """The interpolation vectors are evaluated once per configuration, for the force and the bound of the stiffness, and
    only for the points of the particles that have the obstacle within reach: a point far from it may lie where too few
    kernel functions reach, and has no vector then."""

    evaluated = []

    class Particle(ParticleStandIn):
        def getInterpolationVector(self, coordinates):
            evaluated.append(coordinates[1])
            return super().getInterpolationVector(coordinates)

    near, far = [Particle(GRID, center, _square(center, 0.05)) for center in ((0.5, 0.42), (0.5, 0.1))]
    contact = ParticlePenaltyCartesianBoundaryConstraintExplicit(
        "c",
        [far, near],
        1,
        0.5,
        model,
        "vertex",
        vertexIDs=[0, 1, 2, 3],
        penaltyParameter=PENALTY,
        doProximityCheck=True,
        proximityFactor=0.1,  # of the edge of a cube of the volume of a particle, here 1
    )
    near.vertices += (0.0, 0.05)
    _connected(contact, model)

    zero = np.zeros(contact.nDof)
    P, bound = np.zeros(contact.nDof), np.zeros(contact.nDof)
    contact.computeKernelsExplicit(zero, zero, P, TIMESTEP)
    contact.addBoundOfAbsoluteStiffnessTimes(zero, zero, np.ones(contact.nDof), bound, TIMESTEP)
    assert np.any(P) and np.any(bound)
    assert len(evaluated) == 4 and min(evaluated) > 0.4


def test_a_surface_gets_one_explicit_contact_per_face(model):
    """The factory makes one contact for all particles of a face of the surface, named after the face, and none for a
    face without particles."""

    particles = [_movedParticle((0.8, 0.65)), _movedParticle((0.6, 0.65))]
    surface = EntityBasedSurface("surface", {1: particles, 3: particles[:1], 4: []})

    contacts = ParticleExplicitPenaltyCartesianBoundaryConstraintFactory(
        "wall", 0.9, 1, surface, "displacement", model, penaltyParameter=PENALTY
    )

    assert list(contacts) == [contact.name for contact in contacts.values()] == ["wall_face1", "wall_face3"]
    for contact, numberOfParticles in zip(contacts.values(), (2, 1)):
        assert len(contact._points.particles) == numberOfParticles


def test_an_explicit_contact_without_particles_is_refused(model):
    with pytest.raises(ValueError, match="no particles"):
        ParticlePenaltyCartesianBoundaryConstraintExplicit("c", [], 1, 0.5, model)


#: Obstacles, as a signed distance and its gradient, that the point (0.8, 0.65) has penetrated and that push it in no
#: direction there: one whose gradient vanishes, and a circle around the point, whose gradient, (x - c) / |x - c|, is
#: not a number at its center.
OBSTACLES_WITHOUT_A_DIRECTION = {
    "a gradient of zero": (lambda x: -0.01, lambda x: np.zeros(2)),
    "the center of a circle": _circle((0.8, 0.65), 0.2),
}


@pytest.mark.filterwarnings("ignore:invalid value encountered")
@pytest.mark.parametrize("obstacle", OBSTACLES_WITHOUT_A_DIRECTION)
def test_a_penetrating_point_whose_gap_has_no_gradient_gets_no_spring(obstacle, model):
    """A point inside the obstacle where the gradient of its gap has no direction, e.g. at the center of a circular
    obstacle, has no direction to be pushed in: it gets no spring, so no force, no reaction and no stiffness."""

    constraint = _connected(
        ParticlePenaltyContactImplicitSurfaceConstraintExplicit(
            "c",
            [_movedParticle((0.8, 0.65))],
            *OBSTACLES_WITHOUT_A_DIRECTION[obstacle],
            model,
            penaltyParameter=PENALTY,
            doProximityCheck=False,
        ),
        model,
    )

    zero = np.zeros(constraint.nDof)
    P = np.zeros(constraint.nDof)
    constraint.computeKernelsExplicit(zero, zero, P, TIMESTEP)
    bound = np.zeros(constraint.nDof)
    constraint.addBoundOfAbsoluteStiffnessTimes(zero, zero, np.ones(constraint.nDof), bound, TIMESTEP)
    assert constraint.reactionForce == 0.0
    assert not P.any() and not bound.any()


@pytest.mark.parametrize(
    "constraintType",
    [ParticlePenaltyCartesianBoundaryConstraintExplicit, ParticlePenaltyContactImplicitSurfaceConstraintExplicit],
)
def test_over_the_next_increment_an_explicit_contact_bounds_a_point_that_could_close(constraintType, model):
    """The particle's center lies 0.1 below the boundary (y = 0.75) or outside the circle, and is not in contact now:
    its bound is zero. Over a next increment in which the particle moves up by 0.2, the center closes within it, and the
    bound holds its spring; over one in which it moves up by 0.05, or down, it does not."""

    particle = _movedParticle((0.8, 0.65))
    if constraintType is ParticlePenaltyCartesianBoundaryConstraintExplicit:
        constraint = constraintType("c", [particle], 1, 0.75, model, penaltyParameter=PENALTY)
    else:
        constraint = constraintType(
            "c", [particle], *_circle((0.8, 0.95), 0.2), model, penaltyParameter=PENALTY, doProximityCheck=False
        )
    _connected(constraint, model)

    zero = np.zeros(constraint.nDof)
    weights = np.random.default_rng(3).uniform(0.5, 2.0, constraint.nDof)

    def boundOverAMotionUpBy(motion: float) -> np.ndarray:
        dU = np.tile((0.0, motion), constraint.nDof // 2)
        bound = np.zeros(constraint.nDof)
        constraint.addBoundOfAbsoluteStiffnessTimes(
            zero, zero, weights, bound, TIMESTEP, NextIncrement(dU, np.zeros_like(dU), TIMESTEP)
        )
        return bound

    now = np.zeros(constraint.nDof)
    constraint.addBoundOfAbsoluteStiffnessTimes(zero, zero, weights, now, TIMESTEP)
    assert not now.any()
    assert boundOverAMotionUpBy(0.2).max() == pytest.approx(
        PENALTY
        * np.max(np.abs(constraint.interpolationVectorAtPointOf(particle, particle.center)))
        * np.abs(constraint.interpolationVectorAtPointOf(particle, particle.center))
        @ weights[1::2],
        rel=1e-12,
    )
    assert not boundOverAMotionUpBy(0.05).any()
    assert not boundOverAMotionUpBy(-0.2).any()


def test_over_the_next_increment_a_moving_cartesian_boundary_reaches_a_point_at_rest(model):
    """The boundary moves down with the velocity 0.2; the particle's center lies 0.1 below it and stays where it is.
    Over a next increment at the end of which, at the total time 0.75, the boundary has passed the center, the bound
    holds its spring."""

    constraint = _connected(
        ParticlePenaltyCartesianBoundaryConstraintExplicit(
            "c", [_movedParticle((0.8, 0.65))], 1, 0.75, model, velocity=-0.2, penaltyParameter=PENALTY
        ),
        model,
    )
    zero = np.zeros(constraint.nDof)
    weights = np.ones(constraint.nDof)
    atTheStart, atTheEnd = TimeStep(0, 0.0, 0.0, 0.0, 0.0, 0.0), TimeStep(1, 0.75, 0.75, 0.75, 0.75, 0.75)

    bound = np.zeros(constraint.nDof)
    constraint.addBoundOfAbsoluteStiffnessTimes(
        zero, zero, weights, bound, atTheStart, NextIncrement(zero, zero, atTheStart)
    )
    assert not bound.any()
    constraint.addBoundOfAbsoluteStiffnessTimes(
        zero, zero, weights, bound, atTheStart, NextIncrement(zero, zero, atTheEnd)
    )
    assert bound.max() > 0.0


def test_over_the_next_increment_a_point_that_passes_inside_a_curved_surface_has_its_spring(model):
    """The particle's center moves straight past a circle by 1.0: it is outside at the start of the next increment and
    at its end, at the same distance, and inside on the way, where the distance is smallest. The true distance at the
    corners of the increment misses that point; the distance linearized about where the point is now, with the normal
    held, which for a convex obstacle is a lower bound of it, has it closed within the increment, and the bound holds
    its spring, along the normal of now."""

    center = np.array((0.8, 0.65))
    circleCenter = center + (0.5, 0.45)
    distance, _ = circle = _circle(circleCenter, 0.5)
    particle = _movedParticle(center)
    constraint = _connected(
        ParticlePenaltyContactImplicitSurfaceConstraintExplicit(
            "c", [particle], *circle, model, penaltyParameter=PENALTY, doProximityCheck=False
        ),
        model,
    )
    motion = np.array((1.0, 0.0))
    assert distance(center) > 0.0 and distance(center + motion) == pytest.approx(distance(center), rel=1e-12)
    assert distance(center + 0.5 * motion) < 0.0, "the motion passes inside the circle"

    zero = np.zeros(constraint.nDof)
    dU = np.tile(motion, constraint.nDof // 2)
    weights = np.ones(constraint.nDof)
    bound = np.zeros(constraint.nDof)
    constraint.addBoundOfAbsoluteStiffnessTimes(
        zero, zero, weights, bound, TIMESTEP, NextIncrement(dU, np.zeros_like(dU), TIMESTEP)
    )
    normal = (center - circleCenter) / np.linalg.norm(center - circleCenter)
    interpolation = np.abs(constraint.interpolationVectorAtPointOf(particle, center))
    np.testing.assert_allclose(
        bound.reshape((-1, 2)),
        PENALTY * np.outer(interpolation, np.abs(normal)) * (interpolation.sum() * np.abs(normal).sum()),
        rtol=1e-12,
    )


def test_the_reaction_force_of_a_surface_contact_is_the_one_of_this_evaluation(model):
    """Evaluated again in the same state, as in every Newton iteration, the implicit surface contact reports the same
    reaction force: the penalty force of the points in contact now, not a sum over all evaluations."""

    particle = PARTICLES[2]
    circleCenter, radius = particle.center + (0.05, 0.02), 0.08
    constraint = _connected(
        ParticlePenaltyContactImplicitSurfaceConstraint(
            "c", particle, *_circle(circleCenter, radius), model, location="center", penaltyParameter=PENALTY
        ),
        model,
    )
    depth = radius - np.linalg.norm(particle.center - circleCenter)

    zero = np.zeros(constraint.nDof)
    for _ in range(3):
        residualContributionAndTangent(constraint, zero, zero, TIMESTEP)
        assert constraint.reactionForce == pytest.approx(PENALTY * depth, rel=1e-12)


@pytest.mark.filterwarnings("ignore:invalid value encountered")
@pytest.mark.parametrize("obstacle", OBSTACLES_WITHOUT_A_DIRECTION)
def test_an_implicit_surface_contact_gives_a_point_whose_gap_has_no_gradient_no_spring(obstacle, model):
    """As its explicit twin: a penetrating point without a direction to be pushed in gets no force and no stiffness,
    instead of a push along x."""

    constraint = _connected(
        ParticlePenaltyContactImplicitSurfaceConstraint(
            "c",
            _movedParticle((0.8, 0.65)),
            *OBSTACLES_WITHOUT_A_DIRECTION[obstacle],
            model,
            penaltyParameter=PENALTY,
            doProximityCheck=False,
        ),
        model,
    )

    zero = np.zeros(constraint.nDof)
    P, K = residualContributionAndTangent(constraint, zero, zero, TIMESTEP)
    assert constraint.reactionForce == 0.0
    assert not P.any() and not K.any()


#: An increment half way through a second step of length 1: the boundary has moved for the total time 1.5.
IN_THE_SECOND_STEP = TimeStep(5, 0.1, 0.5, 0.1, 0.5, 1.5)


def test_a_moving_cartesian_boundary_moves_with_its_velocity_over_the_total_time(model):
    """The boundary starts at y = 0.75, 0.1 above the particle's center, and moves down with the velocity 0.1. At the
    total time 1.5 it is at 0.6, so the center has penetrated it by 0.05, in every variant: implicit and explicit
    penalty, and Lagrangian. Moved by the step progress (0.5), it would still be 0.05 above the center."""

    def constraintOf(constraintType, **options):
        return _connected(
            _withMultipliers(
                constraintType(
                    "c",
                    _particleArgumentOf(constraintType, _movedParticle((0.8, 0.65))),
                    1,
                    0.75,
                    model,
                    velocity=-0.1,
                    **options,
                )
            ),
            model,
        )

    penalty = dict(penaltyParameter=PENALTY, doProximityCheck=False)
    implicit = constraintOf(ParticlePenaltyContactCartesianBoundaryConstraint, **penalty)
    zero = np.zeros(implicit.nDof)
    PImplicit, _ = residualContributionAndTangent(implicit, zero, zero, IN_THE_SECOND_STEP)
    assert implicit.reactionForce == pytest.approx(PENALTY * 0.05, rel=1e-12)
    assert PImplicit.reshape(-1, 2).sum(axis=0) == pytest.approx((0.0, PENALTY * 0.05), rel=1e-12)

    explicit = constraintOf(ParticlePenaltyCartesianBoundaryConstraintExplicit, **penalty)
    PExplicit = np.zeros(explicit.nDof)
    explicit.computeKernelsExplicit(zero, zero, PExplicit, IN_THE_SECOND_STEP)
    np.testing.assert_allclose(PExplicit, PImplicit, rtol=1e-14)

    lagrangian = constraintOf(ParticleLagrangianContactCartesianBoundaryConstraint)
    zeroWithMultiplier = np.zeros(lagrangian.nDof)
    PLagrangian, _ = residualContributionAndTangent(
        lagrangian, zeroWithMultiplier, zeroWithMultiplier, IN_THE_SECOND_STEP
    )
    assert PLagrangian[-1] == pytest.approx(0.05, rel=1e-12)


PENALTY_BOUNDARIES = [
    ParticlePenaltyContactCartesianBoundaryConstraint,
    ParticlePenaltyCartesianBoundaryConstraintExplicit,
]


def _forceOfTheBoundaryAt(constraint, time: float) -> float:
    """The residual contribution of a penalty boundary at a total time, at zero increments, summed over the nodes: its
    component in the direction of y. The implicit boundary acts in an explicit analysis as well, so both are evaluated
    in the same way."""

    zero = np.zeros(constraint.nDof)
    P = np.zeros(constraint.nDof)
    constraint.computeKernelsExplicit(zero, zero, P, TimeStep(5, 0.1, 0.5, 0.1, 0.5, time))
    return P.reshape(-1, 2).sum(axis=0)[1]


@pytest.mark.parametrize("constraintType", PENALTY_BOUNDARIES)
def test_a_moving_cartesian_boundary_takes_its_reach_along(constraintType, model):
    """The boundary starts at y = 3.75 and moves down with the velocity 1; the reach is twice the size of the particle,
    2. The particle's center at y = 0.65 is out of reach at first. At the time 3.15 the boundary has caught it, 0.05
    beyond its center, and at the time 4.65 it still pushes it, 4.65 away from where it started. Measured from there,
    the particle would never come within reach, and the boundary would pass it without a force."""

    particle = _movedParticle((0.8, 0.65))
    constraint = _connected(
        constraintType(
            "c", _particleArgumentOf(constraintType, particle), 1, 3.75, model, velocity=-1.0, penaltyParameter=PENALTY
        ),
        model,
    )
    assert not constraint.withinReach

    for time, y in ((3.15, 0.65), (4.65, -0.85)):
        particle.center[:] = (0.8, y)
        model.time = time
        constraint.updateConnectivity(model)
        assert constraint.withinReach
        assert _forceOfTheBoundaryAt(constraint, time) == pytest.approx(PENALTY * 0.05, rel=1e-10)


@pytest.mark.parametrize("constraintType", PENALTY_BOUNDARIES)
def test_a_moving_cartesian_boundary_that_moves_away_is_out_of_reach(constraintType, model):
    """The boundary starts 0.1 above the particle's center, within reach, and moves up with the velocity 1: at the
    time 3 it is out of reach, and the constraint takes no part."""

    constraint = _connected(
        constraintType(
            "c", _particleArgumentOf(constraintType, _movedParticle((0.8, 0.65))), 1, 0.75, model, velocity=1.0
        ),
        model,
    )
    assert constraint.withinReach

    model.time = 3.0
    constraint.updateConnectivity(model)
    assert not constraint.withinReach


def test_a_moving_cartesian_boundary_created_later_holds_the_particle_on_the_side_it_is_on_then(model):
    """The boundary is at y = 0.25 at the time 0 and moves up with the velocity 0.2. The constraint is created at the
    time 2.5, when the boundary is at 0.75, above the particle's center at 0.65: it keeps the particle below. Moved to
    0.85, the center has penetrated the boundary by 0.1, in every variant."""

    model.time = 2.5
    for constraintType in PENALTY_BOUNDARIES:
        particle = _movedParticle((0.8, 0.65))
        constraint = constraintType(
            "c", _particleArgumentOf(constraintType, particle), 1, 0.25, model, velocity=0.2, penaltyParameter=PENALTY
        )
        particle.center[:] = (0.8, 0.85)
        _connected(constraint, model)
        assert _forceOfTheBoundaryAt(constraint, 2.5) == pytest.approx(PENALTY * 0.1, rel=1e-10)

    particle = _movedParticle((0.8, 0.65))
    lagrangian = _withMultipliers(
        ParticleLagrangianContactCartesianBoundaryConstraint("c", particle, 1, 0.25, model, velocity=0.2)
    )
    particle.center[:] = (0.8, 0.85)
    _connected(lagrangian, model)
    zero = np.zeros(lagrangian.nDof)
    P, _ = residualContributionAndTangent(lagrangian, zero, zero, TimeStep(5, 0.1, 0.5, 0.1, 0.5, 2.5))
    assert P[-1] == pytest.approx(0.1, rel=1e-10)


@pytest.mark.parametrize("onASurface", [False, True], ids=["particles", "a surface"])
@pytest.mark.parametrize(
    "factory",
    [
        ParticlePenaltyContactCartesianBoundaryConstraintFactory,
        ParticleExplicitPenaltyCartesianBoundaryConstraintFactory,
        ParticleLagrangianContactCartesianBoundaryConstraintFactory,
    ],
)
def test_a_factory_makes_moving_cartesian_boundaries(factory, onASurface, model):
    """The boundary starts at y = 0.85, above the particle's center (0.65) and its upper face (0.75), and moves down
    with the velocity 1. At the time 0.4 it is at 0.45, beyond both: by 0.2 and by 0.3. At rest it would touch
    neither."""

    particle = _movedParticle((0.8, 0.65))
    particles = EntityBasedSurface("top", {3: [particle]}) if onASurface else [particle]
    [constraint] = factory("wall", 0.85, 1, particles, FIELD, model, velocity=-1.0).values()
    _connected(_withMultipliers(constraint), model)

    penetration = 0.3 if onASurface else 0.2
    if factory is ParticleLagrangianContactCartesianBoundaryConstraintFactory:
        zero = np.zeros(constraint.nDof)
        P, _ = residualContributionAndTangent(constraint, zero, zero, TimeStep(5, 0.1, 0.4, 0.1, 0.4, 0.4))
        assert P[-1] == pytest.approx(penetration, rel=1e-10)
    else:
        assert _forceOfTheBoundaryAt(constraint, 0.4) == pytest.approx(1e5 * penetration, rel=1e-10)
