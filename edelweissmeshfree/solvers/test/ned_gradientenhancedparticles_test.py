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
"""EdelweissFE's explicit dynamic solver ``NED`` integrates the nonlocal field of gradient-enhanced particles by the
particles' own operators: a free 3D bar of ``GradientEnhanced6FiniteStrainSQCNIxVNSNI/3D/Hexa`` particles with
``GM7/COROTATIONAL`` is stretched by its initial velocity, elastically, and its nonlocal field ``strain symmetric``
follows the strain.

* With a micro-inertia, the nonlocal field is integrated by central differences, damped by its viscosity; with a
  viscosity alone, by forward Euler. ``NED`` derives this from the particles' lumped inertia and damping, in a model of
  particles alone.
* The time increment is the critical time step of the particles, scaled by the courant number. The material
  parameters make the nonlocal field's limit the smaller one by far, so that this is what is tested: the bound lies
  below the exact critical time step of the particles' tangent, and the explicit scheme is stable up to that exact
  increment, whatever the damping.
* A support of the displacement held by a penalty adds its rows to the particles' field matrix with carried weights
  on the nonlocal field: two 1x1 blocks (a viscosity alone) or one 2x2 block (a micro-inertia). The contact with a
  free rigid body also couples them with the body's reference point, which has a carried weight of its own.
* Deactivated particles (:mod:`~edelweissmeshfree.particles.deactivation`) take part in the critical time step with the
  averaging of their nonlocal field only, and a bar half of whose particles are deactivated is integrated with an
  internal force that sums to zero, as the momentum requires, while its deactivated particles keep their shape. The
  nonlocal field is not integrated at the nodes that only deactivated particles reach.
"""

import numpy as np
import pytest
import pyvista as pv
from edelweissfe.constraints.surfacetodiscreterigidbodypenalty import (
    Constraint as RigidContact,
)
from edelweissfe.constraints.surfacetodiscreterigidbodypenalty import (
    SurfaceToDiscreteRigidBodyPenaltySchema,
)
from edelweissfe.generators.discreterigidbodygenerator import (
    generateDiscreteRigidBodyFromMeshFile,
)
from edelweissfe.journal.journal import Journal
from edelweissfe.points.node import Node
from edelweissfe.solvers.base.conservationchecks import linearMomentum
from edelweissfe.solvers.base.criticaltimestep import (
    CriticalTimeStepOfTheElements,
    CriticalTimeStepWithThePenaltyConstraints,
)
from edelweissfe.solvers.nonlinearexplicitdynamic import NED
from edelweissfe.steps.adaptivestepforexplicitsimulations import (
    AdaptiveStepForExplicitSimulations,
)
from edelweissfe.steps.stepmanager import StepActionCollection

from edelweissmeshfree.constraints.base.contactpointsonparticlefaces import (
    ContactPointsOnParticleFaces,
)
from edelweissmeshfree.constraints.particlepenaltyweakdirichtlet import (
    ParticlePenaltyWeakDirichlet,
)
from edelweissmeshfree.fieldoutput.fieldoutput import MPMFieldOutputController
from edelweissmeshfree.generators.boxhexaparticlegridgenerator import (
    generateBoxHexaParticleGrid,
)
from edelweissmeshfree.generators.kernelmatchingtoparticlegenerator import (
    generateKernelMatchingToParticle,
)
from edelweissmeshfree.meshfree.approximations.marmot.marmotmeshfreeapproximation import (
    MarmotMeshfreeApproximationWrapper,
)
from edelweissmeshfree.meshfree.kernelfunctions.marmot.marmotmeshfreekernelfunction import (
    MarmotMeshfreeKernelFunctionWrapper,
)
from edelweissmeshfree.meshfree.particlekerneldomain import ParticleKernelDomain
from edelweissmeshfree.models.mpmmodel import MPMModel
from edelweissmeshfree.models.test._criticaltimestep import (
    estimateOfTheSystem,
    estimatesWithCarriedWeights,
    exactCriticalTimeStep,
    exactCriticalTimeStepOfTheSystem,
    serially,
)
from edelweissmeshfree.particlemanagers.kdbinorganizedparticlemanager import (
    KDBinOrganizedParticleManager,
)
from edelweissmeshfree.particles.marmot.marmotparticlewrapper import (
    MarmotParticleWrapper,
)

#: The side of a particle, and the number of particles across and along the bar.
PARTICLE_SIZE = 10.0
N_ACROSS, N_ALONG = 3, 6
#: The support radius of the kernel functions, in sides of a particle.
SUPPORT_SCALING = 2.4
#: The stretching rate of the initial velocity, small enough that the bar stays elastic.
STRETCHING_RATE = 4.0

#: Micro-inertia and viscosity of the two nonlocal fields; both make the nonlocal limit of the critical time step about
#: a hundredth of the mechanical one. The micro-inertia is the largest GM7 admits, eta^2/4.
WITH_MICRO_INERTIA = {"microInertia": 1e-7**2 / 4, "viscosity": 1e-7}
VISCOSITY_ONLY = {"microInertia": 0.0, "viscosity": 6e-8}

N_INCREMENTS = 200


def _properties(microInertia: float, viscosity: float) -> np.ndarray:
    """GM7/COROTATIONAL: E, nu, k1, k2, k3, k4, k5, c, m, c3, fc, transitionWidth, transitionExponent, stressUnit,
    density, nonlocal viscosity, micro-inertia."""

    return np.array(
        [2.5e4, 0.18, 1.5e-4, 110, 30, 100, 1e-4, 25.0, 1.0, 4.0, 36.0, 4.0, 0.4, 1.0, 2.4e-9, viscosity, microInertia]
    )


def _bar(
    journal: Journal, microInertia: float, viscosity: float, overlapOfANodeAboveTheBar: float | None = None
) -> MPMModel:
    """The bar along z, centered at z = 0, with the initial velocity of a uniform stretching along z. With
    ``overlapOfANodeAboveTheBar``, one more node lies above the bar, so far that its support reaches beyond the centers
    of the uppermost particles by this length only. No particle belongs to this node, so the nodes then stay in place
    instead of moving with the particles."""

    dimension = 3
    model = MPMModel(dimension)
    approximation = MarmotMeshfreeApproximationWrapper("ReproducingKernel", dimension, completenessOrder=1)
    material = {"material": "GM7/COROTATIONAL", "properties": _properties(microInertia, viscosity)}

    def particleFactory(number, vertexCoordinates, volume):
        return MarmotParticleWrapper(
            "GradientEnhanced6FiniteStrainSQCNIxVNSNI/3D/Hexa", number, vertexCoordinates, 0.0, approximation, material
        )

    width, length = N_ACROSS * PARTICLE_SIZE, N_ALONG * PARTICLE_SIZE
    generateBoxHexaParticleGrid(
        model,
        journal,
        particleFactory,
        name="bar",
        x0=-width / 2,
        y0=-width / 2,
        z0=-length / 2,
        l=width,
        h=width,
        t=length,
        nX=N_ACROSS,
        nY=N_ACROSS,
        nZ=N_ALONG,
    )

    def kernelFunctionFactory(node, supportSize):
        return MarmotMeshfreeKernelFunctionWrapper(node, "BSplineBoxed", supportRadius=supportSize, continuityOrder=3)

    generateKernelMatchingToParticle(
        model, journal, kernelFunctionFactory, model.particleSets["bar_all"], supportScalingFactor=SUPPORT_SCALING
    )
    if overlapOfANodeAboveTheBar is not None:
        supportRadius = SUPPORT_SCALING * PARTICLE_SIZE
        centersOfTheUppermostParticles = (length - PARTICLE_SIZE) / 2
        label = max(model.nodes) + 1
        node = Node(
            label, np.array([0.0, 0.0, centersOfTheUppermostParticles + supportRadius - overlapOfANodeAboveTheBar])
        )
        model.nodes[label] = node
        model.meshfreeKernelFunctions[label] = kernelFunctionFactory(node, supportRadius)

    particleKernelDomain = ParticleKernelDomain(
        list(model.particles.values()), list(model.meshfreeKernelFunctions.values())
    )
    model.particleKernelDomains["bar"] = particleKernelDomain
    model.particleManagers.append(
        KDBinOrganizedParticleManager(
            particleKernelDomain, dimension, journal, bondParticlesToKernelFunctions=overlapOfANodeAboveTheBar is None
        )
    )
    model.prepareYourself(journal)

    for particle in model.particles.values():
        particle.getResultArray("velocity")[2] = STRETCHING_RATE * particle.getCenterCoordinates()[2]
        particle.acceptStateAndPosition()

    return model


def runBar(
    microInertia: float,
    viscosity: float,
    courantNumber: float,
    nIncrements: int = N_INCREMENTS,
    newmarkParametersBefore: tuple[float, float] = (0.0, 0.0),
):
    """Run the bar for ``nIncrements`` increments of the critical time step, scaled by ``courantNumber``. Before the
    step, the particles hold the Newmark parameters ``newmarkParametersBefore``, as the step of a solver before would
    have left them.

    Returns
    -------
    tuple[MPMModel, NED]
        The model and the solver after the step.
    """

    journal = Journal(verbose=False)
    model = _bar(journal, microInertia, viscosity)
    model.setNewmarkParametersOfEntities(*newmarkParametersBefore)
    solver = NED({}, journal, **{"output-frequency": nIncrements, "courant-number": courantNumber})
    _solveBar(model, journal, solver, nIncrements)

    return model, solver


def _solveBar(model: MPMModel, journal: Journal, solver: NED, nIncrements: int):
    """Solve ``nIncrements`` increments of the bar, each of the critical time step, scaled by the courant number of
    ``solver``."""

    fieldOutputController = MPMFieldOutputController(model, journal)
    fieldOutputController.initializeJob()
    try:
        AdaptiveStepForExplicitSimulations(
            0,
            model,
            fieldOutputController,
            journal,
            {},
            solver,
            [],
            StepActionCollection(),
            stepLength=1.0,
            startInc=1.0,
            maxInc=1.0,
            minInc=1.0,
            maxNumInc=nIncrements,
        ).solve()
    finally:
        fieldOutputController.finalizeJob()


def nonlocalRateAndIncrement(model: MPMModel) -> tuple[float, float]:
    """The largest rate and the largest last increment of the nonlocal field at the nodes; not finite counts as
    infinite."""

    nonlocalField = model.nodeFields["strain symmetric"]
    return tuple(float(np.nan_to_num(np.max(np.abs(nonlocalField[entry])), nan=np.inf)) for entry in ("V", "dU"))


#: The largest rate of the nonlocal field, at the nodes, of a stable run: the strain rate of the stretching is
#: STRETCHING_RATE, and the nonlocal field follows the strain. An unstable run exceeds it by orders of magnitude.
STABLE_NONLOCAL_RATE = 10 * STRETCHING_RATE


@pytest.mark.parametrize(
    "nonlocalField, scheme",
    [(WITH_MICRO_INERTIA, "second order"), (VISCOSITY_ONLY, "first order")],
    ids=["micro-inertia", "viscosity only"],
)
def test_the_nonlocal_field_is_integrated_by_the_particles_operators_on_their_critical_time_step(nonlocalField, scheme):
    model, solver = runBar(**nonlocalField, courantNumber=0.5)

    fields = solver.secondOrderFields if scheme == "second order" else solver.firstOrderFields
    assert "strain symmetric" in fields
    assert "displacement" in solver.secondOrderFields

    # the time increment is the critical time step of the particles, scaled by the courant number
    assert solver._largestTimeIncrement == 0.5 * solver._criticalTimeStepOfTheEntities.value
    assert solver.prevTimeStep.timeIncrement == pytest.approx(solver._largestTimeIncrement, rel=1e-12)

    # the nonlocal field follows the strain of the stretching bar
    rate, increment = nonlocalRateAndIncrement(model)
    assert increment > 0.0
    assert rate < STABLE_NONLOCAL_RATE


@pytest.mark.parametrize("nonlocalField", [WITH_MICRO_INERTIA, VISCOSITY_ONLY], ids=["micro-inertia", "viscosity only"])
def test_carried_weights_tighten_the_estimate_and_keep_it_below_the_exact_critical_time_step(nonlocalField):
    """Carried from estimate to estimate on the same state, the weights take one step of the power iteration per
    estimate: every estimate, the first from the weights constant per field, is at least the one without weights and
    stays below the exact critical time step, and a few estimates tighten it. The weights left are positive on the
    degrees of freedom of the particles' schemes, at most one, and zero elsewhere."""

    model = _bar(Journal(verbose=False), **nonlocalField)
    exact = exactCriticalTimeStep(model)
    system = model.buildDiscreteSystem()
    withoutWeights = estimateOfTheSystem(system).value

    estimates, _, weights = estimatesWithCarriedWeights(system, 8)
    estimates = [estimate.value for estimate in estimates]

    for estimate in estimates:
        assert withoutWeights <= estimate <= exact
    assert estimates[-1] > 1.05 * withoutWeights
    M, C = map(np.asarray, system.assembleLumpedMassAndDampingOfEntitiesWithOwnInertia(serially))
    ofTheSchemes = (M > 0.0) | (C > 0.0)
    assert np.all(weights[ofTheSchemes] > 0.0) and np.all(weights[~ofTheSchemes] == 0.0)
    assert np.max(weights) == 1.0


def test_a_field_without_carried_weights_starts_from_one_and_the_other_field_keeps_its_own():
    """A field may have no weights yet while the other one carries some, e.g. one that has just got its first inertia:
    it starts from weights of one, the other keeps its own, and the estimate is a bound."""

    model = _bar(Journal(verbose=False), **WITH_MICRO_INERTIA)
    exact = exactCriticalTimeStep(model)
    system = model.buildDiscreteSystem()
    weights = estimatesWithCarriedWeights(system, 4)[2]
    carried = weights > 0.0
    ofTheDisplacement = np.zeros(system.numbering.nDof, dtype=bool)
    ofTheDisplacement[system.numbering.idcsOfFieldsInDofVector["displacement"]] = True

    estimate = estimateOfTheSystem(system, np.where(ofTheDisplacement, weights, 0.0))

    ofTheRows = estimate.weightsOfTheRows
    np.testing.assert_array_equal(ofTheRows[carried & ofTheDisplacement], weights[carried & ofTheDisplacement])
    assert np.min(weights[carried & ofTheDisplacement]) < 1.0, "weights that differ from those of the start"
    assert np.all(ofTheRows[carried & ~ofTheDisplacement] == 1.0)
    assert estimate.value <= exact


def _barWithAPenaltySupport(nonlocalField: dict, penalty: float):
    """The bar with a support of the displacement along z held by a penalty at the vertices of its bottom face
    (:class:`~edelweissmeshfree.constraints.particlepenaltyweakdirichtlet.ParticlePenaltyWeakDirichlet`, with the
    particles' interpolation linearized about their centers): its discrete system, the support, and the exact critical
    time step of the particles' tangent with the support's springs."""

    model = _bar(Journal(verbose=False), **nonlocalField)
    bottom = -N_ALONG * PARTICLE_SIZE / 2
    atTheBottom = [p for p in model.particles.values() if p.getCenterCoordinates()[2] < bottom + PARTICLE_SIZE]
    vertices = [i for i, x in enumerate(atTheBottom[0].getVertexCoordinates()) if np.isclose(x[2], bottom)]
    support = ParticlePenaltyWeakDirichlet(
        "support",
        model,
        atTheBottom,
        "displacement",
        {2: 0.0},
        penalty,
        vertices,
        interpolationLinearizedAboutCenter=True,
    )
    model.constraints["support"] = support
    model.updateConnectivity()
    system = model.buildDiscreteSystem()

    return system, support, exactCriticalTimeStepOfTheSystem(system, (support,))


@pytest.mark.parametrize("penalty", [1e5, 1e12], ids=["soft support", "stiff support"])
@pytest.mark.parametrize("nonlocalField", [VISCOSITY_ONLY, WITH_MICRO_INERTIA], ids=["two 1x1 blocks", "one 2x2 block"])
def test_with_carried_weights_the_rows_of_a_penalty_support_bound_the_exact_critical_time_step(nonlocalField, penalty):
    """A support of the displacement, held by a penalty, with weights carried over a few estimates, on the displacement,
    the field the support acts on, as on the nonlocal field: the rows of the support are taken with the weights of the
    estimate. With a viscosity alone, the nonlocal field is of first order, and the field matrix has one 1x1 block per
    order; with a micro-inertia, both fields are of second order, in one 2x2 block, whose Perron root the support's rows
    raise through its diagonal entry of the displacement. Either way the estimate with the rows lies below the exact
    critical time step of the particles' tangent with the support's springs; the soft support leaves the estimate as it
    is, the stiff one sets it."""

    system, support, exact = _barWithAPenaltySupport(nonlocalField, penalty)

    estimates, rowSumsOfTheEstimates, weights = estimatesWithCarriedWeights(system, 8, support)
    estimate, rowSums = estimates[-1], rowSumsOfTheEstimates[-1]

    displacement = system.numbering.idcsOfFieldsInDofVector["displacement"]
    weightsOfTheDisplacement = weights[displacement][weights[displacement] > 0.0]
    assert np.min(weightsOfTheDisplacement) < 0.99 * np.max(weightsOfTheDisplacement), "carried on the support's field"

    withTheSupport = estimate.criticalTimeStep(rowSums)
    assert 0.5 * exact < withTheSupport <= exact
    if penalty < 1e6:
        assert withTheSupport == estimate.value, "the soft support leaves the estimate as it is"
    else:
        assert withTheSupport < 0.5 * estimateOfTheSystem(system).value, "the stiff support sets the critical time step"
        assert withTheSupport > estimates[0].criticalTimeStep(rowSumsOfTheEstimates[0]), "carried weights tighten it"


def _barPressedAgainstARigidBody(penalty: float, massOfTheBody: float, directory):
    """The bar with a free rigid body, a box, in contact with its upper face, both fields of the bar with an inertia:
    its discrete system, the contact, and the lumped mass of the body, at the degrees of freedom of its reference
    point."""

    journal = Journal(verbose=False)
    model = _bar(journal, **WITH_MICRO_INERTIA)
    h, top = PARTICLE_SIZE, N_ALONG * PARTICLE_SIZE / 2 - 1e-3 * PARTICLE_SIZE
    meshFile = str(directory / "box.stl")
    pv.Box(bounds=(-0.6 * h, 1.3 * h, -0.7 * h, 0.9 * h, top, top + 2 * h)).triangulate().save(meshFile)
    model.topology.adoptSetupNodeNumbers()
    with model.topology.changes():
        body = generateDiscreteRigidBodyFromMeshFile(
            model,
            journal,
            "box",
            meshFile,
            mass=massOfTheBody,
            inertia=[massOfTheBody * h**2] * 3,
            rpCoordinate=np.array([0.0, 0.0, top + h]),
        )
    faces = [(particle, face) for particle in model.particles.values() for face in range(1, 7)]
    contact = RigidContact(
        "contact",
        model,
        ContactPointsOnParticleFaces(faces, model, nQuadraturePoints=4),
        body,
        journal,
        configuration=SurfaceToDiscreteRigidBodyPenaltySchema(penalty=penalty, searchDistance=0.6 * h, rigidBody="box"),
    )
    model.constraints["contact"] = contact
    model.prepareYourself(journal)
    model.updateConnectivity()
    system = model.buildDiscreteSystem()

    (pointMass,) = system.elementsWithNodalInertia
    lumpedMassOfTheBody = np.zeros(pointMass.nDof)
    pointMass.computeLumpedInertia(lumpedMassOfTheBody)
    massAtTheDofs = np.zeros(system.numbering.nDof)
    massAtTheDofs[np.asarray(system.locations[pointMass])] = lumpedMassOfTheBody
    return system, contact, massAtTheDofs


@pytest.mark.parametrize("massOverThatOfAParticle", [0.01, 1.0, 100.0])
def test_with_carried_weights_the_reference_point_of_a_rigid_body_takes_part_in_the_power_iteration(
    massOverThatOfAParticle, tmp_path
):
    """A free rigid body in a stiff contact with the particles: the degrees of freedom of its reference point are rows
    and columns of the matrix whose largest eigenvalue is bounded, but not of the particles. ``NED`` bounds their rows
    with the estimate of the finite elements, among which the body is a point mass. With a weight of its own there,
    carried like those of the particles, every estimate is a bound of the exact critical time step of the particles, the
    body and the springs of the contact, whatever the mass of the body, and a few estimates come closer to it than with
    a weight of one at the reference point.

    A contact that closes after the weights of the particles were refined without it meets a reference point without a
    weight: it takes the largest one of its block, so that the first estimate is a useful bound as well."""

    massOfAParticle = _properties(**WITH_MICRO_INERTIA)[14] * PARTICLE_SIZE**3
    system, contact, massOfTheBody = _barPressedAgainstARigidBody(
        1e8, massOverThatOfAParticle * massOfAParticle, tmp_path
    )
    ofTheReferencePoint = np.flatnonzero(massOfTheBody)
    exact = exactCriticalTimeStepOfTheSystem(system, (contact,), massOfTheBody)

    elements = CriticalTimeStepOfTheElements()
    elements.estimate(system, system.locations.constructDofVector())
    integratedByCentralDifferences = np.ones(system.numbering.nDof)

    def criticalTimeSteps(weights: np.ndarray | None = None, weightOfOneAtTheReferencePoint=False) -> np.ndarray:
        """The critical time steps with the contact, of six estimates one after the other."""

        criticalTimeSteps = []
        for _ in range(6):
            (estimate,), (rowSums,), weights = estimatesWithCarriedWeights(system, 1, contact, massOfTheBody, weights)
            criticalTimeSteps.append(
                CriticalTimeStepWithThePenaltyConstraints.criticalTimeStepOfThePartsWith(
                    rowSums, system, elements, estimate, integratedByCentralDifferences
                )
            )
            if weightOfOneAtTheReferencePoint:
                weights[ofTheReferencePoint] = 1.0
        return np.array(criticalTimeSteps)

    withAWeightOfOne = criticalTimeSteps(weightOfOneAtTheReferencePoint=True)
    fromWeightsOfOne = criticalTimeSteps()
    assert np.all(withAWeightOfOne <= exact) and np.all(fromWeightsOfOne <= exact)
    assert fromWeightsOfOne[0] == withAWeightOfOne[0]
    assert fromWeightsOfOne[-1] > 1.01 * withAWeightOfOne[-1]

    weightsWithoutTheContact = estimatesWithCarriedWeights(system, 6)[2]
    weightsWithoutTheContact[ofTheReferencePoint] = 0.0
    whereTheContactCloses = criticalTimeSteps(weightsWithoutTheContact)
    assert np.all(whereTheContactCloses <= exact)
    assert whereTheContactCloses[0] > 0.1 * exact, "with a weight at round-off, it would be smaller by many orders"
    assert whereTheContactCloses[-1] > 1.01 * withAWeightOfOne[-1]


def isStable(model: MPMModel) -> bool:
    """A run is stable if the rate of the nonlocal field stays that of the stretching; an unstable one exceeds it by
    orders of magnitude."""

    return nonlocalRateAndIncrement(model)[0] < STABLE_NONLOCAL_RATE


@pytest.mark.parametrize(
    "nonlocalField, tightness",
    [(WITH_MICRO_INERTIA, 0.5), (VISCOSITY_ONLY, 1.0 / 3.0)],
    ids=["micro-inertia", "viscosity only"],
)
def test_the_bound_is_below_the_exact_stable_increment_and_the_scheme_is_stable_up_to_it(nonlocalField, tightness):
    """The critical time step of the particles lies below the exact one, and within a factor of it: two for the central
    differences, three for forward Euler, whose limit is inverse in the largest eigenvalue, so that the overestimate of
    a Gershgorin bound enters it fully, not by its square root. The explicit scheme is stable just below the exact
    critical time step and unstable above it: with a micro-inertia, the viscosity does not lower the limit of the
    central differences, since NED takes the damping with the mean of the velocities before and after the update."""

    model = _bar(Journal(verbose=False), **nonlocalField)
    exact = exactCriticalTimeStep(model)
    bound = estimateOfTheSystem(model.buildDiscreteSystem()).value

    assert tightness * exact < bound <= exact

    below, _ = runBar(**nonlocalField, courantNumber=0.95 * exact / bound)
    above, _ = runBar(**nonlocalField, courantNumber=1.2 * exact / bound)
    assert isStable(below)
    assert not isStable(above)


def test_the_particles_carry_no_newmark_inertia_in_a_step_after_an_implicit_dynamic_one():
    """An implicit dynamic step with ``inertia=entities`` leaves the particles its Newmark parameters. ``NED``
    integrates the inertia at the nodes and gives the particles zero parameters at the start of its step: the run, and
    the tangent of a particle after it (of a zero increment, ``computeKernels``, which adds the Newmark inertia of a
    particle that carries parameters), are those of particles that never had any."""

    tangents = []
    for newmarkParametersBefore in [(0.0, 0.0), (0.25, 0.5)]:
        model, _ = runBar(
            **WITH_MICRO_INERTIA, courantNumber=0.5, nIncrements=5, newmarkParametersBefore=newmarkParametersBefore
        )
        particle = next(iter(model.particles.values()))
        zero = np.zeros(particle.nDof)
        tangent = np.zeros(particle.nDof**2)
        # computeKernels is the implicit scheme, which asks for the properties of V-NSNI
        particle.setProperty("NSNI relaxation time", 1.0)
        particle.setProperty("NSNI current tangent", 0.0)
        particle.computeKernels(tangent, np.zeros(particle.nDof), zero, zero, 0.0, 1.0)
        tangents.append(tangent)

    assert np.any(tangents[0])
    np.testing.assert_array_equal(tangents[1], tangents[0])


def _upperHalf(model: MPMModel) -> list:
    """The particles of the upper half of the bar, z > 0."""

    return [particle for particle in model.particles.values() if particle.getCenterCoordinates()[2] > 0.0]


def test_deactivated_particles_take_part_in_the_critical_time_step_of_the_nonlocal_field():
    """A deactivated particle describes the stiffness of the nonlocal averaging alone, not one of its motion:
    deactivating half of the bar, or all of it, can only raise the estimate of the critical time step, which stays
    finite, the one of the nonlocal field. Deactivating the other half as well can lower it again: with no active
    particle left, the nonlocal field is integrated at all its nodes."""

    # after a few increments: a particle has the nonlocal radius of its last material evaluation
    model, _ = runBar(**WITH_MICRO_INERTIA, courantNumber=0.5, nIncrements=3)
    model.updateConnectivity()
    system = model.buildDiscreteSystem()
    allActive = estimateOfTheSystem(system).value

    for particle in _upperHalf(model):
        particle.deactivate()
    halfDeactivated = estimateOfTheSystem(system).value
    for particle in model.particles.values():
        particle.deactivate()
    allDeactivated = estimateOfTheSystem(system).value

    assert np.isfinite(allActive)
    assert allActive <= halfDeactivated < np.inf
    assert allActive <= allDeactivated < np.inf


def _dofsReachedByActiveParticles(system) -> np.ndarray:
    """True for the degrees of freedom of the nodes that an active particle reaches."""

    reached = np.zeros(system.numbering.nDof, dtype=bool)
    for particle in system.particles:
        if not particle.deactivated:
            reached[np.asarray(system.locations[particle])] = True
    return reached


def _lumpedInertiaAndDamping(system) -> list[np.ndarray]:
    """The lumped inertia and the lumped damping of all fields."""

    return [np.array(vector) for vector in system.assembleLumpedMassAndDampingOfEntitiesWithOwnInertia(serially)]


def _barWithItsUpperHalfDeactivated(nonlocalField: dict):
    """The bar after a few increments, its upper half then deactivated.

    Returns
    -------
    tuple[MPMModel, NED, list, np.ndarray]
        The model, the solver, the lumped inertia and damping before the deactivation, and True for the degrees of
        freedom of the nonlocal field that only deactivated particles reach.
    """

    model, solver = runBar(**nonlocalField, courantNumber=0.5, nIncrements=3)
    model.updateConnectivity()
    system = model.buildDiscreteSystem()
    allActive = _lumpedInertiaAndDamping(system)
    for particle in _upperHalf(model):
        particle.deactivate()

    return model, solver, allActive, _dofsOfTheNonlocalField(system) & ~_dofsReachedByActiveParticles(system)


def _dofsOfTheNonlocalField(system) -> np.ndarray:
    """True for the degrees of freedom of the nonlocal field."""

    ofTheField = np.zeros(system.numbering.nDof, dtype=bool)
    ofTheField[system.numbering.idcsOfFieldsInDofVector["strain symmetric"]] = True
    return ofTheField


BOTH_NONLOCAL_SCHEMES = pytest.mark.parametrize(
    "nonlocalField", [WITH_MICRO_INERTIA, VISCOSITY_ONLY], ids=["micro-inertia", "viscosity only"]
)


@BOTH_NONLOCAL_SCHEMES
def test_the_nonlocal_field_has_no_inertia_and_damping_at_nodes_that_only_deactivated_particles_reach(nonlocalField):
    """All other lumped coefficients, with the mass of the displacement, are what they were."""

    model, _, allActive, held = _barWithItsUpperHalfDeactivated(nonlocalField)
    assert np.any(allActive[1][held] > 0.0)

    for before, after in zip(allActive, _lumpedInertiaAndDamping(model.buildDiscreteSystem())):
        np.testing.assert_array_equal(after[held], 0.0)
        np.testing.assert_array_equal(after[~held], before[~held])


@BOTH_NONLOCAL_SCHEMES
def test_the_nonlocal_field_does_not_change_at_nodes_that_only_deactivated_particles_reach(nonlocalField):
    """An increment of the solver changes the nonlocal field at the other nodes only."""

    model, solver, _, _ = _barWithItsUpperHalfDeactivated(nonlocalField)
    _solveBar(model, Journal(verbose=False), solver, 3)

    system = solver.system
    increment = system.locations.constructDofVector()
    increment[:] = 0.0
    system.numbering.writeNodeFieldToDofVector(
        increment, model.nodeFields["strain symmetric"], "dU", system.incrementalNodes
    )
    ofTheField, reached = _dofsOfTheNonlocalField(system), _dofsReachedByActiveParticles(system)
    assert np.any(ofTheField & ~reached)
    np.testing.assert_array_equal(np.asarray(increment)[ofTheField & ~reached], 0.0)
    assert np.any(np.asarray(increment)[ofTheField & reached] != 0.0)


@BOTH_NONLOCAL_SCHEMES
def test_the_nonlocal_field_is_integrated_again_once_an_active_particle_reaches_the_node(nonlocalField):
    """The inertia, if the field has one, and the damping are back at every node that had them before."""

    model, _, allActive, held = _barWithItsUpperHalfDeactivated(nonlocalField)

    active = next(particle for particle in model.particles.values() if not particle.deactivated)
    active.assignKernelFunctions(list(model.meshfreeKernelFunctions.values()))

    for before, after in zip(allActive, _lumpedInertiaAndDamping(model.buildDiscreteSystem())):
        assert np.all(after[held & (before > 0.0)] > 0.0)


@BOTH_NONLOCAL_SCHEMES
def test_a_node_that_deactivated_particles_hardly_cover_does_not_limit_the_time_step(nonlocalField):
    """The support of one more node above the bar ends just beyond the centers of its uppermost particles: their upper
    faces lie in it, so the averaging has a stiffness at the node, but the inertia and the damping, lumped at the
    centers, almost vanish. With these particles active, the node sets the critical time step of the bar. With them
    deactivated, the node is not integrated, and the critical time step is that of the bar without it."""

    def criticalTimeStep(deactivated: bool, **nodeAboveTheBar) -> float:
        model = _bar(Journal(verbose=False), **nonlocalField, **nodeAboveTheBar)
        _solveBar(model, Journal(verbose=False), NED({}, Journal(verbose=False), **{"courant-number": 0.5}), 1)
        for particle in _upperHalf(model):
            if deactivated:
                particle.deactivate()
        model.updateConnectivity()
        return estimateOfTheSystem(model.buildDiscreteSystem()).value

    overlap = 0.01 * PARTICLE_SIZE
    assert criticalTimeStep(False, overlapOfANodeAboveTheBar=overlap) < 0.1 * criticalTimeStep(False)
    assert criticalTimeStep(True, overlapOfANodeAboveTheBar=overlap) > 0.9 * criticalTimeStep(True)


class _SolverRecordingTheInternalForce(NED):
    """``NED``, recording the sum of the internal force of the displacement over the nodes, per spatial component, and
    its largest entry, at every acceptance."""

    def __init__(self, journal: Journal, courantNumber: float):
        super().__init__({}, journal, **{"output-frequency": N_INCREMENTS, "courant-number": courantNumber})
        self.sumsOfTheInternalForce = []
        self.largestInternalForces = []

    def acceptIncrement(self, step, model, timeStep):
        super().acceptIncrement(step, model, timeStep)
        internalForce = np.asarray(self._internalForce)
        self.sumsOfTheInternalForce.append(
            linearMomentum(internalForce, self.system.numbering, self.linearMomentumFields, model)
        )
        displacement = self.system.numbering.idcsOfFieldsInDofVector["displacement"]
        self.largestInternalForces.append(np.max(np.abs(internalForce[displacement])))


def test_a_bar_half_deactivated_balances_its_internal_force_and_keeps_the_shape_of_its_deactivated_particles():
    """The upper half of the stretching bar is deactivated before the step: its particles move with the nodes, without
    a stress, and the lower half pulls on them. The internal force sums to zero over the nodes in every increment (no
    momentum is created), the run is stable, and the deactivated particles keep their shape and their deformation
    gradient while they move."""

    journal = Journal(verbose=False)
    model = _bar(journal, **WITH_MICRO_INERTIA)
    deactivated = _upperHalf(model)
    for particle in deactivated:
        particle.deactivate()
    shapes = [particle.getVertexCoordinates() - particle.getCenterCoordinates() for particle in deactivated]
    centers = [np.array(particle.getCenterCoordinates()) for particle in deactivated]
    deformationGradients = [np.array(particle.getResultArray("deformation gradient")) for particle in deactivated]
    solver = _SolverRecordingTheInternalForce(journal, 0.5)

    _solveBar(model, journal, solver, N_INCREMENTS)

    assert len(solver.sumsOfTheInternalForce) == N_INCREMENTS + 1
    for sumOfTheInternalForce, largest in zip(solver.sumsOfTheInternalForce, solver.largestInternalForces):
        assert np.max(np.abs(sumOfTheInternalForce)) <= 1e-10 * largest
    assert max(solver.largestInternalForces) > 0.0
    assert isStable(model)
    for particle, shape, center, deformationGradient in zip(deactivated, shapes, centers, deformationGradients):
        assert particle.deactivated
        assert np.linalg.norm(particle.getCenterCoordinates() - center) > 0.0
        np.testing.assert_allclose(
            particle.getVertexCoordinates() - particle.getCenterCoordinates(), shape, rtol=0.0, atol=1e-12
        )
        np.testing.assert_array_equal(particle.getResultArray("deformation gradient"), deformationGradient)
