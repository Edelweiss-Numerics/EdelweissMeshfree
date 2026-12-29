# -*- coding: utf-8 -*-
#  ---------------------------------------------------------------------
#
#  _____    _      _              _
# | ____|__| | ___| |_      _____(_)___ ___
# |  _| / _` |/ _ \ \ \ /\ / / _ \ / __/ __|
# | |__| (_| |  __/ |\ V  V /  __/ \__ \__ \
# |_____\__,_|\___|_| \_/\_/_\___|_|___/___/
# |  \/  | ___  ___| |__  / _|_ __ ___  ___
# | |\/| |/ _ \/ __| '_ \| |_| '__/ _ \/ _ \
# | |  | |  __/\__ \ | | |  _| | |  __/  __/
# |_|  |_|\___||___/_| |_|_| |_|  \___|\___|
#
#
#  Unit of Strength of Materials and Structural Analysis
#  University of Innsbruck,
#
#  Research Group for Computational Mechanics of Materials
#  Institute of Structural Engineering, BOKU University, Vienna
#
#  2023 - today
#
#  Matthias Neuner |  matthias.neuner@boku.ac.at
#  Thomas Mader    |  thomas.mader@bokut.ac.at
#
#  This file is part of EdelweissMeshfree.
"""The solution of an increment in passes (:mod:`edelweissmeshfree.solvers.solutioninpasses`).

The first tests replace Newton's method by a given sequence of residuals, to see what the passes make of it. The others
stretch a small plate of particles until it is damaged. A whole step up to the failure of a strip is the example
``198_nsni_methods_in_softening_test``."""

from types import SimpleNamespace

import numpy as np
import pytest
from edelweissfe.journal.journal import Journal
from edelweissfe.solvers.nonlinearimplicitdynamicparallel import NIDParallel
from edelweissfe.solvers.nonlinearimplicitstaticparallel import NISTParallel
from edelweissfe.steps.adaptivestep import AdaptiveStep
from edelweissfe.steps.stepmanager import StepActionCollection
from edelweissfe.utils.exceptions import ReachedMaxIterations

from edelweissmeshfree.constraints.particlepenaltyweakdirichtlet import (
    ParticlePenaltyWeakDirichlet,
)
from edelweissmeshfree.fieldoutput.fieldoutput import MPMFieldOutputController
from edelweissmeshfree.models.test._particleplate import H, particlePlate
from edelweissmeshfree.solvers.meshfreeconvergencecriterion import (
    jobInfoWithMeshfreeTolerances,
    meshfreeCriterionOptions,
)
from edelweissmeshfree.solvers.solutioninpasses import (
    HELD_TANGENT,
    OF_ACCEPTED_STATE,
    OF_EVALUATED_STATE,
    NIDParallelInPasses,
    NISTParallelInPasses,
    SolutionInPasses,
    loadOfField,
)

DH_NSNI = "GradientEnhancedFiniteStrainSQCNIxDHNSNI/PlaneStrain/Quad"
V_NSNI = "GradientEnhancedFiniteStrainSQCNIxVNSNI/PlaneStrain/Quad"

#: The result to compare: the stress gradient of the stabilization, which contains the tangents.
G = "NSNI stress gradient"


class GivenResiduals:
    """Takes the place of a solver: the residuals of the iterates, from the first correction on, are given. An iterate
    is converged with a residual below one."""

    identification = "GivenResiduals"

    def __init__(self, jobInfo, journal, residuals: list[float]):
        self.journal = journal
        self.residuals = iter(residuals)
        self.incrementStatus = {}
        #: The iteration that the convergence criterion was told, and the length of the history before every check.
        self.checks = []

    def solveIncrement(self, U_n, dU, P, *args):
        maxIter = args[-2]
        history = {"displacement": []}
        for iteration in range(1, maxIter + 1):
            converged, _ = self.checkConvergence(None, None, None, None, None, iteration, history)
            if converged:
                return U_n, dU, P, iteration, history
        raise AssertionError("the limit of the solver itself must not be reached")

    def checkConvergence(self, R, ddU, dU, F, FConstraints, iterationCounter, residualHistory):
        residual = next(self.residuals)
        self.checks.append((iterationCounter, len(residualHistory["displacement"])))
        state = SimpleNamespace(fluxResidual=residual, fluxResidualConverged=residual < 1.0)
        residualHistory["displacement"].append(state)
        return residual < 1.0, {}

    def printResidualOutlierNodes(self, nodes):
        pass


class GivenResidualsInPasses(SolutionInPasses, GivenResiduals):
    """The passes with the given residuals, and one particle that notes which tangents it is to hold."""

    def __init__(self, residuals: list[float], holdsTangents: bool = True, **kwargs):
        super().__init__({}, Journal(verbose=False), residuals=residuals, **kwargs)
        self.held = []
        particle = SimpleNamespace(
            propertyNames=[HELD_TANGENT] if holdsTangents else [],
            setProperty=lambda name, value: self.held.append(value),
        )
        self.system = SimpleNamespace(
            particles=[particle],
            model=SimpleNamespace(domainSize=2),
            numbering=SimpleNamespace(idcsOfFieldsInDofVector={"displacement": slice(None)}),
        )

    def solve(self, maxIter: int = 5, load: float = 100.0) -> int:
        """Solve an increment under a load; the number of iterations it reports."""

        P = np.array([-load, 0.0, load, 0.0])
        return self.solveIncrement(None, None, P, None, None, None, None, None, None, maxIter, 10)[3]


def test_the_passes_end_when_the_state_is_in_equilibrium_with_its_own_tangents():
    solver = GivenResidualsInPasses([9.0, 8.0, 0.1, 5.0, 0.1, 0.2])

    assert solver.solve() == 3  # the iterations of the longest pass
    assert solver.held == [OF_ACCEPTED_STATE, OF_EVALUATED_STATE, OF_EVALUATED_STATE]
    # the iterations, and the history in which the solver counts the growths of the residual, start anew in every pass
    assert solver.checks == [(1, 0), (2, 1), (3, 2), (1, 0), (2, 1), (1, 0)]


def test_the_limit_of_the_iterations_holds_for_a_pass():
    # three iterations in every pass, more than five in total
    assert GivenResidualsInPasses([9.0, 9.0, 0.1] * 3 + [0.1]).solve(maxIter=3) == 3

    with pytest.raises(ReachedMaxIterations, match="pass 2"):
        GivenResidualsInPasses([9.0, 9.0, 0.1] + [9.0] * 3).solve(maxIter=3)


def test_the_last_pass_may_use_all_its_iterations():
    residuals = [9.0, 9.0, 0.1] * 2 + [0.1]
    assert GivenResidualsInPasses(residuals, maxPasses=2).solve(maxIter=3) == 3


def test_the_state_of_the_last_pass_is_accepted_if_its_residual_is_small_against_the_load():
    # the residual alternates between a small one and that of a jump, 2: no state has its own tangents
    jump = [0.1, 2.0] * 3
    solver = GivenResidualsInPasses(jump, maxPasses=3)
    solver.solve(load=250.0)
    assert solver.incrementStatus["notes"] == "accepted after the last pass"

    with pytest.raises(ReachedMaxIterations, match="after 3 pass"):
        GivenResidualsInPasses(jump, maxPasses=3).solve(load=150.0)


def test_the_largest_load_of_the_increments_so_far_counts():
    jump = [0.1, 2.0]
    solver = GivenResidualsInPasses([0.1, 0.1] + jump, maxPasses=1)
    solver.solve(load=250.0)
    solver.solve(load=1.0)
    assert solver.largestLoadOfField == {"displacement": 250.0}


def test_particles_that_hold_no_tangents_are_solved_without_passes():
    solver = GivenResidualsInPasses([9.0, 0.1], holdsTangents=False)
    assert solver.solve() == 2
    assert solver.held == []


def test_no_pass_at_all_is_refused():
    with pytest.raises(ValueError, match="maxPasses must be at least 1"):
        GivenResidualsInPasses([], maxPasses=0)


def test_the_load_of_a_field_is_what_enters_and_leaves_the_body():
    # stretched by 6 in the first direction, held laterally by 1; the node in the middle is in equilibrium
    P = np.array([-2.0, 1.0, -4.0, -1.0, 0.0, 0.0, 6.0, 0.0])
    assert loadOfField(P, 2) == pytest.approx(6.0)
    assert loadOfField(np.zeros(3), 1) == 0.0


def _stretchedPlate(solverType, particleType: str = DH_NSNI, currentTangent: float | None = None, **options):
    """Stretch the plate by 0.12 % in six increments, so that its material is damaged.
    Newton's method converges without passes, too. With a larger stretch, the damage localizes at one of the two ends,
    and which one is a matter of round-off.

    Returns
    -------
    tuple
        The model, the solver, and the messages of the journal.
    """

    model = particlePlate(particleType, 2.5, 3)
    for particle in model.particles.values():
        if particleType == V_NSNI:
            particle.setProperty("NSNI relaxation time", 0.1)
        if currentTangent is not None:
            particle.setProperty("NSNI current tangent", currentTangent)

    for name, displacement in (("left", {0: 0.0, 1: 0.0}), ("right", {0: 1.2e-3 * 8 * H})):
        model.constraints[name] = ParticlePenaltyWeakDirichlet(
            name, model, model.particleSets["b_" + name], "displacement", displacement, 1e6
        )

    messages = []

    class RecordingJournal(Journal):
        def message(self, message, *args, **kwargs):
            messages.append(message)

    journal = RecordingJournal(verbose=False)
    jobInfo = jobInfoWithMeshfreeTolerances(
        fluxResidualTolerance=1e-6, fluxResidualToleranceAlternative=1e-6, relativeFieldCorrectionTolerance=1e-6
    )
    solver = solverType(jobInfo, journal, linsolver="pardiso", **meshfreeCriterionOptions | options)
    AdaptiveStep(
        0,
        model,
        MPMFieldOutputController(model, journal),
        journal,
        jobInfo,
        solver,
        [],
        StepActionCollection(),
        startInc=1 / 6,
        maxInc=1 / 6,
        minInc=1 / 6,
        maxNumInc=10,
        maxIter=60,
    ).solve()
    assert model.time == pytest.approx(1.0)
    return model, solver, messages


def _results(model, name: str) -> np.ndarray:
    """A result of all particles."""

    return np.array([particle.getResultArray(name) for particle in model.particles.values()])


def _difference(a: np.ndarray, b: np.ndarray) -> float:
    """The largest difference, relative to the largest value."""

    return np.abs(a - b).max() / np.abs(b).max()


@pytest.fixture(scope="module")
def solvedInPasses():
    """The plate solved in passes; its damage is not negligible."""

    model, solver, messages = _stretchedPlate(NISTParallelInPasses, maxPasses=30)
    damage = _results(model, "omega").max()
    assert damage > 0.1
    return model, solver, messages


def test_the_state_found_is_the_one_with_the_current_tangents(solvedInPasses):
    model, _, messages = solvedInPasses
    assert [m for m in messages if "pass(es)" in m and not m.startswith("1 pass")], "this plate tests nothing"

    # where Newton's method converges without passes, it finds the same state
    withoutPasses, _, _ = _stretchedPlate(NISTParallel)
    assert _difference(_results(model, G), _results(withoutPasses, G)) < 1e-6


def test_a_single_pass_takes_the_tangents_of_the_last_accepted_state(solvedInPasses):
    onePass, _, messages = _stretchedPlate(NISTParallelInPasses, maxPasses=1, residualToleranceAfterLastPass=1.0)
    assert [m for m in messages if m.startswith("State accepted, but not in equilibrium with its own tangents")]

    lastAccepted, _, _ = _stretchedPlate(NISTParallel, currentTangent=0.0)
    ofLastAccepted = _results(lastAccepted, G)
    assert _difference(_results(onePass, G), ofLastAccepted) < 1e-7
    assert _difference(_results(solvedInPasses[0], G), ofLastAccepted) > 1e-5


def test_v_nsni_is_solved_as_without_passes():
    inPasses, _, messages = _stretchedPlate(NISTParallelInPasses, V_NSNI, currentTangent=0.0)
    withoutPasses, _, _ = _stretchedPlate(NISTParallel, V_NSNI, currentTangent=0.0)
    assert not [m for m in messages if "pass(es)" in m]
    assert _difference(_results(inPasses, G), _results(withoutPasses, G)) < 1e-12


def test_the_dynamic_solver_finds_the_motion_with_the_current_tangents():
    inPasses, _, messages = _stretchedPlate(NIDParallelInPasses, maxPasses=30)
    withoutPasses, _, _ = _stretchedPlate(NIDParallel)
    assert [m for m in messages if "pass(es)" in m and not m.startswith("1 pass")], "this plate tests nothing"
    for result in (G, "velocity", "acceleration"):
        assert _difference(_results(inPasses, result), _results(withoutPasses, result)) < 1e-5, result


def test_the_largest_load_survives_a_restart(solvedInPasses):
    _, solver, _ = solvedInPasses
    resumed = NISTParallelInPasses(jobInfoWithMeshfreeTolerances(), Journal(verbose=False))
    resumed.setRestartData(solver.getRestartData())
    assert resumed.largestLoadOfField == solver.largestLoadOfField
    assert solver.largestLoadOfField["displacement"] > 0.0
