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
#
"""Implicit solvers for particles that store the stress gradient of their stabilization, i.e. NSNI, GE-NSNI and DH-NSNI
(Marmot's page "Naturally Stabilized Nodal Integration"), in a material that yields or softens.

The stabilizing force of these particles contains tangents of the material, which jump between loading and unloading.
Newton's method can then alternate between two states without finding an equilibrium. The solvers of this module solve
an increment in *passes*:

1. The particles hold the tangents of the last accepted state, so that the force is a continuous function of the
   unknowns, and Newton's method iterates until it converges.
2. The particles take the tangents of the state found and hold them, and Newton's method goes on. If the next iterate
   is converged at once, the state is in equilibrium with its own tangents, and the increment is done.
3. Otherwise, this is the first iterate of the next pass.

A state in equilibrium with its own tangents need not exist where a tangent jumps. After ``maxPasses`` passes, the state
is therefore accepted, and reported, if the residual is small against the largest load so far
(``residualToleranceAfterLastPass``); otherwise the increment is cut back.

Newton's method itself is EdelweissFE's, and it does not know about the passes: :class:`SolutionInPasses` only answers
whether an iterate is converged. It is inherited before the solver:

.. code-block:: python

    solver = NISTParallelInPasses(jobInfo, journal, linsolver="pardiso", **meshfreeCriterionOptions)

Particles without a stored stress gradient are solved as the solver solves them without passes.
"""

import numpy as np
from edelweissfe.config.phenomena import getFieldSize
from edelweissfe.solvers.nonlinearimplicitdynamicparallel import NIDParallel
from edelweissfe.solvers.nonlinearimplicitstaticparallel import NISTParallel
from edelweissfe.utils.exceptions import ReachedMaxIterations

#: The property of the particles that hold tangents, and its values: the tangents of the last accepted state, or those
#: of the state evaluated last. The particles release them when the increment is accepted.
HELD_TANGENT = "NSNI held tangent"
OF_ACCEPTED_STATE = 1.0
OF_EVALUATED_STATE = 2.0


class _Passes:
    """The passes of one attempt of an increment.

    Parameters
    ----------
    particles
        The particles that hold tangents.
    maxIter
        The largest number of iterations of a pass.
    P
        The internal forces, which the solver overwrites in every iteration.
    """

    def __init__(self, particles: list, maxIter: int, P: np.ndarray):
        self.particles = particles
        self.maxIter = maxIter
        self.P = P
        #: The number of the current pass, from 1.
        self.number = 1
        #: The iteration of the increment at which the current pass has started.
        self.firstIteration = 0
        #: The number of iterations of the longest pass so far.
        self.iterationsOfLongest = 0
        #: Whether the next iterate is the first one with the tangents of the state that the last pass has found.
        self.tangentsAreRenewed = False

    def holdTangents(self, ofState: float):
        """Let the particles hold the tangents of a state.

        Parameters
        ----------
        ofState
            ``OF_ACCEPTED_STATE`` or ``OF_EVALUATED_STATE``.
        """

        for particle in self.particles:
            particle.setProperty(HELD_TANGENT, ofState)


class SolutionInPasses:
    """The solution in passes (see the module), inherited before an implicit solver of EdelweissFE.

    The limits of Newton's method, e.g. the largest number of iterations, hold for each pass. The number of iterations
    that a step adapts its increments to is that of the longest pass.

    Parameters
    ----------
    jobInfo
        A dictionary containing the job information.
    journal
        The journal instance for logging.
    maxPasses
        The largest number of passes of an increment.
    residualToleranceAfterLastPass
        The largest residual of a field, relative to its largest load so far, with which the state of the last pass is
        accepted.
    **kwargs
        The options of the solver.
    """

    def __init__(self, jobInfo, journal, maxPasses: int = 10, residualToleranceAfterLastPass: float = 0.01, **kwargs):
        if maxPasses < 1:
            raise ValueError("maxPasses must be at least 1")

        super().__init__(jobInfo, journal, **kwargs)

        self.maxPasses = maxPasses
        self.residualToleranceAfterLastPass = residualToleranceAfterLastPass
        #: The largest load of every field in the increments solved so far (see :func:`loadOfField`).
        self.largestLoadOfField = {}
        #: The passes of the increment being solved.
        self._passes = None

    def solveIncrement(
        self, U_n, dU, P, K, stepActions, model, timeStep, prevTimeStep, extrapolation, maxIter, maxGrowingIter
    ):
        """Solve an increment in passes; the parameters and the results are those of the solver
        (:meth:`~edelweissfe.solvers.nonlinearimplicitstatic.NIST.solveIncrement`)."""

        particles = [particle for particle in self.system.particles if HELD_TANGENT in particle.propertyNames]
        passes = self._passes = _Passes(particles, maxIter, P)
        passes.holdTangents(OF_ACCEPTED_STATE)

        # checkConvergence limits the iterations of every pass, so the solver gets a limit that is never reached
        U_np, dU, P, iterations, residualHistory = super().solveIncrement(
            U_n,
            dU,
            P,
            K,
            stepActions,
            model,
            timeStep,
            prevTimeStep,
            extrapolation,
            self.maxPasses * maxIter + 1,
            maxGrowingIter,
        )

        self.largestLoadOfField = self._largestLoadIncluding(P)
        if particles:
            self.journal.message(
                "{:} pass(es), {:} iteration(s) in total".format(passes.number, iterations), self.identification, 2
            )
            iterations = passes.iterationsOfLongest

        return U_np, dU, P, iterations, residualHistory

    def checkConvergence(self, R, ddU, dU, F, FConstraints, iterationCounter, residualHistory):
        """Whether the increment is solved. A converged iterate is not yet the solution, but the end of a pass: the
        tangents are renewed, and the solver goes on. The parameters and the results are those of the solver
        (:meth:`~edelweissfe.solvers.base.nonlinearsolverbase.NonlinearSolverBase.checkConvergence`).

        Raises
        ------
        ReachedMaxIterations
            If the pass has reached its largest number of iterations, or if the last pass leaves too large a residual.
        """

        passes = self._passes
        iterationOfPass = iterationCounter - passes.firstIteration

        converged, nodesWithLargestResidual = super().checkConvergence(
            R, ddU, dU, F, FConstraints, iterationOfPass, residualHistory
        )

        if passes.tangentsAreRenewed:
            passes.tangentsAreRenewed = False
            if converged:
                return True, nodesWithLargestResidual
            if passes.number == self.maxPasses:
                self._checkResidualAfterLastPass(residualHistory)
                return True, nodesWithLargestResidual
            passes.number += 1

        elif converged:
            passes.iterationsOfLongest = max(passes.iterationsOfLongest, iterationOfPass)
            if not passes.particles:
                return True, nodesWithLargestResidual
            passes.holdTangents(OF_EVALUATED_STATE)
            passes.tangentsAreRenewed = True
            passes.firstIteration = iterationCounter
            # the solver counts how often the residual grows in the history: from now on, in the next pass
            for historyOfField in residualHistory.values():
                historyOfField.clear()
            return False, nodesWithLargestResidual

        if iterationOfPass >= passes.maxIter:
            self.printResidualOutlierNodes(nodesWithLargestResidual)
            raise ReachedMaxIterations("Reached max. iterations in pass {:}, cutting back".format(passes.number))

        return False, nodesWithLargestResidual

    def _checkResidualAfterLastPass(self, residualHistory: dict):
        """Decide about the state after the last pass, which is not in equilibrium with its own tangents. It is accepted
        and reported if every field is converged, or leaves a residual of at most ``residualToleranceAfterLastPass``
        times its largest load so far.

        Parameters
        ----------
        residualHistory
            The convergence state of every field, the last one that of this state.

        Raises
        ------
        ReachedMaxIterations
            If the residual is larger.
        """

        largestLoads = self._largestLoadIncluding(self._passes.P)
        for field, historyOfField in residualHistory.items():
            state = historyOfField[-1]
            if state.fluxResidualConverged:
                continue
            tolerated = self.residualToleranceAfterLastPass * largestLoads[field]
            finding = (
                "not in equilibrium with its own tangents after {:} pass(es) ({:}: residual {:.3e}, tolerated "
                "{:.3e})".format(self.maxPasses, field, state.fluxResidual, tolerated)
            )
            if state.fluxResidual > tolerated:
                raise ReachedMaxIterations("State {:}, cutting back".format(finding))
            self.journal.message("State accepted, but {:}".format(finding), self.identification, 1)
            self.incrementStatus["notes"] = "accepted after the last pass"

    def _largestLoadIncluding(self, P: np.ndarray) -> dict[str, float]:
        """The largest load of every field in the increments solved so far and in the current state.

        Parameters
        ----------
        P
            The internal forces of the current state.

        Returns
        -------
        dict[str, float]
            The largest load per field.
        """

        return {
            field: max(
                self.largestLoadOfField.get(field, 0.0),
                loadOfField(P[indices], getFieldSize(field, self.system.model.domainSize)),
            )
            for field, indices in self.system.numbering.idcsOfFieldsInDofVector.items()
        }


def loadOfField(P: np.ndarray, fieldSize: int) -> float:
    """The load that a field carries: half the sum of the magnitudes of the nodal internal forces, in the direction in
    which it is largest. In equilibrium, the internal force is zero at a node without a load or a support, so the sum
    counts what enters the body and what leaves it, whether the load is applied by a force, a displacement or a
    constraint.

    Parameters
    ----------
    P
        The internal forces of the field, node by node.
    fieldSize
        The number of components of the field at a node.

    Returns
    -------
    float
        The load.
    """

    return 0.5 * float(np.abs(np.asarray(P)).reshape(-1, fieldSize).sum(axis=0).max())


class NISTParallelInPasses(SolutionInPasses, NISTParallel):
    """The quasi-static solver ``NISTParallel`` with the solution in passes (:class:`SolutionInPasses`)."""

    identification = "NISTPInPasses"

    #: That of the solver, and the largest load.
    checkpointedState = NISTParallel.checkpointedState | {"largestLoadOfField": dict}


class NIDParallelInPasses(SolutionInPasses, NIDParallel):
    """The implicit dynamic solver ``NIDParallel`` with the solution in passes (:class:`SolutionInPasses`)."""

    identification = "NIDPInPasses"

    #: That of the solver, and the largest load.
    checkpointedState = NIDParallel.checkpointedState | {"largestLoadOfField": dict}
