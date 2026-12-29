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
#  This library is free software; you can redistribute it and/or
#  modify it under the terms of the GNU Lesser General Public
#  License as published by the Free Software Foundation; either
#  version 2.1 of the License, or (at your option) any later version.
#
#  The full text of the license can be found in the file LICENSE.md at
#  the top level directory of EdelweissMeshfree.
#  ---------------------------------------------------------------------

"""What the discrete system of a material point or RKPM model is made of: the answer an
:class:`~edelweissmeshfree.models.mpmmodel.MPMModel` gives EdelweissFE's solvers whenever they (re)build their discrete
system, see :meth:`~edelweissmeshfree.models.mpmmodel.MPMModel.buildDiscreteSystem`."""

from collections.abc import Callable

import numpy as np
from edelweissfe.config.phenomena import getInertiaKind
from edelweissfe.models.discretesystem import DiscreteSystem
from edelweissfe.numerics.chunkwiseassembly import assembleChunkByChunk
from edelweissfe.numerics.dofvector import DofVector
from edelweissfe.numerics.parallelizationutilities import (
    floatsOfThisThread,
    forEachSliceInParallel,
)
from edelweissfe.sets.nodeset import NodeSet
from edelweissfe.solvers.base.criticaltimestep import CriticalTimeStepEstimateOfTheDofs
from edelweissfe.timesteppers.timestep import TimeStep

from edelweissmeshfree.numerics.doflocations import MPMDofLocations

#: A lumped coefficient of a node (a mass, a damping) below this fraction of the largest one of its field is zero up to
#: round-off: the particles reach its kernel function only where it vanishes. A solver that divides by it would give the
#: node an acceleration of round-off over round-off.
COEFFICIENT_AT_ROUND_OFF = 1e-12

#: The row sums of the estimate of the critical time step are evaluated in slices of this many degrees of freedom, whose
#: intermediate arrays fit into the cache of a core.
ROWS_PER_SLICE = 16384


class CriticalTimeStepEstimateFromTheFieldMatrix(CriticalTimeStepEstimateOfTheDofs):
    """The estimate of the critical time step of the particles, from the row sums of their mass-scaled stiffness and of
    the damping of their stabilization, per block of fields (see
    :meth:`MPMDiscreteSystem.criticalTimeStepOfEntitiesWithOwnInertia`), in the form the penalty constraints add to.

    **The critical time step of a row.** With any positive weights :math:`\\boldsymbol{v}`, the largest eigenvalue of
    :math:`\\Delta t^2 \\boldsymbol{S} + 2 \\Delta t\\, \\boldsymbol{D}`, with the mass-scaled stiffness
    :math:`\\boldsymbol{S}` and damping :math:`\\boldsymbol{D}`, is at most the largest of :math:`\\Delta t^2 k_i + 2
    \\Delta t\\, d_i`, with :math:`k_i = (|\\boldsymbol{S}|\\boldsymbol{v})_i / v_i` and :math:`d_i =
    (|\\boldsymbol{D}|\\boldsymbol{v})_i / v_i` (Collatz-Wielandt). So the central differences are stable up to the
    smallest solution of :math:`\\Delta t^2 k_i + 2 \\Delta t\\, d_i = 4`,

    .. math::

        \\Delta t = \\min_i \\frac{4}{d_i + \\sqrt{d_i^2 + 4 k_i}} ,

    and forward Euler up to :math:`2 / \\max_i k_i`.

    **The weights.** :math:`v_i = c_{g(i)} w_i`, with the given weights :math:`w_i`, constant per block of fields or
    carried, and one factor per block, the Perron vector :math:`\\boldsymbol{c}` of the field matrix
    :math:`\\boldsymbol{Q}`, the largest weighted row sums per block: it balances the blocks, which differ by orders of
    magnitude, and no row is above :math:`\\rho(\\boldsymbol{Q})` with it. Where several blocks are damped, the field
    matrix depends on the time increment; it is taken at the limit of the stiffness' own Perron vector. Any vector gives
    a lower bound of the critical time step, so this decides how tight it is, not whether it is safe.

    **Penalty constraints.** A penalty constraint acts on one field, and couples it with itself: its row sums
    :math:`r_i` add to the particles' row sums of the stiffness within the field block :math:`g(i)` of the degree of
    freedom :math:`i`. Entry by entry, the absolute value of the particles' and the constraints' stiffness together is
    at most the sum of their absolute values, so the raised rows bound it -- for an unsymmetric tangent as well (theory
    page on the critical time step of EdelweissFE, "The particles: the rows inside their field matrix"). This holds
    under one condition: every constraint couples degrees of freedom of one field of the particles only (a support, a
    contact or a tie of the displacement); a penalty that coupled two fields, e.g. the displacement with the nonlocal
    field, would add to the row sums over another block, which this form does not hold. This is assumed, not checked. A
    constraint that couples particles and finite elements at once is taken with the larger of the elements' bound and
    this one; that this bounds the two together is not proven (same page, "What the estimate does not see").

    With carried weights, a constraint's row :math:`r_i` is to be the row of
    :math:`\\boldsymbol{W}^{-1}|\\boldsymbol{S}^\\mathrm{c}|\\boldsymbol{W}`, :math:`r_i = \\sum_j
    |S^\\mathrm{c}_{ij}|\\, w_j / w_i`, taken with the weights of this estimate (:attr:`weightsOfTheRows`), which the
    solver does. The particles' rows and the constraints' rows are then rows of one matrix,
    :math:`\\boldsymbol{W}^{-1}(|\\boldsymbol{S}| + |\\boldsymbol{S}^\\mathrm{c}|)\\boldsymbol{W}`, which has the
    eigenvalues of :math:`|\\boldsymbol{S}| + |\\boldsymbol{S}^\\mathrm{c}|`: the bound holds for any positive weights,
    on every field, whether a constraint acts on it or not. A degree of freedom outside the particles that a constraint
    couples with them -- of the reference point of a rigid body in contact -- has a weight of its own, which the
    estimate carries along with the block of fields it is coupled with (:meth:`weightsForTheNextEstimate`): with a
    weight of one there, the row of a particle whose weight the power iteration has made small would hold the coupling
    to it divided by that small weight.

    Parameters
    ----------
    stiffnessRows
        The weighted row sums of the stiffness :math:`\\boldsymbol{W}^{-1}|\\boldsymbol{S}|\\boldsymbol{W}` over the
        columns of each block of fields: a list with one vector per block, each with one value per degree of freedom.
    dampingRows
        Those of the damping.
    orderOfGroup
        Whether each block of fields is integrated by central differences ("second") or by forward Euler ("first").
    groupOfDof
        The block of fields of each degree of freedom of the numbering; -1 for one of no block.
    weights
        The weights :math:`w_i`, one per degree of freedom of the numbering.
    blockOfWeight
        With carried weights, the block of fields every weight belongs to: of a degree of freedom of the blocks its own,
        of one outside them that a constraint couples with the particles the block it is coupled with, -1 elsewhere.
        None without carried weights: they are one everywhere.
    """

    def __init__(
        self,
        stiffnessRows: list[np.ndarray],
        dampingRows: list[np.ndarray],
        orderOfGroup: list[str],
        groupOfDof: np.ndarray,
        weights: np.ndarray,
        blockOfWeight: np.ndarray | None,
    ):
        self._stiffnessRows = stiffnessRows
        self._dampingRows = dampingRows
        self._groupOfDof = groupOfDof
        self._weights = weights
        self._blockOfWeight = blockOfWeight
        self._isDamped = any(np.any(rowSums > 0.0) for rowSums in dampingRows)
        #: The schemes: the order, the blocks integrated with it, and their degrees of freedom.
        self._schemes = []
        for order in ("second", "first"):
            groups = [group for group, ofGroup in enumerate(orderOfGroup) if ofGroup == order]
            if groups:
                self._schemes.append((order, groups, np.flatnonzero(np.isin(groupOfDof, groups))))
        self._ofTheSchemes = [self._criticalTimeStepOfTheScheme(*scheme) for scheme in self._schemes]
        #: The last two row sums of the penalty constraints asked for, each with the schemes with them.
        self._ofTheSchemesWithTheLastRowSums = []
        super().__init__(
            value=float(np.min([criticalTimeStep for criticalTimeStep, _ in self._ofTheSchemes], initial=np.inf)),
            dofs=np.flatnonzero(groupOfDof >= 0),
        )

    @property
    def includesADampingOfTheInternalForce(self) -> bool:
        return self._isDamped

    def criticalTimeStep(self, rowSumsOfThePenaltyConstraints: np.ndarray) -> float:
        if not np.any(rowSumsOfThePenaltyConstraints[self.dofs] > 0.0):
            return self.value

        ofTheSchemes = self._ofTheSchemesWith(rowSumsOfThePenaltyConstraints)
        return float(np.min([criticalTimeStep for criticalTimeStep, _ in ofTheSchemes]))

    def _ofTheSchemesWith(self, rowSumsOfThePenaltyConstraints: np.ndarray | None) -> list[tuple[float, np.ndarray]]:
        """The critical time step and the factors of the blocks of every scheme with the row sums of the penalty
        constraints (:meth:`_criticalTimeStepOfTheScheme`); those of the particles alone without row sums. The results
        for the last two row sums asked for are kept, those at the state and those over the next increment: an estimate
        with carried weights is asked for its critical time step with each when it is judged, for the weights it
        leaves, and again when the solver estimates the parts with the penalty constraints.

        Parameters
        ----------
        rowSumsOfThePenaltyConstraints
            The row sums of the penalty constraints, one per degree of freedom of the numbering; None without.

        Returns
        -------
        list[tuple[float, numpy.ndarray]]
            For every scheme, the critical time step and the factor of each of its blocks.
        """

        if rowSumsOfThePenaltyConstraints is None:
            return self._ofTheSchemes
        for rowSums, ofTheSchemes in self._ofTheSchemesWithTheLastRowSums:
            if rowSums is rowSumsOfThePenaltyConstraints:
                return ofTheSchemes
        ofTheSchemes = [
            self._criticalTimeStepOfTheScheme(*scheme, rowSumsOfThePenaltyConstraints) for scheme in self._schemes
        ]
        self._ofTheSchemesWithTheLastRowSums = [
            (rowSumsOfThePenaltyConstraints, ofTheSchemes)
        ] + self._ofTheSchemesWithTheLastRowSums[:1]
        return ofTheSchemes

    @property
    def weightsOfTheRows(self) -> np.ndarray | None:
        return None if self._blockOfWeight is None else self._weights

    def weightsForTheNextEstimate(self, rowSumsOfThePenaltyConstraints: np.ndarray | None) -> np.ndarray:
        """One step of the power iteration of the particles and their penalty constraints together, from the weights
        :math:`v_i = c_{g(i)} w_i` of the estimate: their image under :math:`\\Delta t^2 (|\\boldsymbol{S}| +
        |\\boldsymbol{S}^\\mathrm{c}|) + 2 \\Delta t\\, |\\boldsymbol{D}|` at the critical time step of each scheme
        (under :math:`|\\boldsymbol{S}| + |\\boldsymbol{S}^\\mathrm{c}|` for forward Euler), up to a factor.

        The critical time step is the one with the constraints, and so are the factors of the blocks: it is the matrix
        at this time increment whose largest eigenvalue is at the limit, and whose Perron vector the weights are to
        approach. At the critical time step of the particles alone, the damping would have another share in the image
        than in the bound wherever a constraint sets the critical time step, and the weights would swing from estimate
        to estimate between those of the stiffness and those of the damping.

        The image is scaled block by block of fields, to a largest weight of one in each block, and no weight is kept
        below the machine epsilon of the largest of its block
        (:meth:`MPMDiscreteSystem.criticalTimeStepOfEntitiesWithOwnInertia`, "Weights carried from estimate to
        estimate"). The scale between the blocks is not carried: every estimate balances its blocks anew, by the Perron
        vector of its field matrix. Scaled by scheme instead, the weights of a block that is orders of magnitude below
        another in the Perron vector -- the displacement next to a nonlocal field of little inertia -- would all end at
        the limit of the arithmetic, and lose their shape. A block without an image (no stiffness) keeps weights of one.

        A degree of freedom outside the blocks that a constraint couples with the particles has the image of its row
        of the constraints, scaled with the block it is coupled with; without a row, it keeps its weight.

        Parameters
        ----------
        rowSumsOfThePenaltyConstraints
            The row sums of the penalty constraints, taken with the weights of this estimate; None without constraints.

        Returns
        -------
        numpy.ndarray
            The weights, one per degree of freedom of the numbering; zero where a degree of freedom has none.
        """

        weights = np.where(self._groupOfDof < 0, self._weights, 0.0)
        weights[self._blockOfWeight < 0] = 0.0
        ofTheSchemes = self._ofTheSchemesWith(rowSumsOfThePenaltyConstraints)
        for (order, groups, dofs), (criticalTimeStep, factorOfTheBlocks) in zip(self._schemes, ofTheSchemes):
            rows = np.column_stack([self._stiffnessRows[group][dofs] for group in groups])
            if order == "second" and np.isfinite(criticalTimeStep):
                damping = np.column_stack([self._dampingRows[group][dofs] for group in groups])
                rows = rows + 2.0 / criticalTimeStep * damping
            blockOfRow = np.searchsorted(groups, self._groupOfDof[dofs])
            image = rows @ factorOfTheBlocks
            if rowSumsOfThePenaltyConstraints is not None:
                image += factorOfTheBlocks[blockOfRow] * rowSumsOfThePenaltyConstraints[dofs]
            image *= self._weights[dofs]
            for block, group in enumerate(groups):
                dofsOfTheBlock = dofs[blockOfRow == block]
                imageOfTheBlock = image[blockOfRow == block]
                if rowSumsOfThePenaltyConstraints is not None:
                    coupled = np.flatnonzero(
                        (self._blockOfWeight == group) & (self._groupOfDof < 0) & (rowSumsOfThePenaltyConstraints > 0.0)
                    )
                    dofsOfTheBlock = np.concatenate((dofsOfTheBlock, coupled))
                    imageOfTheBlock = np.concatenate(
                        (
                            imageOfTheBlock,
                            factorOfTheBlocks[block] * self._weights[coupled] * rowSumsOfThePenaltyConstraints[coupled],
                        )
                    )
                largest = np.max(imageOfTheBlock, initial=0.0)
                weights[dofsOfTheBlock] = (
                    1.0 if largest <= 0.0 else np.maximum(imageOfTheBlock / largest, np.finfo(float).eps)
                )
        return weights

    def _criticalTimeStepOfTheScheme(
        self, order: str, groups: list[int], dofs: np.ndarray, penaltyRows: np.ndarray | None = None
    ) -> tuple[float, np.ndarray]:
        """The critical time step of the blocks of fields integrated with one scheme (see the class documentation).
        Every quantity it needs is a largest value over the rows, so the rows are evaluated slice by slice, in parallel.

        Parameters
        ----------
        order
            The order of the scheme.
        groups
            Its blocks of fields.
        dofs
            Their degrees of freedom.
        penaltyRows
            The rows of the penalty constraints, one value per degree of freedom of the numbering; None without them.

        Returns
        -------
        tuple[float, numpy.ndarray]
            The critical time step, infinite without a stiffness and a damping, and the factor of each block.
        """

        def rowsOfSlice(s: slice) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            """The rows of the stiffness and of the damping, one column per block, and the block each row belongs to."""
            dofsOfSlice = dofs[s]
            blockOfRow = np.searchsorted(groups, self._groupOfDof[dofsOfSlice])
            stiffness = np.column_stack([self._stiffnessRows[group][dofsOfSlice] for group in groups])
            damping = np.column_stack([self._dampingRows[group][dofsOfSlice] for group in groups])
            if penaltyRows is not None:
                stiffness[np.arange(len(dofsOfSlice)), blockOfRow] += penaltyRows[dofsOfSlice]
            return stiffness, damping, blockOfRow

        def fieldMatrixOfSlice(s: slice, factorOfTheDamping: float) -> np.ndarray:
            """Q_gf from the rows of one slice: the largest value of the rows of block g in the column of block f."""
            stiffness, damping, blockOfRow = rowsOfSlice(s)
            rows = stiffness + factorOfTheDamping * damping
            return np.array([np.max(rows[blockOfRow == block], axis=0, initial=0.0) for block in range(len(groups))])

        def largestDivisorOfSlice(s: slice, factorOfTheBlocks: np.ndarray) -> float:
            """The limit of a row with the stiffness k and the damping d is a number over a divisor: forward Euler,
            dt = 2 / k; central differences, dt^2 k + 2 dt d = 4, so dt = 4 / (d + sqrt(d^2 + 4 k)). The largest divisor
            of one slice."""
            stiffness, damping, blockOfRow = rowsOfSlice(s)
            k = stiffness @ factorOfTheBlocks / factorOfTheBlocks[blockOfRow]
            if order == "first":
                return np.max(k)
            d = damping @ factorOfTheBlocks / factorOfTheBlocks[blockOfRow]
            return np.max(d + np.sqrt(d**2 + 4.0 * k))

        def perronVectorOfTheFieldMatrix(factorOfTheDamping: float) -> np.ndarray:
            if len(groups) == 1:
                return np.ones(1)
            Q = np.max(
                forEachSliceInParallel(lambda s: fieldMatrixOfSlice(s, factorOfTheDamping), len(dofs), ROWS_PER_SLICE),
                axis=0,
            )
            eigenvalues, eigenvectors = np.linalg.eig(Q)
            perronVector = np.abs(np.real(eigenvectors[:, np.argmax(np.abs(eigenvalues))]))
            return np.maximum(perronVector / np.max(perronVector), np.finfo(float).eps)

        def criticalTimeStepWith(factorOfTheBlocks: np.ndarray) -> float:
            """The smallest limit of all rows."""
            divisor = np.max(
                forEachSliceInParallel(lambda s: largestDivisorOfSlice(s, factorOfTheBlocks), len(dofs), ROWS_PER_SLICE)
            )
            if divisor == 0.0:
                return np.inf
            return (2.0 if order == "first" else 4.0) / divisor  # a row that is not a number stays one

        factorOfTheBlocks = perronVectorOfTheFieldMatrix(0.0)
        criticalTimeStep = criticalTimeStepWith(factorOfTheBlocks)
        if order == "second" and len(groups) > 1 and np.isfinite(criticalTimeStep) and self._isDamped:
            # the damping changes the balance of the blocks: that of dt^2 S + 2 dt D, here divided by dt^2, at this limit
            atTheLimit = perronVectorOfTheFieldMatrix(2.0 / criticalTimeStep)
            refined = criticalTimeStepWith(atTheLimit)
            if refined > criticalTimeStep:
                return refined, atTheLimit
        return criticalTimeStep, factorOfTheBlocks


class MPMDiscreteSystem(DiscreteSystem):
    """The discrete system of a meshfree model, on its active domain: the background cells that hold
    material points, the nodes these cells and the particles' kernel functions reach, and the finite elements with
    their nodes.

    Two kinds of nodes take part. The nodes of finite elements (and of cell elements) carry their total solution from
    increment to increment, as in a finite element model. The nodes of the grid and of the kernel functions do not: the
    material point method and RKPM are incremental on the current configuration -- the cells are reset after every
    increment, and the kernel functions move with their particles, while the state lives in the material points and
    particles. Their nodal values are the coefficients of one increment: every increment starts them at zero, so that
    their solution ``U`` is zero, and their increment ``dU`` is their meaningful nodal value.

    The model's node fields are read and written straight, by node: read on the nodes that carry an entry (see
    :meth:`readEntryOfNodeField`), written on the nodes of the active domain from the vectors of the discrete system,
    zero on all other nodes (see :meth:`writeEntryOfNodeField`).

    Parameters
    ----------
    model
        The model.
    locations
        The locations of the entities in the numbering of the degrees of freedom of the active domain; the finite
        elements, the active cells (those that hold material points, sorted by their number), the cell elements and the
        particles, in the order in which the solver computes them, are the elements of the discrete system.
    nodesWithPersistentFieldValues
        The nodes that carry their total solution from increment to increment: those of the finite elements and of
        the cell elements.
    nodesWithVolatileFieldValues
        The nodes of the active cells and of the particles' kernel functions.
    modelForLinearSolver
        The model reduced to its active domain, for the linear solver.
    """

    def __init__(
        self,
        model,
        locations: MPMDofLocations,
        nodesWithPersistentFieldValues: NodeSet,
        nodesWithVolatileFieldValues: NodeSet,
        modelForLinearSolver,
    ):
        super().__init__(model, locations)
        #: The nodes that carry their total solution from increment to increment.
        self.nodesWithPersistentFieldValues = nodesWithPersistentFieldValues
        #: The nodes of the active domain whose degrees of freedom are the coefficients of one increment: those of
        #: the grid and of the kernel functions that no finite element or cell element shares.
        self.incrementalNodes = NodeSet(
            "incremental nodes of the active domain",
            [node for node in nodesWithVolatileFieldValues if node not in nodesWithPersistentFieldValues],
        )
        #: The nodes of the active domain, on which the discrete system writes the model's node fields.
        self.activeNodes = NodeSet(
            "nodes of the active domain",
            sorted(set(nodesWithPersistentFieldValues) | set(nodesWithVolatileFieldValues), key=lambda n: n.label),
        )
        self.modelForLinearSolver = modelForLinearSolver
        #: The material points of the model, a list the solver hands out in chunks.
        self.materialPoints = list(model.materialPoints.values())

    @property
    def activeCells(self) -> list:
        """The cells that hold material points, sorted by their number, i.e. the cells of the locations."""

        return self.locations.cells

    @property
    def particles(self) -> list:
        """The particles of the model, a list the solver hands out in chunks, i.e. the particles of the locations."""

        return self.locations.particles

    @property
    def entitiesWithOwnInertia(self) -> list:
        """The particles: they carry their state, and with it their inertia, and their kernel functions move with them;
        see :attr:`~edelweissfe.models.discretesystem.DiscreteSystem.entitiesWithOwnInertia`.

        Returns
        -------
        list
            The particles.
        """

        return self.particles

    def advanceEntitiesWithOwnInertia(
        self, dU: DofVector, timeStep: TimeStep, forEachChunk: Callable[[list, Callable], list]
    ):
        """Every particle takes the increment of the nodes of the kernel functions it was assigned at the start of the
        increment (``updatePhysicsExplicit``), and moves; see
        :meth:`~edelweissfe.models.discretesystem.DiscreteSystem.advanceEntitiesWithOwnInertia`. The particles are
        independent of each other, so they are advanced in the solver's loop over chunks.

        Parameters
        ----------
        dU
            The increment of the solution.
        timeStep
            The increment.
        forEachChunk
            The solver's loop over chunks of independent entities.
        """

        def advance(particles):
            # what all threads share is taken once per chunk, not once per particle: see the page "Parallelization" of
            # the documentation of EdelweissFE, "What all threads share"
            increment = dU.view(np.ndarray)
            time, dT = floatsOfThisThread(timeStep.totalTime, timeStep.timeIncrement)
            for particle, dofs in zip(particles, self.locations.ofEntities(particles)):
                particle.updatePhysicsExplicit(increment[dofs], time, dT)

        forEachChunk(self.particles, advance)

    def assembleInternalForceOfEntitiesWithOwnInertia(
        self, forEachChunk: Callable[[list, Callable], list]
    ) -> DofVector | None:
        """The internal force of the particles at the state they accepted (``computePhysicsKernelsExplicit``), at the
        nodes of their current kernel functions; see
        :meth:`~edelweissfe.models.discretesystem.DiscreteSystem.assembleInternalForceOfEntitiesWithOwnInertia`.
        It is summed chunk by chunk (:func:`~edelweissfe.numerics.chunkwiseassembly.assembleChunkByChunk`).

        Parameters
        ----------
        forEachChunk
            The solver's loop over chunks of independent entities.

        Returns
        -------
        DofVector | None
            The internal force; None if the model has no particles.
        """

        if not self.particles:
            return None

        def computeInternalForce(particlesOfChunk):
            for particle, _, (internalForce,) in particlesOfChunk:
                particle.computePhysicsKernelsExplicit(internalForce)

        (internalForce,) = assembleChunkByChunk(self.particles, self.locations, 1, computeInternalForce, forEachChunk)
        return internalForce

    def assembleLumpedMomentumOfEntitiesWithOwnInertia(
        self, forEachChunk: Callable[[list, Callable], list]
    ) -> DofVector | None:
        """The lumped momentum of the particles (``computeLumpedMomentum``) at the nodes of their current kernel
        functions; see
        :meth:`~edelweissfe.models.discretesystem.DiscreteSystem.assembleLumpedMomentumOfEntitiesWithOwnInertia`.

        Parameters
        ----------
        forEachChunk
            The solver's loop over chunks of independent entities.

        Returns
        -------
        DofVector | None
            The lumped momentum; None if the model has no particles.
        """

        if not self.particles:
            return None

        def computeMomentum(particlesOfChunk):
            for particle, _, (momentum,) in particlesOfChunk:
                particle.computeLumpedMomentum(momentum)

        (momentum,) = assembleChunkByChunk(self.particles, self.locations, 1, computeMomentum, forEachChunk)
        return momentum

    @property
    def cellsInterpolatingToMaterialPoints(self) -> list:
        """The active cells and the cell elements, which interpolate the solution to the material points they hold."""

        return [*self.locations.cells, *self.locations.cellElements]

    def _newLocations(self) -> MPMDofLocations:
        """The new locations of :meth:`~edelweissfe.models.discretesystem.DiscreteSystem.withNewLocations` after a
        change of the connectivity that leaves the active nodes as they are (the model reports
        :attr:`~edelweissfe.models.change.Change.LOCATIONS`, see
        :meth:`~edelweissmeshfree.models.mpmmodel.MPMModel.updateConnectivity`): the particles whose kernel functions
        changed, and the active constraints, are located anew. The numbering of the nodes stands, so that is what
        rebuilding would give, at a fraction of its cost.

        Returns
        -------
        MPMDofLocations
            The new locations.
        """

        return self.locations.withNewLocationsOf(
            self.model.activeConstraints(),
            [
                particle
                for particleManager in self.model.particleManagers
                for particle in particleManager.particlesWithChangedKernelFunctions
            ],
        )

    def readEntryOfNodeField(self, dofVector: DofVector, nodeField, entry: str):
        """Read one entry of one node field of the model into a vector of the discrete system, by node; every read of
        :meth:`~edelweissfe.models.discretesystem.DiscreteSystem.readStateFromModel` goes through here.
        The solution ``U`` is read at the nodes that carry their total solution (those of finite elements and cell
        elements): the incremental nodes start every increment at zero. The velocity ``V`` and the acceleration ``A``
        are read at every node of the active domain: they are carried by node from one discrete system to the next, so
        that a node keeps them when the active domain changes around it, and a node that has just become active is at
        rest.

        Parameters
        ----------
        dofVector
            The vector of the discrete system, zero, overwritten on the degrees of freedom of the field.
        nodeField
            The node field of the model.
        entry
            The entry.
        """

        nodes = self.nodesWithPersistentFieldValues if entry == "U" else self.activeNodes
        if nodes:
            self.numbering.writeNodeFieldToDofVector(dofVector, nodeField, entry, nodes)

    def zeroIncrementalCoefficients(self, U: DofVector):
        """Set the degrees of freedom of the incremental nodes (:attr:`incrementalNodes`) to zero in the solution
        vector of a converged increment: their solution is the coefficients of one increment, and the next increment
        starts them at zero.

        Parameters
        ----------
        U
            The solution vector of the converged increment, modified in place.
        """

        for fieldName in self.numbering.fields:
            indices, _ = self.numbering.locateFieldOnNodeSet(fieldName, self.incrementalNodes)
            U[indices] = 0.0

    def writeEntryOfNodeField(self, dofVector: DofVector, nodeField, entry: str):
        """Write a vector of the discrete system to one entry of one node field of the model, by node: on the nodes of
        the active domain, and zero on all other nodes of the model.

        Parameters
        ----------
        dofVector
            The vector of the discrete system.
        nodeField
            The node field of the model.
        entry
            The entry.
        """

        nodeField[entry][:] = 0.0
        self.numbering.writeDofVectorToNodeField(dofVector, nodeField, entry, self.activeNodes)

    @property
    def elementsWithNodalInertia(self) -> list:
        """The finite elements, whose inertia, damping and critical time step a solver assembles element by
        element, at the nodes. The cells, the cell elements and the particles contribute nothing there: the particles
        carry the state, and with it the inertia, which they integrate themselves, or which a solver lumps to the nodes
        of their kernel functions (see :meth:`assembleLumpedMassOfEntitiesWithOwnInertia`).

        Returns
        -------
        list
            The finite elements, in the order in which the solver computes them.
        """

        return self.locations.finiteElements

    def dofsWithNodalInertia(self, fieldNames: list) -> np.ndarray:
        """The degrees of freedom of the given fields whose inertia is that of the nodes: those of the nodes that carry
        their total solution, i.e. of the finite elements and of the cell elements. Only the finite elements assemble
        a mass there (:attr:`elementsWithNodalInertia`). The nodes of the kernel functions are left out: the particles
        carry the state, and with it the inertia, which they integrate themselves, or which a solver lumps to these
        nodes (see :meth:`assembleLumpedMassOfEntitiesWithOwnInertia`).

        Parameters
        ----------
        fieldNames
            The names of the fields.

        Returns
        -------
        np.ndarray
            The indices of the degrees of freedom in the vectors of the discrete system, sorted.
        """

        isWithNodalInertia = np.zeros(self.numbering.nDof, dtype=bool)
        if self.nodesWithPersistentFieldValues:
            for fieldName in fieldNames:
                indices, _ = self.numbering.locateFieldOnNodeSet(fieldName, self.nodesWithPersistentFieldValues)
                isWithNodalInertia[indices] = True

        return np.flatnonzero(isWithNodalInertia)

    def assembleLumpedMassOfEntitiesWithOwnInertia(
        self, forEachChunk: Callable[[list, Callable], list]
    ) -> DofVector | None:
        """The lumped mass of the particles at the nodes of their current kernel functions,
        :math:`m_A = \\sum_p \\rho_0\\, V_{0,p}\\, T_A(\\boldsymbol{x}_p)`, as each particle reports it
        (``computeLumpedInertia``), summed over the particles; see
        :meth:`~edelweissfe.models.discretesystem.DiscreteSystem.assembleLumpedMassOfEntitiesWithOwnInertia`. The one
        assembly of this mass: the explicit dynamic solver ``NED`` divides by it, the implicit dynamic solver adds it to
        the mass of the nodes when it integrates the particles' inertia there.

        A node carries inertia if its mass is positive beyond round-off, more than
        :data:`~edelweissmeshfree.models.mpmdiscretesystem.COEFFICIENT_AT_ROUND_OFF` of the largest one of its field;
        every other node gets zero, the mass of a node without inertia, which both solvers take as such. A nonlocal
        field gets zero as well at a node that only deactivated particles reach: ``NED`` then does not integrate it
        there (:mod:`~edelweissmeshfree.particles.deactivation`).

        Parameters
        ----------
        forEachChunk
            The solver's loop over chunks of independent entities: the particles are evaluated and summed in it.

        Returns
        -------
        DofVector | None
            The lumped mass, one value per degree of freedom; None if the model has no particles.
        """

        def computeMass(particlesOfChunk):
            for particle, _, (mass,) in particlesOfChunk:
                particle.computeLumpedInertia(mass)

        coefficients = self._assembleLumpedCoefficientsOfParticles(1, computeMass, forEachChunk)
        return None if coefficients is None else coefficients[0]

    def assembleLumpedMassAndDampingOfEntitiesWithOwnInertia(
        self, forEachChunk: Callable[[list, Callable], list]
    ) -> tuple[DofVector, DofVector] | None:
        """The lumped mass (:meth:`assembleLumpedMassOfEntitiesWithOwnInertia`) and the lumped damping of the particles
        at the nodes of their current kernel functions, in one loop over the particles; see
        :meth:`~edelweissfe.models.discretesystem.DiscreteSystem.assembleLumpedMassAndDampingOfEntitiesWithOwnInertia`.
        Each particle reports its damping (``computeLumpedDamping``), e.g. :math:`\\eta\\, V_{0,p}\\,
        T_A(\\boldsymbol{x}_p)` on a nonlocal field with the nonlocal viscosity :math:`\\eta`. Zero up to round-off is
        zero, and so is the damping of a nonlocal field at a node that only deactivated particles reach, both as for the
        mass.

        Parameters
        ----------
        forEachChunk
            The solver's loop over chunks of independent entities.

        Returns
        -------
        tuple[DofVector, DofVector] | None
            The lumped mass and the lumped damping, one value per degree of freedom; None if the model has no particles.
        """

        def computeMassAndDamping(particlesOfChunk):
            for particle, _, (mass, damping) in particlesOfChunk:
                particle.computeLumpedInertia(mass)
                particle.computeLumpedDamping(damping)

        coefficients = self._assembleLumpedCoefficientsOfParticles(2, computeMassAndDamping, forEachChunk)
        return None if coefficients is None else tuple(coefficients)

    def _assembleLumpedCoefficientsOfParticles(
        self, nCoefficients: int, computeCoefficients: Callable, forEachChunk: Callable[[list, Callable], list]
    ) -> list[DofVector] | None:
        """Assemble lumped coefficients of the particles (their mass, their damping), chunk by chunk
        (:func:`~edelweissfe.numerics.chunkwiseassembly.assembleChunkByChunk`). A coefficient of a node at or below
        :data:`~edelweissmeshfree.models.mpmdiscretesystem.COEFFICIENT_AT_ROUND_OFF` of the largest one of its field is
        zero: field by field, since the coefficients of two fields (a mass and a micro-inertia) are of other units. So
        is one of a nonlocal field at a node that only deactivated particles reach (:meth:`_dofsHeldByDeactivation`).

        Parameters
        ----------
        nCoefficients
            The number of coefficients.
        computeCoefficients
            The loop over the particles of one chunk, in which each adds its coefficients; see
            :func:`~edelweissfe.numerics.chunkwiseassembly.assembleChunkByChunk`.
        forEachChunk
            The solver's loop over chunks of independent entities.

        Returns
        -------
        list[DofVector] | None
            The lumped coefficients, each one value per degree of freedom; None if the model has no particles.
        """

        if not self.particles:
            return None

        coefficients = assembleChunkByChunk(
            self.particles, self.locations, nCoefficients, computeCoefficients, forEachChunk
        )
        heldDofs = self._dofsHeldByDeactivation(forEachChunk)

        for coefficient in coefficients:
            values = coefficient.asPlainArray()
            for indices in self.numbering.idcsOfFieldsInDofVector.values():
                ofTheField = values[indices]
                if ofTheField.size:
                    ofTheField[ofTheField <= COEFFICIENT_AT_ROUND_OFF * np.max(ofTheField)] = 0.0
                    values[indices] = ofTheField
            values[heldDofs] = 0.0

        return coefficients

    def _dofsHeldByDeactivation(self, forEachChunk: Callable[[list, Callable], list]) -> np.ndarray:
        """The degrees of freedom of the nonlocal fields at the nodes that only deactivated particles reach, where
        ``NED`` does not integrate the field: without an inertia and a damping, a degree of freedom has no increment.

        A deactivated particle stays in the averaging of its nonlocal fields for the active particles around it. No
        active particle reads the field at a node that only deactivated particles reach. Such a node can have a
        stiffness of the averaging but hardly any inertia and damping, and would then set the critical time step of the
        whole model. The nodes are found anew for every assembly: the field is integrated again where an active particle
        reaches the node. The motion of the deactivated particles is not affected: they have no stiffness of it.
        A finite element whose nonlocal field is tied to deactivated particles is tied to the value the field had when
        its nodes were held. A field that no active particle has is not held: ``NED`` refuses a field without any
        inertia or damping.

        Held is every field that is not a motion (:func:`~edelweissfe.config.phenomena.getInertiaKind`): with the
        particles there are, these are the nonlocal fields. A particle with a field that is transported through
        deactivated particles as well, e.g. a temperature, would need a rule of its own.

        Parameters
        ----------
        forEachChunk
            The solver's loop over chunks of independent entities.

        Returns
        -------
        np.ndarray
            True for every such degree of freedom, a vector of the numbering.
        """

        held = np.zeros(self.numbering.nDof, dtype=bool)

        def isAnyDeactivated(particlesOfChunk) -> bool:
            return any(particle.deactivated for particle in particlesOfChunk)

        if not any(forEachChunk(self.particles, isAnyDeactivated)):
            return held

        reachedByActiveParticles = np.zeros(self.numbering.nDof, dtype=bool)

        def markTheNodesOfActiveParticles(particlesOfChunk):
            # The particles of two chunks can share a node: both write the same value, in any order. One assignment per
            # chunk, not one per particle: each counts a reference to the array all threads share (see "What all threads
            # share" on the page "Parallelization" of EdelweissFE).
            active = [particle for particle in particlesOfChunk if not particle.deactivated]
            if active:
                reachedByActiveParticles[np.concatenate(self.locations.ofEntities(active))] = True

        forEachChunk(self.particles, markTheNodesOfActiveParticles)

        for field, indices in self.numbering.idcsOfFieldsInDofVector.items():
            isNonlocal = getInertiaKind(field) == "non-mechanical"
            if isNonlocal and reachedByActiveParticles[indices].any():
                held[indices] = ~reachedByActiveParticles[indices]
        return held

    def criticalTimeStepOfEntitiesWithOwnInertia(
        self,
        lumpedMass: DofVector,
        lumpedDamping: DofVector,
        forEachChunk: Callable[[list, Callable], list],
        weightsOfTheEstimate: np.ndarray | None = None,
    ) -> CriticalTimeStepEstimateFromTheFieldMatrix | None:
        """An estimate of the critical time step of ``NED``'s explicit scheme for the particles, a lower bound of it, from
        their stiffness at the current state and the assembled lumped mass and damping; ``NED`` decides when it is taken
        anew (:class:`~edelweissfe.solvers.base.criticaltimestep.CriticalTimeStepOfEntitiesWithOwnInertia`). No stiffness is assembled: every particle bounds
        the row sums of the absolute value of its own (``addBoundOfAbsoluteStiffnessTimes``), at a cost
        proportional to its nodes.

        It is a property of the ASSEMBLED system: a particle's own bound, :math:`\\lambda_\\mathrm{max}(\\boldsymbol{M}_p^{-1}
        \\boldsymbol{K}_p)` as for a finite element, is unbounded, because a particle's stiffness couples nodes at which
        its own lumped mass vanishes (the mass is taken at its centre, its smoothed gradients at its faces).

        **What is bounded.** The degrees of freedom with an inertia are integrated by central differences:
        :math:`\\boldsymbol{M}\\ddot{\\boldsymbol{u}} + \\boldsymbol{C}\\dot{\\boldsymbol{u}} + \\boldsymbol{K}
        \\boldsymbol{u} = \\boldsymbol{0}` is stable for :math:`\\Delta t \\le 2/\\omega_\\mathrm{max}`, with
        :math:`\\omega_\\mathrm{max}^2` the largest eigenvalue of :math:`\\boldsymbol{M}^{-1}\\boldsymbol{K}`. The damping
        :math:`\\boldsymbol{C}` does not lower this limit, since ``NED`` takes it with the mean of the velocities
        before and after the update. The stabilization of V-NSNI particles is a damping as well, but one inside their
        internal force, :math:`\\boldsymbol{D}\\dot{\\boldsymbol{u}}`, formed from the velocity of the increment just
        taken. With it, the scheme is stable for :math:`\\lambda_\\mathrm{max}(\\boldsymbol{M}^{-1} (\\Delta t^2
        \\boldsymbol{K} + 2 \\Delta t\\, \\boldsymbol{D})) \\le 4`. Every particle bounds its stiffness and this
        damping separately, so the limit is solved for the time increment instead of assuming one
        (:class:`CriticalTimeStepEstimateFromTheFieldMatrix`); what is said of :math:`\\boldsymbol{K}` below is done
        with :math:`\\boldsymbol{D}` alike. The degrees of freedom without inertia but with a
        damping (a first-order nonlocal field) are integrated by forward Euler, stable for :math:`\\Delta t \\le
        2/\\lambda_\\mathrm{max}(\\boldsymbol{C}^{-1}\\boldsymbol{K})`. The coupling between the two sets is not
        included.

        **Why the absolute value of the unsymmetric tangent.** The tangent of gradient-enhanced particles is
        unsymmetric, and its coupling blocks differ by orders of magnitude once scaled by the masses: the stress depends
        on the nonlocal field as strongly as on the strain (on a boundary of GM7, through the over-nonlocal strain), the
        nonlocal field depends on the strain with a factor of one, and the micro-inertia of the nonlocal field is far
        below the mass. An eigenvalue :math:`\\lambda` of the coupled system sees the geometric mean of the two coupling
        blocks, the symmetric part of the tangent their arithmetic mean: a bound of the symmetric part follows the large
        block alone and falls far below the critical time step whenever a particle loads a boundary. Instead, every
        eigenvalue, real or complex, satisfies :math:`|\\lambda| \\le \\rho(|\\boldsymbol{S}|)`, the spectral radius of
        the absolute value of :math:`\\boldsymbol{S} = \\boldsymbol{D}\\boldsymbol{K}\\boldsymbol{D}` (similar to
        :math:`\\boldsymbol{M}^{-1}\\boldsymbol{K}`, with :math:`\\boldsymbol{D} = \\boldsymbol{M}^{-1/2}`, or
        :math:`\\boldsymbol{C}^{-1/2}` on the first-order set). :math:`|\\boldsymbol{K}|` is accumulated particle by
        particle, which bounds the absolute value of the sum.

        **The bound of** :math:`\\rho(|\\boldsymbol{S}|)` **from one pass over the particles.** The Collatz-Wielandt
        bound :math:`\\rho(|\\boldsymbol{S}|) \\le \\max_i (|\\boldsymbol{S}|\\boldsymbol{w})_i / w_i` holds for every
        positive :math:`\\boldsymbol{w}`; the weights are taken constant on each field: :math:`\\boldsymbol{w} =
        \\sum_f c_f \\boldsymbol{1}_f`. The particles give upper bounds :math:`\\hat{Z}_{if} \\ge Z_{if}` of the row
        sums of :math:`|\\boldsymbol{S}|` over the columns of each field, :math:`Z_{if} = \\sum_{j \\in f} |S_{ij}|`
        (each particle its share, ``addBoundOfAbsoluteStiffnessTimes`` with the weights :math:`\\boldsymbol{D}` on
        the columns of the field), and with them the field matrix :math:`Q_{gf} = \\max_{i \\in g} \\hat{Z}_{if}`, the
        largest row sum of the block of fields :math:`g, f`. With
        :math:`\\boldsymbol{c}` the Perron vector of :math:`\\boldsymbol{Q}`, every row :math:`i` of field :math:`g`
        gives :math:`(|\\boldsymbol{S}|\\boldsymbol{w})_i \\le (\\boldsymbol{Q}\\boldsymbol{c})_g = \\rho(\\boldsymbol{Q})
        w_i`, so :math:`\\rho(|\\boldsymbol{S}|) \\le \\rho(\\boldsymbol{Q})`: the Gershgorin bound per block of fields,
        coupled by the largest eigenvalue of the small field matrix, which takes the geometric mean of the coupling
        blocks. With a single field it is the Gershgorin bound.

        **Weights carried from estimate to estimate** (``weightsOfTheEstimate``, ``NED``'s
        ``carry-critical-time-step-weights``). The weights constant per field are the start of the power iteration
        towards the Perron vector of :math:`|\\boldsymbol{S}|`, where the Collatz-Wielandt bound is exact. Weights
        :math:`\\boldsymbol{w}` carried from the last estimate take the place of the ones in the same pass: the columns
        of field :math:`f` are the weights on its degrees of freedom, which gives :math:`\\hat{Z}_{if} \\ge
        \\sum_{j \\in f} |S_{ij}| w_j`, and :math:`Q_{gf} = \\max_{i \\in g} \\hat{Z}_{if} / w_i` is the field matrix
        of :math:`\\boldsymbol{W}^{-1}|\\boldsymbol{S}|\\boldsymbol{W}`, which has the eigenvalues of
        :math:`|\\boldsymbol{S}|`, so again :math:`\\rho(|\\boldsymbol{S}|) \\le \\rho(\\boldsymbol{Q})`. The pass
        costs as much as without carried weights: the same columns, other values. With :math:`\\boldsymbol{c}` the
        Perron vector of :math:`\\boldsymbol{Q}`, the weights :math:`v_i = c_g w_i` of the rows of field :math:`g`
        give :math:`\\hat{\\boldsymbol{a}} = \\sum_f c_f \\hat{\\boldsymbol{Z}}_f \\ge
        |\\boldsymbol{S}|\\boldsymbol{v}` and the Collatz-Wielandt bound :math:`\\max_i \\hat{a}_i / v_i`, which is
        never above :math:`\\rho(\\boldsymbol{Q})`, since every row gives :math:`\\hat{a}_i / v_i \\le
        (\\boldsymbol{Q}\\boldsymbol{c})_g / c_g`. Both hold for every positive :math:`\\boldsymbol{w}`, whatever
        state it was refined at: the weights carried need not fit the stiffness of now to bound it, only to bound it
        tightly. At the start, with the weights constant per field, the estimate is never below the one without
        carried weights. The weights for the next estimate are :math:`\\hat{\\boldsymbol{a}}`, scaled to a largest
        weight of one per block of fields: one step of the power iteration per estimate, which tightens the estimate
        towards :math:`\\rho(|\\boldsymbol{S}|)` over a few estimates as long as the stiffness changes slowly from
        estimate to estimate.

        Where the stiffness changes faster than the weights follow, an estimate with carried weights can be below the
        one with weights constant per field. ``NED`` starts the weights anew (all zero) whenever an estimate with them
        is below the estimate they started from
        (:class:`~edelweissfe.solvers.base.criticaltimestep.CriticalTimeStepOfEntitiesWithOwnInertia`), so that an
        increment that is lowered only never falls below the smallest estimate with weights constant per field of the
        step (followed, it can fall below the one of the same configuration, down to the one the weights started
        from). Taking the smaller of the two estimates in every estimate instead would take the columns with weights
        constant per field as well, which cost about as much again as those of the carried weights. A degree of
        freedom without a weight -- one that has no inertia or damping at the last estimate -- starts at the largest
        weight of its block of fields, the weight every degree of freedom of the block has at the start
        (:meth:`_weightsOfThisEstimate`).

        The penalty constraints take part in the power iteration. The solver takes their rows with the weights of the
        estimate, :math:`r_i = \\sum_j |S^\\mathrm{c}_{ij}|\\, w_j / w_i`, and the weights the estimate leaves are the
        image of the weights under :math:`|\\boldsymbol{S}| + |\\boldsymbol{S}^\\mathrm{c}|`, :math:`\\hat{a}_i + v_i
        r_i` (:class:`CriticalTimeStepEstimateFromTheFieldMatrix`, "Penalty constraints", and its
        ``weightsForTheNextEstimate``). So the weights are carried on every field, also on one a contact or a support
        acts on, where the particles that set the critical time step often are.

        The power iteration shrinks the weights of the degrees of freedom far from the stiffest ones by a factor per
        estimate, without limit: within a few dozen estimates they fall below what a double resolves next to the
        largest weight, and a degree of freedom whose stiffness then changes, e.g. as a particle reaches another kernel
        function, is weighted by round-off, which raises the bound far above the one without weights until the
        iteration has grown the weight back. So no weight is kept below the machine epsilon of the largest one of its
        block of fields (``weightsForTheNextEstimate`` of the estimate, which scales the weights block by block: the
        scale between the blocks is the Perron vector of the field matrix, taken anew by every estimate): a weight
        below it adds nothing to a sum with the largest, so the limit
        removes only what the arithmetic cannot carry anyway, and every degree of freedom stays weighted, so that a
        change of its stiffness is followed within one estimate. Any larger limit (a hundredth of the largest weight,
        say) bounds the particles of a running analysis as tightly, the machine epsilon is the smallest that can be
        kept.

        **The row sums without the stiffness.** A particle's stiffness has as many blocks as the square of its nodes, but
        it sees the nodal increments only through the increment it interpolates at its evaluation point (value,
        gradient and, if stabilized, second gradient): the rows of node :math:`A` are linear in the shape functions of
        the other node :math:`B`, with factors of node :math:`A` alone. Marmot sums :math:`w_B |K_{Ai,Bk}|` over
        :math:`B` from a few weighted moments of the shape functions, exactly for the value and by the Cauchy-Schwarz
        inequality over the nodes for the gradients, which keeps their directions (2/sqrt(3) of the exact sum for
        gradients spread evenly in 3D, exact for parallel ones). Every inequality bounds from above, so the estimate
        stays a lower bound of the critical time step.

        The estimate is returned with the row sums of every degree of freedom, to which the row sums of penalty
        constraints add (:class:`CriticalTimeStepEstimateFromTheFieldMatrix`).

        Parameters
        ----------
        lumpedMass
            The lumped mass of the particles at their current configuration
            (:meth:`assembleLumpedMassAndDampingOfEntitiesWithOwnInertia`), which the solver has just assembled.
        lumpedDamping
            Their lumped damping, likewise.
        forEachChunk
            The solver's loop over chunks of independent entities.
        weightsOfTheEstimate
            The weights the last estimate left (``weightsForTheNextEstimate`` of
            :class:`CriticalTimeStepEstimateFromTheFieldMatrix`), a vector of the numbering, zero where a degree of
            freedom has none yet (all zero: the start, with the weights constant per field). None for the estimate with
            the weights constant per field alone.

        Returns
        -------
        CriticalTimeStepEstimateFromTheFieldMatrix | None
            The estimate; its ``value`` is the critical time step, not scaled by a courant number. None if the model
            has no particles.
        """

        if not self.particles:
            return None

        M = np.asarray(lumpedMass)
        C = np.asarray(lumpedDamping)

        secondOrder = M > 0.0
        firstOrder = ~secondOrder & (C > 0.0)
        nDof = len(M)
        scaling = np.zeros(nDof)
        scaling[secondOrder] = 1.0 / np.sqrt(M[secondOrder])
        scaling[firstOrder] = 1.0 / np.sqrt(C[firstOrder])

        # The blocks of the field matrix: a field's degrees of freedom of each order (a field is one or the other).
        groupOfDof = np.full(nDof, -1)
        orderOfGroup = []
        for indices in self.numbering.idcsOfFieldsInDofVector.values():
            groupOfDofOfTheField = groupOfDof[indices]  # a view: the degrees of freedom of a field are consecutive
            for order, ofTheOrder in (("second", secondOrder), ("first", firstOrder)):
                inGroup = ofTheOrder[indices]
                if inGroup.any():
                    groupOfDofOfTheField[inGroup] = len(orderOfGroup)
                    orderOfGroup.append(order)
        nGroups = len(orderOfGroup)
        if weightsOfTheEstimate is None:
            blockOfWeight, weights = None, np.ones(nDof)
        else:
            blockOfWeight = self._blockOfEveryWeight(groupOfDof)
            weights = self._weightsOfThisEstimate(weightsOfTheEstimate, blockOfWeight, nGroups)

        # Z_if >= sum_{j in f} |S_ij| w_j, assembled column by column. Row f of this array holds the scaled weights of
        # the degrees of freedom of block f, and zeros elsewhere. Marmot expects column-major arrays: the transpose of a
        # row-major array is one, without a copy.
        scaledWeights = scaling * weights
        scaledWeightsOfTheColumns = np.array(
            [np.where(groupOfDof == group, scaledWeights, 0.0) for group in range(nGroups)]
        ).reshape((nGroups, nDof))

        # the row sums of the stiffness over the blocks of fields, then those of the damping
        def addAbsoluteStiffnessRowSums(particlesOfChunk):
            columns = scaledWeightsOfTheColumns.view()  # an array of this thread on the memory all threads share
            for particle, dofs, rowSumsOfParticle in particlesOfChunk:
                particle.addBoundOfAbsoluteStiffnessTimes(
                    columns.take(dofs, axis=1).T, rowSumsOfParticle[:nGroups].T, rowSumsOfParticle[nGroups:].T
                )

        rowSums = assembleChunkByChunk(
            self.particles, self.locations, 2 * nGroups, addAbsoluteStiffnessRowSums, forEachChunk
        )
        # the row sums of the weighted matrix W^-1 |S| W
        scalingPerWeight = scaling / weights
        weightedRowSums = [vector.asPlainArray() * scalingPerWeight for vector in rowSums]

        return CriticalTimeStepEstimateFromTheFieldMatrix(
            weightedRowSums[:nGroups],
            weightedRowSums[nGroups:],
            orderOfGroup,
            groupOfDof,
            weights,
            blockOfWeight,
        )

    def _blockOfEveryWeight(self, groupOfDof: np.ndarray) -> np.ndarray:
        """The block of fields every carried weight belongs to: of a degree of freedom of the blocks its own; of a
        degree of freedom outside them that a constraint of the discrete system couples with the particles -- of the
        reference point of a rigid body in contact with them -- the block it is coupled with (the first one, if a
        constraint reaches several): its weight is scaled with that block
        (:class:`CriticalTimeStepEstimateFromTheFieldMatrix`).

        Parameters
        ----------
        groupOfDof
            The block of fields of every degree of freedom, -1 for one in none.

        Returns
        -------
        numpy.ndarray
            The block of every weight, a vector of the numbering; -1 where a degree of freedom has no weight.
        """

        blockOfWeight = groupOfDof.copy()
        for constraint in self.constraints:
            dofs = np.asarray(self.locations[constraint])
            blocks = groupOfDof[dofs]
            ofTheBlocks = blocks >= 0
            if ofTheBlocks.any() and not ofTheBlocks.all():
                blockOfWeight[dofs[~ofTheBlocks]] = np.min(blocks[ofTheBlocks])
        return blockOfWeight

    @staticmethod
    def _weightsOfThisEstimate(weightsOfTheEstimate: np.ndarray, blockOfWeight: np.ndarray, nGroups: int) -> np.ndarray:
        """The weights an estimate of the critical time step with carried weights takes, on every degree of freedom:
        those the last estimate left, where it left one, and the largest weight of its block of fields where it left
        none (a degree of freedom without inertia or damping at the last estimate, or one outside the blocks that a
        constraint couples with the particles only now). One everywhere -- constant per field -- at their start (all
        zero), and if a block of fields has none (see :meth:`criticalTimeStepOfEntitiesWithOwnInertia`, "Weights
        carried from estimate to estimate").

        Parameters
        ----------
        weightsOfTheEstimate
            The weights the last estimate left, a vector of the numbering.
        blockOfWeight
            The block of fields every weight belongs to (:meth:`_blockOfEveryWeight`), -1 for a degree of freedom
            without a weight.
        nGroups
            The number of blocks of fields.

        Returns
        -------
        numpy.ndarray
            The weights, positive, a vector of the numbering.
        """

        weights = np.ones(len(blockOfWeight))
        for group in range(nGroups):
            ofTheGroup = blockOfWeight == group
            carried = weightsOfTheEstimate[ofTheGroup]
            if not np.any(carried > 0.0):
                return np.ones(len(blockOfWeight))
            weights[ofTheGroup] = np.where(carried > 0.0, carried, np.max(carried))
        return weights

    def carriersOfTheMotion(self) -> set[str]:
        """Where the model holds the motion of its particles; see
        :meth:`~edelweissfe.models.discretesystem.DiscreteSystem.carriersOfTheMotion`.
        ``"entities"`` if a particle that integrates its inertia (one with Newmark parameters) carries a velocity or an
        acceleration in its state, ``"nodes"`` if an incremental node of the active domain carries one in the entries
        ``V`` and ``A`` of the model's node fields.

        The implicit dynamic solver keeps the motion in the particles with ``inertia=entities``, at the nodes
        with ``inertia=nodes``. The explicit dynamic solver ``NED`` keeps it in both: the velocity of the nodes is its
        state, and every particle takes its own from them as it advances.

        Returns
        -------
        set[str]
            ``"entities"``, ``"nodes"``, both or none.
        """

        carriers = set()

        if any(
            np.any(particle.getResultArray("velocity")) or np.any(particle.getResultArray("acceleration"))
            for particle in self.particles
            if "newmark-beta beta" in particle.propertyNames
        ):
            carriers.add("entities")

        if self.incrementalNodes:
            rate = self.locations.constructDofVector()
            for fieldName in self.numbering.fields:
                for entry in ("V", "A"):
                    rate[:] = 0.0
                    self.numbering.writeNodeFieldToDofVector(
                        rate, self.model.nodeFields[fieldName], entry, self.incrementalNodes
                    )
                    if np.any(rate):
                        carriers.add("nodes")
                        return carriers

        return carriers

    def updateMaterialPoints(self, dU: DofVector, timeStep: TimeStep, forEachChunk: Callable[[list, Callable], list]):
        """Update the material points with the trial solution increment, before the solver computes the cells, which
        integrate them: the material points return to their converged state, every active cell (and cell element)
        interpolates the solution increment to the material points it holds, and the material points evaluate their
        material. Each of the three is a loop over independent entities -- a material point lies in one cell -- in the
        solver's loop over chunks, on its threads for a parallel solver.

        Parameters
        ----------
        dU
            The trial solution increment.
        timeStep
            The time step.
        forEachChunk
            The solver's loop over chunks of independent entities, see
            :meth:`~edelweissfe.solvers.base.nonlinearsolverbase.NonlinearSolverBase.forEachChunk`.
        """

        time = timeStep.totalTime
        dT = timeStep.timeIncrement

        def prepare(materialPoints):
            for materialPoint in materialPoints:
                materialPoint.prepareYourself(time, dT)

        def interpolate(cells):
            for cell in cells:
                cell.interpolateFieldsToMaterialPoints(dU[cell])

        def compute(materialPoints):
            for materialPoint in materialPoints:
                materialPoint.computeYourself(time, dT)

        forEachChunk(self.materialPoints, prepare)
        forEachChunk(self.cellsInterpolatingToMaterialPoints, interpolate)
        forEachChunk(self.materialPoints, compute)
