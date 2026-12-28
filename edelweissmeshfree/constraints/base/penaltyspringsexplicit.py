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
"""The penalty contact of points of particles with an obstacle, in an explicit analysis: the force, the bound of the
stiffness for the critical time step and the gaps over the next increment, the points and the connectivity, written
once; a derived class gives the physics, the gap of a point, its gradient and the reach of the obstacle."""

from abc import abstractmethod
from collections.abc import Iterable

import numpy as np
import scipy.sparse
from edelweissfe.config.phenomena import getFieldSize
from edelweissfe.constraints.base.penaltysprings import smallestGapsWithin
from edelweissfe.solvers.base.criticaltimestep import NextIncrement
from edelweissfe.timesteppers.timestep import TimeStep
from edelweissfe.utils.facetcontactgeometry import rowDot
from edelweissfe.variables.scalarvariable import ScalarVariable

from edelweissmeshfree.constraints.base.mpmexplicitconstraintbase import (
    MPMExplicitConstraintBase,
)
from edelweissmeshfree.constraints.base.pointsofparticles import (
    PointsOfParticles,
    SpringsOnPoints,
)
from edelweissmeshfree.particles.base.baseparticle import (
    BaseParticle,
    characteristicLength,
)

#: A gradient of a gap whose norm is not above this, or not a number, has no direction: the point gets no spring.
GRADIENT_WITHOUT_DIRECTION = 1e-14


class PenaltySpringsOnPointsOfParticlesExplicit(MPMExplicitConstraintBase):
    """The penalty contact of particles with an obstacle, in an explicit analysis, at points of the particles: their
    centers, vertices or face centers. A point with the gap :math:`g_p < 0` has penetrated the obstacle. A spring of the
    penalty stiffness :math:`k` then pushes it out with the force :math:`f_p = -k\\, g_p`, along the outward normal
    :math:`\\boldsymbol{n}_p` of the obstacle, the unit direction of the gradient of the gap.

    The springs also limit the time step: an explicit analysis is stable only for time increments below about
    :math:`2/\\omega_\\mathrm{max}`, and a stiff spring raises the largest frequency :math:`\\omega_\\mathrm{max}`. So the
    solver asks for the force (:meth:`computeKernelsExplicit`) and for a bound of the stiffness
    (:meth:`addBoundOfAbsoluteStiffnessTimes`). Both are taken from the same springs (:meth:`_springs`).

    One constraint holds all particles that meet the obstacle, and evaluates their points at once: every quantity of the
    points is an array with one row per point. A derived class is the physics: the gaps of points
    (:meth:`_gapsOfPoints`), their gradients (:meth:`_gradientsOfTheGaps`), and which points are close to the obstacle
    (:meth:`_arePointsWithin`); its constructor sets what the obstacle needs and calls this one.

    Parameters
    ----------
    name
        The name of the constraint.
    particles
        The particles whose points the springs act on.
    model
        The model.
    location
        Where on every particle the points are: ``"center"``, ``"face"`` (the centers of the faces ``faceIDs``) or
        ``"vertex"`` (the vertices ``vertexIDs``).
    faceIDs
        The faces, one or a list, if ``location`` is ``"face"``.
    vertexIDs
        The vertices, one or a list, if ``location`` is ``"vertex"``.
    penaltyParameter
        The penalty stiffness :math:`k` of every spring.
    doProximityCheck
        Whether a particle takes part only while the obstacle is within its reach; without the check, it always does.
    proximityFactor
        The reach of a particle, in multiples of the edge of a cube of its undeformed volume.
    interpolationLinearizedAboutCenter
        The vector of a point: the shape functions at it, N (False), or the particle's interpolation linearized about
        its center, G (True); see
        :meth:`~edelweissmeshfree.constraints.base.mpmconstraintbase.MPMConstraintBase.interpolationVectorAtPointOf`.

    Raises
    ------
    ValueError
        If there are no particles, if ``location`` is none of the three, or if its points are not named by at least one valid ID
        (:func:`~edelweissmeshfree.constraints.base.pointsofparticles.pointsAtLocation`).
    """

    #: Carries nothing from one increment to the next.
    checkpointedState = {}

    def __init__(
        self,
        name: str,
        particles: Iterable[BaseParticle],
        model,
        location: str,
        faceIDs: list[int] | int | None,
        vertexIDs: list[int] | int | None,
        penaltyParameter: float,
        doProximityCheck: bool,
        proximityFactor: float,
        interpolationLinearizedAboutCenter: bool,
    ):
        self._name = name
        self.interpolationLinearizedAboutCenter = interpolationLinearizedAboutCenter
        self._field = "displacement"
        #: The size of the field the springs act on, the displacement.
        self._fieldSize = getFieldSize(self._field, model.domainSize)
        #: The penalty stiffness :math:`k` of every spring.
        self._penaltyParameter = penaltyParameter
        #: The sum of the forces of the springs in the last evaluation, :math:`\\sum_p f_p`.
        self.reactionForce = 0.0

        #: The points of the particles the springs act on, and the nodes they reach.
        self._points = PointsOfParticles(particles, model.domainSize, location, faceIDs, vertexIDs)
        if not self._points.particles:
            raise ValueError("Constraint '{:}' has no particles.".format(name))

        #: How close the obstacle must be to a point of each particle for the particle to take part.
        self._reachOfParticle = np.full(len(self._points.particles), np.inf)
        if doProximityCheck:
            sizes = [characteristicLength(particle) for particle in self._points.particles]
            self._reachOfParticle = proximityFactor * np.array(sizes)

        #: The numbers of the points of the particles that have the obstacle within reach: the others get no spring.
        self._pointsWithinReach = np.empty(0, dtype=np.intp)

        self._updateCoordinates()

    def _updateCoordinates(self):
        """Take the points where the particles have moved them. The interpolation vectors of the points change with them,
        and are evaluated anew when they are needed (:meth:`_interpolationsOf`)."""

        #: The coordinates of the points, one row each.
        self._coordinates = self._points.coordinates()
        #: The points whose interpolation vectors have been evaluated where they are now, and the vectors.
        self._evaluatedPoints, self._interpolations = np.empty(0, dtype=np.intp), None

    @property
    def name(self) -> str:
        return self._name

    @property
    def nodes(self) -> list:
        return self._points.nodes

    @property
    def fields(self) -> list:
        return [[self._field]] * len(self._points.nodes)

    @property
    def nDof(self) -> int:
        return len(self._points.nodes) * self._fieldSize

    @property
    def scalarVariables(self) -> list:
        return []

    def getNumberOfAdditionalNeededScalarVariables(self) -> int:
        return 0

    def assignAdditionalScalarVariables(self, scalarVariables: list[ScalarVariable]):
        pass

    def updateConnectivity(self, model) -> bool:
        """Take the points where the particles have moved them, collect the nodes of the particles' kernel functions, and
        decide which particles have the obstacle within reach (:meth:`_arePointsWithin`); the constraint takes part if
        one has.

        Parameters
        ----------
        model
            The model, at the time the particles have moved to.

        Returns
        -------
        bool
            True if the nodes of the particles' kernel functions changed.
        """

        self._updateCoordinates()
        hasChanged = self._points.updateNodes()

        # a particle takes part with all its points as soon as one of them is within reach
        nPointsPerParticle = self._points.nPointsPerParticle
        isWithinReach = self._arePointsWithin(np.repeat(self._reachOfParticle, nPointsPerParticle), model.time)
        isParticleWithinReach = isWithinReach.reshape((-1, nPointsPerParticle)).any(axis=1)
        self._pointsWithinReach = np.flatnonzero(np.repeat(isParticleWithinReach, nPointsPerParticle))
        self.withinReach = len(self._pointsWithinReach) > 0

        if not self.active:
            self.reactionForce = 0.0

        return hasChanged

    @abstractmethod
    def _arePointsWithin(self, distances: np.ndarray, time: float) -> np.ndarray:
        """Whether each point, where it is now (:attr:`_coordinates`), is within a distance of the obstacle.

        Parameters
        ----------
        distances
            The distance for each point of the constraint; infinite for a point that is always within it.
        time
            The total time now, for an obstacle that moves.

        Returns
        -------
        np.ndarray
            One truth value per point.
        """

    @abstractmethod
    def _gapsOfPoints(self, points: np.ndarray, timeStep: TimeStep) -> np.ndarray:
        """The gaps of some of the points, where they are now, to the obstacle where it is at the end of a time step:
        negative where a point penetrates.

        Parameters
        ----------
        points
            The numbers of these points, i.e. their rows in :attr:`_coordinates`.
        timeStep
            The time step, for an obstacle that moves.

        Returns
        -------
        np.ndarray
            The gaps, one per point of ``points``.
        """

    @abstractmethod
    def _gradientsOfTheGaps(self, points: np.ndarray) -> np.ndarray:
        """The gradients of the gaps of some of the points with respect to their positions, which point out of the
        obstacle.

        Parameters
        ----------
        points
            The numbers of these points, i.e. their rows in :attr:`_coordinates`.

        Returns
        -------
        np.ndarray
            The gradients, ``len(points) x fieldSize``.
        """

    def _interpolationsOf(self, points: np.ndarray) -> scipy.sparse.csr_matrix:
        """The interpolation vectors of some of the points over the nodes of the constraint, one row per point
        (:meth:`~edelweissmeshfree.constraints.base.mpmconstraintbase.MPMConstraintBase.interpolationVectorAtPointOf`).
        They are kept until the points move: the solver takes the force and, for the critical time step, the stiffness
        at the same configuration.

        Parameters
        ----------
        points
            The numbers of these points, ascending.

        Returns
        -------
        scipy.sparse.csr_matrix
            The matrix :math:`I_{pB}`.
        """

        if self._interpolations is None or not np.all(np.isin(points, self._evaluatedPoints)):
            self._evaluatedPoints = points
            self._interpolations = self._points.interpolationMatrix(
                points, self._coordinates, self.interpolationVectorAtPointOf
            )
        return self._interpolations[np.searchsorted(self._evaluatedPoints, points)]

    def _smallestGapsWithin(self, nextIncrement: NextIncrement, points: np.ndarray, timeStep: TimeStep) -> np.ndarray:
        """The smallest gap of each point within the next increment, so that a point that closes during it already counts
        in the bound of the stiffness (:func:`~edelweissfe.constraints.base.penaltysprings.smallestGapsWithin`). The gap
        is linearized at the position now, :math:`g_p + \\nabla g_p \\cdot \\Delta\\boldsymbol{x}_p`, with the motion of
        the point :math:`\\Delta\\boldsymbol{x}_p = \\sum_B I_{pB}\\, \\Delta\\boldsymbol{U}_B`. For a plane this is exact;
        for a convex obstacle the linearization is never larger than the gap, so the bound is on the safe side.

        Parameters
        ----------
        nextIncrement
            The next increment the solver may take, restricted to the constraint.
        points
            The numbers of the points.
        timeStep
            The time step now.

        Returns
        -------
        np.ndarray
            The smallest gaps, one per point of ``points``.
        """

        interpolations, gradients = self._interpolationsOf(points), self._gradientsOfTheGaps(points)

        def gapsAt(U, dU, timeStep):
            motion = interpolations @ np.reshape(dU, (-1, self._fieldSize))
            return self._gapsOfPoints(points, timeStep) + rowDot(gradients, motion)

        # the gaps are measured from the positions now, so the solution and the increment to start from are zero
        zero = np.zeros(self.nDof)
        return smallestGapsWithin(nextIncrement, gapsAt, zero, zero, timeStep)

    def _springs(self, timeStep: TimeStep, nextIncrement: NextIncrement | None = None) -> SpringsOnPoints:
        """The penalty springs, what the force and the bound of the stiffness are made from: one at every point within
        reach whose gap is negative, now or, given the next increment, at some time within it. A point whose gradient has
        no direction (its norm not above :data:`GRADIENT_WITHOUT_DIRECTION`) gets no spring: no force, no reaction and no
        stiffness.

        Parameters
        ----------
        timeStep
            The current time step, for an obstacle that moves.
        nextIncrement
            The next increment, for the bound over it; None for the state now.

        Returns
        -------
        SpringsOnPoints
            The springs, with the forces :math:`f_p = -k\\, g_p` at these gaps; none if no point penetrates.
        """

        points = self._pointsWithinReach
        if nextIncrement is None:
            gaps = self._gapsOfPoints(points, timeStep)
        else:
            gaps = self._smallestGapsWithin(nextIncrement, points, timeStep)

        points, gaps = points[gaps < 0.0], gaps[gaps < 0.0]
        gradients = self._gradientsOfTheGaps(points)
        norms = np.linalg.norm(gradients, axis=1)
        hasDirection = norms > GRADIENT_WITHOUT_DIRECTION
        return SpringsOnPoints(
            self._interpolationsOf(points[hasDirection]),
            gradients[hasDirection] / norms[hasDirection, None],
            -self._penaltyParameter * gaps[hasDirection],
            np.full(np.count_nonzero(hasDirection), self._penaltyParameter),
        )

    def computeKernelsExplicit(self, U_np: np.ndarray, dU: np.ndarray, P: np.ndarray, timeStep: TimeStep):
        """Add the residual contribution of the penalty forces: the negative of the forces with which the obstacle pushes
        the points of the particles out, at their current positions (:meth:`_springs`); :attr:`reactionForce` is their sum.

        Parameters
        ----------
        U_np
            The current solution; unused, the points are where the particles are now.
        dU
            The solution increment; unused.
        P
            The residual contribution to augment.
        timeStep
            The current time step.
        """

        springs = self._springs(timeStep)
        springs.addForcesTo(P)
        self.reactionForce = springs.forces.sum()

    def addBoundOfAbsoluteStiffnessTimes(
        self,
        U_np: np.ndarray,
        dU: np.ndarray,
        weights: np.ndarray,
        bound: np.ndarray,
        timeStep: TimeStep,
        nextIncrement: NextIncrement | None = None,
    ):
        """Add the row sums of the absolute value of the stiffness of the penalty springs (:meth:`_springs`), weighted
        by column
        (:meth:`~edelweissmeshfree.constraints.base.pointsofparticles.SpringsOnPoints.addBoundOfAbsoluteStiffnessTo`), over the next increment if it is given: a point that could close within it has its spring.

        Parameters
        ----------
        U_np
            The current solution; unused.
        dU
            The solution increment; unused.
        weights
            The weight of each column.
        bound
            The row sums to augment.
        timeStep
            The current time step.
        nextIncrement
            The next increment the solver may take; None to bound the state now alone.
        """

        self._springs(timeStep, nextIncrement).addBoundOfAbsoluteStiffnessTo(bound, weights)
