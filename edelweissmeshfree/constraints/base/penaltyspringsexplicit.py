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
    PointsOfManyParticles,
    SpringsOnPointsOfParticle,
    addBoundOfAbsoluteStiffnessOfPointsOfParticle,
    addForcesOfSpringsOnPointsOfParticle,
)
from edelweissmeshfree.particles.base.baseparticle import (
    BaseParticle,
    characteristicLength,
)

#: A gradient of a gap whose norm is not above this, or not a number, has no direction: the point gets no spring.
GRADIENT_WITHOUT_DIRECTION = 1e-14


class PenaltySpringsOnPointsOfParticlesExplicit(MPMExplicitConstraintBase):
    """The penalty contact of points of particles -- their centers, vertices or face centers -- with an obstacle, in an
    explicit analysis. Every point that penetrates the obstacle gets a spring of the penalty stiffness :math:`k`
    (:class:`~edelweissmeshfree.constraints.base.pointsofparticles.SpringsOnPointsOfParticle`): along the unit direction
    :math:`\\boldsymbol{n}_p` of the gradient of its gap :math:`g_p`, the outward normal of the obstacle, with the force
    :math:`f_p = -k\\, g_p > 0`, which pushes the point out. The force (:meth:`computeKernelsExplicit`) and the bound of
    the stiffness for the critical time step (:meth:`addBoundOfAbsoluteStiffnessTimes`) are taken from the same springs
    (:meth:`_springs`), over the next increment with the smallest gap of each point within it
    (:meth:`_gapsOverTheNextIncrement`).

    One constraint holds all particles that meet the obstacle, and evaluates all their points at once: the points, their
    gaps and the gradients of the gaps are arrays with one row per point, those of a particle in consecutive rows
    (:class:`~edelweissmeshfree.constraints.base.pointsofparticles.PointsOfManyParticles`).

    The points, the nodes of the particles' kernel functions and which particles have the obstacle within reach are kept
    current here (:meth:`updateConnectivity`). A derived class is the physics and a constructor: the gaps of the points
    at a time step (:meth:`_gapsOfPoints`), negative where a point penetrates, their gradients
    (:meth:`_gradientsOfTheGaps`), and which points are close enough to the obstacle to take part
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
        (:func:`~edelweissmeshfree.constraints.base.pointsofparticles.pointsOfParticleAtLocation`).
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
        self._points = PointsOfManyParticles(particles, location, faceIDs, vertexIDs)
        if not self._points.particles:
            raise ValueError("Constraint '{:}' has no particles.".format(name))

        #: How close the obstacle must be to a point of each particle for the particle to take part.
        self._reachOfParticle = np.full(len(self._points.particles), np.inf)
        if doProximityCheck:
            sizes = [characteristicLength(particle) for particle in self._points.particles]
            self._reachOfParticle = proximityFactor * np.array(sizes)

        self._takeThePointsWhereTheyAreNow()

    def _takeThePointsWhereTheyAreNow(self):
        """Take the points where the particles have moved them. The interpolation vectors of the points change with them,
        and are evaluated anew when they are needed (:meth:`_interpolationMatrix`)."""

        coordinates = self._points.coordinates()
        #: The coordinates of the points, one row each, and how many of them each particle has.
        self._coordinates = coordinates.reshape((-1, self._fieldSize))
        self._nPointsPerParticle = coordinates.shape[1]
        self._interpolationMatrixOfThePoints = None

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

        self._takeThePointsWhereTheyAreNow()
        hasChanged = self._points.updateNodes()

        # a particle takes part with all its points as soon as one of them is within reach
        reachOfPoint = np.repeat(self._reachOfParticle, self._nPointsPerParticle)
        arePointsWithinReach = self._arePointsWithin(reachOfPoint, self._coordinates, model.time)
        self._isParticleWithinReach = arePointsWithinReach.reshape((len(self._reachOfParticle), -1)).any(axis=1)
        self.withinReach = bool(self._isParticleWithinReach.any())

        if not self.active:
            self.reactionForce = 0.0

        return hasChanged

    @abstractmethod
    def _arePointsWithin(self, distances: np.ndarray, points: np.ndarray, time: float) -> np.ndarray:
        """Whether each point is within a distance of the obstacle.

        Parameters
        ----------
        distances
            The distance for each point; infinite for a point that is always within it.
        points
            The points where they are now, one row each.
        time
            The total time now, for an obstacle that moves.

        Returns
        -------
        np.ndarray
            One truth value per point.
        """

    @abstractmethod
    def _gapsOfPoints(self, points: np.ndarray, timeStep: TimeStep) -> np.ndarray:
        """The gap of each point to the obstacle where it is at the end of a time step: negative where the point
        penetrates.

        Parameters
        ----------
        points
            All points of the constraint, one row each.
        timeStep
            The time step, for an obstacle that moves.

        Returns
        -------
        np.ndarray
            The gaps.
        """

    @abstractmethod
    def _gradientsOfTheGaps(self, points: np.ndarray) -> np.ndarray:
        """The gradient of the gap of each point with respect to its position, which points out of the obstacle.

        Parameters
        ----------
        points
            All points of the constraint, one row each.

        Returns
        -------
        np.ndarray
            The gradients, one row each.
        """

    def _interpolationMatrix(self) -> scipy.sparse.csr_matrix:
        """The interpolation vectors of the points over the nodes of the constraint, one row per point
        (:meth:`~edelweissmeshfree.constraints.base.mpmconstraintbase.MPMConstraintBase.interpolationVectorAtPointOf`).
        They are evaluated once for the configuration of the last :meth:`updateConnectivity`: the solver takes the force
        and, for the critical time step, the stiffness at the same one.

        Returns
        -------
        scipy.sparse.csr_matrix
            The matrix.
        """

        if self._interpolationMatrixOfThePoints is None:
            self._interpolationMatrixOfThePoints = self._points.interpolationMatrix(
                self._coordinates.reshape((-1, self._nPointsPerParticle, self._fieldSize)),
                self.interpolationVectorAtPointOf,
                takesPart=self._isParticleWithinReach,
            )
        return self._interpolationMatrixOfThePoints

    def _gapsOverTheNextIncrement(
        self, points: np.ndarray, timeStep: TimeStep, nextIncrement: NextIncrement
    ) -> np.ndarray:
        """The smallest gap each point may have within the next increment
        (:func:`~edelweissfe.constraints.base.penaltysprings.smallestGapsWithin`). The argument there needs a gap
        affine in the motion, with the normals held, as within an increment: the gap is linearized about where the
        point is now, :math:`g_p + \\nabla g_p \\cdot \\Delta\\boldsymbol{x}_p`, with the motion of the point
        :math:`\\Delta\\boldsymbol{x}_p = \\mathbf{I}_p \\Delta\\boldsymbol{U}` (:meth:`_interpolationMatrix`), and the
        obstacle where it is at the time step of the state. For a plane it is the gap; for a convex obstacle the
        signed distance is convex, its linearization a lower bound of it, and the smallest gap of the linearization a
        lower bound of the smallest one within the increment, also where a straight motion passes the obstacle and the
        true gap is smallest inside the increment.

        Parameters
        ----------
        points
            All points of the constraint now, one row each.
        timeStep
            The time step now.
        nextIncrement
            The next increment the solver may take, restricted to the constraint.

        Returns
        -------
        np.ndarray
            The smallest gaps.
        """

        gradients = self._gradientsOfTheGaps(points)

        def gapsAt(U, dU, timeStep):
            motion = self._interpolationMatrix() @ np.reshape(dU, (-1, self._fieldSize))
            return self._gapsOfPoints(points, timeStep) + rowDot(gradients, motion)

        zero = np.zeros(self.nDof)
        return smallestGapsWithin(nextIncrement, gapsAt, zero, zero, timeStep)

    def _springsAt(self, points: np.ndarray, gaps: np.ndarray) -> SpringsOnPointsOfParticle:
        """The springs of the points at the gaps given: one of the penalty stiffness at every point with a negative gap,
        along the unit direction of the gradient of its gap, with the force :math:`f_p = -k\\, g_p` at that gap. A point
        whose gradient has no direction (its norm below :data:`GRADIENT_WITHOUT_DIRECTION`) gets no spring: no force,
        no reaction and no stiffness.
        With the gaps now, the forces on the points; with the smallest gaps over the next increment, those they could
        reach there -- the bound reads the stiffness only.

        Parameters
        ----------
        points
            All points of the constraint, one row each.
        gaps
            Their gaps.

        Returns
        -------
        SpringsOnPointsOfParticle
            The springs; none if no point penetrates.
        """

        gradients = self._gradientsOfTheGaps(points)
        norms = np.linalg.norm(gradients, axis=1)
        withSpring = np.flatnonzero((gaps < 0.0) & (norms > GRADIENT_WITHOUT_DIRECTION))
        return SpringsOnPointsOfParticle(
            self._interpolationMatrix()[withSpring],
            gradients[withSpring] / norms[withSpring, None],
            -self._penaltyParameter * gaps[withSpring],
            np.full(len(withSpring), self._penaltyParameter),
        )

    def _springs(self, timeStep: TimeStep, nextIncrement: NextIncrement | None = None) -> SpringsOnPointsOfParticle:
        """The penalty springs at the particles' current positions (:meth:`_springsAt`), at the gaps now, or, given the
        next increment, at the smallest gaps within it (:meth:`_gapsOverTheNextIncrement`): what the force and the bound
        of the stiffness are made from. A particle that does not have the obstacle within reach has no springs.

        Parameters
        ----------
        timeStep
            The current time step, for an obstacle that moves.
        nextIncrement
            The next increment, for the bound over it; None for the state now.

        Returns
        -------
        SpringsOnPointsOfParticle
            The springs.
        """

        points = self._coordinates
        if nextIncrement is None:
            gaps = self._gapsOfPoints(points, timeStep)
        else:
            gaps = self._gapsOverTheNextIncrement(points, timeStep, nextIncrement)
        isOutOfReach = np.repeat(~self._isParticleWithinReach, self._nPointsPerParticle)
        gaps[isOutOfReach] = np.inf
        return self._springsAt(points, gaps)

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
        addForcesOfSpringsOnPointsOfParticle(
            P.reshape(-1, self._fieldSize), np.arange(len(self._points.nodes)), springs
        )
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
        by column (see
        :func:`~edelweissmeshfree.constraints.base.pointsofparticles.addBoundOfAbsoluteStiffnessOfPointsOfParticle`),
        over the next increment if it is given: a point that could close within it has its spring.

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

        addBoundOfAbsoluteStiffnessOfPointsOfParticle(
            bound, weights, np.arange(len(self._points.nodes)), self._springs(timeStep, nextIncrement)
        )
