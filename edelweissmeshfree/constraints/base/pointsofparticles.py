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
"""What every constraint on points of particles needs besides its own physics: the points, where the nodes of its
particles sit in its block, and how a force on a point of a particle reaches those nodes.

The points a user names on a particle are its center, the centers of its faces or its vertices
(:func:`pointsOfParticleAtLocation`). A constraint that measures a point of a particle -- the center of a face held by
a support, a vertex in contact -- acts on the nodes of the particle's kernel functions, which change as the particle
moves. Its block holds each of these nodes once (:func:`locateTheNodesOfParticles`). A force on the point reaches the
nodes with the vector the constraint chose for the point (:func:`addForcesOnPointsOfParticle`;
:meth:`~edelweissmeshfree.constraints.base.mpmconstraintbase.MPMConstraintBase.interpolationVectorAtPointOf`): the
shape functions at the point, or the particle's interpolation linearized about its center, with which it moves the
point, the transpose of the point's motion, so that a penalty on the point has a symmetric stiffness and does no work
over a closed cycle. The explicit solver bounds that stiffness for its critical time step
(:func:`addBoundOfAbsoluteStiffnessOfPointsOfParticle`, the one bound of penalty springs of EdelweissFE,
:mod:`edelweissfe.constraints.base.penaltysprings`). A penalty constraint gives its springs on the points of a particle
as :class:`SpringsOnPointsOfParticle`, from one method for its force and its bound, so that the two cannot drift
apart.

**One constraint for many particles.** A boundary may hold thousands of particles. One constraint for all of them
evaluates its springs at once, with arrays that have one row per point, instead of particle by particle in a loop:
:class:`PointsOfManyParticles` knows the points of all particles, the nodes they reach, and the matrix with the vectors
of the points. The springs are then those of points of one particle that reaches all nodes of the constraint. The contact
with an obstacle in an explicit analysis
(:class:`~edelweissmeshfree.constraints.base.penaltyspringsexplicit.PenaltySpringsOnPointsOfParticlesExplicit`) and the
support (:class:`~edelweissmeshfree.constraints.particlepenaltyweakdirichtlet.ParticlePenaltyWeakDirichlet`) are built
on it.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from numbers import Integral

import numpy as np
import scipy.sparse
from edelweissfe.constraints.base.penaltysprings import (
    SpringGradientOnSharedNodes,
    addBoundOfAbsoluteStiffnessOfSprings,
)
from edelweissfe.numerics.parallelizationutilities import mapChunksInParallel
from edelweissfe.surfaces.entitybasedsurface import EntityBasedSurface

from edelweissmeshfree.particles.base.baseparticle import BaseParticle


def pointsOfParticleAtLocation(
    particle: BaseParticle,
    location: str,
    faceIDs: int | list[int] | None = None,
    vertexIDs: int | list[int] | None = None,
) -> list[np.ndarray]:
    """The points of a particle a constraint acts on, where the particle is now: its center, the centers of some of its
    faces, or some of its vertices.

    Parameters
    ----------
    particle
        The particle.
    location
        ``"center"``, ``"face"`` (the centers of the faces ``faceIDs``) or ``"vertex"`` (the vertices ``vertexIDs``).
    faceIDs
        The faces, one or a list, if ``location`` is ``"face"``, numbered from 1 as the particle numbers them (the
        Abaqus convention); not used otherwise.
    vertexIDs
        The indices of the vertices, one or a list, if ``location`` is ``"vertex"``; not used otherwise.

    Returns
    -------
    list[numpy.ndarray]
        The coordinates of each point. They may be views of the coordinates the particle holds, which move with it.

    Raises
    ------
    ValueError
        If ``location`` is none of the three, or if its points are not named by at least one valid ID.
    """

    if location == "center":
        return [particle.getCenterCoordinates()]

    if location == "face":
        faceIDs = [faceIDs] if isinstance(faceIDs, Integral) else faceIDs
        if (
            faceIDs is None
            or len(faceIDs) == 0
            or not all(isinstance(faceID, Integral) and faceID >= 1 for faceID in faceIDs)
        ):
            raise ValueError("The location 'face' needs faceIDs, one face ID (from 1) or a list that is not empty.")
        return [particle.getFaceCoordinates(faceID) for faceID in faceIDs]

    if location == "vertex":
        vertexIDs = [vertexIDs] if isinstance(vertexIDs, Integral) else vertexIDs
        if (
            vertexIDs is None
            or len(vertexIDs) == 0
            or not all(isinstance(vertexID, Integral) for vertexID in vertexIDs)
        ):
            raise ValueError(
                "The location 'vertex' needs vertexIDs, one vertex index or a list of vertex indices that is not empty."
            )
        vertices = particle.getVertexCoordinates()
        return [vertices[vertexID] for vertexID in vertexIDs]

    raise ValueError("The location on a particle must be 'center', 'face' or 'vertex', not {!r}.".format(location))


def locateTheNodesOfParticles(kernelFunctionsOfParticles: Iterable[list], localIndexOfNode: dict) -> list[np.ndarray]:
    """Locate the nodes of the kernel functions of particles in the block of a constraint: a node not located yet is
    added to ``localIndexOfNode`` at the next index, in the order in which the particles name their kernel functions;
    a node shared by several particles is located once.

    Parameters
    ----------
    kernelFunctionsOfParticles
        The kernel functions of each particle.
    localIndexOfNode
        Where each node located so far sits in the block of the constraint; extended here. The keys, in their order,
        are the nodes of the constraint.

    Returns
    -------
    list[numpy.ndarray]
        Per particle, where the nodes of its kernel functions sit in the block, in the order of its kernel functions.
    """

    # indices also for a particle without kernel functions: an empty array without a type would be one of floats
    return [
        np.array(
            [localIndexOfNode.setdefault(kernelFunction.node, len(localIndexOfNode)) for kernelFunction in kfs],
            dtype=np.intp,
        )
        for kfs in kernelFunctionsOfParticles
    ]


def particlesPerLocation(
    particleCollection: Iterable[BaseParticle] | EntityBasedSurface,
    location: str,
    faceIDs: int | list[int] | None,
) -> dict[str, tuple[list[BaseParticle], str, int | list[int] | None]]:
    """Sort a collection of particles by where on them a boundary acts, since all particles of one constraint have their
    points at the same location: a surface by its faces, each at the centers of this face; any other collection as a
    whole, at the location given.

    Parameters
    ----------
    particleCollection
        The particles, or a surface of them.
    location
        The location on every particle, if the collection is not a surface.
    faceIDs
        The faces, if this location is ``"face"``.

    Returns
    -------
    dict[str, tuple[list[BaseParticle], str, int | list[int] | None]]
        For every location at which there are particles, by a suffix for the name of its constraint: the particles, the
        location and the faces.
    """

    if isinstance(particleCollection, EntityBasedSurface):
        groups = {f"_face{faceID}": (list(ps), "face", faceID) for faceID, ps in particleCollection.items()}
    elif isinstance(particleCollection, Iterable):
        groups = {"": (list(particleCollection), location, faceIDs)}
    else:
        raise TypeError("particleCollection must be a list of particles or an EntityBasedSurface.")

    return {suffix: group for suffix, group in groups.items() if group[0]}


class PointsOfManyParticles:
    """The points of many particles a constraint acts on, as arrays with one row per point, and the nodes of the
    particles' kernel functions, each once.

    All particles have their points at the same location (:func:`pointsOfParticleAtLocation`), so each has the same
    number of points, and the points of a particle are consecutive rows.

    Parameters
    ----------
    particles
        The particles.
    location
        Where on every particle the points are: ``"center"``, ``"face"`` or ``"vertex"``.
    faceIDs
        The faces, if ``location`` is ``"face"``.
    vertexIDs
        The vertices, if ``location`` is ``"vertex"``.
    """

    def __init__(
        self,
        particles: Iterable[BaseParticle],
        location: str,
        faceIDs: int | list[int] | None = None,
        vertexIDs: int | list[int] | None = None,
    ):
        self.particles = list(particles)
        self._location, self._faceIDs, self._vertexIDs = location, faceIDs, vertexIDs
        #: The nodes of the kernel functions of all particles, ordered by their labels, as of the last
        #: :meth:`updateNodes`: the block of the constraint.
        self.nodes = []
        #: Per particle, its kernel functions as of the last :meth:`updateNodes`, and where their nodes sit in
        #: :attr:`nodes`.
        self._kernelFunctionsOfParticle = []
        self.localNodesOfParticle = []

    def coordinatesOfParticle(self, particle: BaseParticle) -> np.ndarray:
        """The points of one of the particles, where it is now.

        Parameters
        ----------
        particle
            The particle.

        Returns
        -------
        np.ndarray
            The coordinates, one row per point.
        """

        # an array of its own: the points may be views of the coordinates the particle holds, which move with it
        return np.array(pointsOfParticleAtLocation(particle, self._location, self._faceIDs, self._vertexIDs))

    def coordinates(self) -> np.ndarray:
        """The points of all particles, where they are now.

        Returns
        -------
        np.ndarray
            The coordinates, ``nParticles x nPointsPerParticle x nDim``.
        """

        return np.array([self.coordinatesOfParticle(particle) for particle in self.particles])

    def updateNodes(self) -> bool:
        """Collect the nodes of the kernel functions of the particles, after the particles have moved. If all particles
        still have the kernel functions of the last update, there is nothing to collect.

        Returns
        -------
        bool
            True if the nodes changed.
        """

        kernelFunctionsOfParticle = [particle.kernelFunctions for particle in self.particles]
        if kernelFunctionsOfParticle == self._kernelFunctionsOfParticle:
            return False
        self._kernelFunctionsOfParticle = kernelFunctionsOfParticle

        # Ordered by label, the nodes, and with them the numbering of the model, do not depend on the order of the
        # particles.
        reachedNodes = {kernelFunction.node for kfs in kernelFunctionsOfParticle for kernelFunction in kfs}
        nodes = sorted(reachedNodes, key=lambda node: node.label)
        self.localNodesOfParticle = locateTheNodesOfParticles(
            kernelFunctionsOfParticle, {node: index for index, node in enumerate(nodes)}
        )
        haveChanged = nodes != self.nodes
        self.nodes = nodes
        return haveChanged

    def interpolationMatrix(
        self,
        coordinates: np.ndarray,
        interpolationVectorAtPointOf: Callable[[BaseParticle, np.ndarray], np.ndarray],
        takesPart: np.ndarray | None = None,
    ) -> scipy.sparse.csr_matrix:
        """The interpolation vectors of all points, as the rows of one matrix: times values at the nodes, it gives the
        values at the points; its transpose times forces on the points gives the forces on the nodes. The vectors are
        evaluated particle by particle, in parallel.

        Parameters
        ----------
        coordinates
            The points of all particles now (:meth:`coordinates`).
        interpolationVectorAtPointOf
            The vector of a point of a particle over the nodes of the particle's kernel functions
            (:meth:`~edelweissmeshfree.constraints.base.mpmconstraintbase.MPMConstraintBase.interpolationVectorAtPointOf`).
        takesPart
            Whether each particle takes part, one truth value per particle: the rows of a particle that does not stay
            empty, and its vectors are not evaluated. None if all do.

        Returns
        -------
        scipy.sparse.csr_matrix
            The matrix, one row per point, one column per node of :attr:`nodes`.
        """

        emptyRow = np.empty(0, dtype=np.intp), np.empty(0)

        def nodesAndVectorsOfChunk(particleIndices) -> list:
            rowsOfChunk = []
            for i in particleIndices:
                if takesPart is None or takesPart[i]:
                    for point in coordinates[i]:
                        vector = interpolationVectorAtPointOf(self.particles[i], point)
                        rowsOfChunk.append((self.localNodesOfParticle[i], np.ravel(vector)))
                else:
                    rowsOfChunk.extend([emptyRow] * len(coordinates[i]))
            return rowsOfChunk

        chunks = mapChunksInParallel(range(len(self.particles)), nodesAndVectorsOfChunk)
        rows = [row for rowsOfChunk in chunks for row in rowsOfChunk]
        columns = np.concatenate([np.empty(0, dtype=np.intp), *(localNodes for localNodes, _ in rows)])
        values = np.concatenate([np.empty(0), *(vector for _, vector in rows)])
        endsOfRows = np.cumsum([0, *(len(vector) for _, vector in rows)])
        return scipy.sparse.csr_matrix((values, columns, endsOfRows), shape=(len(rows), len(self.nodes)))


def addForcesOnPointsOfParticle(
    PAtNodes: np.ndarray,
    localNodes: np.ndarray,
    interpolations: np.ndarray,
    forces: np.ndarray,
):
    """Add the residual contribution of forces on points of one particle, the negative of the forces on the nodes of its
    kernel functions: :math:`\\boldsymbol{P}_B \\mathrel{-}= \\sum_p I_{pB}\\, \\boldsymbol{f}_p`, with the vector
    :math:`I_{pB}` the constraint distributes the force on the point :math:`p` with
    (:meth:`~edelweissmeshfree.constraints.base.mpmconstraintbase.MPMConstraintBase.interpolationVectorAtPointOf`).

    Parameters
    ----------
    PAtNodes
        The residual contribution of the constraint, node by node: ``nNodes x fieldSize``; augmented.
    localNodes
        Where the nodes of the particle's kernel functions sit in the block (:func:`locateTheNodesOfParticles`). They
        are distinct, so the fancy indexing drops no contribution.
    interpolations
        The vectors of the points, one row per point: ``nPoints x nNodesOfTheParticle``.
    forces
        The forces on the points, one row per point: ``nPoints x fieldSize``.
    """

    PAtNodes[localNodes] -= interpolations.T @ forces


@dataclass(frozen=True)
class SpringsOnPointsOfParticle:
    """Penalty springs on points of one particle. Spring :math:`p` measures a gap :math:`g_p` of its point, positive
    where a contact is open, and acts along the unit direction :math:`\\boldsymbol{n}_p` of the gradient of the gap
    (for a contact the outward normal of the obstacle, for a support the axis it holds). Its law gives the force
    :math:`f_p = -k_p\\, g_p` on the point along :math:`\\boldsymbol{n}_p`, which pushes a closed point out
    (:math:`g_p < 0`, :math:`f_p > 0`) and pulls a held point back to where it is held, and the stiffness :math:`k_p =
    -\\mathrm{d}f_p/\\mathrm{d}g_p > 0`.
    The force :math:`f_p \\boldsymbol{n}_p` reaches the nodes with the vector of the point
    (:func:`addForcesOnPointsOfParticle`), and the stiffness is :math:`k_p\\, \\boldsymbol{a}_p \\otimes
    \\boldsymbol{a}_p` with :math:`\\boldsymbol{a}_p = \\boldsymbol{I}_p \\otimes \\boldsymbol{n}_p`
    (:func:`addBoundOfAbsoluteStiffnessOfPointsOfParticle`). The bound takes the vector of the point for its motion as
    well, which it is where the constraint uses the particle's interpolation linearized about its center, or at the
    center; elsewhere the point moves with that interpolation, not with the shape functions the force is distributed
    with (:meth:`~edelweissmeshfree.constraints.base.mpmconstraintbase.MPMConstraintBase.interpolationVectorAtPointOf`).
    """

    #: The vectors of the points of the springs, one row per spring: ``nSprings x nNodesOfTheParticle``, dense or a SciPy
    #: sparse matrix, those the
    #: constraint measures and distributes with
    #: (:meth:`~edelweissmeshfree.constraints.base.mpmconstraintbase.MPMConstraintBase.interpolationVectorAtPointOf`).
    interpolations: np.ndarray
    #: The unit direction of each spring, that of the gradient of its gap: ``nSprings x fieldSize``.
    directions: np.ndarray
    #: The force of each spring on its point along its direction, :math:`f_p = -k_p\\, g_p`, at the gap it was given.
    forces: np.ndarray
    #: The stiffness of each spring, :math:`k_p = -\\mathrm{d}f_p/\\mathrm{d}g_p`.
    stiffness: np.ndarray


def addBoundOfAbsoluteStiffnessOfPointsOfParticle(
    bound: np.ndarray, weights: np.ndarray, localNodes: np.ndarray, springs: SpringsOnPointsOfParticle
):
    """Add the row sums of the absolute value of the stiffness of penalty springs on points of one particle, weighted
    by column (see :meth:`~edelweissfe.constraints.base.constraintbase.ConstraintBase.addBoundOfAbsoluteStiffnessTimes`).
    A spring of stiffness :math:`k_p` on the point :math:`p` along the unit direction :math:`\\boldsymbol{n}_p` has the
    stiffness :math:`k_p\\, \\boldsymbol{a}_p \\otimes \\boldsymbol{a}_p`, with the vector it acts with,
    :math:`\\boldsymbol{a}_p = \\boldsymbol{I}_p \\otimes \\boldsymbol{n}_p`, and the vector :math:`\\boldsymbol{I}_p`
    of the point (:attr:`SpringsOnPointsOfParticle.interpolations`), so, with the weights :math:`w_{Cj}` of the columns,

    .. math::

        b_{Bi} \\mathrel{+}= \\sum_p |k_p|\\, |I_{pB}|\\, |n_{pi}| \\sum_{C,j} |I_{pC}|\\, |n_{pj}|\\, w_{Cj} ,

    the bound of every penalty spring
    (:func:`~edelweissfe.constraints.base.penaltysprings.addBoundOfAbsoluteStiffnessOfSprings`), over the nodes of the
    particle's kernel functions.

    Parameters
    ----------
    bound
        The row sums of the constraint, one per degree of freedom of its block (node by node); augmented.
    weights
        The weights of the columns, likewise.
    localNodes
        Where the nodes of the particle's kernel functions sit in the block (:func:`locateTheNodesOfParticles`).
    springs
        The springs.
    """

    fieldSize = springs.directions.shape[1]
    dofsOfNodes = localNodes[:, None] * fieldSize + np.arange(fieldSize)
    addBoundOfAbsoluteStiffnessOfSprings(
        bound,
        weights,
        springs.stiffness,
        [SpringGradientOnSharedNodes(springs.interpolations, springs.directions, dofsOfNodes)],
    )


def addForcesOfSpringsOnPointsOfParticle(
    PAtNodes: np.ndarray, localNodes: np.ndarray, springs: SpringsOnPointsOfParticle
):
    """Add the residual contribution of penalty springs on points of one particle: the negative of the forces
    :math:`f_p \\boldsymbol{n}_p` they exert on the nodes of its kernel functions (:func:`addForcesOnPointsOfParticle`).

    Parameters
    ----------
    PAtNodes
        The residual contribution of the constraint, node by node: ``nNodes x fieldSize``; augmented.
    localNodes
        Where the nodes of the particle's kernel functions sit in the block (:func:`locateTheNodesOfParticles`).
    springs
        The springs.
    """

    addForcesOnPointsOfParticle(
        PAtNodes, localNodes, springs.interpolations, springs.forces[:, None] * springs.directions
    )
