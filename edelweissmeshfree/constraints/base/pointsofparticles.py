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
"""What every constraint on points of particles needs besides its own physics: the points, the nodes of its particles,
and how a force on a point reaches those nodes.

The points a user names on a particle are its center, the centers of its faces or its vertices
(:func:`pointsAtLocation`). A constraint that measures a point of a particle -- the center of a face held by
a support, a vertex in contact -- acts on the nodes of the particle's kernel functions, which change as the particle
moves. Its block holds each of these nodes once (:func:`locateTheNodesOfParticles`).

A force on the point reaches the nodes with the interpolation vector the constraint uses for the point
(:meth:`~edelweissmeshfree.constraints.base.mpmconstraintbase.MPMConstraintBase.interpolationVectorAtPointOf`): the
shape functions at the point, N, or the particle's interpolation linearized about its center, G. The particle moves its
points with G. So a penalty that also distributes its force with G has a symmetric stiffness and does no work over a
closed cycle.

A boundary may hold thousands of particles. One constraint for all of them evaluates its points at once, with arrays
that have one row per point: :class:`PointsOfParticles` knows the points, the nodes and the matrix with the
interpolation vectors of the points. A penalty constraint gives its springs on the points as :class:`SpringsOnPoints`,
from one method for its force and for the bound of its stiffness, so that the two cannot drift apart. The contact with
an obstacle in an explicit analysis
(:class:`~edelweissmeshfree.constraints.base.penaltyspringsexplicit.PenaltySpringsOnPointsOfParticlesExplicit`) and the
support (:class:`~edelweissmeshfree.constraints.particlepenaltyweakdirichtlet.ParticlePenaltyWeakDirichlet`) are built
on these two.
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
from edelweissfe.numerics.parallelizationutilities import (
    forEachSliceInParallel,
    mapChunksInParallel,
)
from edelweissfe.surfaces.entitybasedsurface import EntityBasedSurface

from edelweissmeshfree.particles.base.baseparticle import BaseParticle

#: The values of a field are interpolated to the points in slices of this many; fewer are interpolated by one thread.
POINTS_PER_SLICE = 4096


def pointsAtLocation(
    location: str, faceIDs: int | list[int] | None = None, vertexIDs: int | list[int] | None = None
) -> Callable[[BaseParticle], list[np.ndarray]]:
    """The points on a particle a constraint acts on, by their location: the center, the centers of some of the faces,
    or some of the vertices. The location is checked here, once, and not again for every particle.

    Parameters
    ----------
    location
        ``"center"``, ``"face"`` (the centers of the faces ``faceIDs``) or ``"vertex"`` (the vertices ``vertexIDs``).
    faceIDs
        The faces, one or a list, if ``location`` is ``"face"``, numbered from 1 as the particle numbers them (the
        Abaqus convention); not used otherwise.
    vertexIDs
        The indices of the vertices, one or a list, if ``location`` is ``"vertex"``; not used otherwise.

    Returns
    -------
    Callable[[BaseParticle], list[numpy.ndarray]]
        The function that gives these points of a particle, where the particle is now. They may be views of the
        coordinates the particle holds, which move with it.

    Raises
    ------
    ValueError
        If ``location`` is none of the three, or if its points are not named by at least one valid ID.
    """

    if location == "center":
        return lambda particle: [particle.getCenterCoordinates()]

    if location == "face":
        faceIDs = [faceIDs] if isinstance(faceIDs, Integral) else faceIDs
        if (
            faceIDs is None
            or len(faceIDs) == 0
            or not all(isinstance(faceID, Integral) and faceID >= 1 for faceID in faceIDs)
        ):
            raise ValueError("The location 'face' needs faceIDs, one face ID (from 1) or a list that is not empty.")
        return lambda particle: [particle.getFaceCoordinates(faceID) for faceID in faceIDs]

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

        def verticesOf(particle: BaseParticle) -> list[np.ndarray]:
            vertices = particle.getVertexCoordinates()
            return [vertices[vertexID] for vertexID in vertexIDs]

        return verticesOf

    raise ValueError("The location on a particle must be 'center', 'face' or 'vertex', not {!r}.".format(location))


def locateTheNodesOfParticles(kernelFunctionsOfParticles: Iterable[list], numberOfNode: dict) -> list[np.ndarray]:
    """Number the nodes of the kernel functions of particles: a node without a number is added to ``numberOfNode`` with
    the next one, in the order in which the particles name their kernel functions; a node shared by several particles
    is numbered once.

    Parameters
    ----------
    kernelFunctionsOfParticles
        The kernel functions of each particle.
    numberOfNode
        The number of each node so far, e.g. its place in the block of a constraint; extended here. The keys are in the
        order of the numbers.

    Returns
    -------
    list[numpy.ndarray]
        Per particle, the numbers of the nodes of its kernel functions, in the order of its kernel functions.
    """

    # indices also for a particle without kernel functions: an empty array without a type would be one of floats
    return [
        np.array(
            [numberOfNode.setdefault(kernelFunction.node, len(numberOfNode)) for kernelFunction in kfs],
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


def interpolationMatrixOfPoints(
    particlesOfPoints: list[BaseParticle],
    coordinates: np.ndarray,
    localNodesOfPoints: list[np.ndarray],
    nNodes: int,
    interpolationVectorAtPointOf: Callable[[BaseParticle, np.ndarray], np.ndarray],
) -> scipy.sparse.csr_matrix:
    """The interpolation vectors of points of particles, as the rows of one matrix :math:`I_{pB}`: times values at the
    nodes, it gives the values at the points; its transpose times forces on the points gives the forces on the nodes.
    The rows are evaluated in parallel, chunk by chunk of points.

    Parameters
    ----------
    particlesOfPoints
        The particle of each point.
    coordinates
        The points, one row each.
    localNodesOfPoints
        For each point, where the nodes of its particle's kernel functions sit in the block of the constraint
        (:func:`locateTheNodesOfParticles`).
    nNodes
        The number of nodes of the block.
    interpolationVectorAtPointOf
        Gives the vector of a point of a particle over the nodes of the particle's kernel functions, e.g.
        :meth:`~edelweissmeshfree.constraints.base.mpmconstraintbase.MPMConstraintBase.interpolationVectorAtPointOf`.

    Returns
    -------
    scipy.sparse.csr_matrix
        The matrix, one row per point, one column per node of the block.
    """

    if not particlesOfPoints:
        return scipy.sparse.csr_matrix((0, nNodes))

    def rowsOfChunk(points) -> tuple[np.ndarray, np.ndarray, list[int]]:
        vectors = [interpolationVectorAtPointOf(particle, x).ravel() for particle, x, _ in points]
        return (
            np.concatenate(vectors),
            np.concatenate([localNodes for _, _, localNodes in points]),
            [len(vector) for vector in vectors],
        )

    rowsOfChunks = mapChunksInParallel(list(zip(particlesOfPoints, coordinates, localNodesOfPoints)), rowsOfChunk)
    # compressed sparse rows: the values row by row, the column (the node) of each value, and where each row starts
    values, columns, lengthsOfRows = (np.concatenate(ofChunks) for ofChunks in zip(*rowsOfChunks))
    startsOfRows = np.concatenate(([0], np.cumsum(lengthsOfRows)))
    return scipy.sparse.csr_matrix((values, columns, startsOfRows), shape=(len(particlesOfPoints), nNodes))


def interpolateToPoints(interpolationMatrix: scipy.sparse.csr_matrix, valuesAtNodes: np.ndarray) -> np.ndarray:
    """The values of a field at points of particles, the product of their interpolation matrix
    (:func:`interpolationMatrixOfPoints`) with the values at the nodes. SciPy multiplies on one thread; here, slices of
    the points are multiplied in parallel. A point is a row of the matrix and does not depend on the others, so the
    result is the one of the whole product.

    Parameters
    ----------
    interpolationMatrix
        The matrix, one row per point, one column per node.
    valuesAtNodes
        The values at the nodes, of shape (number of nodes, number of components).

    Returns
    -------
    numpy.ndarray
        The values at the points, of shape (number of points, number of components).
    """

    nPoints, nNodes = interpolationMatrix.shape
    startsOfRows, columns, values = interpolationMatrix.indptr, interpolationMatrix.indices, interpolationMatrix.data
    valuesAtPoints = np.empty((nPoints, valuesAtNodes.shape[1]))

    def interpolateSlice(points: slice):
        # the rows of these points as a matrix on the memory of the whole one: interpolationMatrix[points] would copy it
        first, end = startsOfRows[points.start], startsOfRows[points.stop]
        rows = scipy.sparse.csr_matrix(
            (values[first:end], columns[first:end], startsOfRows[points.start : points.stop + 1] - first),
            shape=(points.stop - points.start, nNodes),
        )
        valuesAtPoints[points] = rows @ valuesAtNodes

    forEachSliceInParallel(interpolateSlice, nPoints, POINTS_PER_SLICE)
    return valuesAtPoints


class PointsOfParticles:
    """The points of particles a constraint acts on, as arrays with one row per point, and the nodes of the particles'
    kernel functions, each once.

    All particles have their points at the same location (:func:`pointsAtLocation`), so each has the same
    number of points, and the points of a particle are consecutive rows.

    Parameters
    ----------
    particles
        The particles.
    dimension
        The spatial dimension.
    location
        Where on every particle the points are: ``"center"``, ``"face"`` or ``"vertex"``.
    faceIDs
        The faces, if ``location`` is ``"face"``.
    vertexIDs
        The vertices, if ``location`` is ``"vertex"``.

    Notes
    -----
    A node has a *label*, and two positions here. Its *number* is its position in the order in which the particles first
    reached it. It never changes, so a particle whose kernel functions stay names its nodes once. Its *place in the
    block* is its position in :attr:`nodes`, which are ordered by label; it changes when the block does.
    :meth:`updateNodes` asks only the particles with other kernel functions for their nodes, and derives the block and
    the places from the numbers.
    """

    def __init__(
        self,
        particles: Iterable[BaseParticle],
        dimension: int,
        location: str,
        faceIDs: int | list[int] | None = None,
        vertexIDs: int | list[int] | None = None,
    ):
        self.particles = list(particles)
        self._dimension = dimension
        self._pointsOf = pointsAtLocation(location, faceIDs, vertexIDs)
        #: How many points each particle has.
        self.nPointsPerParticle = 1
        if location == "face":
            self.nPointsPerParticle = np.size(faceIDs)
        elif location == "vertex":
            self.nPointsPerParticle = np.size(vertexIDs)
        #: The nodes of the kernel functions of all particles, ordered by their labels, as of the last
        #: :meth:`updateNodes`: the block of the constraint.
        self.nodes = []
        #: Per particle, its kernel functions as of the last :meth:`updateNodes`.
        self._kernelFunctionsOfParticle = [[] for _ in self.particles]
        #: The number of every node a particle has reached so far (see the class documentation).
        self._numberOfNode = {}
        #: The label of every number.
        self._labelOfNumber = np.empty(0, dtype=np.int64)
        #: Per particle, the numbers of the nodes of its kernel functions.
        self._numbersOfParticle = [np.empty(0, dtype=np.intp) for _ in self.particles]
        #: The numbers of the nodes of the block, in the order of :attr:`nodes`.
        self._numbersOfTheBlock = np.empty(0, dtype=np.intp)
        #: The places in the block of the nodes of the kernel functions, particle after particle, and where each particle
        #: starts, with the end of the last one.
        self._placesInTheBlock = np.empty(0, dtype=np.intp)
        self._startOfParticle = [0] * (len(self.particles) + 1)

    def coordinates(self) -> np.ndarray:
        """The points of all particles, where they are now.

        Returns
        -------
        np.ndarray
            The coordinates, ``nPoints x dimension``.
        """

        if not self.particles:
            return np.empty((0, self._dimension))

        def coordinatesOfChunk(particles) -> np.ndarray:
            pointsOf = self._pointsOf  # taken once per chunk, see the page "Parallelization" of EdelweissFE
            return np.array([pointsOf(particle) for particle in particles])

        return np.concatenate(mapChunksInParallel(self.particles, coordinatesOfChunk)).reshape((-1, self._dimension))

    def updateNodes(self) -> bool:
        """Collect the nodes of the kernel functions of the particles, after the particles have moved. Only the particles
        that have other kernel functions than at the last update name their nodes again; if there are none, there is
        nothing to collect.

        Returns
        -------
        bool
            True if the nodes changed.
        """

        kernelFunctionsOfParticle = [particle.kernelFunctions for particle in self.particles]
        changedParticles = [
            i
            for i, (now, before) in enumerate(zip(kernelFunctionsOfParticle, self._kernelFunctionsOfParticle))
            if now is not before and now != before
        ]
        self._kernelFunctionsOfParticle = kernelFunctionsOfParticle
        if not changedParticles:
            return False

        numbersOfChanged = locateTheNodesOfParticles(
            [kernelFunctionsOfParticle[i] for i in changedParticles], self._numberOfNode
        )
        for i, numbers in zip(changedParticles, numbersOfChanged):
            self._numbersOfParticle[i] = numbers
        if len(self._numberOfNode) > len(self._labelOfNumber):
            self._labelOfNumber = np.array([node.label for node in self._numberOfNode], dtype=np.int64)

        # The block: the nodes that a particle reaches now. Ordered by label, the nodes, and with them the numbering of
        # the model, do not depend on the order of the particles.
        numbers = np.concatenate(self._numbersOfParticle)
        isInTheBlock = np.zeros(len(self._numberOfNode), dtype=bool)
        isInTheBlock[numbers] = True
        numbersOfTheBlock = np.flatnonzero(isInTheBlock)
        numbersOfTheBlock = numbersOfTheBlock[np.argsort(self._labelOfNumber[numbersOfTheBlock])]

        placeOfNumber = np.empty(len(self._numberOfNode), dtype=np.intp)
        placeOfNumber[numbersOfTheBlock] = np.arange(len(numbersOfTheBlock))
        self._placesInTheBlock = placeOfNumber[numbers]
        self._startOfParticle = [
            0,
            *np.cumsum([len(ofParticle) for ofParticle in self._numbersOfParticle]).tolist(),
        ]

        if np.array_equal(numbersOfTheBlock, self._numbersOfTheBlock):
            return False
        self._numbersOfTheBlock = numbersOfTheBlock
        nodes = list(self._numberOfNode)
        self.nodes = [nodes[number] for number in numbersOfTheBlock]
        return True

    def interpolationMatrix(
        self,
        pointIndices: np.ndarray,
        coordinates: np.ndarray,
        interpolationVectorAtPointOf: Callable[[BaseParticle, np.ndarray], np.ndarray],
    ) -> scipy.sparse.csr_matrix:
        """The interpolation vectors of some of the points (:func:`interpolationMatrixOfPoints`).

        Parameters
        ----------
        pointIndices
            The indices of these points, i.e. their rows in ``coordinates``.
        coordinates
            All points now (:meth:`coordinates`).
        interpolationVectorAtPointOf
            Gives the vector of a point of a particle.

        Returns
        -------
        scipy.sparse.csr_matrix
            The matrix, one row per index, one column per node of :attr:`nodes`.
        """

        particleOfPoint = (np.asarray(pointIndices) // self.nPointsPerParticle).tolist()
        start = self._startOfParticle
        return interpolationMatrixOfPoints(
            [self.particles[i] for i in particleOfPoint],
            coordinates[pointIndices],
            [self._placesInTheBlock[start[i] : start[i + 1]] for i in particleOfPoint],
            len(self.nodes),
            interpolationVectorAtPointOf,
        )


@dataclass(frozen=True)
class SpringsOnPoints:
    """Penalty springs on points of particles. Spring :math:`p` measures a gap :math:`g_p` of its point, positive where
    a contact is open, and acts along the unit direction :math:`\\boldsymbol{n}_p` of the gradient of the gap (for a
    contact the outward normal of the obstacle, for a support the axis it holds). Its law gives the force :math:`f_p =
    -k_p\\, g_p` on the point along :math:`\\boldsymbol{n}_p`, which pushes a closed point out (:math:`g_p < 0`,
    :math:`f_p > 0`) and pulls a held point back to where it is held, and the stiffness :math:`k_p =
    -\\mathrm{d}f_p/\\mathrm{d}g_p > 0`. The force reaches the nodes :math:`B` with the interpolation vector
    :math:`I_{pB}` of the point (:meth:`addForcesTo`), and the stiffness is
    :math:`k_p\\, \\boldsymbol{a}_p \\otimes \\boldsymbol{a}_p` with
    :math:`\\boldsymbol{a}_p = \\boldsymbol{I}_p \\otimes \\boldsymbol{n}_p` (:meth:`addBoundOfAbsoluteStiffnessTo`).

    The bound assumes that a point moves with the same vector :math:`\\boldsymbol{I}_p` that distributes its force.
    This is so at the center of a particle, and everywhere with ``interpolationLinearizedAboutCenter``. Elsewhere, the
    point moves with the interpolation linearized about the center, G, but its force is distributed with the shape
    functions, N, and the bound is not guaranteed
    (:meth:`~edelweissmeshfree.constraints.base.mpmconstraintbase.MPMConstraintBase.interpolationVectorAtPointOf`).
    """

    #: The interpolation vectors of the points of the springs, one row per spring, one column per node of the constraint
    #: (:meth:`PointsOfParticles.interpolationMatrix`).
    interpolations: scipy.sparse.csr_matrix
    #: The unit direction of each spring, that of the gradient of its gap: ``nSprings x fieldSize``.
    directions: np.ndarray
    #: The force of each spring on its point along its direction, :math:`f_p = -k_p\\, g_p`, at the gap it was given.
    forces: np.ndarray
    #: The stiffness of each spring, :math:`k_p = -\\mathrm{d}f_p/\\mathrm{d}g_p`.
    stiffness: np.ndarray

    def addForcesTo(self, P: np.ndarray):
        """Add the residual contribution of the springs, the negative of the forces they exert on the nodes:
        :math:`\\boldsymbol{P}_B \\mathrel{-}= \\sum_p I_{pB}\\, f_p\\, \\boldsymbol{n}_p`.

        Parameters
        ----------
        P
            The residual contribution of the constraint, node by node; augmented.
        """

        PAtNodes = P.reshape((-1, self.directions.shape[1]))
        PAtNodes -= self.interpolations.T @ (self.forces[:, None] * self.directions)

    def addBoundOfAbsoluteStiffnessTo(self, bound: np.ndarray, weights: np.ndarray):
        """Add the row sums of the absolute value of the stiffness of the springs, weighted by column
        (see :meth:`~edelweissfe.constraints.base.constraintbase.ConstraintBase.addBoundOfAbsoluteStiffnessTimes`): with
        the weights :math:`w_{Cj}` of the columns,

        .. math::

            b_{Bi} \\mathrel{+}= \\sum_p |k_p|\\, |I_{pB}|\\, |n_{pi}| \\sum_{C,j} |I_{pC}|\\, |n_{pj}|\\, w_{Cj} ,

        the bound of every penalty spring
        (:func:`~edelweissfe.constraints.base.penaltysprings.addBoundOfAbsoluteStiffnessOfSprings`).

        Parameters
        ----------
        bound
            The row sums of the constraint, one per degree of freedom of its block (node by node); augmented.
        weights
            The weights of the columns, likewise.
        """

        dofsOfNodes = np.arange(len(bound)).reshape((-1, self.directions.shape[1]))
        addBoundOfAbsoluteStiffnessOfSprings(
            bound,
            weights,
            self.stiffness,
            [SpringGradientOnSharedNodes(self.interpolations, self.directions, dofsOfNodes)],
        )
