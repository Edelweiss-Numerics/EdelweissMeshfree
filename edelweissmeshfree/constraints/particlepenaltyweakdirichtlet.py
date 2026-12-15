import numpy as np
import scipy.sparse
from edelweissfe.config.phenomena import getFieldSize
from edelweissfe.numerics.parallelizationutilities import mapChunksInParallel
from edelweissfe.solvers.base.criticaltimestep import NextIncrement
from edelweissfe.timesteppers.timestep import TimeStep
from edelweissfe.variables.scalarvariable import ScalarVariable

from edelweissmeshfree.constraints.base.mpmconstraintbase import MPMConstraintBase
from edelweissmeshfree.constraints.base.pointsofparticles import (
    SpringsOnPointsOfParticle,
    addBoundOfAbsoluteStiffnessOfPointsOfParticle,
    addForcesOfSpringsOnPointsOfParticle,
    locateTheNodesOfParticles,
    pointsOfParticleAtLocation,
)
from edelweissmeshfree.models.mpmmodel import MPMModel
from edelweissmeshfree.particles.base.baseparticle import BaseParticle


class ParticlePenaltyWeakDirichlet(MPMConstraintBase):
    r"""
    This is an implementation of weak Dirichlet boundary conditions using a penalty formulation.
    It constrains a material point field increment.

    **In an implicit analysis**, it penalizes the difference between the increment of the field at the constrained
    points, :math:`\boldsymbol{N} \cdot \Delta\boldsymbol{U}`, and the prescribed increment, the change of
    ``prescribedStepDelta`` times ``f_t`` over the increment. The same vector measures the increment and distributes the
    force, so the stiffness is symmetric: the shape functions at the point, :math:`\boldsymbol{N}` (the default), or,
    with ``interpolationLinearizedAboutCenter``, the particle's interpolation linearized about its center,
    :math:`\boldsymbol{G}`, its own view of the point.

    **In an explicit analysis**, the nodes of the kernel functions carry no increment to constrain: the particles have
    moved when the constraints are evaluated. There the constraint holds displacement components at zero, as a
    support, e.g. on a symmetry plane or at a clamped edge, and it measures them where the constrained points are now:
    the force on a constrained point is

    .. math::

        f_i = -k \left( x_i - X_i \right)

    for every constrained component :math:`i`, with :math:`\boldsymbol{X}` the position of the point when the
    constraint was created. The point (the center, a vertex or the center of a face of the particle) is where the
    particle has put it: it moves with the particle, in an increment by :math:`\boldsymbol{G} \cdot
    \Delta\boldsymbol{U}`. By default the force is distributed over the nodes of the kernel functions with the shape
    functions at the point,
    :math:`\boldsymbol{N}`, which away from the center is not :math:`\boldsymbol{G}`: the penalty stiffness
    :math:`k\,\boldsymbol{N}\boldsymbol{G}^\mathsf{T}` is unsymmetric, does work over a closed cycle of motion, and can
    feed energy into the material next to the support once that has softened. With
    ``interpolationLinearizedAboutCenter`` it is distributed with :math:`\boldsymbol{G}`, the transpose of the point's
    motion: the stiffness :math:`k\,\boldsymbol{G}\boldsymbol{G}^\mathsf{T}` is symmetric and the support conservative
    (:meth:`~edelweissmeshfree.constraints.base.mpmconstraintbase.MPMConstraintBase.interpolationVectorAtPointOf`).
    The force acts on both sides of :math:`X_i`. It acts in an explicit analysis
    (:attr:`actsInExplicitAnalysis`) only if it constrains the displacement and every prescribed change is zero: an
    explicit analysis prescribes motion through velocities, not through penalized displacements.
    The vectors :math:`\boldsymbol{N}` or :math:`\boldsymbol{G}` are those of the last :meth:`updateConnectivity`, which
    the solver calls whenever the particles have moved, before it evaluates the constraints; the positions are always
    the current ones.

    A support holds only as well as its penalty is stiff against the material next to it: a penalty that is merely
    comparable to the stiffness of a particle lets the support give way and spring back, an error that does not shrink
    with the particle size. A stiffer one costs time increments: the explicit solver adds its springs to the
    frequencies of the nodes they hold (:meth:`addBoundOfAbsoluteStiffnessTimes`), and a support far stiffer than
    the particles sets the critical time step, about :math:`2 \sqrt{m / k}` with :math:`m` the mass a constrained point
    carries; see example 186.

    **Which points to hold.** Hold a symmetry plane at the centers of the particles' faces on it, one point per face,
    with the interpolation that moves them: ``constrain="faces"`` and ``interpolationLinearizedAboutCenter=True``.

    - *The centers of the faces, not their vertices.* The particle moves a point of its own by its displacement and its
      gradient at its center, :math:`\boldsymbol{u}_c + \nabla\boldsymbol{u}_c \cdot (\boldsymbol{X} -
      \boldsymbol{X}_c)`. With :math:`n` the normal of the plane, the center of a face holds one combination of the two,
      the normal displacement :math:`u_n` of the face. The vertices of the face hold more: their differences hold the
      derivative of :math:`u_n` along the face. On the plane itself this derivative vanishes, but the particle has only
      the one at its center, half a particle off the plane, where it does not. The particles along the plane are then
      too stiff, carry stresses the material next to them does not, and fail early. This holds where the point is
      measured as the particle moves it, which is always so in an explicit analysis, and in an implicit one with
      ``interpolationLinearizedAboutCenter``. The default of an implicit analysis measures the field of the kernel
      functions at the vertices instead, which are on the plane.
    - *With the linearized interpolation.* In an explicit analysis the center of a face, like a vertex, is where the
      particle has moved it with :math:`\boldsymbol{G}`. The default distributes the force with :math:`\boldsymbol{N}`,
      which is not conservative (see above).

    At a clamped edge, hold the vertices: there the face is meant to be held as a whole, its rotation included.

    Parameters
    ----------
    name
        The name of this constraint.
    model
        The full MPMModel instance.
    constrainedParticles
        The list of particles to be constrained.
    field
        The field this constraint is acting on.
    prescribedStepDelta
        The dictionary containing the prescribed bc components for the field in the present load step.
    penaltyParameter
        The stiffness of the spring at each constrained point. It is per point: a face held at its center resists a
        normal translation with one spring, a face held at its vertices with two (2D) or four (3D). To hold it as
        stiffly, the one at its center needs two or four times the penalty.
    constrain
        The points of each particle that are held: "center", its center; "faces", the centers of the faces
        ``faceIDs``; a list of vertex indices, those vertices (at least one).
    faceIDs
        With ``constrain="faces"``, the faces whose centers are held, numbered as the particle numbers them (Abaqus
        convention, from 1); at least one. Not given otherwise.
    interpolationLinearizedAboutCenter
        False (default): measure the field at the point and distribute the force there with the shape functions at
        the point, N. True: with the particle's interpolation linearized about its center, G, with which the particle
        moves its own points (symmetric and conservative). See
        :meth:`~edelweissmeshfree.constraints.base.mpmconstraintbase.MPMConstraintBase.interpolationVectorAtPointOf`.
    """

    #: Carries nothing from one increment to the next: the positions the points are held at in an explicit analysis
    #: are those of the model the constraint is created with.
    checkpointedState = {}

    def __init__(
        self,
        name: str,
        model: MPMModel,
        constrainedParticles: list[BaseParticle],
        field: str,
        prescribedStepDelta: dict,
        penaltyParameter: float,
        constrain: str | list[int] = "center",
        faceIDs: list[int] | None = None,
        interpolationLinearizedAboutCenter: bool = False,
        **kwargs,
    ):
        self._name = name
        self.interpolationLinearizedAboutCenter = interpolationLinearizedAboutCenter
        self._model = model
        self._constrainedParticles = list(constrainedParticles)
        self._field = field
        self._prescribedStepDelta = prescribedStepDelta
        self._fieldSize = getFieldSize(self._field, model.domainSize)
        self._penaltyParameter = penaltyParameter
        self._nodes = dict()
        #: Per constrained particle, where the nodes of its kernel functions sit in the constraint's block (see
        #: :meth:`updateConnectivity`).
        self._localNodesOfParticle = []
        #: Per constrained particle, its kernel functions as of the last :meth:`updateConnectivity`.
        self._kernelFunctionsOfParticle = []
        if constrain != "faces" and faceIDs is not None:
            raise ValueError("faceIDs are given only with constrain 'faces'.")
        #: The constrained points of each particle, as
        #: :func:`~edelweissmeshfree.constraints.base.pointsofparticles.pointsOfParticleAtLocation` names them.
        self._location, self._faceIDs, self._vertexIDs = "center", faceIDs, None
        if constrain == "faces":
            self._location = "face"
        elif isinstance(constrain, list):
            self._location, self._vertexIDs = "vertex", constrain
        elif constrain != "center":
            raise ValueError("Constrain must be 'center', 'faces' or a list of vertex indices.")

        self.penaltyForce = np.zeros(self._fieldSize)

        #: Where the constrained points are when the constraint is created, the positions an explicit
        #: analysis holds them at.
        self._initialCoordinatesOfConstrainedPoints = self._coordinatesOfTheConstrainedPoints()
        #: The vectors of the constrained points over the nodes of the constraint, made at the first evaluation after an
        #: update of the connectivity (see :meth:`_interpolationMatrixOfTheConstrainedPoints`).
        self._interpolationMatrix = None

        if "f_t" in kwargs:
            self._f_t = kwargs["f_t"]
        else:
            self._f_t = lambda x: x

    @property
    def actsInExplicitAnalysis(self) -> bool:
        """Whether this constraint acts in an explicit analysis: if it constrains the displacement, and every prescribed
        change is zero (see the class documentation and
        :attr:`~edelweissmeshfree.constraints.base.mpmconstraintbase.MPMConstraintBase.actsInExplicitAnalysis`).

        Returns
        -------
        bool
            True if it acts in an explicit analysis.
        """

        return self._field == "displacement" and all(delta == 0.0 for delta in self._prescribedStepDelta.values())

    @property
    def name(self) -> str:
        return self._name

    @property
    def nodes(self) -> list:
        return self._nodes.keys()

    @property
    def fields(self) -> list:
        return [
            [
                self._field,
            ]
        ] * len(self._nodes)

    @property
    def nDof(self) -> int:
        return len(self._nodes) * self._fieldSize

    @property
    def scalarVariables(
        self,
    ) -> list:
        return []

    def getNumberOfAdditionalNeededScalarVariables(
        self,
    ) -> int:
        return 0

    def assignAdditionalScalarVariables(self, scalarVariables: list[ScalarVariable]):
        pass

    def updateConnectivity(self, model):
        """Collect the nodes of the kernel functions of the constrained particles, each once, ordered by label, and
        record where each particle's nodes sit in the constraint's block
        (:func:`~edelweissmeshfree.constraints.base.pointsofparticles.locateTheNodesOfParticles`). The nodes stay as
        they are, and nothing is collected, if no constrained particle has other kernel functions than at the last
        update. The constraint
        compares the particles' lists of kernel functions with those of its last update itself, instead of reading the
        particle managers' report (``particlesWithChangedKernelFunctions``), which covers their last search only: the
        comparison holds whether or not the constraint was updated after every search.

        Parameters
        ----------
        model
            The model; unused, the particles hold their kernel functions.

        Returns
        -------
        bool
            True if the nodes of the constraint changed.
        """

        # the particles have moved: also with the same kernel functions, their shape functions are others
        self._interpolationMatrix = None

        kernelFunctionsOfParticle = [particle.kernelFunctions for particle in self._constrainedParticles]
        if self._nodes and kernelFunctionsOfParticle == self._kernelFunctionsOfParticle:
            return False
        self._kernelFunctionsOfParticle = kernelFunctionsOfParticle

        # the nodes ordered by label, so that the block, and with it the numbering of the model, does not depend on the
        # order of the particles
        nodesByLabel = sorted({kf.node for kfs in kernelFunctionsOfParticle for kf in kfs}, key=lambda node: node.label)
        nodes = {node: index for index, node in enumerate(nodesByLabel)}
        self._localNodesOfParticle = locateTheNodesOfParticles(kernelFunctionsOfParticle, nodes)
        hasChanged = nodes != self._nodes
        self._nodes = nodes

        return hasChanged

    def computeKernels(self, U_np: np.ndarray, dU: np.ndarray, P: np.ndarray, K: np.ndarray, timeStep: TimeStep):
        for i, prescribedComponent in self._prescribedStepDelta.items():
            P_i = P[i :: self._fieldSize]
            dU_j = dU[i :: self._fieldSize]

            K_ij = K.reshape((self.nDof, self.nDof))[i :: self._fieldSize, i :: self._fieldSize]

            for p, nodeIdcs in zip(self._constrainedParticles, self._localNodesOfParticle):
                for constrainedCoordinate in self._constrainedCoordinatesOf(p):

                    interpolation = self.interpolationVectorAtPointOf(p, constrainedCoordinate)

                    mpValue = interpolation @ dU_j[nodeIdcs]

                    P_i[nodeIdcs] += (
                        interpolation
                        * self._penaltyParameter
                        * (
                            mpValue
                            - prescribedComponent
                            * (
                                self._f_t(timeStep.stepProgress)
                                - self._f_t(timeStep.stepProgress - timeStep.stepProgressIncrement)
                            )
                        )
                    )
                    K_ij[np.ix_(nodeIdcs, nodeIdcs)] += np.outer(interpolation, interpolation) * self._penaltyParameter

            self.penaltyForce[i] = np.sum(P_i)

    def computeKernelsExplicit(self, U_np: np.ndarray, dU: np.ndarray, P: np.ndarray, timeStep: TimeStep):
        """Add the residual contribution of the support in an explicit analysis: the negative of the forces that hold
        the constrained components of the constrained points at their initial positions, measured where the points are
        now (see the class documentation), from its springs (:meth:`_springs`).

        Parameters
        ----------
        U_np
            The current solution; unused, the displacement follows from the current positions.
        dU
            The solution increment; likewise unused.
        P
            The residual contribution to augment.
        timeStep
            The current time step; unused.
        """

        PAtNodes = P.reshape(-1, self._fieldSize)
        for springs in self._springs():
            addForcesOfSpringsOnPointsOfParticle(PAtNodes, np.arange(len(self._nodes)), springs)

        for i in self._prescribedStepDelta:
            self.penaltyForce[i] = np.sum(P[i :: self._fieldSize])

    def addBoundOfAbsoluteStiffnessTimes(
        self,
        U_np: np.ndarray,
        dU: np.ndarray,
        weights: np.ndarray,
        bound: np.ndarray,
        timeStep: TimeStep,
        nextIncrement: NextIncrement | None = None,
    ):
        """Add the row sums of the absolute value of the stiffness of the support in an explicit analysis, weighted by
        column, from the same springs as its force (:meth:`_springs`,
        :func:`~edelweissmeshfree.constraints.base.pointsofparticles.addBoundOfAbsoluteStiffnessOfPointsOfParticle`).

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
            The current time step; unused.
        nextIncrement
            The next increment the solver may take; unused: the springs of a support act at every state.
        """

        for springs in self._springs():
            addBoundOfAbsoluteStiffnessOfPointsOfParticle(bound, weights, np.arange(len(self._nodes)), springs)

    def _springs(self) -> list[SpringsOnPointsOfParticle]:
        """The springs of the support in an explicit analysis, per constrained component :math:`i`: one of the penalty
        stiffness :math:`k` at each constrained point of all particles, along the axis :math:`i`, whose gap is the
        displacement of the point from where it is held, :math:`g_p = x_{pi} - X_{pi}`, and whose force
        :math:`f_p = -k\\, g_p` pulls it back; with the vector the force is distributed with over the nodes of the
        constraint (:meth:`_interpolationMatrixOfTheConstrainedPoints`). What the force (:meth:`computeKernelsExplicit`)
        and the bound of the stiffness (:meth:`addBoundOfAbsoluteStiffnessTimes`) are made from.

        Returns
        -------
        list[SpringsOnPointsOfParticle]
            The springs along each constrained component.
        """

        interpolations = self._interpolationMatrixOfTheConstrainedPoints()
        displacements = self._coordinatesOfTheConstrainedPoints() - self._initialCoordinatesOfConstrainedPoints
        stiffness = np.full(len(displacements), self._penaltyParameter)
        springs = []
        for i in self._prescribedStepDelta:
            directions = np.zeros((len(displacements), self._fieldSize))
            directions[:, i] = 1.0
            springs.append(
                SpringsOnPointsOfParticle(
                    interpolations, directions, -self._penaltyParameter * displacements[:, i], stiffness
                )
            )

        return springs

    def _interpolationMatrixOfTheConstrainedPoints(self) -> scipy.sparse.csr_matrix:
        """The vectors the constraint distributes the force on each constrained point with
        (:meth:`~edelweissmeshfree.constraints.base.mpmconstraintbase.MPMConstraintBase.interpolationVectorAtPointOf`),
        over the nodes of the constraint. They follow from the configuration the particles have after an update of the
        connectivity, and are evaluated once for it, in parallel: the explicit solver takes the force and, for the
        critical time step, the stiffness at the same configuration.

        Returns
        -------
        scipy.sparse.csr_matrix
            The matrix, one row per constrained point, in the order of the particles, one column per node.
        """

        if self._interpolationMatrix is None:
            particles, localNodesOfParticle = self._constrainedParticles, self._localNodesOfParticle

            def vectorsOfChunk(particleIndices) -> list:
                return [
                    (localNodesOfParticle[i], self.interpolationVectorAtPointOf(particles[i], x))
                    for i in particleIndices
                    for x in self._constrainedCoordinatesOf(particles[i])
                ]

            chunks = mapChunksInParallel(range(len(particles)), vectorsOfChunk) if particles else []
            nodesAndVectors = [nodesAndVector for chunk in chunks for nodesAndVector in chunk]
            self._interpolationMatrix = scipy.sparse.csr_matrix(
                (
                    np.concatenate([np.empty(0), *(vector for _, vector in nodesAndVectors)]),
                    np.concatenate([np.empty(0, dtype=np.intp), *(localNodes for localNodes, _ in nodesAndVectors)]),
                    np.cumsum([0, *(len(vector) for _, vector in nodesAndVectors)]),
                ),
                shape=(len(nodesAndVectors), len(self._nodes)),
            )

        return self._interpolationMatrix

    def _coordinatesOfTheConstrainedPoints(self) -> np.ndarray:
        """The current coordinates of the constrained points of all particles.

        Returns
        -------
        np.ndarray
            The coordinates, one row per point, in the order of the particles.
        """

        return np.concatenate(
            [
                np.empty((0, self._model.domainSize)),
                *(self._constrainedCoordinatesOf(particle) for particle in self._constrainedParticles),
            ]
        )

    def _constrainedCoordinatesOf(self, particle: BaseParticle) -> np.ndarray:
        """The current coordinates of the constrained points of a particle: its center, the centers of the constrained
        faces, or the constrained vertices.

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
