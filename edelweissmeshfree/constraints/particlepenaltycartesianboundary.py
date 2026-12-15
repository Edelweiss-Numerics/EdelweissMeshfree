from collections.abc import Iterable

import numpy as np
from edelweissfe.config.phenomena import getFieldSize
from edelweissfe.surfaces.entitybasedsurface import EntityBasedSurface
from edelweissfe.timesteppers.timestep import TimeStep
from edelweissfe.variables.scalarvariable import ScalarVariable

from edelweissmeshfree.constraints.base.movingcartesianboundary import (
    MovingCartesianBoundary,
)
from edelweissmeshfree.constraints.base.mpmconstraintbase import MPMConstraintBase
from edelweissmeshfree.models.mpmmodel import MPMModel
from edelweissmeshfree.particles.base.baseparticle import (
    BaseParticle,
    characteristicLength,
)


class ParticlePenaltyContactCartesianBoundaryConstraint(MPMConstraintBase):
    r"""
    This class implements a Penalty contact boundary constraint.
    It prevents a particle from penetrating a defined boundary surface.
    The constraint is applied with a penalty force to enforce the contact condition.
    Only cartesian planes are supported as boundary surfaces.

    The constraint equation is defined as

    .. math::

        g = \boldsymbol{n} \cdot (\boldsymbol{x} - \boldsymbol{x}_{\mathrm{boundary}}) \leq 0,

    where :math:`\boldsymbol{n}` is the orientation of the boundary, :math:`\boldsymbol{x}` the particle position, and
    :math:`\boldsymbol{x}_{\mathrm{boundary}}` the boundary position.

    The orientation is determined based on the initial position of the particle relative to the boundary.

    Parameters
    ----------
    name : str
        Name of the constraint.
    particle : BaseParticle
        The particle to which the constraint is applied.
    location:
        Either "center", "face" or "vertex. For face or vertex, the IDs need
        to be specified in the particle definition. Note that faceIDs start (Abaqus-convention) at 1.
    component : int
        The component (0 for x, 1 for y, 2 for z) of
        the displacement field that is constrained.
    boundaryPosition : float
        The position of the boundary along the specified component at the time 0, also for a constraint that is created
        later; a moving boundary has moved on since.
    model
        The simulation model.
    location : str
        The location on the particle to apply the constraint. Can be "center", "face", or "vertex".
    faceIDs : list[int]
        The face IDs if location is "face".
    vertexIDs : list[int]
        The vertex IDs if location is "vertex".
    velocity : float
        The velocity of the boundary along the constrained component: at the total time ``t`` the boundary is at
        ``boundaryPosition + velocity * t``. It moves through every step
        (:class:`~edelweissmeshfree.constraints.base.movingcartesianboundary.MovingCartesianBoundary`).
    penaltyParameter : float
        The penalty parameter for the constraint.
    doProximityCheck : bool
        Whether to perform a proximity check before applying the constraint.
    proximityFactor : float
        The factor to multiply the particle characteristic length for proximity checking. The reach this gives is
        checked once per increment, so the particle and the boundary must not approach by more within one.
    interpolationLinearizedAboutCenter : bool
        False (default): measure the field at the point and distribute the force there with the shape functions at
        the point, N. True: with the particle's interpolation linearized about its center, G, with which the particle
        moves its own points (symmetric and conservative). See
        :meth:`~edelweissmeshfree.constraints.base.mpmconstraintbase.MPMConstraintBase.interpolationVectorAtPointOf`.
    """

    #: Carries nothing from one increment to the next.
    checkpointedState = {}

    #: It measures the penetration of the boundary at the particle's current position, on top of the increment, so it acts
    #: in an explicit analysis as well, where the increment is zero; see
    #: :attr:`~edelweissmeshfree.constraints.base.mpmconstraintbase.MPMConstraintBase.actsInExplicitAnalysis`.
    actsInExplicitAnalysis = True

    def __init__(
        self,
        name: str,
        particle: BaseParticle,
        component: int,
        boundaryPosition: float,
        model,
        location: str = "center",
        faceIDs: list[int] = None,
        vertexIDs: list[int] = None,
        velocity: float = 0.0,
        penaltyParameter: float = 1e5,
        doProximityCheck: bool = True,
        proximityFactor: float = 2.0,
        interpolationLinearizedAboutCenter: bool = False,
    ):
        self._name = name
        self.interpolationLinearizedAboutCenter = interpolationLinearizedAboutCenter
        self._field = "displacement"
        self._fieldSize = getFieldSize(self._field, model.domainSize)
        self._nodes = dict()

        self._component = component
        self.reactionForce = 0.0

        self._boundary = MovingCartesianBoundary(boundaryPosition, velocity)

        self._vertexIDs = vertexIDs
        self._faceIDs = faceIDs

        def _getConstraintLocations():
            """
            Get the coordinates of the constraint locations on the particle.

            Returns
            -------
            constraintLocation : list of np.ndarray
                The coordinates of the constraint locations.
            """

            if location == "center":
                constraintLocation = [particle.getCenterCoordinates()]
            elif location == "face":
                if self._faceIDs is None:
                    raise ValueError("faceID must be specified when location is 'face'.")
                if isinstance(self._faceIDs, int):
                    self._faceIDs = [self._faceIDs]
                constraintLocation = [particle.getFaceCoordinates(idx) for idx in self._faceIDs]
            elif location == "vertex":
                if self._vertexIDs is None:
                    raise ValueError("vertexID must be specified when location is 'vertex'.")
                if isinstance(self._vertexIDs, int):
                    self._vertexIDs = [self._vertexIDs]
                constraintLocation = [particle.getVertexCoordinates()[idx] for idx in self._vertexIDs]
            return constraintLocation

        self._getConstraintLocations = _getConstraintLocations
        domainSize = model.domainSize
        self._constrained_points = self._getConstraintLocations()
        self._particle = particle

        if component < 0 or component >= domainSize:
            raise ValueError(f"Component {component} is out of bounds for domain size {domainSize}.")

        # the side of the boundary the particle is on now, when the constraint is created
        positionNow = self._boundary.positionAt(model.time)

        # do a sanity check that all constrained points are on the same side of the boundary
        for constrained_point in self._constrained_points:
            constrained_point_j = constrained_point[self._component]
            if (constrained_point_j - positionNow) * (
                self._constrained_points[0][self._component] - positionNow
            ) < -1e-15:
                raise ValueError("All constrained points must be on the same side of the boundary.")

        self._orientation = 1.0 if positionNow > self._constrained_points[0][component] else -1.0

        self._penaltyParameter = penaltyParameter
        self._doProximityCheck = doProximityCheck

        if self._doProximityCheck:
            self._particleCharacteristicLength_x_proximityFactor = characteristicLength(particle) * proximityFactor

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
        return list()

    def getNumberOfAdditionalNeededScalarVariables(
        self,
    ) -> int:
        return 0

    def assignAdditionalScalarVariables(self, scalarVariables: list[ScalarVariable]):
        pass

    def updateConnectivity(self, model):
        nodes = {
            n: i
            for i, n in enumerate(sorted(set(kf.node for kf in self._particle.kernelFunctions), key=lambda n: n.label))
        }

        hasChanged = False
        if nodes != self._nodes:
            hasChanged = True

        self._nodes = nodes

        # get the current constrained points, as the particle may have moved
        self._constrained_points = self._getConstraintLocations()

        # within reach if one of the constrained points is close enough to the boundary, both where they are now, at the
        # last accepted time
        positionNow = self._boundary.positionAt(model.time)
        self.withinReach = not self._doProximityCheck or any(
            abs(constrained_point[self._component] - positionNow)
            <= self._particleCharacteristicLength_x_proximityFactor
            for constrained_point in self._constrained_points
        )

        if not self.active:
            self.reactionForce = 0.0

        return hasChanged

    def computeKernels(self, U_np: np.ndarray, dU: np.ndarray, P: np.ndarray, K: np.ndarray, timeStep: TimeStep):

        K_UU = K.reshape((self.nDof, self.nDof))

        i = self._component

        P_U_i = P[i :: self._fieldSize]
        dU_U_j = dU[i :: self._fieldSize]
        K_UU_ij = K_UU[i :: self._fieldSize, i :: self._fieldSize]

        penaltyForce = 0.0

        boundaryPosition = self._boundary.positionAt(timeStep.totalTime)

        for constrained_point in self._constrained_points:

            constrained_point_j = constrained_point[self._component]

            interpolation = self.interpolationVectorAtPointOf(self._particle, constrained_point).flatten()

            nodeIdcs = [self._nodes[kf.node] for kf in self._particle.kernelFunctions]

            deltaU_j = interpolation @ dU_U_j[nodeIdcs]

            g = self._orientation * (deltaU_j - (-constrained_point_j + boundaryPosition))

            if g < 0:
                # no penetration for this point, but other points may still penetrate
                continue

            penaltyForce += g * self._penaltyParameter

            dg_dU_j = interpolation * self._orientation
            P_U_i[nodeIdcs] += self._penaltyParameter * dg_dU_j * g
            K_UU_ij[np.ix_(nodeIdcs, nodeIdcs)] += self._penaltyParameter * np.outer(dg_dU_j, dg_dU_j)

        self.reactionForce = penaltyForce


def ParticlePenaltyContactCartesianBoundaryConstraintFactory(
    baseName: str,
    boundaryPosition: float,
    component: int,
    particleCollection: Iterable[BaseParticle] | EntityBasedSurface,
    field: str,
    model: MPMModel,
    location: str = "center",
    faceIDs: list[int] | int = None,
    vertexIDs: list[int] | int = None,
    penaltyParameter: float = 1e5,
    doProximityCheck: bool = True,
    proximityFactor: float = 2.0,
    interpolationLinearizedAboutCenter: bool = False,
    velocity: float = 0.0,
):
    """
    Factory function to create ParticlePenaltyWeakDirichlet constraints on a collection of particles.

    Parameters
    ----------
    baseName
        The base name for the constraints.
    boundaryPosition
        The position of the boundary along the specified component at the time 0, also for constraints that are created
        later; a moving boundary has moved on since.
    component
        The component (0 for x, 1 for y, 2 for z) of the boundary normal.
    particleCollection
        An iterable collection of particles or an EntityBasedSurface.
    field
        The field to be constrained.
    model
        The MPMModel instance.
    location
        The location on the particle to apply the constraint. Can be "center", "face", or "vertex".
    faceIDs
        The face ID(s) if location is "face".
    vertexIDs
        The vertex ID(s) if location is "vertex".
    penaltyParameter
        The penalty parameter for the constraint.
    doProximityCheck
        Whether to perform a proximity check before applying the constraint.
    proximityFactor
        The factor to multiply the particle characteristic length for proximity checking.
    interpolationLinearizedAboutCenter
        Passed to every constraint: False (default) the shape functions at the point, N; True the particle's
        interpolation linearized about its center, G.
    velocity
        The velocity of the boundary along the component, with which it moves through every step: at the total time
        ``t`` it is at ``boundaryPosition + velocity * t``.

    Returns
    -------
    dict
        A dictionary mapping constraint names to ParticlePenaltyWeakDirichlet instances.
    """

    constraints = dict()

    if isinstance(particleCollection, EntityBasedSurface):
        for faceID, particles in particleCollection.items():
            for i, p in enumerate(particles):
                name = f"{baseName}_face{faceID}_{i}"
                constraint = ParticlePenaltyContactCartesianBoundaryConstraint(
                    name,
                    p,
                    component,
                    boundaryPosition,
                    model,
                    location="face",
                    faceIDs=faceID,
                    penaltyParameter=penaltyParameter,
                    doProximityCheck=doProximityCheck,
                    proximityFactor=proximityFactor,
                    interpolationLinearizedAboutCenter=interpolationLinearizedAboutCenter,
                    velocity=velocity,
                )
                constraints[name] = constraint
        return constraints

    elif isinstance(particleCollection, Iterable):

        for i, p in enumerate(particleCollection):
            name = f"{baseName}_{i}"
            constraint = ParticlePenaltyContactCartesianBoundaryConstraint(
                name,
                p,
                component,
                boundaryPosition,
                model,
                location,
                faceIDs,
                vertexIDs,
                penaltyParameter=penaltyParameter,
                doProximityCheck=doProximityCheck,
                proximityFactor=proximityFactor,
                interpolationLinearizedAboutCenter=interpolationLinearizedAboutCenter,
                velocity=velocity,
            )
            constraints[name] = constraint

        return constraints

    else:
        raise TypeError("particleCollection must be a list of particles or an EntityBasedSurface.")
