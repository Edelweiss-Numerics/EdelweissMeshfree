from collections.abc import Callable, Iterable

import numpy as np
from edelweissfe.config.phenomena import getFieldSize
from edelweissfe.surfaces.entitybasedsurface import EntityBasedSurface
from edelweissfe.timesteppers.timestep import TimeStep
from edelweissfe.variables.scalarvariable import ScalarVariable

from edelweissmeshfree.constraints.base.mpmconstraintbase import MPMConstraintBase
from edelweissmeshfree.constraints.base.penaltyspringsexplicit import (
    GRADIENT_WITHOUT_DIRECTION,
)
from edelweissmeshfree.models.mpmmodel import MPMModel
from edelweissmeshfree.particles.base.baseparticle import (
    BaseParticle,
    characteristicLength,
)


class ParticlePenaltyContactImplicitSurfaceConstraint(MPMConstraintBase):
    """
    Penalty contact constraint for arbitrary implicit surfaces.

    Parameters
    ----------
    name
        The name of this constraint.
    particle
        The particle to which the constraint is applied.
    implicit_function : function
        Returns signed distance. Convention: Negative = Inside (Penetration).
    gradient_function : function
        Returns gradient vector. Convention: Points OUTWARD (Normal).
    model
        The MPM model instance.
    location
        Where the constraint acts on the particle: at its "center", at the faces given by faceIDs ("face"), or at the
        vertices given by vertexIDs ("vertex").
    faceIDs
        The face ID(s) if location is "face"; face IDs start (Abaqus convention) at 1.
    vertexIDs
        The vertex ID(s) if location is "vertex".
    penaltyParameter
        The penalty stiffness parameter.
    doProximityCheck
        If True, the constraint is only active while one of its points is close to the surface.
    proximityFactor
        How close, as a multiple of the particle's characteristic length.
    interpolationLinearizedAboutCenter
        False (default): measure the field at the point and distribute the force there with the shape functions at
        the point, N. True: with the particle's interpolation linearized about its center, G, with which the particle
        moves its own points (symmetric and conservative). See
        :meth:`~edelweissmeshfree.constraints.base.mpmconstraintbase.MPMConstraintBase.interpolationVectorAtPointOf`.
    """

    #: Carries nothing from one increment to the next.
    checkpointedState = {}

    #: It measures the penetration of the surface at the particle's current position, on top of the increment, so it acts
    #: in an explicit analysis as well, where the increment is zero; see
    #: :attr:`~edelweissmeshfree.constraints.base.mpmconstraintbase.MPMConstraintBase.actsInExplicitAnalysis`.
    actsInExplicitAnalysis = True

    def __init__(
        self,
        name: str,
        particle: BaseParticle,
        implicit_function: Callable[[np.ndarray], float],
        gradient_function: Callable[[np.ndarray], np.ndarray],
        model: MPMModel,
        location: str = "center",
        faceIDs: list[int] = None,
        vertexIDs: list[int] = None,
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

        self._implicit_function = implicit_function
        self._gradient_function = gradient_function

        self.reactionForce = 0.0

        def _getConstraintLocations():
            if location == "center":
                constraintLocation = [particle.getCenterCoordinates()]
            elif location == "face":
                if faceIDs is None:
                    raise ValueError("faceID must be specified when location is 'face'.")
                ids = [faceIDs] if isinstance(faceIDs, int) else faceIDs
                constraintLocation = [particle.getFaceCoordinates(idx) for idx in ids]
            elif location == "vertex":
                if vertexIDs is None:
                    raise ValueError("vertexID must be specified when location is 'vertex'.")
                ids = [vertexIDs] if isinstance(vertexIDs, int) else vertexIDs
                constraintLocation = [particle.getVertexCoordinates()[idx] for idx in ids]
            return constraintLocation

        self._getConstraintLocations = _getConstraintLocations
        self._constrained_points = self._getConstraintLocations()
        self._particle = particle

        self._penaltyParameter = penaltyParameter
        self._doProximityCheck = doProximityCheck

        if self._doProximityCheck:
            self._particleCharacteristicLength_x_proximityFactor = characteristicLength(particle) * proximityFactor

    @property
    def name(self) -> str:
        return self._name

    @property
    def nodes(self) -> list:
        return self._nodes

    @property
    def fields(self) -> list:
        return [[self._field] for _ in self._nodes]

    @property
    def nDof(self) -> int:
        return len(self._nodes) * self._fieldSize

    @property
    def scalarVariables(self) -> list:
        return list()

    def getNumberOfAdditionalNeededScalarVariables(self) -> int:
        return 0

    def assignAdditionalScalarVariables(self, scalarVariables: list[ScalarVariable]):
        pass

    def updateConnectivity(self, model):
        # nodes = {n: i for i, n in enumerate(set(kf.node for kf in self._particle.kernelFunctions))}
        nodes = [kf.node for kf in self._particle.kernelFunctions]
        hasChanged = nodes != self._nodes
        self._nodes = nodes
        self._constrained_points = self._getConstraintLocations()

        # within reach if one of the constrained points is close enough to the surface
        self.withinReach = not self._doProximityCheck or any(
            self._implicit_function(p_coord) < self._particleCharacteristicLength_x_proximityFactor
            for p_coord in self._constrained_points
        )

        if not self.active:
            self.reactionForce = 0.0

        return hasChanged

    def computeKernels(self, U_np: np.ndarray, dU: np.ndarray, P: np.ndarray, K: np.ndarray, timeStep: TimeStep):
        K_UU = K.reshape((self.nDof, self.nDof))

        # the force of this evaluation, summed over the points in contact
        self.reactionForce = 0.0

        for constrained_point in self._constrained_points:

            # 1. Geometry at t_n
            current_dist = self._implicit_function(constrained_point)
            grad = self._gradient_function(constrained_point)

            grad_norm = np.linalg.norm(grad)
            if not grad_norm > GRADIENT_WITHOUT_DIRECTION:
                # no normal, no direction to push the point: no spring, as in the explicit variant. Asked this way
                # round, it also holds for a gradient that is not a number, e.g. (x - c) / |x - c| at the center c of a
                # sphere.
                continue
            normal = grad / grad_norm

            # 2. Kinematics (Displacement Increment)
            interpolation = self.interpolationVectorAtPointOf(self._particle, constrained_point).flatten()

            deltaU_point = interpolation @ dU.reshape((-1, self._fieldSize))

            constraint_vec = -normal
            g = -current_dist + np.dot(constraint_vec, deltaU_point)

            if g < 0:
                continue

            dg_dU = np.zeros(len(dU.flatten()))
            for i in range(len(self._nodes)):

                start_idx = i * self._fieldSize
                dg_dU[start_idx : start_idx + self._fieldSize] = interpolation[i] * constraint_vec

            # the penalty spring of this point: its force and its stiffness
            P += self._penaltyParameter * dg_dU * g
            K_UU += self._penaltyParameter * np.outer(dg_dU, dg_dU)

            self.reactionForce += self._penaltyParameter * g


def ParticlePenaltyContactImplicitSurfaceConstraintFactory(
    baseName: str,
    implicit_function: Callable[[np.ndarray], float],
    gradient_function: Callable[[np.ndarray], np.ndarray],
    particleCollection: Iterable[BaseParticle] | EntityBasedSurface,
    model: MPMModel,
    location: str = "center",
    faceIDs: list[int] | int = None,
    vertexIDs: list[int] | int = None,
    penaltyParameter: float = 1e5,
    doProximityCheck: bool = True,
    proximityFactor: float = 2.0,
    interpolationLinearizedAboutCenter: bool = False,
):
    constraints = dict()

    if isinstance(particleCollection, EntityBasedSurface):
        for faceID, particles in particleCollection.items():
            for i, p in enumerate(particles):
                name = f"{baseName}_face{faceID}_{i}"
                constraints[name] = ParticlePenaltyContactImplicitSurfaceConstraint(
                    name,
                    p,
                    implicit_function,
                    gradient_function,
                    model,
                    location="face",
                    faceIDs=faceID,
                    penaltyParameter=penaltyParameter,
                    doProximityCheck=doProximityCheck,
                    proximityFactor=proximityFactor,
                    interpolationLinearizedAboutCenter=interpolationLinearizedAboutCenter,
                )
        return constraints

    elif isinstance(particleCollection, Iterable):
        for i, p in enumerate(particleCollection):
            name = f"{baseName}_{i}"
            constraints[name] = ParticlePenaltyContactImplicitSurfaceConstraint(
                name,
                p,
                implicit_function,
                gradient_function,
                model,
                location,
                faceIDs,
                vertexIDs,
                penaltyParameter,
                doProximityCheck,
                proximityFactor,
                interpolationLinearizedAboutCenter=interpolationLinearizedAboutCenter,
            )
        return constraints

    else:
        raise TypeError("particleCollection must be a list of particles or an EntityBasedSurface.")
