from collections.abc import Callable, Iterable

import numpy as np
from edelweissfe.surfaces.entitybasedsurface import EntityBasedSurface
from edelweissfe.timesteppers.timestep import TimeStep

from edelweissmeshfree.constraints.base.penaltyspringsexplicit import (
    PenaltySpringsOnPointsOfParticlesExplicit,
)
from edelweissmeshfree.constraints.base.pointsofparticles import particlesPerLocation
from edelweissmeshfree.models.mpmmodel import MPMModel
from edelweissmeshfree.particles.base.baseparticle import BaseParticle


class ParticlePenaltyContactImplicitSurfaceConstraintExplicit(PenaltySpringsOnPointsOfParticlesExplicit):
    """
    Penalty contact constraint for arbitrary implicit surfaces in EXPLICIT simulations: the surface gives the signed
    distance of a point (:meth:`_gapsOfPoints`), its gradient (:meth:`_gradientsOfTheGaps`) and its reach
    (:meth:`_arePointsWithin`); the force and the bound of its stiffness for the critical time step are those of
    :class:`~edelweissmeshfree.constraints.base.penaltyspringsexplicit.PenaltySpringsOnPointsOfParticlesExplicit`.

    Parameters
    ----------
    particles
        The particles to which the constraint is applied.
    implicit_function
        Returns signed distance. Convention: Negative = Inside (Penetration).
    gradient_function
        Returns gradient vector. Convention: Points OUTWARD (Normal).
    model
        The MPM model instance.
    location
        Where to apply the constraint on every particle: "center", "face", or "vertex".
    faceIDs
        List of face IDs to apply constraint if location is "face".
    vertexIDs
        List of vertex IDs to apply constraint if location is "vertex".
    penaltyParameter
        The penalty stiffness parameter. Higher values reduce penetration but can cause numerical issues.
    doProximityCheck
        If True, a particle takes part only while it is within a certain proximity to the surface.
    proximityFactor
        Multiplier for the proximity distance threshold, based on particle size. Default is 2.
    interpolationLinearizedAboutCenter
        False (default): measure the field at the point and distribute the force there with the shape functions at
        the point, N. True: with the particle's interpolation linearized about its center, G, with which the particle
        moves its own points (symmetric and conservative). See
        :meth:`~edelweissmeshfree.constraints.base.mpmconstraintbase.MPMConstraintBase.interpolationVectorAtPointOf`.
    """

    def __init__(
        self,
        name: str,
        particles: Iterable[BaseParticle],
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
        self._implicit_function = implicit_function
        self._gradient_function = gradient_function
        super().__init__(
            name,
            particles,
            model,
            location,
            faceIDs,
            vertexIDs,
            penaltyParameter,
            doProximityCheck,
            proximityFactor,
            interpolationLinearizedAboutCenter,
        )

    def _arePointsWithinReach(self, reachOfPoints: np.ndarray, time: float) -> np.ndarray:
        """Whether the signed distance of each point to the surface is below its reach.

        Parameters
        ----------
        reachOfPoints
            The reach of each point of the constraint.
        time
            The total time; unused, the surface does not move.

        Returns
        -------
        np.ndarray
            One truth value per point.
        """

        return self._signedDistancesAt(self._coordinates) < reachOfPoints

    def _gapsOfPoints(self, pointIndices: np.ndarray, timeStep: TimeStep) -> np.ndarray:
        """The signed distance of each point to the surface, negative inside it.

        Parameters
        ----------
        pointIndices
            The indices of the points.
        timeStep
            The time step; unused, the surface does not move.

        Returns
        -------
        np.ndarray
            The signed distances.
        """

        return self._signedDistancesAt(self._coordinates[pointIndices])

    def _signedDistancesAt(self, coordinates: np.ndarray) -> np.ndarray:
        """The signed distance to the surface at each of the given positions.

        Parameters
        ----------
        coordinates
            The positions, one row each.

        Returns
        -------
        np.ndarray
            The signed distances, negative inside the surface.
        """

        return np.array([self._implicit_function(x) for x in coordinates], dtype=float)

    def _gradientsOfTheGaps(self, pointIndices: np.ndarray) -> np.ndarray:
        """The gradient of the signed distance at each point, pointing out of the surface.

        Parameters
        ----------
        pointIndices
            The indices of the points.

        Returns
        -------
        np.ndarray
            The gradients, one row each.
        """

        return np.array([self._gradient_function(x) for x in self._coordinates[pointIndices]], dtype=float).reshape(
            (len(pointIndices), self._fieldSize)
        )


def ParticlePenaltyContactImplicitSurfaceConstraintExplicitFactory(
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
    """
    Create the :class:`ParticlePenaltyContactImplicitSurfaceConstraintExplicit` of a collection of particles: one
    constraint for all of them, or, if the collection is a surface, one per face.

    Parameters
    ----------
    baseName
        The name of the constraint; for a surface, followed by the face.
    implicit_function
        Function that returns signed distance. Convention: Negative = Inside (Penetration).
    gradient_function
        Function that returns gradient vector. Convention: Points OUTWARD (Normal).
    particleCollection
        Either a list of particles or an EntityBasedSurface.
    model
        The MPM model instance.
    location
        Where to apply the constraint on every particle: "center", "face", or "vertex".
    faceIDs
        List of face IDs to apply constraint if location is "face". Ignored if particleCollection
        is an EntityBasedSurface, which names its faces.
    vertexIDs
        List of vertex IDs to apply constraint if location is "vertex".
    penaltyParameter
        The penalty stiffness parameter. Higher values reduce penetration but can cause numerical issues.
    doProximityCheck
        If True, a particle takes part only while it is within a certain proximity to the surface.
    proximityFactor
        Multiplier for the proximity distance threshold, based on particle size. Default is 2.
    interpolationLinearizedAboutCenter
        Passed to every constraint: False (default) the shape functions at the point, N; True the particle's
        interpolation linearized about its center, G.
    """

    constraints = dict()
    for suffix, (particles, locationOnParticles, faces) in particlesPerLocation(
        particleCollection, location, faceIDs
    ).items():
        name = baseName + suffix
        constraints[name] = ParticlePenaltyContactImplicitSurfaceConstraintExplicit(
            name,
            particles,
            implicit_function,
            gradient_function,
            model,
            locationOnParticles,
            faces,
            vertexIDs,
            penaltyParameter,
            doProximityCheck,
            proximityFactor,
            interpolationLinearizedAboutCenter,
        )
    return constraints
