from collections.abc import Iterable

import numpy as np
from edelweissfe.surfaces.entitybasedsurface import EntityBasedSurface
from edelweissfe.timesteppers.timestep import TimeStep

from edelweissmeshfree.constraints.base.movingcartesianboundary import (
    MovingCartesianBoundary,
)
from edelweissmeshfree.constraints.base.penaltyspringsexplicit import (
    PenaltySpringsOnPointsOfParticlesExplicit,
)
from edelweissmeshfree.constraints.base.pointsofparticles import particlesPerLocation
from edelweissmeshfree.models.mpmmodel import MPMModel
from edelweissmeshfree.particles.base.baseparticle import BaseParticle


class ParticlePenaltyCartesianBoundaryConstraintExplicit(PenaltySpringsOnPointsOfParticlesExplicit):
    r"""
    This class implements a Penalty contact boundary constraint for EXPLICIT simulations.
    It prevents particles from penetrating a defined boundary surface by applying
    penalty forces directly to the grid nodes. One constraint holds all particles that meet the boundary.

    The constraint is applied based on the current positions of the particles relative to the boundary.
    If a point of a particle has penetrated, the penalty force on it is

    .. math::

        \boldsymbol{F}_{\mathrm{penalty}} = -k\, g\, \boldsymbol{n},

    where :math:`g < 0` is the gap of the point to the boundary, :math:`k` the penalty parameter and
    :math:`\boldsymbol{n}` the unit normal pointing away from the boundary, the gradient of the gap. The force and the
    bound of its stiffness for the critical time step are those of
    :class:`~edelweissmeshfree.constraints.base.penaltyspringsexplicit.PenaltySpringsOnPointsOfParticlesExplicit`; the
    boundary gives the gap (:meth:`_gapsOfPoints`), its gradient (:meth:`_gradientsOfTheGaps`) and its reach
    (:meth:`_arePointsWithin`).

    Parameters
    ----------
    name : str
        Name of the constraint.
    particles : Iterable[BaseParticle]
        The particles to which the constraint is applied. Each is held on the side of the boundary it is on when the
        constraint is created.
    component : int
        The component (0 for x, 1 for y, 2 for z) of the displacement field.
    boundaryPosition : float
        The position of the boundary along the specified component at the time 0, also for a constraint that is created
        later; a moving boundary has moved on since.
    model : MPMModel
        The simulation model.
    location : str
        The location on every particle to apply the constraint ("center", "face", "vertex").
    faceIDs : list[int]
        The face IDs if location is "face".
    vertexIDs : list[int]
        The vertex IDs if location is "vertex".
    velocity : float
        The velocity of the boundary along the constrained component: at the total time ``t`` the boundary is at
        ``boundaryPosition + velocity * t``. It moves through every step
        (:class:`~edelweissmeshfree.constraints.base.movingcartesianboundary.MovingCartesianBoundary`).
    penaltyParameter : float
        The penalty stiffness.
    doProximityCheck : bool
        Whether to perform a proximity check to deactivate distant constraints.
    proximityFactor : float
        The factor for proximity checking distance. The reach this gives is checked once per increment, so a particle
        and the boundary must not approach by more within one.
    interpolationLinearizedAboutCenter : bool
        False (default): measure the field at the point and distribute the force there with the shape functions at
        the point, N. True: with the particle's interpolation linearized about its center, G, with which the particle
        moves its own points (symmetric and conservative). See
        :meth:`~edelweissmeshfree.constraints.base.mpmconstraintbase.MPMConstraintBase.interpolationVectorAtPointOf`.
    """

    def __init__(
        self,
        name: str,
        particles: Iterable[BaseParticle],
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
        self._component = component
        self._boundary = MovingCartesianBoundary(boundaryPosition, velocity)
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

        domainSize = model.domainSize
        if component < 0 or component >= domainSize:
            raise ValueError(f"Component {component} is out of bounds for domain size {domainSize}.")

        # The side of the boundary each particle is on now, when the constraint is created: 1.0 if the boundary is above
        # the particle, -1.0 if it is below.
        distancesAlongTheAxis = (self._coordinates[:, component] - self._boundary.positionAt(model.time)).reshape(
            (-1, self._points.nPointsPerParticle)
        )
        distanceOfTheFirstPoint = distancesAlongTheAxis[:, 0]
        if np.any(distancesAlongTheAxis * distanceOfTheFirstPoint[:, None] < -1e-15):
            raise ValueError("All constrained points of a particle must be on the same side of the boundary.")
        self._orientationOfPoint = np.repeat(
            np.where(distanceOfTheFirstPoint < 0.0, 1.0, -1.0), self._points.nPointsPerParticle
        )

    def _arePointsWithinReach(self, reachOfPoints: np.ndarray, time: float) -> np.ndarray:
        """Whether each point is within its reach of the boundary where it is at a time, on either side.

        Parameters
        ----------
        reachOfPoints
            The reach of each point of the constraint.
        time
            The total time the points are at, for the position of the moving boundary.

        Returns
        -------
        np.ndarray
            One truth value per point.
        """

        return np.abs(self._coordinates[:, self._component] - self._boundary.positionAt(time)) <= reachOfPoints

    def _gapsOfPoints(self, pointIndices: np.ndarray, timeStep: TimeStep) -> np.ndarray:
        """The gaps of points to the boundary where it is at the end of a time step, negative beyond it: the boundary
        above the particle of the point (orientation 1.0) or below it (-1.0).

        Parameters
        ----------
        pointIndices
            The indices of the points.
        timeStep
            The time step, for the position of the moving boundary.

        Returns
        -------
        np.ndarray
            The gaps.
        """

        boundaryPosition = self._boundary.positionAt(timeStep.totalTime)
        return -self._orientationOfPoint[pointIndices] * (
            self._coordinates[pointIndices, self._component] - boundaryPosition
        )

    def _gradientsOfTheGaps(self, pointIndices: np.ndarray) -> np.ndarray:
        """The gradient of the gap of each point: the unit vector along the component the boundary is normal to,
        pointing away from the boundary to the side its particle is held on.

        Parameters
        ----------
        pointIndices
            The indices of the points.

        Returns
        -------
        np.ndarray
            The gradients, one row each.
        """

        gradients = np.zeros((len(pointIndices), self._fieldSize))
        gradients[:, self._component] = -self._orientationOfPoint[pointIndices]
        return gradients


def ParticleExplicitPenaltyCartesianBoundaryConstraintFactory(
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
    Create the :class:`ParticlePenaltyCartesianBoundaryConstraintExplicit` of a collection of particles: one constraint
    for all of them, or, if the collection is a surface, one per face. ``boundaryPosition`` is the position of the
    boundary at the time 0, also for constraints that are created later; with the ``velocity`` it moves through every
    step, to ``boundaryPosition + velocity * t`` at the total time ``t``.
    """

    constraints = dict()
    for suffix, (particles, locationOnParticles, faces) in particlesPerLocation(
        particleCollection, location, faceIDs
    ).items():
        name = baseName + suffix
        constraints[name] = ParticlePenaltyCartesianBoundaryConstraintExplicit(
            name,
            particles,
            component,
            boundaryPosition,
            model,
            locationOnParticles,
            faces,
            vertexIDs,
            penaltyParameter=penaltyParameter,
            doProximityCheck=doProximityCheck,
            proximityFactor=proximityFactor,
            interpolationLinearizedAboutCenter=interpolationLinearizedAboutCenter,
            velocity=velocity,
        )
    return constraints
