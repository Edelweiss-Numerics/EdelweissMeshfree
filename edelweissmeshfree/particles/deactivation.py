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
"""
In an explicit analysis of a fracture or a perforation, a particle whose material is fully damaged carries no stress any
more, but it keeps its mass, which still resists what pushes it by inertia. Its material adds nothing to the solution
but cost, and nothing resists its deformation any more: a crushed or stretched particle may turn inside out, or collapse
the critical time step of the whole analysis. Such a particle is therefore **deactivated**
(:meth:`~edelweissmeshfree.particles.base.baseparticle.BaseParticle.deactivate`): from then on it is a mass that moves
with the nodes, without a stress. It

- stays in the averaging of the nonlocal fields of a gradient-enhanced particle, with the local field it had: without
  it, the nonlocal field would fall in the particles around it, and with it a damage that follows the field;
- keeps its mass (its lumped inertia, damping and momentum are those of an active particle);
- computes no stress and calls its material no more: it adds no force on the displacement, and it takes part in the
  critical time step with the nonlocal averaging only, and only at the nodes that an active particle reaches as well;
- moves rigidly with the increment at its center, keeping its shape (its deformation gradient stays as it was), so it
  cannot turn inside out;
- moves its own points (vertices, points on its faces) with its center, so that a support or a contact on them still
  acts on it, conservatively.

**Nodes that only deactivated particles reach.** No active particle reads the nonlocal fields there, e.g. in the debris
of a perforation. ``NED`` does not integrate them at these nodes: the discrete system gives such a node no inertia and no
damping of its nonlocal fields
(:meth:`~edelweissmeshfree.models.mpmdiscretesystem.MPMDiscreteSystem.assembleLumpedMassOfEntitiesWithOwnInertia`), so
their increment is zero until an active particle reaches the node. Exception: if no active particle has the field any
more, it is integrated at all its nodes, since ``NED`` refuses a field without any inertia or damping. The displacement
of these nodes is integrated as everywhere: the particles keep their mass and move on.

The reason is the time step. At a node :math:`A`, the averaging of a nonlocal field has the stiffness and the damping

.. math::

    K_{AA} = \\sum_p \\left( T_A N_A + c\\, \\nabla T_A \\cdot \\nabla N_A \\right) V_{0,p} , \\qquad
    C_A = \\sum_p \\eta\\, T_A(\\boldsymbol{x}_p)\\, V_{0,p} ,

with the square :math:`c` of the nonlocal radius and the viscosity :math:`\\eta`. Forward Euler allows at most
:math:`\\Delta t = 2\\, C_A / K_{AA}`, and the central differences of a field with the micro-inertia :math:`m_A` at most
:math:`2 \\sqrt{m_A / K_{AA}}`. The damping and the inertia are lumped with the test function at the center of the
particle, but the gradients are smoothed over its faces. If the support of the node covers a face and hardly the center,
:math:`T_A(\\boldsymbol{x}_p) \\to 0` while :math:`\\nabla T_A` stays, and :math:`\\Delta t \\to 0`: one deactivated,
strongly stretched particle would slow down the whole analysis, for a field that nothing reads. A node that an active
particle reaches as well is integrated, so it can still limit the time step if all its particles hardly cover it (see
Marmot's page, ``describeStiffness``).

What a deactivated particle does is Marmot's: `Deactivated Particles
<https://materialmodelingtoolbox.github.io/Marmot/pages/features/particledeactivation.html>`_. When a particle is
deactivated is the model's: a :class:`ParticleDeactivation` in :attr:`~edelweissmeshfree.models.mpmmodel.MPMModel.particleDeactivations`
deactivates the particles of a set once a state of theirs reaches a threshold, e.g. the damage of their material,
whenever the model accepts the state of its particles
(:meth:`~edelweissmeshfree.models.mpmmodel.MPMModel.acceptTheStateOfTheEntities`): once per increment, at the state
the increment has reached. The deactivation is part of the particle's state, so a restart restores it, and an output of
the particle's result ``deactivated`` (1 or 0) shows where it is.

Deactivation is for explicit analyses (EdelweissFE's ``NED``): a deactivated particle refuses an implicit increment, since
the nodes that only deactivated particles reach would have no stiffness.

.. code-block:: python

    model.particleDeactivations.append(
        ParticleDeactivation("fully damaged", model.particleSets["slab_all"], "omega", 0.95)
    )
"""

import numpy as np

from edelweissmeshfree.fieldoutput.mpresultcollector import MaterialPointResultCollector
from edelweissmeshfree.particles.base.baseparticle import BaseParticle


class ParticleDeactivation:
    """Deactivate the particles of a set, for good, once a state of theirs reaches a threshold.

    The criterion is :math:`\\max_k s_k \\ge s_\\mathrm{threshold}` over the components :math:`s_k` of the state
    ``stateName`` of the particle (of its material point, read through
    :meth:`~edelweissmeshfree.particles.base.baseparticle.BaseParticle.getResultArray`), e.g. ``"omega"``, the damage of
    a damage-plasticity material, at the value its material caps it at. It is checked for the particles that are still
    active whenever the model accepts the state of its particles; a particle once deactivated stays so.

    Parameters
    ----------
    name
        The name of the deactivation.
    particles
        The particles it watches.
    stateName
        The name of the state of the particles the criterion reads.
    threshold
        The value of the state at which a particle is deactivated.

    Raises
    ------
    ValueError
        If there are no particles to watch.
    """

    def __init__(self, name: str, particles: list[BaseParticle], stateName: str, threshold: float):
        if not particles:
            raise ValueError(f"The particle deactivation {name} watches no particle.")
        self.name = name
        self.stateName = stateName
        self.threshold = threshold
        self._particles = list(particles)
        self._states = MaterialPointResultCollector(self._particles, stateName)
        self._deactivated = MaterialPointResultCollector(self._particles, "deactivated")

    @property
    def numberOfDeactivatedParticles(self) -> int:
        """The number of its particles that are deactivated, read from their state."""

        return int(np.count_nonzero(self._deactivated.getCurrentResults()[:, 0]))

    def deactivateTheParticlesThatMeetTheCriterion(self) -> int:
        """Deactivate the active particles whose state has reached the threshold, at the state they have accepted.

        Returns
        -------
        int
            The number of particles deactivated now.
        """

        reached = np.max(self._states.getCurrentResults(), axis=1) >= self.threshold
        active = self._deactivated.getCurrentResults()[:, 0] == 0.0
        toDeactivate = np.flatnonzero(reached & active)
        for index in toDeactivate:
            self._particles[index].deactivate()
        return len(toDeactivate)
