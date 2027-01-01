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

import copy

import h5py
from edelweissfe.config.phenomena import getFieldSize, phenomena
from edelweissfe.journal.journal import Journal
from edelweissfe.models.change import Change
from edelweissfe.models.femodel import FEModel
from edelweissfe.numerics.dofnumbering import DofNumbering
from edelweissfe.numerics.parallelizationutilities import (
    floatsOfThisThread,
    mapChunksInParallel,
)
from edelweissfe.sets.elementset import ElementSet
from edelweissfe.sets.nodeset import NodeSet
from edelweissfe.utils.exceptions import RestartError
from edelweissfe.variables.fieldvariable import FieldVariable
from prettytable import PrettyTable

from edelweissmeshfree.fields.nodefield import MPMNodeField
from edelweissmeshfree.models.mpmdiscretesystem import MPMDiscreteSystem
from edelweissmeshfree.numerics.doflocations import MPMDofLocations
from edelweissmeshfree.sets.cellelementset import CellElementSet
from edelweissmeshfree.sets.cellset import CellSet
from edelweissmeshfree.sets.materialpointset import MaterialPointSet
from edelweissmeshfree.sets.particleset import ParticleSet


class MPMModel(FEModel):
    """This is is a standard mpm model tree.
    It takes care of the correct number of variables,
    for nodes and scalar degrees of freedom, and it manages the fields.

    Parameters
    ----------
    dimension
        The dimension of the model.
    axisymmetric
        True if the model is the section r-z of a body of revolution, see
        :attr:`~edelweissfe.models.femodel.FEModel.axisymmetric`; its particles must be axisymmetric ones, and it
        takes no material points, cells or cell elements, which integrate over the section, not over the rings
        (:meth:`prepareYourself`).
    """

    identification = "MPMModel"

    def __init__(self, dimension: int, axisymmetric: bool = False):
        self.cells = {}  #: The collection of Cells in the present model.
        self.cellSets = {}  #: The collection of CellSets in the present model.
        self.materialPoints = {}  #: The collection of MaterialPoints in the present model.
        self.materialPointSets = {}  #: The collection of MaterialPointSets in the present model.
        self.cellElements = {}  #: The collection of CellElements in the present model.
        self.cellElementSets = {}  #: The collection of CellElementSets in the present model.
        self.particles = {}  #: The collection of Particles in the present model.
        self.particleSets = {}  #: The collection of ParticleSets in the present model.
        self.meshfreeKernelFunctions = {}  #: The collection of MeshfreeKernelFunctions in the present model.
        self.particleKernelDomains = {}  #: The collection of ParticleKernelDomains in the present model.
        self.vertexSets = {}  #: The collection of VertexSets for per particle in the present model.
        #: The managers that assign the material points to the cells they lie in, see :meth:`updateConnectivity`.
        self.mpmManagers = []
        #: The managers that assign the particles to the kernel functions they reach, see :meth:`updateConnectivity`.
        self.particleManagers = []
        #: The variationally consistent integration managers, which correct the particles' test functions after every
        #: update of the connectivity, see :meth:`updateConnectivity`.
        self.vciManagers = []
        #: The deactivations of particles (:class:`~edelweissmeshfree.particles.deactivation.ParticleDeactivation`),
        #: which deactivate the particles that meet their criterion whenever the particles have accepted their state,
        #: see :meth:`acceptTheStateOfTheEntities`.
        self.particleDeactivations = []

        super().__init__(dimension, axisymmetric)

    def _populateNodeFieldVariablesFromCells(
        self,
    ):
        """Creates FieldVariables on Nodes depending on the all
        MaterialPointCells .
        """
        for cell in self.cells.values():
            for node, nodeFields in zip(cell.nodes, cell.fields):
                for field in nodeFields:
                    if field not in node.fields:
                        node.fields[field] = FieldVariable(node, field)

    def _populateNodeFieldVariablesFromCellElements(
        self,
    ):
        """Creates FieldVariables on Nodes depending on the all
        MaterialPointCells .
        """
        for cellElement in self.cellElements.values():
            for node, nodeFields in zip(cellElement.nodes, cellElement.fields):
                for field in nodeFields:
                    if field not in node.fields:
                        node.fields[field] = FieldVariable(node, field)

    def _populateNodeFieldVariablesFromParticleKernelDomains(
        self,
    ):
        """Creates FieldVariables on Nodes depending on the all defined particle-kernel interactions.
        For particles and kernels, the situation is a bit more complicated compared to elements or cells:
        Unlike for elements or cells, there is no direct connection between a particle and a node.
        Hence, the fields on the nodes are not necessarily known at the beginning of simulation.

        For this reason, we force the user to tell us which particles (which have fields) are interacting with which kernelfunctions during the simulation.
        """

        for particleKernelInteraction in self.particleKernelDomains.values():
            theFields = particleKernelInteraction.particles[
                0
            ].baseFields  # TODO: We assume that all particles have the same fields; let's change this later
            for field in theFields:
                for kf in particleKernelInteraction.meshfreeKernelFunctions:
                    if field not in kf.node.fields:
                        kf.node.fields[field] = FieldVariable(kf.node, field)

    def _prepareVariablesAndFields(self, journal):
        """Prepare all variables and fields for a simulation.

        Parameters
        ----------
        journal
            The journal instance.
        """
        if self.cells:
            journal.message("Activating fields on Nodes from Cells", self.identification)
            self._populateNodeFieldVariablesFromCells()
        if self.cellElements:
            journal.message("Activating fields on Nodes from CellElements", self.identification)
            self._populateNodeFieldVariablesFromCellElements()
        if self.particleKernelDomains:
            journal.message("Activating fields on Nodes from Particles", self.identification)
            self._populateNodeFieldVariablesFromParticleKernelDomains()

        return super()._prepareVariablesAndFields(journal)

    def _prepareMaterialPoints(self, journal: Journal):
        """Initialize the material points for a simulation. They carry their material from their creation; the
        sections are assigned to the finite elements by :meth:`~edelweissfe.models.femodel.FEModel.prepareYourself`.
        An axisymmetric model takes none: the material points, cells and cell elements of EdelweissMeshfree integrate
        over the section, not over the rings about the axis, and their forces would not balance the ring forces of the
        elements, particles and contact points next to them.

        Parameters
        ----------
        journal
            The journal instance.

        Raises
        ------
        ValueError
            If the model is axisymmetric and holds material points, cells or cell elements.
        """
        if self.axisymmetric and (self.materialPoints or self.cells or self.cellElements):
            raise ValueError(
                f"The model is axisymmetric (MPMModel(..., axisymmetric=True)), but it holds {len(self.materialPoints)} "
                f"material points, {len(self.cells)} cells and {len(self.cellElements)} cell elements: these integrate "
                "over the section, not over the rings about the axis; an axisymmetric model takes axisymmetric "
                "particles and elements only."
            )
        for mp in self.materialPoints.values():
            mp.initializeYourself()

    def _prepareParticles(self, journal: Journal):
        """Initialize the particles for a simulation, once they are known to integrate as the model does: an
        axisymmetric model integrates over the rings about the axis, and so must its particles
        (:attr:`~edelweissmeshfree.particles.base.baseparticle.BaseParticle.axisymmetric`), and a plane or a 3D model
        holds no axisymmetric particle.

        Parameters
        ----------
        journal
            The journal instance.

        Raises
        ------
        ValueError
            If a particle is axisymmetric and the model is not, or vice versa.
        """

        numbersOfOtherParticles = [p.number for p in self.particles.values() if p.axisymmetric != self.axisymmetric]
        if numbersOfOtherParticles:
            modelKind = "axisymmetric" if self.axisymmetric else "not axisymmetric"
            particleKind = "not axisymmetric" if self.axisymmetric else "axisymmetric"
            raise ValueError(
                f"The model is {modelKind} (MPMModel(..., axisymmetric={self.axisymmetric})), but "
                f"{len(numbersOfOtherParticles)} of its particles are {particleKind} (e.g. particle "
                f"{numbersOfOtherParticles[0]}): in an axisymmetric model every "
                "particle integrates over the rings about the axis (Marmot's '<name>/Axisymmetric/<shape>' particles), "
                "in any other model none does."
            )

        for p in self.particles.values():
            p.initializeYourself()

    def prepareYourself(self, journal: Journal):
        """Prepare the model for a simulation.
        Creates the variables, bundles the fields,
        and initializes elements.


        Parameters
        ----------
        journal
            The journal instance.
        """

        self.nodeSets["all"] = NodeSet("all", self.nodes.values())
        self.elementSets["all"] = ElementSet("all", self.elements.values())
        self.materialPointSets["all"] = MaterialPointSet("all", self.materialPoints.values())
        self.cellSets["all"] = CellSet("all", self.cells.values())
        self.cellElementSets["all"] = CellElementSet("all", self.cellElements.values())
        self.particleSets["all"] = ParticleSet("all", self.particles.values())

        self._prepareMaterialPoints(journal)
        self._prepareParticles(journal)

        super().prepareYourself(journal)

    def acceptTheStateOfTheEntities(self, time: float):
        """Let the entities accept their state, and set the new time; see
        :meth:`~edelweissfe.models.femodel.FEModel.acceptTheStateOfTheEntities`. The material points and the particles
        accept theirs, and their positions, across the available threads, as the elements do: each touches only its own
        state. Then the particles that meet the criterion of a deactivation (:attr:`particleDeactivations`) at the
        state they have accepted are deactivated.

        Parameters
        ----------
        time
            The new time.
        """

        mapChunksInParallel(list(self.materialPoints.values()), self._acceptStatesAndPositions)
        mapChunksInParallel(list(self.particles.values()), self._acceptStatesAndPositions)
        for particleDeactivation in self.particleDeactivations:
            particleDeactivation.deactivateTheParticlesThatMeetTheCriterion()

        self.previousTime = self.time

        super().acceptTheStateOfTheEntities(time)

    def setNewmarkParametersOfEntities(self, beta: float, gamma: float):
        """Give the particles the Newmark parameters of the solver, at the start of every step;
        see :meth:`~edelweissfe.models.femodel.FEModel.setNewmarkParametersOfEntities`. Each particle integrates the
        Newmark scheme at its own evaluation points, with its velocity and acceleration in its state; with
        :math:`\\beta = \\gamma = 0`, which every quasi-static solver passes, and the explicit dynamic solver ``NED``,
        which integrates the inertia at the nodes, it carries no inertia. A particle without
        the properties ``newmark-beta beta`` and ``newmark-beta gamma`` has no inertia to integrate: it is accepted by a
        quasi-static solver, and refused by a dynamic one.

        Parameters
        ----------
        beta
            The Newmark parameter :math:`\\beta`; 0 for no inertia.
        gamma
            The Newmark parameter :math:`\\gamma`; 0 for no inertia.

        Raises
        ------
        ValueError
            If a particle without Newmark parameters is to integrate its inertia.
        """

        for particle in self.particles.values():
            if "newmark-beta beta" in particle.propertyNames:
                particle.setProperty("newmark-beta beta", beta)
                particle.setProperty("newmark-beta gamma", gamma)
            elif beta != 0.0 or gamma != 0.0:
                raise ValueError(
                    "Particle {:} has no Newmark parameters, so it cannot integrate its inertia in time; solve the model "
                    "with a quasi-static solver.".format(particle.number)
                )

    def goToPreviousTimeStep(self):

        for p in self.particles.values():
            p.revertToPreviousState()

        self.time = self.previousTime

    def _createNodeFieldsFromNodes(self, nodes: list, nodeSets: list) -> dict[str, MPMNodeField]:
        """Bundle nodal FieldVariables together in contiguous NodeFields.

        Parameters
        ----------
        nodes
            The list of Nodes from which the NodeFields should be created.
        nodeSets
            The list of NodeSets, which should be considered in the index map of the NodeFields.

        Returns
        -------
        dict[str,NodeField]
            The dictionary containing the NodeField instances for every active field."""

        domainSize = self.domainSize

        theNodeFields = dict()
        for field in phenomena.keys():
            theNodeField = MPMNodeField(field, getFieldSize(field, domainSize), nodes)

            if theNodeField.nodes:
                theNodeFields[field] = theNodeField

        return theNodeFields

    def updateConnectivity(self) -> Change:
        """Bring the connectivity up to date with the converged state, before an increment, and say what that changed;
        see :meth:`~edelweissfe.models.femodel.FEModel.updateConnectivity`. Called by EdelweissFE's implicit solvers at
        the start of every increment and of every retry after a cutback, and by the explicit dynamic solver ``NED`` after
        every increment, on the kernel functions the particles reached, and when it resumes a step (see
        :class:`~edelweissfe.solvers.nonlinearexplicitdynamic.NED`).

        First the managers assign the material points to the cells they lie in (:attr:`mpmManagers`) and the particles
        to the kernel functions they reach (:attr:`particleManagers`), each from its converged state: a failed attempt
        may have left a trial state behind. Then the constraints follow, which couple the nodes the managers have just
        assigned. Finally, the test functions of the particles are corrected for the new connectivity
        (:attr:`vciManagers`).

        A change of the active domain is a change of the connectivity, not of the mesh: no node is created or moved. If the
        nodes of the active domain are fixed (``_activeNodesAreFixed``), the numbering of the nodes stands, and the
        change is one of the locations: only the particles that changed and the constraints are located anew, which
        is what rebuilding would give, at a fraction of its cost. Otherwise the active domain may change, and with it
        the numbering.

        Returns
        -------
        Change
            What changed: :attr:`~edelweissfe.models.change.Change.NONE` if nothing did,
            :attr:`~edelweissfe.models.change.Change.LOCATIONS` if the active nodes are fixed, else
            :attr:`~edelweissfe.models.change.Change.NUMBERING`, or what the constraints changed, if that is more.
        """

        managersChanged = False

        if self.mpmManagers:
            # The arguments are those of the converged state; no material point reads them here.
            mapChunksInParallel(list(self.materialPoints.values()), self._prepareAtTheConvergedState)
            for mpmManager in self.mpmManagers:
                managersChanged |= mpmManager.updateConnectivity()
            # multi-point constraints that depend on the assignment (aggregation: projection points of the cells)
            for mpc in self.multiPointConstraints.values():
                if hasattr(mpc, "updateConnectivity"):
                    mpc.updateConnectivity()

        if self.particleManagers:
            mapChunksInParallel(list(self.particles.values()), self._prepareAtTheConvergedState)
            for particleManager in self.particleManagers:
                managersChanged |= particleManager.updateConnectivity()

        change = super().updateConnectivity()
        if managersChanged:
            change = max(change, Change.LOCATIONS)

        for vciManager in self.vciManagers:
            vciManager.computeVCICorrections()

        if change > Change.NONE and not self._activeNodesAreFixed():
            change = max(change, Change.NUMBERING)

        return change

    @staticmethod
    def _acceptStatesAndPositions(entities: list):
        """Let material points or particles accept their current state and position (``acceptStateAndPosition``).

        Parameters
        ----------
        entities
            The material points or the particles.
        """

        for entity in entities:
            entity.acceptStateAndPosition()

    def _prepareAtTheConvergedState(self, entities: list):
        """Let material points or particles prepare themselves at the converged state of the model (``prepareYourself``
        at its time, with a zero increment): each discards a trial state a failed attempt may have left behind.

        Parameters
        ----------
        entities
            The material points or the particles.
        """

        # Most entities have nothing to discard, so handing them the numbers is most of the work, and floats that all
        # threads share would make them wait for each other: see the page "Parallelization" of the documentation of
        # EdelweissFE, "What all threads share".
        time, dT = floatsOfThisThread(self.time, 0.0)
        for entity in entities:
            entity.prepareYourself(time, dT)

    def _activeNodesAreFixed(self) -> bool:
        """Whether a change of the connectivity leaves the nodes of the active domain as they are, so that a discrete
        system can follow it by locating the changed particles and the constraints anew
        (:meth:`~edelweissmeshfree.models.mpmdiscretesystem.MPMDiscreteSystem.withNewLocations`)
        instead of being rebuilt: without MPM managers, whose cells become active and inactive, and with every particle
        manager bonding its kernel functions to the particles, so that a kernel function always covers its own
        particle.

        Returns
        -------
        bool
            True if the active nodes cannot change.
        """

        return not self.mpmManagers and all(
            particleManager.kernelFunctionsAreBondedToParticles for particleManager in self.particleManagers
        )

    def buildDiscreteSystem(self) -> MPMDiscreteSystem:
        """Build the discrete system of the model on its active domain; see
        :meth:`~edelweissfe.models.femodel.FEModel.buildDiscreteSystem` and :class:`MPMDiscreteSystem`.

        The active domain consists of the cells that hold material points, the nodes these cells and the particles'
        kernel functions reach, and the finite elements and cell elements with their nodes. Its degrees of freedom are
        numbered on the active nodes; the model's node sets are located on their nodes in the active domain. The
        elements the solver computes are the finite elements that carry kernels
        (:meth:`~edelweissfe.models.femodel.FEModel.elementsWithKernels`), the active cells, the cell elements and the
        particles.

        Returns
        -------
        MPMDiscreteSystem
            The discrete system.
        """

        activeCells = self.activeCellsOf(self.mpmManagers)
        nodesWithPersistentFieldValues, nodesWithVolatileFieldValues, activeNodeFields, activeNodeSets = (
            self.assembleActiveDomain(activeCells)
        )
        constraints = self.activeConstraints()

        numbering = DofNumbering(activeNodeFields.values(), self.activeScalarVariables(), self.nodeSets.values())
        locations = MPMDofLocations(
            numbering,
            finiteElements=self.elementsWithKernels(),
            constraints=constraints,
            cells=activeCells,
            cellElements=self.cellElements.values(),
            particles=self.particles.values(),
        )

        return MPMDiscreteSystem(
            self,
            locations,
            nodesWithPersistentFieldValues,
            nodesWithVolatileFieldValues,
            self._reducedToActiveDomain(activeCells, activeNodeFields, activeNodeSets),
        )

    def activeConstraints(self) -> list:
        """The constraints that take part in the discrete system (see
        :meth:`~edelweissfe.models.femodel.FEModel.activeConstraints`), followed by the entities the multi-point
        constraints add to it (``couplingEntities``), e.g. the patches of an F-bar-patch projection over the aggregates
        of :class:`~edelweissmeshfree.constraints.aggregatedmpm.AggregatedMaterialPointMethod`.

        Returns
        -------
        list[ConstraintBase]
            The active constraints.
        """

        constraints = super().activeConstraints()
        for mpc in self.multiPointConstraints.values():
            if hasattr(mpc, "couplingEntities"):
                constraints += mpc.couplingEntities()
        return constraints

    @staticmethod
    def activeCellsOf(mpmManagers: list) -> list:
        """The cells that are active in any of the MPM managers.

        Cells define no ``__hash__``, so a set of them iterates in an address-dependent order that differs between runs.
        The order of the active cells fixes their blocks in the system matrix and the order in which their
        contributions are summed, so the cells are sorted by their unique number.

        Parameters
        ----------
        mpmManagers
            The MPM managers.

        Returns
        -------
        list
            The active cells, each once, sorted by cell number.
        """

        activeCells = set()
        for mpmManager in mpmManagers:
            activeCells.update(mpmManager.getActiveCells())

        return sorted(activeCells, key=lambda cell: cell.cellNumber)

    def getActiveSubModel(self):
        """
        For many applications only a part of the model is active.
        For instance, in MPM simulations only cells occupied by material points are active.
        In order to create a numerical model, we need to know which part of the model is active, and which is not.
        This function returns the active sub model, based on the current state of the model.

        Returns
        -------
        MPMModel
            The active sub model.
        """

        activeCells = sorted(
            {cell for mp in self.materialPoints.values() for cell in mp.cells}, key=lambda cell: cell.cellNumber
        )

        _, _, reducedNodeFields, reducedNodeSets = self.assembleActiveDomain(activeCells)

        return self._reducedToActiveDomain(activeCells, reducedNodeFields, reducedNodeSets)

    def _reducedToActiveDomain(self, activeCells: list, activeNodeFields: dict, activeNodeSets: dict):
        """A shallow copy of the model, reduced to its active domain: its cells, node fields and node sets.

        Parameters
        ----------
        activeCells
            The active cells.
        activeNodeFields
            The node fields on the active nodes.
        activeNodeSets
            The node sets reduced onto the active nodes.

        Returns
        -------
        MPMModel
            The reduced model.
        """

        activeModel = copy.copy(self)
        activeModel.nodeSets = activeNodeSets
        activeModel.nodeFields = activeNodeFields
        activeModel.cells = {cell.cellNumber: cell for cell in activeCells}

        return activeModel

    def assembleActiveDomain(self, activeCells) -> tuple[NodeSet, NodeSet, dict, dict]:
        """Gather the active Nodes, and the NodeFields and NodeSets reduced onto them.

        The single implementation of this; :meth:`getActiveSubModel` wraps it into a reduced model,
        and the meshfree solvers call it directly (they already know their active cells, which need
        not agree with the cells reachable from ``self.materialPoints``).

        Parameters
        ----------
        activeCells
            The currently active cells, as determined by the caller.

        Returns
        -------
        tuple
            The tuple containing:
                - The NodeSet of active Nodes with persistent field values (FEM).
                - The NodeSet of active Nodes with volatile field values (MPM).
                - The dict of NodeFields on the active Nodes.
                - The dict of NodeSets reduced onto the active Nodes.
        """

        cells = activeCells.values() if isinstance(activeCells, dict) else activeCells

        activeNodesWithPersistentFieldValues = set(
            n for element in self.elements.values() for n in element.nodes
        ) | set(n for element in self.cellElements.values() for n in element.nodes)

        activeNodesWithVolatileFieldValues = set(n for cell in cells for n in cell.nodes)

        activeNodesWithVolatileFieldValues |= set(
            kf.node for particle in self.particles.values() for kf in particle.kernelFunctions
        )

        activeNodes = activeNodesWithVolatileFieldValues | activeNodesWithPersistentFieldValues

        # Node defines no __hash__, so a plain set of Node objects iterates in an address-dependent
        # order that differs between runs. DofNumbering assigns DOF indices strictly in
        # nodeField.nodes order, so leaving this unsorted made the global sparsity pattern
        # irreproducible -- and with it direct-solver fill-in and AMG aggregation, i.e. solve times
        # and iteration counts. Labels are unique, so sorting on them pins the numbering down
        # without changing which nodes are active. Guarded by dof_ordering_test.py.
        activeNodes = NodeSet("activeNodes", sorted(activeNodes, key=lambda n: n.label))
        activeNodesWithPersistentFieldValues = NodeSet(
            "activeNodesWithPersistentFieldvalues",
            sorted(activeNodesWithPersistentFieldValues, key=lambda n: n.label),
        )
        activeNodesWithVolatileFieldValues = NodeSet(
            "activeNodesWithVolatileFieldValues",
            sorted(activeNodesWithVolatileFieldValues, key=lambda n: n.label),
        )

        reducedNodeFields = {
            nodeField.name: MPMNodeField(nodeField.name, nodeField.dimension, activeNodes)
            for nodeField in self.nodeFields.values()
        }

        reducedNodeSets = {
            nodeSet: NodeSet(nodeSet.name, sorted(set(activeNodes).intersection(nodeSet), key=lambda n: n.label))
            for nodeSet in self.nodeSets.values()
        }

        return (
            activeNodesWithPersistentFieldValues,
            activeNodesWithVolatileFieldValues,
            reducedNodeFields,
            reducedNodeSets,
        )

    def makePrettyTableSummary(self):
        """Create a pretty table with a summary of the model properties."""
        prettytable = PrettyTable(("model property", ""))

        prettytable.add_row(("domain dim.", self.domainSize))
        prettytable.add_row(("time", self.time))
        prettytable.add_row(("nodes", len(self.nodes)))
        prettytable.add_row(("elements", len(self.elements)))
        prettytable.add_row(("node sets", list(self.nodeSets.keys())))
        prettytable.add_row(("node fields", list(self.nodeFields.keys())))
        prettytable.add_row(("element sets", list(self.elementSets.keys())))
        prettytable.add_row(("sections", list(self.sections.keys())))
        prettytable.add_row(("surfaces", list(self.surfaces.keys())))
        prettytable.add_row(("constraints", len(self.constraints.keys())))
        prettytable.add_row(("constraint sets", list(self.constraintSets.keys())))
        prettytable.add_row(("materials", list(self.materials.keys())))
        prettytable.add_row(("analytical fields", list(self.analyticalFields.keys())))
        prettytable.add_row(("scalar vars.", len(self.scalarVariables)))
        prettytable.add_row(("material points", len(self.materialPoints)))
        prettytable.add_row(("cells", len(self.cells)))
        prettytable.add_row(("cell elements", len(self.cellElements)))
        prettytable.add_row(("material point sets", list(self.materialPointSets.keys())))
        prettytable.add_row(("cell sets", list(self.cellSets.keys())))
        prettytable.add_row(("cell element sets", list(self.cellElementSets.keys())))
        prettytable.add_row(("particles", len(self.particles)))
        prettytable.add_row(("particle sets", list(self.particleSets.keys())))
        prettytable.add_row(("meshfree kernel functions", len(self.meshfreeKernelFunctions.keys())))
        prettytable.add_row(("particle kernel domains", list(self.particleKernelDomains.keys())))

        prettytable.min_width["model property"] = 80
        prettytable.align = "l"

        return prettytable

    def writeRestart(self, restartFile: h5py.File):
        """Write the converged state of the model to a restart checkpoint: EdelweissFE's model state (see
        :meth:`~edelweissfe.models.femodel.FEModel.writeRestart`), and the state of every material point and particle.

        The material point method and RKPM are updated-Lagrangian: the material points and particles carry the state,
        and their positions follow from it. The connectivity -- which cells hold which material points, which kernel
        functions reach which particles, where bonded kernel functions sit -- follows from the positions, and is
        rebuilt by the first connectivity update of the resumed run (:meth:`updateConnectivity`).

        Parameters
        ----------
        restartFile
            An open, writable :class:`h5py.File` (or group) to write the checkpoint into.
        """

        super().writeRestart(restartFile)

        materialPointsGroup = restartFile.create_group("materialPoints")
        for materialPoint in self.materialPoints.values():
            materialPointsGroup.create_dataset(str(materialPoint.number), data=materialPoint.getRestartData())

        particlesGroup = restartFile.create_group("particles")
        for particle in self.particles.values():
            particlesGroup.create_dataset(str(particle.number), data=particle.getRestartData())

    def readRestart(self, restartFile: h5py.File, journal: Journal = None):
        """Read the state of the model from a restart checkpoint written by :meth:`writeRestart`.

        The model must have been built as for the checkpointed run, and :meth:`prepareYourself` called.

        Parameters
        ----------
        restartFile
            An open, readable :class:`h5py.File` (or group) to read the checkpoint from.
        journal
            The journal, for the progress messages of the topology replay.
        """

        super().readRestart(restartFile, journal)

        for entities, groupName in ((self.materialPoints, "materialPoints"), (self.particles, "particles")):
            if groupName not in restartFile:
                raise RestartError("the checkpoint holds no state of the {:} of an MPMModel".format(groupName))
            group = restartFile[groupName]
            for number, entity in entities.items():
                key = str(entity.number)
                if key not in group:
                    raise RestartError("the checkpoint holds no state for {:} {:}".format(groupName, number))
                entity.readRestartData(group[key][()])
