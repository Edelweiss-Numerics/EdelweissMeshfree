Choosing a solver
=================

The nonlinear solver
--------------------

An :class:`~edelweissmeshfree.models.mpmmodel.MPMModel` is solved by EdelweissFE's implicit static solvers, as a finite
element model is: the solver asks the model what its discrete system is made of (see EdelweissFE's documentation, *What
the solver asks the model*), and the model answers with its active domain.

.. list-table::
    :width: 100%
    :widths: 25 75
    :header-rows: 1

    * - Solver
      - Use it for
    * - ``NIST``
      - a quasi-static step; the elements, cells and particles are computed one after the other
    * - ``NISTParallel``
      - the same, with the elements, cells, particles and material points computed on all threads
        (``OMP_NUM_THREADS``)
    * - ``NISTPArcLength``
      - a quasi-static step under arc length control, e.g. past a limit point; the controller is a step action, named by
        the solver option ``arcLengthController``
    * - ``NID``
      - an implicit dynamic step (Newmark-beta) of an RKPM model, also coupled with finite elements; see
        `Implicit dynamics`_
    * - ``NIDParallel``
      - the same, computed on all threads
    * - ``NISTParallelInPasses``
      - as ``NISTParallel``, for particles stabilized by NSNI, GE-NSNI or DH-NSNI in a material that yields or softens;
        see below
    * - ``NIDParallelInPasses``
      - the same for an implicit dynamic step

The state a quasi-static step accepts is at rest: the velocity ``V`` and the acceleration ``A`` of every node are zero
(see EdelweissFE's "Node field results"). A quasi-static solver gives the particles the Newmark parameters zero at the
start of every step, so they carry no inertia, whatever they were given before. So does the explicit dynamic solver
``NED``, which integrates the inertia at the nodes: the tangent it may ask a particle for holds no inertia of the
Newmark scheme of an implicit dynamic step before it.

Particles stabilized by NSNI, GE-NSNI or DH-NSNI (``...xNSNI/...``, ``...xGENSNI/...``, ``...xDHNSNI/...``) store the
stress gradient of their stabilization, which contains tangents of the material. Where the material yields or softens,
these tangents jump between loading and unloading, and Newton's method may not converge. Use ``NISTParallelInPasses`` or
``NIDParallelInPasses`` then: they are ``NISTParallel`` and ``NIDParallel``, but the particles hold the tangents while
Newton's method iterates, and the solver renews them until the state is in equilibrium with its own tangents (see
:doc:`solvers`). An increment then takes more iterations, but larger increments converge. For a material that softens by damage, use DH-NSNI: NSNI and GE-NSNI still transmit a load when the
material is broken. ``examples/198_nsni_methods_in_softening_test`` compares the methods.

Particles stabilized by V-NSNI (``...xVNSNI/...``) need two properties in an implicit solver and are refused without
them. Their stabilization is a damping, and the defaults are made for ``NED``.

``NSNI current tangent`` sets the state of the material tangent they are damped with: 1 for the current state, the
default, or 0 for the last accepted state. Set it to 0 in an implicit solver: with the current tangent, the force jumps
between loading and unloading, and Newton's method may not converge. A property stays as it was set: before a ``NED``
step that follows implicit steps, set it back to 1, and choose the relaxation time for that step.

``NSNI relaxation time`` sets the time of the damping. Its default, that of a wave through the particle, is so short
against the loading time of an implicit step that it would hardly stabilize the particles. For a loading that moves
with the velocity :math:`v`, take

.. math::

    \theta = \kappa\,\frac{f}{E}\,\frac{\ell}{v} , \qquad \kappa \approx 1 ,

with the strength :math:`f` and Young's modulus :math:`E` of the material and the width :math:`\ell` of the zone in
which the deformation localizes, in the time unit of the step (Marmot's page "Naturally Stabilized Nodal Integration"
says why). For a nonlocal material, :math:`\ell` is its length, whatever the size of the particles is. For a damage
material whose threshold is a strain, this strain takes the place of :math:`f/E`:

.. code-block:: python

    relaxationTime = strength / youngsModulus * localizationWidth / loadingVelocity
    for particle in model.particles.values():
        particle.setProperty("NSNI relaxation time", relaxationTime)
        particle.setProperty("NSNI current tangent", 0.0)

The formula is made for materials that soften, where the deformation localizes. For a body that stays elastic, any time
well below the loading time will do. The loading needs a known velocity: with an arc length control, the pseudo-time
nearly stops after the peak load, and the damping acts like a stiff penalty.

A simulation is set up from Python as any EdelweissFE step. The model holds what defines its connectivity -- the
managers that assign material points to cells (``mpmManagers``) and particles to kernel functions
(``particleManagers``), the managers of the variationally consistent integration (``vciManagers``), and the
constraints. The step holds the loads, the Dirichlet boundary conditions and the arc length controller, by type:

.. code-block:: python

    from edelweissfe.solvers.nonlinearimplicitstaticparallel import NISTParallel
    from edelweissfe.steps.adaptivestep import AdaptiveStep
    from edelweissfe.steps.stepmanager import StepActionCollection

    from edelweissmeshfree.solvers.meshfreeconvergencecriterion import (
        jobInfoWithMeshfreeTolerances,
        meshfreeCriterionOptions,
    )

    model.particleManagers.append(particleManager)
    model.vciManagers.append(vciManager)
    for constraint in constraints:
        model.constraints[constraint.name] = constraint

    stepActions = StepActionCollection()
    stepActions["distributedload"][pressure.name] = pressure

    jobInfo = jobInfoWithMeshfreeTolerances()
    solver = NISTParallel(jobInfo, journal, linsolver="pardiso", **meshfreeCriterionOptions)
    step = AdaptiveStep(
        0, model, fieldOutputController, journal, jobInfo, solver, outputManagers, stepActions,
        startInc=0.1, maxInc=0.1, minInc=1e-3, maxNumInc=100, maxIter=15, criticalIter=5, maxGrowIter=10,
    )
    step.solve()

``jobInfoWithMeshfreeTolerances`` and ``meshfreeCriterionOptions`` set the convergence criterion of EdelweissMeshfree's
former solvers (see :mod:`~edelweissmeshfree.solvers.meshfreeconvergencecriterion`); tolerances that differ are passed
by name, e.g. ``jobInfoWithMeshfreeTolerances(fluxResidualTolerance=5e-3)``. The settings of the former solvers map
onto EdelweissFE's as follows:

.. list-table::
    :width: 100%
    :widths: 45 55
    :header-rows: 1

    * - Former solver
      - EdelweissFE
    * - ``max. iterations``, ``critical iterations``, ``allowed residual growths``
      - step options ``maxIter``, ``criticalIter``, ``maxGrowIter``
    * - ``failed increment cutback factor``
      - step option ``cutbackFactor``
    * - the time stepper
      - step options ``startInc``, ``maxInc``, ``minInc``, ``maxNumInc``, ``increaseFactor``; a time stepper without the
        zero increment: ``makeZeroIncrementFirst=False``
    * - relative and absolute tolerances
      - the tolerances of ``jobInfoWithMeshfreeTolerances``
    * - ``predictor=QuadraticPredictor()`` (or ``LinearPredictor()``)
      - solver options ``extrapolation="quadratic"`` (``"linear"``), ``retryWithoutExtrapolation=True``,
        ``extrapolateAcrossConnectivityChange=True``
    * - ``line search``, ``line search after n iterations``, ``line search every n iterations``, ``line search alphas``
      - solver options ``lineSearch``, ``lineSearchAfterIterations``, ``lineSearchEveryIterations``,
        ``lineSearchStepLengths``
    * - ``fall back to quasi Newton after allowed residual growths``
      - solver option ``fallBackToQuasiNewton``
    * - a linear solver instance
      - solver option ``linsolver``: a type with its defaults, or a definition in ``jobInfo["linearSolvers"]``
        (see the worked configuration below)
    * - ``useDirectCSRAssembly``
      - solver option ``systemMatrixAssembly="direct"`` (see :doc:`assembly`)
    * - ``restartWriteInterval``, ``readRestart``
      - EdelweissFE's restart checkpoints, see below
    * - ``allowFallBackToRestart``, ``numberOfRestartsToStore``
      - step option ``maxCheckpointFallbacks``, which also bounds the number of fallbacks, with a restart output
        (its ``numberOfFilesToKeep``)
    * - ``skipZeroIncrements`` (it kept the zero increment and skipped only its solve)
      - EdelweissFE's implicit dynamic solver skips the solve of a zero-length increment by itself; for a quasi-static
        solver, a time stepper without the zero increment (``makeZeroIncrementFirst=False``). Neither applies to
        ``NED``: its step starts with the zero increment, which evaluates the forces of the configuration the step
        starts from, and takes its velocity (see `Explicit dynamics`_)
    * - ``particle.setProperty("newmark-beta beta", ...)`` and ``"newmark-beta gamma"`` under a quasi-static solver
      - the solver ``NID`` with its options ``newmarkBeta``, ``newmarkGamma`` (see `Implicit dynamics`_); the
        implicit solvers set the particles' Newmark parameters themselves

**Restart.** EdelweissFE's restart output manager writes a checkpoint of the converged state; an ``MPMModel`` adds the
state of its material points and particles, from which their positions follow (see
:meth:`~edelweissmeshfree.models.mpmmodel.MPMModel.writeRestart`), and the state of the output managers of the step.
A resumed run builds the model as the checkpointed run did, restores its state, and continues the step. Create the
constraints before the checkpoint is restored, as the checkpointed run did: a particle support holds the positions of
the model it is created with
(:class:`~edelweissmeshfree.constraints.particlepenaltyweakdirichtlet.ParticlePenaltyWeakDirichlet` in an explicit
analysis), and one created after the restore would hold the deformed ones:

.. code-block:: python

    from edelweissfe.outputmanagers.restart import OutputManager as RestartOutputManager
    from edelweissfe.outputmanagers.restart import RestartOutputManagerSchema
    from edelweissfe.utils.checkpoint import ResumeCheckpoint

    restartOutput = RestartOutputManager(
        "restart", model, fieldOutputController, journal, None,
        configuration=RestartOutputManagerSchema(writeInterval=1, baseName="restart"),
    )
    outputManagers = [ensightOutput, restartOutput]

    # in the resumed run, right after model.prepareYourself(journal):
    resumeCheckpoint = ResumeCheckpoint("restart_1.h5")
    resumeCheckpoint.restoreModel(model, journal)
    # ... set up the step as before, then
    step.solve(resumeCheckpoint)

**Differences to the former solvers.** The same settings give the same Newton iterations; a few things are different
by design:

- The reaction forces ``P`` at the nodes are those of the elements, cells and particles; the former solvers added the
  forces of the constraints.
- A constraint that couples the same degree of freedom more than once adds every contribution to it; the former
  solvers kept only one of them.
- A cell, particle or material point whose material fails in Marmot asks for the increment to be cut back to half its
  size, as an EdelweissFE element does, and the step cuts back by the larger of this and ``cutbackFactor``; the former
  solvers always cut back by their own factor.
- A step that reaches ``maxNumInc`` ends there, and the simulation continues; the former solvers reported a failed
  incrementation. A step that cannot reduce its increment any further raises ``StepFailed``.
- The quadratic extrapolation is the parabola through the last three accepted states; the former quadratic predictor
  was not exact.
- The scalar variables, e.g. Lagrange multipliers, are checked for convergence with EdelweissFE's tolerances.

The former solvers are kept, deprecated, in :mod:`edelweissmeshfree.solvers.deprecated`.

Implicit dynamics
-----------------

An RKPM model, alone or coupled with finite elements (see :doc:`coupled_rkpm_fe`), is solved in implicit dynamics by
EdelweissFE's ``NID`` (or ``NIDParallel``), with the Newmark-beta scheme: the solver options ``newmarkBeta`` and
``newmarkGamma`` (default :math:`1/4, 1/2`, the average acceleration rule) are the one source of the parameters, which
the solver passes on to the particles at the start of every step. The nodes of the finite elements are integrated by
the solver with their consistent mass. The particles are what EdelweissFE calls entities that integrate their own
inertia: they carry their state, velocity and acceleration included, in themselves. Where their inertia is integrated,
the solver option ``inertia`` selects (``entities``: in the particles):

.. code-block:: python

    from edelweissfe.solvers.nonlinearimplicitdynamic import NonlinearImplicitDynamic

    solver = NonlinearImplicitDynamic(
        jobInfo, journal, linsolver="pardiso", newmarkBeta=0.25, newmarkGamma=0.5, inertia="entities",
        **meshfreeCriterionOptions,
    )

.. list-table::
    :width: 100%
    :widths: 15 45 40
    :header-rows: 1

    * - ``inertia``
      - What integrates the particles' inertia
      - What to know
    * - ``entities`` (default)
      - Each particle, at its own evaluation points, with the solver's :math:`\beta, \gamma`: its inertial force
        :math:`\rho_0 V_0 T_A \boldsymbol{a}` is part of its residual, and its velocity and acceleration are part of
        its state (and of a restart checkpoint). Nothing is projected between particles and nodes; the inertia sits
        where the state lives.
      - The particles start from the acceleration in their state, zero at first, not from equilibrium: a load applied
        suddenly at the start enters at first order in time. The kinetic energy and momentum ``NID`` reports cover the
        nodes of the finite elements only. With VCI, the particles' mass :math:`\sum_p \rho_0 V_0 T_A N_B` is not
        symmetric, so the discrete energy is not exactly conserved.
    * - ``nodes``
      - ``NID``, at the nodes of the kernel functions, with the particles' lumped mass (the one ``NED``
        divides by, assembled anew in every increment, since the particles move); the particles are quasi-static.
        The velocity and the acceleration of these nodes are the model's ``V`` and ``A``, carried by node from one
        increment to the next; a node that has just become active starts at rest, and a node without positive mass is
        quasi-static.
      - The error of ``NED``: the nodal velocity and acceleration are coefficients of the kernel functions
        of the increment they were computed on, and lose that meaning when the support of the particles changes.
        The acceleration at the start of a step is computed from equilibrium, for these nodes as for every node.

The two keep the motion of the particles in different places: ``entities`` in the particles' state, ``nodes`` in the
velocity and acceleration of the kernel functions' nodes. Nothing transfers the motion from the one to the other (a
projection from the particles to the nodes is not offered: it works poorly). A step whose mode would take the motion
from where the model does not hold it therefore refuses to start: ``nodes`` after a step in ``entities``, or after an
initial velocity given to the particles, and ``entities`` after a step in ``nodes``. Keep the mode of the step before,
or let a quasi-static step bring the model to rest in between. After ``NED``, which keeps the motion in both places,
either mode may follow.

In both, ``P`` is the internal force with the inertial force (see EdelweissFE's "Node field results"): the particles'
own in ``entities``, the solver's at the nodes in ``nodes``. The zero increment before the first increment of a step
is skipped, with the state kept: nothing moves in zero time (a zero-length increment adds no inertia in the particles
either, see Marmot's documentation of the particles). Models of the material point method are refused: material
points carry no inertia of their own, and the background grid is reset in every increment.

Examples 118, 119 (a sudden pressure on a cantilever) and 123 (a projectile hitting a plate) run on ``NID`` with
``entities``. Example 180 checks both modes against the period of a cantilever of finite elements and of the
Euler-Bernoulli beam, example 170 against the dynamic response of a finite element cantilever, across the ties of a
coupled model.

Explicit dynamics
-----------------

An RKPM model, alone or with finite elements, is solved in explicit dynamics by EdelweissFE's ``NED`` (or
``NEDParallel``, which advances and evaluates the particles on all threads), built into an
``AdaptiveStepForExplicitSimulations`` like any EdelweissFE step. The particles are what ``NED`` calls entities that
carry their own inertia; its documentation (:class:`~edelweissfe.solvers.nonlinearexplicitdynamic.NED`, "Entities that
carry their own inertia") gives the scheme. Material points, cells, cell elements and constraints with Lagrange
multipliers are refused. So is a constraint that does not act in an explicit analysis (``actsInExplicitAnalysis``, see
:doc:`constraints`): the constraints are evaluated at the configuration just accepted, where the nodes of the kernel
functions carry neither a solution nor an increment, so a weak Dirichlet condition or an equal value on the increment
would act as if nothing had moved. The penalty contacts act, explicit or not.

.. code-block:: python

    from edelweissfe.solvers.nonlinearexplicitdynamicparallel import NEDParallel
    from edelweissfe.steps.adaptivestepforexplicitsimulations import AdaptiveStepForExplicitSimulations
    from edelweissfe.steps.stepmanager import StepActionCollection

    model.particleManagers.append(particleManager)
    stepActions = StepActionCollection()
    stepActions["distributedload"][pressure.name] = pressure

    step = AdaptiveStepForExplicitSimulations(
        0, model, fieldOutputController, journal, {}, NEDParallel({}, journal, **{"output-frequency": 1}),
        outputManagers, stepActions, stepLength=tMax, startInc=increment, maxInc=increment, minInc=increment,
        maxNumInc=1000,
    )
    step.solve()

``NED`` writes field output and checkpoints, and reports its energy balance, every ``output-frequency`` increments
(default 1000).

The increment
*************

The leapfrog is ``NED``'s: the velocity half an increment behind the displacement, divided by a lumped mass, the first
increment of motion a half step. The kernel functions of an RKPM model move with its particles, and the state lives in
the particles, so every increment

1. advances the particles on the kernel functions they were assigned at its start (and computes the finite elements),
2. lets the model assign the particles to the kernel functions they reach now, and
3. evaluates the internal forces, the lumped mass and the momentum of the particles on the new kernel functions, with
   the loads and the constraints.

The lumped mass of the particles is assembled anew in every increment, and the nodal values are coefficients of the
current kernel functions; the finite elements keep the mass of their numbering. The lumped damping of the particles
(the nonlocal viscosity of gradient-enhanced particles) is assembled with it, and decides, with the inertia, how a
field is integrated. The critical time step of the particles is estimated from their stiffness and the assembled
lumped mass
(:meth:`~edelweissmeshfree.models.mpmdiscretesystem.MPMDiscreteSystem.criticalTimeStepOfEntitiesWithOwnInertia`) in
the zero increment, and anew whenever the margin of the last estimate over the time increment in use may be used up:
by the fall of their lumped mass since, which ``NED`` follows in every increment (a node a particle reaches for the
first time gets a mass from zero: then at once), or by the assumed fall per increment from their stiffness, option
``critical-time-step-decrease-per-increment`` (see the theory page on the critical time step of EdelweissFE). Where
the particles set the time increment, they are estimated in every increment; where the finite elements set it, every
so many increments as their margin allows. V-NSNI particles are estimated in every increment, whatever their margin is,
since the damping of their stabilization can grow by orders of magnitude within a few increments (below). The time
increment is the smaller of it and the elements' critical time step, scaled by ``courant-number``, unless the step asks
for smaller increments. It is the Gershgorin bound of the absolute value of the mass-scaled tangent per block of fields,
coupled by the largest eigenvalue of the small matrix of these blocks: the Collatz-Wielandt bound
:math:`\rho \le \max_i (|\boldsymbol{S}|\boldsymbol{w})_i / w_i` with weights :math:`\boldsymbol{w}` constant per
field. With ``carry-critical-time-step-weights``, ``NED`` carries the weights from one estimate to the next, and every
estimate refines them by one step of the power iteration, :math:`\boldsymbol{w} \leftarrow
|\boldsymbol{S}|\boldsymbol{w}`, towards the Perron vector, where the bound is exact; the carried weights take the
place of the ones in the same pass over the particles, which costs as much as without them. Any positive weights bound
the largest eigenvalue from above, whatever state they were refined at, but weights refined at another state can bound
it less tightly than the weights constant per field where the stiffness changed faster than they followed. The weights
then start anew (EdelweissFE's ``CriticalTimeStepOfEntitiesWithOwnInertia``, "Carried weights"), so an increment that
``NED`` lowers only never falls below the smallest estimate with weights constant per field; with
``follow-critical-time-step``, it can, and a run may need more increments than without the option. The rows of a
penalty constraint are taken with the weights of the estimate, and the constraints take part in the power iteration,
so the weights are carried on every field, also on one a contact or a support acts on (below). No tangent is assembled
for it: every particle
bounds the row sums of the absolute value of its own stiffness, node by node, from the derivatives of its forces with
respect to the increment it interpolates (Marmot), at a cost proportional to its nodes instead of their square. It takes
the tangent as it is, unsymmetric: the tangent of gradient-enhanced particles couples the stress to the
nonlocal field far more strongly than the nonlocal field to the strain, and an eigenvalue sees the geometric mean of the
two couplings, the symmetric part their arithmetic mean. The lumped damping does not lower the estimate: ``NED`` takes
it with the mean of the velocities before and after the update, which leaves the stability limit of the central
differences where it is without damping. The stabilization of V-NSNI particles is a damping inside their internal
force and does lower it: it acts with the velocity of the increment before, and the scheme is stable for
:math:`\lambda_\mathrm{max}(\boldsymbol{M}^{-1}(\Delta t^2 \boldsymbol{K} + 2\Delta t\,\boldsymbol{D})) \le 4`. The
particles bound the stiffness and this damping separately, and the estimate solves for the time increment. Where a body
is stretched so far that too few kernel functions cover a particle, its moment matrix becomes nearly singular, the
second gradients of its shape functions and with them the damping grow without bound, and the estimate falls
accordingly: choose a support wide enough for the stretch. The stiffness is that of a zero increment over a unit time
increment: a rate-independent material does not depend on the time increment, but for a rate-dependent one, e.g. with a
Duvaut-Lions viscosity, it is the stiffness relaxed over that time, softer than the response within an explicit
increment, and the estimate may be too large; take a smaller ``courant-number`` there. The damping of
V-NSNI particles is estimated as well. With the default of ``NSNI current tangent``, 1, an increment is damped with the
material tangent of its current state, which is not known before: the estimate takes that of a zero increment.

A penalty constraint on the particles -- a support (``ParticlePenaltyWeakDirichlet``), a Cartesian boundary or a
contact with an analytical surface held by a penalty, a contact of points on their faces with finite elements or with
a rigid body, or a tie of such points to finite elements, the one whose springs act along every axis
(:ref:`particle-face-contact`) -- adds its stiffness to the frequencies of the nodes it couples.
The constraints bound the row sums of their own stiffness, scaled by the lumped mass, in every increment, and these are
added to the particles' row sums of the stiffness, whose blocks are balanced by the field matrix
(:class:`~edelweissmeshfree.models.mpmdiscretesystem.CriticalTimeStepEstimateFromTheFieldMatrix`; theory page on the
critical time step of EdelweissFE, "The particles: the rows inside their field matrix"):

- **Weights constant per field:** where the rows raise no diagonal entry of the field matrix, the particles' estimate
  stands; a support or a contact far stiffer than the particles sets the critical time step.
- **Carried weights:** the rows also add to the rows of the Collatz-Wielandt bound, which can lower the estimate a
  little where they raise no diagonal entry. ``NED`` takes the rows of the constraints with the weights of the
  estimate, so that they are rows of the same weighted matrix as the particles' (theory page on the critical time step
  of EdelweissFE, "With carried weights"), and the weights an estimate leaves are the image of the two together. A
  degree of freedom outside the particles that a constraint couples with them, e.g. of the reference point of a rigid
  projectile, has a weight as well.
- **Margin policy:** the particles' margin policy watches the estimate with the constraints of the current increment
  as well.
- **One field per constraint:** this bounds the particles and the constraints together, for the unsymmetric tangent of
  the particles as well, as long as every constraint couples degrees of freedom of one field of the particles only (a
  support, a contact or a tie of the displacement). A penalty between two fields is not covered; this is assumed,
  not checked.
- **Particles and finite elements:** a constraint that couples both at once -- a projectile of elements on a slab of
  particles, a tie of particles to a far field of elements -- is taken with the larger of the elements' bound and the
  particles' field matrix with its rows; that this bounds the two together is not proven, and example 195, a tie at
  eight times :math:`E / h` that stays stable, is the practical check.
- **Points away from the center:** a constraint on such a point distributes its force, by default, with the shape
  functions there, :math:`\mathbf{N}`, while the point moves with the particle's interpolation linearized about its
  center, :math:`\mathbf{G}`: its stiffness is :math:`k\,\mathbf{N}\mathbf{G}^\mathsf{T}`, and the bound, which
  takes :math:`\mathbf{N}` on both sides, holds only where the two agree -- at the center, or with
  ``interpolationLinearizedAboutCenter``
  (:class:`~edelweissmeshfree.constraints.base.pointsofparticles.SpringsOnPoints`). The contact
  points on the faces of particles always use :math:`\mathbf{G}`.

What to know
************

- **The zero increment.** The first increment of a step must be the zero increment (an
  ``AdaptiveStepForExplicitSimulations`` always begins with it): the particles take an increment of zero length, and
  the lumped mass of the configuration the step starts from is assembled. If the model holds the motion at the nodes of
  the kernel functions (after a step of ``NED``, or of ``NID`` integrating the inertia at the nodes), the step
  continues it: from the velocity of the nodes and the net force of their acceleration. Otherwise it evaluates the
  forces of the configuration and projects the velocity from the particles' momentum: the initial velocity given to the
  particles, or the velocity of a step of ``NID`` that integrated the inertia in the particles. The nodes of finite
  elements always start from the model's velocity.
- **The velocity** of the kernel functions' nodes is the model's: it is written to the entry ``V`` of the node fields
  at acceptance, and read back by node whenever the discrete system gets a new numbering, also at the start of a step.
  A node keeps its velocity while the active nodes change around it, and a node that has just become active starts at
  rest. With the option ``project-velocity-every-increment``, it is projected from the particles' momentum in every
  increment instead, which dissipates more (example 141 runs it in a variant).
- **Consecutive steps.** A step leaves the velocity and the acceleration at its end time: within the step, the velocity
  lags half an increment behind, and the end of the step advances it by that half increment. A step after a step of
  ``NED`` therefore continues the leapfrog as though the two steps were one.
- **The node field results** (see EdelweissFE's "Node field results"): ``dU`` is the increment on the kernel functions
  it was taken on, ``P`` the internal force with the inertial force, ``A`` the acceleration, and ``V`` the half-step
  velocity; ``U`` is zero on the nodes of the kernel functions, which carry no total solution. ``P``, ``V`` and ``A``
  are written on the kernel functions the increment ends on, ``dU`` on those it started on: a node that left the active
  domain in that increment keeps its ``dU``.
- **The discrete system** follows the particles through the one build path of EdelweissFE's solvers (see
  EdelweissFE's *What the solver asks the model*). When the active nodes cannot change (bonded kernel functions, no
  material point managers), a change of the connectivity is a change of the locations: the solver wraps its vectors
  with the new locations, their values kept. Otherwise it is a change of the numbering, and the solver reads the state
  by node from the model; the critical time step and the classification of the fields, which belong to the mesh, are
  kept.
- **Nodes without mass.** A kernel function that the particles reach only where it vanishes has no positive lumped
  mass; its node has no equation of motion and has no velocity, also after it lost its mass while it moved.
- **A particle that cannot take an increment** ends the step with ``StepFailed``: the increment is set by stability,
  not by convergence, so it is not cut back.
- **Pressure.** A particle pressure is assembled as in implicit runs: as for the finite elements, a positive pressure
  pushes on the face, against its outward normal.
- **Restart** works as for the implicit solvers (see above): the model's checkpoint carries the half-step velocity,
  the solver's the net force and the lumped mass of the particles, with the digest of the numbering they are vectors
  of; the resumed step finds the connectivity of the particles again. The resumed step refuses to take the
  vectors over if its discrete system has another numbering, e.g. because a neighbour list skin makes the search of the
  resumed run admit other kernel functions than the checkpointed one had. It also refuses a checkpoint that holds no
  digest.

Choosing a linear solver
------------------------

Every Newton iteration of an implicit meshfree simulation spends most of its time in one linear solve, so the choice of
linear solver and its settings usually matters more than anything else you can tune. This section collects what was
learned on RKPM problems -- what helps, what turned out not to matter -- and how to find out for your own model.

.. note::

   The advice was gathered on one problem class: an impact problem discretized with RKPM particles of a large support,
   on deformed states with active penalty contact. The support radius changes the behaviour of the linear solvers more
   than anything else (see :ref:`the operator <rkpm-operator-properties>`), so treat the advice as a hypothesis to check
   on a different discretization.

Start here
**********

.. list-table:: A first choice
    :width: 100%
    :widths: 30 30 40
    :header-rows: 1

    * - Situation
      - Use
      - Why
    * - small and medium models
      - ``pardiso`` with ``reuseSymbolicFactorization=True``
      - a direct factorization is fastest while its fill-in stays moderate, and the symbolic reuse saves most of its
        setup
    * - large models
      - ``blockamg``
      - the iteration count of AMG stays nearly constant as the model grows; the cost of a direct factorization grows
        faster than the model
    * - models whose staging assembly exceeds its pair counter
      - ``blockamg``, and ``systemMatrixAssembly="direct"`` on the solver
      - the staging assembly cannot index more than ``INT32_MAX`` contributions (see :doc:`assembly`)
    * - memory bound rather than time bound
      - ``blockamg`` + ``systemMatrixAssembly="direct"``
      - the fill-in of a direct factorization is the one memory term that is not bounded by the model size

Where the crossover between a direct and an iterative solver lies depends on the discretization: measure both on a
representative state of your model.

The direct solver
*****************

``reuseSymbolicFactorization``
    **Turn this on** for a Newton sequence. The sparsity pattern is the same in all iterations of an increment, so the
    reordering and the symbolic factorization are computed once instead of in every solve. The solutions agree to
    round-off.

Threading
    The direct solve stops scaling well beyond a moderate number of threads. Do not size a machine for a direct solver
    on its thread count alone.

.. _rkpm-operator-properties:

The operator is the thing
*************************

Before tuning a preconditioner, know what the RKPM operator looks like, because it does not resemble the sparse
operators AMG was designed for:

- **Structurally dense:** every row has as many stored entries as there are kernel functions in reach of the particles
  around its node -- with a large support, a large multiple of what a finite element mesh gives.
- **Numerically sparse:** the typical stored off-diagonal entry is orders of magnitude smaller than the diagonal; only a
  few entries per row carry weight.
- **Symmetric** to round-off, with a **mild spread** of the diagonal.

Two consequences follow, and both are counter-intuitive.

**Penalty contact is not the problem.** It does not create the scale separation that would confuse a
strength-of-connection criterion; the diagonal spread stays mild.

**The operator is numerically far sparser than it is structurally.** Smoothed aggregation weighs every stored entry
where a handful matter, and the Galerkin product carries them all down to the coarse levels. This is the most useful
thing to know about tuning AMG here, and it is what ``dropTolerance`` exploits.

**The support radius dominates.** A larger support costs many more outer iterations with the same preconditioner. If
the iteration counts are unacceptable, the discretization is a bigger lever than the solver -- but the support radius is
an accuracy decision, not a free one: the solution changes with it.

Settings that matter
********************

``dropTolerance`` -- the largest single win
"""""""""""""""""""""""""""""""""""""""""""

Builds each AMG hierarchy from a copy of the matrix without the off-diagonal entries :math:`a_{ij}` with
:math:`|a_{ij}| < \tau \sqrt{|a_{ii}| |a_{jj}|}`, :math:`\tau` = ``dropTolerance``. Only the *preconditioner* is
sparsified: the operator the Krylov method applies, and therefore the residual it drives to zero, is untouched. **A
change of the preconditioner cannot move the converged solution beyond the outer tolerance** -- it can only change how
many iterations reaching it takes.

On the RKPM operator, the outer iterations per solve stay flat over orders of magnitude of ``dropTolerance``, while the
hierarchy keeps only a small fraction of the entries. The whole gain is a cheaper iteration, not a faster convergence.

The default is ``0.0`` (off): the point where the quality of the preconditioner breaks down was never reached, so the
safe end of the range is unknown, and it was explored on one operator only. Start in the middle of the range that was
tried, e.g. ``1e-4``, and check the iteration counts per solve on your model.

Use plain truncation. Adding the dropped entries to the diagonal (``lumpDroppedEntries``), so that the row sums are kept
exactly, buys nothing on this operator and costs an extra pass over the matrix. Together with the rigid body modes and
the strength-of-connection threshold having no effect (below), this says that **near-null-space and
strength-of-connection fidelity are not what limits this preconditioner**; the cost of applying a hierarchy built from a
numerically dense operator is, and the truncation removes it.

The criterion is scale invariant and symmetric in :math:`(i, j)`, so the sparsified block stays symmetric, as smoothed
aggregation and the Chebyshev smoother require. The diagonal is always kept, so no row can be emptied.

``symmetric``
"""""""""""""

Set ``symmetric=False`` for a single-field problem. With one field the reverse block sweep is applied to identical input
and returns an identical result, so it is a wasted AMG cycle per outer iteration.

``tolerance`` versus adaptive forcing
"""""""""""""""""""""""""""""""""""""

This one has a trap. ``tolerance`` is unset by default, which selects Eisenstat--Walker forcing. **Passing a number for**
``tolerance`` **switches forcing off entirely**: the tolerance is then the same in every solve.

Forcing is **not** a reliable win here. Looser linear solves early in the Newton loop buy fewer inner iterations, and
can pay for them with more Newton iterations; depending on the model size, forcing came out ahead or clearly behind a
fixed tolerance. Measure it on your problem before relying on it.

Settings that did nothing
*************************

These were each tested against the configuration above, and are recorded so that time is not spent on them again:

- **The rigid body modes as near-null-space** (``rigidBodyModesPerAggregate``): results identical to the last digit;
  inert on this operator.
- **More block sweeps** (``sweeps=2``): identical results at a large extra cost. For one field a further sweep applies
  the same AMG to the same input.
- **The strength-of-connection threshold:** changes the results, but not the iteration counts in any consistent
  direction.
- **Refreshing the hierarchy eagerly** instead of reusing it (``reusePreconditioner``): the iteration counts barely
  change, and the time grows. Reused and refreshed solves need about the same number of iterations.
- **Lumping the dropped entries** (``lumpDroppedEntries``): see above; it keeps the row sums exactly, and changes
  nothing else but the cost of the build.

Where the time goes
*******************

Depending on the support radius, the Krylov iteration is only a part of the linear solve. With low iteration counts the
equilibration of the matrix, the build of the hierarchy and the split into fields can together cost more than the outer
iterations. The split is skipped for a single field; the equilibration is computed in every solve.

If your iteration counts are low, do not assume the Krylov loop is where your time is. Read the ``blockamg`` entries of
the performance table before optimizing anything.

Memory, and what limits the model size
**************************************

For large models the binding constraint is usually memory, and usually a *transient* rather than the steady state:

- **Use** ``systemMatrixAssembly="direct"`` once the staging assembly approaches its pair counter (see :doc:`assembly`).
  Assembly cost and memory then grow linearly with the model.
- The peak memory is set by setup transients -- the construction of the CSR pattern, and its reconstruction when the
  connectivity changes -- not by the assembly or the solve. Size a machine for the peak, and expect it to lie well above
  what the solve itself occupies.

Diagnosing a slow solve
***********************

**Read the per-solve log lines.** ``blockamg`` prints one line per solve with its outer iteration count, whether the
hierarchy was refreshed or reused, the tolerance it was given, and the time taken.

**Pair each solve with the residual it was asked to reduce.** The iteration counts vary strongly *within* an increment,
from few early to many in the last Newton iterations, so a mean over an increment hides the structure. An early attempt
to characterize AMG on large models concluded that it degraded with the model size, when in fact the expensive solves
were the late Newton ones, present in the same proportion at every size: the curves of iterations against residual of
small and large models lie on top of each other.

Pitfalls when measuring
***********************

**Divide iteration totals by the number of solves.** Two configurations rarely take the same number of Newton
iterations, so summed outer iteration counts are not comparable.

**Establish a noise floor, and match it to what you vary.** Two runs of the same build differ slightly in iteration
counts; two builds of nominally equivalent code differ more. A floor measured by rerunning one build does not license
conclusions about a code change, and neither floor is the right comparator for a *preconditioner* change, where the
Newton path necessarily differs.

**A preconditioner change cannot be validated by comparing solutions.** It changes the path of the iterates by
construction. What must hold is that every increment still meets the same convergence criterion, and that the number of
cutbacks does not grow.

**Do not trust a share measured in another regime.** The share of a component of the linear solve depends on how much
of the total the Krylov loop takes, which changes completely with the support radius.

A worked configuration
**********************

For an RKPM problem above the crossover, on the deformed states where the work actually happens:

.. code-block:: python

    from edelweissfe.config import registry
    from edelweissfe.config.linsolve import LinearSolverDefinition
    from edelweissfe.utils.schema import buildSchemaFromOptions

    blockamg, blockamgSchema = registry.lookup("linsolver", "blockamg")
    jobInfo["linearSolvers"] = {
        "amg": LinearSolverDefinition(
            blockamg,
            buildSchemaFromOptions(
                blockamgSchema,
                {
                    "tolerance": 1e-4,  # fixed; note this switches Eisenstat--Walker forcing off
                    "symmetric": False,  # the reverse sweep is a wasted cycle for a single field
                    "dropTolerance": 1e-4,  # cheaper iterations; verify on your own operator first
                },
            ),
        )
    }

    solver = NISTParallel(
        jobInfo,
        journal,
        linsolver="amg",
        **meshfreeCriterionOptions | {"systemMatrixAssembly": "direct"},
    )

Then check three things in the performance table before tuning further: the share of the linear solve that is actually
the outer Krylov iteration, the outer iteration counts in the *late* Newton iterations of an increment, and whether the
peak memory is set by a setup transient rather than by the solve.
