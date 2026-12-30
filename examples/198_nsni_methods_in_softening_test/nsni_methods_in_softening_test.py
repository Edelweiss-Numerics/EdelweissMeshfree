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
"""The four methods of the naturally stabilized nodal integration (NSNI) in a softening strip.

.. code-block:: text

        u_y = U
      +---------+
      |         |
      |         |
      |#########|   the weak rows, damaged first
      |         |
      |         |
      +---------+
        u_y = 0

A plane-strain strip of gradient-enhanced particles is pulled apart. Its material is a neo-Hookean solid with a damage
driven by the nonlocal field: :math:`\\boldsymbol\\tau = (1 - \\omega)\\, \\bar{\\boldsymbol\\tau}`. The rows of
particles in the middle have a lower damage threshold, so the damage localizes there, and the strip breaks: at the end,
the damage in the middle is nearly one, and hardly any load is left.

The particles differ only in the stress gradient of their stabilization (Marmot's documentation, page "Naturally
Stabilized Nodal Integration"):

- NSNI stores the stress gradient, from the increments of the deformation;
- GE-NSNI adds the increments of the nonlocal field to it;
- DH-NSNI stores the gradient of the effective stress, and applies the current damage to it;
- V-NSNI stores nothing: its stabilization is a damping.

What NSNI and GE-NSNI have stored does not vanish with the stress. Their stabilization still transmits a load where the
strip is nearly broken (``test_nsni_and_ge_nsni_still_carry_a_load``), until Newton's method finds no equilibrium any
more. NSNI transmits more than GE-NSNI: the stress decreases with the nonlocal field, and only GE-NSNI takes this into
account. With DH-NSNI and V-NSNI, the load vanishes as the damage grows
(``test_the_strip_breaks_with_dh_nsni_and_v_nsni``).

**The solver.** The step is quasi-static, solved by ``NISTParallelInPasses``: the particles with a stored stress
gradient hold the tangents of their material while Newton's method iterates, and the solver renews them between the
passes (:mod:`edelweissmeshfree.solvers.solutioninpasses`). With DH-NSNI, EdelweissFE's ``NISTParallel`` has to cut
increments back while the strip softens; this solver does not. V-NSNI takes the tangent of the last accepted state and
needs no passes; for its particles, the solver does the same as EdelweissFE's ``NISTParallel``.
"""

import argparse

import numpy as np
import pytest
from edelweissfe.journal.journal import Journal
from edelweissfe.steps.adaptivestep import AdaptiveStep
from edelweissfe.steps.stepmanager import StepActionCollection
from edelweissfe.utils.exceptions import StepFailed

from edelweissmeshfree.constraints.particlelagrangianweakdirichlet import (
    ParticleLagrangianWeakDirichletOnParticleSetFactory,
)
from edelweissmeshfree.fieldoutput.fieldoutput import MPMFieldOutputController
from edelweissmeshfree.generators.kernelmatchingtoparticlegenerator import (
    generateKernelMatchingToParticle,
)
from edelweissmeshfree.generators.rectangularquadparticlegridgenerator import (
    generateRectangularQuadParticleGrid,
)
from edelweissmeshfree.meshfree.approximations.marmot.marmotmeshfreeapproximation import (
    MarmotMeshfreeApproximationWrapper,
)
from edelweissmeshfree.meshfree.kernelfunctions.marmot.marmotmeshfreekernelfunction import (
    MarmotMeshfreeKernelFunctionWrapper,
)
from edelweissmeshfree.meshfree.particlekerneldomain import ParticleKernelDomain
from edelweissmeshfree.models.mpmmodel import MPMModel
from edelweissmeshfree.particlemanagers.kdbinorganizedparticlemanager import (
    KDBinOrganizedParticleManager,
)
from edelweissmeshfree.particles.marmot.marmotparticlewrapper import (
    MarmotParticleWrapper,
)
from edelweissmeshfree.solvers.meshfreeconvergencecriterion import (
    jobInfoWithMeshfreeTolerances,
    meshfreeCriterionOptions,
)
from edelweissmeshfree.solvers.solutioninpasses import NISTParallelInPasses

#: The strip [mm]: width, height, and the number of particles across the width; the particles are squares.
WIDTH, HEIGHT, N_ACROSS = 4.0, 15.0, 4
#: The displacement of the upper end [mm], in a step of the time 1.
ELONGATION = 0.4
#: The material: bulk and shear modulus [MPa], damage threshold, softening parameter, nonlocal radius [mm].
K, G, KAPPA0, KAPPA_F, NONLOCAL_RADIUS = 3500.0, 1500.0, 1e-3, 1e-2, 1.0
#: The damage threshold in the middle, relative to that of the rest, and the height of the middle [mm].
WEAKENING, WEAK_HEIGHT = 0.8, 3.0

#: The methods, by their name in the names of the particles.
METHODS = ("NSNI", "GENSNI", "DHNSNI", "VNSNI")


def run(method: str) -> dict[str, np.ndarray]:
    """Pull the strip apart.

    Parameters
    ----------
    method
        The method of the stabilization, one of ``METHODS``.

    Returns
    -------
    dict[str, numpy.ndarray]
        ``"elongation"`` and ``"load"`` [N/mm] of the accepted increments, and the ``"damage"`` of the particles at the
        end.
    """

    journal = Journal(verbose=False)
    model = MPMModel(2)
    size = WIDTH / N_ACROSS

    approximation = MarmotMeshfreeApproximationWrapper("ReproducingKernel", 2, completenessOrder=1)

    def particle(number, vertices, volume):
        isWeak = abs(np.mean(vertices[:, 1]) - HEIGHT / 2) < WEAK_HEIGHT / 2
        threshold = WEAKENING * KAPPA0 if isWeak else KAPPA0
        material = {
            "material": "GRADIENTENHANCEDCOMPRESSIBLENEOHOOKEDAMAGE",
            "properties": np.array([K, G, threshold, KAPPA_F, NONLOCAL_RADIUS, 0.0]),
        }
        particle = MarmotParticleWrapper(
            f"GradientEnhancedFiniteStrainSQCNIx{method}/PlaneStrain/Quad",
            number,
            vertices,
            volume,
            approximation,
            material,
        )
        if method == "VNSNI":
            # (f / E) l / v: the strain at the strength, the width of the zone in which the deformation localizes, and
            # the velocity of the loading
            particle.setProperty("NSNI relaxation time", KAPPA0 * NONLOCAL_RADIUS / ELONGATION)
            particle.setProperty("NSNI current tangent", 0.0)  # implicit: of the last accepted state
        return particle

    generateRectangularQuadParticleGrid(
        model,
        journal,
        particle,
        name="strip",
        x0=0.0,
        y0=0.0,
        l=WIDTH,
        h=HEIGHT,
        nX=N_ACROSS,
        nY=round(HEIGHT / size),
    )
    particles = model.particleSets
    generateKernelMatchingToParticle(
        model,
        journal,
        lambda node, supportSize: MarmotMeshfreeKernelFunctionWrapper(
            node, "BSplineBoxed", supportRadius=supportSize, continuityOrder=3
        ),
        particles["strip_all"],
        supportScalingFactor=2.4,
        name="kernels",
    )
    domain = ParticleKernelDomain(list(model.particles.values()), list(model.meshfreeKernelFunctions.values()))
    model.particleKernelDomains["strip"] = domain
    model.particleManagers.append(
        KDBinOrganizedParticleManager(domain, 2, journal, bondParticlesToKernelFunctions=True)
    )

    supports = {}
    for name, supported, displacement in (
        ("bottom", particles["strip_bottom"], {1: 0.0}),
        ("corner", particles["strip_leftBottom"], {0: 0.0}),
        ("top", particles["strip_top"], {1: ELONGATION}),
    ):
        supports[name] = ParticleLagrangianWeakDirichletOnParticleSetFactory(
            name, supported, "displacement", displacement, model, location="center"
        )
        model.constraints.update(supports[name])

    model.prepareYourself(journal)

    fieldOutputController = MPMFieldOutputController(model, journal)
    fieldOutputController.addExpressionFieldOutput(
        None,
        # the multiplier is the force of the particle on the support: down at the upper end of a strip in tension
        lambda: np.array(
            [model.time * ELONGATION, -sum(support.reactionForce[1] for support in supports["top"].values())]
        ),
        "elongation and load",
        saveHistory=True,
    )
    fieldOutputController.addPerParticleFieldOutput("omega", particles["strip_all"], "omega")

    jobInfo = jobInfoWithMeshfreeTolerances()
    step = AdaptiveStep(
        0,
        model,
        fieldOutputController,
        journal,
        jobInfo,
        NISTParallelInPasses(jobInfo, journal, linsolver="pardiso", **meshfreeCriterionOptions),
        [],
        StepActionCollection(),
        startInc=0.01,
        maxInc=0.02,
        minInc=1e-5,
        maxNumInc=1000,
        maxIter=15,
    )
    fieldOutputController.initializeJob()
    try:
        step.solve()
    except StepFailed:
        journal.message("no equilibrium is found any more, even with the smallest increment", "strip")
    finally:
        fieldOutputController.finalizeJob()

    history = np.array(fieldOutputController.fieldOutputs["elongation and load"].getResultHistory())
    elongation, load = history.reshape(-1, 2).T
    return {
        "elongation": elongation,
        "load": load,
        "damage": np.ravel(fieldOutputController.fieldOutputs["omega"].getLastResult()),
    }


def loadAt(elongation: float, result: dict[str, np.ndarray]) -> float:
    """The load at an elongation the strip has reached, between two increments."""

    assert result["elongation"][-1] >= elongation, "the run has ended before"
    return float(np.interp(elongation, result["elongation"], result["load"]))


@pytest.fixture(scope="module")
def results() -> dict[str, dict[str, np.ndarray]]:
    """The results of all methods."""

    return {method: run(method) for method in METHODS}


@pytest.mark.parametrize("method", ["DHNSNI", "VNSNI"])
def test_the_strip_breaks_with_dh_nsni_and_v_nsni(results, method):
    result = results[method]
    assert result["elongation"][-1] == pytest.approx(ELONGATION)
    assert result["damage"].max() > 0.999
    assert 0.0 <= result["load"][-1] < 1e-3 * result["load"].max()


def test_nsni_and_ge_nsni_still_carry_a_load(results):
    """At this elongation, the strip is nearly broken. DH-NSNI and V-NSNI, which stabilize in different ways, agree on a
    small load; NSNI and GE-NSNI still carry a multiple of it."""

    elongation = 0.35 * ELONGATION
    loads = {method: loadAt(elongation, results[method]) for method in METHODS}
    peaks = {method: results[method]["load"].max() for method in METHODS}

    assert max(peaks.values()) < 1.02 * min(peaks.values()), "up to the strength, the methods hardly differ"
    assert loads["DHNSNI"] == pytest.approx(loads["VNSNI"], rel=0.15)
    assert loads["DHNSNI"] < 0.05 * peaks["DHNSNI"]
    assert loads["GENSNI"] > 1.5 * loads["DHNSNI"]
    assert loads["NSNI"] > 2.0 * loads["GENSNI"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plot", action="store_true", help="show the load over the elongation")
    args = parser.parse_args()

    resultOf = {method: run(method) for method in METHODS}
    for method, result in resultOf.items():
        load = result["load"]
        print(
            f"{method:>7}: {len(load):4d} increments, largest load {load.max():.3f}, at the end {load[-1]:.4f} "
            f"({load[-1] / load.max():.2%}), largest damage {result['damage'].max():.5f}"
        )
    if args.plot:
        import matplotlib.pyplot as plt

        for method, result in resultOf.items():
            plt.plot(result["elongation"], result["load"], label=method)
        plt.xlabel("elongation [mm]")
        plt.ylabel("load [N/mm]")
        plt.legend()
        plt.show()
