# -*- coding: utf-8 -*-
#  ---------------------------------------------------------------------
#
#  _____    _      _              _         __  __ ____  __  __
# | ____|__| | ___| |_      _____(_)___ ___|  \/  |  _ \|  \/  |
# |  _| / _` |/ _ \ \ \ /\ / / _ \ / __/ __| |\/| | |_) | |\/| |
# | |__| (_| |  __/ |\ V  V /  __/ \__ \__ \ |  | |  __/| |  | |
# |_____\__,_|\___|_| \_/\_/ \___|_|___/___/_|  |_|_|   |_|  |_|
#
#
#  Unit of Strength of Materials and Structural Analysis
#  University of Innsbruck,
#  2023 - today
#
#  Matthias Neuner matthias.neuner@uibk.ac.at
#
#  This file is part of EdelweissMPM.
#
#  This library is free software; you can redistribute it and/or
#  modify it under the terms of the GNU Lesser General Public
#  License as published by the Free Software Foundation; either
#  version 2.1 of the License, or (at your option) any later version.
#
#  The full text of the license can be found in the file LICENSE.md at
#  the top level directory of EdelweissMPM.
#  ---------------------------------------------------------------------

import argparse

import edelweissfe.utils.performancetiming as performancetiming
import numpy as np
import pytest
from edelweissfe.journal.journal import Journal
from edelweissfe.solvers.nonlinearexplicitdynamicparallel import NEDParallel
from edelweissfe.steps.adaptivestepforexplicitsimulations import (
    AdaptiveStepForExplicitSimulations,
)
from edelweissfe.steps.stepmanager import StepActionCollection
from edelweissfe.utils.exceptions import StepFailed

from edelweissmeshfree.constraints.explicit.particlepenaltyrigidbodycontactexplicit import (
    ParticlePenaltyContactImplicitSurfaceConstraintExplicitFactory,
)
from edelweissmeshfree.fieldoutput.fieldoutput import MPMFieldOutputController
from edelweissmeshfree.generators.rectangularkernelfunctiongridgenerator import (
    generateRectangularKernelFunctionGrid,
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
from edelweissmeshfree.outputmanagers.ensight import (
    OutputManager as EnsightOutputManager,
)
from edelweissmeshfree.particlemanagers.kdbinorganizedparticlemanager import (
    KDBinOrganizedParticleManager,
)
from edelweissmeshfree.particles.marmot.marmotparticlewrapper import (
    MarmotParticleWrapper,
)


def run_sim():
    dimension = 2

    # set nump linewidth to 200:
    np.set_printoptions(linewidth=200)
    # set 2 digits after comma:
    np.set_printoptions(precision=2)
    # and let's print all the array:
    np.set_printoptions(threshold=np.inf)

    theJournal = Journal()

    theModel = MPMModel(dimension)

    particleSize = 100.0 / 10
    supportRadius = particleSize * 3.0

    heightProjectile = 200
    lengthProjectile = 100
    nXProjectile = int(lengthProjectile / particleSize)
    nYProjectile = int(heightProjectile / particleSize)
    # place projectile above plate, centered in x direction
    x0Projectile = 0
    y0Projectile = 0

    def theMeshfreeKernelFunctionFactory(node):
        return MarmotMeshfreeKernelFunctionWrapper(node, "BSplineBoxed", supportRadius=supportRadius, continuityOrder=3)

    theModel = generateRectangularKernelFunctionGrid(
        theModel,
        theJournal,
        theMeshfreeKernelFunctionFactory,
        x0=x0Projectile,
        y0=y0Projectile,
        h=heightProjectile,
        l=lengthProjectile,
        nX=nXProjectile,
        nY=nYProjectile,
        name="projectile",
    )

    # let's define the type of approximation: We would like to have a reproducing kernel approximation of completeness order 1
    theApproximation = MarmotMeshfreeApproximationWrapper("ReproducingKernel", dimension, completenessOrder=1)

    # We need a dummy material for the material point
    E = 78200
    nu = 0.3
    K = E / (3 * (1 - 2 * nu))
    G = E / (2 * (1 + nu))

    timeScalingFactor = 1e-0
    massDensityScalingFactor = 1.0 / (timeScalingFactor**2)

    tMax = 2.0e-4

    theMaterialProjectile = {
        "material": "FiniteStrainJ2Plasticity",
        "properties": np.array([K, G, 290e10, 290e10, 1, 0, 1, 1.0e-8 * massDensityScalingFactor]),
    }

    def TheProjectileFactory(number, vertexCoordinates, volume):
        return MarmotParticleWrapper(
            "Displacement/SQCNIxNSNI/PlaneStrain/Quad",
            number,
            vertexCoordinates,
            0.0,
            theApproximation,
            theMaterialProjectile,
        )

    theModel = generateRectangularQuadParticleGrid(
        theModel,
        theJournal,
        TheProjectileFactory,
        x0=x0Projectile,
        y0=y0Projectile,
        h=heightProjectile,
        l=lengthProjectile,
        nX=nXProjectile,
        nY=nYProjectile,
        name="projectile",
    )

    # let's create the particle kernel domain
    theParticleKernelDomain = ParticleKernelDomain(
        list(theModel.particles.values()), list(theModel.meshfreeKernelFunctions.values())
    )

    # for Semi-Lagrangian particle methods, we assoicate a particle with a kernel function.
    theParticleManager = KDBinOrganizedParticleManager(
        theParticleKernelDomain, dimension, theJournal, bondParticlesToKernelFunctions=True
    )

    # let's print some details
    print(theParticleManager)

    # We now create a bundled model.
    # We need this model to build the discrete system
    theModel.particleKernelDomains["my_all_with_all"] = theParticleKernelDomain

    def create_sphere_functions(center, radius):
        """
        Creates implicit and gradient functions for a rigid sphere.
        """
        center = np.array(center)

        def implicit_function(p):
            # Negative = Inside (Penetration)
            # Positive = Outside
            dist = np.linalg.norm(p - center) - radius
            return dist

        def gradient_function(p):
            # Points OUTWARD (Normal)
            vec = p - center
            norm = np.linalg.norm(vec)
            if norm < 1e-14:
                # no direction at the center of the sphere: the constraint gives such a point no spring
                return np.zeros(len(p))
            return vec / norm

        return implicit_function, gradient_function

    sphere_sdf, sphere_grad = create_sphere_functions(center=[0, -50.5], radius=50)

    sphereBottom = ParticlePenaltyContactImplicitSurfaceConstraintExplicitFactory(
        "sphere_bottom",
        sphere_sdf,
        sphere_grad,
        theModel.particleSets["projectile_all"],
        theModel,
        penaltyParameter=1e5,
        location="center",
    )

    theModel.constraints.update(sphereBottom)

    from edelweissmeshfree.stepactions.particledistributedload import (
        ParticleDistributedLoad,
    )

    # Pushes the projectile down onto the sphere: a positive particle pressure pulls along the outward normal of the
    # face, in explicit and implicit runs alike.
    pressureTop = ParticleDistributedLoad(
        "pressureTop",
        theModel,
        theJournal,
        theModel.surfaces["projectile_top"],
        "pressure",
        np.array([1000.00]),
        f_t=lambda t: 1.0,
    )

    theModel.prepareYourself(theJournal)
    theJournal.printPrettyTable(theModel.makePrettyTableSummary(), "summary")

    fieldOutputController = MPMFieldOutputController(theModel, theJournal)

    fieldOutputController.addPerParticleFieldOutput(
        "displacement",
        theModel.particleSets["projectile_all"],
        "displacement",
    )
    fieldOutputController.addPerParticleFieldOutput(
        "velocity",
        theModel.particleSets["all"],
        "velocity",
    )

    fieldOutputController.addPerParticleFieldOutput(
        "acceleration",
        theModel.particleSets["all"],
        "acceleration",
    )

    fieldOutputController.addPerParticleFieldOutput(
        "vertex displacements",
        theModel.particleSets["all"],
        "vertex displacements",
        reshape_to_dimensions=2,
    )
    fieldOutputController.addPerParticleFieldOutput(
        "deformation gradient",
        theModel.particleSets["all"],
        "deformation gradient",
    )

    fieldOutputController.initializeJob()

    ensightOutput = EnsightOutputManager("ensight", theModel, fieldOutputController, theJournal, None)
    # ensightOutput.createPerElementOutput(fieldOutputController.fieldOutputs["displacement_projectile"])
    ensightOutput.createPerElementOutput(fieldOutputController.fieldOutputs["acceleration"])
    ensightOutput.createPerElementOutput(fieldOutputController.fieldOutputs["velocity"])
    ensightOutput.createPerNodeOutput(
        fieldOutputController.fieldOutputs["vertex displacements"], name="vertex displacements"
    )
    ensightOutput.createPerElementOutput(fieldOutputController.fieldOutputs["deformation gradient"])
    ensightOutput.initializeJob()

    incSize = 3e-3

    # for p in theModel.particleSets["projectile_all"]:
    #     v = p.getResultArray("velocity")
    #     v[1] = vProjectileInitial
    #     p.acceptStateAndPosition()

    # The model holds its particle manager and its constraints, the step the loads. The step ends on its increment
    # cap, not at its end time.
    theModel.particleManagers.append(theParticleManager)
    stepActions = StepActionCollection()
    stepActions["distributedload"][pressureTop.name] = pressureTop
    step = AdaptiveStepForExplicitSimulations(
        0,
        theModel,
        fieldOutputController,
        theJournal,
        {},
        NEDParallel({}, theJournal, **{"output-frequency": 1}),
        [ensightOutput],
        stepActions,
        stepLength=tMax,
        startInc=incSize,
        maxInc=incSize,
        minInc=incSize / 1e8,
        maxNumInc=101,
    )

    try:
        step.solve()

    except StepFailed as e:
        theJournal.message(f"Step failed: {str(e)}", "error")
        raise

    finally:
        fieldOutputController.finalizeJob()
        ensightOutput.finalizeJob()

        prettytable = performancetiming.makePrettyTable()
        prettytable.min_table_width = theJournal.linewidth
        theJournal.printPrettyTable(prettytable, "Summary")

    return theModel, fieldOutputController


@pytest.fixture(autouse=True)
def change_test_dir(request, monkeypatch):
    """No matter where pytest is ran, we set the working dir
    to this testscript's parent directory"""

    monkeypatch.chdir(request.fspath.dirname)


def test_sim(assert_gold):

    # disable plots and suppress warnings
    import matplotlib

    matplotlib.use("Agg")
    import warnings

    warnings.filterwarnings("ignore")

    theModel, fieldOutputController = run_sim()

    res = fieldOutputController.fieldOutputs["displacement"].getLastResult()

    gold = np.loadtxt("gold.csv")

    assert_gold(res, gold, atol=1e-12)


if __name__ == "__main__":
    theModel, fieldOutputController = run_sim()
    res = fieldOutputController.fieldOutputs["displacement"].getLastResult()

    parser = argparse.ArgumentParser()
    parser.add_argument("--create-gold", dest="create_gold", action="store_true", help="create the gold file.")
    args = parser.parse_args()

    if args.create_gold:
        np.savetxt("gold.csv", res.flatten())
