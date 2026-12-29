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

import argparse

import edelweissfe.utils.performancetiming as performancetiming
import numpy as np
import pytest
from edelweissfe.journal.journal import Journal
from edelweissfe.solvers.nonlinearimplicitdynamic import NonlinearImplicitDynamic
from edelweissfe.steps.adaptivestep import AdaptiveStep
from edelweissfe.steps.stepmanager import StepActionCollection
from edelweissfe.utils.exceptions import StepFailed

from edelweissmeshfree.constraints.particlepenaltyweakdirichtlet import (
    ParticlePenaltyWeakDirichlet,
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
from edelweissmeshfree.solvers.meshfreeconvergencecriterion import (
    jobInfoWithMeshfreeTolerances,
    meshfreeCriterionOptions,
)

# from edelweissmeshfree.generators.rectangularparticlegridgenerator import (
#     generateRectangularParticleGrid,
# )


def run_sim(no_limit=False):
    dimension = 2

    E = 20000
    nu = 0.3
    K = E / (3 * (1 - 2 * nu))
    G = E / (2 * (1 + nu))

    timeScalingFactor = 2e-5
    massDensityScalingFactor = 1.0 / (timeScalingFactor**2)

    vProjectileInitial = -200 * 1e3 * timeScalingFactor

    particleSize = 1.0 / 16
    supportRadius = particleSize * 1.7

    x0Plate = 0
    y0Plate = 0
    heightPlate = 0.5
    lengthPlate = 5.0
    nXPlate = int(lengthPlate / particleSize)
    nYPlate = int(heightPlate / particleSize)

    heightProjectile = 0.5
    lengthProjectile = 0.25
    nXProjectile = int(lengthProjectile / particleSize)
    nYProjectile = int(heightProjectile / particleSize)
    # place projectile above plate, centered in x direction
    x0Projectile = (lengthPlate - lengthProjectile) / 2
    y0Projectile = 1.5

    # set nump linewidth to 200:
    np.set_printoptions(linewidth=200)
    # set 2 digits after comma:
    np.set_printoptions(precision=2)
    # and let's print all the array:
    np.set_printoptions(threshold=None)

    theJournal = Journal()

    theModel = MPMModel(dimension)

    def theMeshfreeKernelFunctionFactory(node):
        return MarmotMeshfreeKernelFunctionWrapper(node, "BSplineBoxed", supportRadius=supportRadius, continuityOrder=3)

    theModel = generateRectangularKernelFunctionGrid(
        theModel,
        theJournal,
        theMeshfreeKernelFunctionFactory,
        x0=x0Plate,
        y0=y0Plate,
        h=heightPlate,
        l=lengthPlate,
        nX=nXPlate,
        nY=nYPlate,
        name="plate",
    )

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
        firstKernelFunctionNumber=nXPlate * nYPlate + 1,
    )

    # let's define the type of approximation: We would like to have a reproducing kernel approximation of completeness order 1
    theApproximation = MarmotMeshfreeApproximationWrapper("ReproducingKernel", dimension, completenessOrder=1)

    theMaterial = {
        "material": "FiniteStrainJ2Plasticity",
        "properties": np.array([K, G, 1e1, 1e-1, 1e-0, 0, 1, 1e-9 * massDensityScalingFactor]),
    }

    theMaterialProjectile = {
        "material": "FiniteStrainJ2Plasticity",
        "properties": np.array([K * 10, G * 10, 20e10, 20e10, 0, 0, 1, 1e-8 * massDensityScalingFactor]),
    }

    def ThePlateFactory(number, vertexCoordinates, volume):
        return MarmotParticleWrapper(
            "DisplacementSQCNI_RxNSNI/PlaneStrain/Quad",
            number,
            vertexCoordinates,
            0.0,
            theApproximation,
            theMaterial,
        )

    def TheProjectileFactory(number, vertexCoordinates, volume):
        return MarmotParticleWrapper(
            "DisplacementSQCNI_RxNSNI/PlaneStrain/Quad",
            number,
            vertexCoordinates,
            0.0,
            theApproximation,
            theMaterialProjectile,
        )

    theModel = generateRectangularQuadParticleGrid(
        theModel,
        theJournal,
        ThePlateFactory,
        x0=x0Plate,
        y0=y0Plate,
        h=heightPlate,
        l=lengthPlate,
        nX=nXPlate,
        nY=nYPlate,
        name="plate",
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
        firstParticleNumber=nXPlate * nYPlate + 1,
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
        "plate acceleration",
        theModel.particleSets["plate_all"],
        "acceleration",
    )
    fieldOutputController.addPerParticleFieldOutput(
        "particle acceleration",
        theModel.particleSets["all"],
        "acceleration",
    )
    fieldOutputController.addPerParticleFieldOutput(
        "plate velocity",
        theModel.particleSets["plate_all"],
        "velocity",
    )
    fieldOutputController.addPerParticleFieldOutput(
        "particle velocity",
        theModel.particleSets["all"],
        "velocity",
    )
    fieldOutputController.addPerParticleFieldOutput(
        "plate vertex displacements",
        theModel.particleSets["plate_all"],
        "vertex displacements",
        reshape_to_dimensions=2,
    )
    fieldOutputController.addPerParticleFieldOutput(
        "projectile vertex displacements",
        theModel.particleSets["projectile_all"],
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
    ensightOutput.minDTForOutput = 1e-3
    ensightOutput.createPerElementOutput(fieldOutputController.fieldOutputs["plate acceleration"], name="acceleration")
    ensightOutput.createPerElementOutput(
        fieldOutputController.fieldOutputs["particle acceleration"], name="acceleration"
    )
    ensightOutput.createPerElementOutput(fieldOutputController.fieldOutputs["plate velocity"], name="velocity")
    ensightOutput.createPerElementOutput(fieldOutputController.fieldOutputs["particle velocity"], name="velocity")
    ensightOutput.createPerNodeOutput(
        fieldOutputController.fieldOutputs["plate vertex displacements"], name="vertex displacements"
    )
    ensightOutput.createPerNodeOutput(
        fieldOutputController.fieldOutputs["projectile vertex displacements"], name="vertex displacements"
    )
    ensightOutput.initializeJob()

    dirichletLeft = ParticlePenaltyWeakDirichlet(
        "left", theModel, theModel.particleSets["plate_left"], "displacement", {0: 0, 1: 0}, 1e6
    )

    dirichletRight = ParticlePenaltyWeakDirichlet(
        "right", theModel, theModel.particleSets["plate_right"], "displacement", {0: 0, 1: 0.0}, 1e6
    )

    dirichlets = [
        dirichletLeft,
        dirichletRight,
    ]

    for constraint in dirichlets:
        theModel.constraints[constraint.name] = constraint
    theModel.particleManagers.append(theParticleManager)

    jobInfo = jobInfoWithMeshfreeTolerances(
        fluxResidualTolerance=5e-3, absoluteFluxResidualTolerance=1e-12, fieldCorrectionTolerance=1e-9
    )
    # The particles integrate their inertia themselves (inertia=entities, the default), with the solver's
    # Newmark parameters; the projectile starts with its velocity, from the acceleration zero.
    # The line search starts early: NSNI particles are solved in passes, each of which takes a few iterations only.
    solver = NonlinearImplicitDynamic(
        jobInfo,
        theJournal,
        linsolver="pardiso",
        newmarkBeta=0.28,
        newmarkGamma=0.53,
        **meshfreeCriterionOptions
        | {"lineSearch": True, "lineSearchAfterIterations": 1, "lineSearchEveryIterations": 2},
    )
    incSize = 5e-2
    step = AdaptiveStep(
        0,
        theModel,
        fieldOutputController,
        theJournal,
        jobInfo,
        solver,
        [ensightOutput],
        StepActionCollection(),
        startInc=incSize,
        maxInc=incSize,
        minInc=incSize / 1e8,
        # The test stops after the zero increment and nine increments of motion; run the script with --no-limit to
        # go on. The example is about the line search only. The plate softens, and later in the impact the stored stress
        # gradient of NSNI creates energy (negative "NSNI work"): for the simulation of such an impact, use V-NSNI.
        maxNumInc=9 if not no_limit else 10000,
        maxIter=13,
        criticalIter=7,
        maxGrowIter=4,
        increaseFactor=1.5,
    )

    for p in theModel.particleSets["projectile_all"]:
        v = p.getResultArray("velocity")
        v[1] = vProjectileInitial
        p.acceptStateAndPosition()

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

    # CI drift observed up to ~2.869e-09 abs and ~2.544e-05 rel for this case.
    assert_gold(res, gold, rtol=3e-5, atol=5e-9)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--create-gold", dest="create_gold", action="store_true", help="create the gold file.")
    parser.add_argument(
        "--no-limit", dest="no_limit", action="store_true", help="do not limit the number of time increments."
    )
    args = parser.parse_args()

    theModel, fieldOutputController = run_sim(args.no_limit)
    res = fieldOutputController.fieldOutputs["displacement"].getLastResult()

    if args.create_gold:
        np.savetxt("gold.csv", res.flatten())
