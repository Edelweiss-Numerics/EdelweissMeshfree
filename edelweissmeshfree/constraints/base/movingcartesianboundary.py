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
"""Where a plane boundary that moves along its normal is at a time, written once for all constraints with such a
boundary."""


class MovingCartesianBoundary:
    """A plane boundary normal to one axis of the coordinate system that moves along this axis with a constant velocity.
    At the total time :math:`t` of the analysis it is at

    .. math::

        x_{\\mathrm{boundary}}(t) = x_{\\mathrm{boundary}}(0) + v\\, t .

    The time runs through all steps: the boundary moves on in every step, also in one that only holds the loads, and
    does not jump between steps. Its position is given at the time 0, not at the time a constraint is created.

    Parameters
    ----------
    positionAtTimeZero
        The position of the boundary along its axis at the time 0.
    velocity
        The velocity of the boundary along its axis, a length per time; 0 for a boundary at rest.
    """

    def __init__(self, positionAtTimeZero: float, velocity: float):
        self._positionAtTimeZero = positionAtTimeZero
        self._velocity = velocity

    def positionAt(self, time: float) -> float:
        """The position of the boundary along its axis.

        Parameters
        ----------
        time
            The total time of the analysis.

        Returns
        -------
        float
            The position at this time.
        """

        return self._positionAtTimeZero + self._velocity * time
