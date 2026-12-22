#
# Copyright (C) 2026 pyMBE-dev team
#
# This file is part of pyMBE.
#
# pyMBE is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# pyMBE is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

import shlex
import tempfile
import unittest
from pathlib import Path

import numpy as np

import pyMBE


class TestLammpsEngine(unittest.TestCase):

    def setUp(self):
        self.pmb = pyMBE.pymbe_library(seed=42)
        self.u = self.pmb.units

        self.pmb.set_reduced_units(
            unit_length=3.405 * self.u.angstrom,
            unit_mass=39.948 * self.u.dalton,
            temperature=119.8 * self.u.kelvin
        )

        self.pmb.set_simulation_engine(
            simulation_engine="lammps",
            box_l=[10.0, 10.0, 10.0],
            lammps_units="lj",
            lammps_atom_style="atomic"
        )

        self.engine = self.pmb.simulation_engine

    def _create_particles(self):
        self.pmb.define_particle(
            name="Ar",
            sigma=3.405 * self.u.angstrom,
            epsilon=self.pmb.kT,
            cutoff=2.5 * self.u.reduced_length
        )

        self.pmb.create_particle(
            name="Ar",
            box_l=[10.0, 10.0, 10.0],
            number_of_particles=2,
            position=[[1, 1, 1], [3, 3, 3]]
        )

    def test_unit_conversion(self):

        cases = [
            (3.405 * self.u.angstrom, "length", 1.0),
            (39.948 * self.u.dalton, "mass", 1.0),
            (119.8 * self.u.kelvin, "temperature", 1.0),
            (self.pmb.kT, "energy", 1.0),
            (1.0 * self.u.reduced_time, "time", 1.0),
        ]

        for quantity, quantity_type, expected in cases:
            with self.subTest(quantity_type=quantity_type):
                result = self.engine._convert_units(
                    quantity, quantity_type
                )
                self.assertAlmostEqual(result, expected)

    def test_read_data(self):

        self.engine.read_data("system.data")

        command = self.engine.commands["system"][-1]

        self.assertEqual(
            shlex.split(command),
            ["read_data", "system.data"]
        )

    def test_read_data_add_offset(self):

        # self.engine.read_data("system.data")
        self.engine.read_data(
            "salt.data",
            add="append",
            offset=(1, 0, 0, 0, 0)
        )

        command = self.engine.commands["system"][-1]

        self.assertEqual(
            shlex.split(command),
            ["read_data", "salt.data", "add", "append",
             "offset", "1", "0", "0", "0", "0"]
        )

    def test_write_data(self):

        self._create_particles()

        with tempfile.TemporaryDirectory() as directory:
            filename = Path(directory) / "system.data"

            self.engine.write_data(
                str(filename),
                register_as_system_data=True
            )

            content = filename.read_text()

            self.assertIn("2 atoms", content)
            self.assertIn("1 atom types", content)
            self.assertIn("Masses", content)
            self.assertIn("Atoms # atomic", content)

    def test_lj_interactions(self):
        self._create_particles()

        with tempfile.TemporaryDirectory() as directory:
            self.engine.write_data(
                str(Path(directory) / "system.data")
            )

            self.pmb.setup_lj_interactions(
                shift_potential=True
            )

        commands = self.engine.commands["interaction_styles"]
        command = next(
            cmd for cmd in commands if cmd.startswith("pair_style "))
        tokens = command.split()

        self.assertEqual(tokens[:2], ["pair_style", "lj/cut"])
        self.assertAlmostEqual(float(tokens[2]), 2.5)

        coefficients = self.engine.commands["interaction_coefficients"]

        pair_coeff = next(
            cmd for cmd in coefficients
            if cmd.startswith("pair_coeff ")
        ).split()

        self.assertEqual(pair_coeff[:3], ["pair_coeff", "1", "1"])

        np.testing.assert_allclose(
            list(map(float, pair_coeff[3:])),
            [1.0, 1.0, 2.5]
        )

        self.assertIn("pair_modify shift yes", commands)

    def test_velocity_create(self):

        self.engine.initialize_velocities(
            style="create",
            temperature=119.8 * self.u.kelvin,
            seed=42
        )

        command = self.engine.commands["settings"][-1]
        tokens = command.split()

        self.assertEqual(tokens[:3], ["velocity", "all", "create"])
        self.assertAlmostEqual(float(tokens[3]), 1.0)
        self.assertEqual(tokens[4], "42")

    def test_velocity_set(self):

        self.engine.initialize_velocities(
            style="set",
            vx=1.0 * self.u.reduced_velocity,
            vy=0.0 * self.u.reduced_velocity,
            vz=None
        )

        command = self.engine.commands["settings"][-1]
        tokens = command.split()

        self.assertEqual(tokens[:3], ["velocity", "all", "set"])
        self.assertAlmostEqual(float(tokens[3]), 1.0)
        self.assertAlmostEqual(float(tokens[4]), 0.0)
        self.assertEqual(tokens[5], "NULL")

    def test_velocity_scale(self):

        self.engine.initialize_velocities(
            style="scale",
            temperature=119.8 * self.u.kelvin
        )

        command = self.engine.commands["settings"][-1]
        tokens = command.split()

        self.assertEqual(tokens[:3], ["velocity", "all", "scale"])
        self.assertAlmostEqual(float(tokens[3]), 1.0)

    def test_invalid_velocity_arguments(self):

        with self.assertRaises(ValueError):
            self.engine.initialize_velocities(seed=-1)

        with self.assertRaises(ValueError):
            self.engine.initialize_velocities(dist="invalid")

        with self.assertRaises(ValueError):
            self.engine.initialize_velocities(group="undefined")

        with self.assertRaises(ValueError):
            self.engine.initialize_velocities(
                temperature=-100.0 * self.u.kelvin
            )

    def test_set_neighbor(self):
        # Default parameters
        self.engine.set_neighbor()

        command = self.engine.commands["settings"][-1]
        self.assertEqual(command, "neighbor 0.3 bin")

        # Custom parameters
        self.engine.set_neighbor(
            skin=0.5 * self.pmb.units.reduced_length,
            style="nsq"
        )

        command = self.engine.commands["settings"][-1]
        self.assertEqual(command, "neighbor 0.5 nsq")

        # Invalid parameters
        with self.assertRaises(ValueError):
            self.engine.set_neighbor(
                skin=-0.5 * self.pmb.units.reduced_length
            )

        with self.assertRaises(ValueError):
            self.engine.set_neighbor(style="invalid")

    def test_set_neigh_modify(self):
        # Default parameters
        self.engine.set_neigh_modify()

        command = self.engine.commands["settings"][-1]
        self.assertEqual(
            command, "neigh_modify every 1 delay 0 check yes"
        )

        # Custom parameters
        self.engine.set_neigh_modify(every=2, delay=10, check=False)

        command = self.engine.commands["settings"][-1]
        self.assertEqual(
            command, "neigh_modify every 2 delay 10 check no"
        )

        # Invalid parameters
        with self.assertRaises(ValueError):
            self.engine.set_neigh_modify(every=0)

        with self.assertRaises(ValueError):
            self.engine.set_neigh_modify(delay=-1)

        with self.assertRaises(ValueError):
            self.engine.set_neigh_modify(every=3, delay=10)

        with self.assertRaises(TypeError):
            self.engine.set_neigh_modify(check="yes")


if __name__ == "__main__":
    unittest.main()
