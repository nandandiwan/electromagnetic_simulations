"""Check the notebook's transform against independent outgoing Hankel fields.

Run: MPLCONFIGDIR=/tmp/mpl python -m unittest discover -s tests -v
The notebook itself also checks the full FDTD runs against array factors.
"""
import json
from pathlib import Path
import unittest

import numpy as np
from scipy.special import hankel2


namespace = {}
notebook = json.loads((Path(__file__).resolve().parents[1] / 'antenna.ipynb').read_text())
for cell in notebook['cells']:
    source = ''.join(cell['source'])
    if cell['cell_type'] == 'code' and (
        source.startswith('import numpy') or
        source.startswith('class PML_test:') or
        source.startswith('class NearToFar:')
    ):
        exec(compile(source, 'antenna.ipynb', 'exec'), namespace)
PML_test = namespace['PML_test']
NearToFar = namespace['NearToFar']
normalized_power = namespace['normalized_power']


class NearToFarTests(unittest.TestCase):
    def test_outgoing_hankel_fields_on_staggered_grid(self):
        # An off-center complex array detects reversed normals / spatial phase,
        # and synthesizing E and H at different times tests the leapfrog phase.
        sim = PML_test(181, 181)
        wavelength = 64
        k = 2 * np.pi / wavelength
        f = sim.S / wavelength
        monitors = [NearToFar(sim, bounds, f, 10)
                    for bounds in [(35, 143, 42, 137), (24, 155, 27, 152)]]
        sources = [(4.3, -11.2, 1), (-6.1, 9.5, 0.6j)]

        def fields(x, y, component):
            value = np.zeros(np.broadcast_shapes(x.shape, y.shape), complex)
            for sx, sy, current in sources:
                dx, dy = x - sx, y - sy
                r = np.hypot(dx, dy)
                if component == 'E':
                    value += current * hankel2(0, k*r)
                elif component == 'Hx':
                    value += -1j * current * hankel2(1, k*r) * dy/r
                else:
                    value += 1j * current * hankel2(1, k*r) * dx/r
            return value

        x = np.arange(sim.Nx) - sim.Nx//2
        y = np.arange(sim.Ny) - sim.Ny//2
        E = fields(x[:, None], y[None, :], 'E')
        Hx = fields(x[:, None], y[None, :-1] + 0.5, 'Hx')
        Hy = fields(x[:-1, None] + 0.5, y[None, :], 'Hy')
        count = int(round(1/f))
        for n in range(1, count + 1):
            sim.n = n
            sim.Ez[:] = np.real(E * np.exp(2j*np.pi*f*n))
            sim.Hx[:] = np.real(Hx * np.exp(2j*np.pi*f*(n-0.5)))
            sim.Hy[:] = np.real(Hy * np.exp(2j*np.pi*f*(n-0.5)))
            for monitor in monitors:
                monitor.record(sim)
        phi = np.linspace(0, 2*np.pi, 361)
        # Green's identity with E=H0^(2) gives F = (4/k) * array factor.
        exact = (4/k) * sum(current * np.exp(1j*k*(sx*np.cos(phi)+sy*np.sin(phi)))
                            for sx, sy, current in sources)
        for monitor in monitors:
            measured = monitor.far_field(phi) / (count/2)
            relative_error = np.max(np.abs(measured-exact)) / np.max(np.abs(exact))
            self.assertLess(relative_error, 0.002)

    def test_invalid_contours_and_empty_measurements(self):
        sim = PML_test(101, 101)
        with self.assertRaises(ValueError):
            NearToFar(sim, (5, 90, 10, 90), 0.01, 10)
        sim.add_point_source(50, 50, lambda n: 0)
        with self.assertRaises(ValueError):
            NearToFar(sim, (60, 80, 20, 80), 0.01, 10)
        sim.add_pec_region(slice(12, 14), slice(50, 55))
        with self.assertRaises(ValueError):
            NearToFar(sim, (20, 80, 20, 80), 0.01, 10)
        sim.sigma_norm[:] = 0
        monitor = NearToFar(sim, (20, 80, 20, 80), 0.01, 10)
        with self.assertRaises(ValueError):
            monitor.far_field(np.array([0.0]))
        with self.assertRaises(ValueError):
            normalized_power(np.zeros(4))


if __name__ == '__main__':
    unittest.main()
