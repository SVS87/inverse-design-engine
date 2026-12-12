"""A constant-width 90-degree bend: bottom velocity inlet, right pressure outlet."""
import numpy as np

from ..physics.flow_case import FlowCase, Port, parabolic_inlet, solve_case


def bend_case(width=8, mean_speed=0.001):
    # Three widths of straight pipe on either side of the square elbow.
    solid = np.ones((4 * width, 4 * width), dtype=bool)
    solid[:, :width] = False
    solid[-width:, :] = False
    inlet = Port(0, slice(0, width), (0, 1), speed=parabolic_inlet(width, mean_speed))
    outlet = Port(slice(-width, None), -1, (-1, 0), density=1.0)
    return FlowCase(solid, (inlet, outlet))


def measure_bend(width=8, mean_speed=0.001):
    case = bend_case(width, mean_speed)
    rho, ux, uy, steps, residual = solve_case(case)
    inlet, outlet = case.ports
    q_in = inlet.inward_flux(ux, uy)
    q_out = -outlet.inward_flux(ux, uy)
    drop = (rho[inlet.rows, inlet.cols].mean() - rho[outlet.rows, outlet.cols].mean()) / 3
    return dict(delta_p=drop, Q_in=q_in, Q_out=q_out, flow_imbalance=abs(q_in-q_out)/q_in,
                steps=steps, residual=residual)


def cli():
    row = measure_bend()
    print(f"90-degree bend: pressure drop {row['delta_p']:.10g} lattice units; "
          f"inlet flow {row['Q_in']:.10g}, outlet flow {row['Q_out']:.10g}, "
          f"imbalance {row['flow_imbalance']:.5%}.")
