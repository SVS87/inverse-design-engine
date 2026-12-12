"""Local engineering workbench. Start with: streamlit run app.py"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.engine.applications import bend, cantilever, grid_study, splitter


def beam_page():
    st.title("Cantilever")
    st.subheader("Which available section is lightest and still meets my limits?")
    st.image(str(Path(__file__).parent / "docs" / "cantilever.svg"))
    left, right = st.columns(2)
    with left:
        span = st.number_input("Span (mm)", value=200.0)
        load = st.number_input("Transverse tip load (N)", value=100.0)
        modulus = st.number_input("Young’s modulus (GPa)", value=200.0)
    with right:
        density = st.number_input("Density (kg/m³)", value=8000.0)
        stress = st.number_input("Allowable bending stress (MPa)", value=35.0)
        displacement = st.number_input("Maximum tip deflection (mm)", value=0.22, format="%.3f")
    catalog = st.data_editor(pd.DataFrame(cantilever.CATALOG, columns=["Width b (mm)", "Bending height h (mm)"],
                                          dtype=float), num_rows="dynamic", hide_index=True)
    try:
        best, checks = cantilever.size_catalog(catalog.itertuples(index=False, name=None),
            span_mm=span, load_n=load, modulus_gpa=modulus, density_kg_m3=density,
            stress_limit=stress, deflection_limit=displacement)
    except (TypeError, ValueError) as error:
        st.error(str(error))
        return
    if best:
        st.success(f"Lightest feasible: {best.width_mm:g} × {best.depth_mm:g} mm · {best.mass_kg:.4g} kg")
    else:
        st.warning("No available section meets both limits.")
    st.dataframe([{"Width (mm)": r.width_mm, "Height (mm)": r.depth_mm, "Mass (kg)": r.mass_kg,
                   "Max stress (MPa)": r.stress_mpa, "Max surface strain (µε)": r.strain * 1e6,
                   "Tip deflection (mm)": r.deflection_mm, "Decision": "; ".join(reasons) or "Pass"}
                  for r, reasons in checks], hide_index=True)
    st.caption("Rectangular section, linearly elastic material, small deflection, tip load only. Self-weight excluded.")


def draw_case(case, reference=None, *, width="stretch"):
    """Render the actual cell mask, highlighting added solid and open ports."""
    pixels = np.empty((*case.solid.shape, 3), dtype=np.uint8)
    pixels[:] = (219, 241, 244)
    pixels[case.solid] = (39, 57, 70)
    if reference is not None:
        pixels[case.solid & ~reference.solid] = (220, 121, 43)
    for port in case.ports:
        pixels[port.rows, port.cols] = (10, 136, 109) if port.speed is not None else (61, 105, 198)
    st.image(pixels[::-1].copy(), width=width)


def splitter_page():
    st.title("Flow splitter")
    st.subheader("What geometry achieves my requested split, and at what pressure cost?")
    with st.form("splitter_request"):
        left, right = st.columns(2)
        with left:
            left_len = st.number_input("Left arm length (branch widths)", value=3., step=0.0625)
            target = st.number_input("Target left flow (%)", 0., 100., 60., key="split_target")
        with right:
            right_len = st.number_input("Right arm length (branch widths)", value=6., step=0.0625)
            tol = st.number_input("Tolerance (percentage points)", 0., 100., 1.)
        with st.expander("Advanced settings"):
            budget = st.number_input("New-simulation budget (runs)", min_value=0, value=0)
            st.caption("Zero uses saved measurements only. New CPU simulations can take minutes.")
        submitted = st.form_submit_button("Run splitter", type="primary")
    if submitted:
        st.session_state.pop("split_result", None)
        progress = st.empty()

        def update(event):
            if event["state"] == "running":
                progress.info(f"Simulating on the {event['grid']}-cell grid: {event['side']}, "
                              f"ledge height {event['height']}, length {event['length']} cells.")

        try:
            st.session_state.split_result = grid_study.run_selection(
                target, tol, budget, (left_len, right_len), on_event=update)
        except (ValueError, RuntimeError) as error:
            st.error(str(error))
        finally:
            progress.empty()
    result = st.session_state.get("split_result")
    if result is None:
        return
    arms = result["arms"]
    lo, hi = result["target"] - result["tolerance"], result["target"] + result["tolerance"]
    st.caption(f"Last run: arms {arms[0]:g}/{arms[1]:g} widths · target band {lo:g}–{hi:g}% left · "
               f"new simulations {result['used']}/{result['budget']}")
    events = result["events"]
    if result["status"] == 0:
        final = events[-1]
        st.success(f"Verified feasible on the {final['grid']}-cell grid ({final['source']}).")
        a, b, c = st.columns(3)
        a.metric("Achieved left flow", f"{final['left_share']:.4%}")
        b.metric("Requested band", f"{lo:g}–{hi:g}%")
        c.metric("Same-grid pressure penalty", f"{final['pressure_penalty']:+.4%}")
        control = splitter.junction_case(arms[1], width=32, left_length=arms[0], blocked_length=0)
        selected = splitter.junction_case(arms[1], width=32, left_length=arms[0],
            blocked_rows=final["height"], blocked_length=final["length"],
            restriction_side="right" if final["side"] == "right" else "left")
        a, b = st.columns(2)
        with a:
            st.markdown("**Unrestricted control**")
            draw_case(control)
            st.caption(f"{final['control_share']:.4%} left · Δp {final['control_drop']:.8g} lattice units")
        with b:
            st.markdown("**Selected geometry**")
            draw_case(selected, control)
            st.caption(f"Side: {final['side']} · opening {32-final['height']}/32 · length {final['length']} cells")
        st.caption("Green: inlet · blue: outlets · orange: ledge. First verified pass, not a global pressure minimum.")
    else:
        st.warning("No verified 32-cell design. The check history shows measured candidates and any unverified next step.")
    st.dataframe([{"Check": e["state"], "Grid (cells/width)": e["grid"], "Side": e["side"],
                   "Ledge height (cells)": e["height"], "Ledge length (cells)": e["length"],
                   "Left flow (%)": 100*e["left_share"] if "left_share" in e else None}
                  for e in events], hide_index=True)


def bend_page():
    st.title("90° bend")
    st.subheader("What does the solver predict for this bend?")
    draw_case(bend.bend_case(), width=280)
    st.caption("Fixed 8-cell-wide channel. Green: prescribed bottom inlet. Blue: right pressure outlet.")
    if st.button("Run bend analysis", type="primary"):
        with st.spinner("Solving the fixed bend on CPU…"):
            st.session_state.bend_result = bend.measure_bend()
    row = st.session_state.get("bend_result")
    if row:
        a, b = st.columns(2)
        a.metric("Pressure drop (lattice units)", f"{row['delta_p']:.10g}")
        b.metric("Flow imbalance", f"{row['flow_imbalance']:.5%}")
        a.metric("Inlet flux (lattice units)", f"{row['Q_in']:.10g}")
        b.metric("Outlet flux (lattice units)", f"{row['Q_out']:.10g}")
    st.caption("Analysis only. Bend-radius optimization and pressure predictions in physical units are future work.")


st.set_page_config(page_title="Engineering design workbench", layout="wide")
page = st.sidebar.radio("Engineering case", ["Cantilever", "Flow splitter", "90° bend"])
{"Cantilever": beam_page, "Flow splitter": splitter_page, "90° bend": bend_page}[page]()
