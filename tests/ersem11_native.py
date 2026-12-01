"""Native ERSEM sediment-layer ordering qualification, not a proposed fix."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pyfabm
import yaml

ENV = {
    "longitude": -4.15, "latitude": 50.25,
    "number_of_days_since_start_of_the_year": 0.,
    "temperature": 10., "wind_speed": 1.,
    "surface_downwelling_shortwave_flux": 50.,
    "practical_salinity": 35., "pressure": 10.,
    "density": 1035., "mole_fraction_of_carbon_dioxide_in_air": 280.,
    "absorption_of_silt": .07, "bottom_stress": 0.,
    # Blackford standard-light uses concentration (mg/m3) rather than attenuation.
    # Its EPSESS = 4e-5 m2/mg, so 1750 mg/m3 yields the same 0.07 m^-1.
    "mass_concentration_of_silt": 1750.,
    "cell_thickness": 1.,
}
CONFIGS = [
    "fabm-ersem-26.02-dvm.yaml",
    "ersem-15.06/fabm-ersem-15.06-L4-ben-docdyn-iop.yaml",
    "ersem-Blackford2024/fabm-ersem-Blackford2004-L4-ben-stdbac-stdlight.yaml",
]
SCENARIOS = [
    ("unforced", None, None),
    ("oxic", 200., 5.),
    ("reoxygenation_low_nitrate", 200., 1.),
    ("reoxygenation_moderate_nitrate", 200., 5.),
]

def run(config, scenario, oxygen, nitrate, dt, days, work):
    data = yaml.safe_load(config.read_text().replace("\t", "  "))
    # Match upstream's zero-dimensional tutorial: remove only DVM modules.
    for name in ("dm", "dw", "db"):
        data["instances"].pop(name, None)
    path = work / "model.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    m = pyfabm.Model(str(path))
    for dep in m.dependencies:
        if dep.name in ENV:
            dep.value = ENV[dep.name]
    m.setCellThickness(1.)
    assert m.checkReady(), "Unresolved native dependencies"
    names = [v.name for v in m.state_variables]
    i1, i2 = names.index("ben_col/D1m"), names.index("ben_col/D2m")
    io, ino = names.index("O2/o"), names.index("N3/n")
    y = np.array([float(v.value) for v in m.state_variables])
    initial = y[[i1, i2]].tolist()
    min_gap = float(y[i2]-y[i1])
    max_inversion = 0.
    first = None
    first_outward = None
    status = "completed"
    samples = []
    dtot = data["instances"]["ben_col"]["parameters"]["d_tot"]
    # The forced experiments are controlled 0-D water/sediment tests, not field hindcasts.
    # Restore only water-column oxygen and nitrate; keep native sediment tendencies.
    for step in range(int(days*86400/dt)+1):
        t = step*dt
        if oxygen is not None:
            y[io] = 10. if scenario.startswith("reoxygenation") and t < 3*86400 else oxygen
            y[ino] = nitrate
        if not np.all(np.isfinite(y)):
            status = "nonfinite_state"
            break
        for var, val in zip(m.state_variables, y):
            var.value = val
        dy = np.asarray(m.getRates(t=t), dtype=float).reshape(-1)
        if not np.all(np.isfinite(dy)):
            status = "nonfinite_rates"
            break
        gap = float(y[i2]-y[i1])
        min_gap = min(min_gap, gap)
        max_inversion = max(max_inversion, -gap)
        if gap < -1e-9 and first is None:
            first = {"day": t/86400, "D1m": float(y[i1]), "D2m": float(y[i2]),
                     "O2": float(y[io]), "NO3": float(y[ino]),
                     "dD1_dt": float(dy[i1]), "dD2_dt": float(dy[i2])}
        if gap >= 0 and gap < .001 and dy[i2] < dy[i1] and first_outward is None:
            first_outward = {"day": t/86400, "gap_m": gap,
                             "gap_rate_m_s": float(dy[i2]-dy[i1])}
        if step % max(1, int(86400/dt)) == 0 or (first and first["day"] == t/86400):
            samples.append({"day": t/86400, "D1m": float(y[i1]), "D2m": float(y[i2]),
                            "O2": float(y[io]), "NO3": float(y[ino])})
        if y[i1] < 0 or y[i2] > dtot or gap < -1e-9:
            status = "geometry_violation"
            break
        # No clipping or state repair: report the baseline faithfully.
        y += dt*dy
        # Stop on substantially negative non-geometry concentrations rather than
        # attribute an unstable explicit integration to the sediment geometry.
        invalid = [names[i] for i,v in enumerate(y)
                   if v < -1e-5 and i not in (i1,i2)
                   and not any(s in names[i] for s in ("o_deep", "benTA", "TA", "alkalinity"))
                   and not (oxygen is not None and i in (io, ino))]
        if invalid:
            status = "negative_other_state"
            samples.append({"day": (t+dt)/86400, "negative": invalid[:10]})
            break
    return {"configuration": str(config), "scenario": scenario, "dt_s": dt,
            "initial_depths_m": initial, "status": status, "min_gap_m": min_gap,
            "max_inversion_m": max_inversion, "first_crossing": first,
            "near_boundary_outward": first_outward, "samples": samples}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ersem", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--days", type=float, default=14.)
    p.add_argument("--config-index", type=int, required=True)
    p.add_argument("--dt", type=float, default=300.)
    args = p.parse_args()
    work = args.output.parent
    work.mkdir(parents=True, exist_ok=True)
    results = []
    for name, o, n in SCENARIOS:
        try:
            result = run(args.ersem / "testcases" / CONFIGS[args.config_index],
                         name, o, n, args.dt, args.days, work)
        except Exception as exc:
            result = {"scenario": name, "status": "test_error", "error": repr(exc)}
        results.append(result)
        print(json.dumps({k:v for k,v in result.items() if k!="samples"}), flush=True)
        args.output.write_text(json.dumps(results, indent=2, allow_nan=False))
    if all(r["status"] == "test_error" for r in results):
        raise SystemExit("All scenarios failed to initialize or run")
    # Workflow success means evidence collection completed, not that the hypothesis passed.
if __name__ == "__main__":
    main()
