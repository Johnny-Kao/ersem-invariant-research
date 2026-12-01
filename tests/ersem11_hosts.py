"""Configure and inspect the actual upstream GOTM and FABM0d drivers."""
import argparse
import json
from pathlib import Path
import numpy as np
import yaml
from netCDF4 import Dataset, num2date

FIELDS = ["ben_col_D1m", "ben_col_D2m", "K3_n", "K4_n", "G2_o", "O2_o", "N3_n"]

def prepare(host, folder, dt):
    if host == "gotm":
        p = folder / "gotm.yaml"
        # GOTM's Fortran YAML accepts unquoted wildcard scalars that PyYAML
        # treats as aliases. Preserve the upstream input verbatim except dt
        # and the final output section (validated by exact anchors).
        import re
        raw = p.read_text()
        raw, n = re.subn(r"(?m)^(   dt:\s*)[0-9.]+", lambda m: m[1]+str(dt), raw)
        if n != 1:
            raise RuntimeError("Expected exactly one time-step setting")
        matches = list(re.finditer(r"(?m)^output:\s*(?:#.*)?$", raw))
        if len(matches) != 1:
            raise RuntimeError("Expected one output section")
        prefix = raw[:matches[0].start()]
        if re.search(r"(?m)^\S", raw[matches[0].end():]):
            raise RuntimeError("Output section must be the final top-level section")
        output = {"output": {"geometry": {
            "format": "netcdf", "time_unit": "dt", "time_step": 1,
            "time_method": "point", "xtype": "double", "sync_interval": 0,
            "variables": [{"source": name, "time_method": "point"} for name in FIELDS[:2]]
        }}}
        p.write_text(prefix + yaml.safe_dump(output, sort_keys=False))
    else:
        p = folder / "run.nml"
        import re
        s = re.sub(r"(?m)^dt\s*=\s*\d+", f"dt={dt}", p.read_text())
        p.write_text(s)
        (folder / "output.yaml").write_text(yaml.safe_dump({"output": {
            "title": "ERSEM-11 geometry", "time_unit": "dt", "time_step": 1,
            "variables": [{"source": name, "time_method": "point"} for name in FIELDS[:2]]
        }}, sort_keys=False))

def inspect(host, folder, dest):
    file = folder / ("geometry.nc" if host == "gotm" else "output.nc")
    if not file.is_file():
        files = list(folder.glob("*.nc"))
        if len(files) != 1:
            raise RuntimeError(f"Cannot identify model output: {files}")
        file = files[0]
    with Dataset(file) as d:
        def field(name):
            candidates = [k for k in d.variables if k.replace("/", "_").lower() == name.lower()]
            if len(candidates) != 1:
                raise RuntimeError(f"Missing/ambiguous {name}; fields={list(d.variables)}")
            a = np.ma.asarray(d.variables[candidates[0]][:]).squeeze()
            if a.ndim != 1 or np.ma.is_masked(a) or not np.all(np.isfinite(a)):
                raise RuntimeError(f"Invalid {name}: {a.shape}")
            return np.asarray(a, dtype=float)
        a, b = field("ben_col_D1m"), field("ben_col_D2m")
        gap = b-a
        bad = (a < -1e-9) | (gap < -1e-9) | (b > .3+1e-9)
        if len(a) < 100:
            raise RuntimeError("Insufficient output samples")
        time = d.variables["time"]
        t = num2date(time[:], time.units, calendar=getattr(time,"calendar","standard"))
        i = int(np.argmin(gap))
        result = {"host": host, "samples": len(gap), "first_time": str(t[0]),
                  "last_time": str(t[-1]), "min_gap_m": float(gap[i]),
                  "min_gap_time": str(t[i]), "D1_at_min_gap_m": float(a[i]),
                  "D2_at_min_gap_m": float(b[i]), "min_D1_m": float(a.min()),
                  "max_D2_m": float(b.max()), "violations": int(bad.sum()),
                  "first_violation": str(t[np.flatnonzero(bad)[0]]) if bad.any() else None}
        print(json.dumps(result, indent=2))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(result, indent=2)+"\n")

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare","inspect"])
    p.add_argument("host", choices=["gotm","fabm0d"])
    p.add_argument("folder",type=Path)
    p.add_argument("--dt",type=int,default=900)
    p.add_argument("--output",type=Path,default=Path("results/summary.json"))
    a=p.parse_args()
    if a.action=="prepare":
        prepare(a.host,a.folder,a.dt)
    else:
        inspect(a.host,a.folder,a.output)
