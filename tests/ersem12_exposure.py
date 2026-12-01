"""Measure real seasonal exposure and oxygen impact in official GOTM L4."""
import argparse
import json
from pathlib import Path
import numpy as np
from netCDF4 import Dataset, num2date
from ersem11_hosts import prepare

def configure(folder,dt):
    prepare("gotm",folder,dt)
    p=folder/"gotm.yaml"
    raw=p.read_text()
    # Only replace the research output block, preserving native physical forcing.
    raw=raw[:raw.rindex("\noutput:")]
    raw+="\noutput:\n  oxygen_gc:\n    format: netcdf\n    time_unit: hour\n    time_step: 1\n    time_method: point\n    xtype: double\n    sync_interval: 0\n    variables:\n"
    for name in ("Z4_overwintering","Z4_fZIO3c","Z4_c","O2_o","O3_c","h"):
        raw+=f"    - source: {name}\n      time_method: point\n"
    p.write_text(raw)

def inspect(folder,dest,variant,dt):
    with Dataset(folder/"oxygen_gc.nc") as d:
        t=d.variables["time"]
        dates=num2date(t[:],t.units,calendar=getattr(t,"calendar","standard"))
        def field(name):
            keys=[k for k in d.variables if k.lower().replace("/","_")==name.lower()]
            if len(keys)!=1:raise RuntimeError(f"Missing {name}; fields: {list(d.variables)}")
            v=np.ma.asarray(d.variables[keys[0]][:]).squeeze()
            if np.ma.is_masked(v) or not np.isfinite(v).all():raise RuntimeError(f"Nonfinite field {name}")
            return np.asarray(v,dtype=float)
        ow=field("Z4_overwintering")
        respiration=field("Z4_fZIO3c")
        h=field("h")
        oxygen=field("O2_o")
        dic=field("O3_c")
        if ow.ndim!=1 or oxygen.ndim!=2 or h.shape!=oxygen.shape or respiration.shape!=oxygen.shape or len(ow)!=len(oxygen):
            raise RuntimeError(f"Unexpected dimensions {ow.shape} {oxygen.shape} {h.shape} {respiration.shape}")
        if not np.all(h>0):raise RuntimeError("Invalid layer thickness")
        # mmol/m2/day of respiration-related oxygen demand during diapause.
        demand=(respiration*h).sum(axis=1)*.1*(ow>.5)
        inventory=(oxygen*h).sum(axis=1)
        avg=inventory/h.sum(axis=1)
        avg_dic=(dic*h).sum(axis=1)/h.sum(axis=1)
        # Hourly point samples are a quadrature estimate, not a flux integral.
        days=np.asarray([(v-dates[0]).total_seconds()/86400 for v in dates])
        total=float(np.sum((demand[1:]+demand[:-1])*.5*np.diff(days)))
        result={"variant":variant,"dt":dt,"samples":len(ow),"first_time":str(dates[0]),"last_time":str(dates[-1]),
                "overwinter_hours_sampled":int(np.sum(ow>.5)),"overwinter_fraction":float(np.mean(ow>.5)),
                "gross_overwinter_oxygen_demand_mmol_m2":total,"min_oxygen_mmol_m3":float(oxygen.min()),
                "mean_column_oxygen_mmol_m3":float(avg.mean()),"mean_dic_mmol_m3":float(avg_dic.mean()),
                "max_overwinter_demand_mmol_m2_day":float(demand.max()),
                "mean_column_inventory_mmol_m2":float(inventory.mean())}
        dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(result,indent=2))
        np.savez_compressed(dest.parent/"series.npz",days=days,avg=avg,oxygen=oxygen,demand=demand,ow=ow)
        print(json.dumps(result,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["prepare","inspect"]);p.add_argument("folder",type=Path);p.add_argument("--dt",type=int,required=True);p.add_argument("--variant",default="baseline");p.add_argument("--output",type=Path,default=Path("results/summary.json"));a=p.parse_args()
    if a.action=="prepare":configure(a.folder,a.dt)
    else:inspect(a.folder,a.output,a.variant,a.dt)
