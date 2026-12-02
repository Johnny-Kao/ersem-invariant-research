"""Batch native scientific-contract screening. A completed job is not a confirmed defect."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import pyfabm
import yaml
from ersem11_native import ENV, CONFIGS

def model(data, folder, name):
    p = folder / (name + ".yaml")
    p.write_text(yaml.safe_dump(data, sort_keys=False))
    m = pyfabm.Model(str(p))
    for dep in m.dependencies:
        if dep.name in ENV:
            dep.value = ENV[dep.name]
    m.setCellThickness(1.)
    if not m.start():
        raise RuntimeError("Unresolved dependencies: " + str([d.name for d in m.dependencies if d.required and d.value is None]))
    return m

def assign(m, values):
    for k,v in values.items():
        m.findStateVariable(k).value = v

def rates(m, surface=False, bottom=False):
    return np.asarray(m.getRates(t=0.,surface=surface,bottom=bottom),dtype=float).reshape(-1)

def value(m,name):
    v=m.findDiagnosticVariable(name)
    return float(v.value)

def state(m):
    return {v.name:float(v.value) for v in m.state_variables}

def budget(m, data):
    # Independent pelagic inventory weights from ERSEM constituent registration
    # (mg C / 12.011, mmol N/P/Si, and Z4 fixed N:C and P:C quotas).
    # Boundary exchanges are disabled; only interior state tendencies are used.
    initial=state(m)
    names=list(initial)
    quantities=["total_carbon","total_nitrogen","total_phosphorus","total_silicate"]
    W=np.zeros((4,len(names)))
    interior={v.name for v in m.interior_state_variables}
    for i,k in enumerate(names):
        if k not in interior: continue
        inst,_,var=k.partition("/")
        if var=="c":
            W[0,i]=1. if inst=="O3" else 1./12.011
            if data["instances"].get(inst,{}).get("model")=="ersem/mesozooplankton":
                params=data["instances"][inst]["parameters"]
                W[1,i]=params["qnc"];W[2,i]=params["qpc"]
        elif var in ("n","p","s"):
            W[{"n":1,"p":2,"s":3}[var],i]=1.
    if not np.all(np.any(W,axis=1)):
        raise RuntimeError("Missing interior inventory pools")
    scenarios=[("official",{}),("low_nutrients",{"N1/p":.01,"N3/n":.1,"N4/n":.1,"N5/s":.1}),
               ("silicate_depletion",{"N5/s":0.}),("low_oxygen",{"O2/o":5.}),
               ("high_prey",{"P1/c":300.,"P1/n":3.78,"P1/p":.2358,"P1/Chl":3.}),
               ("low_prey",{k:x*.01 for k,x in initial.items() if k.split("/")[0] in ("P1","P2","P3","P4","Z5","Z6","R6")})]
    out=[]
    for name,changes in scenarios:
        assign(m,initial);assign(m,changes)
        dy=rates(m)
        if not np.isfinite(dy).all():
            out.append({"case":name,"status":"nonfinite","variables":[k for k,x in zip(names,dy) if not np.isfinite(x)]});continue
        gross=np.abs(W*dy).sum(axis=1)
        residual=W@dy
        out.append({"case":name,"status":"evaluated","budget":[{"quantity":q,"residual_per_s":float(e),"gross_per_s":float(g),"relative":float(abs(e)/max(g,1e-30))} for q,e,g in zip(quantities,residual,gross)]})
    assign(m,initial)
    return out

def overwinter(data,folder):
    modified=copy.deepcopy(data)
    modified["instances"]["Z4"]["parameters"]["repw"]=0.
    baseline=model(data,folder,"overwinter_base")
    control=model(modified,folder,"overwinter_no_respiration")
    cfg=data["instances"]["Z4"]["parameters"]
    initial=state(baseline)
    names=list(initial)
    out=[]
    for biomass in (1.2,10.,50.):
        for depth in (1.,10.,50.):
            for m in (baseline,control):
                assign(m,initial)
                assign(m,{"Z4/c":biomass})
                m.setCellThickness(depth)
                # Reduce prey other than the predator itself, preserving its quotas.
                assign(m,{k:v*.01 for k,v in initial.items() if k.split("/")[0] in ("P1","P2","P3","P4","Z5","Z6","R6")})
            a,b=rates(baseline),rates(control)
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                out.append({"biomass":biomass,"depth":depth,"status":"nonfinite"});continue
            delta=dict(zip(names,a-b))
            co2=delta["O3/c"]
            oxygen=delta["O2/o"]
            expected=-co2*12.011*cfg["urB1_O2"]
            out.append({"biomass":biomass,"depth":depth,"co2_delta":float(co2),"oxygen_delta":float(oxygen),"expected_oxygen_delta":float(expected),"respiration_active":bool(co2>1e-12),"missing_oxygen":bool(co2>1e-12 and abs(oxygen-expected)>1e-12)})
    return out

def carbonate(data,folder):
    o=copy.deepcopy(data["instances"]["O3"])
    o["parameters"]["iswASFLUX"]=0
    # Controlled dynamic TA probe, including for the Blackford empirical TA setup.
    o["parameters"]["iswtalk"]=5
    o["parameters"].pop("iswbioalk",None)
    o["initialization"].pop("bioalk",None)
    o["initialization"]["TA"]=2300.
    o.pop("coupling",None)
    m=model({"instances":{"O3":o}},folder,"carbonate")
    cases=[]
    for s,dic in ((.5,500.),(5.,800.),(15.,1300.),(25.,1800.),(35.,2130.)):
        for temp in (5.,15.,25.):
            for p in (0.,100.,1000.):
                for ratio in (.9,1.,1.08,1.2):
                    cases.append((s,dic,temp,p,ratio))
    def scan(cases):
        out={}
        for s,dic,temp,p,ratio in cases:
            for k,v in {"practical_salinity":s,"temperature":temp,"pressure":p}.items():
                m.findDependency(k).value=v
            assign(m,{"O3/c":dic,"O3/TA":dic*ratio})
            rates(m)
            ph=value(m,"O3/pH")
            pc=value(m,"O3/pCO2")
            parts=[value(m,"O3/"+v) for v in ("CarbA","BiCarb","Carb")]
            h=value(m,"O3/Hplus")
            key=str((s,dic,temp,p,ratio))
            finite=bool(np.isfinite([ph,pc,h,*parts]).all())
            out[key]={"finite":finite,"pH":ph if finite else None,"pCO2":pc if finite else None,
                      "dic_relative_residual":abs(sum(parts)-dic)/dic if finite else None,
                      "negative_species":bool(min(parts)<0) if finite else None}
        return out
    forward=scan(cases); reverse=scan(reversed(cases))
    anomalies=[]
    for k,a in forward.items():
        b=reverse[k]
        if not a["finite"] or not b["finite"] or a["negative_species"] or a["dic_relative_residual"]>1e-4 or abs(a["pH"]-b["pH"])>1e-4:
            anomalies.append({"case":k,"forward":a,"reverse":b})
    return {"cases":len(cases),"anomalies":anomalies,"max_dic_residual":max((x["dic_relative_residual"] for x in forward.values() if x["finite"]),default=None)}

def calcite(data,folder):
    d=copy.deepcopy(data)
    # Controlled dynamic TA and hyperbolic branch; not the official configuration.
    o=d["instances"]["O3"]
    o["parameters"]["iswtalk"]=5
    o["parameters"].pop("iswbioalk",None)
    o["initialization"].pop("bioalk",None)
    o["initialization"]["TA"]=2300.
    for name in ("L2","bL2"):
        p=d["instances"][name]["parameters"]
        p["iswcal"]=2;p["KcalomX"]=.5
        p.pop("ncalc",None);p.pop("ndiss",None)
    m=model(d,folder,"hyperbolic")
    assign(m,{"L2/c":10.,"bL2/c":10.})
    out=[]
    for ta in (1800.,2000.,2200.,2300.,2400.,2600.,2800.):
        assign(m,{"O3/TA":ta})
        dy=rates(m)
        omega=value(m,"O3/Om_cal")
        diss=value(m,"L2/L2O3c")
        out.append({"TA":ta,"omega":omega,"pelagic_dissolution":diss,"above_saturation_dissolution":bool(omega>1. and diss< -1e-9),"finite_rates":bool(np.isfinite(dy).all()),"nondefault":True})
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument("--ersem",type=Path,required=True);p.add_argument("--config-index",type=int,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    data=yaml.safe_load((a.ersem/"testcases"/CONFIGS[a.config_index]).read_text().replace("\t","  "))
    for k in ("dm","dw","db"):data["instances"].pop(k,None)
    folder=a.output.parent;folder.mkdir(parents=True,exist_ok=True)
    results={}
    tests={"pelagic_budget":lambda:budget(model(data,folder,"budget"),data),"ERSEM-12":lambda:overwinter(data,folder),"carbonate_closure":lambda:carbonate(data,folder),"ERSEM-13_nondefault":lambda:calcite(data,folder)}
    for name,fn in tests.items():
        try: results[name]={"status":"evaluated","result":fn()}
        except Exception as e: results[name]={"status":"test_error","error":repr(e)}
        a.output.write_text(json.dumps(results,indent=2,allow_nan=False))
        print(name,json.dumps(results[name],allow_nan=False),flush=True)
    if any(v["status"]=="test_error" for v in results.values()):raise SystemExit("One or more independent checks could not execute")
if __name__=="__main__":main()
