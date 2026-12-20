"""Measure one headless PyChrono BMW at its production integration frequencies."""
import json
from pathlib import Path
import sys
import time
import pychrono as chrono
import pychrono.vehicle as veh

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/'datasets/bmw_40s_combinations'
sys.path.insert(0,str(DATA/'source'))
from simulation_sol_plat import get_body_states
from driving_scenarios import commands,set_profile

def vehicle_setup():
    car=veh.BMW_E90()
    car.SetContactMethod(chrono.ChContactMethod_SMC)
    car.SetChassisCollisionType(veh.CollisionType_NONE)
    car.SetChassisFixed(False)
    car.SetInitPosition(chrono.ChCoordsysd(chrono.ChVector3d(0,0,.6),chrono.ChQuaterniond(1,0,0,0)))
    car.SetTireType(veh.TireModelType_TMSIMPLE)
    car.SetTireStepSize(.001)
    car.Initialize()
    system=car.GetSystem()
    system.SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)
    ground=veh.RigidTerrain(system)
    material=chrono.ChContactMaterialSMC()
    material.SetFriction(.9)
    material.SetRestitution(.01)
    material.SetYoungModulus(2e7)
    ground.AddPatch(material,chrono.CSYSNORM,3000.,3000.)
    ground.Initialize()
    return car,ground,system

def run(dense):
    car,ground,system=vehicle_setup()
    body=car.GetVehicle().GetChassisBody()
    u=veh.DriverInputs()
    u.m_braking=.4
    dt=.002
    def advance():
        t=system.GetChTime()
        ground.Synchronize(t)
        car.Synchronize(t,u,ground)
        ground.Advance(dt)
        car.Advance(dt)
    for _ in range(1000):
        advance()
    initial=get_body_states(body)
    states=[]
    start=time.perf_counter()
    for i,command in enumerate(dense):
        u.m_throttle,u.m_braking,u.m_steering=command
        advance()
        if (i+1)%10==0:
            states.append(get_body_states(body))
    duration=time.perf_counter()-start
    assert len(states)==2000
    return duration,initial

if __name__=='__main__':
    manifest=json.loads((DATA/'manifest.json').read_text())
    rows=[next(e for e in manifest['episodes'] if e['file'].startswith(prefix+'_')) for prefix in ('2155','2444','2178')]
    cases=[]
    for row in rows:
        set_profile(row['control_knots'])
        dense=[commands(row['scenario'],i*.002) for i in range(20000)]
        samples=[]
        for _ in range(3):
            elapsed,initial=run(dense)
            samples.append(elapsed)
            print(row['file'],round(elapsed,4),flush=True)
        cases.append({'file':row['file'],'commands':dense[::10],'initial':initial,'chrono_wall_seconds':samples})
    (HERE/'chrono_raw.json').write_text(json.dumps(cases))
