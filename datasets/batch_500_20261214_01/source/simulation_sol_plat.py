"""Exemple PyChrono : une BMW E90 sur sol plat, avec rendu 3D optionnel.

Lancement depuis ce dossier : ./lancer_simulation.command
"""
import csv
import argparse
import math
from datetime import datetime
from itertools import count
from pathlib import Path
from time import perf_counter

import pychrono as chrono
import pychrono.vehicle as veh


BODY_STATE_COLUMNS = ['body_roll_rad', 'body_pitch_rad', 'yaw_rate_body_rad_s',
                      'v_longitudinal_m_s', 'v_lateral_m_s']
_RENDER_LIFETIME = []


def get_body_states(chassis):
    """ZYX attitude; COM velocity and angular velocity in chassis REF axes.

    Axes: X forward, Y left, Z up. Right-hand positive angles/rates.
    Positive roll: left side up; positive pitch: nose down; positive yaw: left.
    Yaw rate is body angular velocity r, not the Euler heading derivative.
    """
    rotation = chassis.GetFrameRefToAbs().GetRot()
    forward = rotation.Rotate(chrono.ChVector3d(1, 0, 0))
    left = rotation.Rotate(chrono.ChVector3d(0, 1, 0))
    up = rotation.Rotate(chrono.ChVector3d(0, 0, 1))
    roll = math.atan2(left.z, up.z)
    pitch = math.atan2(-forward.z, math.hypot(forward.x, forward.y))
    velocity = rotation.RotateBack(chassis.GetPosDt())
    angular_velocity = rotation.RotateBack(chassis.GetAngVelParent())
    return [roll, pitch, angular_velocity.z, velocity.x, velocity.y]


def draw_live_telemetry(vis, states, time_s, replay=False, caption=None, command_text=None):
    """Draw camera-anchored telemetry using the renderer's label API."""
    import pychrono.irrlicht as irr
    roll, pitch, yaw_rate, forward_speed, lateral_speed = states
    lines = [
        f'BMW E90 | {caption or ("CSV REPLAY" if replay else "LIVE TELEMETRY")} | {time_s:7.1f} s',
        f'Pitch        {math.degrees(pitch):+8.2f} deg   (+ nose down)',
        f'Roll         {math.degrees(roll):+8.2f} deg   (+ left side up)',
        f'Yaw rate     {math.degrees(yaw_rate):+8.2f} deg/s (+ left)',
        f'Forward      {forward_speed:+8.2f} m/s',
        f'Lateral      {lateral_speed:+8.2f} m/s   (+ left)',
        command_text or ('Arrows: camera | Reconstructed flat-road motion' if replay else 'W accelerate | S brake | A/D steer'),
    ]
    camera = vis.GetChaseCamera()
    eye = camera.GetCameraPos()
    direction = (camera.GetTargetPos() - eye).GetNormalized()
    right = direction.Cross(chrono.ChVector3d(0, 0, 1))
    if right.Length() < 1e-6:
        right = chrono.ChVector3d(1, 0, 0)
    else:
        right.Normalize()
    up = right.Cross(direction).GetNormalized()
    anchor = eye + direction * 5.0 - right * 5.15 + up * 3.2
    for row, line in enumerate(lines):
        point = anchor - up * (row * 0.22)
        irr.DrawLabel3D(vis, line, point + right * 0.009 - up * 0.009,
                        chrono.ChColor(0, 0, 0), False)
        irr.DrawLabel3D(vis, line, point, chrono.ChColor(1, 1, 1), False)


def main(show_3d=False, keyboard=False, duration=None, snapshot=None, output_path=None,
         scenario=None, warmup=0.0, no_hold=False, throttle_scale=1.0, steering_scale=1.0,
         time_scale=1.0, delay_s=0.0, brake_scale=1.0):
    if keyboard and scenario:
        raise ValueError('Choose keyboard control or an automatic scenario.')
    show_3d = show_3d or keyboard
    duration = duration if duration is not None else (float('inf') if keyboard else 10.0)
    vehicle = veh.BMW_E90()
    vehicle.SetContactMethod(chrono.ChContactMethod_SMC)
    vehicle.SetChassisCollisionType(veh.CollisionType_NONE)
    vehicle.SetChassisFixed(False)
    vehicle.SetInitPosition(
        chrono.ChCoordsysd(chrono.ChVector3d(0, 0, 0.6), chrono.ChQuaterniond(1, 0, 0, 0))
    )
    vehicle.SetTireType(veh.TireModelType_TMSIMPLE)
    vehicle.SetTireStepSize(0.001)
    vehicle.Initialize()
    if show_3d:
        vehicle.SetChassisVisualizationType(chrono.VisualizationType_MESH)
        vehicle.SetSuspensionVisualizationType(chrono.VisualizationType_PRIMITIVES)
        vehicle.SetSteeringVisualizationType(chrono.VisualizationType_PRIMITIVES)
        vehicle.SetWheelVisualizationType(chrono.VisualizationType_MESH)
        vehicle.SetTireVisualizationType(chrono.VisualizationType_MESH)
    vehicle.GetSystem().SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)

    terrain = veh.RigidTerrain(vehicle.GetSystem())
    material = chrono.ChContactMaterialSMC()
    material.SetFriction(0.9)
    material.SetRestitution(0.01)
    material.SetYoungModulus(2e7)
    patch = terrain.AddPatch(material, chrono.CSYSNORM, 500.0, 500.0)
    if show_3d:
        patch.SetColor(chrono.ChColor(0.65, 0.68, 0.62))
        patch.SetTexture(veh.GetVehicleDataFile('terrain/textures/tile4.jpg'), 200, 200)
    terrain.Initialize()

    # Settle the suspension before dataset time zero, without recording the drop.
    if warmup:
        settling = veh.DriverInputs()
        settling.m_braking = .4
        for _ in range(round(warmup / .002)):
            now = vehicle.GetSystem().GetChTime()
            terrain.Synchronize(now)
            vehicle.Synchronize(now, settling, terrain)
            terrain.Advance(.002)
            vehicle.Advance(.002)
    time_origin = vehicle.GetSystem().GetChTime()

    vis = None
    driver = None
    if show_3d:
        import pychrono.irrlicht
        vis = veh.ChWheeledVehicleVisualSystemIrrlicht()
        vis.SetWindowTitle(f'BMW E90 | AUTO SCENARIO: {scenario} | 10 seconds' if scenario
                           else 'BMW E90 | Live telemetry | W/S accelerate-brake, A/D steer')
        vis.SetWindowSize(1280, 800)
        vis.SetChaseCamera(chrono.ChVector3d(0, 0, 1.0), 7.0, 0.5)
        vis.Initialize()
        vis.AddLightDirectional()
        vis.AddSkyBox()
        vis.AttachVehicle(vehicle.GetVehicle())
        if keyboard:
            driver = veh.ChInteractiveDriver(vehicle.GetVehicle())
            driver.SetInputMode(veh.ChInteractiveDriver.InputMode_KEYBOARD)
            driver.SetKeyboardMode(veh.ChInteractiveDriver.KeyboardMode_HELD)
            driver.SetGains(4.0, 4.0, 6.0)
            driver.Initialize()
            vis.AttachDriver(driver)
            print('Conduite clavier : W accélérer, S freiner, A/D tourner.', flush=True)
            print('Flèches : caméra. Fermer la fenêtre pour terminer et sauvegarder.', flush=True)
        vehicle.GetVehicle().EnableRealtime(True)

    dt = 0.002
    filename = ('conduite_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.csv'
                if keyboard else 'trajectoire_sol_plat.csv')
    output = Path(output_path) if output_path else Path(__file__).parent / 'recordings' / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f'Recording CSV: {output}', flush=True)
    start = perf_counter()
    with output.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['time_s', 'throttle', 'brake', 'steering', 'x_m', 'y_m', 'z_m', 'speed_m_s']
                        + BODY_STATE_COLUMNS)
        for step in count():
            if step * dt >= duration:
                break
            if vis and not vis.Run():
                break
            physics_time = vehicle.GetSystem().GetChTime()
            t = step * dt
            if driver:
                driver.Synchronize(physics_time)
                controls = driver.GetInputs()
            else:
                controls = veh.DriverInputs()
                if scenario:
                    from driving_scenarios import commands
                    controls.m_throttle, controls.m_braking, controls.m_steering = commands(
                        scenario, t, throttle_scale, steering_scale, time_scale, delay_s, brake_scale)
                else:
                    controls.m_throttle = 0.4 if 1.0 <= t < 7.0 else 0.0
                    controls.m_braking = 0.3 if t >= 7.0 else 0.0
                    controls.m_steering = 0.08 * math.sin(t - 3.0) if 3.0 <= t < 7.0 else 0.0
            if step % 10 == 0:
                pos = vehicle.GetVehicle().GetPos()
                speed = vehicle.GetVehicle().GetSpeed()
                states = get_body_states(vehicle.GetVehicle().GetChassisBody())
                assert all(math.isfinite(v) for v in (pos.x, pos.y, pos.z, speed, *states))
                writer.writerow([t, controls.m_throttle, controls.m_braking, controls.m_steering,
                                 pos.x, pos.y, pos.z, speed] + states)
                if step % 500 == 0:
                    stream.flush()
            terrain.Synchronize(physics_time)
            vehicle.Synchronize(physics_time, controls, terrain)
            if vis:
                vis.Synchronize(t, controls)
                if step % 10 == 0:
                    vis.BeginScene()
                    vis.Render()
                    draw_live_telemetry(vis, states, t, caption=scenario,
                        command_text=(f'AUTO | Throttle {controls.m_throttle:.2f} | Brake {controls.m_braking:.2f} | Steering {controls.m_steering:+.2f}' if scenario else None))
                    vis.EndScene()
                    if snapshot and t >= 2.0:
                        vis.WriteImageToFile(str(Path(snapshot).resolve()))
                        snapshot = None
            terrain.Advance(dt)
            vehicle.Advance(dt)
            if driver:
                driver.Advance(dt)
            if vis:
                vis.Advance(dt)
    pos = vehicle.GetVehicle().GetPos()
    assert show_3d or math.hypot(pos.x, pos.y) > 1.0, 'Le véhicule ne semble pas avoir avancé.'
    assert 0.0 < pos.z < 2.0, 'Hauteur du véhicule inattendue.'
    elapsed_sim = vehicle.GetSystem().GetChTime() - time_origin
    print(f'Simulation réussie : {elapsed_sim:.2f} s simulées en {perf_counter() - start:.2f} s.')
    print(f'Position finale : ({pos.x:.2f}, {pos.y:.2f}, {pos.z:.2f}) m')
    print(f'Données : {output}')
    if vis and not keyboard and not no_hold:
        from time import sleep
        print('Ferme la fenêtre 3D pour terminer.', flush=True)
        while vis.Run():
            vis.BeginScene()
            vis.Render()
            draw_live_telemetry(vis, get_body_states(vehicle.GetVehicle().GetChassisBody()), elapsed_sim)
            vis.EndScene()
            sleep(1 / 30)
    # macOS: Irrlicht/SWIG teardown can crash even after Quit(). Keep native
    # objects alive until process exit; all CSV files are already closed here.
    if vis:
        vis.Quit()
        _RENDER_LIFETIME.extend([vis, driver, vehicle, terrain])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--3d', dest='show_3d', action='store_true')
    parser.add_argument('--keyboard', action='store_true')
    parser.add_argument('--duration', type=float, default=None)
    parser.add_argument('--snapshot', default=None, help='Save one renderer image after two simulated seconds.')
    parser.add_argument('--output', type=Path, default=None, help='CSV destination for this session.')
    from driving_scenarios import SCENARIOS
    parser.add_argument('--scenario', choices=SCENARIOS, default=None)
    parser.add_argument('--warmup', type=float, default=0.0)
    parser.add_argument('--no-hold', action='store_true', help='Close the preview at the end of the run.')
    parser.add_argument('--throttle-scale', type=float, default=1.0)
    parser.add_argument('--steering-scale', type=float, default=1.0)
    parser.add_argument('--time-scale', type=float, default=1.0)
    parser.add_argument('--delay-s', type=float, default=0.0)
    parser.add_argument('--brake-scale', type=float, default=1.0)
    args = parser.parse_args()
    main(args.show_3d, args.keyboard, args.duration, args.snapshot, args.output,
         args.scenario, args.warmup, args.no_hold, args.throttle_scale, args.steering_scale,
         args.time_scale, args.delay_s, args.brake_scale)
    if _RENDER_LIFETIME:
        import os
        import sys
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
