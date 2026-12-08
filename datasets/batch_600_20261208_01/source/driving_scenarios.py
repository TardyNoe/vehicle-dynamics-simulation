"""Smooth open-loop driver commands for ten-second pilot recordings."""
import math

SCENARIOS = {
    'accelerate_coast': 'Straight acceleration followed by coasting',
    'accelerate_brake': 'Straight acceleration followed by braking to a stop',
    'left_turn': 'Progressively enter and exit a left turn',
    'right_turn': 'Progressively enter and exit a right turn',
    'slalom': 'Smooth alternating steering at moderate speed',
    'lane_change': 'One left-right steering manoeuvre',
    'lane_change_right': 'One right-left steering manoeuvre',
    'throttle_steps': 'Changing accelerator levels with smooth transitions',
    'throttle_pulses': 'Repeated acceleration and coasting intervals',
    'brake_pulses': 'Repeated braking and re-acceleration',
    'steering_sweep': 'Steering oscillations with increasing frequency',
    'turn_brake': 'Enter a turn, then progressively brake',
}


def smooth(value):
    value = min(1.0, max(0.0, value))
    return value * value * (3 - 2 * value)


def pulse(t, start, end, ramp=.4):
    return smooth((t-start)/ramp) * (1-smooth((t-(end-ramp))/ramp))


def commands(name, t, throttle_scale=1.0, steering_scale=1.0,
             time_scale=1.0, delay_s=0.0, brake_scale=1.0):
    if name not in SCENARIOS:
        raise ValueError(f'Unknown scenario: {name}')
    t = max(0.0, (t-delay_s)*time_scale)
    throttle = .42 * smooth(t / 1.0)
    brake = steering = 0.0
    if name == 'accelerate_coast':
        throttle *= 1 - smooth((t - 5) / .7)
    elif name == 'accelerate_brake':
        throttle *= 1 - smooth((t - 4.5) / .5)
        brake = .55 * smooth((t - 5.2) / .7)
    elif name == 'throttle_steps':
        throttle = (.24*smooth(t) + .28*smooth((t-3)/.6)
                    - .35*smooth((t-6)/.6) + .25*smooth((t-8)/.6))
    elif name == 'throttle_pulses':
        throttle = .5 * sum(pulse(t,a,b,.6) for a,b in [(0,2.7),(3.3,6),(6.7,9.7)])
    elif name == 'brake_pulses':
        brake = .4*pulse(t,4.5,5.5,.2) + .55*pulse(t,7.5,8.5,.2)
        throttle *= 1 - max(pulse(t,4,6,.4), pulse(t,7,9,.4))
    else:
        throttle *= 1 - .5 * smooth((t - 3) / 1.0)
        if name in ('left_turn', 'right_turn'):
            steering = .12 * smooth((t - 3) / 1.0) * (1 - smooth((t - 8) / 1.0))
            if name == 'right_turn':
                steering *= -1
        elif name in ('slalom', 'steering_sweep'):
            elapsed = max(0.0,t-3)
            phase = .45*elapsed if name == 'slalom' else .15*elapsed+.05*elapsed**2
            steering = .085 * math.sin(math.tau * phase)
            steering *= smooth((t - 3) / .7) * (1 - smooth((t - 8.5) / 1.0))
        elif name in ('lane_change', 'lane_change_right') and 4 <= t <= 8:
            steering = .10 * math.sin(math.tau * (t - 4) / 4)
            if name == 'lane_change_right':
                steering *= -1
        elif name == 'turn_brake':
            steering = .10*smooth((t-3)/1.0)*(1-smooth((t-8.5)/1.0))
            throttle *= 1-smooth((t-5)/.5)
            brake = .45*smooth((t-5.8)/.8)
    throttle = min(1.0, max(0.0, throttle * throttle_scale))
    steering = min(1.0, max(-1.0, steering * steering_scale))
    return throttle, min(1.0,max(0.0,brake*brake_scale)), steering
