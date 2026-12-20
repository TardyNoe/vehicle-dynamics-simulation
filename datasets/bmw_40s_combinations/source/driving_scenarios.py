"""Timed steering and pedal profiles for the BMW combination dataset."""
from bisect import bisect_right

# Positive pedal values represent throttle and negative values represent brake.
SCENARIOS = {
    'trail_brake_exit': [(0, .35, 0), (.17, -.48, .08), (.37, -.22, .82),
                         (.58, .08, 1), (.78, .54, .57), (1, .41, 0)],
    'hairpin_switchback': [(0, .29, 0), (.13, -.42, .38), (.31, .06, 1),
                           (.48, .28, .63), (.61, -.25, -.36), (.81, .10, -.91), (1, .56, 0)],
    'brake_release_apex': [(0, .43, 0), (.16, -.56, 0), (.31, -.32, .39),
                           (.50, .0, .91), (.70, .29, .72), (1, .56, 0)],
    'brake_avoid_recover': [(0, .33, 0), (.17, -.40, .78), (.36, -.22, -.92),
                            (.54, .19, .49), (.73, .48, .16), (1, .32, 0)],
    'lift_power_bend': [(0, .43, 0), (.21, .22, .71), (.40, .0, 1),
                        (.58, .0, .76), (.76, .4, .54), (1, .52, 0)],
}
PROFILE = ()
TIMES = ()


def set_profile(knots):
    global PROFILE, TIMES
    PROFILE = knots
    TIMES = tuple(t for t, _, _ in knots)


def commands(name, t, throttle_scale=1., steering_scale=1., time_scale=1.,
             delay_s=0., brake_scale=1.):
    t = max(0., t - delay_s) * time_scale
    index = bisect_right(TIMES, t)
    if index == len(PROFILE):
        _, pedal, steer = PROFILE[-1]
    else:
        start, u, s = PROFILE[index - 1]
        end, v, r = PROFILE[index]
        x = (t - start) / (end - start)
        f = x*x*(3 - 2*x)
        pedal, steer = u + (v-u)*f, s + (r-s)*f
    return max(0., pedal)*throttle_scale, max(0., -pedal)*brake_scale, steer*steering_scale
