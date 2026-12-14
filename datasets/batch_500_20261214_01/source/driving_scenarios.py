"""Additional 10 s maneuvers. Negative steering_scale mirrors the maneuver."""
SCENARIOS = {
    'tight_arc':'Sustained tight corner at reduced throttle',
    'tightening':'Progressively decreasing turn radius',
    'opening':'Tight entry followed by acceleration on exit',
    'chicane':'Quick asymmetric steering reversals',
    'double_apex':'Two linked bends in the same direction',
    'lift_off':'Abrupt throttle lift in a bend and recovery',
    'trail_braking':'Release brake as steering builds, accelerate out',
    'brake_avoid':'Brake and swerve, countersteer and recover',
    'stop_restart':'Stop, then turn away from rest',
    'power_s_bend':'Unequal throttle bursts through an S bend',
}

def smooth(x):
    x=min(1.,max(0.,x))
    return x*x*(3-2*x)

def commands(name,t,throttle_scale=1.,steering_scale=1.,time_scale=1.,delay_s=0.,brake_scale=1.):
    t=max(0.,t-delay_s)*time_scale
    def p(a,b,r=.4):
        return smooth((t-a)/r)*smooth((b-t)/r)
    b=0.
    if name=='tight_arc':
        u=.44*p(0,3.3)+.14*p(2.9,10.5)
        s=.32*p(2.5,8.9,.85)
    elif name=='tightening':
        u=.51*p(0,4)+.13*p(3.6,10.5)
        s=.09*p(2,8.9,.7)+.21*p(4,8.9,1.65)
    elif name=='opening':
        u=.36*p(0,4)+.59*p(4.5,9.5,1.3)
        s=.27*p(2,6,.9)+.07*p(5.1,8.4,.9)
    elif name=='chicane':
        u=.53*p(0,4)+.19*p(3.6,10.5)
        s=.19*p(3,4.6)-.23*p(4.2,6.1)+.14*p(5.7,7.2)
    elif name=='double_apex':
        u=.45*p(0,3.6)+.28*p(4.3,6)+.36*p(7.5,10.5)
        s=.18*p(2.3,5)+.22*p(5.5,8.4)
    elif name=='lift_off':
        u=.58*p(0,5,.25)+.38*p(7.1,10.5)
        s=.16*p(3.1,8.5,.75)
    elif name=='trail_braking':
        u=.61*p(0,4)+.45*p(6,10.5)
        b=.38*p(4,5.9,.85)
        s=.24*p(4.5,8.2,1.3)
    elif name=='brake_avoid':
        u=.65*p(0,4.6)+.27*p(7,10.5)
        b=.49*p(4.6,6,.25)
        s=.21*p(4.8,5.9,.3)-.19*p(5.6,7.2,.3)
    elif name=='stop_restart':
        u=.38*p(0,2.6)+.49*p(5.6,10.5)
        b=.61*p(2.7,5.5)
        s=.33*p(5.1,8.8,.85)
    elif name=='power_s_bend':
        u=.55*p(0,3)+.39*p(3.4,4.9)+.6*p(5.8,7.5)+.25*p(8,10.5)
        s=.16*p(2,5.5,.8)-.14*p(4.7,8.9,.8)
    else:
        raise ValueError(name)
    return u*throttle_scale,b*brake_scale,s*steering_scale
