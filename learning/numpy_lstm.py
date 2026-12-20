"""Command-driven LSTM with exact BPTT and differentiable trajectory integration.

Runtime dependency: NumPy only. Initial measured state is supplied once; no
subsequent measured states are used in forward prediction.
"""
import csv
import json
from pathlib import Path
import numpy as np

STATES=['body_roll_rad','body_pitch_rad','yaw_rate_body_rad_s','v_longitudinal_m_s','v_lateral_m_s']
CONTROLS=['throttle','brake','steering']
DT=.02


def load_episode(path, samples=500):
    with Path(path).open(newline='') as f: rows=list(csv.DictReader(f))
    u=np.array([[float(r[k]) for k in CONTROLS] for r in rows],np.float32)
    s=np.array([[float(r[k]) for k in STATES] for r in rows],np.float32)
    if len(rows)!=samples or not np.isfinite(u).all() or not np.isfinite(s).all():
        raise ValueError(f'Invalid episode: {path}')
    if not np.allclose(np.diff([float(r['time_s']) for r in rows]),DT,atol=1e-7):
        raise ValueError('Expected 50 Hz data.')
    return u,s


def load_inputs(path):
    """Read commands and row-zero state; later state columns may be blank/absent."""
    with Path(path).open(newline='') as f:rows=list(csv.DictReader(f))
    if len(rows)<2:raise ValueError('At least two command samples are required.')
    controls=np.asarray([[float(r[k]) for k in CONTROLS] for r in rows],np.float32)
    initial=np.asarray([float(rows[0][k]) for k in STATES],np.float32)
    if not np.isfinite(controls).all() or not np.isfinite(initial).all():
        raise ValueError('Non-finite command or initial state.')
    if 'time_s' in rows[0] and not np.allclose(np.diff([float(r['time_s']) for r in rows]),DT,atol=1e-7):
        raise ValueError('Expected 50 Hz commands.')
    return controls,initial


def geometry(states):
    a,b=states[:,:-1],states[:,1:]
    mid=(a+b)*.5
    raw_roll,raw_pitch,r,u,v=np.moveaxis(mid,-1,0)
    roll=np.clip(raw_roll,-.7,.7);pitch=np.clip(raw_pitch,-.7,.7)
    cr=np.cos(roll);cp=np.cos(pitch);tr=np.tan(roll);tp=np.tan(pitch)
    dp=b[:,:,1]-a[:,:,1]
    dh=(r*DT+dp*np.sin(roll))/(cr*cp)
    heading=np.concatenate([np.zeros_like(dh[:,:1]),np.cumsum(dh,axis=1)],1)
    yaw=(heading[:,:-1]+heading[:,1:])*.5
    cy,sy=np.cos(yaw),np.sin(yaw)
    # Invert the horizontal projections of body X/Y, assuming world Vz=0.
    # Forward-in-heading velocity is u/cos(pitch); horizontal lateral velocity
    # also contains the cross term from forward motion when the body tilts.
    A=u/cp;B=v/cr-u*tr*tp
    velocity=np.stack([cy*A-sy*B,sy*A+cy*B],-1)
    xy=np.concatenate([np.zeros_like(velocity[:,:1]),np.cumsum(velocity*DT,axis=1)],1)
    return xy,heading,(roll,pitch,r,u,v,cr,cp,tr,tp,dp,cy,sy,A,B,raw_roll,raw_pitch)


def reverse_sum(a):
    return np.cumsum(a[:,::-1],axis=1)[:,::-1]


def window_loss_gradient(error, scale):
    """Mean squared change in cumulative error over 2, 5 and 10 second windows."""
    gradient = np.zeros_like(error)
    loss = 0.
    for width in (100, 250, 500):
        width = min(width, error.shape[1] - 1)
        starts = np.arange(0, error.shape[1] - width, 50)
        starts = np.unique(np.append(starts, error.shape[1] - 1 - width))
        ends = starts + width
        delta = (error[:, ends] - error[:, starts]) / scale
        loss += float(np.mean(delta**2)) / 3
        derivative = 2 * delta / (3 * delta.size * scale)
        gradient[:, ends] += derivative
        gradient[:, starts] -= derivative
    return loss, gradient


def trajectory_loss_gradient(states,target_xy,target_heading,weight=1., *, endpoints=None, heading_multiplier=1.,
                             window_heading_weight=0., window_distance_weight=0., target_distance=None):
    xy,heading,c=geometry(states)
    roll,pitch,r,u,v,cr,cp,tr,tp,dp,cy,sy,A,B,raw_roll,raw_pitch=c
    batch,length,_=states.shape
    error=xy-target_xy;heading_error=heading-target_heading
    if endpoints is None:
        endpoints=np.array([length-1])
    endpoint_error=error[:,endpoints]
    loss=weight*(.2*(np.mean(error**2)+np.mean(endpoint_error**2))+
                 2.5*heading_multiplier*np.mean(heading_error**2))
    dposition=weight*.2*error/(batch*length)
    dposition[:,endpoints]+=weight*.2*endpoint_error/(batch*len(endpoints))
    dvelocity=DT*reverse_sum(dposition[:,1:])
    dx,dy=dvelocity[:,:,0],dvelocity[:,:,1]
    dyaw=dx*(-sy*A-cy*B)+dy*(cy*A-sy*B)
    dA=dx*cy+dy*sy;dB=-dx*sy+dy*cy
    du=dA/cp-dB*tr*tp;dv=dB/cr
    droll=dB*(v*tr/cr-u*(1+tr**2)*tp)
    dpitch=dA*u*tp/cp-dB*u*tr*(1+tp**2)
    dheading=weight*5*heading_multiplier*heading_error/(batch*length)
    if window_heading_weight:
        window_loss, gradient = window_loss_gradient(heading_error, .15)
        loss += window_heading_weight * window_loss
        dheading += window_heading_weight * gradient
    dstep=reverse_sum(dyaw)-.5*dyaw+reverse_sum(dheading[:,1:])
    if window_distance_weight:
        distance = np.concatenate([np.zeros_like(u[:, :1]), np.cumsum(u*DT, axis=1)], 1)
        window_loss, gradient = window_loss_gradient(distance-target_distance, 2.)
        loss += window_distance_weight * window_loss
        du += window_distance_weight * DT * reverse_sum(gradient[:, 1:])
    dr=dstep*DT/(cr*cp)
    droll+=dstep*(DT*r*tr/(cr*cp)+dp*(1+tr**2)/cp)
    dpitch+=dstep*(DT*r*tp/(cr*cp)+dp*tr*tp/cp)
    ddp=dstep*tr/cp
    droll*=abs(raw_roll)<.7;dpitch*=abs(raw_pitch)<.7
    midpoint=np.stack([droll,dpitch,dr,du,dv],-1)*.5
    gradient=np.zeros_like(states)
    gradient[:,:-1]+=midpoint;gradient[:,1:]+=midpoint
    gradient[:,:-1,1]-=ddp;gradient[:,1:,1]+=ddp
    return float(loss),gradient


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-40,40)))


class LSTM:
    def __init__(self,state_mean,state_std,control_mean,control_std,hidden=48,seed=42,mode='delta',dtype=np.float32,feedback=False):
        self.hidden=hidden;self.mode=mode;self.feedback=feedback
        if feedback and mode!='delta':raise ValueError('State feedback uses residual delta output.')
        self.mean=np.asarray(state_mean,dtype=dtype);self.std=np.asarray(state_std,dtype=dtype)
        self.umean=np.asarray(control_mean,dtype=dtype);self.ustd=np.asarray(control_std,dtype=dtype)
        rng=np.random.default_rng(seed)
        inputs=8 if feedback else 3
        self.p={'wx':(rng.normal(size=(inputs,4*hidden))/np.sqrt(inputs)).astype(dtype),
                'wh':(rng.normal(size=(hidden,4*hidden))/np.sqrt(hidden)).astype(dtype),
                'b':np.zeros(4*hidden,dtype=dtype),
                'wi':(rng.normal(size=(5,2*hidden))*.1).astype(dtype),
                'bi':np.zeros(2*hidden,dtype=dtype),
                'wo':(rng.normal(size=(hidden,5))*.005).astype(dtype),
                'bo':np.zeros(5,dtype=dtype)}
        self.p['b'][hidden:2*hidden]=np.linspace(2,6,hidden)

    def memory(self,initial):
        z=(initial-self.mean)/self.std
        init=np.tanh(z@self.p['wi']+self.p['bi'])
        return init[:,:self.hidden].copy(),init[:,self.hidden:].copy()

    def forward(self,controls,initial,training=False):
        if self.feedback:return self._forward_feedback(controls,initial,training)
        p=self.p;batch,steps,_=controls.shape;hidden=self.hidden
        x=(controls-self.umean)/self.ustd
        z0=(initial-self.mean)/self.std
        h0,c0=self.memory(initial)
        hs=np.empty((batch,steps+1,hidden),dtype=x.dtype);hs[:,0]=h0
        cs=np.empty_like(hs);cs[:,0]=c0
        gates=np.empty((batch,steps,4*hidden),dtype=x.dtype) if training else None
        projected=x@p['wx']+p['b']
        for t in range(steps):
            a=projected[:,t]+hs[:,t]@p['wh']
            i,f,g,o=np.split(a,4,axis=1)
            i,f,o=sigmoid(i),sigmoid(f),sigmoid(o);g=np.tanh(g)
            cs[:,t+1]=f*cs[:,t]+i*g
            hs[:,t+1]=o*np.tanh(cs[:,t+1])
            if training: gates[:,t]=np.concatenate([i,f,g,o],axis=1)
        output=hs[:,1:]@p['wo']+p['bo']
        z=z0[:,None]+np.cumsum(output*DT,axis=1) if self.mode=='delta' else output
        physical=z*self.std+self.mean
        prediction=np.concatenate([initial[:,None],physical],axis=1)
        cache=(x,z0,hs,cs,gates) if training else None
        return prediction,cache

    def backward(self,dphysical,cache):
        if self.feedback:return self._backward_feedback(dphysical,cache)
        x,z0,hs,cs,gates=cache;p=self.p
        dz=dphysical[:,1:]*self.std
        dout=reverse_sum(dz)*DT if self.mode=='delta' else dz
        hidden=self.hidden;batch,steps,_=x.shape
        grad={k:np.zeros_like(v) for k,v in p.items()}
        grad['wo']=hs[:,1:].reshape(-1,hidden).T@dout.reshape(-1,5)
        grad['bo']=dout.sum((0,1))
        dh_external=dout@p['wo'].T
        dh=np.zeros((batch,hidden),dtype=x.dtype);dc=np.zeros_like(dh)
        da_all=np.empty_like(gates)
        for t in range(steps-1,-1,-1):
            i,f,g,o=np.split(gates[:,t],4,axis=1)
            dh=dh+dh_external[:,t]
            tanhc=np.tanh(cs[:,t+1])
            do=dh*tanhc
            dc=dc+dh*o*(1-tanhc*tanhc)
            di=dc*g;df=dc*cs[:,t];dg=dc*i
            da=np.concatenate([di*i*(1-i),df*f*(1-f),dg*(1-g*g),do*o*(1-o)],axis=1)
            da_all[:,t]=da
            dh=da@p['wh'].T;dc=dc*f
        flat=da_all.reshape(-1,4*hidden)
        grad['wx']=x.reshape(-1,3).T@flat
        grad['wh']=hs[:,:-1].reshape(-1,hidden).T@flat
        grad['b']=flat.sum(0)
        dinit=np.concatenate([dh*(1-hs[:,0]**2),dc*(1-cs[:,0]**2)],1)
        grad['wi']=z0.T@dinit;grad['bi']=dinit.sum(0)
        return grad

    def step(self,command,state,memory):
        h,c=memory;p=self.p
        x=(command-self.umean)/self.ustd
        if self.feedback:x=np.concatenate([x,(state-self.mean)/self.std],axis=1)
        a=x@p['wx']+h@p['wh']+p['b']
        i,f,g,o=np.split(a,4,axis=1)
        c=sigmoid(f)*c+sigmoid(i)*np.tanh(g);h=sigmoid(o)*np.tanh(c)
        output=h@p['wo']+p['bo']
        state=state+output*self.std*DT if self.mode=='delta' else output*self.std+self.mean
        return state,(h,c)

    def save(self,path,metadata=None):
        config={'hidden':self.hidden,'mode':self.mode,'feedback':self.feedback,'state_mean':self.mean.tolist(),
                'state_std':self.std.tolist(),'control_mean':self.umean.tolist(),
                'control_std':self.ustd.tolist()}
        np.savez_compressed(path,**self.p,config=json.dumps(config),metadata=json.dumps(metadata or {}))

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as data:
            model=cls(**json.loads(str(data['config'])))
            model.p={k:data[k].copy() for k in model.p}
            return model,json.loads(str(data['metadata']))

    def _forward_feedback(self,controls,initial,training):
        p=self.p;batch,steps,_=controls.shape;hidden=self.hidden
        u=(controls-self.umean)/self.ustd;z0=(initial-self.mean)/self.std
        x=np.empty((batch,steps,8),dtype=u.dtype)
        hs=np.empty((batch,steps+1,hidden),dtype=u.dtype);cs=np.empty_like(hs)
        hs[:,0],cs[:,0]=self.memory(initial)
        gates=np.empty((batch,steps,4*hidden),dtype=u.dtype) if training else None
        z=np.empty((batch,steps+1,5),dtype=u.dtype);z[:,0]=z0
        for t in range(steps):
            x[:,t]=np.concatenate([u[:,t],z[:,t]],axis=1)
            a=x[:,t]@p['wx']+hs[:,t]@p['wh']+p['b']
            i,f,g,o=np.split(a,4,axis=1)
            i,f,o=sigmoid(i),sigmoid(f),sigmoid(o);g=np.tanh(g)
            cs[:,t+1]=f*cs[:,t]+i*g;hs[:,t+1]=o*np.tanh(cs[:,t+1])
            z[:,t+1]=z[:,t]+DT*(hs[:,t+1]@p['wo']+p['bo'])
            if training:gates[:,t]=np.concatenate([i,f,g,o],1)
        prediction=z*self.std+self.mean;prediction[:,0]=initial
        return prediction,(x,z0,hs,cs,gates) if training else None

    def _backward_feedback(self,dphysical,cache):
        x,z0,hs,cs,gates=cache;p=self.p;batch,steps,_=x.shape;hidden=self.hidden
        dh=np.zeros((batch,hidden),dtype=x.dtype);dc=np.zeros_like(dh)
        dz=np.zeros((batch,5),dtype=x.dtype)
        da_all=np.empty_like(gates);dout=np.empty((batch,steps,5),dtype=x.dtype)
        for t in range(steps-1,-1,-1):
            gz=dphysical[:,t+1]*self.std+dz
            dy=gz*DT;dout[:,t]=dy
            dh=dh+dy@p['wo'].T
            i,f,g,o=np.split(gates[:,t],4,axis=1);tanhc=np.tanh(cs[:,t+1])
            do=dh*tanhc;dc=dc+dh*o*(1-tanhc*tanhc)
            di=dc*g;df=dc*cs[:,t];dg=dc*i
            da=np.concatenate([di*i*(1-i),df*f*(1-f),dg*(1-g*g),do*o*(1-o)],1)
            da_all[:,t]=da
            dh=da@p['wh'].T;dc=dc*f
            dz=gz+(da@p['wx'].T)[:,3:]
        flat=da_all.reshape(-1,4*hidden)
        dinit=np.concatenate([dh*(1-hs[:,0]**2),dc*(1-cs[:,0]**2)],1)
        return {'wo':hs[:,1:].reshape(-1,hidden).T@dout.reshape(-1,5),
                'bo':dout.sum((0,1)),'wx':x.reshape(-1,8).T@flat,
                'wh':hs[:,:-1].reshape(-1,hidden).T@flat,'b':flat.sum(0),
                'wi':z0.T@dinit,'bi':dinit.sum(0)}


def export_csv(path,controls,states):
    with Path(path).open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['time_s',*CONTROLS,*STATES])
        for i,(u,s) in enumerate(zip(controls,states)):
            writer.writerow([i*DT,*map(float,u),*map(float,s)])
