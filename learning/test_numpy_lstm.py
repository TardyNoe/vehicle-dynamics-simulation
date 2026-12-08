"""Numerical gradient, causal streaming and kinematics checks."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
from numpy_lstm import LSTM,geometry,trajectory_loss_gradient


class LSTMChecks(unittest.TestCase):
    def test_integration_straight_and_circle(self):
        for rate in [0,.2]:
            states=np.zeros((1,501,5),np.float64)
            states[:,:,2]=rate;states[:,:,3]=10
            xy,heading,_=geometry(states)
            expected=[100,0] if rate==0 else [50*np.sin(2),50*(1-np.cos(2))]
            self.assertLess(np.linalg.norm(xy[0,-1]-expected),.001)
            self.assertAlmostEqual(heading[0,-1],rate*10)

    def test_trajectory_gradient(self):
        rng=np.random.default_rng(42)
        target=rng.normal(size=(2,7,5))*.03;target[:,:,3]+=3
        prediction=target+rng.normal(size=target.shape)*.02
        xy,yaw,_=geometry(target)
        _,gradient=trajectory_loss_gradient(prediction,xy,yaw,.7)
        for _ in range(25):
            index=tuple(rng.integers(0,n) for n in prediction.shape)
            old=prediction[index];epsilon=1e-6
            prediction[index]=old+epsilon;a=trajectory_loss_gradient(prediction,xy,yaw,.7)[0]
            prediction[index]=old-epsilon;b=trajectory_loss_gradient(prediction,xy,yaw,.7)[0]
            prediction[index]=old
            self.assertAlmostEqual((a-b)/(2*epsilon),gradient[index],places=7)

    def test_tilted_body_horizontal_velocity(self):
        roll,pitch=.2,-.1
        states=np.zeros((1,501,5),np.float64)
        states[:,:,0]=roll;states[:,:,1]=pitch
        # Project a prescribed world (8,3,0) velocity onto body forward/left axes.
        states[:,:,3]=np.cos(pitch)*8
        states[:,:,4]=np.sin(pitch)*np.sin(roll)*8+np.cos(roll)*3
        xy,_,_=geometry(states)
        np.testing.assert_allclose(xy[0,-1],[80,30],atol=1e-9)

    def test_lstm_gradients(self):
        rng=np.random.default_rng(31)
        for feedback in [False,True]:
            model=LSTM(np.zeros(5),np.ones(5),np.zeros(3),np.ones(3),hidden=3,dtype=np.float64,feedback=feedback)
            controls=rng.normal(size=(2,6,3));initial=rng.normal(size=(2,5))*.1
            target=rng.normal(size=(2,7,5))*.2
            prediction,cache=model.forward(controls,initial,True)
            gradients=model.backward(2*(prediction-target)/prediction.size,cache)
            for key,parameter in model.p.items():
                for _ in range(3):
                    index=tuple(rng.integers(0,n) for n in parameter.shape)
                    old=parameter[index];epsilon=1e-6
                    parameter[index]=old+epsilon;a=np.mean((model.forward(controls,initial)[0]-target)**2)
                    parameter[index]=old-epsilon;b=np.mean((model.forward(controls,initial)[0]-target)**2)
                    parameter[index]=old
                    self.assertAlmostEqual((a-b)/(2*epsilon),gradients[key][index],places=7)

    def test_streaming_and_future_causality(self):
        rng=np.random.default_rng(15)
        for feedback in [False,True]:
            model=LSTM(np.zeros(5),np.ones(5),np.zeros(3),np.ones(3),hidden=8,feedback=feedback)
            controls=rng.normal(size=(2,50,3)).astype(np.float32)
            initial=rng.normal(size=(2,5)).astype(np.float32)
            prediction,_=model.forward(controls,initial)
            state=initial.copy();memory=model.memory(state);streaming=[state.copy()]
            for t in range(50):
                state,memory=model.step(controls[:,t],state,memory);streaming.append(state.copy())
            np.testing.assert_allclose(np.stack(streaming,1),prediction,atol=2e-6)
            controls[:,25:]*=-1
            changed,_=model.forward(controls,initial)
            np.testing.assert_allclose(changed[:,:26],prediction[:,:26],atol=1e-6)

    def test_checkpoint_roundtrip(self):
        model=LSTM(np.zeros(5),np.ones(5),np.zeros(3),np.ones(3),hidden=8,feedback=True)
        controls=np.ones((1,10,3),np.float32);initial=np.zeros((1,5),np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.npz';model.save(path,{'purpose':'test'})
            restored,metadata=LSTM.load(path)
            np.testing.assert_array_equal(model.forward(controls,initial)[0],restored.forward(controls,initial)[0])
            self.assertEqual(metadata['purpose'],'test')


if __name__=='__main__':unittest.main()
