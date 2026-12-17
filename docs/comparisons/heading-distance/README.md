# BMW E90 comparison with heading and distance loss

Three held-out 40-second PyChrono drives from the maneuver combinations dataset. Cases illustrate lower, typical, and higher final drift. Each GIF plays at 2× speed and shows both cars in a shared 3D view, with live steering, throttle, brake, and position error. The LSTM starts with one measured state and then uses the recorded driver commands.

| Lift and power through a bend | Brake, avoid and recover | Release the brake near the apex |
| --- | --- | --- |
| [![Lift and power through a bend, PyChrono versus LSTM](lower-drift-lift-power-bend.webp)](lower-drift-lift-power-bend.gif) | [![Brake, avoid and recover, PyChrono versus LSTM](typical-drift-brake-avoid-recover.webp)](typical-drift-brake-avoid-recover.gif) | [![Brake release near the apex, PyChrono versus LSTM](higher-drift-brake-release-apex.webp)](higher-drift-brake-release-apex.gif) |
| 36.2 m final drift | 60.2 m final drift | 104.5 m final drift |

The still previews keep this page lightweight. Select one to play the GIF.
