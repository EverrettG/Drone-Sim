# drone-collision-sim

A 3-D multi-quadrotor simulator for studying mid-air collisions and how well
decentralised avoidance prevents them. Every vehicle is a full 6-DOF rigid body
with its own flight controller; when two of them touch, the impact is resolved
with impulse-based contact physics and the damaged airframes tumble to the ground.

![Twelve drones swapping places under three avoidance policies](docs/demo_antipodal.gif)

*Twelve drones each fly to the opposite side of a circle, so every straight-line
path crosses the centre at the same moment. Same starts and goals in all three panels.*

## What it does

- **Rigid-body flight dynamics** for N quadrotors at once (vectorised NumPy, RK4 at 200 Hz):
  quaternion attitude, rotor thrust lag, actuator saturation, aerodynamic drag.
- **Cascaded flight controller**: velocity loop, geometric attitude control on SO(3), X-frame mixer.
- **Collision physics**: sphere contact detection, normal impulse with restitution, Coulomb
  friction applied at the contact point (so impacts induce spin), and a damage model that
  cuts power above a closing-speed threshold.
- **Three avoidance policies** behind one interface, using only noisy, range-limited
  sensing of neighbours: none, artificial potential field, reciprocal velocity obstacles (RVO).
- **Monte Carlo harness** that flies identical traffic under each policy and reports
  losses, completion, transit time and separation with bootstrap confidence intervals.
- **22 tests** that check the physics against closed-form results and conservation laws.

## Results

### Avoidance policy vs traffic density

600 runs: random point-to-point traffic in a fixed 20 x 20 x 6 m volume, 40 trials per
point, the same starts and goals for every policy.

![Fleet-size study](docs/fleet_study.png)

| 32 drones            | Drones lost | Reached goal | Mean transit |
|----------------------|------------:|-------------:|-------------:|
| No avoidance         |      25.0 % |       75.0 % |       4.07 s |
| Potential field      |       9.5 % |       89.5 % |       5.25 s |
| RVO                  |       2.0 % |       98.0 % |       4.38 s |

At the highest density RVO loses about one twelfth as many drones as flying straight,
for an 8 % longer trip. The potential field cuts losses by a bit more than half but
costs 29 % more time, and some vehicles stall in local minima without ever arriving.

### RVO safety margin trade study

RVO assumes a vehicle can change velocity instantly. A real quadrotor has to tilt
first, so the planned and flown trajectories differ. The margin added to the combined
radius is what absorbs that tracking lag. 180 runs of a 16-drone antipodal swap:

![Margin study](docs/margin_study.png)

| Margin | Drones lost | Mean transit |
|-------:|------------:|-------------:|
|  0.0 m |      71.5 % |       6.20 s |
|  0.6 m |       9.0 % |       6.97 s |
|  0.9 m |       1.7 % |       7.40 s |
|  1.2 m |       0.0 % |       7.76 s |

With no margin the algorithm is geometrically correct and still loses most of the
fleet. Going from 0 to 1.2 m removes every loss in this scenario and costs 25 % in
transit time. The default is 0.9 m.

### One scenario in detail

![Minimum separation over time](docs/separation_antipodal.png)

## Model

State per vehicle: position $p$, velocity $v$ (world frame, z up), attitude quaternion
$q$ (body to world), body rate $\omega$, and four rotor thrusts $f$.

$$
\begin{aligned}
m\dot v &= -mg\,e_3 + R(q)\,e_3 \textstyle\sum_i f_i - c_d\,v \\
J\dot\omega &= \tau(f) - \omega \times J\omega - c_\omega\,\omega \\
\dot q &= \tfrac12\, q \otimes (0,\omega) \\
\dot f &= (f_{cmd} - f)/\tau_m
\end{aligned}
$$

| Parameter | Value | | Parameter | Value |
|---|---|---|---|---|
| Mass | 1.2 kg | | Max thrust per rotor | 8 N (T/W 2.7) |
| Arm length | 0.18 m | | Rotor time constant | 30 ms |
| Inertia (x, y, z) | 0.011, 0.011, 0.021 kg m² | | Collision radius | 0.25 m |
| Cruise speed limit | 5 m/s | | Sensing range / noise | 15 m / 5 cm, 5 cm/s (1σ) |

**Control.** The velocity error sets a desired acceleration (saturated to a tilt limit),
which fixes the thrust direction. Attitude is tracked with the geometric controller of
Lee, Leok and McClamroch using the error $e_R = \tfrac12 (R_d^\top R - R^\top R_d)^\vee$,
which stays well defined through large upsets (a test recovers from a 120° roll).

**Contact.** For contact normal $n$ and relative velocity $v_{rel}$ at the contact point:

$$
j_n = \frac{-(1+e)\,(v_{rel}\cdot n)}{1/m_i + 1/m_j}, \qquad
j_t = \mathrm{clamp}\!\left(\frac{-(v_{rel}\cdot t)}{k_t},\ \pm\mu j_n\right)
$$

where $k_t$ includes the rotational inertia of both bodies. Defaults: $e = 0.3$,
$\mu = 0.5$; a closing speed above 0.5 m/s disables both vehicles.

**Avoidance.** Each policy turns a preferred velocity (straight at the goal) into a
commanded one.

- *Potential field*: adds a repulsive velocity $k\,(1/d - 1/d_0)/d^2$ from every neighbour
  closer than $d_0$.
- *RVO*: samples 195 candidate velocities and picks the one minimising
  $w / t_c(v') + \lVert v' - v_{pref}\rVert$, where $t_c$ is the earliest predicted
  collision. Against a powered neighbour the prediction uses $2v' - v_i - v_j$, so each
  vehicle takes half of the avoidance effort; a falling vehicle is treated as a
  non-cooperative obstacle.

## Verification

`python -m pytest -q` runs 22 checks, including:

- free fall matches $z_0 - \tfrac12 g t^2$ to 1e-9 m
- torque-free tumbling conserves angular momentum and rotational energy
- collisions conserve linear momentum (1e-12) and angular momentum
- an elastic, frictionless impact conserves kinetic energy; any other impact dissipates it
- rebound speed equals restitution times closing speed
- hover holds position, velocity steps are tracked, runs are reproducible from a seed

## Run it

```bash
pip install -r requirements.txt

python scripts/run_demo.py --scenario antipodal --n 12   # table + GIF + separation plot
python scripts/run_demo.py --scenario crossing --n 10 --no-gif
python scripts/monte_carlo.py fleet  --trials 40           # about 5 min on 2 cores
python scripts/monte_carlo.py margin --trials 30           # about 2.5 min
python -m pytest -q
```

A 16-drone run with RVO executes about 5x faster than real time on a single CPU core.

```python
import numpy as np
from dronesim import SimConfig, run, scenarios

starts, goals = scenarios.random_transit(16, np.random.default_rng(0))
result = run(starts, goals, SimConfig(policy="rvo", seed=0))
print(result.metrics)
```

## Layout

```
dronesim/
  quad.py        rigid-body dynamics, RK4 integrator
  control.py     velocity loop, SO(3) attitude controller, mixer
  collision.py   contact detection and impulse response
  avoidance.py   sensing model and the three policies
  scenarios.py   antipodal swap, crossing streams, random transit
  sim.py         simulation loop, events, metrics
  viz.py         figures and animation
scripts/         demo and Monte Carlo entry points
tests/           physics and behaviour checks
results/         raw per-run CSVs behind the figures
```

## Limitations

- Airframes collide as spheres; rotor and arm geometry is not modelled, and neither is
  structural damage beyond the on/off power cut.
- No rotor downwash, ground effect or wind.
- Vehicles have perfect knowledge of their own state; only neighbour sensing is noisy.
- The RVO implementation samples velocities rather than solving the ORCA linear program,
  so it carries no formal collision-free guarantee.
- Pair checks are O(N²), which is fine for tens of vehicles but not thousands.

## Ideas for extension

- Wind gusts and a downwash model, then re-run the margin study.
- Replace the fixed margin with one that scales with closing speed.
- A control-barrier-function safety filter as a fourth policy.
- Communication dropout and latency in the sensing model.
- Spatial hashing for large fleets.

## References

- T. Lee, M. Leok, N. H. McClamroch, "Geometric tracking control of a quadrotor UAV on SE(3)," CDC 2010.
- J. van den Berg, M. Lin, D. Manocha, "Reciprocal velocity obstacles for real-time multi-agent navigation," ICRA 2008.
- O. Khatib, "Real-time obstacle avoidance for manipulators and mobile robots," IJRR 1986.
