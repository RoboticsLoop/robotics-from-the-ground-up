# 0.6 The Map of Physics for Robotics

*What physics moves a robot, drives it and lets it sense, and what is each field for?*

The video is a map: twelve fields and 76 topics, each with its name, a formula and a moving picture. It gives you the names and
the basic intuition, no more. Use it to find out what you know well, what to refresh, and what to learn, and make sure that you
have it fresh before the course needs it. This folder has the code behind the pictures, a problem per field to check yourself,
and the books, lectures and tutorials for the rest. Don't get discouraged if a part of it isn't familiar: that's normal, it
happens to all of us. Interesting journeys aren't easy, but they're worth it.

Your first time here? [Set up the code](../../../README.md#set-up) once, for all the episodes. The commands
on this page run in this episode's folder, `software/s00-orientation/e06-the-map-of-physics-for-robotics`.

## The code from the video

[`video_code.py`](video_code.py): one joint of an arm, followed through the fields of physics.

```python
import numpy as np

m, L, g = 4.0, 0.6, 9.81            # a 4 kg box on a 0.6 m link
N, k, R = 100, 0.05, 0.5            # gear ratio; motor: N m/A, ohm
R_th, T_air = 8.5, 25.0             # copper to air: K/W, and deg C
EI = 2978                           # stiffness of the link, N m^2

tau = m * g * L                     # mechanics: the load's torque
tau_m = tau / N                     # gears: what the motor holds
I = tau_m / k                       # magnetism: the current
P = I**2 * R                        # electricity: heat in the copper
T = T_air + P * R_th                # heat: how warm it gets
sag = m * g * L**3 / (3 * EI)       # materials: the link bends
f = np.sqrt(g / sag) / (2 * np.pi)  # vibrations: and it rings
```

`python video_code.py` runs it and prints:

```
torque of the load     23.5 N m
torque of the motor   0.235 N m
current                4.71 A
heat in the copper     11.1 W     (and no work at all: the box doesn't move)
winding                 119 deg C
sag of the link        0.95 mm
it rings at            16.2 Hz
```

Change it in the file and run it again:

| Change | What happens |
|---|---|
| `m, L, g = 8.0, 0.6, 9.81` | twice the load: twice the current, and four times the heat, far too much for a motor |
| `m, L, g = 4.0, 1.2, 9.81` | a link twice as long: twice the torque, but eight times the sag |
| `N, k, R = 200, 0.05, 0.5` | twice the gear ratio: a quarter of the heat (but half the speed, and a rotor that feels four times as heavy) |

## Experiments

One joint of an arm is enough to walk through seven of the fields: that's the code above. The experiments are the pictures of
the video that you can play with: every number of the map, a box that turns over in the air, a wind tunnel, a motor that gets
too hot, and a picture made of single photons.

| File | What it shows |
|---|---|
| `map_numbers.py` | The numbers of the map, field by field, each from its formula. Change the robot's size, speed or load and see which ones move with the square, the cube, or the fourth power. |
| `middle_axis.py` | Euler's equations: a box thrown with a spin turns steadily about its longest and its shortest axis, and flips again and again about the middle one, with the same energy and the same angular momentum all the time. |
| `vortex_street.py` | A wind tunnel in the computer. One number, the Reynolds number, decides whether the flow behind a cylinder is calm or sheds one vortex after another. |
| `motor_heating.py` | How long a joint can give more than its rated torque: the copper heats with the square of the torque, fills up in seconds, and then waits for the housing. |
| `photon_counting.py` | A picture is a count of photons, and they arrive at random: four times the light for a picture that is twice as clean. |

## Run them

| Command | What you get |
|---|---|
| `python map_numbers.py` | the episode's numbers |
| `python map_numbers.py --plot` | the same, with its figure |
| `python map_numbers.py --sliders` | move the settings and watch the result change |
| `python map_numbers.py --tries` | the things to try below |
| `python map_numbers.py --help` | every setting, with its unit and default |
| `python middle_axis.py` | the episode's numbers |
| `python middle_axis.py --plot` | the same, with its figure |
| `python middle_axis.py --sliders` | move the settings and watch the result change |
| `python middle_axis.py --tries` | the things to try below |
| `python middle_axis.py --help` | every setting, with its unit and default |
| `python motor_heating.py` | the episode's numbers |
| `python motor_heating.py --plot` | the same, with its figure |
| `python motor_heating.py --sliders` | move the settings and watch the result change |
| `python motor_heating.py --tries` | the things to try below |
| `python motor_heating.py --help` | every setting, with its unit and default |
| `python photon_counting.py` | the episode's numbers |
| `python photon_counting.py --plot` | the same, with its figure |
| `python photon_counting.py --sliders` | move the settings and watch the result change |
| `python photon_counting.py --tries` | the things to try below |
| `python photon_counting.py --help` | every setting, with its unit and default |
| `python vortex_street.py` | the episode's numbers |
| `python vortex_street.py --plot` | the same, with its figure |
| `python vortex_street.py --sliders` | move the settings and watch the result change |
| `python vortex_street.py --tries` | the things to try below |
| `python vortex_street.py --help` | every setting, with its unit and default |

## Things to try

**map_numbers.py**: The numbers of the map

| Try | What to look for |
|---|---|
| `python map_numbers.py --field newton --speed 2` | twice as fast: four times the distance to brake |
| `python map_numbers.py --field materials --size 2` | twice as large, with the same load: the sag halves |
| `python map_numbers.py --field electricity --load 8` | twice the load: four times the heat |
| `python map_numbers.py --field vibrations --load 1` | a quarter of the load: the link rings twice as fast |

**middle_axis.py**: The middle axis: a box that turns itself over

| Try | What to look for |
|---|---|
| `python middle_axis.py --axis smallest` | about the long axis: steady |
| `python middle_axis.py --axis largest` | about the short axis, as a frisbee: steady |
| `python middle_axis.py --tilt 0.01` | a hundred times more careful: it flips all the same, only later |
| `python middle_axis.py --b 0.24` | two equal sides: there is no middle axis any more, and the box doesn't flip, it only drifts slowly |

**motor_heating.py**: More than the rated torque, but not for long

| Try | What to look for |
|---|---|
| `python motor_heating.py --before 0.9` | a joint that has worked near its rating: only a few seconds are left |
| `python motor_heating.py --torque 1 --t_end 7200 --dt 0.5` | the rated torque: two hours, and the winding is still within its limit |
| `python motor_heating.py --R_ha 2.5 --torque 1 --t_end 7200 --dt 0.5` | bolted to a metal arm, the motor gets rid of twice the heat: its rated torque itself is half as large again |
| `python motor_heating.py --torque 5` | five times: only 9 seconds, and the housing has hardly noticed |

**photon_counting.py**: Counting photons: why dark pictures are grainy

| Try | What to look for |
|---|---|
| `python photon_counting.py --photons 1` | one photon for a white pixel: you still see the ball |
| `python photon_counting.py --photons 10000` | a clean picture: off by one part in a hundred |
| `python photon_counting.py --photons 1 --bin 4` | sixteen pixels in one: fewer pixels, four times cleaner |

**vortex_street.py**: The Reynolds number: calm water or a street of vortices

| Try | What to look for |
|---|---|
| `python vortex_street.py --Re 10` | ten times slower, or smaller, or in a thicker fluid: the street is gone |
| `python vortex_street.py --Re 40` | just below the change: two still vortices sit behind the cylinder |
| `python vortex_street.py --Re 200` | twice as fast: more vortices, closer to the cylinder |

## Check yourself

One short problem per field. If you can do it with pen and paper, you're ready for what the course does with that field. If not,
the next section says where to study it.

1. **Newtonian mechanics.** A rover of 20 kg drives at 1.5 m/s and brakes with a constant force of 30 N. How far does it go, how
   long does it take, and what is the largest power of its brakes?
2. **Rigid bodies.** A uniform link of 2 kg and 0.5 m is held level at one end. Which torque holds it? You let it go: how fast
   does its free end start to fall, compared with a stone?
3. **Analytical mechanics.** A pendulum of mass m and length l hangs from a cart of mass M that rolls freely. Write the
   Lagrangian with the cart's position x and the angle θ. Which momentum is conserved, and how can you see it at a glance?
4. **Contact and friction.** A box is 0.4 m wide and stands on a floor with the friction coefficient 0.5. You push it sideways,
   slowly harder and harder. At which height do you have to push for it to slide, and when does it tip over instead?
5. **Vibrations and waves.** The tip of an arm sags by 1 mm under its load. At about which frequency does it ring? And how far
   away is a wall whose ultrasonic echo comes back after 10 ms?
6. **Materials and structures.** A tube has an outer diameter of 30 mm and an inner one of 26 mm. A solid rod of the same
   material has the same mass per meter. How much stiffer is the tube in bending?
7. **Fluids.** A drone of 1.5 kg hovers on four propellers with a diameter of 0.25 m. How much power does the air take, at least?
   And with propellers twice as large?
8. **Heat and thermodynamics.** A motor turns 8 W into heat, and its thermal resistance to the air (25 °C) is 10 K/W. How warm
   does it get? Its limit is 125 °C: how much more torque can it give without a time limit?
9. **Electricity and circuits.** A battery of 24 V has an inner resistance of 50 mΩ. A motor draws 40 A from it as it starts.
   Which voltage is left for the computer, and how much heat is made inside the battery?
10. **Magnetism and motors.** A motor has k = 0.05 N m/A and R = 0.5 Ω, and gets 24 V. What are its speed without a load, its
    torque when it's held still, and the largest mechanical power that it can give?
11. **Light and optics.** A lens with a focal length of 4 mm looks at a person who is 1.7 m tall and 2 m away. How tall is the
    picture on the sensor? And how long does the light of a laser scanner take to a wall at 10 m and back?
12. **Quantum physics and relativity.** Silicon has a band gap of 1.12 eV. Up to which wavelength can it see? A pixel counts
    10,000 photons: how large is the noise, and the signal-to-noise ratio? And with 100 photons?

<details>
<summary>Answers</summary>

1. The work of the brakes is the kinetic energy: `d = m v^2 / (2 F) = 0.75 m`. The time is `m v / F = 1.0 s`, and the power is
   largest at the start: `F v = 45 W`.
2. `m g L / 2 = 4.9 N m`. With `I = m L^2 / 3`, the free end starts with `3 g / 2 = 14.7 m/s^2`: faster than a falling stone.
3. `L = (M + m) x'^2 / 2 + m l x' θ' cos θ + m l^2 θ'^2 / 2 + m g l cos θ`, with θ from straight down. There is no x in it (only
   its speed), so `(M + m) x' + m l θ' cos θ` is conserved: the momentum along the rail.
4. It slides at `F = μ m g`, and it tips at `F = m g w / (2 h)`. Below `h = w / (2 μ) = 0.4 m` it slides first, above it tips.
5. `f = sqrt(g / sag) / (2 π) = 15.8 Hz`. The wall is at `343 m/s x 10 ms / 2 = 1.7 m`.
6. The rod's diameter is `sqrt(30^2 - 26^2) = 15.0 mm`, and `(30^4 - 26^4) / 15.0^4 = 7`: seven times.
7. `P = sqrt(T^3 / (2 ρ A))`, with `T = 14.7 N` and `A = 0.196 m^2`: 81 W. Twice the diameter needs half of it, 41 W.
8. `25 + 8 x 10 = 105 °C`. It can take 10 W, and the heat goes with the square of the torque: `sqrt(10 / 8) = 1.12`, so 12 % more.
9. `24 - 0.05 x 40 = 22 V`, and `I^2 R = 80 W` inside the battery.
10. `V / k = 480 rad/s` (4,584 rpm), `k V / R = 2.4 N m`, and the power is largest at half that speed: `V^2 / (4 R) = 288 W`.
11. `1.7 m x 4 mm / 2 m = 3.4 mm`. The light takes `2 d / c = 67 ns`.
12. `λ = h c / E = 1.1 μm`. The noise is `sqrt(N) = 100` photons and the ratio is 100. With 100 photons both are 10.

</details>

## Where to study it

Books, lectures and tutorials for every field. Most of them are free online.

**All in one**

- OpenStax, [University Physics, volumes 1 to 3](https://openstax.org/details/books/university-physics-volume-1), textbook
- Benjamin Crowell, [Simple Nature](https://www.lightandmatter.com/area1sn.html), textbook
- Glenn Elert, [The Physics Hypertextbook](https://physics.info/), short pages for a quick refresh
- Richard Feynman, Robert Leighton, Matthew Sands, *The Feynman Lectures on Physics*, books (free to read online)
- Christoph Schiller, [Motion Mountain](https://www.motionmountain.net/), books

**1. Newtonian mechanics**

- Ramamurti Shankar, [Fundamentals of Physics](https://www.youtube.com/playlist?list=PLFE3074A4CB751B2B), lectures

**2. Rigid bodies**

- J. Kim Vandiver, [Engineering Dynamics](https://www.youtube.com/playlist?list=PLUl4u3cNGP62esZEwffjMAsEMW_YArxYC), lectures
- Kevin M. Lynch, Frank C. Park, [Modern Robotics](https://modernrobotics.org), book and videos: chapter 8
- Derek Muller, [The Bizarre Behavior of Rotating Bodies](https://www.youtube.com/watch?v=1VPfZ_XzisU), video about the flip

**3. Analytical mechanics**

- Leonard Susskind, [Classical Mechanics](https://theoreticalminimum.com/courses/classical-mechanics/2011/fall), lectures
- John R. Taylor, *Classical Mechanics*, book
- Herbert Goldstein, Charles Poole, John Safko, *Classical Mechanics*, book

**4. Contact and friction**

- Kevin M. Lynch, Frank C. Park, [Modern Robotics](https://modernrobotics.org), book and videos: chapter 12
- Valentin Popov, Markus Heß, Emanuel Willert, [Handbook of Contact Mechanics](https://link.springer.com/book/10.1007/978-3-662-58709-6), book
- Hans Pacejka, *Tire and Vehicle Dynamics*, book

**5. Vibrations and waves**

- Yen-Jie Lee, [Vibrations and Waves](https://www.youtube.com/playlist?list=PLUl4u3cNGP61R5sPDPKVfcFlu95wSs2Kx), lectures
- Bartosz Ciechanowski, [Sound](https://ciechanow.ski/sound/), interactive tutorial

**6. Materials and structures**

- The Efficient Engineer, [Strength of Materials](https://www.youtube.com/playlist?list=PLEYqyyrm-hQ1kTm4Ce5uQzsHG89fXsIa5), videos
- David Roylance, [Mechanics of Materials](https://eng.libretexts.org/Bookshelves/Mechanical_Engineering/Mechanics_of_Materials_(Roylance)), textbook
- J. E. Gordon, *Structures: Or Why Things Don't Fall Down*, book

**7. Fluids**

- The Efficient Engineer, [Fluid Mechanics](https://www.youtube.com/playlist?list=PLEYqyyrm-hQ09B9JWzypjjTMAITgUItVh), videos
- Bartosz Ciechanowski, [Airfoil](https://ciechanow.ski/airfoil/), interactive tutorial
- NASA, [Beginner's Guide to Aeronautics](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/), pages
- E. M. Purcell, *Life at Low Reynolds Number*, paper

**8. Heat and thermodynamics**

- Leonard Susskind, [Statistical Mechanics](https://theoreticalminimum.com/courses/statistical-mechanics/2013/spring), lectures
- John Biddle, [Heat Transfer](https://www.youtube.com/playlist?list=PLZOZfX_TaWAE6nTX50dJl0Jia8iQTIhrG), lectures
- John H. Lienhard IV, John H. Lienhard V, *A Heat Transfer Textbook*, book (free online)

**9. Electricity and circuits**

- Tony R. Kuphaldt, [Lessons in Electric Circuits](https://ibiblio.org/kuphaldt/electricCircuits/), textbook
- Paul Falstad, [Circuit Simulator](https://www.falstad.com/circuit/), in the browser
- Paul Horowitz, Winfield Hill, [The Art of Electronics](https://artofelectronics.net/), book

**10. Magnetism and motors**

- Ramamurti Shankar, [Fundamentals of Physics II](https://www.youtube.com/playlist?list=PLD07B2225BB40E582), lectures
- Daniel Fleisch, [A Student's Guide to Maxwell's Equations](https://www.danfleisch.com/maxwell/), book with podcasts
- Ung Hee Lee and others, [How to Model Brushless Electric Motors for the Design of Lightweight Robotic Systems](https://arxiv.org/abs/2310.00080), tutorial
- Bartosz Ciechanowski, [Gears](https://ciechanow.ski/gears/), interactive tutorial

**11. Light and optics**

- Bartosz Ciechanowski, [Cameras and Lenses](https://ciechanow.ski/cameras-and-lenses/), interactive tutorial
- Grant Sanderson (3Blue1Brown), [But why would light "slow down"?](https://www.youtube.com/watch?v=KTzGBJPuJwM), video
- Rüdiger Paschotta, [RP Photonics Encyclopedia](https://www.rp-photonics.com/encyclopedia.html), pages

**12. Quantum physics and relativity**

- Leonard Susskind, [Quantum Mechanics](https://theoreticalminimum.com/courses/quantum-mechanics/2012/winter), lectures
- Edwin F. Taylor, John Archibald Wheeler, [Spacetime Physics](https://www.eftaylor.com/spacetimephysics/), textbook
- Neil Ashby, [Relativity in the Global Positioning System](https://link.springer.com/article/10.12942/lrr-2003-1), article
- Bartosz Ciechanowski, [GPS](https://ciechanow.ski/gps/), interactive tutorial
