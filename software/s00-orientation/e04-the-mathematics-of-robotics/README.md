# 0.4 The Mathematics of Robotics

*What mathematics does robotics need, and what is each field for?*

The video is a map: eleven fields, with a formula and a moving picture for every topic. Use it to refresh your math, or to
learn it by yourself. This folder has the code behind the pictures, a problem per field to check what you already know, and
the books, courses and tutorials for the rest. Don't get discouraged if something looks hard: it's a normal part of the
process, and it's how you get to design robots, and the way they should think.

Your first time here? [Set up the code](../../../README.md#set-up) once, for all the episodes. The commands
on this page run in this episode's folder, `software/s00-orientation/e04-the-mathematics-of-robotics`.

## The code from the video

[`video_code.py`](video_code.py): one arm, one Jacobian, and the fields that use it.

```python
import numpy as np

L1, L2 = 1.0, 0.7                           # the links of the arm [m]
q1, q2 = np.radians([60, -80])              # the angles of its joints

s1, c1 = np.sin(q1), np.cos(q1)
s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)

J = np.array([[-L1*s1 - L2*s12, -L2*s12],   # calculus: p_dot = J q_dot
              [ L1*c1 + L2*c12,  L2*c12]])
U, S, Vt = np.linalg.svd(J)                 # linear algebra: its stretches
Sigma_q = np.radians(1)**2 * np.eye(2)      # probability: 1 deg of noise
Sigma_p = J @ Sigma_q @ J.T                 #   in the joints, at the hand
q_dot = np.linalg.pinv(J) @ [0.1, 0.0]      # least squares: the joint speeds
                                            #   for a hand at 0.1 m/s
```

`python video_code.py` runs it and prints:

```
J [m]
 [[-0.627  0.239]
 [ 1.158  0.658]]
singular values [m]   [1.408 0.489]   condition number 2.9
det J, L1 L2 sin(q2)  -0.689 -0.689
noise at the hand     [24.6  8.5] mm
joint speeds          [-5.5  9.6] deg/s
```

Change it in the file and run it again:

| Change | What happens |
|---|---|
| `q1, q2 = np.radians([60, -5])` | almost straight: one singular value is nearly zero, and the joints have to turn very fast |
| `q1, q2 = np.radians([60, -90])` | a right angle at the elbow: det J has its largest size, L1 L2 |
| `L1, L2 = 0.7, 0.7` | two equal links: other stretches, and less noise at the hand |

## Experiments

One arm with two links is all it takes to meet most of the eleven fields. Its Jacobian `J` is defined by calculus, taken apart
by linear algebra, used by probability to carry noise from the joints to the hand, and by optimization to find the angles for a
target. The other experiments are pictures from the video: an encoder that is differentiated twice, an instrument that reads an
area on its boundary, and a robot whose records say the opposite of the truth.

| File | What it shows |
|---|---|
| `one_arm.py` | The arm at any pose: its Jacobian, the determinant `L1 L2 sin(q2)`, the singular values, the ellipse that one degree of joint noise makes at the hand, the joint speeds for a velocity of the hand, and the Gauss-Newton steps to a target. |
| `numerical_derivative.py` | A joint's encoder, differentiated once and twice with central differences. The error of the formula shrinks with the step, the noise grows: there is a best step, and it isn't zero. |
| `encoder_derivatives.py` | The same trouble on a cart, plus the opposite one: an accelerometer integrated twice drifts away, because its bias `b` grows into a position error `b t^2 / 2`. |
| `planimeter.py` | Green's theorem as a machine: a wheel on a two-link arm that is led around an outline rolls by the area divided by the length of the arm that carries it. |
| `delivery_logs.py` | Causal inference on 10,000 simulated trips of a delivery robot. In the records the slow trips have more collisions; with the crowd taken into account, slow is safer, and a coin that sets the speed confirms it. |

## Run them

| Command | What you get |
|---|---|
| `python delivery_logs.py` | the episode's numbers |
| `python delivery_logs.py --plot` | the same, with its figure |
| `python delivery_logs.py --sliders` | move the settings and watch the result change |
| `python delivery_logs.py --tries` | the things to try below |
| `python delivery_logs.py --help` | every setting, with its unit and default |
| `python encoder_derivatives.py` | the episode's numbers |
| `python encoder_derivatives.py --plot` | the same, with its figure |
| `python encoder_derivatives.py --sliders` | move the settings and watch the result change |
| `python encoder_derivatives.py --tries` | the things to try below |
| `python encoder_derivatives.py --help` | every setting, with its unit and default |
| `python numerical_derivative.py` | the episode's numbers |
| `python numerical_derivative.py --plot` | the same, with its figure |
| `python numerical_derivative.py --sliders` | move the settings and watch the result change |
| `python numerical_derivative.py --tries` | the things to try below |
| `python numerical_derivative.py --help` | every setting, with its unit and default |
| `python one_arm.py` | the episode's numbers |
| `python one_arm.py --plot` | the same, with its figure |
| `python one_arm.py --sliders` | move the settings and watch the result change |
| `python one_arm.py --tries` | the things to try below |
| `python one_arm.py --help` | every setting, with its unit and default |
| `python planimeter.py` | the episode's numbers |
| `python planimeter.py --plot` | the same, with its figure |
| `python planimeter.py --sliders` | move the settings and watch the result change |
| `python planimeter.py --tries` | the things to try below |
| `python planimeter.py --help` | every setting, with its unit and default |

## Things to try

**delivery_logs.py**: A delivery robot's logs: seeing isn't doing

| Try | What to look for |
|---|---|
| `python delivery_logs.py --slow_crowd 0.5 --slow_quiet 0.5` | the crowd has no say in the speed |
| `python delivery_logs.py --d_crowd 36` | the crowd doesn't cause collisions |
| `python delivery_logs.py --N 400` | a small log |
| `python delivery_logs.py --N 1000000` | a huge log |

**encoder_derivatives.py**: Differentiating encoder data: the noise explodes

| Try | What to look for |
|---|---|
| `python encoder_derivatives.py --dt 0.001` | sample ten times faster: velocity and acceleration get much noisier, not better |
| `python encoder_derivatives.py --dt 0.05` | sample five times slower: smoother derivatives, but they miss quick changes |
| `python encoder_derivatives.py --window 10` | average the last 10 velocities: the acceleration is far quieter, but the velocity is 45 ms late, so its error grows while the speed changes |
| `python encoder_derivatives.py --cpr 8192` | a finer encoder: smaller counts, so quieter derivatives |
| `python encoder_derivatives.py --profile sine` | a back-and-forth motion: the derivatives of a sine are cosines and sines |
| `python encoder_derivatives.py --accel_bias 0.1 --accel_noise 0` | a bias of 0.1 m/s^2 integrated twice: 0.8 m off after 4 s |

**numerical_derivative.py**: Differentiate an encoder: the step can be too small

| Try | What to look for |
|---|---|
| `python numerical_derivative.py --h 0.001` | read it ten times as often |
| `python numerical_derivative.py --h 0.1` | ten times less often |
| `python numerical_derivative.py --cpr 131072` | an encoder of 17 bits |

**one_arm.py**: One arm, many fields

| Try | What to look for |
|---|---|
| `python one_arm.py --q2 -5` | almost straight: one singular value is nearly zero, and the noise at the hand is almost a line |
| `python one_arm.py --noise 20` | a lot of noise: the samples bend into an arc, and J Sigma J^T no longer describes them |
| `python one_arm.py --x_t 1.6 --y_t 0.9` | a target out of reach (1.84 m away): Gauss-Newton jumps about and finds nothing |
| `python one_arm.py --speed 0.01` | ten times slower: the joint speeds near the straight arm shrink ten times, but they still have no limit |

**planimeter.py**: A planimeter: the area from a walk around it

| Try | What to look for |
|---|---|
| `python planimeter.py --shape circle` | a circle: pi times 0.33 squared |
| `python planimeter.py --wheel 0.6` | the wheel somewhere else on the link |
| `python planimeter.py --L1 0.9` | another pole arm: it doesn't appear in the formula |
| `python planimeter.py --n 40` | coarse steps |

## Check yourself

One short problem per field. If you can do it with pen and paper, you're ready for what the series does with that field. If not,
the next section says where to study it.

1. **Calculus.** A joint turns as `q(t) = 10 s^3 - 15 s^4 + 6 s^5` radians, with `s = t/T` and `T = 2 s`. When is it fastest, and
   how fast? What is its acceleration at both ends?
2. **Multivariable calculus.** The hand is at `x = L1 cos(q1) + L2 cos(q1 + q2)`, `y = L1 sin(q1) + L2 sin(q1 + q2)`. Find the
   Jacobian and its determinant. Where is it zero, and which motion does the hand lose there?
3. **Vector calculus.** A river flows with the velocity `(a y, 0)`. What are its divergence and its curl? How fast does a small
   paddle wheel turn in it?
4. **Linear algebra.** `J = [[0, 2], [1, 0]]`. What are its singular values and its condition number? Which joint speeds of
   length 1 move the hand fastest?
5. **Dynamics and signals.** A pendulum obeys `q'' + 0.2 q' + 9.81 sin(q) = 0` (in seconds). Linearize it hanging, and upside
   down. What do the eigenvalues say? And how often must you read a sensor to see a vibration of 40 Hz?
6. **Optimization.** Find the point of the disk `x^2 + y^2 <= 1` that is nearest to `(2, 1)`, by minimizing
   `(x - 2)^2 + (y - 1)^2`. What is the multiplier of the constraint?
7. **Probability.** You believe that a wall is 5.0 m away, with a standard deviation of 0.4 m. A sensor says 4.4 m, with 0.3 m.
   Both are Gaussian. What do you believe now?
8. **Topology.** What are the configuration spaces of a robot that drives and turns on a floor, of a ball joint, and of an arm
   with one joint that turns and one that slides?
9. **Lie groups.** A planar robot drives with the constant twist `(v_x, v_y, omega) = (1, 0, pi/2)` for one unit of time. Where
   does it end, and which way does it face?
10. **Projective geometry and graphs.** A camera has a focal length of 500 pixels and its image centre at (320, 240). At which
    pixel does it see the point (0.4, 0.2, 2.0) m? And what are the eigenvalues of the Laplacian of three robots in a row?
11. **Causal inference.** In a warehouse, the robots that were serviced last week fail more often than the others. Draw a causal
    graph in which the service helps all the same. How would you find out?

<details>
<summary>Answers</summary>

1. The speed is `30 s^2 (1 - s)^2 / T`: largest halfway, at `t = 1 s`, with 0.94 rad/s. The acceleration is zero at both ends.
2. `J = [[-L1 s1 - L2 s12, -L2 s12], [L1 c1 + L2 c12, L2 c12]]`, and `det J = L1 L2 sin(q2)`. It is zero with the arm straight
   or folded, and the hand can't move along the arm.
3. The divergence is 0 and the curl is `-a`. The wheel turns at `-a/2`: clockwise if `a` is positive.
4. 2 and 1, so the condition number is 2. The second joint alone, `(0, 1)`: the hand moves at 2.
5. Hanging: `-0.1 +- 3.13i`, so it swings and settles. Upside down: `3.03` and `-3.23`, so a small error grows. More than 80
   times a second.
6. `(2, 1) / sqrt(5) = (0.89, 0.45)`, and the multiplier is `sqrt(5) - 1 = 1.24`.
7. 4.62 m, with a standard deviation of 0.24 m: nearer to the better sensor, and sharper than both.
8. `R^2 x S^1`, `SO(3)`, and `S^1` times an interval.
9. On a quarter of a circle of radius `2/pi`: it ends at (0.64, 0.64) and faces 90 degrees to the left. That is the exponential
   of the twist in SE(2).
10. (420, 290). The Laplacian is `[[1, -1, 0], [-1, 2, -1], [0, -1, 1]]`, with the eigenvalues 0, 1 and 3.
11. Wear causes both: worn robots are serviced more, and worn robots fail more. Compare robots with the same wear, or let a coin
    decide which ones are serviced.

</details>

## Where to study it

Books, courses and tutorials for every field. Nearly all of them are free online.

**All in one.** Marc Peter Deisenroth, A. Aldo Faisal, Cheng Soon Ong, [Mathematics for Machine Learning](https://mml-book.github.io/)

**1. Calculus**

- 3Blue1Brown, [Essence of Calculus](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr), video course
- OpenStax, [Calculus, volumes 1 to 3](https://openstax.org/details/books/calculus-volume-1), textbook
- David Jerison, [Single Variable Calculus](https://www.youtube.com/playlist?list=PL590CCC2BC5AF3BC1), lectures

**2. Multivariable calculus**

- Denis Auroux, [Multivariable Calculus](https://www.youtube.com/playlist?list=PL4C4C8A7D06566F38), lectures
- Terence Parr, Jeremy Howard, [The Matrix Calculus You Need For Deep Learning](https://arxiv.org/abs/1802.01528), tutorial
- Paige Bright, Alan Edelman, Steven G. Johnson, [Matrix Calculus (for Machine Learning and Beyond)](https://arxiv.org/abs/2501.14787), notes

**3. Vector calculus**

- Michael Corral, [Vector Calculus](https://www.mecmath.net/), textbook
- 3Blue1Brown, [Divergence and curl](https://www.3blue1brown.com/lessons/divergence-and-curl), video

**4. Linear algebra**

- 3Blue1Brown, [Essence of Linear Algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab), video course
- Gilbert Strang, [Linear Algebra](https://www.youtube.com/playlist?list=PLE7DDD91010BC51F8), lectures
- Sheldon Axler, [Linear Algebra Done Right](https://linear.axler.net/), book

**5. Dynamics and signals**

- Jiří Lebl, [Notes on Diffy Qs](https://www.jirka.org/diffyqs/), textbook on differential equations
- Arthur Mattuck, [Differential Equations](https://www.youtube.com/playlist?list=PLEC88901EBADDD980), lectures
- Steven Strogatz, [Nonlinear Dynamics and Chaos](https://www.youtube.com/playlist?list=PLbN57C5Zdl6j_qJA-pARJnKsmROzPnO9V), lectures and a [book](https://www.stevenstrogatz.com/books/nonlinear-dynamics-and-chaos-with-applications-to-physics-biology-chemistry-and-engineering)
- Karl Johan Åström, Richard M. Murray, [Feedback Systems](https://fbswiki.org/wiki/index.php/Main_Page), book
- Steve Brunton, [Control Bootcamp](https://www.youtube.com/playlist?list=PLMrJAkhIeNNR20Mz-VpzgfQs5zrYi085m), video course
- Steven W. Smith, [The Scientist and Engineer's Guide to Digital Signal Processing](https://www.dspguide.com/), book
- Allen B. Downey, [Think DSP](https://greenteapress.com/wp/think-dsp/), book with Python code
- Alan V. Oppenheim, [Signals and Systems](https://www.youtube.com/playlist?list=PL41692B571DD0AF9B), lectures
- Brad Osgood, [The Fourier Transform and its Applications](https://www.youtube.com/playlist?list=PLB24BC7956EE040CD), lectures
- Tobin A. Driscoll, Richard J. Braun, [Fundamentals of Numerical Computation](https://fncbook.com/), book with code

**6. Optimization**

- Mykel J. Kochenderfer, Tim A. Wheeler, [Algorithms for Optimization](https://algorithmsbook.com/optimization/), book
- Stephen Boyd, [Convex Optimization](https://www.youtube.com/playlist?list=PL3940DD956CDF0622), lectures
- Zachary Manchester, [Optimal Control](https://www.youtube.com/playlist?list=PLZnJoM76RM6KugDT9sw5zhAmqKnGeoLRa), lectures

**7. Probability and information**

- Joseph K. Blitzstein, Jessica Hwang, [Introduction to Probability](https://probabilitybook.net/), book
- John Tsitsiklis and others, [Introduction to Probability](https://www.youtube.com/playlist?list=PLUl4u3cNGP60hI9ATjSFgLZpbNJ7myAg6), lectures
- David J. C. MacKay, [Information Theory, Inference, and Learning Algorithms](https://www.inference.org.uk/mackay/itila/), book
- Roger Labbe, [Kalman and Bayesian Filters in Python](https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python), notebooks

**8. Topology and manifolds**

- Sidney A. Morris, [Topology Without Tears](https://www.topologywithouttears.net/), book
- Steven M. LaValle, [Planning Algorithms](https://lavalle.pl/planning/), book: chapter 4 for configuration spaces
- Nicolas Boumal, [An Introduction to Optimization on Smooth Manifolds](https://www.nicolasboumal.net/book/), book
- Keenan Crane, [Discrete Differential Geometry](https://www.youtube.com/playlist?list=PL9_jI1bdZmz0hIrNCMQW1YmZysAiIYSSS), lectures

**9. Lie groups**

- Joan Solà, Jeremie Deray, Dinesh Atchuthan, [A Micro Lie Theory for State Estimation in Robotics](https://arxiv.org/abs/1812.01537), tutorial
- Kevin M. Lynch, Frank C. Park, [Modern Robotics](https://modernrobotics.org), book and videos: chapter 3
- Ethan Eade, [Lie Groups for 2D and 3D Transformations](https://ethaneade.com/lie.pdf), notes

**10. Projective geometry and graphs**

- Richard Szeliski, [Computer Vision: Algorithms and Applications](https://szeliski.org/Book/), book
- Steven M. LaValle, [Planning Algorithms, chapter 2](https://lavalle.pl/planning/ch2.pdf), search on graphs

**11. Causal inference**

- Brady Neal, [Introduction to Causal Inference](https://www.bradyneal.com/causal-inference-course), course with videos and a book
- Miguel A. Hernán, James M. Robins, [Causal Inference: What If](https://miguelhernan.org/whatifbook), book

Later in the series, [Simon J. D. Prince, Understanding Deep Learning](https://udlbook.github.io/udlbook/), book, covers what
Season 14 needs beyond this list.
