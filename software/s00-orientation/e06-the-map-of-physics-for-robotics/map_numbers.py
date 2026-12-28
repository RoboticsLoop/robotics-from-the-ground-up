"""Robotics from the Ground Up - Episode 0.6, "The Map of Physics for Robotics"
The numbers of the map, field by field, each from its formula.

Every row below is one line of physics that you can check with a calculator. Change the robot (its size, its
speed, its load) and see which numbers move, and how: with the square, the cube, or the fourth power.
"""

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param

g = 9.81                         # m/s^2, gravity at the ground
c = 299_792_458.0                # m/s, the speed of light (exact)
h = 6.626_070_15e-34             # J s, Planck's constant (exact)
k_B = 1.380_649e-23              # J/K, Boltzmann's constant (exact)
q_e = 1.602_176_634e-19          # C, the elementary charge (exact)
sigma = 5.670_374e-8             # W/(m^2 K^4), Stefan-Boltzmann
GM = 3.986_004_418e14            # m^3/s^2, the Earth's
R_E = 6.371e6                    # m, the Earth's mean radius
DAY = 86400.0


def newton(size, speed, load):
    r = R_E + 400e3
    return [("impulse of a 10 kg robot that bounces off a wall", 2 * 10 * speed, "N s"),
            ("  force on a hard bumper (9000 N/m), v sqrt(k m)", speed * np.sqrt(9000 * 10), "N"),
            ("  and it lasts, pi sqrt(m/k)", 1000 * np.pi * np.sqrt(10 / 9000), "ms"),
            ("  force on a soft bumper (1000 N/m)", speed * np.sqrt(1000 * 10), "N"),
            ("  and it lasts", 1000 * np.pi * np.sqrt(10 / 1000), "ms"),
            ("distance to brake, v^2 / (2 mu g), mu = 0.5", speed**2 / (2 * 0.5 * g), "m"),
            ("power to lift the load at 0.5 m/s, F v", load * g * 0.5, "W"),
            ("gravity 400 km up, GM / r^2", GM / r**2, "m/s^2"),
            ("speed of a satellite there, sqrt(GM / r)", np.sqrt(GM / r) / 1000, "km/s"),
            ("  and its time around", 2 * np.pi * np.sqrt(r**3 / GM) / 60, "min")]


def bodies(size, speed, load):
    L, b, z = 0.6 * size, 0.2 * size, 0.8 * size
    return [(f"torque of the load at the end of a link of {L:.3g} m", load * g * L, "N m"),
            ("inertia of two 1 kg weights at 0.1 m", 2 * 0.1**2, "kg m^2"),
            ("  and at 0.2 m", 2 * 0.2**2, "kg m^2"),
            ("hardest braking before a tall robot tips, g b / z", g * b / z, "m/s^2")]


def contact(size, speed, load):
    slip, force = tire_peak()
    return [("steepest ramp before a box slides, atan(0.5)", np.degrees(np.arctan(0.5)), "deg"),
            ("height of a bounce at e = 0.7, e^2", 0.7**2, "of the one before"),
            ("a tire's best slip (magic formula, dry road)", 100 * slip, "%"),
            ("  and its force when locked, of the best", 100 * tire(1.0) / force, "%")]


def tire(slip, B=10.0, C=1.9, D=1.0, E=0.97):
    """Pacejka's magic formula: the force of a tire over its load, for a dry road."""
    return D * np.sin(C * np.arctan(B * slip - E * (B * slip - np.arctan(B * slip))))


def tire_peak():
    s = np.linspace(0, 1, 100001)
    return float(s[np.argmax(tire(s))]), float(tire(s).max())


def vibrations(size, speed, load):
    L = 0.6 * size
    EI = 2978 * size**4
    return [("a link with its load rings at", np.sqrt(3 * EI / (load * L**3)) / (2 * np.pi), "Hz"),
            ("resonance at 2 % damping, 1 / (2 zeta)", 1 / (2 * 0.02), "times"),
            ("second mode of a clamped link, of the first", (4.694091 / 1.875104) ** 2, "times"),
            ("an ultrasonic echo from 1 m, 2 d / 343 m/s", 2000 / 343, "ms"),
            ("Doppler shift of a 77 GHz radar, 2 v f / c", 2 * speed * 77e9 / c, "Hz")]


def materials(size, speed, load):
    L = 0.6 * size
    EI = 2978 * size**4
    d, Ls = 0.010 * size, 0.5 * size
    J = np.pi * d**4 / 32
    I = np.pi * (0.006 * size) ** 4 / 64
    return [(f"sag of a link of {L:.3g} m under the load, F L^3 / (3 E I)", 1000 * load * g * L**3 / (3 * EI), "mm"),
            ("a tube of twice the diameter and the same weight is stiffer", 7.0, "times"),
            (f"twist of a steel shaft, {1000 * d:.3g} mm thick, {Ls:.3g} m long, by 5 N m", np.degrees(5 * Ls / (79e9 * J)), "deg"),
            (f"a steel leg, {6 * size:.3g} mm thick and {L:.3g} m long, buckles at", np.pi**2 * 200e9 * I / L**2, "N"),
            ("  and half as long at", np.pi**2 * 200e9 * I / (L / 2) ** 2, "N"),
            ("stress that breaks 6061-T6 after a million cycles", fatigue(1e6), "MPa"),
            ("  of its yield stress", 100 * fatigue(1e6) / 276, "%"),
            ("twice the size: strength per weight", 100 * 2**2 / 2**3, "%")]


def fatigue(N):
    """6061-T6 without a notch, fully reversed: the stress amplitude [MPa] that breaks it after N cycles (the fit of
    the metallic materials handbook MMPDS: log N = 20.68 - 9.84 log S, with S = S_max (1 - R)^0.63 in ksi)."""
    return 10 ** ((20.68 - np.log10(N)) / 9.84) / 2**0.63 * 6.894757


def fluids(size, speed, load):
    out = [("Reynolds number of a 1 mm swimmer at 1 mm/s in water", 1e-3 * 1e-3 / 1.0e-6, ""),
           ("  and of a drone's wing, 0.1 m at 15 m/s in air", 0.1 * 15 / 1.5e-5, "")]
    for D in (0.2, 0.4):
        v, P = hover(10.0, D)
        out += [(f"hover on 10 N with a propeller of {D} m: air at", v, "m/s"), ("  and it takes, at least", P, "W")]
    return out


def hover(T, D, rho=1.225):
    """The least power that holds a thrust T: the speed of the air through the disk, and T times it."""
    v = np.sqrt(T / (2 * rho * np.pi * D**2 / 4))
    return v, T * v


def heat(size, speed, load):
    return [("a square meter at 300 K radiates", sigma * 300**4, "W"),
            ("a link of 1 m of aluminum, 10 K warmer, grows by", 1000 * 23.6e-6 * 10, "mm"),
            ("noise of a 10 kohm resistor over 10 kHz at 300 K", 1e6 * np.sqrt(4 * k_B * 300 * 1e4 * 1e4), "uV")]


def electricity(size, speed, load):
    I = load * g * 0.6 * size / 100 / 0.05
    return [("current of a joint that holds the load", I, "A"),
            ("  and its heat, I^2 R", I * I * 0.5, "W"),
            ("  lifting it at 1 rad/s, the motion gets tau w", load * g * 0.6 * size * 1.0, "W"),
            ("  and the battery gives both", I * I * 0.5 + load * g * 0.6 * size * 1.0, "W"),
            ("a strain of 500 ppm in a full bridge at 5 V", 1000 * 5 * 2 * 500e-6, "mV"),
            ("a battery of 25 V with 0.04 ohm, at 150 A", 25 - 0.04 * 150, "V")]


def motors(size, speed, load):
    return [("a rotor's inertia through a gear of 100:1", 100.0**2, "times"),
            ("no-load speed at 24 V, k = 0.05 V s/rad", 24 / 0.05 * 60 / (2 * np.pi), "rpm")]


def light(size, speed, load):
    return [("wavelength of Wi-Fi at 2.4 GHz", 100 * c / 2.4e9, "cm"),
            ("  and of a car radar at 77 GHz", 1000 * c / 77e9, "mm"),
            ("light into glass at 45 deg goes on at", np.degrees(np.arcsin(np.sin(np.pi / 4) / 1.5)), "deg"),
            ("sharpest a 2 mm lens can see, 1.22 lambda / D", np.degrees(1.22 * 550e-9 / 2e-3), "deg"),
            ("  and a radar antenna of 10 cm", np.degrees(1.22 * c / 77e9 / 0.1), "deg"),
            ("one centimeter of range, there and back", 1e12 * 2 * 0.01 / c, "ps")]


def quantum(size, speed, load):
    vel, grav = satellite_clocks()
    return [("noise of a pixel that counts 100 photons", np.sqrt(100), "photons"),
            ("energy of a green photon, 550 nm", h * c / 550e-9 / q_e, "eV"),
            ("  and of one at 1550 nm (silicon needs 1.12)", h * c / 1550e-9 / q_e, "eV"),
            ("light goes in a billionth of a second", 100 * c * 1e-9, "cm"),
            ("a navigation satellite's clock, by its speed", -1e6 * vel, "us a day"),
            ("  and by the weaker gravity", 1e6 * grav, "us a day"),
            ("  so its distances would be off after a day by", (grav - vel) * c / 1000, "km"),
            ("1 km of fiber on a 10 cm coil, 1 deg/s: one way longer by", 1e9 * 1000 * 0.1 * np.radians(1) / c, "nm")]


def satellite_clocks(a=26_561.75e3, W0=6.969290134e-10):
    """How much a clock on a navigation satellite's orbit loses by its speed and gains by gravity, in seconds a day,
    against a clock at sea level (W0: the potential there, with the Earth's own spin, over c^2)."""
    vel = GM / (2 * a * c**2)
    return vel * DAY, (W0 - GM / (a * c**2)) * DAY


FIELDS = {"newton": newton, "bodies": bodies, "contact": contact, "vibrations": vibrations, "materials": materials,
          "fluids": fluids, "heat": heat, "electricity": electricity, "motors": motors, "light": light, "quantum": quantum}


def run(field, size, speed, load):
    return {f: FIELDS[f](size, speed, load) for f in (FIELDS if field == "all" else [field])}


def report(r, p):
    for f, rows in r.items():
        print(f"\n{f}")
        for name, x, unit in rows:
            print(f"  {name:62s} {x:>10.4g} {unit}")


def plot(fig, r, p):
    ax = fig.add_subplot()
    pairs = [(now, was) for f in r for now, was in zip(r[f], FIELDS[f](1.0, 1.0, 4.0))]
    moved = [(now[0].strip(), now[1] / was[1]) for now, was in pairs if abs(now[1] / was[1] - 1) > 1e-9]
    ax.barh([name for name, _ in moved], [ratio for _, ratio in moved], color=pl.COMMAND)
    ax.axvline(1, color=pl.MODEL)
    ax.set_xlabel("now, over the episode's value")
    if not moved:
        ax.text(0.5, 0.5, "change --size, --speed or --load", transform=ax.transAxes, ha="center")


def verify(r, p):
    vel, grav = satellite_clocks()
    assert abs(vel * 1e6 - 7.2) < 0.1 and abs(grav * 1e6 - 45.8) < 0.1
    assert abs(hover(10, 0.2)[1] / hover(10, 0.4)[1] - 2) < 1e-9
    assert 0.17 < tire_peak()[0] < 0.19 and 130 < fatigue(1e6) < 145


EXPERIMENT = Experiment(
    "The numbers of the map", run, report, plot, verify=verify, figsize=(9.0, 5.0),
    params=[
        Param("field", "all", choices=["all"] + list(FIELDS), help="which field"),
        Param("size", 1.0, 0.1, 10.0, "times", "the robot's size, in every direction"),
        Param("speed", 1.0, 0.1, 10.0, "m/s", "its speed"),
        Param("load", 4.0, 0.1, 100.0, "kg", "what the arm holds"),
    ],
    tries=[
        ("--field newton --speed 2", "twice as fast: four times the distance to brake"),
        ("--field materials --size 2", "twice as large, with the same load: the sag halves"),
        ("--field electricity --load 8", "twice the load: four times the heat"),
        ("--field vibrations --load 1", "a quarter of the load: the link rings twice as fast"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
