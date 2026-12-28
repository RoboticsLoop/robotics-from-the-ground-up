"""Robotics from the Ground Up - Episode 0.7, "Robot Simulators: From CAD Files to Digital Twins"
A middleware in forty lines: programs publish messages under a name (a topic), and whoever needs them subscribes.

It does what every middleware does, in the simplest way:

    discovery       none is needed: all programs share one multicast address, so nobody has to know who is there
    serialization   a message becomes bytes, and becomes the same message again on the other side
    transport       UDP multicast: one packet reaches every program that listens
    quality         no promises: a packet that gets lost is gone, and the next one is fresher

A camera publishes "image", a detector turns it into "cup", a planner turns that into "path". Each is a program (a
process) of its own. A recorder joins without a change to any of them. Then the simulator takes the camera's place: it
publishes "image", too, and the others keep running, without a change to them either. The time that a message needs is
measured.
"""

import json
import multiprocessing as mp
import os
import socket
import struct
from time import perf_counter, sleep  # perf_counter is one clock for all programs of this computer

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param

GROUP, HERE = "239.255.76.67", "127.0.0.1"  # a multicast address, kept inside this computer
TOPICS, NAMES = ("image", "cup", "path"), ("camera", "simulator")
Program = mp.get_context("spawn").Process   # starts from nothing, on every operating system


class Node:
    """One program's door to all the others."""

    def __init__(self, port):
        self.into = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.into.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_REUSEPORT"):
            self.into.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        self.into.bind((HERE if os.name == "nt" else "", port))  # with "", the firewall of Windows would ask
        join = struct.pack("4s4s", socket.inet_aton(GROUP), socket.inet_aton(HERE))
        self.into.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, join)
        self.out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.out.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(HERE))
        self.out.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_LOOP, 1)
        self.port, self.wants = self.into.getsockname()[1], {}

    def publish(self, topic, **message):
        self.out.sendto(json.dumps([topic, message]).encode(), (GROUP, self.port))

    def subscribe(self, topic, call):
        self.wants[topic] = call

    def spin(self, seconds, enough=lambda: False):
        """Take the messages as they come, and call whoever wants them, until there is enough or the time is over."""
        end = perf_counter() + seconds
        while not enough() and (left := end - perf_counter()) > 0:
            self.into.settimeout(left)
            try:
                topic, message = json.loads(self.into.recv(65536))
            except (TimeoutError, socket.timeout):
                break
            if topic in self.wants:
                self.wants[topic](**message)

    def work(self):
        """For a program that only answers messages: say that it is there, and go on until somebody says stop."""
        over = []
        self.subscribe("stop", lambda: over.append(True))
        self.publish("ready", who=os.getpid())
        while not over and mp.parent_process().is_alive():
            self.spin(1, lambda: over)
        self.close()

    def close(self):
        self.out.close()
        self.into.close()


def camera(port, name, n, rate):
    """Sees the cup at 0.46 m, and says so rate times a second. The simulator is the same program with another name."""
    node = Node(port)
    start = perf_counter()
    for k in range(n):
        while perf_counter() < start + k / rate:
            sleep(0.0002)
        node.publish("image", k=k, by=name, sent=perf_counter(), cup=0.46 + 0.001 * np.sin(k))
    node.close()


def detector(port):
    node = Node(port)

    def look(k, by, sent, cup):
        node.publish("cup", k=k, by=by, sent=perf_counter(), x=round(cup, 3))

    node.subscribe("image", look)
    node.work()


def planner(port):
    node = Node(port)

    def plan(k, by, sent, x):
        node.publish("path", k=k, by=by, sent=perf_counter(), points=[[0, 0], [x / 2, 0.2], [x, 0]])

    node.subscribe("cup", plan)
    node.work()


def run(seconds, rate):
    n, got, there = max(1, round(seconds * rate)), [], set()
    me = Node(0)  # the recorder: it subscribes to everything, and nobody else has to know
    port = me.port  # any free one. Programs on another port don't hear these: ROS 2's domain ID works like that
    for topic in TOPICS:
        me.subscribe(topic, lambda _t=topic, **m: got.append((m["by"], _t, 1e6 * (perf_counter() - m["sent"]))))
    me.subscribe("ready", lambda who: there.add(who))
    others = [Program(target=f, args=(port,), daemon=True) for f in (detector, planner)]  # they end when we end
    for q in others:
        q.start()
    me.spin(30, lambda: len(there) == len(others))
    if len(there) < len(others):
        raise SystemExit("the programs don't hear each other: a firewall or a VPN may keep multicast from passing")
    for i, name in enumerate(NAMES):
        source = Program(target=camera, args=(port, name, n, rate))
        source.start()
        while source.is_alive():
            me.spin(0.05)
        me.spin(0.5, lambda: len(got) == (i + 1) * n * len(TOPICS))  # the last ones are still on their way
        source.join()
    while any(q.is_alive() for q in others):
        me.publish("stop")
        sleep(0.02)
    me.close()
    late = {name: {t: np.array([g[2] for g in got if g[:2] == (name, t)]) for t in TOPICS} for name in NAMES}
    return {"late": late, "n": n, "names": {g[0] for g in got}}


def report(r, p):
    for name, topics in r["late"].items():
        counts = ", ".join(f"{len(v)} messages {t!r}" for t, v in topics.items())
        print(f"with the {name}: {counts} of {r['n']} each")
    v = np.concatenate([x for topics in r["late"].values() for x in topics.values()])
    print(f"a message needs {np.median(v):.0f} microseconds (median), "
          f"and the slowest one of {len(v)} needed {v.max():.0f}")


def plot(fig, r, p):
    ax = fig.subplots()
    v = np.concatenate([x for topics in r["late"].values() for x in topics.values()])
    ax.hist(np.clip(v, 0, np.percentile(v, 99.5)), 80, color=pl.STATE)
    ax.set_xlabel("time from one program to the other [microseconds]")
    ax.set_ylabel("messages")


def verify(r, p):
    assert r["names"] == {"camera", "simulator"}
    for topics in r["late"].values():
        # UDP makes no promise, but inside one computer little gets lost
        assert all(len(v) >= 0.9 * r["n"] for v in topics.values())


EXPERIMENT = Experiment(
    "A tiny middleware", run, report, plot, verify=verify, figsize=(7.0, 4.0),
    params=[
        Param("seconds", 1.0, 0.5, 3.0, "s", "how long the camera works, and then the simulator"),
        Param("rate", 60.0, 10.0, 500.0, "1/s", "pictures per second"),
    ],
    tries=[("--rate 200", "more pictures a second: the messages are small, and they still arrive")],
)

if __name__ == "__main__":
    EXPERIMENT.main()
