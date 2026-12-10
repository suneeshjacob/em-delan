#!/usr/bin/env python3
"""SO-ARM101 (Feetech STS3215) probe and logger for the EM-DeLaN real-robot dataset.

Subcommands (run `python so101_probe.py SUBCOMMAND -h` for options):
  ports    list serial ports
  scan     ping motors 1-6 on each arm and print model, mode, voltage, temperature
  rate     measure the achievable sampling rate (sync reads only; nothing is written)
  regs     live view of the decoded registers with torque OFF; move the arms by hand to check signs/units
  stall    stalled-joint resistance test on the follower (you block one joint; limited torque)
  dirtest  free back-and-forth motion of one joint to read the sign conventions of the registers
  pose     live guide for setting the start pose by hand (middle of each joint's range)
  excite   follower alone tracks a programmed random multisine around its start pose, with logging
  record   leader-follower teleoperation with high-rate logging of follower position, speed, PWM duty,
           supply voltage, current and temperature (the follower keeps its own position controller)

Nothing is written to EEPROM. `stall` and `record` write only RAM registers (torque enable, goal position,
torque limit) and restore them at the end. Operating modes are checked but never changed.

Register map (STS3215): 56 position (2B), 58 speed (2B, bit 15 = negative), 60 PWM duty "load" (2B, 0.1 %,
bit 10 SET = driving towards increasing position, as measured with dirtest on 8 Dec 2026), 62 voltage (1B, 0.1 V),
63 temperature (1B, deg C), 69 current (2B, 6.5 mA, unsigned SUPPLY current = |duty| x motor current).
All read in one sync read of 56-70. Position limits (EEPROM, set by LeRobot calibration): 9 min, 11 max.
Requires: pip install feetech-servo-sdk numpy pyserial   (LeRobot's feetech extra already installs them)
"""
import argparse, json, os, sys, time, glob, signal
import numpy as np

try:
    import scservo_sdk as scs
except ImportError:
    sys.exit("scservo_sdk not found: pip install feetech-servo-sdk  (or run inside your LeRobot environment)")

NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
A_MODEL, A_MODE, A_TORQUE, A_GOAL, A_TLIM = 3, 33, 40, 42, 48
BLOCK0, BLOCK_LEN = 56, 15                       # 56..70
COUNTS_PER_REV = 4096
CUR_A, VOLT_V, DUTY = 0.0065, 0.1, 0.001


def sm(v, bit):
    """sign-magnitude decode"""
    return -(v & ((1 << bit) - 1)) if v & (1 << bit) else v & ((1 << bit) - 1)


class Arm:
    def __init__(self, port, ids, baud=1_000_000):
        self.ids = list(ids)
        self.port = scs.PortHandler(port)
        if not self.port.openPort():
            sys.exit(f"cannot open {port}")
        if not self.port.setBaudRate(baud):
            sys.exit(f"cannot set baud rate {baud} on {port}")
        self.pkt = scs.PacketHandler(0)
        self.gsr = scs.GroupSyncRead(self.port, self.pkt, BLOCK0, BLOCK_LEN)
        self.gsr_pos = scs.GroupSyncRead(self.port, self.pkt, 56, 2)
        for i in self.ids:
            self.gsr.addParam(i); self.gsr_pos.addParam(i)
        self.gsw = scs.GroupSyncWrite(self.port, self.pkt, A_GOAL, 2)
        self.name = port

    def close(self):
        self.port.closePort()

    def r1(self, i, a):
        v, c, e = self.pkt.read1ByteTxRx(self.port, i, a)
        if c != scs.COMM_SUCCESS:
            raise IOError(f"read id {i} addr {a}: {self.pkt.getTxRxResult(c)}")
        return v

    def r2(self, i, a):
        v, c, e = self.pkt.read2ByteTxRx(self.port, i, a)
        if c != scs.COMM_SUCCESS:
            raise IOError(f"read id {i} addr {a}: {self.pkt.getTxRxResult(c)}")
        return v

    def w1(self, i, a, v):
        for _ in range(3):
            c, e = self.pkt.write1ByteTxRx(self.port, i, a, int(v))
            if c == scs.COMM_SUCCESS:
                return
        raise IOError(f"write id {i} addr {a} failed")

    def w2(self, i, a, v):
        for _ in range(3):
            c, e = self.pkt.write2ByteTxRx(self.port, i, a, int(v))
            if c == scs.COMM_SUCCESS:
                return
        raise IOError(f"write id {i} addr {a} failed")

    def read_block(self):
        """position, speed, duty, voltage, temperature, current for all ids (raw decoded ints), or None"""
        if self.gsr.txRxPacket() != scs.COMM_SUCCESS:
            return None
        out = np.zeros((6, len(self.ids)), np.int32)
        for k, i in enumerate(self.ids):
            if not self.gsr.isAvailable(i, BLOCK0, BLOCK_LEN):
                return None
            out[0, k] = sm(self.gsr.getData(i, 56, 2), 15)
            out[1, k] = sm(self.gsr.getData(i, 58, 2), 15)
            out[2, k] = -sm(self.gsr.getData(i, 60, 2), 10)   # bit 10 set = driving towards increasing position (dirtest)
            out[3, k] = self.gsr.getData(i, 62, 1)
            out[4, k] = self.gsr.getData(i, 63, 1)
            out[5, k] = sm(self.gsr.getData(i, 69, 2), 15)
        return out

    def read_raw(self):
        """unsigned raw words of 56 (pos), 58 (speed), 60 (load/duty), 69 (current), or None"""
        if self.gsr.txRxPacket() != scs.COMM_SUCCESS:
            return None
        out = np.zeros((4, len(self.ids)), np.int32)
        for k, i in enumerate(self.ids):
            if not self.gsr.isAvailable(i, BLOCK0, BLOCK_LEN):
                return None
            for r, a in enumerate((56, 58, 60, 69)):
                out[r, k] = self.gsr.getData(i, a, 2)
        return out

    def read_pos(self):
        if self.gsr_pos.txRxPacket() != scs.COMM_SUCCESS:
            return None
        p = np.zeros(len(self.ids), np.int32)
        for k, i in enumerate(self.ids):
            if not self.gsr_pos.isAvailable(i, 56, 2):
                return None
            p[k] = sm(self.gsr_pos.getData(i, 56, 2), 15)
        return p

    def write_goals(self, goals):
        self.gsw.clearParam()
        for i, g in zip(self.ids, goals):
            g = int(np.clip(g, 0, 4095))
            self.gsw.addParam(i, [g & 0xFF, (g >> 8) & 0xFF])
        return self.gsw.txPacket() == scs.COMM_SUCCESS


def to_si(b):
    """raw block -> dict of SI arrays"""
    return dict(pos_rad=b[0] * 2 * np.pi / COUNTS_PER_REV, speed_raw=b[1], duty=b[2] * DUTY,
                volt=b[3] * VOLT_V, temp=b[4].astype(float), cur_A=b[5] * CUR_A)


def out_of_range(arm, ids, margin=0):
    """joints whose present position lies outside the servo's stored position limits (registers 9 and 11).
    Enabling torque there makes the servo jump to the limit, so the caller must refuse."""
    bad = []
    for i in ids:
        lo, hi, p = arm.r2(i, 9), arm.r2(i, 11), sm(arm.r2(i, 56), 15)
        if hi > lo and not (lo - margin <= p <= hi + margin):
            bad.append((i, NAMES[i - 1], p, lo, hi))
    return bad


def ids_from(s):
    return [int(x) for x in s.split(",")]


# ------------------------------------------------------------------------------------------- subcommands
def cmd_ports(a):
    try:
        from serial.tools import list_ports
        for p in list_ports.comports():
            print(f"{p.device:30s} {p.description}")
    except ImportError:
        print("\n".join(glob.glob("/dev/tty.usb*") + glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*")))
    print("\nTip: unplug one arm's USB cable, run again, and see which port disappears.")


def cmd_scan(a):
    for label, port in (("follower", a.follower), ("leader", a.leader)):
        if not port:
            continue
        arm = Arm(port, [], a.baud)
        print(f"== {label} on {port}")
        for i in range(1, 7):
            model, c, e = arm.pkt.ping(arm.port, i)
            if c != scs.COMM_SUCCESS:
                print(f"  id {i}: no answer"); continue
            try:
                print(f"  id {i} ({NAMES[i - 1]:13s}): model {model}, mode {arm.r1(i, A_MODE)}, torque {arm.r1(i, A_TORQUE)}, "
                      f"pos {sm(arm.r2(i, 56), 15)}, {arm.r1(i, 62) * 0.1:.1f} V, {arm.r1(i, 63)} C, "
                      f"torque limit {arm.r2(i, A_TLIM) / 10:.0f} %, position limits {arm.r2(i, 9)}..{arm.r2(i, 11)}")
            except IOError as err:
                print(f"  id {i}: {err}")
        arm.close()


def cmd_rate(a):
    fol = Arm(a.follower, ids_from(a.ids), a.baud)
    lead = Arm(a.leader, ids_from(a.ids), a.baud) if a.leader else None
    for label, fn in (("follower full block (15 B x 6)", fol.read_block),
                      ("follower position only", fol.read_pos),
                      ("leader position only", lead.read_pos if lead else None),
                      ("teleop cycle: leader pos + follower block", (lambda: (lead.read_pos(), fol.read_block())) if lead else None)):
        if fn is None:
            continue
        n, bad, t0 = 0, 0, time.perf_counter()
        dts = []
        while time.perf_counter() - t0 < a.seconds:
            t1 = time.perf_counter()
            r = fn()
            dts.append(time.perf_counter() - t1)
            bad += (r is None) or (isinstance(r, tuple) and any(x is None for x in r))
            n += 1
        dts = np.array(dts) * 1e3
        print(f"{label:45s}: {n / a.seconds:7.1f} Hz, median {np.median(dts):.2f} ms, 99th pct {np.percentile(dts, 99):.2f} ms, "
              f"failed reads {bad}/{n}")
    fol.close()
    if lead:
        lead.close()


def cmd_regs(a):
    arms = [("F", Arm(a.follower, ids_from(a.ids), a.baud))] + ([("L", Arm(a.leader, ids_from(a.ids), a.baud))] if a.leader else [])
    for _, arm in arms:
        for i in arm.ids:
            if arm.r1(i, A_TORQUE):
                print(f"note: {arm.name} id {i} has torque ON (left unchanged)")
    for lab, arm in arms:
        print(f"{lab} position limits (counts): " + ", ".join(f"{i}:{arm.r2(i, 9)}..{arm.r2(i, 11)} now {sm(arm.r2(i, 56), 15)}" for i in arm.ids))
    print("Ctrl-C to stop. Columns per motor: position (deg), speed (raw), duty (%), voltage (V), temperature (C), current (mA)")
    try:
        while True:
            lines = []
            for lab, arm in arms:
                b = arm.read_block()
                if b is None:
                    lines.append(f"{lab}: read failed"); continue
                lines.append(lab + ": " + " | ".join(
                    f"{b[0, k] * 360 / 4096:6.1f} {b[1, k]:5d} {b[2, k] / 10:5.1f} {b[3, k] / 10:4.1f} {b[4, k]:2d} {b[5, k] * 6.5:6.0f}"
                    for k in range(len(arm.ids))))
            print("\n".join(lines) + "\n", flush=True)
            time.sleep(0.25)
    except KeyboardInterrupt:
        pass
    for _, arm in arms:
        arm.close()


def cmd_stall(a):
    """Block one joint, command a small position offset with a capped duty, and regress v = duty*Vbus on i
    at zero speed: R = slope (an intercept absorbs the H-bridge drop)."""
    arm = Arm(a.follower, ids_from(a.ids), a.baud)
    os.makedirs(a.out, exist_ok=True)
    levels = [float(x) for x in a.levels.split(",")]
    results = {}
    for jid in ids_from(a.joints):
        if arm.r1(jid, A_MODE) != 0:
            print(f"id {jid}: operating mode is not 0 (position); skipped"); continue
        name = NAMES[jid - 1]
        input(f"\n== Joint {jid} ({name}). Rest the arm in a stable pose, then hold this joint's link firmly "
              f"(or press it against a hard stop). It will push with at most {max(levels):.0f} % duty. Enter to start, Ctrl-C to abort.")
        tl0, p0 = arm.r2(jid, A_TLIM), sm(arm.r2(jid, 56), 15)
        lo, hi = arm.r2(jid, 9), arm.r2(jid, 11)
        signs = [sg for sg in (+1, -1) if lo + 20 <= p0 + sg * a.offset <= hi - 20] if hi > lo else [+1, -1]
        print(f"   position {p0}, limits {lo}..{hi}; directions tested: {signs}")
        if hi > lo and not (lo <= p0 <= hi):
            print(f"   the joint is outside its stored limits ({p0} not in {lo}..{hi}); enabling torque would make it jump. "
                  "Move it into range by hand and retry"); continue
        if not signs:
            print("   the joint is too close to both limits for the offset; move it towards mid-range and retry"); continue
        rows = []
        try:
            arm.w2(jid, A_TLIM, int(10 * levels[0])); arm.w2(jid, A_GOAL, p0); arm.w1(jid, A_TORQUE, 1)
            for lev in levels:
                arm.w2(jid, A_TLIM, int(10 * lev))
                for sgn in signs:
                    arm.w2(jid, A_GOAL, int(np.clip(p0 + sgn * a.offset, 0, 4095)))
                    t0 = time.perf_counter()
                    while time.perf_counter() - t0 < a.settle + a.hold:
                        b = arm.read_block()
                        if b is None:
                            continue
                        k = arm.ids.index(jid)
                        if time.perf_counter() - t0 > a.settle:
                            rows.append([lev, sgn, b[0, k] - p0, b[1, k], b[2, k] * DUTY, b[3, k] * VOLT_V, b[5, k] * CUR_A, b[4, k]])
                    arm.w2(jid, A_GOAL, p0); time.sleep(0.3)
        finally:
            arm.w2(jid, A_GOAL, sm(arm.r2(jid, 56), 15)); arm.w2(jid, A_TLIM, tl0); arm.w1(jid, A_TORQUE, 0)
        R_ = np.array(rows, float)
        if len(R_) == 0:
            print("no samples"); continue
        moved = np.abs(R_[:, 2]).max()
        # The servo's current register reads the SUPPLY current, i.e. duty x motor current (found on the first
        # SO-101 tests: i_meas grows with duty^2). At stall: i_meas = d * (d*Vbus - drop) / R.
        d_, V_, i_ = np.abs(R_[:, 4]), R_[:, 5], np.abs(R_[:, 6])
        sat = (np.abs(R_[:, 3]) <= 5) & np.isclose(d_, R_[:, 0] / 100, atol=1.5e-3)   # still and at the duty cap
        d_, V_, i_ = d_[sat], V_[sat], i_[sat]
        res = dict(joint=jid, name=name, n=int(sat.sum()), max_motion_counts=float(moved))
        if sat.sum() > 50 and i_.max() > 0.03:
            X = (d_ * d_ * V_)[:, None]
            c, *_ = np.linalg.lstsq(X, i_, rcond=None)
            r2 = 1 - np.sum((i_ - X @ c) ** 2) / np.sum((i_ - i_.mean()) ** 2)
            per = {f"{lv:.2f}": float(np.mean(V_[np.isclose(d_, lv)]) / (np.mean(i_[np.isclose(d_, lv)]) / lv ** 2))
                   for lv in np.unique(np.round(d_, 3))}
            res.update(R_ohm=float(1 / c[0]), r2=float(r2), R_per_level=per)
            print(f"   R = {1 / c[0]:.2f} ohm (R^2 {r2:.3f}); per duty level: "
                  + ", ".join(f"{k}: {v:.2f}" for k, v in per.items()) + f"; max motion {moved:.0f} counts")
        else:
            print(f"   not enough samples at the duty cap (max motion {moved:.0f} counts): was the joint held?")
        if moved > 60:
            print("   warning: the joint moved by more than 60 counts (5 deg); hold it more firmly")
        results[name] = res
        np.save(os.path.join(a.out, f"stall_{jid}_{name}.npy"), R_)
    json.dump(results, open(os.path.join(a.out, "stall_results.json"), "w"), indent=1)
    print(f"\nsaved to {a.out}/stall_results.json and stall_*.npy (columns: level %, sign, motion counts, speed, duty, V, A, temp)")
    arm.close()


def cmd_dirtest(a):
    """Free motion of one joint (default: wrist roll, no gravity load) to read the sign conventions of the
    speed, duty (load) and current registers. Logs raw unsigned register words."""
    arm = Arm(a.follower, ids_from(a.ids), a.baud)
    jid = a.joint; k = arm.ids.index(jid)
    if arm.r1(jid, A_MODE) != 0:
        sys.exit("operating mode is not 0; aborting")
    input(f"Joint {jid} ({NAMES[jid - 1]}) will turn {a.amp * 360 / 4096:.0f} deg each way twice at <= {a.cap:.0f} % duty. "
          "Rest the arm stably and keep the joint free to move. Enter to start.")
    if out_of_range(arm, [jid]):
        sys.exit(f"joint {jid} is outside its stored position limits; move it into range by hand first")
    tl0, p0 = arm.r2(jid, A_TLIM), sm(arm.r2(jid, 56), 15)
    rows = []
    try:
        arm.w2(jid, A_TLIM, int(10 * a.cap)); arm.w2(jid, A_GOAL, p0); arm.w1(jid, A_TORQUE, 1)
        for tgt in (p0 + a.amp, p0 - a.amp, p0 + a.amp, p0 - a.amp, p0):
            arm.w2(jid, A_GOAL, int(np.clip(tgt, 0, 4095)))
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < 1.2:
                r = arm.read_raw()
                if r is not None:
                    rows.append([time.perf_counter(), tgt - p0, *r[:, k]])
    finally:
        arm.w2(jid, A_GOAL, sm(arm.r2(jid, 56), 15)); arm.w2(jid, A_TLIM, tl0); arm.w1(jid, A_TORQUE, 0)
    A_ = np.array(rows, float)
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, f"dirtest_{jid}.npy"), A_)
    pos, spd, load, cur = A_[:, 2], A_[:, 3], A_[:, 4].astype(int), A_[:, 5].astype(int)
    dpos = np.gradient(pos)
    print("raw bits set (fraction of samples):  load bit10 %.2f bit15 %.2f | speed bit15 %.2f | current bit15 %.2f"
          % (np.mean(load & 1024 > 0), np.mean(load & 32768 > 0), np.mean(spd.astype(int) & 32768 > 0), np.mean(cur & 32768 > 0)))
    for sgn, lab in ((1, "moving +"), (-1, "moving -")):
        m = (np.sign(dpos) == sgn) & (np.abs(dpos) > 0)
        if m.any():
            print(f"{lab}: n={m.sum()}, load raw values (hex) {sorted(set(hex(x) for x in load[m]))[:6]}, "
                  f"current raw {sorted(set(cur[m]))[:6]}...")
    print(f"saved {a.out}/dirtest_{jid}.npy (columns: time, target offset, raw pos, raw speed, raw load, raw current)")
    arm.close()


def multisine(rng, T, fmin, fmax, ncomp):
    """unit-peak random-phase multisine with amplitudes ~ 1/f (similar velocity content per component)"""
    f = np.exp(rng.uniform(np.log(fmin), np.log(fmax), ncomp))
    ph = rng.uniform(0, 2 * np.pi, ncomp)
    amp = 1.0 / f
    tt = np.linspace(0, T, int(T * 200) + 1)
    y = (amp[None] * np.sin(2 * np.pi * f[None] * tt[:, None] + ph[None])).sum(1)
    sc = 1.0 / np.abs(y).max()
    return lambda t: sc * (amp * np.sin(2 * np.pi * f * t + ph)).sum(), \
        lambda t: sc * (amp * 2 * np.pi * f * np.cos(2 * np.pi * f * t + ph)).sum(), f


def cmd_excite(a):
    """Follower alone tracks a programmed random multisine around its START pose, inside the stored limits,
    with its own position controller; logs position, speed, duty, voltage, current, temperature and the goal."""
    ids = ids_from(a.ids)
    jn = ids_from(a.joints)
    fol = Arm(a.follower, ids, a.baud)
    for i in ids:
        if fol.r1(i, A_MODE) != 0:
            sys.exit(f"id {i}: operating mode is not 0 (position); not changed, aborting")
    bad = out_of_range(fol, ids)
    if bad:
        for i, nm, p, lo, hi in bad:
            print(f"   id {i} {nm}: position {p}, allowed {lo}..{hi}")
        sys.exit("Joints outside their stored limits (listed above): move them into range by hand first.")
    P0 = fol.read_pos().astype(float)
    lo = np.array([fol.r2(i, 9) for i in ids], float); hi = np.array([fol.r2(i, 11) for i in ids], float)
    lo = np.where(hi > lo, lo, 0.0); hi = np.where(hi > lo, hi, 4095.0)
    room = np.maximum(0.0, np.minimum(P0 - lo, hi - P0) - a.margin)          # counts available around the start pose
    A = np.array([a.amp * a.max_amp_deg * 4096 / 360 if i in jn else 0.0 for i in ids])
    A = np.minimum(A, room)
    rng = np.random.default_rng(a.seed)
    sig = [multisine(rng, a.seconds, a.fmin, a.fmax, a.ncomp) for _ in ids]
    # speed limit: scale each joint so that its peak goal speed stays below max_speed
    tt = np.linspace(0, a.seconds, int(a.seconds * 100) + 1)
    for k in range(len(ids)):
        vpk = A[k] * max(abs(sig[k][1](t)) for t in tt)
        if vpk > a.max_speed:
            A[k] *= a.max_speed / vpk
    print("start pose (counts):", P0.astype(int).tolist())
    print("amplitude per joint (deg):", np.round(A * 360 / 4096, 1).tolist(), "  limits respected with margin", a.margin, "counts")
    for k, i in enumerate(ids):
        if i in jn and A[k] < 20:
            print(f"   note: joint {i} ({NAMES[i - 1]}) has little room around its start pose ({A[k]:.0f} counts)")
    input("Clear the space around the follower and keep a hand on its power switch. Enter to start, Ctrl-C to stop at any time.")
    os.makedirs(a.out, exist_ok=True)
    tl0 = [fol.r2(i, A_TLIM) for i in ids]
    for i in ids:
        fol.w2(i, A_TLIM, int(10 * a.torque_limit))
    fol.write_goals(P0)
    for i in ids:
        fol.w1(i, A_TORQUE, 1)
    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("flag", True))
    Ttot = a.seconds + 2 * a.ramp
    N = int(Ttot * 2000) + 10
    T = np.zeros(N); G = np.zeros((N, len(ids)), np.int32); B = np.zeros((N, 6, len(ids)), np.int32)
    RAW = np.zeros((N, 2, len(ids)), np.int32); n, fails = 0, 0
    smooth = lambda x: 0.0 if x <= 0 else (1.0 if x >= 1 else x * x * (3 - 2 * x))
    print(f"running {a.seconds:.0f} s (+{a.ramp:.0f} s ramps), saving to {a.out}/{a.tag}.npz")
    t0 = time.perf_counter()
    try:
        while not stop["flag"] and n < N:
            t = time.perf_counter() - t0
            if t > Ttot:
                break
            te = min(max(t - a.ramp, 0.0), a.seconds)                    # trajectory time
            w = smooth(t / a.ramp) * smooth((Ttot - t) / a.ramp)          # fade in and out
            goal = P0 + w * A * np.array([sg[0](te) for sg in sig])
            goal = np.clip(goal, lo + a.margin, hi - a.margin)
            fol.write_goals(goal)
            b = fol.read_block()
            if b is None:
                fails += 1; continue
            T[n], G[n], B[n] = t, goal, b
            RAW[n] = [[fol.gsr.getData(i, a_, 2) for i in ids] for a_ in (60, 69)]
            n += 1
    finally:
        hold = fol.read_pos()
        if hold is not None:
            fol.write_goals(hold)
        for i, tl in zip(ids, tl0):
            fol.w2(i, A_TLIM, tl)
        np.savez_compressed(os.path.join(a.out, f"{a.tag}.npz"), t=T[:n], goal=G[:n], pos=B[:n, 0], speed=B[:n, 1],
                            duty_signed_raw=B[:n, 2], volt_raw=B[:n, 3], temp=B[:n, 4], cur_raw=B[:n, 5],
                            load_word=RAW[:n, 0], cur_word=RAW[:n, 1], ids=np.array(ids), P0=P0, A=A, lo=lo, hi=hi,
                            units=json.dumps(dict(pos="counts (4096/rev, output shaft)", duty="0.1 %, + = towards increasing position",
                                                  volt="0.1 V", cur="6.5 mA SUPPLY current (= |duty| x motor current)",
                                                  speed="counts/s", temp="deg C")))
        dt = np.diff(T[:n]) * 1e3 if n > 1 else np.array([0.0])
        meta = dict(tag=a.tag, samples=n, seconds=float(T[n - 1]) if n else 0.0, rate_hz=float(n / T[n - 1]) if n > 1 else 0.0,
                    dt_median_ms=float(np.median(dt)), dt_p99_ms=float(np.percentile(dt, 99)), failed_cycles=fails,
                    seed=a.seed, fmin=a.fmin, fmax=a.fmax, ncomp=a.ncomp, amp=a.amp, max_amp_deg=a.max_amp_deg,
                    max_speed=a.max_speed, torque_limit=a.torque_limit, joints=jn,
                    peak_duty_pct=[float(x) for x in np.abs(B[:n, 2]).max(0) / 10] if n else [],
                    max_temp=[int(x) for x in B[:n, 4].max(0)] if n else [])
        json.dump(meta, open(os.path.join(a.out, f"{a.tag}_meta.json"), "w"), indent=1)
        print(json.dumps(meta, indent=1))
        input("Torque is still ON and holding the follower. Support the arm (or put it down), then press Enter to release.")
        for i in ids:
            fol.w1(i, A_TORQUE, 0)
        fol.close()


def cmd_pose(a):
    """Live guide for setting the start pose by hand (torque stays OFF): for every joint it shows the
    current position, the target (middle of its stored range) and how far to go."""
    ids = ids_from(a.ids)
    arm = Arm(a.follower, ids, a.baud)
    lo = np.array([arm.r2(i, 9) for i in ids], float); hi = np.array([arm.r2(i, 11) for i in ids], float)
    full = hi <= lo
    tgt = np.where(full, np.nan, 0.5 * (lo + hi))
    try:
        while True:
            p = arm.read_pos()
            if p is None:
                continue
            lines, ok_all = [], True
            for k, i in enumerate(ids):
                if i == 6 or full[k] or (i == 5):
                    lines.append(f"  joint {i}: now {p[k]:5d}   (any position is fine)"); continue
                d = tgt[k] - p[k]
                ok = abs(d) <= a.tol
                ok_all &= ok
                hint = "OK" if ok else (f"turn so the number goes UP   ({abs(d):4.0f} to go)" if d > 0
                                        else f"turn so the number goes DOWN ({abs(d):4.0f} to go)")
                lines.append(f"  joint {i}: now {p[k]:5d}   target {tgt[k]:5.0f}   {hint}")
            sys.stdout.write("\033[2J\033[H" + "Move the joints BY HAND (torque is off). Ctrl-C when all say OK.\n\n"
                             + "\n".join(lines) + ("\n\n  ALL OK: support the arm and press Ctrl-C" if ok_all else "") + "\n")
            sys.stdout.flush()
            time.sleep(0.3)
    except KeyboardInterrupt:
        pass
    arm.close()


def load_cal(path):
    if not path:
        return None
    c = json.load(open(path))
    return {k: (v["range_min"], v["range_max"], v.get("drive_mode", 0)) for k, v in c.items()}


def cmd_record(a):
    ids = ids_from(a.ids)
    fol, lead = Arm(a.follower, ids, a.baud), Arm(a.leader, ids, a.baud)
    for i in ids:
        if fol.r1(i, A_MODE) != 0:
            sys.exit(f"follower id {i}: operating mode is not 0 (position); not changed, aborting")
    bad = out_of_range(fol, ids)
    if bad:
        print("These follower joints are OUTSIDE their stored position limits. Enabling torque would make them jump to the limit:")
        for i, nm, p, lo, hi in bad:
            print(f"   id {i} {nm}: position {p}, allowed {lo}..{hi}")
        sys.exit("Move them into range by hand (torque is off), check with `regs`, and start again.")
    cl, cf = load_cal(a.leader_cal), load_cal(a.follower_cal)
    L0, F0 = lead.read_pos(), fol.read_pos()
    if cl and cf:
        lo_l = np.array([cl[NAMES[i - 1]][0] for i in ids]); hi_l = np.array([cl[NAMES[i - 1]][1] for i in ids])
        lo_f = np.array([cf[NAMES[i - 1]][0] for i in ids]); hi_f = np.array([cf[NAMES[i - 1]][1] for i in ids])
        inv = np.array([cl[NAMES[i - 1]][2] != cf[NAMES[i - 1]][2] for i in ids])
        def mapping(L):
            u = (L - lo_l) / (hi_l - lo_l)
            u = np.where(inv, 1 - u, u)
            return lo_f + np.clip(u, 0, 1) * (hi_f - lo_f)
        print("mapping: LeRobot calibration files (range to range)")
    else:
        input("No calibration files given: put BOTH arms in the same pose (e.g. rest pose), then press Enter.")
        L0, F0 = lead.read_pos(), fol.read_pos()
        mapping = lambda L: F0 + (L - L0)
        print("mapping: relative to the common start pose")
    os.makedirs(a.out, exist_ok=True)
    tl0 = [fol.r2(i, A_TLIM) for i in ids]
    if a.torque_limit is not None:
        for i in ids:
            fol.w2(i, A_TLIM, int(10 * a.torque_limit))
    # start: hold where it is, then ramp towards the leader over 2 s
    F = fol.read_pos().astype(float)
    fol.write_goals(F)
    for i in ids:
        fol.w1(i, A_TORQUE, 1)
    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("flag", True))
    N = int(a.seconds * 2000) + 10          # room for up to 2 kHz
    T = np.zeros(N); LP = np.zeros((N, len(ids)), np.int32); G = np.zeros((N, len(ids)), np.int32)
    B = np.zeros((N, 6, len(ids)), np.int32); RAW = np.zeros((N, 2, len(ids)), np.int32); n, fails = 0, 0
    print(f"recording up to {a.seconds:.0f} s to {a.out}; move the leader; Ctrl-C to stop early")
    t0 = time.perf_counter(); goal = F.copy()
    try:
        while not stop["flag"] and time.perf_counter() - t0 < a.seconds and n < N:
            t = time.perf_counter() - t0
            L = lead.read_pos()
            if L is None:
                fails += 1; continue
            target = mapping(L.astype(float))
            ramp = min(1.0, t / 2.0)
            target = F + ramp * (target - F)
            goal = goal + np.clip(target - goal, -a.max_step, a.max_step)
            fol.write_goals(goal)
            b = fol.read_block()
            if b is None:
                fails += 1; continue
            T[n], LP[n], G[n], B[n] = t, L, goal, b
            RAW[n] = [[fol.gsr.getData(i, a_, 2) for i in ids] for a_ in (60, 69)]
            n += 1
            if a.hz:
                while time.perf_counter() - t0 < t + 1.0 / a.hz:
                    pass
    finally:
        hold = fol.read_pos()
        if hold is not None:
            fol.write_goals(hold)
        for i, tl in zip(ids, tl0):
            fol.w2(i, A_TLIM, tl)
        np.savez_compressed(os.path.join(a.out, "teleop.npz"), t=T[:n], leader_pos=LP[:n], goal=G[:n], pos=B[:n, 0], speed=B[:n, 1],
                            duty_raw=B[:n, 2], volt_raw=B[:n, 3], temp=B[:n, 4], cur_raw=B[:n, 5], ids=np.array(ids),
                            load_word=RAW[:n, 0], cur_word=RAW[:n, 1],
                            units=json.dumps(dict(pos="counts (4096/rev, output shaft)", duty="0.1 %", volt="0.1 V", cur="6.5 mA",
                                                  speed="raw register", temp="deg C")))
        dt = np.diff(T[:n]) * 1e3 if n > 1 else np.array([0.0])
        meta = dict(samples=n, seconds=float(T[n - 1]) if n else 0, rate_hz=float(n / T[n - 1]) if n > 1 else 0,
                    dt_median_ms=float(np.median(dt)), dt_p99_ms=float(np.percentile(dt, 99)), failed_cycles=fails,
                    mapping="calibration" if (cl and cf) else "relative", torque_limit_percent=a.torque_limit)
        json.dump(meta, open(os.path.join(a.out, "teleop_meta.json"), "w"), indent=1)
        print(json.dumps(meta, indent=1))
        input("Torque is still ON and holding the follower. Support the arm (or put it in its rest pose), then press Enter to release.")
        for i in ids:
            fol.w1(i, A_TORQUE, 0)
        fol.close(); lead.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    def common(p, leader=True):
        p.add_argument("--follower", required=True, help="serial port of the follower, e.g. /dev/tty.usbmodem58760431541")
        if leader:
            p.add_argument("--leader", help="serial port of the leader")
        p.add_argument("--ids", default="1,2,3,4,5,6")
        p.add_argument("--baud", type=int, default=1_000_000)
    sub.add_parser("ports")
    p = sub.add_parser("scan"); common(p)
    p = sub.add_parser("rate"); common(p); p.add_argument("--seconds", type=float, default=5.0)
    p = sub.add_parser("regs"); common(p)
    p = sub.add_parser("stall"); common(p, leader=False)
    p.add_argument("--joints", default="1,2,3,4,5,6", help="joints to test, one at a time")
    p.add_argument("--levels", default="5,10,15,20", help="duty caps in %% (torque limit register)")
    p.add_argument("--offset", type=int, default=150, help="commanded position offset in counts (150 = 13 deg)")
    p.add_argument("--settle", type=float, default=0.5); p.add_argument("--hold", type=float, default=1.5)
    p.add_argument("--out", default="so101_data")
    p = sub.add_parser("dirtest"); common(p, leader=False)
    p.add_argument("--joint", type=int, default=5); p.add_argument("--amp", type=int, default=300)
    p.add_argument("--cap", type=float, default=30.0); p.add_argument("--out", default="so101_data")
    p = sub.add_parser("pose"); common(p, leader=False)
    p.add_argument("--tol", type=float, default=150.0, help="how close to the middle counts as OK (counts)")
    p = sub.add_parser("excite"); common(p, leader=False)
    p.add_argument("--joints", default="1,2,3,4,5", help="joints that move (others hold)")
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--fmin", type=float, default=0.1); p.add_argument("--fmax", type=float, default=1.0)
    p.add_argument("--ncomp", type=int, default=6, help="sine components per joint")
    p.add_argument("--amp", type=float, default=0.5, help="fraction of --max-amp-deg")
    p.add_argument("--max-amp-deg", type=float, default=40.0, help="largest swing around the start pose (deg)")
    p.add_argument("--max-speed", type=float, default=1200.0, help="peak goal speed per joint (counts/s; 1200 = 105 deg/s)")
    p.add_argument("--margin", type=float, default=60.0, help="distance kept from the stored limits (counts)")
    p.add_argument("--torque-limit", type=float, default=60.0, help="duty cap in %% during the run")
    p.add_argument("--ramp", type=float, default=3.0, help="fade-in/out time (s)")
    p.add_argument("--seed", type=int, default=1); p.add_argument("--tag", default="excite_s1")
    p.add_argument("--out", default="so101_data")
    p = sub.add_parser("record"); common(p)
    p.add_argument("--leader-cal", help="LeRobot leader calibration JSON (optional)")
    p.add_argument("--follower-cal", help="LeRobot follower calibration JSON (optional)")
    p.add_argument("--seconds", type=float, default=120.0)
    p.add_argument("--hz", type=float, default=0.0, help="fixed rate; 0 = as fast as possible")
    p.add_argument("--max-step", type=float, default=40.0, help="max goal change per cycle in counts")
    p.add_argument("--torque-limit", type=float, default=None, help="optional duty cap in %% during recording")
    p.add_argument("--out", default="so101_data")
    a = ap.parse_args()
    if a.cmd == "record" and not a.leader:
        ap.error("record needs --leader")
    {"ports": cmd_ports, "scan": cmd_scan, "rate": cmd_rate, "regs": cmd_regs, "stall": cmd_stall, "dirtest": cmd_dirtest,
     "excite": cmd_excite, "pose": cmd_pose, "record": cmd_record}[a.cmd](a)


if __name__ == "__main__":
    main()
