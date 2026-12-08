"""큐브 5개 옮기기 메인.

  python run.py                     # 본 실행 (5개)
  python run.py --one red           # 큐브 1개만 (정확도 테스트)
  python run.py --hover             # 집지 않고 각 큐브 바로 위에 멈춰서 위치 확인
  python run.py --plan-only [--image a.jpg]   # 로봇 없이 검출 + IK 계획만 출력
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from detect import COLOR_ORDER, detect, detect_pixels, draw, load_colors
from kinematics import ARM_JOINTS, SO101Kinematics

HERE = Path(__file__).resolve().parent


class ReachError(Exception):
    pass


# ---------------------------------------------------------------- 이동
class Mover:
    def __init__(self, robot, kin: SO101Kinematics, cfg):
        self.robot, self.kin, self.cfg = robot, kin, cfg
        self.m = cfg["motion"]
        self.max_tilt = cfg["kinematics"].get("max_tilt_deg", 40)            # 집기/놓기 근처
        self.max_tilt_air = cfg["kinematics"].get("max_tilt_transit_deg", 70)  # 공중 이동
        self.q = kin.motor_to_q(robot.read()) if robot else np.zeros(5)

    def ik(self, x, y, z, yaw=None, seed=None):
        fine = z <= self.m["z_approach"] + 1e-3
        r = self.kin.ik_down(x, y, z, yaw, q_seed=self.q if seed is None else seed,
                             max_tilt_deg=self.max_tilt if fine else self.max_tilt_air)
        if not r.ok:
            raise ReachError(r.msg)
        if r.msg and fine:
            print("   ", r.msg)
        return r.q

    def goto_q(self, q, grip=None, tol=None, settle=0.0):
        goal = self.kin.q_to_motor(q)
        if grip is not None:
            goal["gripper"] = grip
        self.robot.move(goal, tol=tol or self.m["tol_transit"], timeout=self.m["move_timeout"],
                        settle=settle, joints=ARM_JOINTS)
        self.q = np.asarray(q)

    def goto_motor(self, motor: dict, tol=None):
        self.robot.move(motor, tol=tol or self.m["tol_transit"], timeout=self.m["move_timeout"] + 2,
                        joints=[k for k in motor if k != "gripper"])
        self.q = self.kin.motor_to_q(self.robot.read())

    def linear(self, p0, p1, yaw, steps, tol_end, grip=None):
        """Cartesian 직선 (수직 하강/상승용). 중간점은 느슨하게, 끝점은 tol_end."""
        qs, seed = [], self.q
        for i in range(1, steps + 1):
            p = np.asarray(p0) + (np.asarray(p1) - np.asarray(p0)) * i / steps
            seed = self.ik(*p, yaw=yaw, seed=seed)
            qs.append(seed)
        for i, q in enumerate(qs):
            last = i == len(qs) - 1
            self.goto_q(q, grip=grip, tol=tol_end if last else max(self.m["tol_transit"], 8.0))


# ---------------------------------------------------------------- 로그
class TrialLog:
    FIELDS = ["run_id", "time", "color", "x", "y", "yaw", "attempt", "success", "elapsed_s", "note"]

    def __init__(self, path):
        self.path = HERE / path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists()
        self.f = open(self.path, "a", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=self.FIELDS)
        if new:
            self.w.writeheader()
        self.run_id = time.strftime("%m%d_%H%M%S")

    def log(self, **kw):
        kw.setdefault("time", time.strftime("%H:%M:%S"))
        self.w.writerow({"run_id": self.run_id, **kw})
        self.f.flush()


# ---------------------------------------------------------------- 메인 로직
def shoot(cam, H, ccfg, cfg, tag, img=None):
    img = cam.read() if img is None else img
    dets = detect(img, H, ccfg)
    if cfg["logging"].get("save_images"):
        d = HERE / "logs" / "img"
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / f"{tag}.jpg"), draw(img, detect_pixels(img, ccfg), ccfg.get("roi"), dets))
    return dets


def plan_pick(mv: Mover, x, y, yaw):
    """집기에 필요한 자세를 미리 계산 (실패 시 ReachError)."""
    m = mv.m
    q_carry = mv.ik(x, y, m["z_carry"], yaw)
    q_grasp = mv.ik(x, y, m["z_grasp"], yaw, seed=q_carry)
    return q_carry, q_grasp


def pick(mv: Mover, x, y, yaw, hover=False):
    m = mv.m
    q_carry, _ = plan_pick(mv, x, y, yaw)
    mv.goto_q(q_carry, grip=m["gripper_open"])                         # 큐브 위 (손목 회전 동시에)
    z_top = m["z_carry"]
    if not m.get("skip_approach"):
        mv.linear((x, y, m["z_carry"]), (x, y, m["z_approach"]), yaw, 2, m["tol_transit"])
        z_top = m["z_approach"]
    if hover:
        mv.linear((x, y, z_top), (x, y, m["z_grasp"] + 0.01), yaw, 2, m["tol_fine"])
        time.sleep(1.5)
        mv.linear((x, y, m["z_grasp"] + 0.01), (x, y, m["z_carry"]), yaw, 1, m["tol_transit"])
        return True, 0.0
    mv.linear((x, y, z_top), (x, y, m["z_grasp"]), yaw, 3 if z_top > 0.08 else 2, m["tol_fine"])
    g = mv.robot.gripper(m["gripper_close"], wait=m["gripper_close_wait"])
    ok = g > m["grasp_min"]
    mv.linear((x, y, m["z_grasp"]), (x, y, m["z_carry"]), yaw, 2, m["tol_transit"],
              grip=m["gripper_close"])
    if ok:   # 들어올린 뒤 다시 확인 (미끄러짐)
        g2 = mv.robot.read()["gripper"]
        ok = g2 > m["grasp_min"]
        g = min(g, g2)
    return ok, g


def place(mv: Mover, slot):
    m = mv.m
    x, y = slot
    yaw = mv.cfg.get("place_yaw")
    mv.goto_q(mv.ik(x, y, m["z_carry"], yaw))
    mv.linear((x, y, m["z_carry"]), (x, y, m["z_release"]), yaw, 2, m["tol_transit"])
    mv.robot.gripper(m["gripper_open"], wait=m["gripper_open_wait"])
    mv.linear((x, y, m["z_release"]), (x, y, m["z_carry"]), yaw, 1, m["tol_transit"])


def order_nearest(dets, start_xy):
    """현재 위치에서 가까운 순(탐욕)."""
    left, cur, out = dict(dets), start_xy, []
    while left:
        c = min(left, key=lambda k: math.hypot(left[k][0] - cur[0], left[k][1] - cur[1]))
        out.append(c)
        cur = left.pop(c)[:2]
    return out


def plan_only(cfg, kin, H, ccfg, image):
    if image:
        img = cv2.imread(image)
    else:
        from camera import Camera
        cam = Camera(cfg["camera"]["index"], cfg["camera"]["width"], cfg["camera"]["height"])
        img = cam.read()
        cam.release()
    dets = detect(img, H, ccfg)
    mv = Mover(None, kin, cfg)
    m = cfg["motion"]
    for c in order_nearest(dets, (0.2, 0.0)):
        x, y, yaw = dets[c]
        x, y = x + m["dx"], y + m["dy"]
        try:
            qc, qg = plan_pick(mv, x, y, yaw)
            print(f"{c:7s} ({x:.3f},{y:.3f}) yaw={yaw:5.1f}  grasp motor: "
                  + " ".join(f"{v:6.1f}" for v in kin.q_to_motor(qg).values()))
        except ReachError as e:
            print(f"{c:7s} ({x:.3f},{y:.3f}) {e}")
    print("미검출:", [c for c in COLOR_ORDER if c not in dets])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", metavar="COLOR")
    ap.add_argument("--hover", action="store_true")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--image")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(HERE / "config.yaml"))
    kin = SO101Kinematics.from_config(cfg)
    H = np.load(HERE / "H.npy")
    ccfg = load_colors()
    m = cfg["motion"]
    if args.plan_only:
        return plan_only(cfg, kin, H, ccfg, args.image)

    from camera import Camera
    from robot_io import Robot
    cam = Camera(cfg["camera"]["index"], cfg["camera"]["width"], cfg["camera"]["height"],
                 exposure=cfg["camera"].get("exposure"))
    robot = Robot(cfg["robot"]["port"], cfg["robot"]["id"])
    log = TrialLog(cfg["logging"]["trials_csv"])
    robot.set_motion_params(acceleration=m.get("acceleration"), velocity=m.get("velocity"))
    robot.torque(True)
    mv = Mover(robot, kin, cfg)
    home = cfg["home_pose"]
    slots = [tuple(s) for s in cfg["place_slots"]]
    n_target = 1 if args.one else 5

    try:
        mv.goto_motor(home)
        input(">>> Enter 를 누르면 시작 (타이머 시작)")
        t0 = time.perf_counter()
        dets = shoot(cam, H, ccfg, cfg, f"{log.run_id}_0")
        if args.one:
            dets = {k: v for k, v in dets.items() if k == args.one}
        print(f"[{time.perf_counter() - t0:5.2f}s] 검출: " +
              ", ".join(f"{c}({v[0]:.3f},{v[1]:.3f},{v[2]:.0f}d)" for c, v in dets.items()))
        done, tries, slot_i, shots = [], {c: 0 for c in COLOR_ORDER}, 0, 1
        cur_xy = (0.2, 0.0)
        while len(done) < n_target and slot_i < len(slots):
            todo = {c: v for c, v in dets.items() if c not in done and tries[c] <= m["max_retries"]}
            if not todo:
                if shots > 4:
                    print("더 이상 찾을 큐브 없음")
                    break
                mv.goto_motor(home)                         # 못 찾은 큐브가 있으면 다시 촬영
                dets = shoot(cam, H, ccfg, cfg, f"{log.run_id}_{shots}")
                shots += 1
                if args.one:
                    dets = {k: v for k, v in dets.items() if k == args.one}
                if not {c for c in dets if c not in done and tries[c] <= m["max_retries"]}:
                    print("재촬영해도 남은 큐브 없음")
                    break
                continue
            c = order_nearest(todo, cur_xy)[0]
            x, y, yaw = todo[c]
            x, y = x + m["dx"], y + m["dy"]
            tries[c] += 1
            tc = time.perf_counter()
            try:
                ok, g = pick(mv, x, y, yaw, hover=args.hover)
            except ReachError as e:
                print(f"  {c}: {e}")
                log.log(color=c, x=f"{x:.4f}", y=f"{y:.4f}", yaw=f"{yaw:.1f}", attempt=tries[c],
                        success=0, elapsed_s=0, note="unreachable")
                tries[c] = 99
                continue
            if args.hover:
                done.append(c)
                continue
            if ok:
                place(mv, slots[slot_i])
                slot_i += 1
                done.append(c)
                cur_xy = slots[slot_i - 1]
            dt = time.perf_counter() - tc
            print(f"[{time.perf_counter() - t0:5.2f}s] {c}: {'성공' if ok else '실패'} "
                  f"(그리퍼 {g:.1f}, {dt:.2f}s, 시도 {tries[c]})")
            log.log(color=c, x=f"{x:.4f}", y=f"{y:.4f}", yaw=f"{yaw:.1f}", attempt=tries[c],
                    success=int(ok), elapsed_s=f"{dt:.2f}", note="" if ok else f"grip={g:.1f}")
            if not ok:
                mv.robot.gripper(m["gripper_open"])
                mv.goto_motor(home)                         # 팔 치우고 재촬영
                dets = shoot(cam, H, ccfg, cfg, f"{log.run_id}_{shots}")
                shots += 1
            elif m.get("reshoot_after_place") and len(done) < n_target:
                new = shoot(cam, H, ccfg, cfg, f"{log.run_id}_{shots}")
                shots += 1
                dets.update({k: v for k, v in new.items() if k not in done})
        total = time.perf_counter() - t0
        mv.goto_motor(home)
        print(f"\n===== 완료 {len(done)}/{n_target}  전체 {total:.2f}s =====")
        log.log(color="TOTAL", attempt=sum(min(t, m['max_retries'] + 1) for t in tries.values()),
                success=len(done), elapsed_s=f"{total:.2f}")
    except KeyboardInterrupt:
        print("\n중단")
    finally:
        try:
            input(">>> Enter 를 누르면 토크 OFF 후 종료 (팔이 떨어지니 손으로 받치세요)")
        except (EOFError, KeyboardInterrupt):
            pass
        robot.disconnect()
        cam.release()


if __name__ == "__main__":
    main()
