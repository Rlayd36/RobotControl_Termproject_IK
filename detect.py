"""HSV 색 분할로 큐브 검출 -> 로봇 좌표 (x, y, yaw).

colors.json 형식
{
  "colors": {"red": {"lo": [170,120,70], "hi": [8,255,255]}, ...},   # lo[0] > hi[0] 이면 H 가 0/180 을 감싸는 범위(빨강)
  "roi": [[u,v],[u,v],[u,v],[u,v]],      # 바구니 안쪽 영역 (없으면 전체 화면)
  "min_area": 150, "max_area": 20000     # 픽셀 면적 범위
}

CLI:  python detect.py img.jpg [--show]      # 이미지 하나 검출 결과 출력
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
COLOR_ORDER = ["red", "orange", "yellow", "green", "blue"]
DRAW_BGR = {"red": (0, 0, 255), "orange": (0, 140, 255), "yellow": (0, 230, 255),
            "green": (0, 200, 0), "blue": (255, 80, 0)}


def load_colors(path=HERE / "colors.json") -> dict:
    with open(path) as f:
        return json.load(f)


def save_colors(cfg: dict, path=HERE / "colors.json"):
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)


def color_mask(hsv, lo, hi):
    lo, hi = list(lo), list(hi)
    if lo[0] <= hi[0]:
        return cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    # 빨강처럼 H 가 0/180 경계를 넘는 경우: [lo_h,179] U [0,hi_h]
    m1 = cv2.inRange(hsv, np.array([lo[0], lo[1], lo[2]], np.uint8), np.array([179, hi[1], hi[2]], np.uint8))
    m2 = cv2.inRange(hsv, np.array([0, lo[1], lo[2]], np.uint8), np.array([hi[0], hi[1], hi[2]], np.uint8))
    return m1 | m2


def roi_mask(shape, roi):
    m = np.zeros(shape[:2], np.uint8)
    if roi:
        cv2.fillPoly(m, [np.array(roi, np.int32)], 255)
    else:
        m[:] = 255
    return m


_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def detect_pixels(img, ccfg: dict, colors=None) -> dict:
    """{color: dict(u, v, angle, area, box)}  (angle: 이미지 상 minAreaRect 각도 deg)"""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    rm = roi_mask(img.shape, ccfg.get("roi"))
    amin, amax = ccfg.get("min_area", 150), ccfg.get("max_area", 20000)
    out = {}
    for name in colors or COLOR_ORDER:
        rng = ccfg["colors"].get(name)
        if not rng:
            continue
        m = color_mask(hsv, rng["lo"], rng["hi"]) & rm
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _KERNEL)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _KERNEL)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        for c in cnts:
            a = cv2.contourArea(c)
            if amin <= a <= amax and (best is None or a > best[0]):
                best = (a, c)
        if best is None:
            continue
        a, c = best
        (u, v), (w, h), ang = cv2.minAreaRect(c)
        M = cv2.moments(c)
        if M["m00"] > 0:
            u, v = M["m10"] / M["m00"], M["m01"] / M["m00"]
        box = cv2.boxPoints(((u, v), (w, h), ang))
        out[name] = dict(u=float(u), v=float(v), angle=float(ang), area=float(a),
                         box=box.tolist(), fill=float(a / max(w * h, 1)))
    # 같은 덩어리가 두 색으로 잡히면(예: 빨강/주황) 면적 큰 쪽만 유지
    names = list(out)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            if a in out and b in out:
                d = math.hypot(out[a]["u"] - out[b]["u"], out[a]["v"] - out[b]["v"])
                if d < 0.5 * math.sqrt(min(out[a]["area"], out[b]["area"])):
                    del out[a if out[a]["area"] < out[b]["area"] else b]
    return out


def pix_to_robot(H, u, v):
    p = H @ np.array([u, v, 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


def box_yaw_robot(H, box):
    """minAreaRect 상자의 한 변을 로봇 좌표로 옮겨 큐브 면 방향(deg, [-45,45)) 계산."""
    p0 = pix_to_robot(H, *box[0])
    p1 = pix_to_robot(H, *box[1])
    yaw = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
    return (yaw + 45) % 90 - 45


def detect(img, H, ccfg: dict, colors=None) -> dict:
    """{color: (x, y, yaw_deg)} 로봇 좌표(m)."""
    res = {}
    for name, d in detect_pixels(img, ccfg, colors).items():
        x, y = pix_to_robot(H, d["u"], d["v"])
        res[name] = (x, y, box_yaw_robot(H, d["box"]))
    return res


def draw(img, det_px: dict, roi=None, robot_xy: dict | None = None):
    vis = img.copy()
    if roi:
        cv2.polylines(vis, [np.array(roi, np.int32)], True, (255, 255, 255), 2)
    for name, d in det_px.items():
        col = DRAW_BGR.get(name, (255, 255, 255))
        cv2.drawContours(vis, [np.array(d["box"], np.int32)], 0, col, 2)
        cv2.circle(vis, (int(d["u"]), int(d["v"])), 3, col, -1)
        txt = name
        if robot_xy and name in robot_xy:
            x, y, yaw = robot_xy[name]
            txt += f" ({x * 100:.1f},{y * 100:.1f})cm {yaw:.0f}d"
        cv2.putText(vis, txt, (int(d["u"]) + 8, int(d["v"]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(vis, txt, (int(d["u"]) + 8, int(d["v"]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    return vis


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    ccfg = load_colors()
    img = cv2.imread(sys.argv[1])
    px = detect_pixels(img, ccfg)
    Hp = HERE / "H.npy"
    rob = detect(img, np.load(Hp), ccfg) if Hp.exists() else None
    for n in COLOR_ORDER:
        if n in px:
            s = f"{n:7s} px=({px[n]['u']:.0f},{px[n]['v']:.0f}) area={px[n]['area']:.0f}"
            if rob:
                s += f"  robot=({rob[n][0]:.3f},{rob[n][1]:.3f}) yaw={rob[n][2]:.1f}"
            print(s)
        else:
            print(f"{n:7s} 미검출")
    if "--show" in sys.argv:
        cv2.imshow("detect", draw(img, px, ccfg.get("roi"), rob))
        cv2.waitKey(0)
