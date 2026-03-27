#!/usr/bin/env python3
# Video Polygon Registration & Tracking — Fixed-Reference (ORB+RANSAC, ECC fallback)
# Outputs:
#   overlay.mp4            - raw video with polygons & drift vectors
#   registered.mp4         - each frame warped to reference
#   tracked.csv            - polygon coordinates per frame
#   deviation_metrics.csv  - mean_shift, centroid_drift, area_change
#   homography_data.csv    - homography matrix per frame
#   pixel_movements.csv    - per-vertex deviations per frame

import csv
import argparse
import numpy as np
import cv2 as cv

# ---------- Utility functions ----------

def to_int_pts(poly):
    return poly.astype(int).reshape(-1, 1, 2)

def polygon_mask(shape_hw, poly_pts, rim=6):
    mask = np.zeros(shape_hw, dtype=np.uint8)
    cv.fillPoly(mask, [poly_pts.astype(np.int32)], 255)
    if rim > 0:
        k = cv.getStructuringElement(cv.MORPH_RECT, (2*rim+1, 2*rim+1))
        mask = cv.dilate(mask, k, iterations=1)
    return mask

def poly_area(pts):
    return 0.5 * abs(
        np.dot(pts[:, 0], np.roll(pts[:, 1], 1))
        - np.dot(pts[:, 1], np.roll(pts[:, 0], 1))
    )

def put_label(img, text, org=(12, 36), color=(255, 255, 255)):
    cv.putText(img, text, org, cv.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv.LINE_AA)

# ---------- Main tracker class ----------

class VideoPolygonTracker:
    def __init__(self, video_path, args):
        self.args = args
        self.video_path = video_path
        self.cap = cv.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        self.poly_pts = []       # points while drawing
        self.reference_frame = None
        self.ref_gray = None
        self.poly0 = None        # reference polygon (4x2)
        self.tracked = []        # list of (frame_index, polygon)

        # store homography per frame
        self.homography_history = []
        self.registration_method_history = []

        self._mouse_cur = None

        # contrast enhancement
        self.clahe = cv.createCLAHE(
            clipLimit=args.clahe_clip,
            tileGridSize=(args.clahe_tiles, args.clahe_tiles)
        )

        # ORB + matcher
        self.orb = cv.ORB_create(
            nfeatures=args.orb_nfeatures,
            scaleFactor=1.2,
            nlevels=8,
            edgeThreshold=15,
            patchSize=31,
            fastThreshold=7,
        )
        self.bf = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=False)

        # ECC fallback
        self.use_ecc = bool(args.use_ecc)
        if self.use_ecc:
            if args.ecc_mode == "homography":
                self.ecc_mode = cv.MOTION_HOMOGRAPHY
                self.warp_init = np.eye(3, dtype=np.float32)
            elif args.ecc_mode == "euclidean":
                self.ecc_mode = cv.MOTION_EUCLIDEAN
                self.warp_init = np.eye(2, 3, dtype=np.float32)
            else:
                self.ecc_mode = cv.MOTION_AFFINE
                self.warp_init = np.eye(2, 3, dtype=np.float32)
            self.ecc_criteria = (
                cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT,
                args.ecc_iters,
                args.ecc_eps,
            )

    # ----- Mouse callback for polygon drawing -----

    def _mouse_cb(self, event, x, y, flags, param):
        if event == cv.EVENT_LBUTTONDOWN:
            self.poly_pts.append((x, y))
        elif event == cv.EVENT_MOUSEMOVE:
            self._mouse_cur = (x, y)
        elif event == cv.EVENT_RBUTTONDOWN:
            if self.poly_pts:
                self.poly_pts.pop()

    # ----- Step 1: annotate polygon on frame 0 -----

    def annotate_first_frame(self):
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("Cannot read first frame for annotation")

        if self.args.resize_factor != 1.0:
            frame = cv.resize(
                frame, None,
                fx=self.args.resize_factor,
                fy=self.args.resize_factor,
                interpolation=cv.INTER_AREA
            )

        self.reference_frame = frame.copy()
        disp = frame.copy()

        win = "Draw Polygon - SPACE finish, Q abort"
        cv.namedWindow(win)
        cv.setMouseCallback(win, self._mouse_cb)

        while True:
            display = disp.copy()

            # draw drawn points/edges
            for i, pt in enumerate(self.poly_pts):
                cv.circle(display, pt, 4, (0, 255, 0), -1)
                if i > 0:
                    cv.line(display, self.poly_pts[i-1], pt, (0, 255, 0), 2)

            # ghost segment to current mouse
            if self._mouse_cur and len(self.poly_pts) >= 1:
                cv.line(display, self.poly_pts[-1], self._mouse_cur, (0, 255, 0), 1)

            # closed preview if >=3 points
            if len(self.poly_pts) >= 3:
                cv.polylines(display, [np.array(self.poly_pts, np.int32)],
                             True, (0, 128, 255), 2)

            put_label(display, "L-click add, R-click undo, SPACE done, Q quit",
                      (12, display.shape[0]-16))
            cv.imshow(win, display)
            k = cv.waitKey(1) & 0xFF
            if k == ord(' '):  # SPACE
                if len(self.poly_pts) >= 3:
                    break
            elif k == ord('q'):
                self.poly_pts = []
                break

        cv.destroyWindow(win)

        if len(self.poly_pts) < 3:
            return False

        # build a 4-point polygon from drawn points
        pts = np.array(self.poly_pts, dtype=np.float32)
        if pts.shape[0] == 3:
            pts = np.vstack([pts, pts[-1]])
        if pts.shape[0] > 4:
            hull = cv.convexHull(pts.astype(np.float32))
            peri = cv.arcLength(hull, True)
            approx = cv.approxPolyDP(hull, 0.02*peri, True)
            if approx.shape[0] >= 4:
                pts = approx.reshape(-1, 2).astype(np.float32)[:4]
            else:
                pts = hull.reshape(-1, 2).astype(np.float32)[:4]
        while pts.shape[0] < 4:
            pts = np.vstack([pts, pts[-1]])

        self.poly0 = pts.astype(np.float32)
        self.ref_gray = self.clahe.apply(
            cv.cvtColor(self.reference_frame, cv.COLOR_BGR2GRAY)
        )
        return True

    # ----- Step 2: per-frame registration to reference -----

    def register_current_to_reference(self, cur_frame):
        gray = self.clahe.apply(cv.cvtColor(cur_frame, cv.COLOR_BGR2GRAY))
        mask = polygon_mask(self.ref_gray.shape, self.poly0, rim=self.args.mask_rim)

        k1, d1 = self.orb.detectAndCompute(self.ref_gray, mask)
        k2, d2 = self.orb.detectAndCompute(gray,      mask)

        H = None
        used = "NONE"
        inliers_cnt = 0

        # ORB + ratio test + RANSAC homography
        if d1 is not None and d2 is not None and len(k1) >= 8 and len(k2) >= 8:
            knn = self.bf.knnMatch(d1, d2, k=2)
            good = [m for m, n in knn if m.distance < self.args.ratio * n.distance]
            if len(good) >= 4:
                pts_ref = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                pts_cur = np.float32([k2[m.trainIdx].pt  for m in good]).reshape(-1, 1, 2)
                # map current -> reference
                Hmat, inl = cv.findHomography(
                    pts_cur, pts_ref,
                    cv.RANSAC, self.args.ransac_thresh,
                    maxIters=5000, confidence=0.995
                )
                if Hmat is not None:
                    inliers_cnt = int(inl.sum()) if inl is not None else 0
                    if inl is None or inliers_cnt >= self.args.min_inliers:
                        H = Hmat
                        used = "ORB-H"

        # ECC fallback if ORB is weak
        if H is None and self.use_ecc:
            try:
                x, y, w, h = cv.boundingRect(self.poly0.astype(np.int32))
                ref_roi = self.ref_gray[y:y+h, x:x+w]
                cur_roi = gray[y:y+h, x:x+w]
            except Exception:
                ref_roi = self.ref_gray
                cur_roi = gray
            warp = self.warp_init.copy()
            try:
                cc, warp = cv.findTransformECC(
                    ref_roi, cur_roi, warp,
                    self.ecc_mode,
                    self.ecc_criteria, None, 5
                )
                if self.ecc_mode == cv.MOTION_HOMOGRAPHY:
                    H = warp
                    used = "ECC-H"
                else:
                    H = np.eye(3, dtype=np.float32)
                    H[:2, :] = warp
                    used = "ECC-A/E"
            except cv.error:
                H = None

        # identity fallback
        if H is None:
            H = np.eye(3, dtype=np.float32)
            used = "IDENT"

        return H, used, inliers_cnt

    # ----- Save homography matrix per frame -----

    def save_homography_data(self, homography_csv="homography_data.csv"):
        with open(homography_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "frame", "method",
                "h11","h12","h13",
                "h21","h22","h23",
                "h31","h32","h33",
                "scale_x","scale_y",
                "translation_x","translation_y"
            ])
            for frame_idx, (H, method) in enumerate(
                zip(self.homography_history, self.registration_method_history)
            ):
                h11, h12, h13 = H[0, 0], H[0, 1], H[0, 2]
                h21, h22, h23 = H[1, 0], H[1, 1], H[1, 2]
                h31, h32, h33 = H[2, 0], H[2, 1], H[2, 2]
                scale_x = H[0, 0]
                scale_y = H[1, 1]
                translation_x = H[0, 2]
                translation_y = H[1, 2]
                w.writerow([
                    frame_idx, method,
                    h11, h12, h13,
                    h21, h22, h23,
                    h31, h32, h33,
                    scale_x, scale_y,
                    translation_x, translation_y
                ])

    # ----- Save per-vertex movements -----

    def save_pixel_movements(self, movement_csv="pixel_movements.csv"):
        ref = self.tracked[0][1]
        with open(movement_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "frame", "point",
                "x_reference", "y_reference",
                "x_current", "y_current",
                "x_deviation", "y_deviation",
                "total_movement_px"
            ])
            for frame_idx, (_, poly) in enumerate(self.tracked):
                for pi in range(poly.shape[0]):
                    x_ref, y_ref = ref[pi, 0], ref[pi, 1]
                    x_cur, y_cur = poly[pi, 0], poly[pi, 1]
                    x_dev = x_cur - x_ref
                    y_dev = y_cur - y_ref
                    total = float(np.hypot(x_dev, y_dev))
                    w.writerow([
                        frame_idx, pi,
                        x_ref, y_ref,
                        x_cur, y_cur,
                        x_dev, y_dev, total
                    ])

    # ----- Main run loop -----

    def run(self, out_overlay="overlay.mp4", out_reg="registered.mp4",
            csv_path="tracked.csv", metrics_csv="deviation_metrics.csv",
            draw_poly_on_registered=0, debug=1):

        if self.poly0 is None:
            raise RuntimeError("Polygon not annotated. Call annotate_first_frame() first.")

        # reset storages
        self.homography_history = []
        self.registration_method_history = []

        # reopen video from start
        self.cap.release()
        self.cap = cv.VideoCapture(self.video_path)
        fps = self.cap.get(cv.CAP_PROP_FPS)
        if not (1.0 < float(fps) < 1000.0):
            fps = 30.0
        fps = float(fps)

        ok, first = self.cap.read()
        if not ok:
            raise RuntimeError("Cannot read first frame in run()")
        if self.args.resize_factor != 1.0:
            first = cv.resize(
                first, None,
                fx=self.args.resize_factor,
                fy=self.args.resize_factor,
                interpolation=cv.INTER_AREA
            )
        Hh, Ww = first.shape[:2]
        fourcc = cv.VideoWriter_fourcc(*"mp4v")
        vw_ovr = cv.VideoWriter(out_overlay, fourcc, fps, (Ww, Hh))
        vw_reg = cv.VideoWriter(out_reg, fourcc, fps, (Ww, Hh))

        # frame 0
        self.tracked = []
        self.tracked.append((0, self.poly0.copy()))
        self.homography_history.append(np.eye(3, dtype=np.float32))
        self.registration_method_history.append("REFERENCE")

        ovr0 = first.copy()
        cv.polylines(ovr0, [to_int_pts(self.poly0)], True, (0, 255, 0), 3)
        put_label(ovr0, "REFERENCE FRAME - Green = reference polygon", (12, 36), (0, 255, 0))
        vw_ovr.write(ovr0)

        vw_reg.write(self.reference_frame.copy() if self.reference_frame is not None else first.copy())

        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "x1","y1","x2","y2","x3","y3","x4","y4"])
            P = self.tracked[0][1]
            w.writerow([0, P[0,0],P[0,1], P[1,0],P[1,1], P[2,0],P[2,1], P[3,0],P[3,1]])

        t = 0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            t += 1
            if self.args.resize_factor != 1.0:
                frame = cv.resize(
                    frame, None,
                    fx=self.args.resize_factor,
                    fy=self.args.resize_factor,
                    interpolation=cv.INTER_AREA
                )

            Hmat, method, inl_cnt = self.register_current_to_reference(frame)
            self.homography_history.append(Hmat.copy())
            self.registration_method_history.append(method)

            # map reference polygon into current frame using inverse
            try:
                Hinv = np.linalg.inv(Hmat)
            except np.linalg.LinAlgError:
                Hinv = np.eye(3, dtype=np.float32)

            poly_ref_h = np.concatenate(
                [self.poly0, np.ones((4, 1), np.float32)], axis=1
            ).T  # 3x4
            ph = Hinv @ poly_ref_h
            ph /= np.maximum(ph[2:3, :], 1e-6)
            poly_cur = ph[:2, :].T.astype(np.float32)

            # warp current frame to reference
            reg = cv.warpPerspective(
                frame, Hmat, (Ww, Hh),
                flags=cv.INTER_LINEAR,
                borderMode=cv.BORDER_REPLICATE
            )

            # overlay: green ref polygon (frame0 coords) + red current polygon + cyan drift
            vis = frame.copy()
            cv.polylines(vis, [to_int_pts(self.poly0)], True, (0, 255, 0), 2)   # ref
            cv.polylines(vis, [to_int_pts(poly_cur)], True, (0, 0, 255), 3)     # current
            for i in range(4):
                p_ref = tuple(self.poly0[i].astype(int))
                p_cur = tuple(poly_cur[i].astype(int))
                cv.line(vis, p_ref, p_cur, (255, 255, 0), 1)                    # drift vector
            put_label(vis, "GREEN: ref  RED: current  CYAN: drift", (12, 36))
            put_label(vis, f"Method: {method}  Inliers: {inl_cnt}", (12, 72))
            put_label(vis, f"Frame: {t}", (12, 108))
            vw_ovr.write(vis)

            if draw_poly_on_registered:
                rvis = reg.copy()
                cv.polylines(rvis, [to_int_pts(self.poly0)], True, (0, 255, 0), 2)
                put_label(rvis, "Registered frame (ref polygon)", (12, 36))
                vw_reg.write(rvis)
            else:
                vw_reg.write(reg)

            self.tracked.append((t, poly_cur.copy()))
            with open(csv_path, "a", newline="") as f:
                w = csv.writer(f)
                xs, ys = poly_cur[:, 0], poly_cur[:, 1]
                w.writerow([t, xs[0],ys[0], xs[1],ys[1], xs[2],ys[2], xs[3],ys[3]])

            if debug and (t % 30 == 0):
                print(f"t={t:5d}  method={method:6s}  inliers={inl_cnt}")

        self.cap.release()
        vw_ovr.release()
        vw_reg.release()
        print(f"✅ Saved overlay to: {out_overlay}")
        print(f"✅ Saved registered to: {out_reg}")
        print(f"✅ Saved polygons to: {csv_path}")

        # metrics + extra CSVs
        self._write_metrics(metrics_csv)
        self.save_homography_data("homography_data.csv")
        self.save_pixel_movements("pixel_movements.csv")
        print(f"✅ Saved deviation metrics to: {metrics_csv}")
        print("✅ Saved homographies to: homography_data.csv")
        print("✅ Saved pixel movements to: pixel_movements.csv")

    # ----- deviation metrics (summary) -----

    def _write_metrics(self, metrics_csv):
        ref = self.tracked[0][1]
        A0 = max(1e-6, poly_area(ref))
        rows = []
        for fidx, P in self.tracked:
            d = np.linalg.norm(P - ref, axis=1)
            mean_shift = float(d.mean())
            centroid_drift = float(np.linalg.norm(P.mean(0) - ref.mean(0)))
            area_change = float((poly_area(P) - A0) / A0)
            rows.append([fidx, mean_shift, centroid_drift, area_change])
        with open(metrics_csv, "w", newline="") as g:
            w = csv.writer(g)
            w.writerow(["frame", "mean_shift", "centroid_drift", "area_change"])
            w.writerows(rows)

# ---------- CLI ----------

def build_arg_parser():
    p = argparse.ArgumentParser("Video Polygon Registration (Fixed-Reference)")
    p.add_argument("--video-in", required=True)
    p.add_argument("--overlay-out", default="overlay.mp4")
    p.add_argument("--registered-out", default="registered.mp4")
    p.add_argument("--tracked-csv", default="tracked.csv")
    p.add_argument("--metrics-csv", default="deviation_metrics.csv")
    p.add_argument("--resize-factor", type=float, default=1.0)
    p.add_argument("--draw-poly-on-registered", type=int, default=0)
    p.add_argument("--debug", type=int, default=1)

    # ORB / matching / RANSAC
    p.add_argument("--orb-nfeatures", type=int, default=4000)
    p.add_argument("--ratio", type=float, default=0.75)
    p.add_argument("--ransac-thresh", type=float, default=3.0)
    p.add_argument("--min-inliers", type=int, default=20)

    # ROI & contrast
    p.add_argument("--mask-rim", type=int, default=6)
    p.add_argument("--clahe-clip", type=float, default=2.0)
    p.add_argument("--clahe-tiles", type=int, default=8)

    # ECC fallback
    p.add_argument("--use-ecc", type=int, default=1)
    p.add_argument("--ecc-mode", choices=["affine", "euclidean", "homography"],
                   default="affine")
    p.add_argument("--ecc-iters", type=int, default=100)
    p.add_argument("--ecc-eps", type=float, default=1e-6)
    return p

def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    tracker = VideoPolygonTracker(args.video_in, args)

    print("Draw polygon on frame 0 (L-click add, R-click undo, SPACE finish, Q abort)…")
    ok = tracker.annotate_first_frame()
    if not ok:
        print("No polygon drawn. Exiting.")
        return

    tracker.run(
        out_overlay=args.overlay_out,
        out_reg=args.registered_out,
        csv_path=args.tracked_csv,
        metrics_csv=args.metrics_csv,
        draw_poly_on_registered=args.draw_poly_on_registered,
        debug=args.debug,
    )

if __name__ == "__main__":
    main()