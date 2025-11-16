# lane_detector.py
import cv2
import numpy as np
import time

DEFAULT_LANE_DEVIATION_THRESHOLD = 100
DEFAULT_MIN_LINE_LENGTH = 40
DEFAULT_MAX_LINE_GAP = 150

class LaneDetector:
    """
    Lightweight lane-change + rash-driving detector used for uploaded video processing.
    Methods:
      - detect_lanes(frame) -> (processed_frame, lane_change_bool, rash_bool)
    """

    def __init__(self,
                 lane_deviation_threshold=DEFAULT_LANE_DEVIATION_THRESHOLD,
                 min_line_length=DEFAULT_MIN_LINE_LENGTH,
                 max_line_gap=DEFAULT_MAX_LINE_GAP):
        self.LANE_DEVIATION_THRESHOLD = lane_deviation_threshold
        self.MIN_LINE_LENGTH = min_line_length
        self.MAX_LINE_GAP = max_line_gap

        self.last_lane_alert_time = 0
        self.lane_change_count = 0
        self.rash_driving = False
        self.last_alert_time = 0

    def _avg_x_at_y(self, lines, y):
        xs = []
        for x1, y1, x2, y2 in lines:
            if y2 == y1:
                continue
            x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            xs.append(x)
        return int(sum(xs) / len(xs)) if xs else None

    def _detect_and_draw(self, frame):
        h, w = frame.shape[:2]
        roi = frame[int(h*0.55):h, :]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)

        mask = np.zeros_like(edges)
        polygon = np.array([[
            (0, edges.shape[0]),
            (edges.shape[1], edges.shape[0]),
            (edges.shape[1], int(edges.shape[0]*0.4)),
            (0, int(edges.shape[0]*0.4)),
        ]], np.int32)
        cv2.fillPoly(mask, polygon, 255)
        masked = cv2.bitwise_and(edges, mask)

        lines = cv2.HoughLinesP(masked, 1, np.pi/180,
                                threshold=40,
                                minLineLength=self.MIN_LINE_LENGTH,
                                maxLineGap=self.MAX_LINE_GAP)

        if lines is None:
            return frame, False

        left_lines, right_lines = [], []
        # draw lines and classify
        for x1, y1, x2, y2 in lines[:, 0]:
            slope = (y2 - y1) / (x2 - x1 + 1e-6)
            if abs(slope) < 0.3:
                continue
            cv2.line(frame, (x1, y1 + int(h*0.55)), (x2, y2 + int(h*0.55)), (0,255,0), 2)
            if slope < 0:
                left_lines.append((x1, y1, x2, y2))
            else:
                right_lines.append((x1, y1, x2, y2))

        if not left_lines or not right_lines:
            return frame, False

        def average_lines(lines):
            xs, ys = [], []
            for x1,y1,x2,y2 in lines:
                xs += [x1, x2]
                ys += [y1, y2]
            return int(sum(xs)/len(xs)), int(sum(ys)/len(ys))

        lx, ly = average_lines(left_lines)
        rx, ry = average_lines(right_lines)

        # points on full frame
        left_pt = (lx, ly + int(h*0.55))
        right_pt = (rx, ry + int(h*0.55))

        cv2.circle(frame, left_pt, 6, (255,0,0), -1)
        cv2.circle(frame, right_pt, 6, (255,0,0), -1)

        lane_center = (left_pt[0] + right_pt[0]) // 2
        frame_center = w // 2
        deviation = abs(lane_center - frame_center)

        cv2.line(frame, (lane_center, int(h*0.75)), (lane_center, h), (0,255,255), 3)
        cv2.line(frame, (frame_center, 0), (frame_center, h), (255,0,0), 1)
        cv2.putText(frame, f"Deviation: {deviation}px", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

        lane_alert = deviation > self.LANE_DEVIATION_THRESHOLD

        # rash driving logic
        now = time.time()
        if lane_alert:
            if now - self.last_lane_alert_time < 3:
                self.lane_change_count += 1
            else:
                self.lane_change_count = 1
            self.last_lane_alert_time = now
            self.last_alert_time = now
            cv2.putText(frame, "🚗 LANE CHANGE DETECTED", (10, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        else:
            if now - self.last_lane_alert_time > 5:
                self.lane_change_count = 0

        if self.lane_change_count >= 3 and (now - self.last_alert_time < 10):
            self.rash_driving = True
            cv2.putText(frame, "🚨 RASH DRIVING DETECTED", (10, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
        else:
            if now - self.last_alert_time > 10:
                self.rash_driving = False

        return frame, lane_alert

    def detect_lanes(self, frame):
        try:
            processed, lane_alert = self._detect_and_draw(frame.copy())
            return processed, lane_alert, self.rash_driving
        except Exception as e:
            print("LaneDetector error:", e)
            return frame, False, False
