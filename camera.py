# camera.py
import cv2
import time
import threading
import numpy as np
import requests
import imutils
import os
from detection_utils import eye_aspect_ratio
import mediapipe as mp

# Optional dlib fallback (if you have dlib and the predictor file)
try:
    import dlib
    DLIB_AVAILABLE = True
except Exception:
    DLIB_AVAILABLE = False

# Telegram config - set these to your real values
TELEGRAM_BOT_TOKEN = "8516451181:AAHSLsWL-SCUrNUfV2YNK50bumAOQdI5ShI"
TELEGRAM_CHAT_ID = "1865973263"

# EAR thresholds
EAR_THRESHOLD = 0.25
EAR_CONSEC_FRAMES = 20
LANE_DEVIATION_THRESHOLD = 100

# sound file path used by frontend / backend (frontend uses static path)
ALERT_SOUND_PATH = os.path.join("static", "alert.wav")

# Helper: send telegram photo
def send_telegram_alert_with_photo(message, image_path):
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
        files = {"photo": open(image_path, "rb")}
        data = {"chat_id": TELEGRAM_CHAT_ID, "caption": message}
        response = requests.post(url, data=data, files=files, timeout=8)
        print("Telegram photo alert:", response.status_code, response.text)
    except Exception as e:
        print("Telegram send failed:", e)


class Camera:
    def __init__(self, src=0, predictor_path="shape_predictor_68_face_landmarks.dat"):
        print("Starting Camera initialization...")
        self.stream = None
        # try to open camera indexes
        for i in range(4):
            test = cv2.VideoCapture(i)
            if test.isOpened():
                print("Camera opened on index", i)
                self.stream = test
                break
            test.release()
        if self.stream is None:
            # fallback file if camera not found
            print("No camera found; using fallback 'road_test.mp4' if present.")
            self.stream = cv2.VideoCapture("road_test.mp4")

        self.width = int(self.stream.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        self.height = int(self.stream.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

        # detection utilities
        self.mp_face = mp.solutions.face_mesh
        self.face_mesh = self.mp_face.FaceMesh(static_image_mode=False, max_num_faces=1)

        # optional dlib
        self.predictor = None
        if DLIB_AVAILABLE and os.path.exists(predictor_path):
            try:
                self.detector = dlib.get_frontal_face_detector()
                self.predictor = dlib.shape_predictor(predictor_path)
                print("Loaded dlib predictor:", predictor_path)
            except Exception as e:
                print("dlib init failed:", e)
                self.predictor = None
        else:
            print("dlib predictor not loaded (optional). Using MediaPipe only.")

        # states
        self.blink_counter = 0
        self.drowsy = False
        self.lane_alert = False
        self.rash_driving = False
        self.last_alert_time = 0
        self.last_lane_alert_time = 0
        self.lane_change_count = 0

        self.owner = "Unknown Driver"
        self.plate = "N/A"

        self.frame = None
        self.lock = threading.Lock()
        self.running = True

        # start update thread
        threading.Thread(target=self.update_frames, daemon=True).start()

    def update_frames(self):
        while self.running:
            grabbed, frame = self.stream.read()
            if not grabbed or frame is None:
                time.sleep(0.05)
                continue
            frame = imutils.resize(frame, width=640)
            processed = self.process_frame(frame)
            with self.lock:
                self.frame = processed
            time.sleep(0.01)

    def get_frame(self):
        with self.lock:
            if self.frame is None:
                return None
            ret, jpeg = cv2.imencode(".jpg", self.frame)
            return jpeg.tobytes()

    def generate_frames(self):
        """
        MJPEG generator for Flask streaming endpoint.
        """
        while True:
            frame = self.get_frame()
            if frame:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            else:
                # small blank frame
                blank = np.zeros((480,640,3), dtype=np.uint8)
                ret, jpeg = cv2.imencode(".jpg", blank)
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
            time.sleep(0.03)

    def process_frame(self, frame):
        """
        Main pipeline:
          - detect face/eyes and compute EAR (MediaPipe first, fallback dlib)
          - detect drowsiness alerts and send Telegram if needed
          - run lightweight lane detection for live feed overlay & lane state
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ear_val = None
        leftEyePts = []
        rightEyePts = []

        # Try dlib if available
        if self.predictor is not None:
            try:
                rects = self.detector(gray, 0)
                if len(rects) > 0:
                    rect = rects[0]
                    shape = self.predictor(gray, rect)
                    coords = [(shape.part(i).x, shape.part(i).y) for i in range(68)]
                    leftEyePts = coords[36:42]
                    rightEyePts = coords[42:48]
                    ear_val = eye_aspect_ratio(leftEyePts) + eye_aspect_ratio(rightEyePts)
                    ear_val = ear_val / 2.0
            except Exception:
                ear_val = None

        # MediaPipe fallback if no ear_val
        if ear_val is None:
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = self.face_mesh.process(rgb)
                if res.multi_face_landmarks:
                    lm = res.multi_face_landmarks[0]
                    h, w = frame.shape[:2]
                    # Face mesh indices for eyes (approximate)
                    mp_left = [33, 160, 158, 133, 153, 144]
                    mp_right = [362, 385, 387, 263, 373, 380]
                    def mp_pts(indices):
                        return [(int(lm.landmark[i].x * w), int(lm.landmark[i].y * h)) for i in indices]
                    leftEyePts = mp_pts(mp_left)
                    rightEyePts = mp_pts(mp_right)
                    try:
                        ear_val = (eye_aspect_ratio(leftEyePts) + eye_aspect_ratio(rightEyePts)) / 2.0
                    except Exception:
                        ear_val = None
            except Exception as e:
                ear_val = None

        # Draw EAR and eye contours when available
        if ear_val is not None:
            c = (0,255,0) if ear_val >= EAR_THRESHOLD else (0,0,255)
            cv2.putText(frame, f"EAR: {ear_val:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2)
            try:
                if leftEyePts:
                    lHull = cv2.convexHull(np.array(leftEyePts))
                    rHull = cv2.convexHull(np.array(rightEyePts))
                    cv2.drawContours(frame, [lHull], -1, c, 1)
                    cv2.drawContours(frame, [rHull], -1, c, 1)
            except Exception:
                pass

            # Blink / drowsiness counters
            if ear_val < EAR_THRESHOLD:
                self.blink_counter += 1
            else:
                self.blink_counter = 0

            if self.blink_counter >= EAR_CONSEC_FRAMES:
                if not self.drowsy:
                    self.drowsy = True
                    self.last_alert_time = time.time()
                    # save snapshot and send telegram (non blocking)
                    snapshot = "alert_frame.jpg"
                    try:
                        cv2.imwrite(snapshot, frame)
                        message = (f"⚠️ Drowsiness Detected!\nDriver: {self.owner}\nCar: {self.plate}\nTime: {time.strftime('%Y-%m-%d %H:%M:%S')}")
                        threading.Thread(target=send_telegram_alert_with_photo, args=(message, snapshot), daemon=True).start()
                    except Exception as e:
                        print("Failed to save/send telegram snapshot:", e)
            else:
                if time.time() - self.last_alert_time > 3:
                    self.drowsy = False

        # ========== Live lane detection overlay (lightweight) ==========
        # We'll implement a simple robust lane overlay similar to LaneDetector
        try:
            h, w = frame.shape[:2]
            roi = frame[int(h*0.55):h, :]
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray_roi, (5,5), 0)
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
            lines = cv2.HoughLinesP(masked, 1, np.pi/180, threshold=40, minLineLength=50, maxLineGap=150)
            lane_alert = False
            if lines is not None:
                left_lines, right_lines = [], []
                for x1,y1,x2,y2 in lines[:,0]:
                    slope = (y2 - y1) / (x2 - x1 + 1e-6)
                    if abs(slope) < 0.3:
                        continue
                    # draw as green lines on main frame (translate y by +offset)
                    cv2.line(frame, (x1, y1 + int(h*0.55)), (x2, y2 + int(h*0.55)), (0,255,0), 2)
                    if slope < 0:
                        left_lines.append((x1,y1,x2,y2))
                    else:
                        right_lines.append((x1,y1,x2,y2))
                if left_lines and right_lines:
                    def avg_line(lns):
                        xs = []
                        for x1,y1,x2,y2 in lns:
                            xs += [x1,x2]
                        return int(sum(xs)/len(xs))
                    lx = avg_line(left_lines)
                    rx = avg_line(right_lines)
                    lane_center = (lx + rx) // 2
                    frame_center = w // 2
                    deviation = abs(lane_center - frame_center)
                    cv2.line(frame, (lane_center, int(h*0.75)), (lane_center, h), (0,255,255), 3)
                    cv2.line(frame, (frame_center, 0), (frame_center, h), (255,0,0), 1)
                    cv2.putText(frame, f"Deviation: {deviation}px", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
                    lane_alert = deviation > LANE_DEVIATION_THRESHOLD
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

            self.lane_alert = lane_alert
        except Exception as e:
            # don't let lane errors kill the frame
            print("Live lane overlay error:", e)

        # overlay status badges
        try:
            y = 20
            if self.drowsy:
                cv2.putText(frame, "⚠️ DROWSY", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2); y += 30
            if self.lane_alert:
                cv2.putText(frame, "🚗 LANE ALERT", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2); y += 30
            if self.rash_driving:
                cv2.putText(frame, "🚨 RASH", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2); y += 30
        except:
            pass

        return frame

    def stop(self):
        self.running = False
        try:
            self.stream.release()
        except:
            pass
