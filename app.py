# app.py
from flask import Flask, render_template, Response, redirect, url_for, request, session, send_from_directory, jsonify
from tinydb import TinyDB, Query
import os, time, threading, subprocess
from camera import Camera
from lane_detector import LaneDetector
import imageio_ffmpeg as ffmpeg

app = Flask(__name__)
app.secret_key = "drowsy_secret_key"

# DB
db = TinyDB("users.json")

# Folders
UPLOAD_FOLDER = os.path.join("static", "uploads")
PROCESSED_FOLDER = os.path.join("static", "processed_videos")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

# Global objects
camera = None
lane_result_data = {}
ld_for_processing = LaneDetector()

# Telegram placeholders (set real values in camera.py if needed)
# TELEGRAM_BOT_TOKEN = "YOUR_BOT_TOKEN"
# TELEGRAM_CHAT_ID = "YOUR_CHAT_ID"


@app.route("/")
def home():
    if "user" in session:
        return redirect(url_for("index"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        name = request.form["name"]
        password = request.form["password"]
        UserQ = Query()
        result = db.search((UserQ.name == name) & (UserQ.password == password))
        if result:
            session["user"] = result[0]
            try:
                global camera
                if camera:
                    camera.owner = result[0]["name"]
                    camera.plate = result[0].get("plate", "N/A")
            except:
                pass

            return redirect(url_for("index"))
        return render_template("login.html", error="Invalid credentials!")
    return render_template("login.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        name = request.form["name"]
        password = request.form["password"]
        plate = request.form.get("plate", "")
        mobile = request.form.get("mobile", "")
        db.insert({"name": name, "password": password, "plate": plate, "mobile": mobile})
        return redirect(url_for("login"))
    return render_template("signup.html")


@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))


@app.route("/index")
def index():
    if "user" not in session:
        return redirect(url_for("login"))
    owner = session["user"]["name"]
    plate = session["user"].get("plate", "N/A")
    processed = request.args.get("processed")
    return render_template("index.html", owner=owner, plate=plate, processed=processed)


# ----------------- Camera stream for left side -----------------
@app.route("/video_driver")
def video_driver():
    global camera
    if camera is None:
        # pass predictor path if you have dlib file; otherwise camera will use MediaPipe
        camera = Camera(src=0, predictor_path="shape_predictor_68_face_landmarks.dat")
    return Response(camera.generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


# Live alerts polling endpoint
@app.route("/live_alerts")
def live_alerts():
    global camera
    if camera is None:
        return jsonify({"ok": False, "error": "camera_not_started"})
    data = {
        "drowsy": bool(camera.drowsy),
        "lane_alert": bool(camera.lane_alert),
        "rash_driving": bool(camera.rash_driving),
        "blink_counter": int(camera.blink_counter),
        "lane_change_count": int(camera.lane_change_count),
        "last_alert_time": camera.last_alert_time,
    }
    return jsonify({"ok": True, "data": data})


# ----------------- Upload & Process video (right side) -----------------
@app.route("/upload_lane_video", methods=["POST"])
def upload_lane_video():
    file = request.files.get("lane_video")
    if not file:
        return redirect(url_for("index"))
    filename = f"{int(time.time())}_{file.filename}"
    upload_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(upload_path)

    processed_basename, alerts = process_lane_video(upload_path, filename)
    if processed_basename:
        lane_result_data[processed_basename] = alerts
        return redirect(url_for("index", processed=processed_basename))
    return redirect(url_for("index"))


def process_lane_video(upload_path, saved_name):
    """
    Process uploaded lane video using LaneDetector.
    The lane detector returns processed frames which we save to an AVI then convert to MP4.
    """
    cap = None
    try:
        cap = __import__("cv2").VideoCapture(upload_path)
        if not cap.isOpened():
            return None, []

        fps = cap.get(__import__("cv2").CAP_PROP_FPS) or 20.0
        width = int(cap.get(__import__("cv2").CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(__import__("cv2").CAP_PROP_FRAME_HEIGHT))

        temp_basename = f"temp_{saved_name.rsplit('.',1)[0]}.avi"
        temp_path = os.path.join(PROCESSED_FOLDER, temp_basename)
        fourcc = __import__("cv2").VideoWriter_fourcc(*'XVID')
        out = __import__("cv2").VideoWriter(temp_path, fourcc, fps, (width, height))

        alerts = set()
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            processed_frame, lane_change, rash = ld_for_processing.detect_lanes(frame)
            if lane_change:
                alerts.add("lane_change")
            if rash:
                alerts.add("rash_driving")
            out.write(processed_frame)

        cap.release()
        out.release()

        # convert to mp4 with h264/aac
        processed_basename = f"processed_{saved_name.rsplit('.',1)[0]}.mp4"
        processed_path = os.path.join(PROCESSED_FOLDER, processed_basename)
        ffmpeg_bin = ffmpeg.get_ffmpeg_exe()
        subprocess.run([
            ffmpeg_bin, "-y", "-i", temp_path,
            "-vcodec", "libx264", "-acodec", "aac", processed_path
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            os.remove(temp_path)
        except:
            pass

        return processed_basename, list(alerts)
    except Exception as e:
        print("process_lane_video failed:", e)
        if cap:
            cap.release()
        return None, []
    

@app.route("/processed_videos/<path:filename>")
def processed_videos(filename):
    return send_from_directory(PROCESSED_FOLDER, filename)


@app.route("/lane_result")
def lane_result():
    fname = request.args.get("processed")
    data = lane_result_data.get(fname, [])
    return jsonify({"ok": True, "alerts": data})


# ----------------- Start app -----------------
if __name__ == "__main__":
    print("Starting Camera service...")
    # camera will be lazily started on first request, but we create one here to warm up
    camera = Camera(src=0, predictor_path="shape_predictor_68_face_landmarks.dat")
    app.run(host="0.0.0.0", port=5000, debug=False)
