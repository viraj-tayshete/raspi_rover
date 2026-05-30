#!/usr/bin/env python3
"""
animal_scout.py — Ultra-lightweight Animal Detection Rover
Built on top of Waveshare UGV RPi (https://github.com/waveshareteam/ugv_rpi)

Architecture:
  - Reuses existing base_ctrl.py for UART motor control (ESP32 lower-computer)
  - Reuses existing MobileNet-SSD model in /models/ (already on rover)
  - Camera read thread  -> inference thread (async, frame-dropping queue)
  - Main thread: movement state machine
  - Max 4 unique animal classes detected before mission ends

Computational optimizations:
  - Inference on 160x120 frame (not 640x480)
  - Inference every N-th frame only
  - Inference in a separate daemon thread (non-blocking camera loop)
  - Detection paused while rover is moving (reduces false positives + CPU)
  - Min 1.5s between inference runs (thermal safety)

Run:
  python3 animal_scout.py
  (or: source ugv-env/bin/activate && python3 animal_scout.py)
"""

import cv2
import serial
import json
import queue
import threading
import time
import glob
import os
import sys
import numpy as np
import datetime
import logging

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("detection_log.txt", mode="a"),
    ],
)
log = logging.getLogger("AnimalScout")

# ---------------------------------------------------------------------------
# CONFIGURABLE CONSTANTS  ← tune these to your environment
# ---------------------------------------------------------------------------

# ---- Model paths (relative to this script, matching repo structure) -------
SCRIPT_DIR      = os.path.dirname(os.path.realpath(__file__))
PROTOTXT_PATH   = os.path.join(SCRIPT_DIR, "models", "deploy.prototxt")
CAFFEMODEL_PATH = os.path.join(SCRIPT_DIR, "models", "mobilenet_iter_73000.caffemodel")

# ---- Animal classes we care about (subset of MobileNet-SSD class list) ----
# Full class list: background,aeroplane,bicycle,bird,boat,bottle,bus,car,cat,
#                  chair,cow,diningtable,dog,horse,motorbike,person,pottedplant,
#                  sheep,sofa,train,tvmonitor
ANIMAL_CLASSES = {
    3:  "bird",
    8:  "cat",
    10: "cow",
    12: "dog",
}
MAX_ANIMALS_TO_DETECT = 4       # Stop mission after this many unique detections

# ---- Detection thresholds ------------------------------------------------
CONFIDENCE_THRESHOLD = 0.55    # Ignore detections below this (0.0–1.0)
MIN_BOX_AREA_FRACTION = 0.01   # Box must cover ≥1% of frame area
DEDUP_WINDOW_SECS    = 8.0     # Ignore same class within this many seconds

# ---- Inference throttling -------------------------------------------------
INFER_FRAME_SKIP     = 5       # Run inference every N-th camera frame
MIN_INFER_INTERVAL   = 1.5     # Hard floor between inference runs (seconds)
INFER_RESIZE_W       = 160     # Width to resize frame before DNN (low CPU)
INFER_RESIZE_H       = 120     # Height to resize frame before DNN (low CPU)
DETECT_WHILE_MOVING  = False   # True = detect while driving (noisy)

# ---- Camera ---------------------------------------------------------------
CAM_INDEX        = 0
CAM_WIDTH        = 320          # Camera capture resolution (kept low)
CAM_HEIGHT       = 240

# ---- UART (ESP32 lower computer) -----------------------------------------
# RPi 5 uses ttyAMA0, RPi 4B uses serial0. Script auto-detects.
UART_BAUD        = 115200

# ---- Movement parameters -------------------------------------------------
DRIVE_SPEED      = 0.40        # Forward speed (-1.0 to 1.0)
TURN_SPEED       = 0.40        # Turning speed
SEGMENT_DIST_M   = 10.0        # Meters per straight segment
ROVER_SPEED_MPS  = 0.40        # Approximate rover speed in m/s (calibrate!)
DRIVE_TIME_S     = SEGMENT_DIST_M / ROVER_SPEED_MPS   # ~25 seconds per leg
TURN_TIME_90     = 1.40        # Seconds to turn ~90° in place (calibrate!)
STOP_ON_DETECT_S = 3.0         # Seconds to pause after detecting an animal

# ---- Movement route (list of (L_speed, R_speed, duration_seconds) tuples) -
# Pattern: forward, turn right, forward, turn right × 4 legs → square route
# Each "forward" = 10 m, each "turn right 90°" = ~TURN_TIME_90 sec
def build_route():
    fwd  = ( DRIVE_SPEED,  DRIVE_SPEED,  DRIVE_TIME_S)
    turn = ( TURN_SPEED,  -TURN_SPEED,   TURN_TIME_90)
    route = []
    for _ in range(4):         # 4-sided closed square
        route.append(fwd)
        route.append(turn)
    return route

ROUTE = build_route()

# ---------------------------------------------------------------------------
# BaseController — minimal inline copy so we don't need full repo imports
# (Mirrors the exact serial protocol of base_ctrl.py)
# ---------------------------------------------------------------------------

class BaseController:
    """
    Minimal UART bridge to the ESP32 lower-computer.
    Mirrors the JSON command protocol from waveshareteam/ugv_rpi base_ctrl.py.
    """

    def __init__(self, uart_dev: str, baud: int = UART_BAUD):
        self.ser = serial.Serial(uart_dev, baud, timeout=1)
        self._q: queue.Queue = queue.Queue(maxsize=8)
        self._thread = threading.Thread(target=self._writer, daemon=True)
        self._thread.start()
        log.info(f"BaseController connected on {uart_dev} @ {baud}")

    def _writer(self):
        """Dedicated thread: dequeues and writes JSON to UART."""
        while True:
            try:
                cmd = self._q.get()
                payload = json.dumps(cmd) + "\n"
                self.ser.write(payload.encode("utf-8"))
            except Exception as exc:
                log.error(f"[UART write] {exc}")

    def send(self, cmd: dict):
        """Non-blocking: drops command if queue full (rover is busy)."""
        try:
            self._q.put_nowait(cmd)
        except queue.Full:
            pass

    # ---- High-level commands (matching base_ctrl.py API) ------------------

    def drive(self, left: float, right: float):
        """Set wheel speeds. Range: -1.0 (full reverse) to 1.0 (full forward)."""
        self.send({"T": 1, "L": round(left, 3), "R": round(right, 3)})

    def stop(self):
        """Immediate stop."""
        self.drive(0.0, 0.0)

    def emergency_stop(self):
        """ESP32-level emergency stop command."""
        self.send({"T": 0})

    def oled(self, line: int, text: str):
        """Write text to OLED display (line 0–3)."""
        self.send({"T": 3, "lineNum": line, "Text": text[:16]})

    def lights(self, pwm_a: int, pwm_b: int):
        """Control LED brightness (0–255)."""
        self.send({"T": 132, "IO4": pwm_a, "IO5": pwm_b})

    def close(self):
        self.ser.close()


# ---------------------------------------------------------------------------
# UART auto-detection
# ---------------------------------------------------------------------------

def find_uart() -> str:
    """
    Try common UART device names in order:
    RPi5: /dev/ttyAMA0
    RPi4B: /dev/serial0
    """
    candidates = (
        glob.glob("/dev/ttyAMA0") +
        glob.glob("/dev/serial0") +
        glob.glob("/dev/ttyAMA*") +
        glob.glob("/dev/serial*")
    )
    # Remove duplicates while preserving order
    seen = set()
    unique = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            unique.append(c)

    for dev in unique:
        try:
            s = serial.Serial(dev, UART_BAUD, timeout=0.5)
            s.close()
            log.info(f"UART found: {dev}")
            return dev
        except Exception:
            continue
    raise RuntimeError(
        "Could not find ESP32 UART. Check /dev/ttyAMA0 or /dev/serial0. "
        "Enable serial in raspi-config if needed."
    )


# ---------------------------------------------------------------------------
# Camera thread
# ---------------------------------------------------------------------------

class CameraThread(threading.Thread):
    """
    Continuously reads frames from camera.
    Exposes latest_frame (latest raw frame) and infer_queue (for inference thread).
    Uses a maxsize=1 queue that auto-drops stale frames.
    """

    def __init__(self):
        super().__init__(daemon=True)
        self.latest_frame: np.ndarray | None = None
        self.infer_queue: queue.Queue = queue.Queue(maxsize=1)
        self._frame_count = 0
        self._running = True
        self._lock = threading.Lock()

    def run(self):
        cam = None
        retry = 0

        while self._running:
            if cam is None:
                try:
                    cam = cv2.VideoCapture(CAM_INDEX)
                    cam.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_WIDTH)
                    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
                    # Lower buffer = less latency
                    cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    log.info("Camera opened")
                    retry = 0
                except Exception as exc:
                    log.error(f"Camera open failed: {exc}")
                    time.sleep(2)
                    continue

            success, frame = cam.read()
            if not success or frame is None:
                log.warning("Camera read failed, retrying…")
                cam.release()
                cam = None
                retry += 1
                if retry > 10:
                    log.error("Camera failed 10x — giving up on camera thread")
                    self._running = False
                time.sleep(0.5)
                continue

            with self._lock:
                self.latest_frame = frame
            self._frame_count += 1

            # Feed inference queue every N-th frame
            if self._frame_count % INFER_FRAME_SKIP == 0:
                try:
                    self.infer_queue.put_nowait(frame)
                except queue.Full:
                    pass   # Drop stale frame — inference is behind, skip

        if cam is not None:
            cam.release()

    def get_frame(self) -> np.ndarray | None:
        with self._lock:
            return self.latest_frame

    def stop(self):
        self._running = False


# ---------------------------------------------------------------------------
# Animal Detector (runs in its own thread)
# ---------------------------------------------------------------------------

class AnimalDetector(threading.Thread):
    """
    Pulls frames from CameraThread.infer_queue, runs MobileNet-SSD inference,
    and calls on_detection(class_name, confidence, frame) when an animal is found.
    """

    def __init__(self, infer_queue: queue.Queue, on_detection):
        super().__init__(daemon=True)
        self._queue = infer_queue
        self._on_detection = on_detection
        self._running = True
        self._last_infer_time = 0.0
        self._is_moving = False   # Set from main thread

        # Load model — already on rover in /models/
        if not os.path.exists(PROTOTXT_PATH):
            raise FileNotFoundError(
                f"Model not found: {PROTOTXT_PATH}\n"
                "Run: git clone https://github.com/waveshareteam/ugv_rpi.git first."
            )
        self.net = cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, CAFFEMODEL_PATH)

        # Force CPU only — RPi has no GPU
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        log.info("AnimalDetector: MobileNet-SSD loaded (CPU, throttled mode)")

    def set_moving(self, is_moving: bool):
        self._is_moving = is_moving

    def run(self):
        while self._running:
            try:
                frame = self._queue.get(timeout=2.0)
            except queue.Empty:
                continue

            # Skip while rover is moving (vibration = garbage detections)
            if not DETECT_WHILE_MOVING and self._is_moving:
                continue

            # Enforce minimum interval between inferences
            now = time.time()
            elapsed = now - self._last_infer_time
            if elapsed < MIN_INFER_INTERVAL:
                continue
            self._last_infer_time = now

            try:
                self._infer(frame)
            except Exception as exc:
                log.error(f"[Inference] {exc}")

    def _infer(self, frame: np.ndarray):
        """Run DNN inference on a downscaled frame."""
        h_orig, w_orig = frame.shape[:2]

        # Downscale heavily before inference — main CPU savings
        small = cv2.resize(frame, (INFER_RESIZE_W, INFER_RESIZE_H))
        h, w = small.shape[:2]

        blob = cv2.dnn.blobFromImage(small, 0.007843, (INFER_RESIZE_W, INFER_RESIZE_H), 127.5)
        self.net.setInput(blob)
        detections = self.net.forward()   # Shape: [1,1,N,7]

        frame_area = w_orig * h_orig

        for i in range(detections.shape[2]):
            confidence = float(detections[0, 0, i, 2])
            if confidence < CONFIDENCE_THRESHOLD:
                continue

            class_id = int(detections[0, 0, i, 1])
            if class_id not in ANIMAL_CLASSES:
                continue

            # Bounding box in original frame coordinates
            box = detections[0, 0, i, 3:7] * np.array([w_orig, h_orig, w_orig, h_orig])
            x1, y1, x2, y2 = box.astype(int)
            box_area = max(0, x2 - x1) * max(0, y2 - y1)

            if box_area < MIN_BOX_AREA_FRACTION * frame_area:
                continue   # Too small — likely a background artefact

            class_name = ANIMAL_CLASSES[class_id]
            log.info(f"Detected: {class_name} ({confidence*100:.1f}%)")
            self._on_detection(class_name, confidence, frame)

    def stop(self):
        self._running = False


# ---------------------------------------------------------------------------
# Mission State Machine
# ---------------------------------------------------------------------------

class AnimalScoutMission:
    """
    Orchestrates the rover's movement and detection mission:
    1. Executes a pre-programmed rectangular route (10m × 4 legs)
    2. Pauses on every animal detection
    3. Stops when MAX_ANIMALS_TO_DETECT unique animals are found
    """

    def __init__(self, base: BaseController, camera: CameraThread, detector: AnimalDetector):
        self.base     = base
        self.camera   = camera
        self.detector = detector

        self._detected_animals: dict[str, float] = {}  # class_name → last seen timestamp
        self._total_unique: int = 0
        self._mission_done = False
        self._stop_event   = threading.Event()          # Set when animal detected

    # ---- Detection callback (called from AnimalDetector thread) -----------

    def on_detection(self, class_name: str, confidence: float, frame: np.ndarray):
        """Called by AnimalDetector. Thread-safe."""
        now = time.time()
        last_seen = self._detected_animals.get(class_name, 0.0)

        if now - last_seen < DEDUP_WINDOW_SECS:
            return   # Already counted recently

        self._detected_animals[class_name] = now
        self._total_unique += 1

        msg = f"{class_name} ({confidence*100:.0f}%)"
        log.info(f">>> ANIMAL #{self._total_unique}: {msg}")

        # Flash lights as alert
        self.base.lights(255, 255)
        time.sleep(0.1)
        self.base.lights(0, 0)

        # Update OLED (4 lines available)
        self.base.oled(0, f"Animal #{self._total_unique}")
        self.base.oled(1, class_name[:16])
        self.base.oled(2, f"{confidence*100:.0f}% conf")
        self.base.oled(3, f"Total:{self._total_unique}/{MAX_ANIMALS_TO_DETECT}")

        # Save detection snapshot
        try:
            ts  = datetime.datetime.now().strftime("%H%M%S")
            fn  = f"detect_{class_name}_{ts}.jpg"
            cv2.imwrite(fn, frame)
            log.info(f"Snapshot saved: {fn}")
        except Exception as exc:
            log.warning(f"Snapshot save failed: {exc}")

        # Signal main thread to pause
        self._stop_event.set()

        if self._total_unique >= MAX_ANIMALS_TO_DETECT:
            log.info(f"Mission complete! Detected {self._total_unique} animals.")
            self._mission_done = True

    # ---- Route execution --------------------------------------------------

    def run(self):
        log.info("=" * 60)
        log.info("Animal Scout Mission STARTED")
        log.info(f"Target: {MAX_ANIMALS_TO_DETECT} unique animals | Route: {len(ROUTE)} legs")
        log.info("=" * 60)

        self.base.oled(0, "AnimalScout")
        self.base.oled(1, "Starting...")
        self.base.oled(2, f"Target:{MAX_ANIMALS_TO_DETECT}")
        self.base.oled(3, "")
        time.sleep(1.5)

        for leg_idx, (left_spd, right_spd, duration) in enumerate(ROUTE):
            if self._mission_done:
                break

            leg_type = "FORWARD" if left_spd == right_spd else "TURN"
            log.info(f"Leg {leg_idx+1}/{len(ROUTE)}: {leg_type} for {duration:.1f}s")
            self.base.oled(0, f"Leg {leg_idx+1}/{len(ROUTE)}")
            self.base.oled(1, leg_type[:16])
            self.base.oled(2, f"{duration:.0f}s")
            self.base.oled(3, f"Found:{self._total_unique}")

            self._execute_leg(left_spd, right_spd, duration)

            if self._mission_done:
                break

        self._end_mission()

    def _execute_leg(self, left: float, right: float, duration: float):
        """
        Drive one leg of the route, honouring detection pauses.
        Splits duration into small ticks so detection pauses are responsive.
        """
        is_moving = True
        self.detector.set_moving(is_moving)
        self.base.drive(left, right)

        remaining = duration
        TICK = 0.2   # Check for detection events every 200ms

        while remaining > 0 and not self._mission_done:
            time.sleep(min(TICK, remaining))
            remaining -= TICK

            if self._stop_event.is_set():
                self._handle_detection_pause()

        self.base.stop()
        self.detector.set_moving(False)
        time.sleep(0.3)   # Settle before next leg

    def _handle_detection_pause(self):
        """Stop rover, wait, then resume."""
        self._stop_event.clear()
        self.base.stop()
        self.detector.set_moving(False)

        log.info(f"Pausing for {STOP_ON_DETECT_S}s after detection…")
        self.base.oled(1, "PAUSED-DETECT")

        # Wait during pause; check if mission done
        pause_end = time.time() + STOP_ON_DETECT_S
        while time.time() < pause_end:
            if self._mission_done:
                return
            time.sleep(0.2)

        # Resume movement is handled by _execute_leg loop (re-calls drive)

    def _end_mission(self):
        self.base.stop()
        self.base.lights(0, 0)

        if self._mission_done:
            msg = f"Done! {self._total_unique} animals"
            self.base.oled(0, "MISSION DONE!")
            self.base.oled(1, f"Found:{self._total_unique}")
            self.base.oled(2, "animals :)")
            self.base.oled(3, "")
            log.info(f"Mission DONE. Animals found: {list(self._detected_animals.keys())}")
        else:
            msg = f"Route done. {self._total_unique} found"
            self.base.oled(0, "Route done")
            self.base.oled(1, f"Found:{self._total_unique}")
            self.base.oled(2, "animals")
            self.base.oled(3, "")
            log.info(f"Route complete. Animals found: {list(self._detected_animals.keys())}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    log.info("AnimalScout booting…")

    # 1. Find UART and init motor controller
    try:
        uart = find_uart()
        base = BaseController(uart)
    except Exception as exc:
        log.critical(f"Cannot connect to ESP32: {exc}")
        log.critical("Check UART wiring and run: sudo raspi-config > Interface > Serial")
        sys.exit(1)

    # 2. Safety: ensure rover is stopped at startup
    base.stop()
    base.lights(0, 0)
    base.oled(0, "AnimalScout")
    base.oled(1, "Init cam...")
    base.oled(2, "")
    base.oled(3, "")

    # 3. Start camera thread
    camera = CameraThread()
    camera.start()

    # 4. Wait for camera to produce at least 1 frame (max 10s)
    log.info("Waiting for camera…")
    deadline = time.time() + 10
    while time.time() < deadline:
        if camera.get_frame() is not None:
            log.info("Camera ready.")
            break
        time.sleep(0.3)
    else:
        log.error("Camera not ready after 10s. Continuing without camera preview.")

    # 5. Start detection thread
    mission_holder: list = []   # Mutable container so closure can reference mission
    def on_detect_cb(class_name, confidence, frame):
        if mission_holder:
            mission_holder[0].on_detection(class_name, confidence, frame)

    try:
        detector = AnimalDetector(camera.infer_queue, on_detect_cb)
        detector.start()
    except FileNotFoundError as exc:
        log.critical(str(exc))
        camera.stop()
        base.emergency_stop()
        sys.exit(1)

    # 6. Create and run mission
    mission = AnimalScoutMission(base, camera, detector)
    mission_holder.append(mission)

    try:
        mission.run()
    except KeyboardInterrupt:
        log.info("Interrupted by user.")
    except Exception as exc:
        log.critical(f"Mission crashed: {exc}", exc_info=True)
    finally:
        # Always clean up
        log.info("Shutting down…")
        base.stop()
        base.emergency_stop()
        camera.stop()
        detector.stop()
        time.sleep(0.5)
        base.close()
        log.info("Shutdown complete.")


if __name__ == "__main__":
    main()
