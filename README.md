# Raspi Rover — Autonomous Animal Scout 🐕🐈🐈‍⬛🐅

An autonomous, ultra-lightweight animal detection rover platform built for the **WaveShare UGV Raspberry Pi** mobile robot. This system implements a computationally efficient machine learning pipeline to autonomously navigate and identify animals, operating safely within the physical limits of the Pi's processing power, memory, and thermal limits.

---

## 🚀 Key Features

* **⚡ Real-Time Async Inference Pipeline:** Utilizes a dedicated frame-dropping queue thread to run inference independently of camera capture, preventing UI and control loop lag.
* **🔧 Highly Optimized CPU Footprint:**
  * **Low-Res Downscaling:** Runs MobileNet-SSD inference on $160 \times 120$ resized frames to minimize CPU cycle consumption.
  * **Smart Frame-Skipping:** Performs inference every $N$-th frame.
  * **Thermal & Physical Safety:** Implements a strict $1.5\text{s}$ minimum interval between inference runs.
  * **Movement-Aware Detection:** Pause inference while moving to minimize false positives due to vibrations and motion blur.
* **🤖 Robust Navigation State Machine:**
  * Pre-programmed closed-loop pathing (default: 4-legged square route).
  * Auto-pauses forward movement immediately upon detecting a target animal.
  * Flashes onboard LEDs and displays real-time statistics on the **OLED** screen.
  * Terminates mission and returns safely to halt status once 4 unique target classes are successfully cataloged.
* **🔌 Direct ESP32 UART Integration:** Directly integrates with lower-level ESP32 controllers using JSON-framed commands for motor drive control, light operations, and OLED rendering.

---

## 🛠️ System Architecture

```mermaid
graph TD
    A[Camera Thread] -->|Raw 320x240 @ 30FPS| B(Inference Queue)
    B -->|Downscale to 160x120| C[Animal Detector Thread]
    C -->|MobileNet-SSD CPU Inference| D{Animal Class Found?}
    D -->|Yes| E[Mission State Machine]
    D -->|No| B
    E -->|UART JSON Commands| F[ESP32 Lower Controller]
    F -->|Motors / Lights / OLED| G[UGV Rover Physical Action]
```

---

## 📁 Repository Structure

* `animal_scout.py` — Core application, containing multi-threaded async camera, detection, UART communication protocols, and route execution state machine.
* `models/` *(External dependency)* — MobileNet-SSD weights and network deploy structure (`deploy.prototxt` & `mobilenet_iter_73000.caffemodel`).
* `.gitignore` — Standard exclusion filters for Python, OS caches, detection logs, and saved `.jpg` snapshots.

---

## 📦 Getting Started

### 1. Prerequisites
Ensure you have the required system interfaces activated on your Raspberry Pi:
```bash
sudo raspi-config
# Go to Interface Options -> Serial Port -> Enable Serial Port hardware, disable login shell
```

### 2. Installation & Setup
Clone the repository and prepare your dependencies:
```bash
# Clone the parent WaveShare repository for models and environments
git clone https://github.com/waveshareteam/ugv_rpi.git
cd ugv_rpi

# Copy or create animal_scout.py within the workspace directory
```

### 3. Usage
Activate your local virtual environment and execute:
```bash
source ugv-env/bin/activate
python3 animal_scout.py
```

---

## ⚙️ Configurable Constants

Within `animal_scout.py`, customize your detection classes, speed, thresholds, and limits:

```python
# Classes to look for (MobileNet-SSD indexes)
ANIMAL_CLASSES = {
    3:  "bird",
    8:  "cat",
    10: "cow",
    12: "dog",
}
MAX_ANIMALS_TO_DETECT = 4       # Ends mission after this count
CONFIDENCE_THRESHOLD  = 0.55    # Filter noise
DRIVE_SPEED           = 0.40    # Base motor power ratio
```

---

## 📄 License
This project is open-source under the MIT License.
