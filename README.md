# SmartCart Vision — Live USB Camera + Item Counting (v2)

**This is a functional prototype with a real ONNX inference path, a documented Raspberry Pi USB camera path, and a shopping-list counter.** Real-time speed and grocery detection accuracy on an actual Raspberry Pi/camera have NOT yet been validated. The repository also contains a **fully working synthetic demo** that does not require a camera, Pi, or model download.

## Architecture

```text
USB webcam on Raspberry Pi (V4L2) / laptop webcam / MP4
       |
       v
OpenCV VideoCapture -> individual frames -> letterbox/RGB normalize
       |
       v
hYOLO V4 grocery ONNX runtime -> category IDs + bounding boxes
       |
       v
NMS + class-aware temporal tracking -> confirmed track IDs
       |
       v
Virtual entry/exit line + debounce + dwell (OR manual add/remove)
       |
       v
Shopping list (quantity by class ID) + catalog/known subtotal
       |
       +---- live preview with bounding boxes and cart panel
       +---- cart_events.csv + detections.csv
       +---- cart_snapshot.json (updated each event)
       +---- cart.sqlite3 (sessions, product catalog, events)
       +---- cart_preview.mp4
```

**This uses the custom [`zrmarine/hierarchical-grocery-detector`](https://huggingface.co/zrmarine/hierarchical-grocery-detector), NOT the uploaded `yolo26n.pt`.** We are *running pretrained inference*, not training a new YOLO model. The custom model is exported as FP16 ONNX, expects 1024×1024 input, and predicts 323 Norwegian grocery classes. The repo downloads `model.onnx` and `l3_to_coco.json` on its first genuine run. The model is large and may run slowly on the Raspberry Pi 5 CPU.

## 1. Setup (Windows laptop first)

Open PowerShell in the extracted **smartcart_vision** folder:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

If you previously configured a virtual environment, use the existing Python interpreter. The project deliberately imports no camera-specific Raspberry Pi library on Windows.

### Try a complete live-cart simulation with no hardware or model download

```powershell
.\.venv\Scripts\python.exe demo_cart.py
```

This creates a synthetic video, shows a live display containing bounding boxes + a running shopping list, automatically **adds one synthetic item**, then **removes it** when it crosses back over the line. Press **Q** to stop. It also writes `outputs/demo_cart/cart_preview.mp4`, `cart_events.csv` and `cart.sqlite3`. This demo substitutes a trivial color-based detector; **it does not demonstrate grocery-model recognition**.

To run without a display (CI, SSH):

```powershell
.\.venv\Scripts\python.exe demo_cart.py --headless
```

## 2. Run the REAL grocery model on a recorded grocery video

Copy an actual grocery product video into your folder as `my_grocery_video.mp4` and run:

```powershell
.\.venv\Scripts\python.exe live_cart.py --source "my_grocery_video.mp4"
```

Camera/video processing is frame by frame. The first run downloads the official ONNX weights (~213 MB); on later runs it uses the Hugging Face cache. Internet is needed for the initial download, unless you supply `--model` and `--mapping` local files.

**Important:** With the default virtual horizontal line at 50% of frame height, a product moving from **above** the line to **below** is considered an ADD; moving upward is a REMOVE. If the video doesn't show complete crossings, there will be detections but no count changes. The camera must be aimed at a narrow cart entry region (not just the items sitting inside the bin).

Alternative: manually exercise the cart with prerecorded video if crossings are unclear:

```powershell
.\.venv\Scripts\python.exe live_cart.py --source "my_grocery_video.mp4" --count-mode manual
```

Use **N** to cycle through currently confirmed tracked products, **A** to add one, and **R** to subtract one. This mode intentionally disables automatic counting and is useful to prototype the checkout UI while testing detection quality.

### Line settings

* `--axis y` (default) draws a horizontal line. Choose `--axis x` for a vertical line.
* `--line-position 0.5` places it at 50% of frame height or width. Try `0.65` or `0.35` depending on camera angle.
* `--entry-direction positive` means down/right adds; `negative` means up/left adds.
* `--deadband 0.06` ignores the center 6% of the frame surrounding the line; reduces jitter-based false counts.
* `--zone-hits 2` requires two consecutive **inference** frames stably on a side before an event.
* `--tracker-hits 2` requires a detection to be seen more than once before it is considered a valid track.
* `--every 1` processes every frame, which is best for demonstrating fast crossings. On slow hardware use `--every 2`, but you may miss fast items.

Example with a side-mounted entry camera, objects entering left to right:

```powershell
.\.venv\Scripts\python.exe live_cart.py --source "my_grocery_video.mp4" --axis x --entry-direction positive --line-position 0.6
```

## 3. Raspberry Pi 5 + **USB camera** (UVC webcam)

This implementation explicitly supports **USB webcams** with OpenCV + Linux V4L2, without using Picamera2. It is not an implementation for a Raspberry Pi *CSI ribbon camera*. Raspberry Pi's official docs describe the standard USB webcam/V4L2 approach: https://www.raspberrypi.com/documentation/accessories/camera-software.html#use-a-usb-webcam

On Raspberry Pi OS with a desktop, connect your USB camera, then run:

```bash
sudo apt update
sudo apt install -y python3-venv v4l-utils fswebcam libgl1
v4l2-ctl --list-devices
ls /dev/video*
fswebcam -d /dev/video0 /tmp/test-webcam.jpg
```

The device path may be `/dev/video1`, `/dev/video2`, etc. Use the video capture node indicated by `v4l2-ctl`; not every `/dev/video*` is a usable webcam. If you have permission errors, add yourself to the video group with `sudo usermod -aG video "$USER"`, then sign out/in.

Install Python dependencies using a 64-bit Raspberry Pi OS and a Python/ONNX Runtime combination with **available ARM64 wheels**:

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
```

**Test the USB camera first WITHOUT loading hYOLO:**

```bash
./.venv/bin/python camera_check.py --source /dev/video0 --backend v4l2 \
  --width 640 --height 480
```

This shows a live preview and saves `outputs/camera_test.jpg` when the test ends. To check over SSH without a desktop, add `--headless`. You can use this to troubleshoot the USB port, V4L2 node, camera resolution, or permissions independently of ONNX inference.

**Real USB camera + live cart:**

```bash
./.venv/bin/python live_cart.py \
  --source /dev/video0 --backend v4l2 \
  --fourcc MJPG --camera-width 640 --camera-height 480 \
  --camera-fps 30 --axis y --line-position 0.5 \
  --entry-direction positive
```

For a screenless Pi accessed over SSH, add `--headless` and optionally `--no-save-video`. This still logs events, SQLite and JSON snapshots; `--no-save-video` skips expensive MP4 encoding.

```bash
./.venv/bin/python live_cart.py --source /dev/video0 --backend v4l2 \
  --camera-width 640 --camera-height 480 --headless --no-save-video
```

If ONNX Runtime wheel installation fails on Pi OS, do **not** assume camera code is broken. Check that your OS is 64-bit, and use a supported Python/ONNX runtime build. A much smaller edge-friendly detection model may be required for practical real-time performance on Raspberry Pi 5. Reducing camera capture resolution does not change the custom model's fixed 1024×1024 inference input.

### Windows USB camera

```powershell
.\.venv\Scripts\python.exe live_cart.py --source 0 --backend dshow
```

Or leave the backend as `auto`. `--source 1` selects another connected camera.

## 4. Product identification and pricing (IMPORTANT)

The model's output `category_id` is a dataset identifier. It is **NOT a retail UPC/barcode/SKU**. The official `l3_to_coco.json` provides numeric ID mapping, not verified US product names and prices. For this reason, an unknown product is displayed as `Unmapped ID 34` and has an unknown price. Its quantity is still counted; the screen displays *known subtotal* and *unpriced item count* separately instead of pretending the purchase total is known.

To supply verified labels, build a custom category-to-product catalog:

```json
{
  "34": {"name": "Product A (verified mapping only)", "sku": "YOUR-RETAIL-SKU", "price_cents": 349}
}
```

The included `examples/product_catalog.example.json` contains **only deliberately fictitious demo data**, not a verified mapping. Do not present it as a real product or charge a customer with it.

```powershell
.\.venv\Scripts\python.exe live_cart.py --source 0 --catalog examples\product_catalog.example.json
```

Price is stored in **integer cents** (349 for $3.49) to avoid floating-point errors. `cart.sqlite3` contains a product table for the provided catalog and a persistent event log. Each program run starts a **new shopping session and an empty in-memory cart**, and the SQLite session ID allows you to distinguish runs.

## 5. What files are saved?

The default real-model run writes into `outputs/live_cart/`:

| Filename | Contents |
|---|---|
| `cart_preview.mp4` | Recorded frames with detector boxes, a crossing line, and shopping cart dashboard |
| `detections.csv` | One row per detected object per inferred frame |
| `cart_events.csv` | Only ADD/REMOVE events: track, category ID, quantity, known subtotal |
| `cart_snapshot.json` | Last basket state; updated after every ADD/REMOVE, safe for a future Flask UI |
| `cart.sqlite3` | Persisted product catalog, session records, and item event history |

`cart_events.csv` and `cart_snapshot.json` are **overwritten for each new run** in that output folder, while the SQLite database retains previous sessions' events. Use `--output-dir outputs/trial_2` for a separate experiment.

The old `detect_video.py` is still included for simple detection-only runs, now with explicit V4L2 backend options:

```bash
python detect_video.py --source /dev/video0 --backend v4l2 --show
```

The old `evaluate.py` is still included to calculate frame-based detection precision/recall/F1 against your own labeled video frames.

## 6. Design choices and honest limitations

* **Tracked events vs per-frame counts:** one object seen for 40 frames remains one object. An ADD is generated only after a track is seen stably on both sides of a line. An exit crossing subtracts the quantity; negative quantities are prevented.
* **Confirm detections before events:** tentative detections don't change the cart.
* **Debounce near the line:** the deadband helps prevent repeated adds/removes due to confidence or bounding-box jitter.
* **Conservative tracking:** object-association uses category-matched IoU and an optional center-distance fallback for fast motion. It is *not* robust re-identification. Identity switches, label flips, and occlusion can still cause missed or false events.
* **Calibrated camera placement:** install the camera so it sees the cart opening, both sides of the line, and an object's travel direction. A camera aimed only at objects sitting in the bin cannot reliably determine entry/exit events.
* **No checkout without verification:** a single RGB camera does not prove the customer physically placed the item in the basket. The current counter is a research prototype. Use a weight sensor, RFID/barcode, or explicit confirmation for a production checkout flow.
* **Norwegian domain shift:** the pretrained detector was evaluated on Norwegian retail shelf images, not US in-cart video. Plan to evaluate/fine-tune on your own product images. The 323 categories are not universal products.
* **Latency:** the model is FP16, 1024px and relatively large; real-time performance on Pi CPU is unverified. Model inference may fall behind live camera frames. A smaller model or external acceleration could be necessary.
* **Camera not physically tested:** hardware integration uses standard V4L2/OpenCV APIs but no actual Pi or USB camera was available for hardware validation here.

## Source files

| File | Role |
|---|---|
| `live_cart.py` | **Main:** image streaming, realtime checkout preview, run loop, manual controls, event logging |
| `camera.py` | V4L2 USB webcam, Windows camera, prerecorded video source adapter |
| `camera_check.py` | Camera-only diagnostic preview, no model download or GPU needed |
| `grocery_detector.py` | Official hYOLO-compatible ONNX frame preprocessing, detection, NMS |
| `tracking.py` | Cross-frame identity association (IoU and motion fallback) |
| `cart_events.py` | Entry/exit hysteresis, stable-side logic, product catalog, running quantities |
| `checkout_db.py` | SQLite catalog/session/event database |
| `demo_cart.py` | **Hardware-free synthetic demonstration** of the UI and count logic |
| `detect_video.py` | Older detection-only MP4/webcam command, now V4L2-capable |
| `evaluate.py` | Original evaluation helper for detection metrics |
| `tests/test_cart.py` | Automated ADD/REMOVE, database, simulated video, image output tests |
| `tests/test_vision.py` | Original preprocessing, ONNX decoding, video and precision tests |

## Original upstream source

[hYOLO V4 model card](https://huggingface.co/zrmarine/hierarchical-grocery-detector). MIT-licensed third-party model. Remember to cite the model author's work in your design report.
