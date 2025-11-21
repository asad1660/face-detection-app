import os
import cv2
import numpy as np
import gradio as gr
from ultralytics import YOLO
from insightface.app import FaceAnalysis

# ----------------------------
# PATHS
# ----------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KNOWN_DIR = os.path.join(ROOT_DIR, "src", "assets")
MODEL_PATH = os.path.join(ROOT_DIR, "yolov8n-face.pt")

print("\n========== PATH DEBUG ==========")
print("ROOT_DIR:", ROOT_DIR)
print("KNOWN_DIR:", KNOWN_DIR)
print("MODEL_PATH:", MODEL_PATH)
print("================================\n")

# ----------------------------
# LOAD YOLO
# ----------------------------
print("Loading YOLO model...")
yolo = YOLO(MODEL_PATH)
print("YOLO loaded successfully.")

# ----------------------------
# LOAD INSIGHTFACE
# ----------------------------
print("Loading InsightFace model...")
app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0, det_size=(640, 640))
print("InsightFace loaded successfully.")

# ----------------------------
# LOAD KNOWN FACES
# ----------------------------
def load_known_faces():
    print("\n========== LOADING KNOWN FACES ==========")
    embeddings, names = [], []

    for file in os.listdir(KNOWN_DIR):
        if not file.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        name = os.path.splitext(file)[0]
        path = os.path.join(KNOWN_DIR, file)
        print(f" → Loading {path}")

        img = cv2.imread(path)
        if img is None:
            print(f" !! Failed to load known face {path}")
            continue

        faces = app.get(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if len(faces) == 0:
            print(f" !! No face detected in known image: {path}")
            continue

        embeddings.append(faces[0].embedding)
        names.append(name)

    print("Loaded known faces:", names)
    print("==========================================\n")
    return embeddings, names


known_embeddings, known_names = load_known_faces()


# ----------------------------
# FACE RECOGNITION
# ----------------------------
def recognize_face(image):
    print("\n=============== RECOGNIZE CALL ===============")

    if image is None:
        return "No image", None

    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

    img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # ---- YOLO DETECTION ----
    results = yolo(img)[0]
    if len(results.boxes) == 0:
        return "No face detected", image

    x1, y1, x2, y2 = map(int, results.boxes.xyxy[0])
    print("YOLO face box:", (x1, y1, x2, y2))

    # -------------------------------------------------------
    # 🔥 FIXED: USE INSIGHTFACE ALIGNED CROP (BEST POSSIBLE)
    # -------------------------------------------------------
    all_faces = app.get(img[:, :, ::-1])  # full RGB

    if len(all_faces) == 0:
        print("InsightFace failed on full frame")
        return "Face embedding failed", image

    # Match YOLO bbox with InsightFace bbox (IoU)
    best_face, best_iou = None, 0

    for f in all_faces:
        fx1, fy1, fx2, fy2 = f.bbox.astype(int)

        xx1 = max(x1, fx1)
        yy1 = max(y1, fy1)
        xx2 = min(x2, fx2)
        yy2 = min(y2, fy2)

        inter = max(0, xx2 - xx1) * max(0, yy2 - yy1)
        union = (x2 - x1)*(y2 - y1) + (fx2 - fx1)*(fy2 - fy1) - inter
        iou = inter / union if union > 0 else 0

        if iou > best_iou:
            best_iou = iou
            best_face = f

    if best_face is None:
        print("No aligned face found")
        return "Face embedding failed", image

    emb = best_face.embedding
    print("Aligned embedding shape:", emb.shape)

    # ----------------------------
    # COMPARE WITH KNOWN FACES
    # ----------------------------
    distances = [np.linalg.norm(emb - k) for k in known_embeddings]
    best_idx = int(np.argmin(distances))
    best_dist = distances[best_idx]

    print("Distances:", distances)

    THRESHOLD = 1.1

    if best_dist < THRESHOLD:
        result_text = f"Match: {known_names[best_idx]} (dist={best_dist:.2f})"
    else:
        result_text = f"Unknown (dist={best_dist:.2f})"

    # Draw box
    out = image.copy()
    cv2.rectangle(out, (x1, y1), (x2, y2), (0,255,0), 2)
    cv2.putText(out, result_text, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    return result_text, out


# ----------------------------
# INPUT WRAPPER
# ----------------------------
def decide_input(upload_img, camera_img):
    print("\n========= INPUT DEBUG =========")
    print("Upload:", upload_img is not None)
    print("Camera:", camera_img is not None)
    print("================================")

    if camera_img is not None:
        return recognize_face(camera_img)
    if upload_img is not None:
        return recognize_face(upload_img)

    return "No image", None


# ----------------------------
# GRADIO UI
# ----------------------------
demo = gr.Interface(
    fn=decide_input,
    inputs=[
        gr.Image(type="numpy", label="Upload Image"),
        gr.Image(type="numpy", label="Camera", streaming=True),
    ],
    outputs=[
        gr.Text(label="Result"),
        gr.Image(type="numpy")
    ],
    title="Face Recognition (YOLO + InsightFace)",
    description="Upload or use camera",
)

if __name__ == "__main__":
    print("\n========== STARTING GRADIO ==========")
    demo.launch()
