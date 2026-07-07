import cv2
import json
import numpy as np
import torch
import torch.nn.functional as F
from collections import deque, Counter, defaultdict
from torchvision import transforms
from PIL import Image
from card_cnn import CardClassifierCNN


IMG_SIZE        = 128
MIN_CARD_AREA   = 4_000
MAX_CARD_AREA   = 150_000
ASPECT_LO       = 0.50
ASPECT_HI       = 0.90
CONF_THRESHOLD  = 0.60
SMOOTH_WINDOW   = 20
SMOOTH_AGREE    = 0.60
GRID_SIZE       = 80

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

normalize = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


def order(pts):
    pts = pts.reshape(4, 2).astype(np.float32)
    s   = pts.sum(axis=1)
    d   = np.diff(pts, axis=1).ravel()
    return np.array([
        pts[np.argmin(s)],
        pts[np.argmin(d)],
        pts[np.argmax(s)],
        pts[np.argmax(d)],
    ], dtype=np.float32)


def pwarp(frame, contour, out_w=128, out_h=128):
    eps  = 0.02 * cv2.arcLength(contour, True)
    poly = cv2.approxPolyDP(contour, eps, True)
    if len(poly) != 4:
        return None
    src    = order(poly)
    dst    = np.array([[0,0],[out_w-1,0],[out_w-1,out_h-1],[0,out_h-1]], dtype=np.float32)
    M      = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(frame, M, (out_w, out_h))
    h, w   = warped.shape[:2]
    if w > h:
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
    return warped


def segment(gray):
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    thresh  = cv2.adaptiveThreshold(blurred, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 10)
    kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed  = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    good = []
    for c in contours:
        area = cv2.contourArea(c)
        if not (MIN_CARD_AREA < area < MAX_CARD_AREA):
            continue
        x, y, w, h = cv2.boundingRect(c)
        aspect = w / h if h > 0 else 0
        if not (ASPECT_LO < aspect < ASPECT_HI or ASPECT_LO < 1/aspect < ASPECT_HI):
            continue
        harea = cv2.contourArea(cv2.convexHull(c))
        if harea == 0 or (area / harea) < 0.80:
            continue
        good.append(c)
    return good


def poskey(contour):
    x, y, w, h = cv2.boundingRect(contour)
    cx, cy = x + w // 2, y + h // 2
    return f"{cx // GRID_SIZE}_{cy // GRID_SIZE}"


class CardDetector:

    def __init__(self, model_path: str, class_map_path: str):
        with open(class_map_path) as f:
            c2i = json.load(f)
        self.idx_to_label = {v: k for k, v in c2i.items()}

        self.model = CardClassifierCNN(num_classes=len(c2i)).to(DEVICE)
        self.model.load_state_dict(
            torch.load(model_path, map_location=DEVICE, weights_only=True)
        )
        self.model.eval()
        self.history = defaultdict(lambda: deque(maxlen=SMOOTH_WINDOW))

    def croplabel(self, bgr_crop):
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb).resize((IMG_SIZE, IMG_SIZE))

        blabel, best_conf = None, 0.0
        for angle in [0, 90, 180, 270]:
            rotated = pil.rotate(angle)
            tensor  = normalize(rotated).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                probs = F.softmax(self.model(tensor), dim=1)[0]
            conf, idx = probs.max(0)
            if conf.item() > best_conf:
                best_conf  = conf.item()
                blabel = self.idx_to_label[idx.item()]

        return blabel, best_conf

    def detect(self, frame):
        gray     = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        contours = segment(gray)
        detections    = []
        seenposkeys = set()

        for c in contours:
            crop = pwarp(frame, c)
            if crop is None:
                continue
            label, conf = self.croplabel(crop)
            if conf < CONF_THRESHOLD:
                continue

            pk = poskey(c)
            seenposkeys.add(pk)
            self.history[pk].append(label)
            detections.append({"label": label, "conf": conf,"contour": c, "pos_key": pk})

        for pk in list(self.history.keys()):
            if pk not in seenposkeys:
                h = self.history[pk]
                if h:
                    h.popleft()
                if not h:
                    del self.history[pk]

        stable     = []
        pksstable = set()
        for pk, hist in self.history.items():
            if len(hist) == SMOOTH_WINDOW:
                top_label, top_count = Counter(hist).most_common(1)[0]
                if top_count / SMOOTH_WINDOW >= SMOOTH_AGREE:
                    stable.append(top_label)
                    pksstable.add(pk)

        annotated = frame.copy()
        for d in detections:
            is_stable = d["pos_key"] in pksstable
            color = (0, 255, 0) if is_stable else (0, 165, 255)
            cv2.drawContours(annotated, [d["contour"]], -1, color, 2)
            x, y, _, _ = cv2.boundingRect(d["contour"])
            cv2.putText(annotated, f"{d['label']} {d['conf']:.0%}",
                        (x, max(y - 8, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        return detections, stable, annotated