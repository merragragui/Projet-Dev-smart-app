"""Prétraitement (CLAHE) et dégradations d'éclairage pour tester la robustesse. Images BGR (cv2)."""
import cv2
import numpy as np


def clahe(img):
    gris = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    out = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gris)
    return out if img.ndim == 2 else cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def _clip(a):
    return np.clip(a, 0, 255).astype(np.uint8)


def sombre(img):
    return _clip(img.astype(np.float32) * 0.7)


def clair(img):
    return _clip(img.astype(np.float32) * 1.3)


def ombre(img):
    h, w = img.shape[:2]
    grad = np.tile(np.linspace(1.0, 0.5, w, dtype=np.float32), (h, 1))
    if img.ndim == 3:
        grad = grad[:, :, None]
    return _clip(img.astype(np.float32) * grad)


def flou(img):
    return cv2.GaussianBlur(img, (5, 5), 0)


DEGRADATIONS = {"sombre_-30%": sombre, "clair_+30%": clair, "ombre": ombre, "flou": flou}
