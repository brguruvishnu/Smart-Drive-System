# detection_utils.py
import numpy as np
from scipy.spatial import distance as dist

def eye_aspect_ratio(eye):
    # eye is a list of 6 (x,y) tuples
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    if C == 0:
        return 0.0
    return (A + B) / (2.0 * C)
