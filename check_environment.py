import sys
import tensorflow as tf
import cv2
import numpy as np
import pandas as pd
import sklearn
import matplotlib

print("Python:", sys.version)
print("TensorFlow:", tf.__version__)
print("OpenCV:", cv2.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Matplotlib:", matplotlib.__version__)

print("\nAvailable devices:")
print(tf.config.list_physical_devices())

print("\nEnvironment setup successful!")