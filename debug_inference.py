import cv2
import numpy as np
import onnxruntime as ort

# 1. Load image and test raw ONNX output
image_path = "path_to_images/00cc2b75cddd.png"
img = cv2.imread(image_path)

# CRITICAL CHECK: Are you converting BGR to RGB?
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img_resized = cv2.resize(img_rgb, (224, 224))

# Normalization (Standard ImageNet)
input_data = img_resized.astype(np.float32) / 255.0
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
input_data = (input_data - mean) / std
input_data = np.transpose(input_data, (2, 0, 1))  # Shape: (3, 224, 224)
input_data = np.expand_dims(input_data, axis=0)  # Shape: (1, 3, 224, 224)

# Run ONNX Session
session = ort.InferenceSession("aptos_model.onnx")
input_name = session.get_inputs()[0].name
outputs = session.run(None, {input_name: input_data})

raw_logits = outputs[0][0]
print("Raw Model Outputs (Logits/Probabilities):", raw_logits)
print("Argmax Index:", np.argmax(raw_logits))