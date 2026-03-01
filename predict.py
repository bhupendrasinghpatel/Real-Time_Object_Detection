from ultralytics import YOLO

# Load trained model
model = YOLO("best.pt")

# Predict on image
results = model("test.jpg", save=True)

print("Prediction completed!")