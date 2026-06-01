from pathlib import Path
import cv2
import matplotlib.pyplot as plt

# --------------------------------------------------
# Dataset Paths
# --------------------------------------------------
DATA_DIR = Path(
    r"E:\TY\Sem VI\CTAIML\Traffic Vehicle Object Detection Dataset\Traffic Dataset"
)

TRAIN_IMAGES_DIR = DATA_DIR / "images" / "train"
TRAIN_LABELS_DIR = DATA_DIR / "labels" / "train"

# --------------------------------------------------
# Select First Image
# --------------------------------------------------
image_files = list(TRAIN_IMAGES_DIR.glob("*.png"))

if len(image_files) == 0:
    raise FileNotFoundError("No PNG images found in train images folder")

img_path = image_files[0]
label_path = TRAIN_LABELS_DIR / f"{img_path.stem}.txt"

if not label_path.exists():
    raise FileNotFoundError(f"Label file not found: {label_path}")

print("Image Path:", img_path)
print("Label Path:", label_path)

# --------------------------------------------------
# Read Image
# --------------------------------------------------
img = cv2.imread(str(img_path))

if img is None:
    raise ValueError(f"Could not read image: {img_path}")

# Convert BGR to RGB for plotting
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

height, width, _ = img.shape

print("Image Shape:", img.shape)

# --------------------------------------------------
# Lane Counts
# --------------------------------------------------
lane1 = 0
lane2 = 0
lane3 = 0

# --------------------------------------------------
# Read Label File
# Dataset classes:
# 0 = car
# 1 = license_plate
# --------------------------------------------------
with open(label_path, "r") as file:
    lines = file.readlines()

# --------------------------------------------------
# Process Each Object
# --------------------------------------------------
for line in lines:
    data = line.strip().split()

    class_id = int(data[0])

    # Ignore license plate class
    if class_id != 0:
        continue

    # Convert YOLO normalized coordinates to image coordinates
    x_center = float(data[1]) * width
    y_center = float(data[2]) * height
    box_width = float(data[3]) * width
    box_height = float(data[4]) * height

    x1 = int(x_center - box_width / 2)
    y1 = int(y_center - box_height / 2)
    x2 = int(x_center + box_width / 2)
    y2 = int(y_center + box_height / 2)

    # --------------------------------------------------
    # Determine Lane
    # --------------------------------------------------
    if x_center < width / 3:
        lane1 += 1
        lane_name = "Lane 1"
        box_color = (255, 0, 0)      # Red
    elif x_center < 2 * width / 3:
        lane2 += 1
        lane_name = "Lane 2"
        box_color = (0, 255, 0)      # Green
    else:
        lane3 += 1
        lane_name = "Lane 3"
        box_color = (0, 0, 255)      # Blue

    # Draw bounding box
    cv2.rectangle(img, (x1, y1), (x2, y2), box_color, 3)

    # Draw label
    cv2.putText(
        img,
        f"Car - {lane_name}",
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        box_color,
        2
    )

# --------------------------------------------------
# Draw Lane Division Lines
# --------------------------------------------------
line1_x = int(width / 3)
line2_x = int(2 * width / 3)

cv2.line(img, (line1_x, 0), (line1_x, height), (255, 255, 0), 2)
cv2.line(img, (line2_x, 0), (line2_x, height), (255, 255, 0), 2)

# --------------------------------------------------
# Calculate Signal Time for Each Lane
# --------------------------------------------------
lane1_time = 15 + 2 * lane1
lane2_time = 15 + 2 * lane2
lane3_time = 15 + 2 * lane3

print(f"Lane 1: {lane1} vehicles -> {lane1_time} seconds")
print(f"Lane 2: {lane2} vehicles -> {lane2_time} seconds")
print(f"Lane 3: {lane3} vehicles -> {lane3_time} seconds")

# --------------------------------------------------
# Show Summary Text
# --------------------------------------------------
summary_text = [
    f"Lane 1: {lane1} vehicles -> {lane1_time}s",
    f"Lane 2: {lane2} vehicles -> {lane2_time}s",
    f"Lane 3: {lane3} vehicles -> {lane3_time}s"
]

y_pos = 30
for text in summary_text:
    cv2.putText(
        img,
        text,
        (10, y_pos),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )
    y_pos += 35

# --------------------------------------------------
# Show Final Output
# --------------------------------------------------
plt.figure(figsize=(14, 8))
plt.imshow(img)
plt.title("Smart Traffic Signal System - Lane Wise Vehicle Count")
plt.axis("off")
plt.show()