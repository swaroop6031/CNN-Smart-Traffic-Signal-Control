from ultralytics import YOLO
import cv2

# --------------------------------------------------
# Load trained model
# --------------------------------------------------
model = YOLO(r"runs/detect/train3/weights/best.pt")

# --------------------------------------------------
# Choose one test image
# Change the image name if needed
# --------------------------------------------------
image_path = r"E:\TY\Sem VI\CTAIML\Traffic Vehicle Object Detection Dataset\Traffic Dataset\images\test\00 (222).jpg"

# --------------------------------------------------
# Run prediction
# --------------------------------------------------
results = model.predict(
    source=image_path,
    conf=0.05
)

result = results[0]

# --------------------------------------------------
# Read original image
# --------------------------------------------------
img = cv2.imread(image_path)

if img is None:
    raise ValueError("Could not read image")

height, width, _ = img.shape

# --------------------------------------------------
# Initialize lane counts
# --------------------------------------------------
lane1 = 0
lane2 = 0
lane3 = 0

# --------------------------------------------------
# Process detections
# class 0 = car
# class 1 = license_plate
# --------------------------------------------------
for box in result.boxes:
    class_id = int(box.cls[0])

    # Ignore license plates
    if class_id != 0:
        continue

    # Bounding box coordinates
    x1, y1, x2, y2 = map(int, box.xyxy[0])

    # Center of bounding box
    x_center = (x1 + x2) / 2

    # --------------------------------------------------
    # Determine lane based on x position
    # --------------------------------------------------
    if x_center < width / 3:
        lane1 += 1
        lane_name = "Lane 1"
        color = (255, 0, 0)      # Blue

    elif x_center < 2 * width / 3:
        lane2 += 1
        lane_name = "Lane 2"
        color = (0, 255, 0)      # Green

    else:
        lane3 += 1
        lane_name = "Lane 3"
        color = (0, 0, 255)      # Red

    # Draw vehicle box
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

    # Draw lane label
    cv2.putText(
        img,
        lane_name,
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )

# --------------------------------------------------
# Draw lane division lines
# --------------------------------------------------
line1_x = width // 3
line2_x = 2 * width // 3

cv2.line(img, (line1_x, 0), (line1_x, height), (0, 255, 255), 2)
cv2.line(img, (line2_x, 0), (line2_x, height), (0, 255, 255), 2)

# --------------------------------------------------
# Green Signal Time Formula
# T = 15 + 2N
# --------------------------------------------------
lane1_green = 15 + 2 * lane1
lane2_green = 15 + 2 * lane2
lane3_green = 15 + 2 * lane3

from ultralytics import YOLO
import cv2

# --------------------------------------------------
# Load trained model
# --------------------------------------------------
model = YOLO(r"runs/detect/train3/weights/best.pt")

# --------------------------------------------------
# Choose one test image
# Change the image name if needed
# --------------------------------------------------
image_path = r"D:\CTAIML\Traffic Vehicle Object Detection\Traffic Dataset\images\test\00 (222).jpg"

# --------------------------------------------------
# Run prediction
# --------------------------------------------------
results = model.predict(
    source=image_path,
    conf=0.05
)

result = results[0]

# --------------------------------------------------
# Read original image
# --------------------------------------------------
img = cv2.imread(image_path)

if img is None:
    raise ValueError("Could not read image")

height, width, _ = img.shape

# --------------------------------------------------
# Initialize lane counts
# --------------------------------------------------
lane1 = 0
lane2 = 0
lane3 = 0

# --------------------------------------------------
# Process detections
# class 0 = car
# class 1 = license_plate
# --------------------------------------------------
for box in result.boxes:
    class_id = int(box.cls[0])

    # Ignore license plates
    if class_id != 0:
        continue

    # Bounding box coordinates
    x1, y1, x2, y2 = map(int, box.xyxy[0])

    # Center of bounding box
    x_center = (x1 + x2) / 2

    # --------------------------------------------------
    # Determine lane based on x position
    # --------------------------------------------------
    if x_center < width / 3:
        lane1 += 1
        lane_name = "Lane 1"
        color = (255, 0, 0)      # Blue

    elif x_center < 2 * width / 3:
        lane2 += 1
        lane_name = "Lane 2"
        color = (0, 255, 0)      # Green

    else:
        lane3 += 1
        lane_name = "Lane 3"
        color = (0, 0, 255)      # Red

    # Draw vehicle box
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

    # Draw lane label
    cv2.putText(
        img,
        lane_name,
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )

# --------------------------------------------------
# Draw lane division lines
# --------------------------------------------------
line1_x = width // 3
line2_x = 2 * width // 3

cv2.line(img, (line1_x, 0), (line1_x, height), (0, 255, 255), 2)
cv2.line(img, (line2_x, 0), (line2_x, height), (0, 255, 255), 2)

# --------------------------------------------------
# Green Signal Time Formula
# T = 15 + 2N
# --------------------------------------------------
lane1_green = 15 + 2 * lane1
lane2_green = 15 + 2 * lane2
lane3_green = 15 + 2 * lane3

# --------------------------------------------------
# Waiting Time Calculation
# --------------------------------------------------
lane1_wait = lane2_green + lane3_green
lane2_wait = lane1_green + lane3_green
lane3_wait = lane1_green + lane2_green

# --------------------------------------------------
# Print in terminal
# --------------------------------------------------
print(f"Lane 1: {lane1} cars -> Green {lane1_green}s -> Wait {lane1_wait}s")
print(f"Lane 2: {lane2} cars -> Green {lane2_green}s -> Wait {lane2_wait}s")
print(f"Lane 3: {lane3} cars -> Green {lane3_green}s -> Wait {lane3_wait}s")

# --------------------------------------------------
# Show lane-wise info on image
# --------------------------------------------------
cv2.putText(img,
            f"Lane 1: {lane1} cars | Green: {lane1_green}s | Wait: {lane1_wait}s",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2)

cv2.putText(img,
            f"Lane 2: {lane2} cars | Green: {lane2_green}s | Wait: {lane2_wait}s",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2)

cv2.putText(img,
            f"Lane 3: {lane3} cars | Green: {lane3_green}s | Wait: {lane3_wait}s",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2)

# --------------------------------------------------
# Save output image
# --------------------------------------------------
output_path = "traffic_output.jpg"
cv2.imwrite(output_path, img)

print("\nSaved output image as:", output_path)

# --------------------------------------------------
# Show final result window
# --------------------------------------------------
cv2.imshow("Smart Traffic Signal System", img)
cv2.waitKey(0)
cv2.destroyAllWindows()