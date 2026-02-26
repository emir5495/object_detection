import cv2
from ultralytics import YOLO
import time

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture("deneme1.mp4")

prev_time = time.time()

while True :
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame , verbose=False)

    for r in results:
        boxes = r.boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            conf  = float(box.conf[0])

            if model.names[cls_id] == "car":
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

    #FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    cv2.putText(frame, f"FPS: {int(fps)}",  (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0) ,2)

    frame = cv2.resize(frame, (1080, 720))
    cv2.imshow("Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
