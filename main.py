import cv2
from ultralytics import YOLO
import time
CONF = 0.4
model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture("deneme1.mp4")
start_time =time.time()
last_log_time = start_time
frames_since_log = 0
prev_time = time.time()
seen_ids = set()
total_unique_cars = 0
while True :
    ret, frame = cap.read()
    if not ret:
        break

    frames_since_log += 1
    car_count = 0
    car_id = next(k for k, v in model.names.items() if v == "car")
    results = model.track(frame ,persist=True ,classes=[car_id], conf=CONF, verbose=False)


    for r in results:
        for box  in r.boxes:
                cls_id = int(box.cls[0])
                if model.names[cls_id] != "car":
                   continue

                car_count += 1

                if box.id is not None:
                    tid = int(box.id[0])
                    if tid not in seen_ids:
                        seen_ids.add(tid)
                        total_unique_cars += 1

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

                if box.id is not None:
                    cv2.putText(frame, f"ID:{tid}", (x1,y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    #FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time
    cv2.putText(frame, f"FPS: {int(fps)}",  (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0) ,2)
    #log
    now = time.time()
    if now - last_log_time >= 1.0:
       elapsed = now - start_time
       fps_1s = frames_since_log / (now - last_log_time)
       print(f"t={elapsed:5.1f}s | fps~{fps_1s:4.1f} | cars_frame={car_count} | total_unique={total_unique_cars}")
       last_log_time = now
       frames_since_log = 0

    frame = cv2.resize(frame, (1080, 720))
    cv2.imshow("Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
