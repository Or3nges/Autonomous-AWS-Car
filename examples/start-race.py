import cv2
import numpy as np

def detect_yellow_line(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Geel detectie in HSV
    lower_yellow = np.array([20, 100, 100])
    upper_yellow = np.array([30, 255, 255])
    mask = cv2.inRange(hsv, lower_yellow, upper_yellow)

    # Momenten om het midden van de gele lijn te vinden
    moments = cv2.moments(mask)
    if moments["m00"] > 0:
        cx = int(moments["m10"] / moments["m00"])
        return cx, mask
    return None, mask

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    height, width, _ = frame.shape
    roi = frame[int(height/2):, :]  # Alleen onderste helft analyseren

    cx, mask = detect_yellow_line(roi)

    if cx is not None:
        center_x = width // 2
        error = cx - center_x
        print(f"Afwijking van het midden: {error}")

        # :point_right: Hier stuur je de motoren aan op basis van `error`
        # Bijvoorbeeld: stuur = pid_controller(error)

    # Debug: beeld tonen
    cv2.imshow("Mask", mask)
    cv2.imshow("Frame", roi)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()