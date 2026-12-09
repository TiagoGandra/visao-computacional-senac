import cv2 as cv
import numpy as np
import mediapipe as mp

cam = cv.VideoCapture(0)

while True:

    ok, frame = cam.read()

    if not ok:
        print("Nenhum frame encontrado")

    cv.imshow("diagnostico de folhas", frame)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv.destroyAllWindows()