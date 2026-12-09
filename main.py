import cv2 as cv
import numpy as np
import mediapipe as mp

cam = cv.VideoCapture(0)
BRANCO = (255, 255, 255)

while True:

    ok, frame = cam.read()

    if not ok:
        print("Nenhum frame encontrado")

    # inverte a imagem
    cv.flip(frame,1)

    # calcula o centro do video e adiciona uma mira
    altura, largura = frame.shape[:2] # o frame.shape nos retorna x, y e cores; quando fazemos [:2] pegamos só o x e y e agregamos a altura e largura
    centro = (largura // 2, altura // 2)
    cv.circle(frame, centro, 30, BRANCO, 2)
    cv.line(frame, (centro[0] - 30, centro[1]),(centro[0] + 30, centro[1]), BRANCO, 2)
    cv.line(frame, (centro[0], centro[1] - 30),(centro[0], centro[1] + 30), BRANCO, 2)

    # adiciona texto no video
    cv.putText(frame, "teste", ((largura // 2) - 30, 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, BRANCO, 2)

    cv.imshow("diagnostico de folhas", frame)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv.destroyAllWindows()