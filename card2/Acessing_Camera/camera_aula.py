import cv2
import sys

s = 0
# fonte do video
if len(sys.argv) > 1:
    s = sys.argv[1]
# se o argumento for 0 entao usa camera do commputador

source = cv2.VideoCapture(s)
# captura a camera

win_name = 'Camera'
cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
# nome da janela
while cv2.waitKey(1) != 27: 
    # fica em um alaço ate pressionar a tecla 'esc'
# 27 por que é o codigo da tecla em ASCII
    has_frame, frame = source.read()
    # le frame a cada iter do while
    if not has_frame:
        break
    cv2.imshow(win_name, frame)
    # mostra na tela

source.release()
cv2.destroyWindow(win_name)
# mata a janela