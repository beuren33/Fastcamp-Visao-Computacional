import cv2
import sys
import numpy

# definimos os botoes para cada acao
# imagem normal, borrar, cantos e bordas

PREVIEW  = 0 
BLUR     = 1 
FEATURES = 2 
CANNY    = 3 

feature_params = dict(maxCorners=500, qualityLevel=0.2, minDistance=15, blockSize=9)
#params do detector de cantos
s = 0
# abrindo cam
if len(sys.argv) > 1:
    s = sys.argv[1]


#começa com a imagemm normal
image_filter = PREVIEW
alive = True

#nome janela
win_name = "Camera Filters"
cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
result = None

# fonte da captura 
source = cv2.VideoCapture(s)


while alive:
    has_frame, frame = source.read()
    # le o frame
    if not has_frame:
        # se nao tem quebra 
        break

    frame = cv2.flip(frame, 1)
    # espelha o frame

    if image_filter == PREVIEW:
        result = frame
    elif image_filter == CANNY:
        result = cv2.Canny(frame, 80, 150)
        # detecta os canto e devolve uma imagem preta, com bordas brancas
    elif image_filter == BLUR:
        result = cv2.blur(frame, (13, 13))
        # troca cada pixel pela media de pixels de um block_size
    elif image_filter == FEATURES:
        result = frame
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        #converte para cinza
        corners = cv2.goodFeaturesToTrack(frame_gray, **feature_params)
        # pegando os cantos
        if corners is not None:
            for x, y in numpy.float32(corners).reshape(-1, 2):
                # para cada coordenada de canto desenha um circulo
                cv2.circle(result, (int(x), int(y)), 10, (0, 255, 0), 1)

    cv2.imshow(win_name, result)

    key = cv2.waitKey(1)
    if key == ord("Q") or key == ord("q") or key == 27:
        alive = False
    elif key == ord("C") or key == ord("c"):
        image_filter = CANNY
    elif key == ord("B") or key == ord("b"):
        image_filter = BLUR
    elif key == ord("F") or key == ord("f"):
        image_filter = FEATURES
    elif key == ord("P") or key == ord("p"):
        image_filter = PREVIEW

source.release()
cv2.destroyWindow(win_name)