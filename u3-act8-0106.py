
import cv2
import numpy as np

## Samuel Nicola NC 0106

# 1. Cargar imagen a color
img = cv2.imread('Louis Pasteur 0106.jpg', cv2.IMREAD_COLOR)

if img is None:
    print("No se pudo cargar la imagen")
    exit()

cv2.imshow('Imagen original', img)

# 2. Mostrar canales de color AZUL, VERDE y ROJO

azul = img[:, :, 0]
verde = img[:, :, 1]
rojo = img[:, :, 2]

# Crear una imagen negra
ceros = np.zeros(img.shape[:2], dtype=np.uint8)

# Mostrar cada canal con su color correspondiente
canal_azul = cv2.merge([azul, ceros, ceros])
canal_verde = cv2.merge([ceros, verde, ceros])
canal_rojo = cv2.merge([ceros, ceros, rojo])

cv2.imshow('Canal AZUL', canal_azul)
cv2.imshow('Canal VERDE', canal_verde)
cv2.imshow('Canal ROJO', canal_rojo)

# 3. Cargar imagen en escala de grises
face_orig = img.copy()
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 4. Cargar clasificadores
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

eyes_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml'
)

# Verificar clasificadores
if face_cascade.empty() or eyes_cascade.empty():
    print("Error al cargar los clasificadores")
    exit()

# 5. Detectar rostros
faces_detected = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5
)

if len(faces_detected) > 0:

    (x, y, w, h) = faces_detected[0]

    # Dibujar rectangulo del rostro
    resultado = face_orig.copy()

    cv2.rectangle(
        resultado,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    cv2.imshow('Deteccion de rostro', resultado)

    # 6. Detectar ambos ojos
    roi_gray = gray[y:y+h, x:x+w]

    # Tomar la parte superior del rostro
    altura_ojos = int(h * 0.65)
    roi_ojos = roi_gray[0:altura_ojos, :]

    # Dividir el rostro en dos partes
    mitad = w // 2

    lado_izquierdo = roi_ojos[:, 0:mitad]
    lado_derecho = roi_ojos[:, mitad:w]

    # Detectar ojo izquierdo
    ojos_izquierdos = eyes_cascade.detectMultiScale(
        lado_izquierdo,
        scaleFactor=1.03,
        minNeighbors=2,
        minSize=(12, 12)
    )

    # Detectar ojo derecho
    ojos_derechos = eyes_cascade.detectMultiScale(
        lado_derecho,
        scaleFactor=1.03,
        minNeighbors=2,
        minSize=(12, 12)
    )

    # Dibujar ojo izquierdo
    if len(ojos_izquierdos) > 0:
        ex, ey, ew, eh = max(
            ojos_izquierdos,
            key=lambda ojo: ojo[2] * ojo[3]
        )

        cv2.rectangle(
            resultado,
            (x + ex, y + ey),
            (x + ex + ew, y + ey + eh),
            (255, 0, 0),
            2
        )

    # Dibujar ojo derecho
    if len(ojos_derechos) > 0:
        ex, ey, ew, eh = max(
            ojos_derechos,
            key=lambda ojo: ojo[2] * ojo[3]
        )

        cv2.rectangle(
            resultado,
            (x + mitad + ex, y + ey),
            (x + mitad + ex + ew, y + ey + eh),
            (255, 0, 0),
            2
        )

    cv2.imshow('Deteccion de ambos ojos', resultado)

    print("Ojo izquierdo:", len(ojos_izquierdos) > 0)
    print("Ojo derecho:", len(ojos_derechos) > 0)

    # 7. Rotar imagen
    rows, cols = gray.shape[:2]

    angle = 15

    M = cv2.getRotationMatrix2D(
        (cols / 2, rows / 2),
        angle,
        1
    )

    img_rotated = cv2.warpAffine(
        face_orig,
        M,
        (cols, rows)
    )

    cv2.imshow('Imagen rotada', img_rotated)

    # 8. Recortar rostro
    p = 20

    x1 = max(0, x - p)
    y1 = max(0, y - p)
    x2 = min(cols, x + w + p)
    y2 = min(rows, y + h + p)

    crop = img_rotated[y1:y2, x1:x2]

    cv2.imwrite('crop.jpg', crop)
    cv2.imshow('Rostro recortado', crop)

    # 9. Cambiar tamaño
    img_resize = cv2.resize(
        face_orig,
        (300, 300),
        interpolation=cv2.INTER_LINEAR
    )

    cv2.imshow('Imagen redimensionada', img_resize)

    # 10. Normalizar imagen
    norm_img = cv2.normalize(
        gray,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    cv2.imshow('Imagen normalizada', norm_img)

    print("Rostro detectado correctamente")
    print("Imagen crop.jpg guardada")

else:
    print("No se detectaron rostros")

# 11. Cerrar ventanas
cv2.waitKey(0)
cv2.destroyAllWindows()

print("Samuel Nicola NC 0106")
