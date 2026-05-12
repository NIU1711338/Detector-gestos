import cv2
import numpy as np

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: No s'ha pogut obrir la càmera.")
    exit()

fondo = None

rango_bajo = np.array([0, 133, 77], dtype=np.uint8)
rango_alto = np.array([255, 173, 127], dtype=np.uint8)

roi_x, roi_y, roi_w, roi_h = 300, 50, 300, 300

while True:
    ret, frame = cap.read()

    if not ret or frame is None:
        continue

    frame = cv2.flip(frame, 1)

    # --- VARIABLES DE LA INTERFAZ ---
    total_dedos = -1
    accion = "ESPERANDO..."
    color_interfaz = (100, 100, 100)  # Gris por defecto

    # Dibujamos la caja azul (ROI)
    cv2.rectangle(frame, (roi_x, roi_y), (roi_x + roi_w, roi_y + roi_h), (255, 0, 0), 2)
    frame_roi = frame[roi_y:roi_y + roi_h, roi_x:roi_x + roi_w]

    gris = cv2.cvtColor(frame_roi, cv2.COLOR_BGR2GRAY)
    gris = cv2.GaussianBlur(gris, (21, 21), 0)

    tecla = cv2.waitKey(1) & 0xFF

    if tecla == ord('c'):
        fondo = gris
    elif tecla == ord('q'):
        break

    if fondo is not None:
        resta = cv2.absdiff(fondo, gris)
        _, mascara_mov = cv2.threshold(resta, 25, 255, cv2.THRESH_BINARY)

        frame_ycbcr = cv2.cvtColor(frame_roi, cv2.COLOR_BGR2YCrCb)
        mascara_piel = cv2.inRange(frame_ycbcr, rango_bajo, rango_alto)

        mascara_bruta = cv2.bitwise_and(mascara_mov, mascara_piel)

        kernel = np.ones((7, 7), np.uint8)
        mascara_limpia = cv2.morphologyEx(mascara_bruta, cv2.MORPH_CLOSE, kernel, iterations=2)
        mascara_limpia = cv2.morphologyEx(mascara_limpia, cv2.MORPH_OPEN, kernel, iterations=1)

        contornos, _ = cv2.findContours(mascara_limpia, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contornos:
            contorno_mano = max(contornos, key=cv2.contourArea)

            if cv2.contourArea(contorno_mano) > 3000:
                cv2.drawContours(frame_roi, [contorno_mano], -1, (0, 255, 0), 2)

                hull_indices = cv2.convexHull(contorno_mano, returnPoints=False)
                defectos = cv2.convexityDefects(contorno_mano, hull_indices)

                hull_coords = cv2.convexHull(contorno_mano)
                cv2.drawContours(frame_roi, [hull_coords], -1, (0, 0, 255), 2)

                area_contorno = cv2.contourArea(contorno_mano)
                area_hull = cv2.contourArea(hull_coords)
                solidez = area_contorno / area_hull if area_hull > 0 else 0

                dedos_levantados = 0

                if defectos is not None:
                    for i in range(defectos.shape[0]):
                        s, e, f, d = defectos[i, 0]
                        inicio = tuple(contorno_mano[s][0])
                        fin = tuple(contorno_mano[e][0])
                        lejos = tuple(contorno_mano[f][0])

                        a = np.linalg.norm(np.array(inicio) - np.array(lejos))
                        b = np.linalg.norm(np.array(fin) - np.array(lejos))
                        c = np.linalg.norm(np.array(inicio) - np.array(fin))

                        angulo = np.arccos((a ** 2 + b ** 2 - c ** 2) / (2 * a * b)) * 180 / np.pi

                        if angulo < 90:
                            dedos_levantados += 1
                            cv2.circle(frame_roi, lejos, 5, (255, 0, 0), -1)

                if dedos_levantados == 0:
                    if solidez > 0.85:
                        total_dedos = 0
                    else:
                        total_dedos = 1
                else:
                    total_dedos = dedos_levantados + 1

                if total_dedos > 5: total_dedos = 5

                # --- LÓGICA DEL CONTROLADOR (EL MAPEO) ---
                if total_dedos == 0:
                    accion = "BLOQUEADO / ESPERA"
                    color_interfaz = (0, 0, 255)  # Rojo
                elif total_dedos == 1:
                    accion = "RADIOGRAFIA ANTERIOR"
                    color_interfaz = (255, 0, 0)  # Azul
                elif total_dedos == 2:
                    accion = "RADIOGRAFIA SIGUIENTE"
                    color_interfaz = (0, 255, 0)  # Verde
                elif total_dedos == 5:
                    accion = "AMPLIAR (ZOOM)"
                    color_interfaz = (0, 255, 255)  # Amarillo
                else:
                    accion = "GESTO NO ASIGNADO"
                    color_interfaz = (100, 100, 100)  # Gris

        cv2.imshow('Mascara Limpia (ROI)', mascara_limpia)

    # --- DIBUJAR EL PANEL DE INTERFAZ EN LA PANTALLA ---
    # Fondo negro en la parte inferior
    cv2.rectangle(frame, (0, 400), (640, 480), (0, 0, 0), -1)

    # Texto de dedos
    texto_dedos = "-" if total_dedos == -1 else str(total_dedos)
    cv2.putText(frame, f"Dits: {texto_dedos}", (20, 450), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # Botón/Panel dinámico que cambia de color y texto
    cv2.rectangle(frame, (180, 410), (620, 470), color_interfaz, -1)
    cv2.putText(frame, accion, (200, 445), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    cv2.imshow('Control Gestual - Imagen Original', frame)

cap.release()
cv2.destroyAllWindows()