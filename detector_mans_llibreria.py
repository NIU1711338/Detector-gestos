import cv2
import mediapipe as mp
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import numpy as np

archivo_datos = 'dataset_masivo.csv'

df = pd.read_csv(archivo_datos)

X = df.drop('etiqueta', axis=1)
y = df['etiqueta']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

modelo_mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=1000, random_state=42)
modelo_mlp.fit(X_train, y_train)
modelo_mlp.fit(X_train, y_train)

print("Evaluando rendimiento...")
y_pred = modelo_mlp.predict(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

print(f"   - Accuracy:  {acc * 100:.2f}%")
print(f"   - Precisión: {prec * 100:.2f}%")
print(f"   - Recall:    {rec * 100:.2f}%")
print(f"   - F1-Score:  {f1 * 100:.2f}%")
print("Entrenamiento completado.\n")

# 1. Inicializamos los módulos de MediaPipe
mp_hands = mp.solutions.hands
mp_dibujo = mp.solutions.drawing_utils  # Herramienta para dibujar los puntos y líneas

# 2. Configuramos el modelo de detección de manos
# max_num_hands=1 (solo queremos detectar 1 mano para evitar líos en la interfaz)
# min_detection_confidence=0.7 (le pedimos que esté un 70% seguro de que es una mano)
detector_manos = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: No se pudo abrir la cámara.")
    exit()

print("MediaPipe iniciado. Presiona 'q' para salir.")

while True:
    ret, frame = cap.read()

    if not ret or frame is None:
        continue
    h, w, _ = frame.shape
    
    # Invertimos la imagen como un espejo
    #frame = cv2.flip(frame, 1)

    # 3. MediaPipe requiere que la imagen esté en formato RGB, pero OpenCV usa BGR.
    # Así que hacemos la conversión antes de pasársela a la IA.
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 4. Magia de la IA: Procesamos la imagen y buscamos las manos
    resultados = detector_manos.process(frame_rgb)

    gesto_detectado = "ESPERANDO MANO..."
    accion_interfaz = "NINGUNA"
    color_interfaz = (100, 100, 100)

    # 5. Si la IA ha encontrado al menos una mano...
    if resultados.multi_hand_landmarks:
        # Recorremos cada mano detectada (aunque le dijimos que máximo 1)
        for mano_puntos in resultados.multi_hand_landmarks:
            # Dibujamos los 21 puntos clave (landmarks) y las conexiones (líneas) en el frame original
            mp_dibujo.draw_landmarks(
                frame,
                mano_puntos,
                mp_hands.HAND_CONNECTIONS
            )
            coords_mano = []
            for punto in mano_puntos.landmark:
                coords_mano.extend([punto.x, punto.y])

            coords_array = np.array(coords_mano).reshape(1, -1)
            prediccion = modelo_mlp.predict(coords_array)[0]

            gesto_detectado = prediccion.upper()

            if gesto_detectado == 'PALM':
                accion_interfaz = "AMPLIAR (ZOOM)"
                color_interfaz = (0, 255, 255)  # Amarillo
            elif gesto_detectado == 'FIST':
                accion_interfaz = "SISTEMA BLOQUEADO"
                color_interfaz = (0, 0, 255)  # Rojo

    cv2.rectangle(frame, (0, 0), (w, 80), (0, 0, 0), -1)
    cv2.putText(frame, f"GESTO: {gesto_detectado}", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, f"ACCION: {accion_interfaz}", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color_interfaz, 2)

    # Mostramos la imagen final
    cv2.imshow('Control Gestual - MediaPipe', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

"""
import json
import pandas as pd
import os

# 1. Pon aquí los nombres de los archivos JSON que hayas descargado
# Si de momento solo tienes palm.json, deja solo ese en la lista para probar.
archivos_json = ['palm.json', 'fist.json']

datos_completos = []

for archivo in archivos_json:
    # Comprobamos si el archivo realmente existe en tu carpeta
    if not os.path.exists(archivo):
        print(f"⚠️ No se ha encontrado el archivo: {archivo}")
        continue

    print(f"Procesando {archivo}...")

    with open(archivo, 'r') as f:
        data = json.load(f)

    for image_id, info in data.items():
        labels = info.get('labels', [])
        landmarks = info.get('landmarks', [])

        if len(labels) == len(landmarks):
            for i in range(len(labels)):
                etiqueta = labels[i]
                puntos = landmarks[i]

                # Exigimos que tenga exactamente 21 puntos para evitar errores
                if len(puntos) == 21:
                    fila = [etiqueta]
                    for punto in puntos:
                        fila.extend([punto[0], punto[1]])  # Coordenadas X e Y
                    datos_completos.append(fila)

print(f"\n✅ Se han extraído {len(datos_completos)} ejemplos en total.")

if len(datos_completos) > 0:
    # 2. Creamos las cabeceras del Excel
    cabeceras = ['etiqueta']
    for i in range(21):
        cabeceras.extend([f'x{i}', f'y{i}'])

    # 3. Guardamos todo en el CSV
    df = pd.DataFrame(datos_completos, columns=cabeceras)
    df.to_csv("dataset_masivo.csv", index=False)
    print("🎉 Archivo 'dataset_masivo.csv' creado con éxito.")
else:
    print("❌ No se ha podido crear el dataset. Revisa los archivos.")
"""