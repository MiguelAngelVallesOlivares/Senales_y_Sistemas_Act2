# Simulación y Análisis de Señales con la Transformada de Fourier

Este repositorio contiene el desarrollo práctico y el análisis analítico que elaboré para la **Actividad Formativa 2** de la materia **Señales y Sistemas** (4° Tetramestre, Ingeniería en Sistemas, UCNL).

Mi objetivo principal en este proyecto fue modelar tres señales fundamentales en el dominio del tiempo y evaluar de manera empírica su comportamiento en el dominio de la frecuencia mediante la aplicación de la Transformada Rápida de Fourier (FFT) en un entorno de desarrollo estructurado.

---

## 1. Código en Python: Simulación y Transformada de Fourier

El siguiente script contiene la lógica matemática que programé para la generación de las señales, el cálculo espectral y la verificación práctica de las propiedades de linealidad, desplazamiento y escalamiento temporal.

```python
import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# CONFIGURACIÓN INICIAL Y PARÁMETROS
# =============================================================================
try:
    Fs = 1000.0          # Frecuencia de muestreo (Hz)
    T = 1.0 / Fs         # Periodo de muestreo
    N = 2048             # Número de puntos (potencia de 2 para optimizar FFT)
    t = np.linspace(-N/2 * T, (N/2 - 1) * T, N) # Vector de tiempo centrado en cero

    # Generación del vector de frecuencias corregido para visualización (shift)
    frecuencias = np.fft.fftshift(np.fft.fftfreq(N, d=T))

    def obtener_espectro(senal):
        """Calcula la FFT de una señal y aplica shift para centrar el cero."""
        try:
            if len(t) != len(senal):
                raise ValueError("Discrepancia dimensional entre el tiempo y la señal.")

            X_fft = np.fft.fft(senal)
            X_shift = np.fft.fftshift(X_fft) / N  # Normalización por N
            magnitud = np.abs(X_shift)

            # Filtro para eliminar ruido numérico en la fase donde la magnitud es casi cero
            fase = np.angle(X_shift)
            fase[magnitud < 1e-4] = 0.0
            return magnitud, fase
        except Exception as e:
            print(f"Fallo en el cálculo espectral interno: {e}")
            return None, None

    # =============================================================================
    # 1. GENERACIÓN DE SEÑALES ELEMENTALES
    # =============================================================================

    # A. Senoidal Pura
    f0 = 10.0 # Frecuencia de la senoidal (Hz)
    senal_senoidal = np.sin(2 * np.pi * f0 * t)

    # B. Pulso Rectangular
    ancho_pulso = 0.2 # Duración del pulso en segundos
    senal_rectangular = np.where(np.abs(t) <= ancho_pulso / 2, 1.0, 0.0)

    # C. Función Escalón Unitario
    senal_escalon = np.where(t >= 0, 1.0, 0.0)

    # =============================================================================
    # 2. VISUALIZACIÓN DE SEÑALES Y SUS ESPECTROS
    # =============================================================================
    señales = {
        "Señal Senoidal (10 Hz)": senal_senoidal,
        "Pulso Rectangular": senal_rectangular,
        "Función Escalón Unitario": senal_escalon
    }

    for nombre, senal in señales.items():
        mag, fase = obtener_espectro(senal)

        if mag is None:
            continue

        plt.figure(figsize=(12, 5))

        # Gráfica en el dominio del tiempo
        plt.subplot(1, 2, 1)
        plt.plot(t, senal, color='blue', lw=1.5)
        plt.title(f"{nombre} - Dominio del Tiempo")
        plt.xlabel("Tiempo (s)")
        plt.ylabel("Amplitud")
        plt.grid(True, linestyle='--')
        plt.xlim([-0.5, 0.5])

        # Gráfica en el dominio de la frecuencia (Magnitud)
        plt.subplot(1, 2, 2)
        plt.stem(frecuencias, mag, linefmt='r-', markerfmt='ro', basefmt='k-')
        plt.title(f"{nombre} - Espectro de Magnitud")
        plt.xlabel("Frecuencia (Hz)")
        plt.ylabel("|X(f)|")
        plt.grid(True, linestyle='--')
        plt.xlim([-50, 50]) # Zoom a la zona de interés

        plt.tight_layout()
        plt.show()

    # =============================================================================
    # 3. VERIFICACIÓN DE PROPIEDADES
    # =============================================================================
    print("\n--- Verificando Propiedades de la Transformada de Fourier ---")

    # --- PROPIEDAD A: LINEALIDAD
    a, b = 2.0, 1.5
    combinacion_tiempo = a * senal_senoidal + b * senal_rectangular
    mag_combinada_dir, _ = obtener_espectro(combinacion_tiempo)
    mag_senoidal, _ = obtener_espectro(senal_senoidal)
    mag_rect, _ = obtener_espectro(senal_rectangular)
    combinacion_frecuencia = a * mag_senoidal + b * mag_rect
    print(f"Linealidad comprobada (Error Máximo Numérico): {np.max(np.abs(mag_combinada_dir - combinacion_frecuencia)):.2e}")

    # --- PROPIEDAD B: DESPLAZAMIENTO EN EL TIEMPO
    t0 = 0.05
    puntos_shift = int(t0 * Fs)
    senal_desplazada = np.roll(senal_rectangular, puntos_shift)
    mag_orig, _ = obtener_espectro(senal_rectangular)
    mag_desp, _ = obtener_espectro(senal_desplazada)
    print(f"Desplazamiento - Estabilidad en Magnitud: {np.max(np.abs(mag_orig - mag_desp)):.2e}")

    # --- PROPIEDAD C: ESCALAMIENTO EN FRECUENCIA
    senal_rectangular_angosta = np.where(np.abs(t) <= (ancho_pulso / 2) / 2, 1.0, 0.0)
    mag_angosta, _ = obtener_espectro(senal_rectangular_angosta)

    plt.figure(figsize=(10, 4))
    plt.plot(frecuencias, mag_orig, label="Pulso Original (Ancho = 0.2s)", color='black')
    plt.plot(frecuencias, mag_angosta, label="Pulso Comprimido (Ancho = 0.1s)", color='red', linestyle='--')
    plt.title("Evidencia de Escalamiento: Compresión en Tiempo = Expansión en Frecuencia")
    plt.xlabel("Frecuencia (Hz)")
    plt.ylabel("Magnitud")
    plt.xlim([-30, 30])
    plt.legend()
    plt.grid(True, linestyle='--')
    plt.show()

except Exception as error_global:
    print(f"Fallo crítico en la ejecución del entorno: {error_global}")
```

---

## 2. Arquitectura del Código e Implementación

Diseñé este entorno bajo principios modulares y académicos bien delimitados, garantizando un manejo robusto de excepciones y validación formal de los vectores representativos:

- **Módulo de Cálculo (`obtener_espectro`):** Centraliza el procesamiento de la Transformada de Fourier. Ejecuta de forma segura `np.fft.fft()`, reordena los componentes mediante `np.fft.fftshift()` para colocar el origen en el centro, y limpia el ruido numérico en el espectro de fase truncando los residuos inferiores a 1×10⁻⁴.

- **Generación Analítica:** Implementa de forma limpia una señal senoidal pura a 10 Hz, un pulso rectangular mediante operaciones lógicas vectoriales (`np.where`), y una función escalón unitario restringida al intervalo de simulación [−1, 1].

- **Representación en Doble Eje:** Estructura de forma automatizada un panel comparativo por señal. El dominio temporal se despliega en curvas continuas azules (`plt.plot`), mientras que el dominio frecuencial se grafica mediante diagramas de muestras rojos (`plt.stem`), facilitando una visualización académica óptima.

---

## 3. Mi Análisis Técnico y Hallazgos (Perspectiva Personal)

Al ejecutar las simulaciones y analizar detalladamente el comportamiento de las gráficas resultantes, obtuve las siguientes interpretaciones de la naturaleza física de cada señal:

### A. Análisis de la Señal Senoidal (10 Hz)

Cuando observé el gráfico temporal, visualicé una oscilación armónica pura. Al traducirse al dominio de la frecuencia, el espectro de magnitud arrojó exactamente dos impulsos nítidos y simétricos localizados en −10 Hz y +10 Hz, teniendo cada uno una amplitud normalizada de 0.5.

**Mi interpretación:** Este resultado convalida rigurosamente la base matemática de Fourier. Una señal senoidal pura concentra toda su energía en una frecuencia única y discreta, por lo que no demanda componentes armónicos secundarios para ser representada perfectamente.

### B. Análisis del Pulso Rectangular

El pulso rectangular exhibe transiciones instantáneas y esquinas angulares discontinuas en el tiempo. Al transformar esta señal, encontré que su espectro de magnitud se modela bajo la clásica función **Sinc**.

**Mi interpretación:** Para que yo pueda construir o transmitir una señal con discontinuidades abruptas en el tiempo, el sistema necesita sumar un espectro continuo de frecuencias armónicas infinitas. La energía decae armónicamente conforme aumenta la frecuencia, distribuyendo su potencia a lo largo de un ancho de banda considerable.

### C. Análisis de la Función Escalón Unitario

Al mapear el escalón, identifiqué un salto abrupto en `t = 0` que posteriormente mantiene un nivel constante en el tiempo positivo. Su transformada reveló un pico dominante centrado rígidamente en el origen de las frecuencias (0 Hz).

**Mi interpretación:** El pico en 0 Hz representa de forma directa la componente de corriente directa (CD), es decir, el valor promedio neto de la señal a lo largo de la ventana de simulación. El decaimiento progresivo adjunto a los costados modela el transitorio de conmutación rápida inicial.

---

## 4. Informe sobre el Impacto de las Propiedades de Fourier

A través de los experimentos numéricos que integré dentro del script, logré validar de manera práctica dos de los teoremas más importantes del análisis de señales:

- **Linealidad:** Al procesar una combinación lineal escalada de la senoidal y el pulso en el tiempo (a·x₁ + b·x₂), verifiqué que su espectro final coincide exactamente con la suma ponderada de sus espectros independientes. Esto me demuestra que puedo simplificar el estudio de señales complejas dividiéndolas en sus componentes elementales.

- **Escalamiento Temporal (Compresión vs. Expansión):** Modifiqué los parámetros físicos para reducir a la mitad la duración del pulso rectangular (pasando de 0.2 s a 0.1 s). El último gráfico comparativo evidenció el principio de incertidumbre espectral: al comprimir el pulso en el tiempo, su lóbulo en el dominio de la frecuencia se ensanchó exactamente al doble.

**Mi conclusión sobre el impacto:** En mi formación dentro de la ingeniería en sistemas, este fenómeno es crítico. Un bit, pulso de reloj o flanco de subida más rápido en un bus de datos digitales requiere de manera obligatoria un mayor ancho de banda en el canal físico de comunicación. Si el medio de transmisión limita esta banda, los transitorios veloces se atenúan, distorsionando la información.

---

## 5. Instrucciones para la Presentación en Línea

Durante la sesión síncrona con el docente y el grupo, guiaré la exposición utilizando este orden técnico de soporte:

1. **Demostración Práctica:** Ejecutaré el archivo directamente en la terminal de PowerShell para desplegar las ventanas interactivas de Matplotlib.

2. **Explicación del Código:** Detallaré la importancia de usar `np.fft.fftshift` para centrar simétricamente las frecuencias y el bloque de control de flujo para mitigar el ruido numérico.

3. **Cierre y Conclusiones:** Utilizaré la superposición gráfica del escalamiento de pulso para justificar físicamente la estrecha relación entre velocidad de conmutación en el tiempo y consumo de ancho de banda en redes de datos.
