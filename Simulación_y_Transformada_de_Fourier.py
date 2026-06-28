import numpy as np
import matplotlib.pyplot as plt

def calcular_transformada_fourier(vector_tiempo, vector_senal, frecuencia_muestreo):
    """
    Calcula la FFT de una señal discreta y aplica el desplazamiento de frecuencia.
    Incluye validación de dimensiones y manejo de errores numéricos.
    """
    try:
        if len(vector_tiempo) != len(vector_senal):
            raise ValueError("Error de dimensión: El vector de tiempo y el vector de la señal deben tener la misma longitud.")
        
        num_muestras = len(vector_senal)
        
        if frecuencia_muestreo <= 0:
            raise ValueError("La frecuencia de muestreo debe ser un valor positivo mayor a cero.")

        fft_cruda = np.fft.fft(vector_senal)
        fft_normalizada = np.fft.fftshift(fft_cruda) / num_muestras
        
        vector_magnitud = np.abs(fft_normalizada)
        vector_fase = np.angle(fft_normalizada)
        
        umbral_ruido = 1e-4
        vector_fase[vector_magnitud < umbral_ruido] = 0.0
        
        periodo_muestreo = 1.0 / frecuencia_muestreo
        eje_frecuencias = np.fft.fftshift(np.fft.fftfreq(num_muestras, d=periodo_muestreo))
        
        return eje_frecuencias, vector_magnitud, vector_fase

    except Exception as error_ejecucion:
        print(f"Ocurrió un fallo en el procesamiento de la señal: {error_ejecucion}")
        return None, None, None

# =============================================================================
# CONFIGURACIÓN DEL ENTORNO DE SIMULACIÓN
# =============================================================================
try:
    fs = 1000.0          
    n_puntos = 2048      
    t_inicial = -1.0     
    t_final = 1.0        
    
    t = np.linspace(t_inicial, t_final, n_puntos)

    # 1. GENERACIÓN DE LAS TRES SEÑALES
    f0 = 10.0
    x_sin = np.sin(2 * np.pi * f0 * t)

    ancho_pulso = 0.2
    x_rect = np.where(np.abs(t) <= (ancho_pulso / 2.0), 1.0, 0.0)

    x_escalon = np.where(t >= 0.0, 1.0, 0.0)

    banco_senales = {
        "Señal Senoidal (10 Hz)": x_sin,
        "Pulso Rectangular": x_rect,
        "Función Escalón Unitario": x_escalon
    }

    # 2. PROCESAMIENTO Y VISUALIZACIÓN
    for etiqueta, senal_activa in banco_senales.items():
        freqs, mag, fase = calcular_transformada_fourier(t, senal_activa, fs)
        
        if freqs is None:
            print(f"No se pudieron generar los gráficos para: {etiqueta}")
            continue
            
        plt.figure(figsize=(12, 5))
        
        # Representación en el Tiempo (Cambiado a 'b' de azul estándar)
        plt.subplot(1, 2, 1)
        plt.plot(t, senal_activa, color='b', lw=1.5)
        plt.title(f"{etiqueta} - Dominio del Tiempo")
        plt.xlabel("Tiempo (s)")
        plt.ylabel("Amplitud")
        plt.xlim([-0.5, 0.5])  
        plt.grid(True, linestyle='--')
        
        # Representación en la Frecuencia (Corregido a formato estándar 'r-')
        plt.subplot(1, 2, 2)
        plt.stem(freqs, mag, linefmt='r-', markerfmt='ro', basefmt='k-')
        plt.title(f"{etiqueta} - Espectro de Magnitud")
        plt.xlabel("Frecuencia (Hz)")
        plt.ylabel("Magnitud |X(f)|")
        plt.xlim([-50, 50])    
        plt.grid(True, linestyle='--')
        
        plt.tight_layout()
        plt.show()

    # 3. COMPROBACIÓN PRÁCTICA DE PROPIEDADES
    x_rect_comprimido = np.where(np.abs(t) <= (ancho_pulso / 4.0), 1.0, 0.0)
    
    freqs_orig, mag_orig, _ = calcular_transformada_fourier(t, x_rect, fs)
    freqs_comp, mag_comp, _ = calcular_transformada_fourier(t, x_rect_comprimido, fs)
    
    if freqs_orig is not None and freqs_comp is not None:
        plt.figure(figsize=(10, 4))
        plt.plot(freqs_orig, mag_orig, label="Pulso Original (0.2s)", color='k')
        plt.plot(freqs_comp, mag_comp, label="Pulso Comprimido (0.1s)", color='r', linestyle='--')
        plt.title("Evidencia de Escalamiento: Compresión Temporal vs Expansión Frecuencial")
        plt.xlabel("Frecuencia (Hz)")
        plt.ylabel("Magnitud")
        plt.xlim([-40, 40])
        plt.legend()
        plt.grid(True, linestyle='--')
        plt.show()

except Exception as error_global:
    print(f"Fallo crítico en el script principal: {error_global}")