import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score
import os

# Crear carpeta para resultados
os.makedirs('resultados_crecimiento', exist_ok=True)

# --- 1. CARGAR Y PREPARAR DATOS ---
df = pd.read_excel('datos.xlsx', decimal=',')

# Identificar opciones únicas
temperaturas = sorted(df['temperatura_°C'].unique())
medios = sorted(df['medio'].unique())

print("=== ANÁLISIS DE CRECIMIENTO BACTERIANO ===")
print(f"Temperaturas disponibles: {temperaturas}")
print(f"Medios disponibles: {medios}")

# --- 2. MODELOS MATEMÁTICOS ---

def modelo_exponencial(t, a, b, c):
    """Modelo exponencial: y = a * exp(b * t) + c"""
    return a * np.exp(b * t) + c

def modelo_lineal(t, m, b):
    """Modelo lineal: y = m * t + b"""
    return m * t + b

def modelo_segmentado_suave(t, t_quiebre, a, b_exp, c, m_lin):
    """
    Modelo exponencial -> lineal con transición suave
    Se asegura continuidad en t_quiebre
    """
    y_fit = np.zeros_like(t)
    
    # Calcular el valor en el punto de quiebre para asegurar continuidad
    valor_en_quiebre = modelo_exponencial(t_quiebre, a, b_exp, c)
    
    # Calcular b_lineal para que la línea pase por el punto de quiebre
    b_lineal = valor_en_quiebre - m_lin * t_quiebre
    
    # Aplicar los modelos
    mask = t < t_quiebre
    y_fit[mask] = modelo_exponencial(t[mask], a, b_exp, c)     # Parte exponencial
    y_fit[~mask] = modelo_lineal(t[~mask], m_lin, b_lineal)    # Parte lineal
    
    return y_fit

# --- 3. FUNCIÓN PARA ENCONTRAR MEJOR PUNTO DE QUIEBRE ---

def encontrar_mejor_quiebre(x, y, min_puntos=4):
    """
    Encuentra el mejor punto de quiebre probando diferentes divisiones
    y minimizando la suma de errores cuadráticos
    """
    mejor_sse = np.inf
    mejor_quiebre = None
    mejores_parametros = None
    
    # Probar diferentes puntos de quiebre
    for i in range(min_puntos, len(x) - min_puntos):
        t_quiebre_prueba = x[i]
        
        try:
            # Ajustar exponencial a la primera parte
            x_exp = x[:i+1]
            y_exp = y[:i+1]
            p0_exp = [max(y_exp), 0.5, min(y_exp)]
            bounds_exp = ([0, 0.1, -1], [10, 3, 2])
            popt_exp, _ = curve_fit(modelo_exponencial, x_exp, y_exp, p0=p0_exp, bounds=bounds_exp, maxfev=5000)
            
            # Ajustar lineal a la segunda parte
            x_lin = x[i:]
            y_lin = y[i:]
            p0_lin = [0.01, 1.0]
            popt_lin, _ = curve_fit(modelo_lineal, x_lin, y_lin, p0=p0_lin, maxfev=5000)
            
            # Calcular SSE total
            y_pred_exp = modelo_exponencial(x_exp, *popt_exp)
            y_pred_lin = modelo_lineal(x_lin, *popt_lin)
            sse_exp = np.sum((y_exp - y_pred_exp) ** 2)
            sse_lin = np.sum((y_lin - y_pred_lin) ** 2)
            sse_total = sse_exp + sse_lin
            
            if sse_total < mejor_sse:
                mejor_sse = sse_total
                mejor_quiebre = t_quiebre_prueba
                mejores_parametros = (popt_exp, popt_lin)
                
        except:
            continue
    
    return mejor_quiebre, mejores_parametros

# --- 4. MENÚ INTERACTIVO ---

def mostrar_menu():
    print("\n" + "="*50)
    print("MENÚ PRINCIPAL")
    print("="*50)
    print("1. Seleccionar temperatura y medio")
    print("2. Procesar todos los clusters automáticamente")
    print("3. Salir")
    return input("Seleccione una opción (1-3): ")

def seleccionar_temperatura_medio():
    print("\n--- SELECCIÓN DE TEMPERATURA ---")
    for i, temp in enumerate(temperaturas, 1):
        print(f"{i}. {temp}°C")
    opcion_temp = int(input("Seleccione temperatura: ")) - 1
    temperatura_seleccionada = temperaturas[opcion_temp]
    
    print("\n--- SELECCIÓN DE MEDIO ---")
    for i, medio in enumerate(medios, 1):
        print(f"{i}. {medio}")
    opcion_medio = int(input("Seleccione medio: ")) - 1
    medio_seleccionado = medios[opcion_medio]
    
    return temperatura_seleccionada, medio_seleccionado

def procesar_cluster(temp, medio):
    """Procesa un cluster específico y genera la gráfica"""
    print(f"\n--- Procesando: {temp}°C, Medio {medio} ---")
    
    # Filtrar datos del cluster
    datos_cluster = df[(df['temperatura_°C'] == temp) & (df['medio'] == medio)]
    
    # Promediar réplicas
    promedio = datos_cluster.groupby('tiempo_h')['Crecimiento normalizado'].mean().reset_index()
    x = promedio['tiempo_h'].values
    y = promedio['Crecimiento normalizado'].values
    
    if len(x) < 8:
        print("❌ Muy pocos datos para realizar el ajuste")
        return False
    
    # Encontrar mejor punto de quiebre
    t_quiebre, parametros = encontrar_mejor_quiebre(x, y)
    
    if t_quiebre is None:
        print("❌ No se pudo encontrar punto de quiebre óptimo")
        return False
    
    popt_exp, popt_lin = parametros
    a, b_exp, c = popt_exp
    m_lin, b_lin_orig = popt_lin
    
    # Recalcular b_lineal para continuidad
    valor_en_quiebre = modelo_exponencial(t_quiebre, a, b_exp, c)
    b_lin = valor_en_quiebre - m_lin * t_quiebre
    
    # Parámetros para el modelo segmentado
    parametros_segmentado = [t_quiebre, a, b_exp, c, m_lin]
    
    # --- CÁLCULO DE R² POR SEPARADO ---
    
    # Dividir datos en las dos fases
    mask_exp = x < t_quiebre
    mask_lin = x >= t_quiebre
    
    x_exp = x[mask_exp]
    y_exp = y[mask_exp]
    x_lin = x[mask_lin]
    y_lin = y[mask_lin]
    
    # Predicciones por separado
    if len(x_exp) > 0:
        y_pred_exp = modelo_exponencial(x_exp, a, b_exp, c)
        r2_exp = r2_score(y_exp, y_pred_exp)
    else:
        r2_exp = np.nan
        
    if len(x_lin) > 0:
        y_pred_lin = modelo_lineal(x_lin, m_lin, b_lin)
        r2_lin = r2_score(y_lin, y_pred_lin)
    else:
        r2_lin = np.nan
    
    # --- GRÁFICA MEJORADA (UNA SOLA CURVA) ---
    
    plt.figure(figsize=(12, 7))
    
    # Datos experimentales
    plt.scatter(x, y, color='black', alpha=0.7, label='Datos experimentales', s=60, zorder=5)
    
    # UNA SOLA CURVA CONTINUA (mismo color)
    t_sim = np.linspace(min(x), max(x), 300)
    y_seg = modelo_segmentado_suave(t_sim, *parametros_segmentado)
    plt.plot(t_sim, y_seg, 'blue', linewidth=3, label='Modelo ajustado', zorder=4)
    
    # Texto con parámetros y R² (más limpio)
    texto_parametros = f'FASE EXPONENCIAL (t < {t_quiebre:.1f} h):\n'
    texto_parametros += f'y = {a:.3f}·exp({b_exp:.3f}·t) + {c:.3f}\n'
    texto_parametros += f'R² = {r2_exp:.4f}\n\n'
    texto_parametros += f'FASE LINEAL (t ≥ {t_quiebre:.1f} h):\n'
    texto_parametros += f'y = {m_lin:.4f}·t + {b_lin:.3f}\n'
    texto_parametros += f'R² = {r2_lin:.4f}'
    
    plt.text(0.02, 0.98, texto_parametros, transform=plt.gca().transAxes,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.9),
             fontsize=10, family='monospace')
    
    plt.title(f'Crecimiento Bacteriano: {temp}°C, Medio {medio}', fontsize=14, fontweight='bold')
    plt.xlabel('Tiempo (h)', fontsize=12)
    plt.ylabel('Crecimiento normalizado', fontsize=12)
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    
    # Guardar gráfica
    nombre_archivo = f'resultados_crecimiento/crecimiento_{temp}C_{medio}.png'
    plt.savefig(nombre_archivo, dpi=300, bbox_inches='tight')
    plt.show()
    
    # Mostrar resumen en consola
    print("✅ Análisis completado:")
    print(f"   • Punto de transición: {t_quiebre:.2f} h")
    print(f"   • R² exponencial: {r2_exp:.4f}")
    print(f"   • R² lineal: {r2_lin:.4f}")
    print(f"   • Gráfica guardada como: {nombre_archivo}")
    
    return {
        'temperatura': temp,
        'medio': medio,
        'punto_quiebre': t_quiebre,
        'a_exp': a,
        'b_exp': b_exp,
        'c_exp': c,
        'm_lin': m_lin,
        'b_lin': b_lin,
        'r2_exp': r2_exp,
        'r2_lin': r2_lin
    }

def procesar_todos_clusters():
    """Procesa automáticamente todos los clusters"""
    resultados = []
    clusters = df[['temperatura_°C', 'medio']].drop_duplicates()
    
    print(f"\n--- PROCESANDO TODOS LOS CLUSTERS ({len(clusters)} encontrados) ---")
    
    for idx, cluster in clusters.iterrows():
        temp = cluster['temperatura_°C']
        medio = cluster['medio']
        
        resultado = procesar_cluster(temp, medio)
        if resultado:
            resultados.append(resultado)
    
    # Guardar resumen general
    if resultados:
        df_resultados = pd.DataFrame(resultados)
        df_resultados.to_csv('resultados_crecimiento/resumen_general.csv', index=False)
        print(f"\n✅ Resumen general guardado en 'resultados_crecimiento/resumen_general.csv'")
    
    return resultados

# --- 5. PROGRAMA PRINCIPAL ---

def main():
    print("Bienvenido al sistema de análisis de crecimiento bacteriano")
    
    while True:
        opcion = mostrar_menu()
        
        if opcion == '1':
            # Selección manual
            temp, medio = seleccionar_temperatura_medio()
            procesar_cluster(temp, medio)
            
        elif opcion == '2':
            # Procesamiento automático
            resultados = procesar_todos_clusters()
            if resultados:
                print(f"\n🎯 Procesados {len(resultados)} clusters exitosamente")
            
        elif opcion == '3':
            print("¡Hasta luego!")
            break
            
        else:
            print("❌ Opción no válida. Por favor seleccione 1, 2 o 3.")

# Ejecutar programa principal
if __name__ == "__main__":
    main()