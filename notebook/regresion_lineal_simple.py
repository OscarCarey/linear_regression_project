#!/usr/bin/env python
# coding: utf-8

# ### 📦 Importación de librerías
# 
# En este bloque se importan tres librerías fundamentales para el análisis de datos y la visualización en Python:
# 
# - **pandas (`pd`)**: Permite manipular y analizar datos de forma eficiente mediante estructuras como `DataFrame` y `Series`. Es ideal para cargar, limpiar y transformar conjuntos de datos.
# 
# - **numpy (`np`)**: Proporciona soporte para operaciones matemáticas y manejo de arreglos multidimensionales. Es la base numérica de muchas librerías científicas en Python.
# 
# - **matplotlib.pyplot (`plt`)**: Es una librería de visualización utilizada para crear gráficos de líneas, dispersión, barras, histogramas, entre otros. Facilita la representación visual de relaciones y patrones en los datos.
# 
# Estas tres librerías se combinan comúnmente en proyectos de análisis y modelado de datos, especialmente cuando se trabaja con regresiones lineales y exploración de variables.
# 

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ### 📂 Carga de los conjuntos de datos
# 
# En este bloque se cargan los archivos `train.csv` y `test.csv` utilizando la función `read_csv()` de **pandas**.
# 
# - **`train`**: Contiene los datos de entrenamiento. Este conjunto se utiliza para ajustar el modelo de regresión lineal, es decir, para que el modelo "aprenda" la relación entre las variables (por ejemplo, entre el área y el precio de las viviendas).
# 
# - **`test`**: Contiene los datos de prueba. Este conjunto se usa posteriormente para evaluar el rendimiento del modelo, comprobando si las predicciones son precisas con datos que el modelo no ha visto antes.
# 
# La función `pd.read_csv()` lee los archivos CSV y los convierte en estructuras tipo `DataFrame`, lo que permite manipular fácilmente los datos, realizar análisis estadísticos y generar visualizaciones.
# 
# > **Nota:** Es importante que ambos archivos tengan la misma estructura (mismas columnas) para que las predicciones del modelo sean coherentes y comparables.
# 

# In[2]:


train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")


# ### 🔍 Exploración inicial de las columnas del dataset
# 
# El comando `train.columns` devuelve una lista con **los nombres de todas las columnas** del conjunto de datos `train`.
# 
# Esta instrucción es útil en la etapa de **exploración inicial de datos (EDA, Exploratory Data Analysis)**, ya que permite:
# 
# - Identificar qué variables contiene el dataset.  
# - Diferenciar entre variables numéricas, categóricas o de texto.  
# - Seleccionar las columnas de interés para el análisis o modelado (por ejemplo, `GrLivArea` y `SalePrice` en el caso de una regresión lineal simple).  
# - Detectar posibles inconsistencias o nombres poco descriptivos que podrían requerir limpieza o renombrado.
# 
# > **Ejemplo de salida esperada:**  
# > Una lista con nombres de columnas como `'Id', 'MSSubClass', 'LotArea', 'GrLivArea', 'SalePrice', ...'`.
# 
# Esta etapa es fundamental antes de aplicar cualquier modelo, ya que ayuda a **comprender la estructura del dataset y planificar el análisis**.
# 

# In[3]:


train.columns


# ### 🧾 Visualización de las variables seleccionadas
# 
# El comando `train[['GrLivArea', 'SalePrice']].head()` muestra las primeras 5 filas del conjunto de datos, pero únicamente de las columnas **`GrLivArea`** y **`SalePrice`**.
# 
# - **`GrLivArea`**: Representa el área habitable sobre el nivel del suelo (en pies cuadrados).  
# - **`SalePrice`**: Es el precio de venta de la vivienda, la variable objetivo que queremos predecir.
# 
# Esta instrucción cumple dos propósitos principales:
# 
# 1. **Inspección visual inicial:** Permite confirmar que las columnas contienen los datos esperados y que no hay valores atípicos o ausentes en las primeras filas.  
# 2. **Selección de variables relevantes:** En este caso, estas dos variables serán las utilizadas para construir un **modelo de regresión lineal simple**, donde `GrLivArea` será la variable independiente (X) y `SalePrice` la variable dependiente (y).
# 
# > **Nota:** La función `.head()` muestra solo las primeras 5 observaciones por defecto, pero se puede especificar un número diferente (por ejemplo, `.head(10)`).
# 

# In[4]:


train[['GrLivArea', 'SalePrice']].head()


# ### 📊 Gráfico de dispersión: Relación entre el área habitable y el precio de venta
# 
# El siguiente fragmento genera un **gráfico de dispersión (scatter plot)** que permite visualizar la relación entre el área habitable (`GrLivArea`) y el precio de venta (`SalePrice`).
# 
# 
# 

# In[5]:


plt.scatter(train['GrLivArea'], train['SalePrice'], color='blue', alpha=0.5)
plt.title("Relación entre Área habitable y Precio de la vivienda")
plt.xlabel("Área habitable (GrLivArea)")
plt.ylabel("Precio de venta (SalePrice)")
plt.show()


# ## 📘 Ecuación de la Regresión Lineal Simple
# 
# La **regresión lineal simple** busca modelar la relación entre una variable independiente \( X \) (por ejemplo, el área de una casa) y una variable dependiente \( Y \) (por ejemplo, su precio).
# 
# La ecuación general del modelo es:
# 
# Y = wx + b
# 
# donde:
# 
# - Y: valor **predicho** por el modelo (precio estimado).  
# - X : variable **independiente** o predictor (área).
# - w: **pendiente** o coeficiente de regresión.  
#   - Indica **cuánto cambia \( Y \)** en promedio **por cada unidad que aumenta \( X \)**.  
#   - Ejemplo: si \( w = 150 \), el precio promedio aumenta 150 unidades monetarias por cada m² adicional.  
# - b: **intercepto** o término independiente.  
#   - Representa el valor de \( Y cuando \( X = 0 \).  
#   - Aunque no siempre tiene interpretación práctica (por ejemplo, una casa con área cero), es esencial para ajustar correctamente la recta.  
# 

# ### ⚙️ Representación manual de la regresión lineal
# 
# En este bloque se traza una **recta de regresión manual** utilizando valores asignados arbitrariamente para la pendiente (`w`) y el intercepto (`b`), con el fin de observar cómo se ajusta visualmente a los datos reales.
# 
# ```python
# w = 125
# b = 0
# 
# y_pred_manual = w * X + b
# plt.figure(figsize=(8,6))
# plt.scatter(X, y, color='blue', alpha=0.5, label='Datos reales')
# plt.plot(X, y_pred_manual, color='red', linewidth=2, label='Recta manual (w=125, b=0)')
# plt.title("Recta manual vs Datos reales")
# plt.xlabel("Área habitable (GrLivArea)")
# plt.ylabel("Precio de venta (SalePrice)")
# plt.legend()
# plt.show()
# 

# In[9]:


w = 125
b = 0


X = train[['GrLivArea']]
y = (train['SalePrice'])


# In[10]:


y_pred_manual = w * X + b
plt.figure(figsize=(8,6))
plt.scatter(X, y, color='blue', alpha=0.5, label='Datos reales')
plt.plot(X, y_pred_manual, color='red', linewidth=2, label='Recta manual (w=125, b=0)')
plt.title("Recta manual vs Datos reales")
plt.xlabel("Área habitable (GrLivArea)")
plt.ylabel("Precio de venta (SalePrice)")
plt.legend()
plt.show()


# ### 🧮 Cálculo manual de las predicciones y del error cuadrático
# 
# En este bloque se calculan las **predicciones del modelo manual** y se cuantifica el **error** entre las predicciones y los valores reales del precio de venta.
# 
# ```python
# # Calculo de las predicciones
# train['pred'] = train['GrLivArea']*w + b
# 
# # Diferencia entre el valor predicho y el valor real
# train['diff'] = train['pred'] - train['SalePrice']
# 
# # Cuadrado de la diferencia (error cuadrático)
# train['cuad'] = train['diff']**2
# 
# train.head()
# 

# In[11]:


#calculo de las predicciones
train['pred'] = train['GrLivArea']*w+b


# In[12]:


train['diff'] = train['pred'] - train['SalePrice']
train['cuad'] = train['diff']**2
train.head()


# ### 🧩 Creación del grid de valores para la pendiente (w)
# 
# En este bloque se genera un **conjunto de valores posibles para la pendiente `w`**, con el fin de evaluar cómo varía el error del modelo según distintos valores de este parámetro.
# 
# ```python
# w = np.linspace(50, 200, 50)
# grid_error = pd.DataFrame(w, columns=['w'])
# grid_error.head()
# 

# In[13]:


w = np.linspace(50,200,50)
grid_error = pd.DataFrame(w,columns=['w'])
grid_error.head()


# ### ⚙️ Cálculo del Error Cuadrático Medio (ECM) para diferentes pendientes
# 
# En este fragmento se define una función para calcular el **Error Cuadrático Medio (ECM)** para un valor dado de la pendiente `w`, y luego se aplica dicha función a todos los valores del grid creado anteriormente.
# 
# ```python
# def sum_error(w, train):
#     b = 0
#     train['pred'] = train['GrLivArea'] * w + b
#     train['diff'] = train['pred'] - train['SalePrice']
#     train['cuad'] = train['diff'] ** 2
#     return(train['cuad'].mean())
# 
# grid_error['error'] = grid_error['w'].apply(lambda x: sum_error(x, train=train))
# grid_error.head()
# 

# In[14]:


def sum_error(w,train):
    b=0
    train['pred'] = train['GrLivArea']*w+b
    train['diff'] = train['pred'] - train['SalePrice']
    train['cuad'] = train['diff']**2
    return(train['cuad'].mean())


# In[15]:


grid_error['error'] = grid_error['w'].apply(lambda x: sum_error(x, train=train))
grid_error.head()


# ### 📈 Visualización de la curva de error según la pendiente (w)
# 
# Este bloque genera una **gráfica de la función de error cuadrático medio (ECM)** en función de la pendiente `w`, con el fin de identificar visualmente el valor de `w` que minimiza el error.
# 
# ```python
# plt.figure(figsize=(8,5))
# plt.plot(grid_error['w'], grid_error['error'], linewidth=2)
# plt.title('Curva de Error (ECM) según la pendiente w')
# plt.xlabel('Pendiente (w)')
# plt.ylabel('Error cuadrático medio (ECM)')
# plt.grid(True)
# plt.show()
# 

# In[16]:


plt.figure(figsize=(8,5))
plt.plot(grid_error['w'], grid_error['error'], linewidth=2)
plt.title('Curva de Error (ECM) según la pendiente w')
plt.xlabel('Pendiente (w)')
plt.ylabel('Error cuadrático medio (ECM)')
plt.grid(True)
plt.show()


# ## 🧭 Resumen del proceso realizado hasta ahora
# 
# Hasta este punto, hemos desarrollado y comprendido paso a paso el **procedimiento manual de una regresión lineal simple** aplicada al dataset de precios de viviendas.
# 
# ### 1. Selección de variables
# - Se escogieron las variables **`GrLivArea`** (área habitable) como variable independiente (X) y **`SalePrice`** (precio de venta) como variable dependiente (y).  
# - Estas variables presentan una relación positiva, lo que justifica aplicar un modelo de regresión lineal.
# 
# ### 2. Visualización inicial
# - A través de un **gráfico de dispersión (scatter plot)** se observó que el precio de venta tiende a aumentar a medida que lo hace el área habitable, confirmando una **relación lineal positiva**.
# 
# ### 3. Construcción de un modelo manual
# - Se definió manualmente la ecuación lineal:
#   \[
#   \hat{y} = w \cdot x + b
#   \]
#   donde `w` (pendiente) y `b` (intercepto) son parámetros ajustables.
# - Se probaron valores iniciales (`w=125`, `b=0`) para observar cómo la recta se ajustaba visualmente a los datos.
# 
# ### 4. Cálculo del error
# - Se calcularon las predicciones del modelo (`y_pred`) y el **error cuadrático medio (ECM)**, midiendo la diferencia entre los precios reales y los estimados.
# - Este paso permitió cuantificar qué tan bien (o mal) se ajustaba la línea a los datos.
# 
# ### 5. Análisis del error para distintos valores de la pendiente
# - Se generó un **grid de valores de `w`** (pendientes entre 50 y 200) y se calculó el ECM para cada una.
# - Posteriormente, se graficó la **curva de error**, mostrando cómo varía el ECM en función de la pendiente.
# 
# ### 📊 Conclusión parcial
# El análisis permitió:
# - **Visualizar la relación lineal** entre el área habitable y el precio de venta.  
# - **Comprender cómo la pendiente afecta el ajuste** del modelo y el error.  
# - **Identificar visualmente el rango de `w` que minimiza el error**, acercándonos a los parámetros óptimos antes de usar librerías automatizadas como `scikit-learn`.
# 
# Este proceso proporciona una **base conceptual sólida** para entender cómo los algoritmos de regresión lineal estiman sus parámetros internamente, incluso antes de usar herramientas automáticas.
# 

# ## 🤖 Ajuste del modelo real de regresión lineal (sin intercepto)
# 
# En este bloque se utiliza la librería **`scikit-learn`** para ajustar un modelo de **regresión lineal simple** entre el área habitable (`GrLivArea`) y el precio de venta (`SalePrice`), pero **sin incluir el término de intercepto (b = 0)**.
# 
# 
# 

# In[17]:


# Ajustar el modelo real
from sklearn.linear_model import LinearRegression

X = train[['GrLivArea']]
y = (train['SalePrice'])

model = LinearRegression(fit_intercept=False)
model.fit(X, y) 

# Obtener los parámetros de la recta
w = model.coef_[0]      # Pendiente
b = model.intercept_     # Intercepto


# Predicciones
y_pred = model.predict(X)

# Gráfico
plt.figure(figsize=(8,6))
plt.scatter(X, y, color='gray', alpha=0.5, label='Datos reales')
plt.plot(X, y_pred, color='red', linewidth=2, label='Regresión lineal (b=0)')
plt.title('Regresión Lineal Simple sin Intercepto (b=0)')
plt.xlabel('Área habitable (GrLivArea)')
plt.ylabel('Precio de venta (SalePrice)')
plt.legend()
plt.grid(True)
plt.show()

# Mostrar parámetros
print(f"Pendiente (w): {model.coef_[0]:.2f}")
print("Intercepto (b): 0 (forzado por fit_intercept=False)")


# ### 📊 Gráfica: Regresión Lineal Simple sin Intercepto (b = 0)
# 
# La gráfica anterior muestra la **relación entre el área habitable de una vivienda (`GrLivArea`) y su precio de venta (`SalePrice`)**, junto con la **recta de regresión lineal ajustada sin intercepto**.
# 
# #### 🔹 Descripción visual:
# - **Puntos grises:** representan los datos reales del conjunto de entrenamiento.  
#   Cada punto indica una vivienda con su respectiva área habitable y precio de venta.
# - **Línea roja:** muestra el modelo de **regresión lineal simple** ajustado con el parámetro `fit_intercept=False`, lo que significa que se **forzó el paso por el origen (b = 0)**.
# 
# #### 📈 Interpretación:
# - La pendiente de la línea (`w`) indica cuánto **aumenta el precio de la vivienda por cada unidad adicional de área habitable**.  
#   En este caso, la relación es positiva: a mayor área, mayor precio esperado.
# - Al **no incluir el intercepto**, la recta comienza en el punto (0,0), lo que implica asumir que una vivienda con área habitable igual a cero tendría un precio de venta igual a cero.  
#   Aunque matemáticamente consistente, esta **no es una suposición realista** en la práctica, ya que siempre existe un costo base asociado al terreno, ubicación y materiales mínimos.
# 
# #### ⚠️ Observaciones:
# - Se puede notar que, si bien la línea roja sigue la tendencia general de los datos, **no se ajusta perfectamente** a todas las regiones del gráfico:
#   - En las viviendas con **área pequeña**, el modelo tiende a **subestimar** el precio real.
#   - En las viviendas con **área grande**, puede llegar a **sobreestimar** el precio.
# - Esto sugiere que permitir un **intercepto distinto de cero** podría mejorar el ajuste del modelo.
# 
# #### 💬 Conclusión:
# El modelo sin intercepto proporciona una buena primera aproximación al comportamiento del precio en función del área habitable, pero al forzar la recta a pasar por el origen se pierde cierta flexibilidad en el ajuste.  
# Por ello, el siguiente paso natural será **incluir el intercepto (`fit_intercept=True`)** para comprobar si el modelo logra representar mejor la realidad de los datos.
# 

# ## 🤖 Ajuste del modelo real de regresión lineal con intercepto
# 
# En este caso, se aplica nuevamente una **regresión lineal simple** para modelar la relación entre el área habitable de una vivienda (`GrLivArea`) y su precio de venta (`SalePrice`), pero **esta vez permitiendo un intercepto distinto de cero** (`fit_intercept=True`).
# 
# #### 🔹 Descripción visual:
# - **Puntos grises:** representan los datos reales del conjunto de entrenamiento.
# - **Línea azul:** representa la recta ajustada por el modelo de regresión lineal, esta vez incluyendo el intercepto `b`.
# 
# #### ⚙️ Parámetros obtenidos:
# - **Pendiente (w):** indica cuánto aumenta el precio de venta promedio por cada unidad adicional de área habitable.
# - **Intercepto (b):** representa el **precio base estimado de una vivienda con área igual a cero**, es decir, el valor inicial del modelo antes de considerar el efecto del área.
# 
# 

# In[18]:


#Fit_intercept True
X = train[['GrLivArea']]
y = (train['SalePrice'])

model = LinearRegression()
model.fit(X, y)

# Obtener los parámetros de la recta
w = model.coef_[0]      # Pendiente
b = model.intercept_     # Intercepto


# Predicciones
y_pred = model.predict(X)

# Gráfico
plt.figure(figsize=(8,6))
plt.scatter(X, y, color='gray', alpha=0.5, label='Datos reales')
plt.plot(X, y_pred, color='blue', linewidth=2, label='Regresión lineal (con intercepto)')
plt.title('Regresión Lineal Simple con Intercepto')
plt.xlabel('Área habitable (GrLivArea)')
plt.ylabel('Precio de venta (SalePrice)')
plt.legend()
plt.grid(True)
plt.show()

# Mostrar parámetros
print(f"Pendiente (w): {model.coef_[0]:.2f}")
print(f"Intercepto (b): {model.intercept_:.2f}")


# #### 📈 Interpretación:
# - A diferencia del modelo anterior (sin intercepto), la recta **ya no pasa por el origen (0,0)**.  
#   En su lugar, se ajusta de forma que **minimiza el error cuadrático medio (ECM)** de todas las observaciones.
# - Esto permite que el modelo **se adapte mejor a la nube de puntos**, especialmente en las viviendas con áreas pequeñas o precios bajos, donde antes la recta se alejaba de los datos reales.
# 
# #### 💡 Comparación con el modelo sin intercepto:
# | Característica | Sin Intercepto (`b=0`) | Con Intercepto (`b≠0`) |
# |----------------|--------------------------|--------------------------|
# | Paso por el origen | Sí | No necesariamente |
# | Ajuste a los datos | Más rígido | Más flexible |
# | Interpretación del modelo | Precio proporcional solo al área | Precio incluye un valor base |
# | Error medio | Generalmente mayor | Generalmente menor |
# 
# #### 💬 Conclusión:
# El modelo con intercepto proporciona un **mejor ajuste y mayor realismo** al representar el precio de venta.  
# Incluir el término independiente permite capturar factores fijos (como el valor del terreno o la construcción básica) que afectan el precio, **independientemente del área habitable**.  
# Por ello, este enfoque es el más adecuado para representar relaciones lineales en datos reales.

# In[ ]:




