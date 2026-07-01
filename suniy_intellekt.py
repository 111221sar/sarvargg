import numpy as np
from sklearn.linear_model import LinearRegression

# 1. AI o'rganishi uchun ma'lumotlar (Data)
# [Xonalar soni, Maydoni (kv.m)]
X_train = np.array([,
 ,
 ,
 ,
 ,
    [5, 150]
])

# Uylarning narxi (ming dollarda) - yuqoridagi ma'lumotlarga mos ravishda
y_train = np.array([25, 40, 50, 65, 90, 120])

# 2. AI modelini tanlash (Chiziqli regressiya modeli)
ai_model = LinearRegression()

# 3. AI modelini ma'lumotlar asosida o'qitish (Training)
print("AI model o'qitilmoqda...")
ai_model.fit(X_train, y_train)
print("O'qitish yakunlandi!\n")

# 4. Yangi uy narxini bashorat qilish (Prediction)
# Keling, AI ko'rmagan yangi uy ma'lumotlarini beramiz: 3 xonali va 85 kv.m
yangi_uy = np.array([[3, 85]]) 

# AI narxni hisoblab beradi
bashorat_narx = ai_model.predict(yangi_uy)

# Natijani ekranga chiqarish
print(f"Yangi uy ko'rsatkichlari: {yangi_uy[0][0]} xonali, {yangi_uy[0][1]} kv.m.")
print(f"AI tomonidan hisoblangan taxminiy narx: {bashorat_narx[0]:.1f} 000 $")