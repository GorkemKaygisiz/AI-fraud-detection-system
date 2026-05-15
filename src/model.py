from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense,Dropout



def create_model(input_dim):
#input_dim = Giriş katmanındaki özellik sayısı
#relu negatif değerleri sıfırlar
#Modelin ezber yapmasını önlemek için aralara 0.2 dropout ekliyorum.

    
    model = Sequential()
    model.add(Dense(32,activation='relu',input_dim=input_dim))
    model.add(Dropout(0.2))
    model.add(Dense(16,activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(8,activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(1,activation='sigmoid'))


    model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])
    return model