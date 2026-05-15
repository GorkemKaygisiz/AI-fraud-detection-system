
from tensorflow.keras.callbacks import EarlyStopping

#eğer val_loss 3 adımda da düşmezse, eğitimi durdurur ve en iyi noktasını alır.
def train_model(model,x_train,y_train,epochs=20,batch_size=32,validation_split=0.2):
    earlyStopping=EarlyStopping(monitor='val_loss',patience=3,restore_best_weights=True)
    history = model.fit(x_train,y_train,epochs=epochs,batch_size=batch_size,validation_split=validation_split,callbacks=[earlyStopping],verbose=1)
    return model,history