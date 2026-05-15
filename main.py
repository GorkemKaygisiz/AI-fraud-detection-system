from src import trainer,visualization,data_loader,preprocessing,model,evaluator
from utils import metrics 
import numpy as np

#1-Veriyi içe aktar
df = data_loader.load_data('data/creditcard.csv')

#2-Veriyi işle ve train-test olarak ayır
df,scaler=preprocessing.scale_features(df)
x_train,x_test,y_train,y_test = preprocessing.split_data(df)

#3-Modeli oluştur ve eğit
model = model.create_model(x_train.shape[1])

#4-Model oluşurken history nesnesini sakla, görselleştirmede kullanmak için.
model,history = trainer.train_model(model,x_train,y_train)

#5-Tahmin yap
y_pred,y_test = evaluator.evaluate_model(model,x_test,y_test)

#6-Görselleştir
visualization.graphs(history)
visualization.plot_confusion_matrix(y_pred,y_test)

#7-Modelin başarısını test et
p,r,f1 = metrics.get_fraud_scores(y_test,y_pred)
print(f'Keskinlik (Precision):{p:.4f}')
print(f'Duyarlılık (Recall):{r:.4f}')
print(f'F1-Skoru:{f1:.4f}')


print('='*30)
print('MODEL CANLI TEST')
print('='*30)

#Veriden rastgele bir işlem seçerek modeli test ediyorum
random_index= np.random.randint(0,len(x_test))
transaction= x_test[random_index].reshape(1,-1)

evaluator.final_output(model,transaction,scaler)
