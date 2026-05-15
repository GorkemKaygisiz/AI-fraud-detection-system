import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix 

def graphs(history):
#history nesnesi dictionary döner. .history özelliğiyle istediğimiz değerlere ulaşabiliriz.
#Verinin eğitim sırasındaki kaybını ve doğrulama kaybını karşılaştırmak için aynı grafikte çiziyorum.


    fig,ax =plt.subplots(1,2,figsize=(15,5))
    ax[0].plot(history.history['loss'],label='train loss')
    ax[0].plot(history.history['val_loss'],label='validation loss')
    ax[0].set_xlabel('Epoch')
    ax[0].set_ylabel('Loss')
    ax[0].set_title('Eğitim Kaybı')
    ax[0].legend()


#Modelin train verilerindeki başarısını ve test verilerindeki başarısını görselleştiriyorum.
#Overfitting kontrolü için önemli.

    ax[1].plot(history.history['accuracy'],label='train accuracy')
    ax[1].plot(history.history['val_accuracy'],label='validation accuracy')
    ax[1].set_xlabel('Epoch')
    ax[1].set_ylabel('Accuracy')
    ax[1].set_title('Eğitim Doğruluk Oranı')
    ax[1].legend()

    

    plt.show()


def plot_confusion_matrix(y_pred,y_test):
    #Hata matrisini Seaborn kullanarak görselleştiriyorum

    cm = confusion_matrix(y_test,y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=['Normal','Fraud'],yticklabels=['Normal','Fraud'])
    plt.title('Confusion Matrix')
    plt.xlabel('Tahmin Edilen Durum')
    plt.ylabel('Gerçek Durum')

    plt.show()