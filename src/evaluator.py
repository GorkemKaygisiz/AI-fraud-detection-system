import numpy as np
def evaluate_model (model,x_test,y_test):
    
#Modeli eğittikten sonra tahmin yaptırıyorum.
#0.2'den büyükse fraud, küçükse normal
    y_pred = model.predict(x_test)
    y_pred = np.where(y_pred>0.2,1,0)
    return y_pred,y_test


def final_output(model,transaction,scaler):

    risk_score_array = model.predict(transaction,verbose=0)
    risk_score = risk_score_array[0,0]

    #Daha önce scale ettiğim transaction işlemini geri normal haline döndürüyorum.
    transaction=scaler.inverse_transform(transaction)
    amount = transaction[0,-1]

    if risk_score>0.2:
        print(f'Transaction Amount:{amount:.2f}')
        print(f'Risk Score:{risk_score:.2f}')
        print(f'⚠️ Fraud Detected')
    else:
        print(f'Transaction Amount:{amount:.2f}')
        print(f'Risk Score:{risk_score:.2f}')
        print(f'✅ Safe Transaction')