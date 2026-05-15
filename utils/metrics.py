from sklearn.metrics import precision_score, recall_score,f1_score
def get_fraud_scores(y_test,y_pred):
#Modelin başarısını test etmek için metrikler kullanıyorum

#Precision: Modelin 'Fraud' dediği işlemlerin yüzde kaçı gerçekten fraud ?
#Recall: Verisetinde var olan tüm dolandırıcılık işlemlerinin yüzde kaçını yakalayabildi ?
#F1-SCORE: Precision ve Recall değerlerinin dengeli ortalaması.
    precision = precision_score(y_test,y_pred)
    recall = recall_score(y_test,y_pred)
    f1 = f1_score(y_test,y_pred)
    return precision,recall,f1