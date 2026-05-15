from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

#Amount ve Time sütunları büyük değerler içerdiği için ölçeklendiriyoruz ki makine büyük değerin büyük etkisi olduğunu düşünmesin.
#StandardScaler veriyi 2 boyutlu istediği için reshape(-1,1) ile 2 boyutlu yapıyoruz.
#Class hedef değişken olduğu için ölçeklendirmiyorum
def scale_features(df):

    df_cleaned = df.copy()
    sc = StandardScaler()

    #Class dışındaki tüm değerleri alıyorum ve ölçeklendiriyorum.
    features = df_cleaned.drop('Class', axis=1).columns
   
    df_cleaned[features] = sc.fit_transform(df_cleaned[features])   
    return df_cleaned,sc




#Features = x
#Target = y
#Elimizdeki fraud oranı veri setine kıyasla çok düşük olduğu için stratify=y ile seçilen eğitim verisine mutlaka dolandırıcılık örneği koymasını sağlıyorum.
def split_data(df):
    x=df.drop('Class',axis=1).values
    y=df['Class'].values

    x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)
    return x_train,x_test,y_train,y_test