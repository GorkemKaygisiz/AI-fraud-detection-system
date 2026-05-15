import pandas as pd
import numpy as np

def load_data(data_path):
    #CSV dosyasını pandas kullanarak okuyorum
    try:
        df = pd.read_csv(data_path)
        print(f"Veri Boyutu:{df.shape}\nFeature Sayısı:{len(df.columns)-1}\nFraud Oranı:{df[df['Class']==1].shape[0]/len(df)*100}")
        return df
    except Exception as e:
        print(f'Veri yükleme sırasında hata oluştu:{e}')
        return None
    
