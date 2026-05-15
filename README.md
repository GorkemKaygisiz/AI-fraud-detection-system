# 🚀 CREDIT CARD FRAUD DETECTION WITH DEEP LEARNING

## 🛠️ TECHNOLOGIES THAT I USE
* Python
* Pandas
* Scikit-Learn
* Matplotlib
* Seaborn
* TensorFlow

## 💬 THE PROBLEM
> Detecting fraudulent transactions is a classic **Imbalanced Data** problem. Due to lack of enough fraud cases compared to normal transactions, traditional machine learning models often fail. This project builds a Deep Learning pipeline to catch rare anomalies.

## DATASET
* **SOURCE**: You can download the dataset from [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
* Dataset consists of 31 columns.
* ``Amount``, ``Time`` and ``V1-V28`` are used as features.
* The ``Class`` column is target value. (1 for fraud, 0 for normal).
* Fraud transactions are less than 1% of the entire data.

## ⚙️ PROJECT ARCHITECTURE
``` text
├── data/                   # Contains the dataset 
├── src/                  
│   ├── data_loader.py      # Loads raw data
│   ├── preprocessing.py    # Handles feature scaling and train/test splitting
│   ├── model.py            # Create the Deep Learning model architecture
│   ├── trainer.py          # Trains the model
│   ├── evaluator.py        # Evaluate and predict
│   └── visualization.py    # Plots performance graphs and confusion matrix
├── utils/                  # Utility scripts for model's statistic succesion
│   └── metrics.py          # Calculates Precision, Recall, and F1-Score
├── eda.ipynb               # Jupyter Notebook for Exploratory Data Analysis
├── main.py                 # The main entry point to run the entire pipeline
├── requirements.txt        # List of required Python dependencies
└── README.md               # Project documentation
```
## 💻 THE MODEL
* Built a sequential Neural Network with **32-16-8-1** Dense layers. 
* Applied a **0.2 Dropout rate** to prevent overfitting.
* In ``trainer.py``, I used the **Early Stopping** mechanism. If the val_loss does not decrease for 3 steps, the model stops training and goes back to the best learning point.

## 📈 VISUALIZATION

![Training Loss & Accuracy](<images/Training Loss & Accuracy.png>)
![Confusion Matrix](<images/Confusion Matrix.png>)


## 💡 RESULTS

| Metric | Score |
| :--- | :--- |
| **Precision** | 0.6535 |
| **Recall** | 0.8469 |
| **F1-Score** | 0.7378 |

* This means model catches about 84% of all fraud transactions.
## ⚠️ WARNING
> Because Deep Learning uses random weights at the start, your results might be different like 1-2%.