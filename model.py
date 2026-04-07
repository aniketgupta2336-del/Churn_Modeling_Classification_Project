from sklearn.svm import SVC
def train_model(X_train,y_train,C,kernel):
    model = SVC(C=C, kernel=kernel)
    model.fit(X_train,y_train)
    return model