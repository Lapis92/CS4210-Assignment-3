#-------------------------------------------------------------------------
# AUTHOR: Amir Soleymani
# FILENAME: perceptron.py
# SPECIFICATION: description of the program
# FOR: CS 4210- Assignment #3
# TIME SPENT: how long it took you to complete the assignment
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#importing some Python libraries
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier #pip install scikit-learn==0.18.rc2 if needed
import numpy as np
import pandas as pd

n = [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]
r = [True, False]

df = pd.read_csv('optdigits.tra', sep=',', header=None) #reading the data by using Pandas library

X_training = np.array(df.values)[:,:64] #getting the first 64 fields to form the feature data for training
y_training = np.array(df.values)[:,-1]  #getting the last field to form the class label for training

df = pd.read_csv('optdigits.tes', sep=',', header=None) #reading the data by using Pandas library

X_test = np.array(df.values)[:,:64]    #getting the first 64 fields to form the feature data for test
y_test = np.array(df.values)[:,-1]     #getting the last field to form the class label for test

perceptron_max = 0
MLP_max = 0

for learning_rt in n: #iterates over n

    for shuffle_TF in r: #iterates over r

        #iterates over both algorithms
        algorithms = ["Perceptron", "MLP"]

        for algo in algorithms: #iterates over the algorithms

            #Create a Neural Network classifier
            if algo=="Perceptron":
               clf = Perceptron(eta0=learning_rt, shuffle=shuffle_TF, max_iter=1000)
            else:
               clf = MLPClassifier(activation='logistic', learning_rate_init=learning_rt, hidden_layer_sizes=25, shuffle=shuffle_TF, max_iter=1000)



            #Fit the Neural Network to the training data
            clf.fit(X_training, y_training)

            #make the classifier prediction for each test sample and start computing its accuracy
            predictionCount = 0
            correctPredictions = 0

            for (x_testSample, y_testSample) in zip(X_test, y_test):
                prediction = clf.predict([x_testSample])
                if prediction == y_testSample:
                    correctPredictions += 1
                predictionCount += 1
            accuracy = correctPredictions/predictionCount
            print("Algorithm: " + algo + ", learning rate=" + str(learning_rt) + " shuffle=" + str(shuffle_TF) + ", Accuracy: " + str(round(accuracy,3)))
            if algo == "Perceptron": perceptron_max = max(perceptron_max, accuracy)
            else: MLP_max = max(MLP_max, accuracy)

            #check if the calculated accuracy is higher than the previously one calculated for each classifier. If so, update the highest accuracy
            #and print it together with the network hyperparameters
            print("Highest Perceptron accuracy so far: " + str(round(perceptron_max,3)) + "\n\tParameters: learning rate=" + str(learning_rt) + " shuffle=" + str(shuffle_TF))
            print("Highest MLP accuracy so far: " + str(round(MLP_max,3)) + "\n\tParameters: learning rate=" + str(learning_rt) + " shuffle=" + str(shuffle_TF))
            print()











