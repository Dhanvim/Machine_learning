# -*- coding: utf-8 -*-

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import json

#functions
def cleanText(text):
    text = text.lower()
    text = text.strip()
    for letters in """[]!.,-!_@;':#$%^&*()+/?""":
        text = text.replace(letters, "")
    return text  


#naive bayes
def naiveBayes(subject, weights, ham, spam):
    hamProb = ham / (ham + spam)
    spamProb = spam / (ham + spam)

    subject = cleanText(subject)
    words = subject.split()

    logHam = np.log(hamProb)
    logSpam = np.log(spamProb)

    for word in words:
        if word in weights:
            logHam += np.log(weights[word][0])
            logSpam += np.log(weights[word][1])

    hamProb = np.exp(logHam)
    spamProb = np.exp(logSpam)
    
    spamProb = spamProb / (hamProb + spamProb)

        
    return spamProb

#confusion matrix
def confusionMatrix(fname, probs, ham, spam, stopwords, cutoff):
    tp = 0
    tn = 0
    fp = 0
    fn = 0

    with open(fname, "r", encoding="unicode-escape") as fin:
        for line in fin:
            parts = line.strip().split(" ", 1)
            trueLabel, subject = parts
            trueLabel = int(trueLabel)

            predLabel = naiveBayes(subject, probs, ham, spam)

            if trueLabel == 1 and predLabel >= cutoff:
                tp += 1
            elif trueLabel == 0 and predLabel >= cutoff:
                fp += 1
            elif trueLabel == 0 and predLabel < cutoff:
                tn += 1
            elif trueLabel == 1 and predLabel < cutoff:
                fn += 1

    print(f"cutoff: {cutoff}")
    return tp, fp, tn, fn

def metrics(tp, fp, tn, fn):
    accuracy = (tp + tn) / (tp + fp + tn + fn)
    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if precision + recall > 0 else 0

    return accuracy, precision, recall, f1



#Main
with open("/Users/dhanvi/work/Intro_ML/code/Naive_Bayes_Project/BayesDict.txt", "r") as fin:
    weights = json.load(fin)


with open('/Users/dhanvi/work/Intro_ML/code/Naive_Bayes_Project/HSCount.txt', "r") as fin:
    counts = fin.read().split()
    ham = int(counts[0])
    spam = int(counts[1])


with open('/Users/dhanvi/work/Intro_ML/data/StopWords.txt', 'r') as f:
    stopwords = set(f.read().split())

testfile = "/Users/dhanvi/work/Intro_ML/data/SpamTest.txt"


y1 = []
y2 = []
y3 = []
y4 = []
for i in range(0, 20):
    cutoff = 0.1 + 0.05 * i

    tp, fp, tn, fn = confusionMatrix(testfile, weights, ham, spam, stopwords, cutoff)
    accuracy, precision, recall, f1 = metrics(tp, fp, tn, fn)
    """
    print(f"Accuracy: {accuracy}")
    print(f"Precision: {precision}")
    print(f"Recall: {recall}")
    print(f"F1 Score: {f1}")    
    print(f"True Positives (TP): {tp}")
    print(f"False Positives (FP): {fp}")
    print(f"True Negatives (TN): {tn}")
    print(f"False Negatives (FN): {fn}")
   
    print("")
    """
    y1.append(accuracy)
    y2.append(precision)
    y3.append(recall)
    y4.append(f1)
    
    
    #graph
x = np.arange(0.05, 1.05, 0.05)
plt.plot(x, y1, label='Accuracy')
plt.plot(x, y2, label='Precision')
plt.plot(x, y3, label='Recall')
plt.plot(x, y4, label='F1')
plt.legend()
plt.xlabel("Cutoff to Predict TP")
plt.ylabel("Value of metric")