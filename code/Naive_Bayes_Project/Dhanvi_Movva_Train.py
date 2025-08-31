# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import json

def cleantext(text):
    text = text.lower()
    text = text.strip()
    for letters in """[]!.,-!_@;':#$%^&*()+/?""":
        text = text.replace(letters, "")
    return text  


def remove_stopwords(words, stopwords):
    
    return words.difference(stopwords)

def countwords(words, is_spam, counted):
    for each_word in words:
        if each_word in counted:
            if is_spam == 1:
                counted[each_word][1] = counted[each_word][1] + 1
            else:
                counted[each_word][0] = counted[each_word][0] + 1
        else:
            if is_spam == 1:
                counted[each_word] = [0,1]
            else:
                counted[each_word] = [1,0]
    return counted

def make_percent_list(k, theCount, spams, hams):
    for each_key in theCount:
        theCount[each_key][0] = (theCount[each_key][0] + k)/(2* k + hams)
        theCount[each_key][1] = (theCount[each_key][1] + k)/(2* k + spams)
    return theCount





ham = 0
spam = 0
counted = {}

# Load stopwords
with open('/Users/dhanvi/work/Intro_ML/data/StopWords.txt', 'r') as f:
    stopwords = set(f.read().split())

# Process training data
with open('/Users/dhanvi/work/Intro_ML/data/SpamTrain.txt', 'r', encoding="utf-8") as fin:
    for row in fin:
        is_spam = int(row[:1])
        spam += is_spam
        ham += (1 - is_spam)
        row = cleantext(row)
        words = set(row.split()) 
        words = remove_stopwords(words, stopwords)  
        counted = countwords(words, is_spam, counted)  
    print(counted)
    counted = make_percent_list(1, counted, spam, ham)


with open("/Users/dhanvi/work/Intro_ML/code/Naive_Bayes_Project/BayesDict.txt", 'w') as fp:
    json.dump(counted, fp)

# Save spam/ham counts
with open("/Users/dhanvi/work/Intro_ML/code/Naive_Bayes_Project/HSCount.txt", "w") as fout:
    fout.write(f"{ham} {spam}")

print("Done")

