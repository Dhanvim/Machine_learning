# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import json

def cleantext(text):
    text = text.lower()
    text = text.strip
    for letters in text:
        if letters in """[]!.,-!_@;':#$%^&*()+/?""":
            text = text.replace(letters, "")
        return text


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



words = textline.split()
words = set(words)

spam = 0
ham = 0
counted = dict()

is_spam = int(textline[:1])


if is_spam == 1:
    spam += 1
else:
    ham += 1
    
with open("/Users/dhanvi/work/Intro_ML/code/BayesDict.txt", w):
    json.dump(vocab, fp)
print("Done")

with open("/Users/dhanvi/work/Intro_ML/code/BayesDict.txt", r):
    vocab = json.load(fp)

fout = open("/Users/dhanvi/work/Intro_ML/code/HSCount.txt","w")
fout.write(str(ham) + " " + str(spam))
fout.close()