import numpy as np
import pandas as pd

def predict_temperature(year, w0, w1, w2, w3):
    return w0 + w1 * year + w2 * year * year + w3 * year * year * year


w0 = 5.27096768e+01
w1 = -8.51186657e-02 
w2 = 1.42542169e-03
w3 = -5.18039141e-06


year = int(input("Please enter a year (e.g., 25): "))
predicted_temp = predict_temperature(year, w0, w1, w2, w3)
print(f"The predicted average world temperature for the year {year} is: {predicted_temp:.2f}°F")

