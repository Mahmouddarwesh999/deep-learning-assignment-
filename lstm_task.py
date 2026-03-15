import numpy as np
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)
    
Wf, Whf, bf = 0.5, 0.1, 0.0  
Wi, Whi, bi = 0.6, 0.2, 0.0
Wc, Whc, bc = 0.7, 0.3, 0.0   
Wo, Who, bo = 0.8, 0.4, 0.0   

Wy, by = 4.0, 0.0

h = 0.0
C = 0.0

inputs = [1, 2, 3, 4]

print("--- LSTM Calculation Steps ---")

for t, x in enumerate(inputs):
 
    C_prev = C
    h_prev = h
    
    f = sigmoid(Wf * x + Whf * h_prev + bf)
    
    i = sigmoid(Wi * x + Whi * h_prev + bi)
    
    C_tilde = tanh(Wc * x + Whc * h_prev + bc)

    C = (f * C_prev) + (i * C_tilde)
    
    o = sigmoid(Wo * x + Who * h_prev + bo)
   
    h = o * tanh(C)
    
    print(f"Time Step {t+1} (Input {x}):")
    print(f"  Hidden State (h{t+1}): {h:.3f}")
    print(f"  Cell State (C{t+1}): {C:.3f}")

y_pred = Wy * h + by
print("-" * 30)
print(f"Final Prediction for x=4: {y_pred:.3f}")