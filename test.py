import matplotlib.pyplot as plt
import numpy as np

for i in range(1, 43):
    data = np.load(f'NSERP/{i:02}_label.npy')
    # data = data[0]
    print(data)