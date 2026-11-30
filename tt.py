import matplotlib.pyplot as plt
import numpy as np
import zarr

for i in range(3):
    fig,ax = plt.subplots(1)
    trace = np.random.rand(100)
    ax.plot(trace)

plt.show()