import zarr
import tifffile as tif
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from scipy import signal

data = zarr.open('t2/registered_data.zarr', mode='r')
t,m,n,p = data.shape

roi_1 = [32,41,168,180,122,135]
roi_2 = [36,50,115,127,182,194]
roi_3 = [32,42,168,181,136,152]
roi_4 = [38,50,105,120,159,176]
roi_5 = [33,46,138,152,132,147]
sources = [roi_1,roi_2,roi_3,roi_4,roi_5]
bfilt,afilt = signal.butter(2, 1,'highpass', fs=500)


for j in range(len(sources)):

    roi_coords = sources[j]
    source = np.zeros((t,roi_coords[1]-roi_coords[0],roi_coords[3]-roi_coords[2],roi_coords[5]-roi_coords[4]))
    end = int(t/1000)

    for i in tqdm(range(end)):
        if i < end-1:
            source[i*1000:(i+1)*1000] = data[i*1000:(i+1)*1000,roi_coords[0]:roi_coords[1],roi_coords[2]:roi_coords[3],roi_coords[4]:roi_coords[5]]
        else:
            source[i*1000:] = data[i*1000:,roi_coords[0]:roi_coords[1],roi_coords[2]:roi_coords[3],roi_coords[4]:roi_coords[5]]

    trace = np.average(source, axis=(1,2,3))
    trace = trace - np.median(trace)
    #trace = signal.filtfilt(bfilt,afilt,trace)
    
    fig,ax = plt.subplots(1)
    ax.plot(trace)
    ax.set_title('Source '+str(j+1))
    ax.set_xlabel('Frame')
    ax.set_ylabel('Intensity')

plt.show()

#tif.imwrite('reg_plane_'+str(plane)+'.tif', data[:,plane,:,:])

# for i in range(len(data)):
#     tif.imwrite('reg_plane_'+str(i)+'.tif', data[i,plane,:,:])