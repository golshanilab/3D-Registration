import zarr
import tifffile as tif
import numpy as np
from scipy import ndimage
import matplotlib.pyplot as plt

# regData = zarr.open('t2/registered_data.zarr', mode='r')
# rawData = zarr.open('t2/mapped_data.zarr', mode='r')

# for i in range(20):
#     plane = 25+i
#     tif.imwrite('raw_plane_'+str(plane)+'.tif', rawData[:,plane,:,:])
#     tif.imwrite('reg_plane_'+str(plane)+'.tif', regData[:,plane,:,:])


imageData = zarr.open('t2/mapped_data.zarr', mode='r')
vox = np.average(imageData[10:15],axis=0)
tif.imwrite('example.tif', vox)
# frame = imageData[10000]
# m,n,p = frame.shape
# frame = frame[0:m,0:n,0:p]
# w = np.ones((3,1,1))/5
# frame = frame/np.max(frame)
# frame = np.power(frame, 4)
# frame = ndimage.convolve(frame, w)
# print(frame.shape)


# fig, ax = plt.subplots(5, 7)
# ax[0,0].imshow(frame[0])
# ax[1,0].imshow(frame[1])
# ax[2,0].imshow(frame[2])
# ax[3,0].imshow(frame[3])
# ax[4,0].imshow(frame[4])
# ax[0,1].imshow(frame[5])
# ax[1,1].imshow(frame[6])
# ax[2,1].imshow(frame[7])
# ax[3,1].imshow(frame[8])
# ax[4,1].imshow(frame[9])
# ax[0,2].imshow(frame[10])
# ax[1,2].imshow(frame[11])
# ax[2,2].imshow(frame[12])
# ax[3,2].imshow(frame[13])
# ax[4,2].imshow(frame[14])
# ax[0,3].imshow(frame[15])
# ax[1,3].imshow(frame[16])





# plt.show()



