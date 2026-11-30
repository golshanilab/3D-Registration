import zarr
import numpy as np
import multiprocessing
import tifffile as tif
import os


def map_data(imageData, start_idx, files, fname, roi):

    for i, file in enumerate(files):
        image = tif.imread(os.path.join(fname,file))
        image = image[roi[0]:roi[1],roi[2]:roi[3],roi[4]:roi[5]]
        even_planes = image[::2,:,:]
        odd_planes = image[1::2,:,:]
        imageData[start_idx+i,:, :,:] = (even_planes+odd_planes)/2

if __name__ == '__main__':
    roi = [0,74,50,240,40,270]
    fname = os.path.normpath('t2/t2')

    files = [f for f in os.listdir(fname) if f.endswith('.tif')]
    files.sort(key=lambda x: '{0:0>20}'.format(x).lower())
    length = len(files)
    print(length)
    cores = multiprocessing.cpu_count()-4

    files_per_core = int(length//cores)
    frame = tif.imread(os.path.join(fname,files[0]))
    frame = frame[roi[0]:roi[1],roi[2]:roi[3],roi[4]:roi[5]]
    n,m,p = frame.shape
    n = n//2
    print(frame.shape)
    data_type = frame.dtype

    mapped_file_path = os.path.join(os.path.dirname(fname),'sources','s3_mapped_data.zarr')
    synch_file_path = os.path.join(os.path.dirname(fname),'sources', 's3_mapped_data.sync')

    sync = zarr.ProcessSynchronizer(synch_file_path)
    imageData = zarr.open_array(mapped_file_path, mode='a', shape=(length,n,m,p), chunks=(1,n,m,p), synchronizer=sync)

    procs = np.empty(cores, dtype=object)

    for i in range(cores):
        start_idx = i*files_per_core
        if i == cores-1:
            end_idx = length
        else:
            end_idx = (i+1)*files_per_core

        procs[i] = multiprocessing.Process(target=map_data, args=(imageData, start_idx, files[start_idx:end_idx], fname, roi))
        procs[i].start()

    for i in range(cores):
        procs[i].join()