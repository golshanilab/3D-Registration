import numpy as np
from scipy import ndimage, signal, sparse
import matplotlib.pyplot as plt
from tqdm import tqdm

def context_region(clnmsk, pix_pad=0):
    n,m = clnmsk.shape
    rows = np.any(clnmsk, axis=1)
    cols = np.any(clnmsk, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    
    top = rmin-pix_pad
    if top < 0:
        top = 0
    bot = rmax+pix_pad
    if bot > n:
        bot = n
    lef = cmin-pix_pad
    if lef < 0:
        lef = 0
    rig = cmax+pix_pad
    if rig > m:
        rig = m
    
    return top,bot,lef,rig

def pb_correct(im_data,fs):
    
    medn = np.median(im_data,axis=0)
    im_data = (im_data - medn[np.newaxis,:])
    bfilt,afilt = signal.butter(2, 1/3,'highpass', fs=fs)
    clean_data = signal.filtfilt(bfilt,afilt,im_data, axis=0)
    
    return clean_data

def define_background(imageData, box):

    # Define Background
    n,m,p = imageData[0].shape
    t1 = box[0]-10
    t2 = box[0]-12
    b1 = box[1]+10
    b2 = box[1]+12
    l1 = box[2]-28
    l2 = box[2]-30
    r1 = box[3]+28
    r2 = box[3]+30
    zt1 = box[4]-28
    zt2 = box[4]-30
    zb1 = box[5]+28
    zb2 = box[5]+30
    
    if t1 < 0:
        t1 = 0
    if t2 < 0:
        t2 = 0
    if b1 > n:
        b1 = n
    if b2 > n:
        b2 = n
    if l1 < 0 :
        l1 = 0
    if l2 < 0:
        l2 = 0
    if r1 > m:
        r1 = m
    if r2 > m:
        r2 = m
    if zt1 < 0 :
        zt1 = 0
    if zt2 < 0:
        zt2 = 0
    if zb1 > p:
        zb1 = p
    if zb2 > p:
        zb2 = p
    
    print(t1,t2,b1,b2,l1,l2,r1,r2,zt1,zt2,zb1,zb2)
    bg_top = np.zeros((len(imageData),t1-t2,r2-l2,zb2-zt2))
    print(bg_top.shape)
    bg_bot = np.zeros((len(imageData),b2-b1,r2-l2,zb2-zt2))
    print(bg_bot.shape)
    bg_lef = np.zeros((len(imageData),b1-t1,l1-l2,zb2-zt2))
    print(bg_lef.shape)
    bg_rig = np.zeros((len(imageData),b1-t1,r2-r1,zb2-zt2))
    print(bg_rig.shape)
    bg_upp = np.zeros((len(imageData),b1-t1,r1-l1,zt1-zt2))
    print(bg_upp.shape)
    bg_dwn = np.zeros((len(imageData),b1-t1,r1-l1,zb2-zb1))
    print(bg_dwn.shape)
    
    for i in tqdm(range(len(imageData))):
        bg_top[i] = imageData[i,t2:t1,l2:r2,zt2:zb2]

        bg_bot[i] = imageData[i,b1:b2,l2:r2,zt2:zb2]

        bg_lef[i] = imageData[i,t1:b1,l2:l1,zt2:zb2]

        bg_rig[i] = imageData[i,t1:b1,r1:r2,zt2:zb2]

        bg_upp[i] = imageData[i,t1:b1,l1:r1,zt2:zt1]

        bg_dwn[i] = imageData[i,t1:b1,l1:r1,zb1:zb2]

    
    
    bg_pix = np.concatenate((bg_top.reshape(len(imageData),-1),bg_bot.reshape(len(imageData),-1),bg_lef.reshape(len(imageData),-1),bg_rig.reshape(len(imageData),-1),bg_upp.reshape(len(imageData),-1),bg_dwn.reshape(len(imageData),-1)),axis=1)
    print(bg_pix.shape)
    if b1 == b2:
        bg_pix = np.concatenate((bg_top.reshape(len(imageData),-1),bg_lef.reshape(len(imageData),-1),bg_rig.reshape(len(imageData),-1),bg_upp.reshape(len(imageData),-1),bg_dwn.reshape(len(imageData),-1)),axis=1)
    
    if t1 == t2:
        bg_pix = np.concatenate((bg_bot.reshape(len(imageData),-1),bg_lef.reshape(len(imageData),-1),bg_rig.reshape(len(imageData),-1),bg_upp.reshape(len(imageData),-1),bg_dwn.reshape(len(imageData),-1)),axis=1)
        
    if l1 == l2:
        bg_pix = np.concatenate((bg_top.reshape(len(imageData),-1),bg_bot.reshape(len(imageData),-1),bg_rig.reshape(len(imageData),-1),bg_upp.reshape(len(imageData),-1),bg_dwn.reshape(len(imageData),-1)),axis=1)
    
    if r1 == r2:
        bg_pix = np.concatenate((bg_top.reshape(len(imageData),-1),bg_bot.reshape(len(imageData),-1),bg_lef.reshape(len(imageData),-1),bg_upp.reshape(len(imageData),-1),bg_dwn.reshape(len(imageData),-1)),axis=1)
        
    if zt1 == zt2:
        bg_pix = np.concatenate((bg_top.reshape(len(imageData),-1),bg_bot.reshape(len(imageData),-1),bg_lef.reshape(len(imageData),-1),bg_rig.reshape(len(imageData),-1),bg_dwn.reshape(len(imageData),-1)),axis=1)
    
    if zb1 == zb2:
        bg_pix = np.concatenate((bg_top.reshape(len(imageData),-1),bg_bot.reshape(len(imageData),-1),bg_lef.reshape(len(imageData),-1),bg_rig.reshape(len(imageData),-1),bg_upp.reshape(len(imageData),-1)),axis=1)
        
    #bg_pix = cp.array(bg_pix)
    
    return bg_pix

def background_svd(background_px, npc=6, lmd=0.01):
    
    U,Z,V = np.linalg.svd(background_px)
    Ub = U[:,0:npc]
    UbT = np.transpose(Ub)
    a = np.matmul(UbT,Ub)
    fnorm = np.sum(np.square(Ub))
    I = np.identity(npc)
    b = np.linalg.inv(a+lmd*fnorm*I)
    
    return Ub, UbT, b

def trace_extraction(imageData, roi, fs=500):
    trace = np.zeros(len(imageData))
    for i in tqdm(range(len(imageData))):
        trace[i] = np.average(imageData[i,roi[0]:roi[1],roi[2]:roi[3],roi[4]:roi[5]])
    background = define_background(imageData, roi)
    print(background.shape)
    Ub, UbT, b = background_svd(background)
    beta = np.matmul(np.matmul(b,UbT),trace)
    output = trace - np.matmul(Ub,beta)
    
    return output
    #return mask, trace, spikeIdx, spk_template, snr
    
def extract_spks(trace, th):
    #thsh = np.median(np.absolute(trace))*th
    thsh = np.std(-trace[trace<0])*th
    bf, af = signal.butter(2, 1, 'highpass',fs=500)
    find_first = signal.filtfilt(bf,af,trace)
    spks, props = signal.find_peaks(find_first,threshold=thsh)
    spks = spks[spks>5]
    spk_win = 5
    t_rec = np.zeros(len(trace))
    t_rec[spks] = 1
    qq = signal.convolve(t_rec, np.ones((2*spk_win)+1),'same')
    noise = trace[qq<0.5]
    
    freq,pxx = signal.welch(noise,nfft=len(trace),return_onesided=False,scaling='density')
    pxx = np.sqrt(pxx)
    
    # if len(trace)%2 == 0:
    #     pxx = np.append(pxx[:-1],np.flip(pxx[:-1]))
    # else:
    #     pxx = np.append(pxx,np.flip(pxx[:-1]))
    
    # Pre-whiten signal
    whitened = np.fft.fft(np.copy(trace))/pxx
    whitened = np.real(np.fft.ifft(whitened))
    #whitened[:20] = 0
    #whitened[-20:] = 0
            
    spk_mat_white = np.zeros((len(spks),(2*spk_win)+1))
    
    for k in range(len(spks)):
        spk_white = np.copy(whitened[spks[k]-spk_win:spks[k]+spk_win+1])
        #spk_white = spk_white - np.amin(spk_white)
        spk_white = spk_white/np.amax(spk_white)
        spk_mat_white[k] = spk_white
                
    # Match filter spike extraction from whitened signal
    match_temp = np.average(spk_mat_white,axis=0)
    extract = signal.correlate(whitened,match_temp,'same') 
    #thsh = np.median(np.absolute(extract))*(th*(7.5/10))
    thsh = np.std(-extract[extract<0])*(th*(9/10))
    spikeIdx = signal.find_peaks(extract,height=thsh)[0]
    
    spk_mat = np.zeros((len(spikeIdx),(2*spk_win)+1))
            
    for k in range(len(spikeIdx)):
        spk = np.copy(trace[spikeIdx[k]-spk_win:spikeIdx[k]+spk_win+1])
        spk_mat[k] = spk - np.amin(spk)
    
    spk_wave = np.average(spk_mat,axis=0)
    spiketrain = np.zeros(len(trace))
    spiketrain[spikeIdx] = 1
    qq = signal.convolve(spiketrain, np.ones((2*spk_win)+1),'same')
    sign = np.amax(spk_wave) - np.amin(spk_wave)
    nois = np.std(trace[qq<0.5])
    snr = sign/nois

    # fig, ax = plt.subplots(4)
    # ax[0].plot(trace)
    # ax[1].plot(whitened)
    # ax[2].plot(extract)
    # ax[3].plot(match_temp)

    # plt.show()
    fig, ax = plt.subplots(1,2, gridspec_kw={'width_ratios':[6,1]})
    ax[0].plot(trace/100)
    ax[0].scatter(spikeIdx,trace[spikeIdx]/100,c='red',s=9)
    ax[1].plot(spk_wave/100)
    ax[1].annotate('SNR: '+str(round(snr,2)), xy=(7,(np.amax(spk_wave)/100)*(3/4)))
    ax[0].set_ylabel('$\Delta$ f/f')
    

    return spikeIdx, spk_wave, snr

    


            
            
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
    
    
    

    
