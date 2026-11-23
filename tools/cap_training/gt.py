import cv2, numpy as np
im = cv2.imread("/home/qute/projects/Specimen_Yolo/sample.jpeg"); print(im.shape)
im = cv2.resize(im,(1500,2000),interpolation=cv2.INTER_AREA); cv2.imwrite("smp/s1500.jpg",im)
g = cv2.medianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),5)
c = cv2.HoughCircles(g,cv2.HOUGH_GRADIENT,dp=1.2,minDist=48,param1=120,param2=22,minRadius=24,maxRadius=40)[0]
# keep circles that are bright caps
keep=[]
for x,y,r in c:
    m=np.zeros(g.shape,np.uint8); cv2.circle(m,(int(x),int(y)),int(r*0.8),255,-1)
    if cv2.mean(g,m)[0]>170: keep.append((x,y,r))
print(len(c),len(keep))
np.save("smp/hough.npy",np.array(keep))
o=im.copy()
for i,(x,y,r) in enumerate(keep): cv2.circle(o,(int(x),int(y)),int(r),(0,0,255),2); cv2.circle(o,(int(x),int(y)),4,(0,255,0),-1)
cv2.imwrite("smp/gt_top.jpg",o[200:1050]); cv2.imwrite("smp/gt_bot.jpg",o[950:1800])
