import cv2
import os
import numpy

haar = cv2.data.haarcascades+"haarcascade_frontalface_default.xml"
datasets = "datasets"
width,height = (130,100)
print("Recognizing face - Please ensure sufficient lightning")
images,labels,names,id =([],[],{},0)

for (subdirs, dirs, files) in os.walk(datasets):
    for subdir in dirs:
        names[id] = subdir
        subjectpath = os.path.join(datasets, subdir)
        for filename in os.listdir(subjectpath):
            path = os.path.join(subjectpath,filename)
            images.append(cv2.imread(path,cv2.IMREAD_GRAYSCALE))
            labels.append(int(id))
        id =+ 1
images, labels = [numpy.array(lis) for lis in [images,labels]]
model = cv2.face.LBPHFaceRecognizer_create()
model.train(images,labels) 
face_casacade = cv2.CascadeClassifier(haar)
camera = cv2.VideoCapture(0)




