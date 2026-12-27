import cv2
import os
from keras.models import load_model
import numpy as np
from pygame import mixer
import time
import tkinter as tk
from datetime import datetime

root=tk.Tk()
root.title("Drowsiness Detection")
root.geometry("700x500")
root.resizable(0,0)
root.iconbitmap("R.ico")

var_text = """
-----Guidelines-----

1. Press 'start' to capture.

2. Press 'History' to see drowsiness
   history.
   
3. Press 'Q' in your keyboard to stop
"""

def open_hist():
    os.system("explorer .\history")

def main():
    start_button.config(state = "disable",text = "Loading ...")
    mixer.init()
    sound = mixer.Sound('alarm.wav')

    face = cv2.CascadeClassifier('haar cascade files\\haarcascade_frontalface_alt.xml')
    leye = cv2.CascadeClassifier('haar cascade files\\haarcascade_lefteye_2splits.xml')
    reye = cv2.CascadeClassifier('haar cascade files\\haarcascade_righteye_2splits.xml')



    lbl=['Close','Open']

    model = load_model('models/cnncat2.h5')
    path = os.getcwd()
    cap = cv2.VideoCapture(0)
    font = cv2.FONT_HERSHEY_COMPLEX_SMALL
    count=0
    score=0
    thicc=2
    rpred=[99]
    lpred=[99]

    root.destroy()

    while(True):
        ret, frame = cap.read()
        frame = cv2.flip(frame,1)
        frame = cv2.resize(frame,(500,400))
        height,width = frame.shape[:2] 

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        faces = face.detectMultiScale(gray,minNeighbors=5,scaleFactor=1.1,minSize=(25,25))
        left_eye = leye.detectMultiScale(gray)
        right_eye =  reye.detectMultiScale(gray)

        cv2.rectangle(frame, (0,height-50) , (200,height) , (0,0,0) , thickness=cv2.FILLED )

        for (x,y,w,h) in faces[:1]:
            cv2.rectangle(frame, (x,y) , (x+w,y+h) , (100,100,100) , 1 )

        for (x,y,w,h) in right_eye[:1]:
            r_eye=frame[y:y+h,x:x+w]
            count=count+1
            r_eye = cv2.cvtColor(r_eye,cv2.COLOR_BGR2GRAY)
            r_eye = cv2.resize(r_eye,(24,24))
            r_eye= r_eye/255
            r_eye=  r_eye.reshape(24,24,-1)
            r_eye = np.expand_dims(r_eye,axis=0)
            rpred = np.argmax(model.predict(r_eye),axis = 1)
            if(rpred[0]==1):
                lbl='Open' 
            if(rpred[0]==0):
                lbl='Closed'
            break

        for (x,y,w,h) in left_eye[:1]:
            l_eye=frame[y:y+h,x:x+w]
            count=count+1
            l_eye = cv2.cvtColor(l_eye,cv2.COLOR_BGR2GRAY)  
            l_eye = cv2.resize(l_eye,(24,24))
            l_eye= l_eye/255
            l_eye=l_eye.reshape(24,24,-1)
            l_eye = np.expand_dims(l_eye,axis=0)
            lpred = np.argmax(model.predict(l_eye), axis = 1)
            if(lpred[0]==1):
                lbl='Open'   
            if(lpred[0]==0):
                lbl='Closed'
            break

        if(rpred[0]==0 and lpred[0]==0):
            score=score+1
            cv2.putText(frame,"Closed",(10,height-20), font, 1,(255,255,255),1,cv2.LINE_AA)
        else:
            score=score-1
            cv2.putText(frame,"Open",(10,height-20), font, 1,(255,255,255),1,cv2.LINE_AA)
        
            
        if(score<0):
            score=0   
        cv2.putText(frame,'Seconds:'+str(score),(100,height-20), font, 1,(255,255,255),1,cv2.LINE_AA)
        if(score>15):
            curtime = os.path.join("history",str(datetime.now()).split(".")[0].replace(" ","_").replace(":","-")+".jpg")
            # print(os.path.join(path,curtime))
            cv2.imwrite(os.path.join(path,curtime),frame)
            try:
                sound.play()
                
            except:
                pass
            if(thicc<16):
                thicc= thicc+2
            else:
                thicc=thicc-2
                if(thicc<2):
                    thicc=2
            cv2.rectangle(frame,(0,0),(width,height),(0,0,255),thicc) 
        cv2.imshow('frame',frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

left_frame=tk.Frame(root,background="#3791ff",width=300,height=500)
tk.Label(left_frame,text="Drowsiness Detection",foreground="#FFFFFF",background="#3791ff",font=("Fira Code",16,'bold')).place(x=5,y=60)
tk.Label(left_frame,text=var_text,foreground="#FFFFFF",background="#3791ff",font=("Consolas",10,'italic')).place(x=5,y=120)
left_frame.pack(side=tk.LEFT,expand=1)

right_frame = tk.Frame(root,width=400,height=500,background="#FFFFFF")
start_button = tk.Button(right_frame,text="Start",background='#e6e6e6',command=main)
start_button.place(x=150,y=250,width=120,height=28)
hist_button = tk.Button(right_frame,text="History",background='#e6e6e6',command=open_hist)
hist_button.place(x=150,y=400,width=120,height=28)
right_frame.pack(fill=tk.BOTH,expand=1)

root.mainloop()
