import cv2
from ultralytics import YOLO
from mutagen.mp3 import MP3
from gtts import gTTS
import pyglet
import os, time



    


def playvoice(class_name):
    
    playtext = f"{class_name} detected. Vehicle speed is being reduced for safety."
    tts = gTTS(text=playtext, lang='en')
    ttsname = "voice.mp3"
    tts.save(ttsname)
    audio = MP3("voice.mp3")
    val = audio.info.length
    x = int(val) + 1
    print("Audio length", x)
    music = pyglet.media.load(ttsname, streaming=False)
    music.play()
    os.remove(ttsname)
    time.sleep(x)


def startEngine():
    print('Called..')
    # Load the YOLO model
    model = YOLO("model/traffic_sign.pt")
    
    # Set video capture properties
    width = 1280
    height = 800
  
 
    
    # Try initializing the default camera (0), or change to 1 if you're using an external camera
    cap = cv2.VideoCapture(0)  # If using an external camera, change this index to 1 or 2
    
    # Set video resolution explicitly, but try default if the camera doesn’t support the set resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    
    # Check if the camera opened successfully
    if not cap.isOpened():
        print("Error: Could not open video stream.")
        exit()
    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Can't receive frame (stream end?). Exiting ...")
            break
    
        # Run object detection
        detect_params = model.predict(source=[frame], conf=0.1, save=False)
        
        for box in detect_params[0].boxes:
            clsID = box.cls.numpy()[0]
            conf = box.conf.numpy()[0]
            bb = box.xyxy.numpy()[0]
            
            class_name = model.names[clsID] 
            
            
            x1 = int(bb[0])
            x2 = int(bb[2])
            y1 = int(bb[1])
            y2 = int(bb[3])
    
            
    
            if conf >= 0.85:
                text = class_name+ str(round(conf, 3)) + "%"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,0,255), 3)
                font = cv2.FONT_HERSHEY_COMPLEX
                cv2.putText(frame, text, (x1, y1), font, 1, (0,0,255), 2)
                count = count + 1
                print('Count: ',count)
                if count == 5 :
                    cv2.imwrite("output.jpg", frame)
                    # import WhatsAppSender
                    # WhatsAppSender.sendInfoWA("output.jpg",mob,officerName,lat,long)
                    playvoice(class_name)
                    time.sleep(2)
                    count = 0
    
                
        # Display the resulting frame
        cv2.imshow('Traffic Sign Detection System', frame)
    
        # Break on 'q' key press
        if cv2.waitKey(1) == ord('q'):
            
            break
    
    # Release the capture and destroy all windows
    cap.release()
    cv2.destroyAllWindows()
    
#detectDeforestration()
startEngine()