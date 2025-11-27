import cv2
import os
from flask import Flask, request, render_template
from datetime import date, datetime
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd
import joblib
import time
import warnings
from sklearn.exceptions import InconsistentVersionWarning

# Suppress scikit-learn version warning (safe)
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

app = Flask(__name__)

nimgs = 10

# Load background image (with error handling)
try:
    imgBackground = cv2.imread("background.png")
    if imgBackground is None:
        raise FileNotFoundError
except:
    print("Warning: background.png not found! Using blank background.")
    imgBackground = np.zeros((720, 1280, 3), dtype=np.uint8)

datetoday = date.today().strftime("%m_%d_%y")
datetoday2 = date.today().strftime("%d-%B-%Y")

# Create required folders
for folder in ['Attendance', 'static', 'static/faces']:
    if not os.path.isdir(folder):
        os.makedirs(folder)

# Create today's attendance file if not exists
csv_path = f'Attendance/Attendance-{datetoday}.csv'
if not os.path.isfile(csv_path):
    with open(csv_path, 'w') as f:
        f.write('Name,Roll,Time\n')

face_detector = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
if face_detector.empty():
    print("ERROR: haarcascade_frontalface_default.xml not loaded! Check file path.")
    exit()


def totalreg():
    return len(os.listdir('static/faces'))


def extract_faces(img):
    if img is None or img.size == 0:
        return []
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(50, 50))
        return faces
    except:
        return []


def identify_face(facearray):
    try:
        model = joblib.load('static/face_recognition_model.pkl')
        pred = model.predict(facearray)
        return pred[0] if len(pred) > 0 else "Unknown"
    except:
        return "Unknown"


def train_model():
    faces = []
    labels = []
    userlist = os.listdir('static/faces')
    if not userlist:
        return
    for user in userlist:
        for imgname in os.listdir(f'static/faces/{user}'):
            img_path = f'static/faces/{user}/{imgname}'
            img = cv2.imread(img_path)
            if img is not None:
                resized_face = cv2.resize(img, (50, 50))
                faces.append(resized_face.ravel())
                labels.append(user)
    if len(faces) == 0:
        return
    faces = np.array(faces)
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(faces, labels)
    joblib.dump(knn, 'static/face_recognition_model.pkl')
    print("Model trained and saved successfully!")


# Robust CSV reading (handles OneDrive lock)
def safe_read_csv(path):
    for _ in range(5):
        try:
            return pd.read_csv(path)
        except (PermissionError, OSError):
            time.sleep(0.5)
    return pd.DataFrame(columns=['Name', 'Roll', 'Time'])


# Robust CSV writing
def safe_append_csv(path, line):
    for _ in range(5):
        try:
            with open(path, 'a', newline='', encoding='utf-8') as f:
                f.write(line + '\n')
            return
        except (PermissionError, OSError):
            time.sleep(0.5)


def extract_attendance():
    df = safe_read_csv(csv_path)
    if df.empty:
        return [], [], [], 0
    return df['Name'].tolist(), df['Roll'].tolist(), df['Time'].tolist(), len(df)


def add_attendance(name):
    try:
        username = name.split('_')[0]
        userid = name.split('_')[1]
        current_time = datetime.now().strftime("%H:%M:%S")
        df = safe_read_csv(csv_path)
        if int(userid) not in [int(x) for x in df['Roll'].astype(str)]:
            safe_append_csv(csv_path, f"{username},{userid},{current_time}")
    except:
        pass  # Silent fail if name format is wrong


@app.route('/')
def home():
    names, rolls, times, l = extract_attendance()
    return render_template('home.html', names=names, rolls=rolls, times=times, l=l,
                           totalreg=totalreg(), datetoday2=datetoday2)


@app.route('/start', methods=['GET'])
def start():
    names, rolls, times, l = extract_attendance()

    if 'face_recognition_model.pkl' not in os.listdir('static'):
        mess = 'No trained model found. Please add a new user first!'
        return render_template('home.html', names=names, rolls=rolls, times=times, l=l,
                               totalreg=totalreg(), datetoday2=datetoday2, mess=mess)

    # Robust camera opening
    cap = None
    for i in range(10):
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # CAP_DSHOW fixes 99% of Windows issues
        if cap.isOpened():
            break
        cap.release()
        time.sleep(1)

    if not cap or not cap.isOpened():
        mess = "ERROR: Could not open webcam! Close other apps (Teams, Zoom, etc.) and try again."
        return render_template('home.html', names=names, rolls=rolls, times=times, l=l,
                               totalreg=totalreg(), datetoday2=datetoday2, mess=mess)

    print("Camera opened successfully. Starting attendance... Press ESC to stop.")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        faces = extract_faces(frame)
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (86, 32, 251), 2)
            face = cv2.resize(frame[y:y+h, x:x+w], (50, 50))
            identified_person = identify_face(face.reshape(1, -1))
            add_attendance(identified_person)
            cv2.rectangle(frame, (x, y-40), (x+w, y), (50, 50, 255), -1)
            cv2.putText(frame, identified_person.replace('_', ' '), (x, y-10),
                        cv2.FONT_HERSHEY_COMPLEX, 0.8, (255, 255, 255), 2)

        # Overlay on background
        try:
            imgBackground[162:162+480, 55:55+640] = frame
        except:
            pass

        cv2.imshow('Face Recognition Attendance', imgBackground)
        if cv2.waitKey(1) == 27:  # ESC key
            break

    cap.release()
    cv2.destroyAllWindows()
    names, rolls, times, l = extract_attendance()
    return render_template('home.html', names=names, rolls=rolls, times=times, l=l,
                           totalreg=totalreg(), datetoday2=datetoday2, mess="Attendance session ended.")


@app.route('/add', methods=['GET', 'POST'])
def add():
    if request.method == 'POST':
        newusername = request.form['newusername'].strip()
        newuserid = request.form['newuserid'].strip()
        if not newusername or not newuserid:
            return render_template('home.html', mess="Name and ID cannot be empty!")

        userimagefolder = f'static/faces/{newusername}_{newuserid}'
        os.makedirs(userimagefolder, exist_ok=True)

        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        i = j = 0
        while i < nimgs:
            ret, frame = cap.read()
            if not ret:
                continue
            faces = extract_faces(frame)
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 20), 2)
                cv2.putText(frame, f'Capturing: {i}/{nimgs}', (30, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                if j % 10 == 0:
                    cv2.imwrite(f'{userimagefolder}/{newusername}_{i}.jpg', frame[y:y+h, x:x+w])
                    i += 1
                j += 1
            cv2.imshow('Adding New User - Press ESC to cancel', frame)
            if cv2.waitKey(1) == 27:
                break

        cap.release()
        cv2.destroyAllWindows()
        print("Training new model...")
        train_model()

    names, rolls, times, l = extract_attendance()
    return render_template('home.html', names=names, rolls=rolls, times=times, l=l,
                           totalreg=totalreg(), datetoday2=datetoday2, mess=f"User {newusername} added successfully!")


if __name__ == '__main__':
    print("Face Recognition Attendance System Started!")
    print("Go to: http://127.0.0.1:5000")
    app.run(debug=True)