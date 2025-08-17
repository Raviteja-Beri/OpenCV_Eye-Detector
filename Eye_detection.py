import cv2

def detect_eyes(image_path, eye_cascade_path):
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Image not found or cannot be loaded")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    face_classifier = cv2.CascadeClassifier(r"C:\Users\HP\Downloads\haarcascade_frontalface_default.xml")
    eye_classifier = cv2.CascadeClassifier(eye_cascade_path)

    faces = face_classifier.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(image, (x, y), (x + w, y + h), (127, 0, 255), 2)
        roi_gray = gray[y:y + h, x:x + w]
        roi_color = image[y:y + h, x:x + w]

        eyes = eye_classifier.detectMultiScale(roi_gray)

        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (255, 255, 0), 2)

    return image
