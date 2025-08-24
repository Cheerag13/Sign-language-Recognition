import pickle
import cv2
import mediapipe as mp
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load trained model
try:
    model_dict = pickle.load(open('./model.p', 'rb'))
    model = model_dict['model']
    print("Model loaded successfully.")
except Exception as e:
    print("Error loading model.p:", e)
    exit()

# Open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()
else:
    print("Camera started successfully.")

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                       min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Labels A–Z
labels_dict = {i: chr(65 + i) for i in range(26)}  # 0: A, 1: B, ..., 25: Z

# Ground truth and predictions
y_true = []
y_pred = []

# Buffer for consistent predictions
prediction_buffer = []
buffer_size = 5

# Ask user for target letter
expected_char = input("Enter the gesture you are showing (A–Z): ").upper()

# Show metrics on screen
show_metrics = False

while True:
    data_aux = []
    x_ = []
    y_ = []

    ret, frame = cap.read()
    if not ret:
        print("Camera read failed.")
        continue

    H, W, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )

            for lm in hand_landmarks.landmark:
                x_.append(lm.x)
                y_.append(lm.y)

            for lm in hand_landmarks.landmark:
                data_aux.append(lm.x - min(x_))
                data_aux.append(lm.y - min(y_))

        if data_aux:
            try:
                prediction = model.predict([np.asarray(data_aux)])
                predicted_character = labels_dict[int(prediction[0])]

                x1 = int(min(x_) * W) - 10
                y1 = int(min(y_) * H) - 10
                x2 = int(max(x_) * W) + 10
                y2 = int(max(y_) * H) + 10

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
                cv2.putText(frame, f'Pred: {predicted_character}', (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(frame, f'Expect: {expected_char}', (x1, y1 - 45),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2, cv2.LINE_AA)

                print(f"Predicted: {predicted_character} | Expected: {expected_char}")

                prediction_buffer.append(predicted_character)
                if len(prediction_buffer) > buffer_size:
                    prediction_buffer.pop(0)

                if len(prediction_buffer) == buffer_size and all(p == predicted_character for p in prediction_buffer):
                    y_true.append(expected_char)
                    y_pred.append(predicted_character)
                    prediction_buffer.clear()
                    show_metrics = True

            except Exception as e:
                print("Prediction error:", e)

    # Display metrics on frame
    if show_metrics and y_true:
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
        recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)

        metrics_text = [
            f"Accuracy : {accuracy * 100:.2f}%",
            f"Precision: {precision:.2f}",
            f"Recall   : {recall:.2f}",
            f"F1 Score : {f1:.2f}"
        ]

        y_offset = 30
        for line in metrics_text:
            cv2.putText(frame, line, (10, frame.shape[0] - y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            y_offset += 25

    cv2.imshow('Sign Language Recognition', frame)

    key = cv2.waitKey(1)
    if key == ord('q'):
        break
    elif key == ord('n'):
        expected_char = input("Enter new gesture (A–Z): ").upper()
        prediction_buffer.clear()

# Release resources
cap.release()
cv2.destroyAllWindows()

# Print final metrics in terminal
if y_true:
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
    recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)

    print("\nFinal Results:")
    print(f"Accuracy : {accuracy * 100:.2f}%")
    print(f"Precision: {precision:.2f}")
    print(f"Recall   : {recall:.2f}")
    print(f"F1 Score : {f1:.2f}")
else:
    print("\nNo predictions were made.")