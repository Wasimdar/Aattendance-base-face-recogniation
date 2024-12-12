import os
import dlib
import csv
import numpy as np
import logging
import cv2
import mediapipe as mp

# Paths
path_images_from_camera = "data/data_faces_from_camera/"

# Dlib Models
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(
    "/home/signity/Face-Recognition-Based-Attendance-System/data/data_dlib-20241015T065214Z-001/data_dlib/shape_predictor_68_face_landmarks.dat"
)


#  Use Dlib resnet50 model to get 128D face descriptor
face_reco_model = dlib.face_recognition_model_v1(
    "/home/signity/Face-Recognition-Based-Attendance-System/data/data_dlib-20241015T065214Z-001/data_dlib/dlib_face_recognition_resnet_model_v1.dat"
)

# MediaPipe FaceMesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh()

# Create directory if it doesn't exist
os.makedirs(path_images_from_camera, exist_ok=True)


def return_128d_features(image):
    """Extract 128D facial features."""
    faces = detector(image, 1)
    if len(faces) != 0:
        shape = predictor(image, faces[0])
        face_descriptor = face_reco_model.compute_face_descriptor(image, shape)
        return face_descriptor
    else:
        logging.warning("No face detected.")
        return None


def extract_3d_landmarks(image):
    """Extract 3D face landmarks."""
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(img_rgb)

    if results.multi_face_landmarks:
        landmarks = []
        for face_landmarks in results.multi_face_landmarks:
            for lm in face_landmarks.landmark:
                landmarks.append([lm.x, lm.y, lm.z])
        return np.array(landmarks)
    else:
        return None


def validate_pose(landmarks, expected_direction):
    """Validate user movement based on 3D landmarks."""
    nose_tip = landmarks[1]  # Nose tip for basic validation
    if expected_direction == "Look straight":
        return abs(nose_tip[0] - 0.5) < 0.1
    elif expected_direction == "Turn right":
        return nose_tip[0] > 0.6
    elif expected_direction == "Turn left":
        return nose_tip[0] < 0.4
    elif expected_direction == "Look up":
        return nose_tip[1] < 0.4
    elif expected_direction == "Look down":
        return nose_tip[1] > 0.6
    return False


def save_features_and_landmarks(name, features_128d, landmarks_3d):
    """Save 128D features and 3D landmarks."""
    save_dir = os.path.join(path_images_from_camera, name)
    os.makedirs(save_dir, exist_ok=True)

    # Save features to CSV
    features_128d_list = list(features_128d)
    features_128d_list.insert(0, name)
    with open("data/features_all.csv", "a", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(features_128d_list)

    # Save landmarks to .npy
    landmarks_path = os.path.join(save_dir, f"{name}_landmarks.npy")
    np.save(landmarks_path, landmarks_3d)
    print(f"Saved features and landmarks for {name} at {save_dir}")


def main():
    logging.basicConfig(level=logging.INFO)

    cap = cv2.VideoCapture(0)
    instructions = ["Look straight", "Turn right", "Turn left", "Look up", "Look down"]
    captured_data = []

    print("Follow the instructions displayed on the screen.")
    instruction_index = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture frame. Exiting.")
            break

        # Flip image for natural mirroring
        frame = cv2.flip(frame, 1)
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Get landmarks
        landmarks_3d = extract_3d_landmarks(frame)
        if landmarks_3d is not None:
            is_valid = validate_pose(landmarks_3d, instructions[instruction_index])

            # Update frame color based on validation
            frame_color = (0, 255, 0) if is_valid else (0, 0, 255)
            cv2.putText(
                frame,
                f"Instruction: {instructions[instruction_index]}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                frame_color,
                2,
                cv2.LINE_AA,
            )
            if is_valid:
                captured_data.append((frame.copy(), landmarks_3d))
                instruction_index += 1
                if instruction_index >= len(instructions):
                    break
        else:
            cv2.putText(
                frame,
                "Face not detected. Adjust your position.",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        cv2.imshow("3D Face Capture", frame)

        key = cv2.waitKey(1)
        if key == ord("q"):
            print("Exiting...")
            break

    cap.release()
    cv2.destroyAllWindows()

    # Save data after capturing all instructions
    if captured_data:
        name = input("Enter the person's name: ")
        for i, (frame, landmarks) in enumerate(captured_data):
            # Save image
            save_dir = os.path.join(path_images_from_camera, name)
            os.makedirs(save_dir, exist_ok=True)
            img_path = os.path.join(save_dir, f"{name}{i}.jpg")
            cv2.imwrite(img_path, frame)

            # Save landmarks and features
            features_128d = return_128d_features(frame)
            if features_128d is not None:
                save_features_and_landmarks(f"{name}{i}", features_128d, landmarks)
            else:
                logging.warning(f"No features extracted for {instructions[i]}")

        print(f"Data saved for {name}.")


if __name__ == "__main__":
    main()
