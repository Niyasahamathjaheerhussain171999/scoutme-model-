import torch
from ultralytics import YOLO
import cv2
import pandas as pd
import numpy as np
import os

print("--- Mission 4: Ball Possession Started ---")

# --- 1. Setup ---
# Define file paths that the script will use
csv_path = 'tracking_results.csv'
video_path = 'football_clip.mp4'

# Check if required files exist
if not os.path.exists(csv_path) or not os.path.exists(video_path):
    print(f"Error: Make sure '{csv_path}' and '{video_path}' are in the same folder.")
    exit()

# Set up the device to use the GPU if available
device_to_use = 0 if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device_to_use}")

# Load the YOLOv8 model
yolo_model = YOLO('yolov8n.pt')

# --- 2. Load Player Tracking Data ---
print(f"Loading player tracking data from {csv_path}...")
# Read the CSV file into a pandas DataFrame for easy data access
player_data = pd.read_csv(csv_path)

# --- 3. Process the Video to Find the Ball and Calculate Possession ---
print("Starting video processing to track ball possession...")
cap = cv2.VideoCapture(video_path)
frame_number = 0

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break # End of video

    # Run YOLOv8 detection on the current frame to find all objects
    results = yolo_model.predict(frame, device=device_to_use, verbose=False)
    
    ball_location = None
    # The class ID for 'sports ball' in the COCO dataset is 32
    for box in results[0].boxes:
        if int(box.cls) == 32:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            ball_location = ((x1 + x2) // 2, (y1 + y2) // 2)
            break # Assume only one ball is detected

    # --- 4. Calculate Possession using the pre-recorded player data ---
    if ball_location:
        # Get all players that were tracked in the current frame from our DataFrame
        players_in_frame = player_data[player_data['frame'] == frame_number]
        
        if not players_in_frame.empty:
            # Calculate the distance from the ball to each player in this frame
            distances = np.linalg.norm(
                players_in_frame[['x', 'y']].values - np.array(ball_location), axis=1
            )
            
            # Find the index of the player with the minimum distance
            closest_player_index = distances.argmin()
            
            # Get the track_id of that closest player
            player_in_possession = players_in_frame.iloc[closest_player_index]
            possessing_track_id = int(player_in_possession['track_id'])
            
            print(f"Frame {frame_number}: Ball at {ball_location}. Player with possession is track_id: {possessing_track_id}.")
        
    frame_number += 1

cap.release()
print("\n--- Mission 4 Complete! ---")