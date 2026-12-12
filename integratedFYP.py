import sys
import cv2
import mediapipe as mp
import numpy as np
import time
import sqlite3
import hashlib
import plotly.express as px
import pandas as pd
import streamlit as st
import os
import json
import altair as alt
import datetime

# ========================================================================
# PART 1: CORE MATH & UTILITIES
# ========================================================================
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils
def save_zoomed_evidence(frame, joint_coord, filename, padding=150):
    h, w, _ = frame.shape
    # Convert normalized MediaPipe coordinates to pixel values
    cx, cy = int(joint_coord[0] * w), int(joint_coord[1] * h)
    
    # Define bounding box with padding
    x1 = max(0, cx - padding)
    y1 = max(0, cy - padding)
    x2 = min(w, cx + padding)
    y2 = min(h, cy + padding)
    
    cropped = frame[y1:y2, x1:x2]
    if cropped.size > 0:
        cv2.imwrite(filename, cropped)

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    return int(360.0 - angle if angle > 180.0 else angle)

def calculate_star_rating(deductions_dict, minor_keys, major_keys):
    stars = 5.0
    for key in minor_keys:
        if deductions_dict.get(key, False): stars -= 0.5
    for key in major_keys:
        if deductions_dict.get(key, False): stars -= 1.5
    return max(0.5, round(stars * 2) / 2)

def generate_star_html(rating):
    full_stars = int(rating)
    half_star = 1 if (rating - full_stars) == 0.5 else 0
    empty_stars = 5 - full_stars - half_star
    
    full_html = '<span style="color: #FFD700; font-size: 45px;">★</span>' * full_stars
    half_html = '<span style="background: linear-gradient(90deg, #FFD700 50%, #444 50%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 45px; display: inline-block;">★</span>' * half_star
    empty_html = '<span style="color: #444; font-size: 45px;">★</span>' * empty_stars
    return f'<div style="margin-bottom: 10px;">{full_html}{half_html}{empty_html}</div>'

def setup_video_writer(cap):
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_fps = int(cap.get(cv2.CAP_PROP_FPS))
    if out_fps == 0: out_fps = 30 
    output_path = "processed_output.webm"
    fourcc = cv2.VideoWriter_fourcc(*'vp09') 
    out = cv2.VideoWriter(output_path, fourcc, out_fps, (width, height))
    return out, output_path

# ========================================================================
# PART 2A: FRONT KICK (AP-CHAGI) ENGINE - BULLETPROOF STATE MACHINE
# ========================================================================
def analyze_front_kick(video_path):
    kick_state = "0_READY"
    deductions = {k: False for k in ["pointed_toes", "dropped_guard", "unstable_posture", "no_chamber", "no_recoil", "bent_kicking_knee", "bent_supporting_knee", "low_chamber", "poor_body_alignment", "raised_heel_supporting_leg"]}
    
    min_ankle_y = 1.0 
    snapshot_knee_angle = 0
    snapshot_supporting_knee = 180
    snapshot_body_alignment = 180
    peak_chamber_height = 1.0
    
    active_leg = None
    
    cap = cv2.VideoCapture(video_path)
    out, output_path = setup_video_writer(cap)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            landmarks = results.pose_landmarks.landmark
            try:
                # 1. Extract EVERYTHING for BOTH sides
                r_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
                r_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]
                r_knee = [landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y]
                r_ankle = [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]
                r_heel = [landmarks[mp_pose.PoseLandmark.RIGHT_HEEL.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_HEEL.value].y]
                r_toe = [landmarks[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX.value].y]

                l_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
                l_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x, landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
                l_knee = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x, landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y]
                l_ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x, landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]
                l_heel = [landmarks[mp_pose.PoseLandmark.LEFT_HEEL.value].x, landmarks[mp_pose.PoseLandmark.LEFT_HEEL.value].y]
                l_toe = [landmarks[mp_pose.PoseLandmark.LEFT_FOOT_INDEX.value].x, landmarks[mp_pose.PoseLandmark.LEFT_FOOT_INDEX.value].y]

                
                r_knee_angle = calculate_angle(r_hip, r_knee, r_ankle)
                l_knee_angle = calculate_angle(l_hip, l_knee, l_ankle)
                r_body_align = calculate_angle(r_shoulder, r_hip, r_ankle)
                l_body_align = calculate_angle(l_shoulder, l_hip, l_ankle)
                r_ankle_angle = calculate_angle(r_knee, r_ankle, r_toe)
                l_ankle_angle = calculate_angle(l_knee, l_ankle, l_toe)

                # --- PHASE 0: WAIT FOR A KICK & DETECT LEG ---
                if kick_state == "0_READY":
                    
                    if r_knee_angle <= 130:
                        active_leg = "RIGHT"
                        kick_state = "1_CHAMBERING"
                    elif l_knee_angle <= 130:
                        active_leg = "LEFT"
                        kick_state = "1_CHAMBERING"

                    # 2. EMERGENCY WAKE-UP (Catches straight-leg swing kicks without a chamber)
                    elif r_ankle[1] < l_knee[1]:  
                        active_leg = "RIGHT"
                        kick_state = "2_EXTENDING" 
                        if not deductions["no_chamber"]:
                            deductions["no_chamber"] = True
                            cv2.imwrite("no_chamber_evidence.jpg", frame)
                    elif l_ankle[1] < r_knee[1]:  
                        active_leg = "LEFT"
                        kick_state = "2_EXTENDING"
                        if not deductions["no_chamber"]:
                            deductions["no_chamber"] = True
                            cv2.imwrite("no_chamber_evidence.jpg", frame)

                # --- ONLY RUN PHASES 1-3 ONCE A LEG IS DETECTED ---
                if active_leg:
                    if active_leg == "RIGHT":
                        kicking_ankle_y, supporting_knee_y = r_ankle[1], l_knee[1]
                        kicking_knee_y, hip_y = r_knee[1], r_hip[1]
                        knee_angle, supporting_knee_angle = r_knee_angle, l_knee_angle
                        body_alignment = r_body_align
                        shoulder_y = r_shoulder[1]
                        supporting_heel_y, supporting_toe_y = l_heel[1], l_toe[1]
                        target_supporting_ankle = l_ankle
                        ankle_angle = r_ankle_angle
                        target_kicking_toe = r_toe
                    else: # LEFT
                        kicking_ankle_y, supporting_knee_y = l_ankle[1], r_knee[1]
                        kicking_knee_y, hip_y = l_knee[1], l_hip[1]
                        knee_angle, supporting_knee_angle = l_knee_angle, r_knee_angle
                        body_alignment = l_body_align
                        shoulder_y = l_shoulder[1]
                        supporting_heel_y, supporting_toe_y = r_heel[1], r_toe[1]
                        target_supporting_ankle = r_ankle
                        ankle_angle = l_ankle_angle
                        target_kicking_toe = l_toe

                    # --- ACTIVE KINETIC PHASES (1 to 3): GLOBAL CHECKS ---
                    if kick_state in ["1_CHAMBERING", "2_EXTENDING", "3_RECOILING"]:
                        
                        # 1. STRICT CHEST-LEVEL GUARD CHECK
                        r_wrist_y = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y
                        l_wrist_y = landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y
                        chest_y = (shoulder_y + hip_y) / 2.0
                        guard_threshold_y = chest_y + 0.05 
                        
                        if r_wrist_y > guard_threshold_y or l_wrist_y > guard_threshold_y:
                            if not deductions["dropped_guard"]: 
                                deductions["dropped_guard"] = True
                                cv2.imwrite("dropped_guard_evidence.jpg", frame)
                                
                        # 2. SUPPORTING HEEL RAISE CHECK (Tiptoeing)
                        if supporting_heel_y < (supporting_toe_y - 0.04):
                            if not deductions["raised_heel_supporting_leg"]:
                                deductions["raised_heel_supporting_leg"] = True
                                save_zoomed_evidence(frame, target_supporting_ankle, "raised_heel_evidence.jpg", padding=150)

                        # 3. POINTED TOES CHECK (Continuous from Chamber to Recoil)
                        # If the knee-ankle-toe angle flattens out > 135 degrees, the foot is relaxed/pointed
                        if ankle_angle > 135:
                            if not deductions["pointed_toes"]:
                                deductions["pointed_toes"] = True
                                save_zoomed_evidence(frame, target_kicking_toe, "pointed_toes_evidence.jpg", padding=100)

                    if kick_state == "1_CHAMBERING":
                        if kicking_knee_y < peak_chamber_height: 
                            peak_chamber_height = kicking_knee_y
                        
                        # Trigger extension if foot goes high OR if knee opens up > 135
                        if kicking_ankle_y < supporting_knee_y or knee_angle > 135: 
                            kick_state = "2_EXTENDING"
                            min_ankle_y = kicking_ankle_y 
                            
                            snapshot_knee_angle = knee_angle
                            snapshot_supporting_knee = supporting_knee_angle
                            snapshot_body_alignment = body_alignment
                            
                            # Added a 0.05 tolerance buffer to prevent false low chamber flags
                            if peak_chamber_height > (hip_y + 0.05): 
                                if not deductions["low_chamber"]:
                                    deductions["low_chamber"] = True
                                    cv2.imwrite("low_chamber_evidence.jpg", frame)

                    elif kick_state == "2_EXTENDING":
                        # Keep hunting for the best angle while the foot is in the air
                        if knee_angle > snapshot_knee_angle:
                            snapshot_knee_angle = knee_angle
                            snapshot_supporting_knee = supporting_knee_angle
                            snapshot_body_alignment = body_alignment
                            
                        if kicking_ankle_y < min_ankle_y:
                            min_ankle_y = kicking_ankle_y
                            
                        # Trigger Recoil if foot drops significantly (0.08 Y) from its peak
                        if kicking_ankle_y > (min_ankle_y + 0.08):
                            kick_state = "3_RECOILING"
                            
                            # Determine which joints to zoom in on based on the active leg
                            if active_leg == "RIGHT":
                                target_kicking_knee = r_knee
                                target_supporting_knee = l_knee
                                target_hip = r_hip
                            else:
                                target_kicking_knee = l_knee
                                target_supporting_knee = r_knee
                                target_hip = l_hip
                            
                            if snapshot_knee_angle < 150: 
                                deductions["bent_kicking_knee"] = True
                                # Zooms in tight on the kicking knee
                                save_zoomed_evidence(frame, target_kicking_knee, "bent_kicking_knee_evidence.jpg", padding=150)
                                
                            if snapshot_supporting_knee < 155: 
                                deductions["bent_supporting_knee"] = True
                                # Zooms in tight on the supporting knee on the floor
                                save_zoomed_evidence(frame, target_supporting_knee, "bent_supporting_knee_evidence.jpg", padding=150)
                                
                            if snapshot_body_alignment < 140: 
                                deductions["poor_body_alignment"] = True
                                # Uses a wider padding (250) to show the whole torso and hip leaning back
                                save_zoomed_evidence(frame, target_hip, "poor_body_alignment_evidence.jpg", padding=250)
                    
                    elif kick_state == "3_RECOILING":
                        # If the foot drops down past the supporting knee level...
                        if kicking_ankle_y > supporting_knee_y:
                            # ...and the kicking knee is still relatively straight (didn't fold back)
                            if knee_angle > 140: 
                                if not deductions["no_recoil"]:
                                    deductions["no_recoil"] = True
                                    if active_leg == "RIGHT":
                                        save_zoomed_evidence(frame, r_knee, "no_recoil_evidence.jpg", padding=150)
                                    else:
                                        save_zoomed_evidence(frame, l_knee, "no_recoil_evidence.jpg", padding=150)
                            
                            # Stop grading once the foot passes the knee on the way down
                            kick_state = "4_FINISHED"
            except: pass
            
        cv2.putText(frame, f"Phase: {kick_state} | Leg: {active_leg}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        out.write(frame)
        
    cap.release()
    out.release()
    
    # Fallback audit in case the video was trimmed early before the foot dropped
    if kick_state == "2_EXTENDING":
        if snapshot_knee_angle < 150: 
            deductions["bent_kicking_knee"] = True
            cv2.imwrite("bent_kicking_knee_evidence.jpg", frame)
        if snapshot_supporting_knee < 155: 
            deductions["bent_supporting_knee"] = True
            cv2.imwrite("bent_supporting_knee_evidence.jpg", frame)
        if snapshot_body_alignment < 140: 
            deductions["poor_body_alignment"] = True
            cv2.imwrite("poor_body_alignment_evidence.jpg", frame)

    minor = ["no_recoil", "pointed_toes", "dropped_guard", "unstable_posture", "low_chamber", "poor_body_alignment", "raised_heel_supporting_leg","bent_supporting_knee","bent_kicking_knee"]
    major = ["no_chamber"]
    stars = calculate_star_rating(deductions, minor, major)
    return stars, deductions, f"Peak Ext: {snapshot_knee_angle}°", output_path
# ========================================================================
# PART 2B: SIDE KICK (YEOP-CHAGI) ENGINE - BULLETPROOF STATE MACHINE
# ========================================================================
def analyze_side_kick(video_path):
    kick_state = "0_READY"
    deductions = {k: False for k in ["pointed_toes", "dropped_guard", "unstable_posture", "no_chamber", "no_recoil", "bent_kicking_knee", "bent_supporting_knee", "low_chamber", "poor_body_alignment", "raised_heel_supporting_leg"]}
    
    max_extension_dist = 0.0  # Tracks the maximum horizontal X distance 
    snapshot_knee_angle = 0
    snapshot_supporting_knee = 180
    snapshot_body_alignment = 180
    peak_chamber_height = 1.0
    
    active_leg = None 
    
    cap = cv2.VideoCapture(video_path)
    out, output_path = setup_video_writer(cap)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            landmarks = results.pose_landmarks.landmark
            try:
                # 1. Extract EVERYTHING for BOTH sides
                r_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
                r_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]
                r_knee = [landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y]
                r_ankle = [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]
                r_heel = [landmarks[mp_pose.PoseLandmark.RIGHT_HEEL.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_HEEL.value].y]
                r_toe = [landmarks[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX.value].y]
                
                l_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
                l_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x, landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
                l_knee = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x, landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y]
                l_ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x, landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]
                l_heel = [landmarks[mp_pose.PoseLandmark.LEFT_HEEL.value].x, landmarks[mp_pose.PoseLandmark.LEFT_HEEL.value].y]
                l_toe = [landmarks[mp_pose.PoseLandmark.LEFT_FOOT_INDEX.value].x, landmarks[mp_pose.PoseLandmark.LEFT_FOOT_INDEX.value].y]

                r_knee_angle = calculate_angle(r_hip, r_knee, r_ankle)
                l_knee_angle = calculate_angle(l_hip, l_knee, l_ankle)
                r_body_align = calculate_angle(r_shoulder, r_hip, r_ankle)
                l_body_align = calculate_angle(l_shoulder, l_hip, l_ankle)
                r_ankle_angle = calculate_angle(r_knee, r_ankle, r_toe)
                l_ankle_angle = calculate_angle(l_knee, l_ankle, l_toe)

                # --- PHASE 0: WAIT FOR A KICK & DETECT LEG ---
                if kick_state == "0_READY":
                    
                    if r_knee_angle <= 130 and r_ankle[1] < (l_ankle[1] - 0.05):
                        active_leg = "RIGHT"
                        kick_state = "1_CHAMBERING"
                    elif l_knee_angle <= 130 and l_ankle[1] < (r_ankle[1] - 0.05):
                        active_leg = "LEFT"
                        kick_state = "1_CHAMBERING"
                
                # 2. EMERGENCY WAKE-UP (Catches straight-leg swing kicks without a chamber)
                    elif r_ankle[1] < l_knee[1]:  
                        active_leg = "RIGHT"
                        kick_state = "2_EXTENDING" 
                        if not deductions["no_chamber"]:
                            deductions["no_chamber"] = True
                            cv2.imwrite("no_chamber_evidence.jpg", frame)
                    elif l_ankle[1] < r_knee[1]:  
                        active_leg = "LEFT"
                        kick_state = "2_EXTENDING"
                        if not deductions["no_chamber"]:
                            deductions["no_chamber"] = True
                            cv2.imwrite("no_chamber_evidence.jpg", frame)

                # --- ONLY RUN PHASES 1-3 ONCE A LEG IS DETECTED ---
                if active_leg:
                    if active_leg == "RIGHT":
                        kicking_ankle_y, supporting_knee_y = r_ankle[1], l_knee[1]
                        kicking_knee_y, hip_y = r_knee[1], r_hip[1]
                        knee_angle, supporting_knee_angle = r_knee_angle, l_knee_angle
                        body_alignment = r_body_align
                        shoulder_y = r_shoulder[1]
                        supporting_heel_y, supporting_toe_y = l_heel[1], l_toe[1]
                        target_supporting_ankle = l_ankle
                        ankle_angle = r_ankle_angle
                        target_kicking_toe = r_toe
                    else: # LEFT
                        kicking_ankle_y, supporting_knee_y = l_ankle[1], r_knee[1]
                        kicking_knee_y, hip_y = l_knee[1], l_hip[1]
                        knee_angle, supporting_knee_angle = l_knee_angle, r_knee_angle
                        body_alignment = l_body_align
                        shoulder_y = l_shoulder[1]
                        supporting_heel_y, supporting_toe_y = r_heel[1], r_toe[1]
                        target_supporting_ankle = r_ankle
                        ankle_angle = l_ankle_angle
                        target_kicking_toe = l_toe
                    # --- ACTIVE KINETIC PHASES (1 to 3): GLOBAL CHECKS ---
                    if kick_state in ["1_CHAMBERING", "2_EXTENDING", "3_RECOILING"]:
                        # 1. SIDE KICK GUARD CHECK (Fists must stay chambered at or near hip/belt level)
                        r_wrist_y = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y
                        l_wrist_y = landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y
                        
                        # Set tolerance lower down the body (e.g., 20% below hips, near mid-thigh/groin area)
                        # This allows your hands to stay tucked at your belt/hips without false triggering,
                        # but flags you if your hands drop limp toward your legs.
                        drop_threshold_y = hip_y + 0.10 
                        
                        if r_wrist_y > drop_threshold_y or l_wrist_y > drop_threshold_y:
                            if not deductions["dropped_guard"]: 
                                deductions["dropped_guard"] = True
                                
                                # Use your zoomed evidence function for consistency with your other faults
                                if active_leg == "RIGHT":
                                    save_zoomed_evidence(frame, landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value], "dropped_guard_evidence.jpg", padding=150)
                                else:
                                    save_zoomed_evidence(frame, landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value], "dropped_guard_evidence.jpg", padding=150)
                        
                                
                        # 2. SUPPORTING HEEL RAISE CHECK (Tiptoeing)
                        if supporting_heel_y < (supporting_toe_y - 0.04):
                            if not deductions["raised_heel_supporting_leg"]:
                                deductions["raised_heel_supporting_leg"] = True
                                save_zoomed_evidence(frame, target_supporting_ankle, "raised_heel_evidence.jpg", padding=150)

                        # 3. POINTED TOES CHECK (Continuous from Chamber to Recoil)
                        # Relaxed threshold to 160 degrees to prevent motion blur false positives
                        if ankle_angle > 160:
                            if not deductions["pointed_toes"]:
                                deductions["pointed_toes"] = True
                                save_zoomed_evidence(frame, target_kicking_toe, "pointed_toes_evidence.jpg", padding=100)
            

                    if kick_state == "1_CHAMBERING":
                        if kicking_knee_y < peak_chamber_height: 
                            peak_chamber_height = kicking_knee_y
                        
                        # Trigger extension if foot goes high OR if knee opens up > 135
                        if kicking_ankle_y < supporting_knee_y or knee_angle > 135: 
                            kick_state = "2_EXTENDING"
                            min_ankle_y = kicking_ankle_y 
                            
                            snapshot_knee_angle = knee_angle
                            snapshot_supporting_knee = supporting_knee_angle
                            snapshot_body_alignment = body_alignment
                            
                            # Added a 0.05 tolerance buffer to prevent false low chamber flags
                            if peak_chamber_height > (hip_y + 0.05): 
                                if not deductions["low_chamber"]:
                                    deductions["low_chamber"] = True
                                    cv2.imwrite("low_chamber_evidence.jpg", frame)

                    elif kick_state == "2_EXTENDING":
                        # 1. Calculate horizontal extension (distance between hip X and ankle X)
                        if active_leg == "RIGHT":
                            current_extension = abs(r_ankle[0] - r_hip[0])
                        else:
                            current_extension = abs(l_ankle[0] - l_hip[0])
                            
                        # 2. Hunt for the maximum horizontal reach
                        if current_extension > max_extension_dist:
                            max_extension_dist = current_extension
                            snapshot_knee_angle = knee_angle
                            snapshot_supporting_knee = supporting_knee_angle
                            snapshot_body_alignment = body_alignment
                            
                        # Trigger Recoil if foot drops significantly (0.08 Y) from its peak
                        if current_extension < (max_extension_dist - 0.05):
                            kick_state = "3_RECOILING"
                            
                            # Determine which joints to zoom in on based on the active leg
                            if active_leg == "RIGHT":
                                target_kicking_knee = r_knee
                                target_supporting_knee = l_knee
                                target_hip = r_hip
                            else:
                                target_kicking_knee = l_knee
                                target_supporting_knee = r_knee
                                target_hip = l_hip
                            
                            if snapshot_knee_angle < 150: 
                                deductions["bent_kicking_knee"] = True
                                # Zooms in tight on the kicking knee
                                save_zoomed_evidence(frame, target_kicking_knee, "bent_kicking_knee_evidence.jpg", padding=150)
                                
                            if snapshot_supporting_knee < 155: 
                                deductions["bent_supporting_knee"] = True
                                # Zooms in tight on the supporting knee on the floor
                                save_zoomed_evidence(frame, target_supporting_knee, "bent_supporting_knee_evidence.jpg", padding=150)
                                
                            if snapshot_body_alignment < 140: 
                                deductions["poor_body_alignment"] = True
                                # Uses a wider padding (250) to show the whole torso and hip leaning back
                                save_zoomed_evidence(frame, target_hip, "poor_body_alignment_evidence.jpg", padding=250)
                    
                    # NEW: PHASE 3 RECOIL
                    elif kick_state == "3_RECOILING":
                        # If the foot drops down past the supporting knee level...
                        if kicking_ankle_y > supporting_knee_y:
                            # ...and the kicking knee is still relatively straight (didn't fold back)
                            if knee_angle > 140: 
                                if not deductions["no_recoil"]:
                                    deductions["no_recoil"] = True
                                    if active_leg == "RIGHT":
                                        save_zoomed_evidence(frame, r_knee, "no_recoil_evidence.jpg", padding=150)
                                    else:
                                        save_zoomed_evidence(frame, l_knee, "no_recoil_evidence.jpg", padding=150)
                            
                        # 2. DO NOT finish the kick until the foot is almost back on the floor!
                        # (We check against the supporting toe to ensure the leg has actually dropped)
                        if kicking_ankle_y > (supporting_toe_y - 0.15):
                            kick_state = "4_FINISHED"
            except: pass
            
        cv2.putText(frame, f"Phase: {kick_state} | Leg: {active_leg}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        out.write(frame)
        
    cap.release()
    out.release()
    
    # Fallback audit in case the video was trimmed early before the foot dropped
    if kick_state == "2_EXTENDING":
        if snapshot_knee_angle < 150: 
            deductions["bent_kicking_knee"] = True
            cv2.imwrite("bent_kicking_knee_evidence.jpg", frame)
        if snapshot_supporting_knee < 155: 
            deductions["bent_supporting_knee"] = True
            cv2.imwrite("bent_supporting_knee_evidence.jpg", frame)
        if snapshot_body_alignment < 140: 
            deductions["poor_body_alignment"] = True
            cv2.imwrite("poor_body_alignment_evidence.jpg", frame)

    minor = ["no_recoil", "pointed_toes", "dropped_guard", "unstable_posture", "low_chamber", "poor_body_alignment", "raised_heel_supporting_leg", "bent_supporting_knee","bent_kicking_knee"]
    major = ["no_chamber"]
    stars = calculate_star_rating(deductions, minor, major)
    return stars, deductions, f"Peak Ext: {snapshot_knee_angle}°", output_path

# ========================================================================
# PART 2C: TURNING KICK (DOLLYO-CHAGI) ENGINE - BULLETPROOF STATE MACHINE
# ========================================================================
def analyze_turning_kick(video_path):
    kick_state = "0_READY"
    # Deductions mapped to WTF Poomsae Dollyo-chagi guidelines
    deductions = {k: False for k in ["dropped_guard", "low_chamber", "bent_kicking_knee", "bent_supporting_knee"]}
    
    min_ankle_y = 1.0 
    snapshot_knee_angle = 0
    snapshot_supporting_knee = 180
    peak_chamber_height = 1.0
    
    active_leg = None 
    
    cap = cv2.VideoCapture(video_path)
    out, output_path = setup_video_writer(cap)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            landmarks = results.pose_landmarks.landmark
            try:
                # 1. Extract EVERYTHING for BOTH sides
                r_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
                r_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]
                r_knee = [landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y]
                r_ankle = [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]
                r_heel = [landmarks[mp_pose.PoseLandmark.RIGHT_HEEL.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_HEEL.value].y]
                r_toe = [landmarks[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX.value].y]
                
                l_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
                l_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x, landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
                l_knee = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x, landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y]
                l_ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x, landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]
                l_heel = [landmarks[mp_pose.PoseLandmark.LEFT_HEEL.value].x, landmarks[mp_pose.PoseLandmark.LEFT_HEEL.value].y]
                l_toe = [landmarks[mp_pose.PoseLandmark.LEFT_FOOT_INDEX.value].x, landmarks[mp_pose.PoseLandmark.LEFT_FOOT_INDEX.value].y]

                r_knee_angle = calculate_angle(r_hip, r_knee, r_ankle)
                l_knee_angle = calculate_angle(l_hip, l_knee, l_ankle)
                r_body_align = calculate_angle(r_shoulder, r_hip, r_ankle)
                l_body_align = calculate_angle(l_shoulder, l_hip, l_ankle)

                # --- PHASE 0: WAIT FOR A KICK & DETECT LEG ---
                if kick_state == "0_READY":
                    
                    if r_knee_angle <= 130:
                        active_leg = "RIGHT"
                        kick_state = "1_CHAMBERING"
                    elif l_knee_angle <= 130:
                        active_leg = "LEFT"
                        kick_state = "1_CHAMBERING"

                    # EMERGENCY WAKE-UP for straight-leg roundhouse swings
                    elif r_ankle[1] < l_knee[1]:  
                        active_leg = "RIGHT"
                        kick_state = "2_EXTENDING" 
                        if not deductions["no_chamber"]:
                            deductions["no_chamber"] = True
                            cv2.imwrite("no_chamber_evidence.jpg", frame)
                    elif l_ankle[1] < r_knee[1]:  
                        active_leg = "LEFT"
                        kick_state = "2_EXTENDING"
                        if not deductions["no_chamber"]:
                            deductions["no_chamber"] = True
                            cv2.imwrite("no_chamber_evidence.jpg", frame)

                # --- ONLY RUN PHASES 1-3 ONCE A LEG IS DETECTED ---
                if active_leg:
                    if active_leg == "RIGHT":
                        kicking_ankle_y, supporting_knee_y = r_ankle[1], l_knee[1]
                        kicking_knee_y, hip_y = r_knee[1], r_hip[1]
                        knee_angle, supporting_knee_angle = r_knee_angle, l_knee_angle
                        body_alignment = r_body_align
                        shoulder_y = r_shoulder[1]
                        supporting_heel_y, supporting_toe_y = l_heel[1], l_toe[1]
                        target_supporting_ankle = l_ankle
                    else: # LEFT
                        kicking_ankle_y, supporting_knee_y = l_ankle[1], r_knee[1]
                        kicking_knee_y, hip_y = l_knee[1], l_hip[1]
                        knee_angle, supporting_knee_angle = l_knee_angle, r_knee_angle
                        body_alignment = l_body_align
                        shoulder_y = l_shoulder[1]
                        supporting_heel_y, supporting_toe_y = r_heel[1], r_toe[1]
                        target_supporting_ankle = r_ankle

                    # --- ACTIVE KINETIC PHASES (1 to 3): GLOBAL CHECKS ---
                    if kick_state in ["1_CHAMBERING", "2_EXTENDING", "3_RECOILING"]:
                        
                        # 1. Poomsae Guard Check (Chest level, slightly more strict than Side Kick)
                        r_wrist_y = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y
                        l_wrist_y = landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y
                        chest_y = (shoulder_y + hip_y) / 2.0
                        guard_threshold_y = chest_y + 0.10 
                        
                        if r_wrist_y > guard_threshold_y or l_wrist_y > guard_threshold_y:
                            if not deductions["dropped_guard"]: 
                                deductions["dropped_guard"] = True
                                cv2.imwrite("dropped_guard_evidence.jpg", frame)
                                
                        # 2. SUPPORTING HEEL RAISE CHECK (Tiptoeing destroys Poomsae balance)
                        if supporting_heel_y < (supporting_toe_y - 0.04):
                            if not deductions["raised_heel_supporting_leg"]:
                                deductions["raised_heel_supporting_leg"] = True
                                save_zoomed_evidence(frame, target_supporting_ankle, "raised_heel_evidence.jpg", padding=150)

                    if kick_state == "1_CHAMBERING":
                        # Track how high the knee is folded upward
                        if kicking_knee_y < peak_chamber_height: 
                            peak_chamber_height = kicking_knee_y
                        
                        # Trigger extension if the foot goes high or the knee actively opens
                        if kicking_ankle_y < supporting_knee_y or knee_angle > 135: 
                            kick_state = "2_EXTENDING"
                            min_ankle_y = kicking_ankle_y 
                            snapshot_knee_angle = knee_angle
                            snapshot_supporting_knee = supporting_knee_angle
                            snapshot_body_alignment = body_alignment
                            
                            # Rule check: Hip must lift upward at an angle
                            if peak_chamber_height > (hip_y + 0.05): 
                                deductions["low_chamber"] = True
                                cv2.imwrite("low_chamber_evidence.jpg", frame)
                                
                    elif kick_state == "2_EXTENDING":
                        # Hunt for the absolute straightest knee during the kick's hangtime
                        if knee_angle > snapshot_knee_angle:
                            snapshot_knee_angle = knee_angle
                            snapshot_supporting_knee = supporting_knee_angle
                            snapshot_body_alignment = body_alignment
                            
                        # Continually track the highest altitude of the instep
                        if kicking_ankle_y < min_ankle_y:
                            min_ankle_y = kicking_ankle_y
                            
                        # Trigger Recoil if foot drops from peak altitude OR the knee rapidly snaps back
                        if kicking_ankle_y > (min_ankle_y + 0.08) or knee_angle < (snapshot_knee_angle - 20):
                            kick_state = "3_RECOILING"
                            if active_leg == "RIGHT":
                                target_kicking_knee, target_supporting_knee, target_hip = r_knee, l_knee, r_hip
                            else:
                                target_kicking_knee, target_supporting_knee, target_hip = l_knee, r_knee, l_hip
        
                            # Turning kicks require a fast snap; 150° is optimal
                            if snapshot_knee_angle < 150: 
                                deductions["bent_kicking_knee"] = True
                                save_zoomed_evidence(frame, target_kicking_knee, "bent_kicking_knee_evidence.jpg", padding=150)
                                
                            # The standing knee must be kept straight but pivoted
                            if snapshot_supporting_knee < 155: 
                                deductions["bent_supporting_knee"] = True
                                save_zoomed_evidence(frame, target_supporting_knee, "bent_supporting_knee_evidence.jpg", padding=150)
                                
                            if snapshot_body_alignment < 140: 
                                deductions["poor_body_alignment"] = True
                                save_zoomed_evidence(frame, target_hip, "poor_body_alignment_evidence.jpg", padding=250)
                    # NEW: PHASE 3 RECOIL
                    elif kick_state == "3_RECOILING":
                        # If the foot drops down past the supporting knee level...
                        if kicking_ankle_y > supporting_knee_y:
                            # ...and the kicking knee is still completely straight (failed to fold back horizontally)
                            if knee_angle > 140: 
                                if not deductions["no_recoil"]:
                                    deductions["no_recoil"] = True
                                    if active_leg == "RIGHT":
                                        save_zoomed_evidence(frame, r_knee, "no_recoil_evidence.jpg", padding=150)
                                    else:
                                        save_zoomed_evidence(frame, l_knee, "no_recoil_evidence.jpg", padding=150)
                            
                            kick_state = "4_FINISHED"
            except: pass
            
        cv2.putText(frame, f"Phase: {kick_state} | Leg: {active_leg}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 255, 100), 2)
        out.write(frame)
        
    cap.release()
    out.release()
    
    # Fallback audit in case the video was trimmed early before the foot dropped
    if kick_state == "2_EXTENDING":
        if snapshot_knee_angle < 150:
            deductions["bent_kicking_knee"] = True
        if snapshot_supporting_knee < 155:
            deductions["bent_supporting_knee"] = True
        if snapshot_body_alignment < 140:
            deductions["poor_body_alignment"] = True

    minor = ["no_recoil", "dropped_guard", "unstable_posture", "low_chamber", "poor_body_alignment", "raised_heel_supporting_leg", "bent_supporting_knee", "bent_kicking_knee"]
    major = ["no_chamber"]
    stars = calculate_star_rating(deductions, minor, major)
    return stars, deductions, f"Peak Ext: {snapshot_knee_angle}°", output_path

def analyze_double_punch(video_path):
    punch_state = "0_READY"
    deductions = {"incomplete_combo": False, "punch_too_low": False, "punch_too_high": False}
    punch_count = 0
    cap = cv2.VideoCapture(video_path)
    out, output_path = setup_video_writer(cap)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            landmarks = results.pose_landmarks.landmark
            try:
                r_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
                r_elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]
                r_wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]
                l_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
                l_elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x, landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
                l_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x, landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
                r_arm_angle = calculate_angle(r_shoulder, r_elbow, r_wrist)
                l_arm_angle = calculate_angle(l_shoulder, l_elbow, l_wrist)
                max_ext = max(r_arm_angle, l_arm_angle)
                active_wrist_y = r_wrist[1] if r_arm_angle > l_arm_angle else l_wrist[1]
                active_shoulder_y = r_shoulder[1] if r_arm_angle > l_arm_angle else l_shoulder[1]
                if punch_state == "0_READY" and max_ext > 100: punch_state = "1_STRIKING_1"
                elif punch_state == "1_STRIKING_1":
                    if max_ext >= 165:
                        punch_count = 1
                        if active_wrist_y < (active_shoulder_y - 0.05): deductions["punch_too_high"] = True
                        if active_wrist_y > (active_shoulder_y + 0.2): deductions["punch_too_low"] = True
                        punch_state = "2_RETRACTING"
                elif punch_state == "2_RETRACTING" and max_ext < 120: punch_state = "3_STRIKING_2"
                elif punch_state == "3_STRIKING_2":
                    if max_ext >= 165:
                        punch_count = 2
                        if active_wrist_y < (active_shoulder_y - 0.05): deductions["punch_too_high"] = True
                        if active_wrist_y > (active_shoulder_y + 0.2): deductions["punch_too_low"] = True
                        punch_state = "4_COMPLETE"
            except: pass
        cv2.putText(frame, f"Phase: {punch_state} | Hits: {punch_count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)
        out.write(frame)
    cap.release()
    out.release()
    if punch_count < 2: deductions["incomplete_combo"] = True
    stars = calculate_star_rating(deductions, ["punch_too_low", "punch_too_high"], ["incomplete_combo"])
    return stars, deductions, f"Punches Landed: {punch_count}/2", output_path

# ========================================================================
# PART 2E: SIDE MIDDLE PUNCH ENGINE - HORIZONTAL ALIGNMENT + SNAPSHOTS
# ========================================================================
def analyze_side_middle_punch(video_path):
    punch_state = "0_READY"
    deductions = {
        "punch_not_horizontal": False,
        "bent_wrist": False,
        "pulling_arm_not_at_waist": False
    }
    peak_extension = 0
    best_impact_frame_data = None

    cap = cv2.VideoCapture(video_path)
    out, output_path = setup_video_writer(cap)
    active_side = None  # 'L' or 'R'

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            landmarks = results.pose_landmarks.landmark
            h, w, _ = frame.shape

            l_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
            r_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
            l_elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x, landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
            r_elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]
            l_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x, landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
            r_wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]
            l_index = [landmarks[mp_pose.PoseLandmark.LEFT_INDEX.value].x, landmarks[mp_pose.PoseLandmark.LEFT_INDEX.value].y]
            r_index = [landmarks[mp_pose.PoseLandmark.RIGHT_INDEX.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_INDEX.value].y]
            l_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x, landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
            r_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]

            l_arm_angle = calculate_angle(l_shoulder, l_elbow, l_wrist)
            r_arm_angle = calculate_angle(r_shoulder, r_elbow, r_wrist)

            # 1. State Machine & Active Side Lock (Supports Left or Right Side Punch)
            if punch_state == "0_READY":
                if r_arm_angle < 115 and r_wrist[1] <= (r_hip[1] + 0.15):
                    active_side = 'R'
                    punch_state = "1_CHAMBER"
                elif l_arm_angle < 115 and l_wrist[1] <= (l_hip[1] + 0.15):
                    active_side = 'L'
                    punch_state = "1_CHAMBER"

            elif punch_state == "1_CHAMBER":
                punch_angle = r_arm_angle if active_side == 'R' else l_arm_angle
                if punch_angle > 125:
                    punch_state = "2_EXTENDING"

            elif punch_state == "2_EXTENDING":
                punch_angle = r_arm_angle if active_side == 'R' else l_arm_angle
                if punch_angle > peak_extension:
                    peak_extension = punch_angle
                if punch_angle >= 145:
                    punch_state = "3_IMPACT"

            # 2. Assign Striking vs. Pulling Limbs Based on Locked Side
            if active_side == 'L':
                shoulder, elbow, wrist, index_pt, hip = l_shoulder, l_elbow, l_wrist, l_index, l_hip
                opp_shoulder, opp_elbow, opp_wrist, opp_hip = r_shoulder, r_elbow, r_wrist, r_hip
                arm_angle = l_arm_angle
            else:
                shoulder, elbow, wrist, index_pt, hip = r_shoulder, r_elbow, r_wrist, r_index, r_hip
                opp_shoulder, opp_elbow, opp_wrist, opp_hip = l_shoulder, l_elbow, l_wrist, l_hip
                arm_angle = r_arm_angle

            wrist_angle = calculate_angle(elbow, wrist, index_pt)

            # 3. Store Peak Impact Frame for Post-Loop Fault Evaluation
            if punch_state == "3_IMPACT" and arm_angle >= peak_extension:
                peak_extension = arm_angle
                best_impact_frame_data = (
                    frame.copy(), shoulder, elbow, wrist, index_pt, hip,
                    opp_shoulder, opp_elbow, opp_wrist, opp_hip
                )

            # 4. Visible On-Screen Angle Telemetry
            elbow_px = (int(elbow[0] * w), int(elbow[1] * h))
            wrist_px = (int(wrist[0] * w), int(wrist[1] * h))
            opp_wrist_px = (int(opp_wrist[0] * w), int(opp_wrist[1] * h))

            cv2.putText(
                frame,
                f"Elbow: {int(arm_angle)} deg",
                (elbow_px[0] + 15, elbow_px[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
                cv2.LINE_AA
            )

            cv2.putText(
                frame,
                f"Wrist: {int(wrist_angle)} deg",
                (wrist_px[0] + 15, wrist_px[1] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0) if wrist_angle >= 140 else (0, 0, 255),
                2,
                cv2.LINE_AA
            )

            cv2.putText(
                frame,
                "Hikite Locked" if abs(opp_wrist[1] - opp_hip[1]) <= 0.10 else "Hikite Off",
                (opp_wrist_px[0] - 120, opp_wrist_px[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 0),
                2,
                cv2.LINE_AA
            )

        if frame is not None and frame.size > 0:
            cv2.putText(frame, f"Phase: {punch_state}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.putText(frame, f"Max Ext: {int(peak_extension)} deg", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            out.write(frame)

    cap.release()
    out.release()

    # --- EVALUATE FAULTS ONLY AT PEAK EXTENSION FRAME ---
    if best_impact_frame_data is not None:
        impact_frame, shoulder, elbow, wrist, index_pt, hip, opp_shoulder, opp_elbow, opp_wrist, opp_hip = best_impact_frame_data

        wrist_angle = calculate_angle(elbow, wrist, index_pt)
        torso_length = max(hip[1] - shoulder[1], 0.10)

        # 1. Bent Wrist Check (Angle < 140 deg)
        if wrist_angle < 140:
            deductions["bent_wrist"] = True
            if impact_frame is not None and impact_frame.size > 0:
                save_zoomed_evidence(impact_frame, wrist, "bent_wrist_evidence.jpg", padding=150)

        # 2. Horizontal Shoulder-Height Alignment Check
        if abs(wrist[1] - shoulder[1]) > 0.08:
            deductions["punch_not_horizontal"] = True
            if impact_frame is not None and impact_frame.size > 0:
                save_zoomed_evidence(impact_frame, wrist, "punch_not_horizontal_evidence.jpg", padding=150)

        # 3. Reaction Arm / Hikite Check (Vertical Y-Proximity to Hip Line)
        vert_dist_to_hip = abs(opp_wrist[1] - opp_hip[1])
        if vert_dist_to_hip > (torso_length * 0.30):
            deductions["pulling_arm_not_at_waist"] = True
            if impact_frame is not None and impact_frame.size > 0:
                save_zoomed_evidence(impact_frame, opp_hip, "pulling_arm_not_at_waist_evidence.jpg", padding=150)

    minor = ["punch_not_horizontal", "bent_wrist", "pulling_arm_not_at_waist"]
    stars = calculate_star_rating(deductions, minor, [])
    return stars, deductions, f"Punch Extension: {int(peak_extension)}°", output_path

# ========================================================================
# PART 2C: HIGH PUNCH ENGINE - NOSE LEVEL TARGET + TELEMETRY OVERLAYS
# ========================================================================
def analyze_high_punch(video_path):
    punch_state = "0_READY"
    deductions = {
        "punch_too_low": False,
        "punch_too_high": False,
        "bent_wrist": False,
        "pulling_arm_not_at_waist": False
    }
    peak_extension = 0
    best_impact_frame_data = None

    cap = cv2.VideoCapture(video_path)
    out, output_path = setup_video_writer(cap)
    active_side = None  # 'L' or 'R'

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            landmarks = results.pose_landmarks.landmark
            h, w, _ = frame.shape

            nose = [landmarks[mp_pose.PoseLandmark.NOSE.value].x, landmarks[mp_pose.PoseLandmark.NOSE.value].y]
            l_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
            r_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
            l_elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x, landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
            r_elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]
            l_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x, landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
            r_wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]
            l_index = [landmarks[mp_pose.PoseLandmark.LEFT_INDEX.value].x, landmarks[mp_pose.PoseLandmark.LEFT_INDEX.value].y]
            r_index = [landmarks[mp_pose.PoseLandmark.RIGHT_INDEX.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_INDEX.value].y]
            l_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x, landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
            r_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]

            l_arm_angle = calculate_angle(l_shoulder, l_elbow, l_wrist)
            r_arm_angle = calculate_angle(r_shoulder, r_elbow, r_wrist)

            # 1. State Machine & Active Side Lock (Supports Left or Right Punch)
            if punch_state == "0_READY":
                if r_arm_angle < 115 and r_wrist[1] <= (r_hip[1] + 0.15):
                    active_side = 'R'
                    punch_state = "1_CHAMBER"
                elif l_arm_angle < 115 and l_wrist[1] <= (l_hip[1] + 0.15):
                    active_side = 'L'
                    punch_state = "1_CHAMBER"

            elif punch_state == "1_CHAMBER":
                punch_angle = r_arm_angle if active_side == 'R' else l_arm_angle
                if punch_angle > 125:
                    punch_state = "2_EXTENDING"

            elif punch_state == "2_EXTENDING":
                punch_angle = r_arm_angle if active_side == 'R' else l_arm_angle
                if punch_angle > peak_extension:
                    peak_extension = punch_angle
                if punch_angle >= 145:
                    punch_state = "3_IMPACT"

            # 2. Assign Striking vs. Pulling Limbs Based on Locked Side
            if active_side == 'L':
                shoulder, elbow, wrist, index_pt, hip = l_shoulder, l_elbow, l_wrist, l_index, l_hip
                opp_shoulder, opp_elbow, opp_wrist, opp_hip = r_shoulder, r_elbow, r_wrist, r_hip
                arm_angle = l_arm_angle
            else:
                shoulder, elbow, wrist, index_pt, hip = r_shoulder, r_elbow, r_wrist, r_index, r_hip
                opp_shoulder, opp_elbow, opp_wrist, opp_hip = l_shoulder, l_elbow, l_wrist, l_hip
                arm_angle = r_arm_angle

            wrist_angle = calculate_angle(elbow, wrist, index_pt)

            # 3. Store Peak Impact Frame for Post-Loop Fault Evaluation
            if punch_state == "3_IMPACT" and arm_angle >= peak_extension:
                peak_extension = arm_angle
                best_impact_frame_data = (
                    frame.copy(), shoulder, elbow, wrist, index_pt, hip,
                    opp_shoulder, opp_elbow, opp_wrist, opp_hip, nose
                )

            # 4. Visible On-Screen Angle Telemetry
            elbow_px = (int(elbow[0] * w), int(elbow[1] * h))
            wrist_px = (int(wrist[0] * w), int(wrist[1] * h))
            opp_wrist_px = (int(opp_wrist[0] * w), int(opp_wrist[1] * h))

            cv2.putText(
                frame,
                f"Elbow: {int(arm_angle)} deg",
                (elbow_px[0] + 15, elbow_px[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
                cv2.LINE_AA
            )

            cv2.putText(
                frame,
                f"Wrist: {int(wrist_angle)} deg",
                (wrist_px[0] + 15, wrist_px[1] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0) if wrist_angle >= 140 else (0, 0, 255),
                2,
                cv2.LINE_AA
            )

            cv2.putText(
                frame,
                "Hikite Locked" if abs(opp_wrist[1] - opp_hip[1]) <= 0.10 else "Hikite Off",
                (opp_wrist_px[0] - 120, opp_wrist_px[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 0),
                2,
                cv2.LINE_AA
            )

        if frame is not None and frame.size > 0:
            cv2.putText(frame, f"Phase: {punch_state}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.putText(frame, f"Max Ext: {int(peak_extension)} deg", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            out.write(frame)

    cap.release()
    out.release()

    # --- EVALUATE FAULTS ONLY AT PEAK EXTENSION FRAME ---
    if best_impact_frame_data is not None:
        impact_frame, shoulder, elbow, wrist, index_pt, hip, opp_shoulder, opp_elbow, opp_wrist, opp_hip, nose = best_impact_frame_data

        wrist_angle = calculate_angle(elbow, wrist, index_pt)
        torso_length = max(hip[1] - shoulder[1], 0.10)
        head_offset = max(abs(shoulder[1] - nose[1]), 0.05)

        # 1. Bent Wrist Check (Angle < 140 deg)
        if wrist_angle < 140:
            deductions["bent_wrist"] = True
            if impact_frame is not None and impact_frame.size > 0:
                save_zoomed_evidence(impact_frame, wrist, "bent_wrist_evidence.jpg", padding=150)

        # 2. High Punch Target Height Checks (Centered on Nose / Philtrum Level)
        # Note: MediaPipe Y increases downward (smaller Y = higher on screen)
        if wrist[1] < (nose[1] - (head_offset * 0.55)):
            deductions["punch_too_high"] = True
            if impact_frame is not None and impact_frame.size > 0:
                save_zoomed_evidence(impact_frame, wrist, "punch_too_high_evidence.jpg", padding=150)
        elif wrist[1] > (nose[1] + (head_offset * 0.65)):
            deductions["punch_too_low"] = True
            if impact_frame is not None and impact_frame.size > 0:
                save_zoomed_evidence(impact_frame, wrist, "punch_too_low_evidence.jpg", padding=150)

        # 3. Reaction Arm / Hikite Check (Vertical Y-Proximity to Hip Line)
        vert_dist_to_hip = abs(opp_wrist[1] - opp_hip[1])
        if vert_dist_to_hip > (torso_length * 0.30):
            deductions["pulling_arm_not_at_waist"] = True
            if impact_frame is not None and impact_frame.size > 0:
                save_zoomed_evidence(impact_frame, opp_hip, "pulling_arm_not_at_waist_evidence.jpg", padding=150)

    minor = ["punch_too_low", "punch_too_high", "bent_wrist", "pulling_arm_not_at_waist"]
    stars = calculate_star_rating(deductions, minor, [])
    return stars, deductions, f"Punch Extension: {int(peak_extension)}°", output_path
# ========================================================================
# PART 2D: SINGLE PUNCH ENGINE - WITH VISIBLE TELEMETRY OVERLAYS
# ========================================================================
def analyze_single_punch(video_path):
    punch_state = "0_READY"
    deductions = {
        "punch_too_low": False, 
        "punch_too_high": False, 
        "punch_not_around_solar_plexus": False, 
        "bent_wrist": False, 
        "pulling_arm_not_at_waist": False
    }
    peak_extension = 0
    best_impact_frame_data = None
    
    cap = cv2.VideoCapture(video_path)
    out, output_path = setup_video_writer(cap)
    active_side = None # 'L' or 'R'
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: 
            break
            
        results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            landmarks = results.pose_landmarks.landmark
            
            # Extract landmarks (x, y in normalized pixel coordinates)
            h, w, _ = frame.shape
            
            l_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
            r_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
            l_elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x, landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
            r_elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]
            l_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x, landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
            r_wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]
            l_index = [landmarks[mp_pose.PoseLandmark.LEFT_INDEX.value].x, landmarks[mp_pose.PoseLandmark.LEFT_INDEX.value].y]
            r_index = [landmarks[mp_pose.PoseLandmark.RIGHT_INDEX.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_INDEX.value].y]
            l_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x, landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
            r_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]

            l_arm_angle = calculate_angle(l_shoulder, l_elbow, l_wrist)
            r_arm_angle = calculate_angle(r_shoulder, r_elbow, r_wrist)

            # 1. State Machine & Active Side Lock
            if punch_state == "0_READY":
                if r_arm_angle < 115 and r_wrist[1] <= (r_hip[1] + 0.15):
                    active_side = 'R'
                    punch_state = "1_CHAMBER"
                elif l_arm_angle < 115 and l_wrist[1] <= (l_hip[1] + 0.15):
                    active_side = 'L'
                    punch_state = "1_CHAMBER"

            elif punch_state == "1_CHAMBER":
                punch_angle = r_arm_angle if active_side == 'R' else l_arm_angle
                if punch_angle > 125:
                    punch_state = "2_EXTENDING"

            elif punch_state == "2_EXTENDING":
                punch_angle = r_arm_angle if active_side == 'R' else l_arm_angle
                if punch_angle > peak_extension:
                    peak_extension = punch_angle
                
                if punch_angle >= 145:
                    punch_state = "3_IMPACT"
            # Assign striking vs pulling limbs based on locked side
            if active_side == 'R':
                shoulder, elbow, wrist, index_pt, hip = r_shoulder, r_elbow, r_wrist, r_index, r_hip
                opp_shoulder, opp_elbow, opp_wrist, opp_hip = l_shoulder, l_elbow, l_wrist, l_hip
                arm_angle = r_arm_angle
            elif active_side == 'L':
                shoulder, elbow, wrist, index_pt, hip = l_shoulder, l_elbow, l_wrist, l_index, l_hip
                opp_shoulder, opp_elbow, opp_wrist, opp_hip = r_shoulder, r_elbow, r_wrist, r_hip
                arm_angle = l_arm_angle
            else:
                shoulder, elbow, wrist, index_pt, hip = r_shoulder, r_elbow, r_wrist, r_index, r_hip
                opp_shoulder, opp_elbow, opp_wrist, opp_hip = l_shoulder, l_elbow, l_wrist, l_hip
                arm_angle = r_arm_angle

            wrist_angle = calculate_angle(elbow, wrist, index_pt)

            # Store peak impact frame for post-loop fault evaluation
            if punch_state == "3_IMPACT" and arm_angle >= peak_extension:
                peak_extension = arm_angle
                best_impact_frame_data = (
                    frame.copy(), shoulder, elbow, wrist, index_pt, hip, 
                    opp_shoulder, opp_elbow, opp_wrist, opp_hip
                )

            # ==========================================================
            # VISIBLE ON-SCREEN ANGLE TELEMETRY (LIKE STANCE ANALYSIS)
            # ==========================================================
            # Convert normalized keypoint locations to pixel space
            elbow_px = (int(elbow[0] * w), int(elbow[1] * h))
            wrist_px = (int(wrist[0] * w), int(wrist[1] * h))
            opp_wrist_px = (int(opp_wrist[0] * w), int(opp_wrist[1] * h))

            # Render Punching Arm Extension Angle near the elbow joint
            cv2.putText(
                frame, 
                f"Elbow: {int(arm_angle)} deg", 
                (elbow_px[0] + 15, elbow_px[1]), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.65, 
                (0, 255, 255),  # Yellow text
                2, 
                cv2.LINE_AA
            )

            # Render Wrist Alignment Angle near the striking wrist
            cv2.putText(
                frame, 
                f"Wrist: {int(wrist_angle)} deg", 
                (wrist_px[0] + 15, wrist_px[1] - 15), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.65, 
                (0, 255, 0) if wrist_angle >= 140 else (0, 0, 255), # Green if straight, Red if bent
                2, 
                cv2.LINE_AA
            )

            # Render Reaction Arm / Hikite indicator near pulling wrist
            cv2.putText(
                frame, 
                "Hikite Locked" if abs(opp_wrist[1] - opp_hip[1]) <= 0.10 else "Hikite Off", 
                (opp_wrist_px[0] - 120, opp_wrist_px[1]), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.55, 
                (255, 255, 0), 
                2, 
                cv2.LINE_AA
            )

        if frame is not None and frame.size > 0:
            # HUD Header Telemetry
            cv2.putText(frame, f"Phase: {punch_state}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.putText(frame, f"Max Ext: {int(peak_extension)} deg", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            out.write(frame)

    cap.release()
    out.release()

    # --- EVALUATE FAULTS ONLY AT PEAK EXTENSION FRAME ---
    if best_impact_frame_data is not None:
        impact_frame, shoulder, elbow, wrist, index_pt, hip, opp_shoulder, opp_elbow, opp_wrist, opp_hip = best_impact_frame_data
        
        wrist_angle = calculate_angle(elbow, wrist, index_pt)
        torso_length = hip[1] - shoulder[1]
        solar_plexus_y = shoulder[1] + (torso_length * 0.35)
        torso_center_x = (shoulder[0] + opp_shoulder[0]) / 2.0

        # 1. Bent Wrist Check (Angle < 140°)
        if wrist_angle < 140:
            deductions["bent_wrist"] = True
            if impact_frame is not None and impact_frame.size > 0:
                save_zoomed_evidence(impact_frame, wrist, "bent_wrist_evidence.jpg", padding=150)

        # 2. Mutually Exclusive Target Height Checks (With broader Y-tolerance)
        if wrist[1] < (shoulder[1] - 0.05):
            deductions["punch_too_high"] = True
            if impact_frame is not None and impact_frame.size > 0:
                save_zoomed_evidence(impact_frame, wrist, "punch_too_high_evidence.jpg", padding=150)
        elif wrist[1] > (hip[1] - (torso_length * 0.10)):
            deductions["punch_too_low"] = True
            if impact_frame is not None and impact_frame.size > 0:
                save_zoomed_evidence(impact_frame, wrist, "punch_too_low_evidence.jpg", padding=150)
        elif abs(wrist[1] - solar_plexus_y) > (torso_length * 0.28) or abs(wrist[0] - torso_center_x) > 0.10:
            deductions["punch_not_around_solar_plexus"] = True
            if impact_frame is not None and impact_frame.size > 0:
                save_zoomed_evidence(impact_frame, wrist, "punch_not_around_solar_plexus_evidence.jpg", padding=150)

        # 3. Reaction Arm / Hikite Check (Vertical Y-Proximity to Hip Line)
        vert_dist_to_hip = abs(opp_wrist[1] - opp_hip[1])
        if vert_dist_to_hip > (torso_length * 0.30):
            deductions["pulling_arm_not_at_waist"] = True
            if impact_frame is not None and impact_frame.size > 0:
                save_zoomed_evidence(impact_frame, opp_hip, "pulling_arm_not_at_waist_evidence.jpg", padding=150)

    minor = ["punch_too_low", "punch_too_high", "punch_not_around_solar_plexus", "bent_wrist", "pulling_arm_not_at_waist"]
    stars = calculate_star_rating(deductions, minor, [])
    return stars, deductions, f"Punch Extension: {int(peak_extension)}°", output_path


# ========================================================================
# PART 2D: STANCE (SEOGI) ENGINE - SPLIT LEG BEND AUDIT
# ========================================================================
def analyze_stance(video_path, stance_type):
    # Split leg bend into two distinct deductions
    deductions = {
        "bend_front_leg": False,
        "bend_back_leg": False,
        "leaning_posture": False,
        "incorrect_stance_length": False,
        "bending_is_lacking": False,
        "bending_too_low": False,
        "uneven_leg_bend": False,
        "feet_facing_outward": False
    }
    
    cap = cv2.VideoCapture(video_path)
    out, output_path = setup_video_writer(cap)
    
    max_stance_width = 0
    best_r_knee, best_l_knee = 180, 180
    best_posture_angle = 180
    best_frame = None

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            landmarks = results.pose_landmarks.landmark
            try:
                r_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
                l_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
                r_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]
                l_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x, landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
                r_knee = [landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y]
                l_knee = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x, landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y]
                r_ankle = [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]
                l_ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x, landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]
                
                r_knee_angle = calculate_angle(r_hip, r_knee, r_ankle)
                l_knee_angle = calculate_angle(l_hip, l_knee, l_ankle)

                # ==========================================
                # DRAW LIVE KNEE ANGLES ON THE VIDEO FRAME
                # ==========================================
                h, w, _ = frame.shape
                r_knee_px = (int(r_knee[0] * w), int(r_knee[1] * h))
                l_knee_px = (int(l_knee[0] * w), int(l_knee[1] * h))
                
                cv2.putText(frame, f"R: {int(r_knee_angle)}deg", (r_knee_px[0] + 15, r_knee_px[1]), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, f"L: {int(l_knee_angle)}deg", (l_knee_px[0] + 15, l_knee_px[1]), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
                # ==========================================
                
                mid_shoulder = [(r_shoulder[0] + l_shoulder[0])/2, (r_shoulder[1] + l_shoulder[1])/2]
                mid_hip = [(r_hip[0] + l_hip[0])/2, (r_hip[1] + l_hip[1])/2]
                vertical_ref = [mid_hip[0], mid_hip[1] + 0.5] 
                posture_angle = calculate_angle(mid_shoulder, mid_hip, vertical_ref)
                
                hip_width = abs(r_hip[0] - l_hip[0]) + 0.01 
                stance_width = abs(r_ankle[0] - l_ankle[0]) / hip_width
                
                # Smart Frame Selector: Find frame closest to ideal 90° front knee bend
                front_knee_angle = min(r_knee_angle, l_knee_angle)
                knee_bend_score = abs(front_knee_angle - 90)
                
                if 'best_knee_score' not in locals():
                    best_knee_score = 999

                if stance_width >= 1.8 and knee_bend_score < best_knee_score:
                    best_knee_score = knee_bend_score
                    max_stance_width = stance_width
                    best_r_knee = r_knee_angle
                    best_l_knee = l_knee_angle
                    best_posture_angle = posture_angle
                    best_frame = frame.copy()
                    
            except: pass
            
        cv2.putText(frame, f"Evaluating: {stance_type}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 200, 0), 2)
        out.write(frame)
        
    cap.release()
    out.release()
    
    # --- WTF RULES AUDIT ON THE BEST SNAPSHOT ---
    if best_posture_angle < 165: 
        deductions["leaning_posture"] = True
        if best_frame is not None:
            save_zoomed_evidence(best_frame, mid_hip, "leaning_posture_evidence.jpg", padding=150)
    
    if stance_type == "Walking Stance (Ap-Seogi)":
        # Automatically identify front vs back leg
        if best_r_knee < best_l_knee:
            front_knee, back_knee = best_r_knee, best_l_knee
            front_joint, back_joint = r_knee, l_knee
            front_ankle, back_ankle = r_ankle, l_ankle
        else:
            front_knee, back_knee = best_l_knee, best_r_knee
            front_joint, back_joint = l_knee, r_knee
            front_ankle, back_ankle = l_ankle, r_ankle

        # 1. Front leg bend check (Should be relatively straight, > 150°)
        if front_knee < 150:
            deductions["bend_front_leg"] = True
            if best_frame is not None: 
                save_zoomed_evidence(best_frame, front_joint, "bend_front_leg_evidence.jpg", padding=150)
                
        # 2. Back leg bend check (Should also be natural/straight, > 150°)
        if back_knee < 150:
            deductions["bend_back_leg"] = True
            if best_frame is not None: 
                save_zoomed_evidence(best_frame, back_joint, "bend_back_leg_evidence.jpg", padding=150)
                
        # 3. Stance Length Check (Should be around 1 step / short distance)
        lower_leg_length = np.linalg.norm(np.array(front_joint) - np.array(front_ankle)) + 0.001
        stance_length = np.linalg.norm(np.array(front_ankle) - np.array(back_ankle))
        length_ratio = stance_length / lower_leg_length
        
        if not(1.5 < length_ratio < 1.8): # If it's too wide/too short for Ap-Seogi
            deductions["incorrect_stance_length"] = True
            if best_frame is not None:
                save_zoomed_evidence(best_frame, front_ankle, "incorrect_stance_length_evidence.jpg", padding=150)
            
    elif stance_type == "Forward Stance (Apkubi)":
        # Automatically identify front (bent) vs back (straight) leg based on angles
        if best_r_knee < best_l_knee:
            front_knee, back_knee = best_r_knee, best_l_knee
            front_joint, back_joint = r_knee, l_knee
            front_ankle, back_ankle = r_ankle, l_ankle
        else:
            front_knee, back_knee = best_l_knee, best_r_knee
            front_joint, back_joint = l_knee, r_knee
            front_ankle, back_ankle = l_ankle, r_ankle
            
        # 1. Front leg bend check (Target: 85° - 125°)
        if not (85 <= front_knee <= 125):
            deductions["bend_front_leg"] = True
            if best_frame is not None:
                save_zoomed_evidence(best_frame, front_joint, "bend_front_leg_evidence.jpg", padding=150)
                
        # 2. Back leg straight check (Target: > 165°)
        if back_knee <= 165:
            deductions["bend_back_leg"] = True
            if best_frame is not None:
                save_zoomed_evidence(best_frame, back_joint, "bend_back_leg_evidence.jpg", padding=150)
                
        # 3. Stance Length Check (4 to 4.5 foot lengths relative to lower leg size)[cite: 4]
        # We calculate lower leg size (knee to ankle) as the anatomical unit
        lower_leg_length = np.linalg.norm(np.array(front_joint) - np.array(front_ankle)) + 0.001
        stance_length = np.linalg.norm(np.array(front_ankle) - np.array(back_ankle))
        length_ratio = stance_length / lower_leg_length
        
        # Ratio threshold mapped to 4-4.5 foot lengths (~2.2 to 3.2 lower leg units depending on camera perspective)
        if length_ratio < 2.8 or length_ratio > 3.8:
            deductions["incorrect_stance_length"] = True
            if best_frame is not None:
                save_zoomed_evidence(best_frame, front_ankle, "incorrect_stance_length_evidence.jpg", padding=150)
                
        if max_stance_width < 2.0: 
            deductions["stance_too_narrow_or_wide"] = True

    elif stance_type == "Tiger Stance (Beom-Seogi)":
        if best_r_knee < best_l_knee:
            front_knee, back_knee = best_r_knee, best_l_knee
            front_joint, back_joint = r_knee, l_knee
            front_ankle, back_ankle = r_ankle, l_ankle
        else:
            front_knee, back_knee = best_l_knee, best_r_knee
            front_joint, back_joint = l_knee, r_knee
            front_ankle, back_ankle = l_ankle, r_ankle
            
        # 1. Front leg (hanging leg) must be bent (~110° - 140°)
        if not (100 <= front_knee <= 145):
            deductions["bend_front_leg"] = True
            if best_frame is not None: save_zoomed_evidence(best_frame, front_joint, "bend_front_leg_evidence.jpg", padding=150)
                
        # 2. Back leg (supporting 90% weight) must be deeply bent (~110° - 140°)
        if not (100 <= back_knee <= 145):
            deductions["bend_back_leg"] = True
            if best_frame is not None: save_zoomed_evidence(best_frame, back_joint, "bend_back_leg_evidence.jpg", padding=150)
                
        # 3. Stance Length Check (Front foot heel must be right at back toes, minimal horizontal gap)
        lower_leg_length = np.linalg.norm(np.array(front_joint) - np.array(front_ankle)) + 0.001
        length_ratio = np.linalg.norm(np.array(front_ankle) - np.array(back_ankle)) / lower_leg_length
        
        # Tiger stance distance ratio should be very tight (between 0.3 and 1.2 max)
        if length_ratio > 1.3:
            deductions["incorrect_stance_length"] = True # Flagged as "too far" per Kukkiwon manual
            if best_frame is not None: save_zoomed_evidence(best_frame, front_ankle, "incorrect_stance_length_evidence.jpg", padding=150)

    elif stance_type == "Back Stance (Dwitkubi)":
        if best_r_knee < best_l_knee:
            front_knee, back_knee = best_r_knee, best_l_knee
            front_joint, back_joint = r_knee, l_knee
            front_ankle, back_ankle = r_ankle, l_ankle
            front_hip, back_hip = r_hip, l_hip
        else:
            front_knee, back_knee = best_l_knee, best_r_knee
            front_joint, back_joint = l_knee, r_knee
            front_ankle, back_ankle = l_ankle, r_ankle
            front_hip, back_hip = l_hip, r_hip
            
        # 1. Front leg bend check (Light/stabilizer leg: 110° to 170°)
        if not (110 <= front_knee <= 135):
            deductions["bend_front_leg"] = True
            if best_frame is not None: save_zoomed_evidence(best_frame, front_joint, "bend_front_leg_evidence.jpg", padding=150)
                
        # 2. Back leg bend check (Heavy load / sitting back leg: 90° to 135°)
        if not (165 <= back_knee <= 180):
            deductions["bend_back_leg"] = True
            if best_frame is not None: save_zoomed_evidence(best_frame, back_joint, "bend_back_leg_evidence.jpg", padding=150)
                
                
        # 4. Stance Length Check (3 foot-lengths distance)
        lower_leg_length = np.linalg.norm(np.array(front_joint) - np.array(front_ankle)) + 0.001
        length_ratio = np.linalg.norm(np.array(front_ankle) - np.array(back_ankle)) / lower_leg_length
        
        if not (2.2 <= length_ratio <= 3.2):
            deductions["incorrect_stance_length"] = True
            if best_frame is not None: save_zoomed_evidence(best_frame, front_ankle, "incorrect_stance_length_evidence.jpg", padding=150)
            
    elif stance_type == "Riding Stance (Juchum-Seogi)":
        # 1. Height / Knee Bend Check
        if r_knee_angle > 150 or l_knee_angle > 150:
            deductions["bending_is_lacking"] = True
            if best_frame is not None: 
                save_zoomed_evidence(best_frame, r_knee, "bending_is_lacking_evidence.jpg", padding=150)
            
        elif r_knee_angle < 115 or l_knee_angle < 115:
            deductions["bending_too_low"] = True
            if best_frame is not None: 
                save_zoomed_evidence(best_frame, r_knee, "bending_too_low_evidence.jpg", padding=150)

        # 2. Knee Angle Symmetry Check (Difference > 5 degrees)
        if abs(r_knee_angle - l_knee_angle) > 5.0:
            deductions["uneven_leg_bend"] = True
            if best_frame is not None:
                save_zoomed_evidence(best_frame, r_knee, "uneven_leg_bend_evidence.jpg", padding=150)

        # 3. Stance Width Check (Matched filename to deduction key)
        if not (1.5 <= max_stance_width <= 2.6):
            deductions["incorrect_stance_length"] = True
            if best_frame is not None: 
                save_zoomed_evidence(best_frame, r_ankle, "incorrect_stance_length_evidence.jpg", padding=150)

        # 4. Strict Foot Flare / Toe Direction Check
        try:
            r_ankle_pt = [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]
            r_toe_pt = [landmarks[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX.value].y]
            l_ankle_pt = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x, landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]
            l_toe_pt = [landmarks[mp_pose.PoseLandmark.LEFT_FOOT_INDEX.value].x, landmarks[mp_pose.PoseLandmark.LEFT_FOOT_INDEX.value].y]
            
            r_toe_angle = np.degrees(np.arctan2(r_toe_pt[1] - r_ankle_pt[1], r_toe_pt[0] - r_ankle_pt[0]))
            l_toe_angle = np.degrees(np.arctan2(l_toe_pt[1] - l_ankle_pt[1], l_toe_pt[0] - l_ankle_pt[0]))
            
            strict_flare_threshold = 18.0 
            
            if abs(r_toe_angle) < (90 - strict_flare_threshold) or abs(l_toe_angle) < (90 - strict_flare_threshold):
                deductions["feet_facing_outward"] = True
                if best_frame is not None:
                    save_zoomed_evidence(best_frame, r_toe_pt, "feet_facing_outward_evidence.jpg", padding=150)
        except Exception as e:
            # Optional: print(f"Foot flare check error: {e}")
            pass

    
    minor = ["feet_facing_outward","bending_is_lacking","bending_too_low","uneven_leg_bend","bend_front_leg", "bend_back_leg", "leaning_posture", "incorrect_stance_length"]
    stars = calculate_star_rating(deductions, minor, [])                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             
    
    return stars, deductions, f"Posture Angle: {best_posture_angle}°", output_path

def save_zoomed_evidence(frame, landmark_xy, filename, padding=150):
    """Crops a zoomed-in square around a specific joint and saves it."""
    h, w, _ = frame.shape
    # Convert MediaPipe's normalized coordinates (0.0 to 1.0) into actual pixels
    cx, cy = int(landmark_xy[0] * w), int(landmark_xy[1] * h)
    
    # Calculate the bounding box, using max/min to ensure we don't crop outside the image
    y1 = max(0, cy - padding)
    y2 = min(h, cy + padding)
    x1 = max(0, cx - padding)
    x2 = min(w, cx + padding)
    
    # Slice the numpy image array to create the zoom effect
    zoomed_img = frame[y1:y2, x1:x2]
    cv2.imwrite(filename, zoomed_img)

def get_video_duration(video_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return frame_count / fps if fps > 0 else 0.0

def trim_video(input_path, output_path, start_sec, end_sec):
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    start_frame = int(start_sec * fps)
    end_frame = int(end_sec * fps)
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    current_frame = start_frame
    
    while cap.isOpened() and current_frame <= end_frame:
        ret, frame = cap.read()
        if not ret: break
        out.write(frame)
        current_frame += 1
        
    cap.release()
    out.release()

# ========================================================================
# PART 3: THE DASHBOARD & DATABASE (FRONTEND)
# ========================================================================
DB_NAME = "scoring_system.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    # 1. Create the base table (with belt_level included for fresh installs)
    c.execute("CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, password TEXT NOT NULL, role TEXT NOT NULL, full_name TEXT NOT NULL, belt_level TEXT DEFAULT 'N/A')")
    
    # 2. Auto-migration: If you have an old database file, this safely adds the missing column
    try:
        c.execute("ALTER TABLE users ADD COLUMN belt_level TEXT DEFAULT 'N/A'")
    except sqlite3.OperationalError:
        pass # Column already exists, safe to ignore
        
    c.execute("""CREATE TABLE IF NOT EXISTS technical_scores (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_username TEXT, technique TEXT, final_score REAL, faults TEXT,
    video_path TEXT, coach_notes TEXT,
    date_recorded TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
    # Auto-migration for existing databases that don't have the new columns
    for col in ("video_path TEXT", "coach_notes TEXT"):
        try:
            c.execute(f"ALTER TABLE technical_scores ADD COLUMN {col}")
        except sqlite3.OperationalError:
            pass  # column already exists
    
    c.execute("SELECT * FROM users WHERE username = 'coach1'")
    if not c.fetchone():
        # Added a default belt for the coach account to prevent tuple mismatches
        c.execute("INSERT INTO users (username, password, role, full_name, belt_level) VALUES (?, ?, ?, ?, ?)", 
                  ("coach1", hashlib.sha256("coach123".encode()).hexdigest(), "Coach", "Head Coach", "Black Belt"))
    conn.commit()
    conn.close()

init_db()

if "authenticated" not in st.session_state:
    st.session_state.update({"authenticated": False, "username": None, "role": None, "full_name": None, "belt_level": None})

def login_view():
    st.title("Taekwondo Poomsae AI Engine")
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Sign In"):
            conn = sqlite3.connect(DB_NAME)
            # FIX: We are now fetching the belt_level from the database
            user = conn.execute("SELECT username, role, full_name, belt_level FROM users WHERE username = ? AND password = ?", (username, hashlib.sha256(password.encode()).hexdigest())).fetchone()
            if user:
                st.session_state.update({"authenticated": True, "username": user[0], "role": user[1], "full_name": user[2], "belt_level": user[3]})
                st.rerun()
            else: st.error("Invalid credentials.")

if not st.session_state.authenticated:
    login_view()
else:
    # --- STYLIZED SIDEBAR PROFILE ---
    st.sidebar.markdown("---")
    st.sidebar.image(f"https://api.dicebear.com/7.x/avataaars/svg?seed={st.session_state.username}", width=100)
    st.sidebar.markdown(f"### {st.session_state.full_name}")
    st.sidebar.write(f"*{st.session_state.role}*") 
    st.sidebar.markdown("---")

    # --- COACH SPECIFIC SIDEBAR (STUDENT ROSTER) ---
    if st.session_state.role == "Coach":
        st.sidebar.markdown("### 👥 Student Roster")
        
        if "pinned_students" not in st.session_state: st.session_state.pinned_students = []
        if "selected_student" not in st.session_state: st.session_state.selected_student = "All"
            
        if st.sidebar.button("🌟 View Entire Class", use_container_width=True):
            st.session_state.selected_student = "All"
            
        conn = sqlite3.connect(DB_NAME)
        roster_df = pd.read_sql("""
            SELECT u.username, u.full_name, COALESCE(AVG(s.final_score), 0) as avg_score
            FROM users u
            LEFT JOIN technical_scores s ON u.username = s.student_username
            WHERE u.role = 'Student'
            GROUP BY u.username, u.full_name
            ORDER BY avg_score DESC
        """, conn)
        conn.close()
        
        roster = roster_df.to_dict('records')
        pinned = [s for username in st.session_state.pinned_students for s in roster if s['username'] == username]
        unpinned = [s for s in roster if s['username'] not in st.session_state.pinned_students]
        
        for s in (pinned + unpinned):
            col1, col2 = st.sidebar.columns([4, 1])
            is_pinned = s['username'] in st.session_state.pinned_students
            star_txt = f"{s['avg_score']:.1f}★" if s['avg_score'] > 0 else "New"
            btn_label = f"{'📌 ' if is_pinned else ''}{s['full_name']} ({star_txt})"
            
            if col1.button(btn_label, key=f"sel_{s['username']}", use_container_width=True):
                st.session_state.selected_student = s['username']
            pin_icon = "📌" if is_pinned else "📍"
            if col2.button(pin_icon, key=f"pin_{s['username']}"):
                if is_pinned: st.session_state.pinned_students.remove(s['username'])
                else: st.session_state.pinned_students.append(s['username'])
                st.rerun()
        st.sidebar.markdown("---")

    if st.sidebar.button("Logout"):
        st.session_state.update({"authenticated": False, "username": None, "role": None, "belt_level": None})
        st.rerun()

    # --- COACH VIEW (MAIN BODY) ---
    if st.session_state.role == "Coach":
        st.title("Coach Control Panel")
        tab1, tab2, tab3 = st.tabs(["Class Performance Logs", "Register New Student", "User Directory"])
        
        conn = sqlite3.connect(DB_NAME)
        
        with tab1:
            if st.session_state.selected_student == "All":
                st.subheader("📊 Class-Wide Performance Overview")
                query_modifier = ""
                params = ()
            else:
                student_name = conn.execute("SELECT full_name FROM users WHERE username = ?", (st.session_state.selected_student,)).fetchone()[0]
                st.subheader(f" 📈 Performance Profile:  \n### {student_name}")
                query_modifier = "WHERE u.username = ?"
                params = (st.session_state.selected_student,)

            scores_df = pd.read_sql(f"""
                SELECT u.full_name AS 'Student Name', 
                       s.technique AS 'Technique Executed',
                       s.final_score AS 'Star Rating', 
                       s.faults,
                       s.date_recorded AS 'Date'
                FROM technical_scores s
                JOIN users u ON s.student_username = u.username
                {query_modifier}
                ORDER BY s.date_recorded ASC
            """, conn, params=params)
            
            if scores_df.empty:
                st.info("No AI scores logged yet for this selection.")
            else:
                scores_df['Date'] = pd.to_datetime(scores_df['Date'])
                
                # --- READINESS TIER LOGIC ---
                def calculate_readiness_tier(avg_score):
                    if avg_score >= 9.0: return "Elite Candidate", "🏆", "rgba(46, 204, 113, 0.2)", "#2ecc71"
                    elif avg_score >= 7.5: return "Squad Standard", "🥈", "rgba(52, 152, 219, 0.2)", "#3498db"
                    elif avg_score >= 6.0: return "Developmental", "🛠️", "rgba(241, 196, 15, 0.2)", "#f1c40f"
                    else: return "Novice Phase", "📌", "rgba(231, 76, 60, 0.2)", "#e74c3c"
                
                # Calculate metrics
                total_submissions = len(scores_df)
                avg_star_rating = round(scores_df['Star Rating'].mean(), 1)
                most_practiced = scores_df['Technique Executed'].mode()[0]
                
                # Convert 5-star to 10-point scale for the tier mapping
                performance_index = (avg_star_rating / 5.0) * 10
                tier_name, tier_icon, bg_color, text_color = calculate_readiness_tier(performance_index)
                
                # --- RENDER KPI ROW ---
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Total Video Submissions", total_submissions)
                col2.metric("Average Star Rating", f"{avg_star_rating} ★")
                col3.metric("Most Practiced", most_practiced)
                
                with col4:
                    # Only show the tier if a specific student is selected (not "All")
                    if st.session_state.selected_student != "All":
                        st.markdown(f"""
                            <div style="background-color: {bg_color}; padding: 10px 15px; border-radius: 8px; border-left: 5px solid {text_color};">
                                <p style="margin: 0; font-size: 12px; color: #a0a0a0; font-weight: 600;">COMPETITION READINESS</p>
                                <p style="margin: 4px 0 0 0; font-size: 18px; font-weight: bold; color: #ffffff;">{tier_icon} {tier_name}</p>
                            </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.metric("Avg Class Readiness", f"{tier_name}")
                        
                st.markdown("---")
                
                st.markdown("#### Fault Frequency & Severity Analysis")
                # --- TECHNIQUE FILTER DROPDOWN ---
                # 1. Fetch unique techniques
                unique_techs = list(scores_df['Technique Executed'].unique())
                
                # 2. Add the macro-categories to the top of the dropdown list
                available_techniques = [
                    "All Techniques", 
                    "All Kicks", 
                    "All Punches", 
                    "All Stances"
                ] + unique_techs
                
                # 3. Render the Dropdown
                selected_tech_filter = st.selectbox("Filter Data by Technique:", available_techniques)
                
                # 4. Filter dataframe based on dropdown choice
                if selected_tech_filter == "All Techniques":
                    filtered_scores_df = scores_df
                elif selected_tech_filter == "All Kicks":
                    filtered_scores_df = scores_df[scores_df['Technique Executed'].str.contains("Kick", case=False, na=False)]
                elif selected_tech_filter == "All Punches":
                    filtered_scores_df = scores_df[scores_df['Technique Executed'].str.contains("Punch", case=False, na=False)]
                elif selected_tech_filter == "All Stances":
                    filtered_scores_df = scores_df[scores_df['Technique Executed'].str.contains("Stance", case=False, na=False)]
                else:
                    filtered_scores_df = scores_df[scores_df['Technique Executed'] == selected_tech_filter]
                # ---------------------------------

                major_faults_list = ["no_chamber","severe_balance_loss","severe_bent_knee"]
                fault_records = []
                
                for idx, row in filtered_scores_df.iterrows():
                    faults_str = row['faults']
                    if pd.notna(faults_str):
                        try:
                            faults_dict = json.loads(faults_str)
                            for fault, occurred in faults_dict.items():
                                if occurred:
                                    # --- LEGACY DATA FIX: Map old names to new names ---
                                    if fault == "improper_chamber":
                                        fault = "low_chamber" 

                                    if fault == "stance_too_narrow_or_wide":
                                        fault = "incorrect_stance_length"
                                    
                                    severity = "Major" if fault in major_faults_list else "Minor"
                                    fault_records.append({"Fault": fault.replace("_", " ").title(), "Severity": severity})
                        except: pass
                
                fault_df = pd.DataFrame(fault_records)
                
                if not fault_df.empty:
                    fault_summary = fault_df.groupby(['Fault', 'Severity']).size().reset_index(name='Count')
                    bar_chart = alt.Chart(fault_summary).mark_bar().encode(
                        x=alt.X('Count:Q', title='Total Occurrences'),
                        y=alt.Y('Fault:N', sort='-x', title='Technique Fault'),
                        color=alt.Color('Severity:N', scale=alt.Scale(domain=['Minor', 'Major'], range=['#FFC300', '#FF4B4B'])),
                        tooltip=['Fault', 'Count', 'Severity']
                    ).properties(height=300)
                    st.altair_chart(bar_chart, use_container_width=True)
                else:
                    st.success(f"No technical faults recorded for {selected_tech_filter} yet!")
                
                # ========================================================================
                # NEW: INTERACTIVE MASTER-DETAIL SPARKLINE TABLE (WITH TIME FILTER)
                # ========================================================================
                st.markdown("#### Score Progression Overview")
                
                # Master list of all developed techniques
                all_techniques = [
                    # Kicks
                    "Front Kick (Ap-Chagi)", 
                    "Side Kick (Yeop-Chagi)", 
                    "Turning Kick (Dollyo-Chagi)",
                    # Punches
                    "Single Punch (Jireugi)", 
                    "Double Punches (Dubeon Jireugi)",
                    "High Punch (Eolgul Jireugi)",
                    "Side Middle Punch (Yeop Jireugi)",
                    # Stances
                    "Walking Stance (Ap-Seogi)", 
                    "Forward Stance (Apkubi)", 
                    "Back Stance (Dwitkubi)", 
                    "Riding Stance (Juchum-Seogi)", 
                    "Tiger Stance (Beom-Seogi)"
                ]
                base_df = pd.DataFrame({"Technique": all_techniques})
                
                if not filtered_scores_df.empty:
                    # --- DATE RANGE FILTER ---
                    min_date = filtered_scores_df['Date'].min().date()
                    max_date = datetime.date.today()
                    
                    date_range = st.date_input(
                        "📅 Select Timeframe (Start - End):",
                        value=(min_date, max_date),
                        min_value=min_date,
                        max_value=max_date,
                        help="Filter out older 'beginner' data to focus on recent 'amateur' performance."
                    )
                    
                    # Streamlit date_input returns a tuple of length 1 or 2 depending on user interaction
                    if len(date_range) == 2:
                        start_date, end_date = date_range
                    else:
                        start_date = end_date = date_range[0]
                        
                    # Apply the time filter
                    time_filtered_df = filtered_scores_df[
                        (filtered_scores_df['Date'].dt.date >= start_date) & 
                        (filtered_scores_df['Date'].dt.date <= end_date)
                    ]
                    
                    # Sort chronologically, group by technique, and collect scores into a list for the sparkline
                    sorted_scores = time_filtered_df.sort_values('Date')
                    grouped_data = sorted_scores.groupby('Technique Executed')['Star Rating'].apply(list).reset_index()
                    grouped_data.rename(columns={'Technique Executed': 'Technique', 'Star Rating': 'Performance Trend'}, inplace=True)
                    
                    # Merge the master list with the database records
                    sparkline_data = pd.merge(base_df, grouped_data, on="Technique", how="left")
                else:
                    sparkline_data = base_df.copy()
                    sparkline_data['Performance Trend'] = None
                    time_filtered_df = filtered_scores_df # Fallback
                
                # Ensure missing data becomes an empty list so Streamlit renders a blank sparkline
                sparkline_data['Performance Trend'] = sparkline_data['Performance Trend'].apply(lambda x: x if isinstance(x, list) else [])
                
                st.info("💡 **Tip for Coaches:** Click on any row in the table below to reveal a detailed progression chart for that specific technique.")
                
                # Render the Interactive Table
                selection_event = st.dataframe(
                    sparkline_data,
                    use_container_width=True,
                    hide_index=True,
                    on_select="rerun",          
                    selection_mode="single-row", 
                    column_config={
                        "Technique": st.column_config.TextColumn("Practiced Technique", width="medium"),
                        "Performance Trend": st.column_config.LineChartColumn(
                            "Performance Trend (0 to 5 Stars)",
                            y_min=0, y_max=5.0,
                            width="large"
                        )
                    }
                )
                # The "Detail" View - Expands when a row is clicked
                if len(selection_event.selection.rows) > 0:
                    st.markdown("---")
                    selected_index = selection_event.selection.rows[0]
                    clicked_technique = sparkline_data.iloc[selected_index]['Technique']
                    
                    st.markdown(f"### 📈 Deep Dive Analytics: {clicked_technique}")
                    
                    # Filter data specifically for the clicked technique using the TIME-FILTERED dataframe
                    detail_df = time_filtered_df[time_filtered_df['Technique Executed'] == clicked_technique].copy()
                    
                    if detail_df.empty:
                        st.warning(f"No performance data logged for **{clicked_technique}** in the selected timeframe.")
                    else:
                        # Group by Day to smooth out same-day multiple uploads
                        detail_df['Day'] = detail_df['Date'].dt.floor('D')
                        trend_df = detail_df.groupby('Day')['Star Rating'].mean().reset_index()
                        
                        detail_chart = alt.Chart(trend_df).mark_line(point=alt.OverlayMarkDef(filled=True, size=80, color="#FFD700")).encode(
                            x=alt.X('Day:T', title='Timeline', axis=alt.Axis(format='%b %d, %Y', labelAngle=-45, grid=False)),
                            y=alt.Y('Star Rating:Q', title='Average Star Rating', scale=alt.Scale(domain=[0, 5.2])),
                            tooltip=[
                                alt.Tooltip('Day:T', format='%b %d, %Y', title='Date'), 
                                alt.Tooltip('Star Rating:Q', format='.1f', title='Avg Score')
                            ]
                        ).properties(height=350)
                        
                        st.altair_chart(detail_chart, use_container_width=True)
                        
                        st.markdown(f"**Recent Logs for {clicked_technique}**")
                        log_display = detail_df.drop(columns=['faults', 'Day', 'Student Name', 'Technique Executed']).sort_values(by="Date", ascending=False)
                        st.dataframe(log_display, use_container_width=True, hide_index=True)
                    # ==========================================================
                    # COACH VIDEO REVIEW & FEEDBACK PORTAL (MULTI-SUBMISSION AUDIT)
                    # ==========================================================
                    st.markdown("---")
                    st.markdown(f"### 🎥 Video Audit History: {clicked_technique}")
                    
                    # Query database for the LAST 3 submissions with valid videos
                    vid_conn = sqlite3.connect(DB_NAME)
                    video_records = pd.read_sql_query(
                        """SELECT rowid AS r_id, video_path, coach_notes, final_score, faults, date_recorded 
                           FROM technical_scores 
                           WHERE student_username = ? AND technique = ? AND video_path IS NOT NULL AND video_path != '' 
                           ORDER BY date_recorded DESC LIMIT 3""", 
                        vid_conn, params=(st.session_state.selected_student, clicked_technique)
                    )
                    vid_conn.close()

                    if not video_records.empty:
                        # 1. Format date and score for each video option
                        video_records['Date_Formatted'] = pd.to_datetime(video_records['date_recorded']).dt.strftime('%b %d, %H:%M:%S')
                        video_records['Selector_Label'] = video_records['Date_Formatted'] + " | Score: " + video_records['final_score'].astype(str) + " ★"
                        
                        # 2. Render Dropdown Selector above the video player
                        selected_label = st.selectbox(
                            "📹 Select Video Submission to Audit (Max 3 Recent Kept):", 
                            options=video_records['Selector_Label'].tolist()
                        )
                        
                        # 3. Filter down to chosen video row
                        chosen_record = video_records[video_records['Selector_Label'] == selected_label].iloc[0]
                        
                        latest_vid_path = chosen_record['video_path']
                        current_notes = chosen_record['coach_notes']
                        record_id = int(chosen_record['r_id'])
                        
                        raw_score = chosen_record['final_score']
                        final_score = float(raw_score) if pd.notna(raw_score) else 0.0
                        faults_str = chosen_record['faults']
                        
                        flagged_faults = []
                        if pd.notna(faults_str):
                            try:
                                faults_dict = json.loads(faults_str)
                                for fault_key, occurred in faults_dict.items():
                                    if occurred:
                                        flagged_faults.append(fault_key.replace("_", " ").title())
                            except: pass
                            
                        # Check physical file on disk
                        if os.path.exists(latest_vid_path):
                            vid_col, note_col = st.columns([1, 1])
                                
                            with vid_col:
                                st.video(latest_vid_path)
                                st.caption(f"Auditing submission from {chosen_record['Date_Formatted']}")
                                
                                st.markdown("---")
                                st.markdown("#### 🤖 AI Diagnostic Summary")
                                
                                full_stars = int(final_score)
                                star_str = "★" * full_stars + "☆" * (5 - full_stars)
                                st.markdown(f"<h3 style='color: #FFD700; margin: 0px;'>{star_str}</h3>", unsafe_allow_html=True)
                                st.write(f"**Score:** `{final_score:.1f} / 5.0` Stars")
                                
                                st.write("**Detected Fault Audit:**")
                                if flagged_faults:
                                    for fault in flagged_faults:
                                        st.markdown(f"❌ <span style='color: #FF4B4B; font-weight: bold;'>{fault}</span>", unsafe_allow_html=True)
                                else:
                                    st.success("✅ Flawless Execution — No faults flagged by AI.")
                                    
                            with note_col:
                                st.write("**Leave Feedback for Student:**")
                                new_notes = st.text_area(
                                    "Coach Notes", 
                                    value=current_notes if current_notes else "", 
                                    height=220,
                                    help="Write custom coaching notes for this specific submission.",
                                    key=f"note_{record_id}"
                                )
                                    
                                if st.button("Save & Send Feedback", key=f"btn_{record_id}"):
                                    update_conn = sqlite3.connect(DB_NAME)
                                    update_conn.execute("UPDATE technical_scores SET coach_notes = ? WHERE rowid = ?", (new_notes, record_id))
                                    update_conn.commit()
                                    update_conn.close()
                                    st.success("Feedback saved to athlete's profile for this submission!")
                        else:
                            st.info("🔒 Video file has expired under retention policy. Numerical score is retained for historical tracking.")
                    else:
                        st.info("No video submissions available for this technique.")   
                
                # ========================================================================
                st.markdown("---")
                st.markdown("### 🕸️ Athlete Mastery Profiles")
                
                # ==========================================
                # CHART 1: OVERALL COMBAT STATS (Full Row)
                # ==========================================
                def categorize(tech):
                    tech_str = str(tech)
                    if "Front Kick" in tech_str: return "Front Kick"
                    elif "Side Kick" in tech_str: return "Side Kick"
                    elif "Turning Kick" in tech_str: return "Turning Kick"
                    elif "Punch" in tech_str: return "Punches"
                    elif "Stance" in tech_str: return "Stances"
                    return "Other"
                    
                time_filtered_df['macro_category'] = time_filtered_df['Technique Executed'].apply(categorize)
                macro_data = time_filtered_df.groupby('macro_category', as_index=False)['Star Rating'].mean()
                
                fig1 = px.line_polar(
                    macro_data, r='Star Rating', theta='macro_category', line_close=True,
                    range_r=[0, 5], color_discrete_sequence=["#FFD700"] 
                )
                fig1.update_traces(fill='toself', line=dict(width=3))
                fig1.update_layout(
                    title=dict(text="Overall Technical Mastery", font=dict(color="white")),
                    paper_bgcolor="rgba(0,0,0,0)", 
                    margin=dict(l=80, r=80, t=50, b=50), # FIX: Prevents labels from cutting off
                    polar=dict(
                        bgcolor="rgba(0,0,0,0)",   
                        radialaxis=dict(
                            visible=True, range=[0, 5],
                            gridcolor="#444444", linecolor="#444444", tickfont=dict(color="lightgrey")
                        ),
                        angularaxis=dict(
                            gridcolor="#444444", linecolor="#444444", tickfont=dict(color="white", size=13)
                        )
                    )
                )
                st.plotly_chart(fig1, use_container_width=True)
                
                st.markdown("---")
                
                # ==========================================
                # CHART 2: STANCE SPECIALIZATION (Full Row)
                # ==========================================
                stance_df = time_filtered_df[time_filtered_df['Technique Executed'].str.contains("Stance", na=False, case=False)]
                
                if not stance_df.empty:
                    stance_data = stance_df.groupby('Technique Executed', as_index=False)['Star Rating'].mean()
                    stance_data['short_name'] = stance_data['Technique Executed'].apply(lambda x: str(x).split(" Stance")[0])
                    
                    fig2 = px.line_polar(
                        stance_data, r='Star Rating', theta='short_name', line_close=True,
                        range_r=[0, 5], color_discrete_sequence=["#00BFFF"] # Blue for Stances
                    )
                    fig2.update_traces(fill='toself', line=dict(width=3))
                    fig2.update_layout(
                        title=dict(text="Stance Specialization Breakdown", font=dict(color="white")),
                        paper_bgcolor="rgba(0,0,0,0)",
                        margin=dict(l=80, r=80, t=50, b=50), # FIX: Prevents labels from cutting off
                        polar=dict(
                            bgcolor="rgba(0,0,0,0)",
                            radialaxis=dict(
                                visible=True, range=[0, 5],
                                gridcolor="#444444", linecolor="#444444", tickfont=dict(color="lightgrey")
                            ),
                            angularaxis=dict(
                                gridcolor="#444444", linecolor="#444444", tickfont=dict(color="white", size=13)
                            )
                        )
                    )
                    st.plotly_chart(fig2, use_container_width=True)
                else:
                    st.info("No stance data recorded in this timeframe yet.")

                st.markdown("---")

                # ==========================================
                # CHART 3: PUNCH SPECIALIZATION (Full Row)
                # ==========================================
                punch_df = time_filtered_df[time_filtered_df['Technique Executed'].str.contains("Punch", na=False, case=False)]
                
                if not punch_df.empty:
                    punch_data = punch_df.groupby('Technique Executed', as_index=False)['Star Rating'].mean()
                    
                    # Clean up punch names to show only the core type (Single, Double, High, Side)
                    def clean_punch_name(name):
                        name_lower = str(name).lower()
                        if "single" in name_lower: return "Single"
                        if "double" in name_lower: return "Double"
                        if "high" in name_lower: return "High"
                        if "side" in name_lower: return "Side"
                        return "Other"
                        
                    punch_data['short_name'] = punch_data['Technique Executed'].apply(clean_punch_name)
                    
                    fig3 = px.line_polar(
                        punch_data, r='Star Rating', theta='short_name', line_close=True,
                        range_r=[0, 5], color_discrete_sequence=["#FF4B4B"] # Red for Punches
                    )
                    fig3.update_traces(fill='toself', line=dict(width=3))
                    fig3.update_layout(
                        title=dict(text="Punch Specialization Breakdown", font=dict(color="white")),
                        paper_bgcolor="rgba(0,0,0,0)",
                        margin=dict(l=80, r=80, t=50, b=50), # FIX: Prevents labels from cutting off
                        polar=dict(
                            bgcolor="rgba(0,0,0,0)",
                            radialaxis=dict(
                                visible=True, range=[0, 5],
                                gridcolor="#444444", linecolor="#444444", tickfont=dict(color="lightgrey")
                            ),
                            angularaxis=dict(
                                gridcolor="#444444", linecolor="#444444", tickfont=dict(color="white", size=13)
                            )
                        )
                    )
                    st.plotly_chart(fig3, use_container_width=True)
                else:
                    st.info("No punch data recorded in this timeframe yet.")

        # Ensure belt options are defined for both tabs to use
        belt_options = [
            "White Belt", "Yellow 1", "Yellow 2", 
            "Green 1", "Green 2", "Blue 1", "Blue 2", 
            "Red 1", "Red 2", "Black Belt"
        ]

        with tab2:
            st.subheader("Add Student Account")
            with st.form("create_student_form", clear_on_submit=True):
                new_user = st.text_input("Username (e.g., hafiz_student)")
                new_name = st.text_input("Full Name")
                new_belt = st.selectbox("Current Belt Level", belt_options)
                new_pass = st.text_input("Temporary Password", type="password")
                
                if st.form_submit_button("Create Account"):
                    if not new_user or not new_name or not new_pass:
                        st.error("⚠️ All fields, including Belt Level, are compulsory.")
                    else:
                        try:
                            # Insert the new student with their belt level
                            conn.execute("INSERT INTO users (username, password, role, full_name, belt_level) VALUES (?, ?, 'Student', ?, ?)", 
                                         (new_user, hashlib.sha256(new_pass.encode()).hexdigest(), new_name, new_belt))
                            conn.commit()
                            st.success(f"Account created for {new_name} ({new_belt}).")
                        except sqlite3.IntegrityError:
                            st.error("Username already exists.")
        
        with tab3:
            st.subheader("Registered Users Directory")
            
            # Fetch only students for the directory and belt updater
            users_df = pd.read_sql("SELECT username, full_name, belt_level as 'Belt Level' FROM users WHERE role = 'Student'", conn)
            
            if users_df.empty:
                st.info("No students registered yet.")
            else:
                st.dataframe(users_df, use_container_width=True, hide_index=True)
                
                st.markdown("---")
                st.subheader("🥋 Promote Student (Grading Update)")
                st.write("Update a student's belt level after they pass their grading exam.")
                
                with st.form("update_belt_form"):
                    col1, col2 = st.columns(2)
                    with col1:
                        # Create a dictionary to map the display name to the database username
                        student_dict = dict(zip(users_df['full_name'] + " (" + users_df['username'] + ")", users_df['username']))
                        selected_student_label = st.selectbox("Select Student", list(student_dict.keys()))
                    with col2:
                        updated_belt = st.selectbox("New Belt Level", belt_options)
                        
                    if st.form_submit_button("Update Belt Level"):
                        target_username = student_dict[selected_student_label]
                        # Execute the SQL UPDATE statement
                        conn.execute("UPDATE users SET belt_level = ? WHERE username = ?", (updated_belt, target_username))
                        conn.commit()
                        st.success(f"Successfully promoted to {updated_belt}!")
                        time.sleep(1) # Pause briefly so the coach can read the success message
                        st.rerun() # Refresh the page to update the table above

    # --- STUDENT VIEW ---
    elif st.session_state.role == "Student":
        # 1. Initialize navigation state if it doesn't exist
        if "student_nav" not in st.session_state:
            st.session_state.student_nav = "Home"
        # 2. Add the key parameter to link it to session state
        student_menu = st.sidebar.radio(
            "Navigation Menu", 
            ["Home", "Poomsae Syllabus", "Evaluate New Performance"],
            key="student_nav"
        )
        
        if student_menu == "Home":
            st.title("My Training Progress 📈")
            conn = sqlite3.connect(DB_NAME)
            df = pd.read_sql("""
                SELECT technique, final_score, date_recorded, coach_notes, video_path
                FROM technical_scores
                WHERE student_username = ?
                ORDER BY date_recorded ASC
            """, conn, params=(st.session_state.username,))
            conn.close()

            if df.empty:
                st.info("No practice data found yet. Head over to 'Evaluate New Performance' to run your first AI diagnostic!")
            else:
                df['date_recorded'] = pd.to_datetime(df['date_recorded'])

                # --- COACH FEEDBACK (new) ---
                feedback_df = df[df['coach_notes'].fillna("").str.strip() != ""] \
                                .sort_values('date_recorded', ascending=False)
                st.markdown("### 💬 Coach Feedback")
                if feedback_df.empty:
                    st.info("No feedback from your coach yet.")
                else:
                    for _, row in feedback_df.iterrows():
                        label = f"{row['technique']} • {row['date_recorded']:%b %d, %Y} • {row['final_score']}★"
                        with st.expander(label, expanded=True):
                            st.write(row['coach_notes'])
                            if row['video_path'] and os.path.exists(row['video_path']):
                                st.video(row['video_path'])
                st.markdown("---")

                # --- existing charts (unchanged) ---
                unique_techniques = df['technique'].unique()
                col1, col2 = st.columns(2)
                for i, tech in enumerate(unique_techniques):
                    tech_df = df[df['technique'] == tech]
                    chart_data = tech_df.set_index('date_recorded')[['final_score']]
                    with col1 if i % 2 == 0 else col2:
                        st.markdown(f"#### {tech}")
                        st.line_chart(chart_data)

                st.markdown("---")
                st.markdown("### 📋 Recent History Log")
                # Only the 3 original columns, so notes/video paths don't clutter the table
                display_df = df[['technique', 'final_score', 'date_recorded']] \
                                .sort_values(by="date_recorded", ascending=False).head(10)
                display_df = display_df.rename(columns={"technique": "Technique",
                                                        "final_score": "Star Rating",
                                                        "date_recorded": "Date"})
                st.dataframe(display_df, use_container_width=True, hide_index=True)
            
        # ========================================================================
        # NEW: POOMSAE SYLLABUS TAB
        # ========================================================================
        elif student_menu == "Poomsae Syllabus":
            st.title("Poomsae Syllabus")

            # INJECT CSS ONCE AT THE TOP OF THE TAB
            st.markdown("""
            <style>
                .drill-card {
                    background-color: #2b2b36;
                    border-radius: 10px;
                    padding: 15px;
                    text-align: center;
                    box-shadow: 0 4px 10px rgba(0,0,0,0.3);
                }
                .drill-gif {
                    width: 100%;
                    height: 140px;
                    object-fit: cover;
                    border-radius: 8px;
                    border: 2px solid #444;
                    margin-top: 10px;
                    margin-bottom: 5px;
                }
                .arrow-container {
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    height: 100%;
                    font-size: 30px;
                }
            </style>
            """, unsafe_allow_html=True)
            
            # Safely fetch the belt level (defaults to White Belt if missing)
            user_belt = st.session_state.get("belt_level")
            if not user_belt: 
                user_belt = "White Belt"
                
            st.write(f"**Current Rank:** {user_belt}")
            st.markdown("---")
            
            # Map belt levels to the maximum allowed Taegeuk (1 through 8)
            belt_hierarchy = {
                "White Belt": 0, "Yellow 1": 1, "Yellow 2": 2, 
                "Green 1": 3, "Green 2": 4, "Blue 1": 5, 
                "Blue 2": 6, "Red 1": 7, "Red 2": 8, "Black Belt": 8
            }
            
            max_taegeuk = belt_hierarchy.get(user_belt, 0)

            # MASTER DICTIONARY: Maps Poomsae to the EXACT techniques your AI supports
            poomsae_database = {
                "Taegeuk 1 (Il Jang)": ["Walking Stance (Ap-Seogi)", "Forward Stance (Apkubi)", "Front Kick (Ap-Chagi)", "Single Punch (Jireugi)"],
                "Taegeuk 2 (I Jang)": ["Walking Stance (Ap-Seogi)", "Forward Stance (Apkubi)", "Front Kick (Ap-Chagi)", "Single Punch (Jireugi)", "High Punch (Eolgul Jireugi)"],
                "Taegeuk 3 (Sam Jang)": ["Walking Stance (Ap-Seogi)", "Forward Stance (Apkubi)", "Back Stance (Dwitkubi)", "Front Kick (Ap-Chagi)", "Single Punch (Jireugi)"],
                "Taegeuk 4 (Sa Jang)": ["Walking Stance (Ap-Seogi)", "Forward Stance (Apkubi)", "Back Stance (Dwitkubi)", "Front Kick (Ap-Chagi)", "Side Kick (Yeop-Chagi)", "Single Punch (Jireugi)"],
                "Taegeuk 5 (Oh Jang)": ["Walking Stance (Ap-Seogi)", "Forward Stance (Apkubi)", "Back Stance (Dwitkubi)", "Front Kick (Ap-Chagi)", "Side Kick (Yeop-Chagi)", "Single Punch (Jireugi)"],
                "Taegeuk 6 (Yuk Jang)": ["Walking Stance (Ap-Seogi)", "Forward Stance (Apkubi)", "Back Stance (Dwitkubi)", "Front Kick (Ap-Chagi)", "Side Kick (Yeop-Chagi)", "Turning Kick (Dollyo-Chagi)", "Single Punch (Jireugi)"],
                "Taegeuk 7 (Chil Jang)": ["Walking Stance (Ap-Seogi)", "Forward Stance (Apkubi)", "Back Stance (Dwitkubi)", "Tiger Stance (Beom-Seogi)", "Horse Riding Stance (Juchum-Seogi)", "Front Kick (Ap-Chagi)", "Single Punch (Jireugi)", "Side Middle Punch (Yeop Jireugi)"],
                "Taegeuk 8 (Pal Jang)": ["Walking Stance (Ap-Seogi)", "Forward Stance (Apkubi)", "Back Stance (Dwitkubi)", "Tiger Stance (Beom-Seogi)", "Front Kick (Ap-Chagi)", "Single Punch (Jireugi)"]
            }
            if max_taegeuk == 0:
                st.info("🥋 **White Belt Syllabus:** Focus on mastering basic individual stances and single punches in the 'Evaluate' tab before moving on to Taegeuk sequences.")
            else:
                # Dynamically generate the dropdown list based on belt level
                allowed_poomsae = list(poomsae_database.keys())[:max_taegeuk]
                selected_poomsae = st.selectbox("Select Authorized Poomsae", allowed_poomsae)
                
                if selected_poomsae:
                    st.markdown(f"### Recommended Drill for {selected_poomsae}")
                    
                    drill_steps = poomsae_database[selected_poomsae]
                    
                    # Create a grid layout, wrapping every 3 techniques into a new row
                    for i in range(0, len(drill_steps), 3):
                        cols = st.columns(3) # Creates 3 columns per row
                        
                        for j in range(3):
                            if i + j < len(drill_steps):
                                current_step = i + j
                                tech_name = drill_steps[current_step]

                                # Format the name for the image/video path
                                base_name = tech_name.split(" (")[0]
                                clean_name = base_name.lower().replace(" ", "_")
                                
                                import os
                                import base64
                                
                                mp4_path = f"static/{clean_name}.mp4"
                                gif_path = f"static/{clean_name}.gif"
                                
                                if os.path.exists(mp4_path):
                                    with open(mp4_path, "rb") as video_file:
                                        video_base64 = base64.b64encode(video_file.read()).decode("utf-8")
                                        
                                    # THE FIX: Put 'src' directly in the <video> tag! No more <source> tags!
                                    media_html = f"""
                                    <video src="data:video/mp4;base64,{video_base64}" autoplay loop muted playsinline style="width: 100%; height: 250px; object-fit: cover; object-position: center 80%; border-radius: 8px; border: 2px solid #444; margin-top: 10px; margin-bottom: 5px;"></video>
                                    """
                                else:
                                    media_html = f"""
                                    <img src="{gif_path}" alt="{tech_name}" style="width: 100%; height: 250px; object-fit: cover; object-position: center 80%; border-radius: 8px; border: 2px solid #444; margin-top: 10px; margin-bottom: 5px;"
                                         onerror="this.src='https://via.placeholder.com/300x200/444444/FFFFFF?text={base_name.replace(' ', '+')}'">
                                    """
                                
                                # Cycle border colors for visual variety
                                border_color = ["#1E90FF", "#FFD700", "#32CD32"][current_step % 3]
                                
                                with cols[j]:
                                    st.markdown(f"""
                                    <div class="drill-card" style="border-top: 4px solid {border_color}; margin-bottom: 20px;">
                                        <div style="color:{border_color}; font-weight:bold; font-size:14px;">Technique {current_step + 1}</div>
                                        <div style="color:white; font-weight:bold; font-size:16px; min-height: 48px;">{tech_name}</div>
                                        {media_html}
                                    </div>
                                    """, unsafe_allow_html=True)
                                    
                    st.markdown("<br>", unsafe_allow_html=True)

                    # 1. Define a callback function that runs BEFORE the page re-renders
                    def navigate_to_eval(poomsae, techniques):
                        st.session_state.reference_poomsae = poomsae
                        st.session_state.reference_techniques = techniques
                        st.session_state.student_nav = "Evaluate New Performance"
                        
                    # 2. Attach the callback to the button using on_click and args
                    button_label = f"🚀 Let's evaluate {selected_poomsae.split(' ')[0]}!"
                    st.button(
                        button_label, 
                        type="primary", 
                        use_container_width=True, 
                        on_click=navigate_to_eval, 
                        args=(selected_poomsae, drill_steps)
                    )

        # ========================================================================
        # EXISTING: EVALUATE NEW PERFORMANCE TAB
        # ========================================================================
        elif st.session_state.student_nav == "Evaluate New Performance":
            # --- NEW: DYNAMIC VISUAL REFERENCE BANNER ---
            if st.session_state.get("reference_poomsae"):
                st.markdown(f"### 🎯 Target Syllabus: {st.session_state.reference_poomsae}")
                
                reference_steps = st.session_state.reference_techniques
                
                # Replicate the 3-column visual grid from the syllabus tab
                for i in range(0, len(reference_steps), 3):
                    cols = st.columns(3) 
                    
                    for j in range(3):
                        if i + j < len(reference_steps):
                            current_step = i + j
                            tech_name = reference_steps[current_step]
                            
                            # Format the name for the image path
                            base_name = tech_name.split(" (")[0]
                            clean_name = base_name.lower().replace(" ", "_")
                                
                            import os
                            import base64
                                
                            mp4_path = f"static/{clean_name}.mp4"
                            gif_path = f"static/{clean_name}.gif"
                                
                            if os.path.exists(mp4_path):
                                # Read the video file and encode it directly into the HTML
                                with open(mp4_path, "rb") as video_file:
                                    video_base64 = base64.b64encode(video_file.read()).decode("utf-8")
                                        
                                media_html = f"""
                                <video autoplay loop muted playsinline style="width: 100%; height: 250px; object-fit: cover; object-position: center 85%; border-radius: 8px; border: 2px solid #444; margin-top: 10px;">
                                    <source src="data:video/mp4;base64,{video_base64}" type="video/mp4">
                                </video>
                                """
                            else:
                                # Fallback for techniques that don't have a video yet
                                media_html = f"""
                                <img src="{gif_path}" style="width: 100%; height: 250px; object-fit: cover; object-position: center 85%; border-radius: 8px; border: 2px solid #444; margin-top: 10px;" alt="{tech_name}" 
                                    onerror="this.src='https://via.placeholder.com/300x200/444444/FFFFFF?text={base_name.replace(' ', '+')}'">
                                """
                                
                            # Cycle border colors
                            border_color = ["#1E90FF", "#FFD700", "#32CD32"][current_step % 3]
                                
                            with cols[j]:
                                # Inline CSS guarantees it renders even if the syllabus tab hasn't loaded
                                st.markdown(f"""
                                <div style="background-color: #2b2b36; border-radius: 8px; padding: 15px; text-align: center; box-shadow: 0 4px 10px rgba(0,0,0,0.2); border-top: 4px solid {border_color}; margin-bottom: 20px;">
                                    <div style="color:{border_color}; font-weight:bold; font-size:14px;">Technique {current_step + 1}</div>
                                    <div style="color:white; font-weight:bold; font-size:16px; min-height: 48px;">{tech_name}</div>
                                    {media_html}
                                </div>
                                """, unsafe_allow_html=True)
                
                st.markdown("---")
            st.title("Evaluate New Performance")
            
            category = st.selectbox("Select Technique Category", ["-- Select --", "Stances", "Kicks", "Punches"])
            
            if category == "Stances":
                tech_type = st.selectbox("Select Stance", ["-- Select --", "Walking Stance (Ap-Seogi)", "Forward Stance (Apkubi)", "Back Stance (Dwitkubi)", "Riding Stance (Juchum-Seogi)", "Tiger Stance (Beom-Seogi)"])
            elif category == "Kicks":
                tech_type = st.selectbox("Select Kick", ["-- Select --", "Front Kick (Ap-Chagi)", "Side Kick (Yeop-Chagi)", "Turning Kick (Dollyo-Chagi)"])
            elif category == "Punches":
                tech_type = st.selectbox("Select Punch", ["-- Select --", "Single Punch (Jireugi)", "Double Punches (Dubeon Jireugi)", "High Punch (Eolgul Jireugi)", "Side Middle Punch (Yeop Jireugi)"])
            else:
                tech_type = "-- Select --"

            if tech_type != "-- Select --":
                st.markdown(f"### 🥋 Upload Practice Video ({tech_type})")
                
                # 1. Determine setup text, target angle label, and static asset path
                if "Side Kick" in tech_type or "Side Middle Punch" in tech_type: 
                    setup_text = "📸 **Camera Setup:** Stand facing completely **FORWARD (0°)** towards the camera."
                    angle_label = "Forward (0°)"
                    guide_img = "static/forward_0.png"
                elif "Turning Kick" in tech_type: 
                    setup_text = "📸 **Camera Setup:** Stand facing **DIAGONALLY (45°)** to the camera."
                    angle_label = "Diagonal (45°)"
                    guide_img = "static/diagonal_45.png"
                elif category == "Stances": 
                    setup_text = "📸 **Camera Setup:** Stand facing **SIDEWAYS (90° profile)**. Images allowable for stances."
                    angle_label = "Sideways (90°)"
                    guide_img = "static/sideways_90.png"
                else: 
                    setup_text = "📸 **Camera Setup:** Stand facing **SIDEWAYS (90° profile)** to the camera."
                    angle_label = "Sideways (90°)"
                    guide_img = "static/sideways_90.png"
                
                # 2. Render layout: 3/4 setup alert, 1/4 visual guide or interactive popover
                info_col, guide_col = st.columns([3, 1])
                
                with info_col:
                    st.info(setup_text)
                    
                with guide_col:
                    import os
                    if os.path.exists(guide_img):
                        st.image(guide_img, caption=f"Angle: {angle_label}", use_container_width=True)
                    else:
                        # Elegant UI fallback for thesis defense (no "coming soon" placeholders)
                        with st.popover("📐 Angle Guide", use_container_width=True):
                            st.markdown(f"**Camera Calibration Checklist:**")
                            st.markdown(f"* 📐 **Required Angle:** {angle_label}")
                            st.markdown("* 🧍 **Body Framing:** Full head-to-toe visible")
                            st.markdown("* 📏 **Distance:** 2.5 - 3.0 meters away")
                            st.markdown("* 📱 **Orientation:** Portrait (Vertical)")
                
                uploaded_video = st.file_uploader("Upload your video (.mp4, .mov)", type=["mp4", "mov"])
            
                
                if uploaded_video is not None:
                    # 1. Save and display the raw video for the user to review
                    raw_path = "raw_upload.mp4"
                    with open(raw_path, "wb") as f: f.write(uploaded_video.read())
                    st.video(raw_path)
                    
                    # 2. The 2-decimal precision slider
                    duration = get_video_duration(raw_path)
                    st.markdown("### ✂️ Isolate Your Technique")
                    st.write("Watch the video above. Use the slider to select the exact start and end times of the single technique you want to evaluate.")
                    
                    start_time, end_time = st.slider(
                        "Select Video Range (Seconds):",
                        min_value=0.0, 
                        max_value=float(duration),
                        value=(0.0, float(duration)), 
                        step=0.01,
                        format="%.2f"
                    )
                    
                    if st.button("Run AI Diagnostics"):
                        with st.spinner(f"Cropping video and analyzing {tech_type}..."):
                            # 3. Crop the video in the background
                            trimmed_path = "temp_vid.mp4"
                            trim_video(raw_path, trimmed_path, start_time, end_time)
                            
                            # 4. Run the AI on the cropped clip
                            if tech_type == "Front Kick (Ap-Chagi)": stars, faults, metric_txt, processed_video = analyze_front_kick(trimmed_path)
                            elif tech_type == "Side Kick (Yeop-Chagi)": stars, faults, metric_txt, processed_video = analyze_side_kick(trimmed_path)
                            elif tech_type == "Turning Kick (Dollyo-Chagi)": stars, faults, metric_txt, processed_video = analyze_turning_kick(trimmed_path)
                            elif tech_type == "Single Punch (Jireugi)": stars, faults, metric_txt, processed_video = analyze_single_punch(trimmed_path)
                            elif tech_type == "Double Punches (Dubeon Jireugi)": stars, faults, metric_txt, processed_video = analyze_double_punch(trimmed_path)
                            elif tech_type == "High Punch (Eolgul Jireugi)": stars, faults, metric_txt, processed_video = analyze_high_punch(trimmed_path)
                            elif tech_type == "Side Middle Punch (Yeop Jireugi)": stars, faults, metric_txt, processed_video = analyze_side_middle_punch(trimmed_path)
                            elif category == "Stances": stars, faults, metric_txt, processed_video = analyze_stance(trimmed_path, tech_type)
                            # ==========================================================
                            # NEW: 30-DAY GARBAGE COLLECTION & SECURE VIDEO ARCHIVING
                            # ==========================================================
                            import shutil
                            import time
                            from datetime import datetime
                            # 1. Create the edge-storage folder if it doesn't exist
                            if not os.path.exists("saved_videos"):
                                os.makedirs("saved_videos")
                                
                            # 2. Garbage Collection: Prune any videos older than 30 days
                            current_time = time.time()
                            for filename in os.listdir("saved_videos"):
                                file_path = os.path.join("saved_videos", filename)
                                if os.path.isfile(file_path):
                                    # 30 days = 30 * 24 * 60 * 60 = 2,592,000 seconds
                                    if os.stat(file_path).st_mtime < (current_time - 2592000):
                                        os.remove(file_path)
                            
                            # 3. Rename and move the AI-processed video
                            # Generates a clean filename like: "hafiz_front_Oct05_172108.mp4"
                            timestamp = datetime.now().strftime("%b%d_%H%M%S") 
                            safe_tech_name = tech_type.split(" ")[0].lower() 
                            final_video_name = f"{st.session_state.username}_{safe_tech_name}_{timestamp}.mp4"
                            final_video_path = os.path.join("saved_videos", final_video_name)
                            
                            # Move from temp AI output to permanent folder
                            shutil.move(processed_video, final_video_path)
                            # ==========================================================

                            # Show the permanently saved video
                            st.video(final_video_path) 
                            
                            st.markdown("### Technical Star Rating")
                            st.markdown(generate_star_html(stars), unsafe_allow_html=True)
                            st.write(f"**Score:** {stars} / 5.0 | **{metric_txt}**")
                            
                            st.markdown("#### Fault Audit (Click to view evidence):")
                            for fault, occurred in faults.items():
                                if occurred: 
                                    with st.expander(f"❌ {fault.replace('_', ' ').title()}"):
                                        st.write("Penalty deducted based on biomechanical angle violation.")
                                        screenshot_path = f"{fault}_evidence.jpg" 
                                        if os.path.exists(screenshot_path):
                                            st.image(screenshot_path, caption=f"Exact frame where {fault.replace('_', ' ')} was detected.")
                                        else:
                                            st.info("Screenshot capture is being routed for this fault.")
                            
                            # 4. Update Database: Insert the video path and blank coach notes
                            conn = sqlite3.connect(DB_NAME)
                            conn.execute("INSERT INTO technical_scores (student_username, technique, final_score, faults, video_path, coach_notes) VALUES (?, ?, ?, ?, ?, ?)", 
                                         (st.session_state.username, tech_type, stars, json.dumps(faults), final_video_path, ""))
                            conn.commit()
                            conn.close()
                            
                            # 5. Ephemeral Cleanup: Delete massive raw file and intermediate trimmed file
                            if os.path.exists(raw_path): os.remove(raw_path)
                            if os.path.exists(trimmed_path): os.remove(trimmed_path)

            elif tech_type != "-- Select --":
                st.warning(f"AI Model for {tech_type} is currently under development.")




