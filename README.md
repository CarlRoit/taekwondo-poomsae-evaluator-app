# Taekwondo Poomsae Technique Diagnostic & Biomechanical Feedback System

**An Isolative Technique Diagnostic and Biomechanical Feedback System for Taekwondo Poomsae using Deep Learning Pose Estimation** (Final Year Project – Universiti Teknologi PETRONAS)

## Project Showcase
- **[View Full Viva Presentation Deck (PDF)](./Taekwondo_Poomsae_FYP_Presentation.pdf)** — Complete architectural diagrams, 3D kinematic math, UI walkthroughs, and 5th Dan World Taekwondo Master validation.

## Overview
A markerless 3D computer vision and biomechanical auditing application built to bridge the `40:1` instructor-to-student supervision bottleneck in Taekwondo Poomsae training. Using standard RGB smartphone video, the system extracts 33 spatial skeletal keypoints at 30 FPS and evaluates isolated kicks, punches, and stances against official World Taekwondo (WT) geometric standards.

## Key Engineering Highlights
- **3D Pose Estimation & Temporal Isolation:** Integrates Google MediaPipe Pose and OpenCV with a `0.01s` precision range slider to trim setup noise and track 33 3D Euclidean landmarks at 30 FPS.
- **Deterministic Kinematic Rule Engines:** Multi-phase Finite State Machines (4-phase kicks, 3-phase punches) and static stance analyzers compute distance-invariant 3D joint angles via NumPy vector dot products (`±2°–5°` textbook alignment) and map faults to WT `-0.1` minor and `-0.3` major deductions.
- **Automated Visual Fault Evidence:** Captures peak-violation frames as cropped Region-of-Interest (ROI) snapshots alongside a `3:1` severity-weighted `0.0–5.0★` mastery rating.
- **Dual-Layer Web Architecture & Analytics:** Separates a rank-filtered **Student Mastery Portal** from a **Coach Control Panel** featuring Altair fault-severity charts, Plotly polar radar profiles, and Human-in-the-Loop (HITL) video review.
- **Relational Data & Privacy Pipeline:** SQLite backend (`scoring_system.db`) supporting role-based authentication, JSON deduction logs across 286+ evaluated submissions, and automated 30-day / 3-clip retention purging.

## Tech Stack
- **Computer Vision & Math:** Python, Google MediaPipe, OpenCV, NumPy
- **Web App & Visualization:** Streamlit, Pandas, Altair, Plotly
- **Database & Storage:** SQLite, JSON Serialization

> **Note:** Source code and local databases are kept private to protect academic IP; see the attached presentation deck above for full system architecture and evaluation results.
